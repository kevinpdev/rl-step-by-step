"""Train Inkling 2 Mini on binary Pips rewards.

train() manages checkpoints and evaluation. 
run_batch() compares rewards across six games per board, then takes at most one Adam step.
"""

import argparse
import asyncio
import json
import math
import random
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import tinker

from evaluate import (
    ROOT,
    SMALL_EVAL_BOARDS_PER_SIZE,
    TEST_BOARDS_PER_SIZE,
    TEST_SIZES,
    TRAIN_SIZES,
    Game,
    append,
    collect,
    evaluate,
    forced_spans,
    inference_settings,
    load_split,
    rollout_metrics,
    start_trace,
    timing_metrics,
    write_json,
)
from pips_agent import INKLING
from sampler import END_MESSAGE, MESSAGE, THINK, TOOL_JSON, CappedSampler

SEED = 0
RANK = 16
LEARNING_RATE = 3e-5
UPDATES = 225
ATTEMPTS = 6
BOARDS_PER_SIZE = 200
CHECKPOINT_INTERVAL = 5
EVAL_UPDATES = (0, 10, *range(25, UPDATES + 1, 25))


@dataclass
class TrainingExample:
    """Pair the learner input with the trial identity used in the dashboard."""

    datum: tinker.Datum
    board: str
    attempt: int
    solved: bool


async def train(output, updates=UPDATES, resume=None, viewer=True):
    """Count every batch of games, but advance the policy only when there is a gradient."""
    training = load_split("train", TRAIN_SIZES, BOARDS_PER_SIZE)
    test = load_split("test", TEST_SIZES, TEST_BOARDS_PER_SIZE)
    milestones = sorted({step for step in EVAL_UPDATES if step < updates} | {updates})
    config = training_config(updates, milestones)
    stream = batches(training)
    seen = set()
    batch = 0
    update = 0
    checkpoints = Checkpoints(states={}, samplers={})
    evaluations = []
    if resume:
        state, history, evaluations = resume_state(resume, config, stream, seen)
        update, batch = state["update"], state["batch"]
        checkpoints = Checkpoints(state["checkpoints"], state["samplers"])

    emit = start_trace(output, config, viewer, resume=update if resume else None)
    try:
        client = tinker.ServiceClient(display_name=output.name)
        if resume:
            # Copy the history locally. Tinker restores both weights and Adam moments.
            for name, rows in [("metrics", history), ("evaluations", evaluations)]:
                with (output / f"{name}.jsonl").open("w") as file:
                    for row in rows:
                        print(json.dumps(row), file=file)
            write_json(output / "samplers.json", checkpoints.samplers)
            write_json(output / "checkpoints.json", checkpoints.states)
            trainer = await client.create_training_client_from_state_with_optimizer(
                checkpoints.states[str(update)]
            )
        else:
            trainer = await client.create_lora_training_client(
                base_model=INKLING, rank=RANK, seed=SEED
            )

        async def evaluate_checkpoint(update, sampler):
            await checkpoints.save_sampler(trainer, output, update, emit)
            await evaluate(
                update, test, sampler, output, emit, evaluations, count=SMALL_EVAL_BOARDS_PER_SIZE
            )

        sampler = CappedSampler(await trainer.save_weights_and_get_sampling_client())
        if not resume:
            await evaluate_checkpoint(update, sampler)

        # Skipped batches still advance the board stream, including on resume.
        while update < updates:
            batch += 1
            boards = next(stream)
            seen.update(boards)
            metrics = await run_batch(boards, sampler, trainer, output, batch, update, seen, emit)
            update = metrics["train/optimizer_updates"]
            print(
                f"Batch {batch} · update {update}/{updates} · "
                f"{metrics['train/packed_games']} packed games · "
                f"solved {metrics['rollout/solve_rate']:.1%}",
                flush=True,
            )
            if not metrics["train/update_applied"]:
                continue

            # Refresh the policy after every update. Save named weights less often.
            sampler = CappedSampler(await trainer.save_weights_and_get_sampling_client())
            milestone = update in milestones
            if milestone:
                await evaluate_checkpoint(update, sampler)
            if milestone or update % CHECKPOINT_INTERVAL == 0:
                await checkpoints.save_state(
                    trainer, output, update, batch, evaluations, emit, milestone=milestone
                )

        summary = dict(
            status="completed",
            updates=update,
            batches=batch,
            training_checkpoint=checkpoints.states[str(update)],
            sampler_checkpoint=checkpoints.samplers[str(update)],
        )
        write_json(output / "summary.json", summary)
        emit("run_finished", summary=summary)
    except BaseException as error:
        emit("run_failed", reason=str(error) or type(error).__name__)
        raise


async def run_batch(boards, sampler, trainer, output, batch, update, seen, emit):
    """Collect games with frozen weights, then apply at most one optimizer step."""
    start = time.monotonic()
    event = partial(emit, step=batch)
    groups = await collect(boards, ATTEMPTS, sampler, output, batch, update, emit, training=True)

    # Measure reward before filtering so all-win and all-loss boards count equally.
    metrics = rollout_metrics(groups)
    examples, filtering = prepare_batch(groups, event)
    metrics.update(filtering)
    if examples:
        metrics.update(await update_weights(trainer, examples, event))
        update += 1
    else:
        event("update_skipped", reason="No complete group had both wins and losses.")

    metrics.update(timing_metrics(groups, start))
    metrics["sampling/unique_boards"] = len(seen)
    metrics["train/optimizer_updates"] = update
    metrics["train/update_applied"] = int(bool(examples))
    append(output / "metrics.jsonl", step=batch, boards=[board.name for board in boards], **metrics)
    event("step_finished", metrics=metrics, policy_version=update)
    return metrics


def batches(training: dict[int, list[Path]]) -> Iterator[tuple[Path, ...]]:
    """Draw one board of each size without replacement until all four pools refill."""
    # Replaying the seed restores board order without rerunning any games.
    rng = random.Random(SEED)
    while True:
        pools = [rng.sample(boards, len(boards)) for boards in training.values()]
        yield from zip(*pools, strict=True)


def prepare_batch(groups: dict[Path, list[Game]], event) -> tuple[list[TrainingExample], dict]:
    """Compare six games on the same puzzle. Only a mix of wins and losses gives a gradient."""
    examples = []
    decisions = Counter()
    variances = []
    masked_tokens = 0
    for board, games in groups.items():
        scores = [game.reward for game in games]
        if len(scores) != ATTEMPTS or None in scores:
            decisions["incomplete"] += 1
            event("board_scored", board=board.name, decision="incomplete")
            continue

        # With two wins out of six, winners get +2/3 and losses get -1/3.
        # A tied group has zero advantage everywhere and contributes no gradient.
        baseline = mean(scores)
        variances.append(baseline * (1 - baseline))
        advantages = [score - baseline for score in scores]
        if baseline == 0:
            decision = "all_failure"
        elif baseline == 1:
            decision = "all_success"
        else:
            decision = "retained"
        decisions[decision] += 1
        event(
            "board_scored",
            board=board.name,
            decision=decision,
            baseline=baseline,
            advantages=advantages,
        )
        if decision != "retained":
            continue

        # Each model-sampled token gets the advantage of its entire game.
        for attempt, (game, advantage) in enumerate(zip(games, advantages, strict=True), 1):
            masked_tokens += game.forced_tokens
            examples.append(
                TrainingExample(pack(game, advantage), board.name, attempt, game.reward == 1)
            )

    return examples, {
        "sampling/boards_retained": decisions["retained"],
        "sampling/all_success_fraction": decisions["all_success"] / len(groups),
        "sampling/all_failure_fraction": decisions["all_failure"] / len(groups),
        "sampling/incomplete_fraction": decisions["incomplete"] / len(groups),
        "rollout/fraction_boards_with_signal": decisions["retained"] / len(groups),
        "rollout/mean_board_reward_variance": mean(variances) if variances else None,
        "train/packed_games": len(examples),
        "train/forced_tokens_masked": masked_tokens,
    }


def pack(game: Game, advantage: float) -> tinker.Datum:
    """Pack all sampled turns into one next-token training example.

    The final prompt already includes earlier replies and tool results. Earlier
    turns tell us which positions the model sampled and with what probability.
    """
    last_turn = game.turns[-1]
    tokens = last_turn.prompt_token_ids + last_turn.completion_token_ids

    # Target i is token i + 1. Only sampled replies get nonzero weights below.
    target_count = len(tokens) - 1
    advantages = [0.0] * target_count
    logprobs = [0.0] * target_count
    previous_end = 0
    sampled_tokens = 0

    for turn in game.turns:
        prompt = turn.prompt_token_ids
        reply = turn.completion_token_ids
        reply_end = len(prompt) + len(reply)
        if len(prompt) < previous_end or tokens[:reply_end] != prompt + reply:
            raise ValueError("Sampled turns must be exact, non-overlapping prefixes")
        previous_end = reply_end

        # The last prompt token predicts the first reply token.
        start = len(prompt) - 1
        reply_targets = slice(start, start + len(reply))
        advantages[reply_targets] = [advantage] * len(reply)
        logprobs[reply_targets] = turn.logprobs
        sampled_tokens += len(reply)

        # Keep the inserted header in context, but train only on the sampled arguments.
        previous_stop = 0
        for left, right in forced_spans(turn):
            if not previous_stop <= left < right <= len(reply):
                raise ValueError("Invalid forced token span")
            if any(turn.logprobs[left:right]):
                raise ValueError("Forced tokens must have placeholder log probabilities")
            advantages[start + left : start + right] = [0.0] * (right - left)
            sampled_tokens -= right - left
            previous_stop = right

    weighted_tokens = sampled_tokens if advantage else 0
    if sampled_tokens != game.generated or np.count_nonzero(advantages) != weighted_tokens:
        raise ValueError("Packed assistant tokens do not match the turn weights")
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "advantages": advantages,
            "logprobs": logprobs,
        },
    )


async def update_weights(trainer, examples, event):
    """One on-policy gradient step. The second forward pass is diagnostic only."""
    loss = "importance_sampling"
    data = [example.datum for example in examples]
    adam = tinker.AdamParams(learning_rate=LEARNING_RATE)
    event(
        "update_started",
        optimizer="Adam",
        loss=loss,
        learning_rate=adam.learning_rate,
        inner_epochs=1,
        examples=len(data),
    )
    # Accumulate gradients over the entire batch, then change the weights once.
    before = await trainer.forward_backward(data, loss_fn=loss)
    optimizer_result = await trainer.optim_step(adam)
    event(
        "optimizer_applied",
        epoch=1,
        learning_rate=adam.learning_rate,
        metrics=optimizer_result.metrics or {},
    )
    # Re-score the same tokens without accumulating any more gradients.
    after = await trainer.forward(data, loss_fn=loss)
    return {
        "train/learning_rate": adam.learning_rate,
        **update_diagnostics(examples, before.loss_fn_outputs, after.loss_fn_outputs, event),
        **{f"optimizer/{name}": value for name, value in (optimizer_result.metrics or {}).items()},
        **{f"backward/{name}": value for name, value in (before.metrics or {}).items()},
    }


# Diagnostics on the same tokens before and after the update


def update_diagnostics(examples, before, after, event):
    """Measure the immediate change on the same sampled actions used for Adam."""
    delta_sums, token_counts, board_weights = Counter(), Counter(), Counter()
    weighted_delta = objective_gain = kl_sum = 0.0
    mismatch_count = 0
    wins = improved_wins = 0
    for example, before_step, after_step in zip(examples, before, after, strict=True):
        fields = example.datum.loss_fn_inputs
        weights = fields["advantages"].to_numpy()
        trained_positions = weights != 0
        before_logprobs = before_step["logprobs"].to_numpy()[trained_positions].astype(float)
        logprob_change = after_step["logprobs"].to_numpy()[trained_positions] - before_logprobs
        # The sampling gap measures drift that already existed before Adam ran.
        sampling_gap = before_logprobs - fields["logprobs"].to_numpy()[trained_positions]
        if not np.isfinite(logprob_change).all() or not np.isfinite(sampling_gap).all():
            raise ValueError("Nonfinite learner log probabilities after optimizer step")

        # Every contribution below uses only nonzero-weight assistant targets.
        kl_sum += float(np.square(logprob_change).sum()) / 2
        outside_range = (sampling_gap < math.log(0.8)) | (sampling_gap > math.log(1.2))
        mismatch_count += int(np.count_nonzero(outside_range))
        weights = weights[trained_positions].astype(float)
        absolute_weight = float(np.abs(weights).sum())
        board_weights[example.board] += absolute_weight
        weighted_delta += float(np.sum(weights * logprob_change))

        # Compute the change in probability ratio per token before averaging.
        gain = float(np.sum(weights * np.exp(sampling_gap) * np.expm1(logprob_change)))
        objective_gain += gain

        outcome = "win" if example.solved else "loss"
        total_change = float(logprob_change.sum())
        delta_sums[outcome] += total_change
        token_counts[outcome] += len(logprob_change)
        if example.solved:
            wins += 1
            improved_wins += int(total_change > 0)

        # Classify the intact stream before masking. The injected header
        # closes thinking and marks the start of sampled tool arguments.
        target_ids = fields["target_tokens"].to_numpy()
        positions = np.flatnonzero(trained_positions)
        for kind, span in inkling_spans(target_ids):
            left, right = np.searchsorted(positions, [span.start, span.stop])
            delta_sums[kind] += float(logprob_change[left:right].sum())
            token_counts[kind] += int(right - left)

        event(
            "attempt_update",
            board=example.board,
            attempt=example.attempt,
            solved=example.solved,
            tokens=len(logprob_change),
            logprob_delta=float(logprob_change.mean()),
            absolute_weight=absolute_weight,
            objective_gain=gain / absolute_weight,
        )

    # Each board's share is its absolute advantage summed over active tokens.
    # Equal shares across N boards yield an effective count of exactly N.
    total_weight = sum(board_weights.values())
    shares = [absolute_weight / total_weight for absolute_weight in board_weights.values()]
    tokens = token_counts["win"] + token_counts["loss"]
    metrics = {
        "train/tokens": tokens,
        "train/post_update_approx_kl": kl_sum / tokens,
        "mismatch/all/fraction_outside_0.8_1.2": mismatch_count / tokens,
        "train/effective_boards": 1 / sum(share**2 for share in shares),
        "train/largest_board_share": max(shares),
        "train/wins_reinforced": improved_wins / wins if wins else None,
        "train/contributing_wins": wins,
        "train/advantage_weighted_logprob_delta": weighted_delta / total_weight,
        "train/importance_objective_gain": objective_gain / total_weight,
        "train/absolute_token_weight": total_weight,
    }
    for kind in ("win", "loss", "reasoning", "tool"):
        count = token_counts[kind]
        metrics[f"train/logprob_delta/{kind}"] = delta_sums[kind] / count if count else None
        metrics[f"train/diagnostic_tokens/{kind}"] = count
    return metrics


def inkling_spans(token_ids):
    """Yield reasoning text and tool name/JSON spans, excluding control tokens."""
    markers = [MESSAGE, THINK, TOOL_JSON, END_MESSAGE]
    start = 0
    kind = None
    for index in np.flatnonzero(np.isin(token_ids, markers)):
        if kind and start < index:
            yield kind, slice(start, index)
        token = token_ids[index]
        if token == TOOL_JSON:
            # The tool name comes between the message header and the JSON marker.
            if kind is None and start < index and start > 0 and token_ids[start - 1] == MESSAGE:
                yield "tool", slice(start, index)
            kind = "tool"
        else:
            kind = "reasoning" if token == THINK else None
        start = index + 1
    # A truncated reply may end without a closing marker.
    if kind and start < len(token_ids):
        yield kind, slice(start, len(token_ids))


# Checkpoints and recovery


@dataclass
class Checkpoints:
    """Training states include Adam moments. Named samplers are for evaluation."""

    states: dict[str, str]
    samplers: dict[str, str]
    temporary_key: str | None = None

    async def save_sampler(self, trainer, output, update, emit):
        label = f"{output.name}-u{update:03d}"
        path = (await trainer.save_weights_for_sampler(label)).path
        self.samplers[str(update)] = path
        write_json(output / "samplers.json", self.samplers)
        emit("sampler_saved", policy_version=update, path=path)

    async def save_state(self, trainer, output, update, batch, evaluations, emit, *, milestone):
        """Keep milestone states and the latest temporary save from this process."""
        label = f"{output.name}-u{update:03d}"
        path = (await trainer.save_state(label)).path
        emit("checkpoint_saved", policy_version=update, path=path)
        self.states[str(update)] = path

        old_key = self.temporary_key
        previous_path = self.states.pop(old_key) if old_key else None
        write_json(output / "checkpoints.json", self.states)
        recovery = dict(
            update=update,
            batch=batch,
            checkpoints=self.states,
            samplers=self.samplers,
            evaluation_count=len(evaluations),
        )
        write_json(output / "recovery.json", recovery)

        # Delete only after the new recovery manifest is on disk. A resumed job
        # starts with no temporary key, so it never deletes its parent's state.
        if previous_path and previous_path != path:
            await tinker.RestClient().delete_checkpoint_from_tinker_path(previous_path)
            emit("checkpoint_retired", policy_version=int(old_key), path=previous_path)
        self.temporary_key = None if milestone else str(update)


def resume_state(source, config, stream, seen):
    """Recover into a fresh job. Leave incomplete trials and the previous trace untouched."""
    state = json.loads((source / "recovery.json").read_text())
    previous = json.loads((source / "config.json").read_text())
    for key, value in config.items():
        if key not in ("updates", "eval_boards_per_size") and previous.get(key) != value:
            raise ValueError(f"Resume settings differ at {key}")
    if state["update"] >= config["updates"]:
        raise ValueError("Choose a target beyond the saved update")
    history = []
    with (source / "metrics.jsonl").open() as file:
        for step in range(1, state["batch"] + 1):
            row = json.loads(next(file))
            boards = next(stream)
            if row["step"] != step or row["boards"] != [board.name for board in boards]:
                raise ValueError(f"Seeded board order changed at batch {step}")
            seen.update(boards)
            history.append(row)
    if history[-1]["train/optimizer_updates"] != state["update"]:
        raise ValueError("Metrics disagree with the recovery checkpoint")
    with (source / "evaluations.jsonl").open() as file:
        evaluations = [json.loads(next(file)) for _ in range(state["evaluation_count"])]
    return state, history, evaluations


def training_config(updates, milestones):
    """Record the settings needed to reproduce the run and validate a restart."""
    return dict(
        **inference_settings(),
        seed=SEED,
        rank=RANK,
        learning_rate=LEARNING_RATE,
        updates=updates,
        attempts_per_board=ATTEMPTS,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        loss="importance_sampling",
        inner_epochs=1,
        sampling_strategy="uniform",
        length_penalty="none",
        credit_assignment="trajectory",
        trajectory_normalization="none",
        eval_boards_per_size=dict.fromkeys(milestones, SMALL_EVAL_BOARDS_PER_SIZE),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "jobs/inkling-pips", help="New directory for this run"
    )
    parser.add_argument(
        "--resume", type=Path, help="Recover a previous job into a fresh output folder"
    )
    parser.add_argument(
        "--updates", type=int, default=UPDATES, help="Total number of optimizer updates"
    )
    parser.add_argument(
        "--no-debugger", "--no-viewer", action="store_true", help="Skip the local trace viewer"
    )
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    asyncio.run(train(args.output.resolve(), args.updates, args.resume, not args.no_debugger))


if __name__ == "__main__":
    main()
