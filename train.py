"""Train Inkling 2 Mini on Pips. Run from the project root with uv run --env-file .env python train.py."""

import argparse
import asyncio
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import tinker
from harbor.models.trajectories import Metrics, Trajectory
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.trial.trial import Trial

from pips_agent import INKLING, PipsAgent

ROOT = Path(__file__).resolve().parent
TRAIN_SIZES = (8, 10, 12, 14, 16, 18)
TEST_SIZES = (*TRAIN_SIZES, 20, 24)
ATTEMPTS = 6
CONCURRENCY = 15
UPDATES = 100
LEARNING_RATE = 3e-5
RANK = 16
SEED = 0
SOFT_START, SOFT_END, MAX_PENALTY = 16_000, 40_000, 0.20
CHECKPOINT_INTERVAL = 5
EVAL_ATTEMPTS = 2
REASONING_BUDGETS = range(0, 64_000 + 1, 4_000)
TEST_BOARDS_PER_SIZE = 20
SMALL_EVAL_BOARDS_PER_SIZE = 5
EVAL_UPDATES = (0, 10, 25, 50, 75, 100)
FULL_EVAL_UPDATES = (0, 25, 50, 100)


def load_split(split, sizes, count):
    """Validate the whole split before allocating a training client."""
    folder = ROOT / "dataset" / split
    boards = {size: sorted(folder.glob(f"pips-{size:02d}-*")) for size in sizes}
    if any(len(group) != count for group in boards.values()):
        raise ValueError(f"Expected {count} {split} boards per size. Rebuild with uv run pips/build_tasks.py")
    return boards


def batches(training):
    """Shuffle each size independently. A skipped update still consumes its six boards."""
    rng = random.Random(SEED)
    while True:
        pools = [rng.sample(pool, len(pool)) for pool in training.values()]
        yield from zip(*pools, strict=True)


@dataclass
class Game:
    reward: float | None = None
    error: str | None = None
    turns: list[Metrics] = field(default_factory=list)
    generated: int = 0
    reasoning: int = 0
    surprise: float = 0.0
    placements: int = 0
    dead_end: bool = False
    truncated: bool = False


def reasoning_tokens(ids):
    """Count Inkling thinking spans, excluding headers, final text and tool calls."""
    thinking = False
    count = 0
    for token in ids:
        if token == 200008:  # <|content_thinking|>
            thinking = True
        elif token == 200010:  # <|end_message|>
            thinking = False
        elif thinking:
            count += 1
    return count


def read_game(result, agent_dir, training):
    error = result.exception_info
    full = error is not None and error.exception_message == "The prompt fills the model's context window."
    if error and not full:
        return Game(error=f"{error.exception_type}: {error.exception_message}")
    rewards = result.verifier_result.rewards if result.reward_valid and result.verifier_result else {}
    reward = (rewards or {}).get("reward")
    if reward not in (0, 1):
        return Game(error="Missing or invalid verifier reward")

    game = Game(reward=reward)
    trajectory = Trajectory.model_validate_json((agent_dir / "trajectory.json").read_bytes())
    turns = [step.metrics for step in trajectory.steps if step.llm_call_count]
    if not turns:
        return Game(error="No model turns")
    for turn in turns:
        ids = turn.completion_token_ids
        if not ids or not turn.prompt_token_ids or len(turn.logprobs or []) != len(ids):
            raise ValueError("Incomplete trajectory")
        if not all(map(math.isfinite, turn.logprobs)):
            raise ValueError("Nonfinite sampler log probabilities")
        game.generated += len(ids)
        game.reasoning += reasoning_tokens(ids)
        game.surprise -= math.fsum(turn.logprobs)
    game.truncated = bool(full) or (turns[-1].extra or {}).get("stop_reason") == "length"
    for line in (agent_dir / "pips-agent.jsonl").read_text().splitlines():
        call = json.loads(line)
        response = call["result"]
        if call["tool"]["name"] == "pips_place" and response.get("exit_code") == 0:
            game.placements += 1
        if "Dead end. This board has no valid completion." in response.get("stdout", ""):
            game.dead_end = True
    # Evaluation can release the long per-turn histories immediately.
    if training:
        game.turns = turns
    return game


async def play(board, number, directory, sampler, slots, event, training):
    """Harbor owns the environment and verifier. All games share one frozen policy."""
    emit = partial(event, board=board.name, attempt=number)
    name = f"{board.name}-{number:02d}"
    path = directory / name
    config = TrialConfig(
        task=TaskConfig(path=board),
        agent=AgentConfig(import_path="pips_agent:PipsAgent", model_name=INKLING, skip_model_parsing=True),
        trial_name=name, trials_dir=directory,
    )
    async with slots:
        emit("attempt_started", trial_dir=str(path.relative_to(directory.parent.parent)))
        trial = await Trial.create(config)
        trial.agent.sampling_client = sampler
        trial.agent.trace_event = emit
        result = await trial.run()
        game = read_game(result, trial.paths.agent_dir, training)

    files = ["agent/trajectory.json", "agent/model-responses.jsonl", "agent/pips-agent.jsonl", "result.json"]
    emit("attempt_finished", status="excluded" if game.error else "scored",
         reason=game.error, reward=game.reward, placements=game.placements,
         dead_end=game.dead_end, truncated=game.truncated, reasoning_tokens=game.reasoning,
         generated_tokens=game.generated, files=[f for f in files if (path / f).exists()],
         frames=sorted(str(p.relative_to(path)) for p in path.glob("artifacts/board-trace/*/*.png")))
    return game


async def collect(boards, attempts, sampler, output, step, update, emit, *, training):
    """Keep attempt order stable even when games finish out of order."""
    event = partial(emit, step=step)
    snapshots = {b.name: json.loads((b / "environment/board.json").read_text()) for b in boards}
    event("step_started", phase="training" if training else "evaluation", policy_version=update,
          attempts=attempts, boards=snapshots)
    directory = output / (f"step-{step:03d}" if training else step) / "trials"
    slots = asyncio.Semaphore(CONCURRENCY)
    tasks = {}
    async with asyncio.TaskGroup() as pool:
        for board in boards:
            tasks[board] = [
                pool.create_task(play(board, i, directory, sampler, slots, event, training))
                for i in range(1, attempts + 1)
            ]
    return {b: [task.result() for task in group] for b, group in tasks.items()}


def training_rewards(group):
    """Only compare the speed of winners if there are at least two solutions."""
    if sum(g.reward for g in group) == 1:
        return [g.reward for g in group]
    rewards = []
    for game in group:
        fraction = (game.generated - SOFT_START) / (SOFT_END - SOFT_START)
        penalty = MAX_PENALTY * min(1, max(0, fraction))
        rewards.append(game.reward * (1 - penalty))
    return rewards


def pack(game, advantage):
    """One game becomes one next-token sequence. Only assistant replies get credit."""
    last = game.turns[-1]
    tokens = last.prompt_token_ids + last.completion_token_ids
    advantages = [0.0] * (len(tokens) - 1)
    logprobs = [0.0] * (len(tokens) - 1)
    previous_end = 0
    for turn in game.turns:
        prompt, reply = turn.prompt_token_ids, turn.completion_token_ids
        end = len(prompt) + len(reply)
        if len(prompt) < previous_end or tokens[:end] != prompt + reply:
            raise ValueError("Sampled turns must be exact, non-overlapping prefixes")
        # Input token i predicts token i+1. Leave all tool and prompt positions at zero.
        start = len(prompt) - 1
        advantages[start:end - 1] = [advantage] * len(reply)
        logprobs[start:end - 1] = turn.logprobs
        previous_end = end
    if np.count_nonzero(advantages) != game.generated:
        raise ValueError("Assistant mask does not match the generated token count")
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "advantages": advantages, "logprobs": logprobs},
    )


def prepare_batch(groups, event):
    """Filter by binary outcome first. Center shaped rewards separately on each board."""
    examples, retained = [], []
    decisions = Counter()
    variances = []
    for board, group in groups.items():
        scores = [g.reward for g in group]
        if None in scores or len(group) != ATTEMPTS:
            decisions["incomplete"] += 1
            event("board_scored", board=board.name, decision="incomplete")
            continue

        # Compute binary population variance before filtering. Tied boards count as zero.
        p = mean(scores)
        variances.append(p * (1 - p))
        if min(scores) == max(scores):
            decision = "all_success" if scores[0] else "all_failure"
            decisions[decision] += 1
            event("board_scored", board=board.name, decision=decision,
                  baseline=scores[0], advantages=[0.0] * len(group))
        else:
            decisions["mixed"] += 1
            rewards = training_rewards(group)
            baseline = mean(rewards)
            advantages = [reward - baseline for reward in rewards]
            event("board_scored", board=board.name, decision="retained",
                  baseline=baseline, training_rewards=rewards, advantages=advantages)
            retained.extend(rewards)
            for game, advantage in zip(group, advantages, strict=True):
                if advantage:
                    examples.append(pack(game, advantage))

    wins = [r for r in retained if r > 0]
    return examples, {
        "sampling/boards_retained": decisions["mixed"],
        "sampling/all_success_fraction": decisions["all_success"] / len(groups),
        "sampling/all_failure_fraction": decisions["all_failure"] / len(groups),
        "sampling/incomplete_groups": decisions["incomplete"],
        "sampling/incomplete_fraction": decisions["incomplete"] / len(groups),
        "rollout/fraction_boards_with_signal": decisions["mixed"] / len(groups),
        "rollout/mean_board_reward_variance": mean(variances) if variances else None,
        "train/packed_games": len(examples),
        "train/mean_shaped_reward": mean(retained) if retained else None,
        "train/mean_penalty_on_wins": mean(1 - r for r in wins) if wins else None,
    }


async def update_weights(trainer, examples, event):
    """One on-policy gradient step. The second forward pass is diagnostic only."""
    loss = "importance_sampling"
    event("update_started", optimizer="Adam", loss=loss, learning_rate=LEARNING_RATE,
          inner_epochs=1, examples=len(examples))
    before = await trainer.forward_backward(examples, loss_fn=loss)
    optim = await trainer.optim_step(tinker.AdamParams(learning_rate=LEARNING_RATE))
    event("optimizer_applied", epoch=1, metrics=optim.metrics or {})
    after = await trainer.forward(examples, loss_fn=loss)

    # Compare the same assistant targets before and after Adam.
    changes, mismatches = [], []
    for example, old, new in zip(examples, before.loss_fn_outputs, after.loss_fn_outputs, strict=True):
        fields = example.loss_fn_inputs
        mask = fields["advantages"].to_numpy() != 0
        old_lp = old["logprobs"].to_numpy()[mask].astype(float)
        changes.append(new["logprobs"].to_numpy()[mask] - old_lp)
        mismatches.append(old_lp - fields["logprobs"].to_numpy()[mask])
    delta = np.concatenate(changes)
    gap = np.concatenate(mismatches)
    if not np.isfinite(delta).all() or not np.isfinite(gap).all():
        raise ValueError("Nonfinite learner log probabilities after optimizer step")
    return {
        "train/tokens": len(delta),
        "train/post_update_approx_kl": float(np.mean(delta ** 2) / 2),
        "mismatch/all/fraction_outside_0.8_1.2": float(np.mean((gap < math.log(.8)) | (gap > math.log(1.2)))),
        **{f"optimizer/{k}": v for k, v in (optim.metrics or {}).items()},
        **{f"backward/{k}": v for k, v in (before.metrics or {}).items()},
    }


def rollout_metrics(groups):
    """Score all attempts before filtering. Show both deadline-aware and scored-only rates."""
    games = [game for group in groups.values() for game in group]
    scored = [g for g in games if g.reward is not None]
    if not scored:
        raise RuntimeError("No games scored. Check the Harbor trial logs.")
    wins = sum(g.reward for g in scored)
    win_lengths = [g.generated for g in scored if g.reward]
    loss_lengths = [g.generated for g in scored if not g.reward]
    metrics = {
        "rollout/attempts_launched": len(games),
        "rollout/attempts_scored": len(scored),
        "rollout/excluded": len(games) - len(scored),
        "rollout/timeout_rate": mean("AgentTimeoutError" in (g.error or "") for g in games),
        "rollout/mean_reward": wins / len(scored),
        "rollout/solve_rate": wins / len(games),
        "rollout/dead_end_rate": mean(g.dead_end for g in scored),
        "rollout/zero_placement_rate": mean(g.placements == 0 for g in scored),
        "rollout/truncation_rate": mean(g.truncated for g in scored),
        "rollout/avg_generated_tokens_per_attempt": mean(g.generated for g in scored),
        "rollout/mean_tokens_win": mean(win_lengths) if win_lengths else None,
        "rollout/mean_tokens_loss": mean(loss_lengths) if loss_lengths else None,
        "rollout/avg_reasoning_tokens": mean(g.reasoning for g in scored),
        "rollout/sampled_entropy_nats": sum(g.surprise for g in scored) / sum(g.generated for g in scored),
    }
    for budget in (16_000, 24_000, 32_000):
        metrics[f"rollout/solved_by_{budget}_reasoning"] = sum(
            g.reward == 1 and g.reasoning <= budget for g in scored
        ) / len(games)
    for size in TEST_SIZES:
        subset = [g for b, group in groups.items() if b.name.startswith(f"pips-{size:02d}-") for g in group]
        if subset:
            metrics[f"size/{size}/solve_rate"] = mean(g.reward == 1 for g in subset)
    return metrics


def evaluation_metrics(groups):
    """Each board gets two attempts. Missing scores count as failed attempts."""
    metrics = {}
    cohorts = {"all": TEST_SIZES, "seen": TRAIN_SIZES, "unseen": set(TEST_SIZES) - set(TRAIN_SIZES)}
    for label, sizes in cohorts.items():
        boards = [games for board, games in groups.items() if int(board.name.split("-")[1]) in sizes]
        if not boards:
            continue
        if any(len(games) != 2 for games in boards):
            raise ValueError("Pass@2 and Pass^2 require exactly two attempts per board")
        wins = [sum(g.reward == 1 for g in games) for games in boards]
        prefix = f"eval/{label}"
        metrics[f"{prefix}/boards"] = len(boards)
        metrics[f"{prefix}/pass@1"] = mean(wins) / 2
        metrics[f"{prefix}/pass@2"] = mean(w > 0 for w in wins)
        metrics[f"{prefix}/pass^2"] = mean(w == 2 for w in wins)

        # Retrospective cutoffs on reasoning only. The soft training penalty uses all generated tokens.
        solved = [g.reasoning for games in boards for g in games if g.reward == 1]
        for budget in REASONING_BUDGETS:
            metrics[f"{prefix}/solved_by_{budget}"] = sum(n <= budget for n in solved) / (2 * len(boards))
    return metrics


def timing_metrics(groups, start):
    seconds = time.monotonic() - start
    attempts = sum(len(group) for group in groups.values())
    return {"time/seconds": seconds, "time/games_per_hour": 3600 * attempts / seconds}


def plot_evaluations(output, rows):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.axvspan(19, 25, color="#e4f5f1", label="Test-only sizes")
    largest = max(row["boards_per_size"] for row in rows)
    for row in rows:
        rates = [row["metrics"][f"size/{size}/solve_rate"] for size in TEST_SIZES]
        small = row["boards_per_size"] < largest
        ax.plot(TEST_SIZES, rates, "o--" if small else "o-", label=f"Update {row['update']}")
    ax.set(xlabel="Dominoes per board", ylabel="Solve rate", xticks=TEST_SIZES, ylim=(0, 1.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=2)
    fig.savefig(output / "evaluation.tmp.png", dpi=150)
    (output / "evaluation.tmp.png").replace(output / "evaluation.png")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append(destination, **record):
    row = {"time": datetime.now(UTC).isoformat(), **record}
    with destination.open("a") as stream:
        print(json.dumps(row, allow_nan=False), file=stream)


def launch_viewer(trace):
    with (trace.parent / "viewer.log").open("w") as log:
        viewer = subprocess.Popen(
            [sys.executable, str(ROOT / "training-trace/viewer.py"), str(trace), "--follow-parent"],
            stdout=subprocess.PIPE, stderr=log, text=True, start_new_session=True,
        )
        with viewer.stdout as ready:
            print("Trace viewer", ready.readline().strip(), flush=True)


async def evaluate(update, test, sampler, output, emit, rows, *, count):
    """Use the same sorted board subset at every checkpoint."""
    boards = [board for pool in test.values() for board in pool[:count]]
    step = f"eval-{update:03d}"
    start = time.monotonic()
    groups = await collect(boards, EVAL_ATTEMPTS, sampler, output, step, update, emit, training=False)
    scores = {b.name: [game.reward for game in group] for b, group in groups.items()}
    for board, rewards in scores.items():
        emit("board_scored", step=step, board=board, baseline=mean(r == 1 for r in rewards))
    metrics = rollout_metrics(groups)
    metrics.update(evaluation_metrics(groups))
    metrics.update(timing_metrics(groups, start))
    row = dict(update=update, boards_per_size=count, metrics=metrics, boards=scores)
    rows.append(row)
    append(output / "evaluations.jsonl", **row)
    plot_evaluations(output, rows)
    emit("step_finished", step=step, metrics=metrics, policy_version=update)
    print(f"Evaluation {update} solved {metrics['rollout/solve_rate']:.1%}", flush=True)


def start_trace(output, config, viewer):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    trace = output / "training-trace.jsonl"

    def record(event, **fields):
        append(trace, version=1, event=event, **fields)

    record("run_started", config=config)
    if viewer:
        launch_viewer(trace)
    return record


async def train(output, viewer=True):
    training = load_split("train", TRAIN_SIZES, 200)
    test = load_split("test", TEST_SIZES, TEST_BOARDS_PER_SIZE)
    config = dict(model=INKLING, seed=SEED, rank=RANK, learning_rate=LEARNING_RATE,
                  effort=PipsAgent.inkling_effort, updates=UPDATES, concurrency=CONCURRENCY,
                  loss="importance_sampling", inner_epochs=1, checkpoint_interval=CHECKPOINT_INTERVAL,
                  train_sizes=TRAIN_SIZES, test_sizes=TEST_SIZES, attempts_per_board=ATTEMPTS,
                  soft_start=SOFT_START, soft_end=SOFT_END, max_penalty=MAX_PENALTY,
                  eval_attempts=EVAL_ATTEMPTS,
                  eval_boards_per_size=dict.fromkeys(EVAL_UPDATES, SMALL_EVAL_BOARDS_PER_SIZE))
    record = start_trace(output, config, viewer)
    try:
        client = tinker.ServiceClient(display_name=output.name)
        trainer = await client.create_lora_training_client(base_model=INKLING, rank=RANK, seed=SEED)
        sampler = await trainer.save_weights_and_get_sampling_client()
        evaluations, checkpoints, samplers = [], {}, {}

        async def evaluate_checkpoint(update, sampler):
            # Keep the exact evaluated weights for the later full evaluation, including update 0.
            label = f"{output.name}-u{update:03d}"
            samplers[update] = (await trainer.save_weights_for_sampler(label)).path
            write_json(output / "samplers.json", samplers)
            record("sampler_saved", policy_version=update, path=samplers[update])
            await evaluate(update, test, sampler, output, record, evaluations,
                           count=SMALL_EVAL_BOARDS_PER_SIZE)

        await evaluate_checkpoint(0, sampler)

        # Batches count attempted groups. Updates count actual changes to the weights.
        update = 0
        seen = set()
        for batch, boards in enumerate(batches(training), start=1):
            start = time.monotonic()
            seen.update(boards)
            event = partial(record, step=batch)
            groups = await collect(boards, ATTEMPTS, sampler, output, batch, update, record, training=True)
            metrics = rollout_metrics(groups)
            examples, filtering = prepare_batch(groups, event)
            metrics.update(filtering)
            if examples:
                metrics.update(await update_weights(trainer, examples, event))
                update += 1
            else:
                event("update_skipped", reason="No complete group had both a win and a loss.")

            metrics["sampling/unique_boards"] = len(seen)
            metrics["train/optimizer_updates"] = update
            metrics["train/update_applied"] = int(bool(examples))
            metrics.update(timing_metrics(groups, start))
            append(output / "metrics.jsonl", step=batch, boards=[b.name for b in boards], **metrics)
            event("step_finished", metrics=metrics, policy_version=update)
            print(f"Batch {batch} · update {update}/{UPDATES} · {len(examples)} packed games · "
                  f"solved {metrics['rollout/solve_rate']:.1%}", flush=True)
            if not examples:
                continue

            label = f"{output.name}-u{update:03d}"
            if update % CHECKPOINT_INTERVAL == 0 or update == UPDATES:
                checkpoints[update] = (await trainer.save_state(label)).path
                write_json(output / "checkpoints.json", checkpoints)
                record("checkpoint_saved", policy_version=update, path=checkpoints[update])

            # Refresh the rollout policy every update. Persist named samplers only at milestones.
            sampler = await trainer.save_weights_and_get_sampling_client()
            if update in EVAL_UPDATES:
                await evaluate_checkpoint(update, sampler)
            if update == UPDATES:
                break

        summary = dict(status="completed", updates=update, batches=batch,
                       training_checkpoint=checkpoints[update], sampler_checkpoint=samplers[update])
        write_json(output / "summary.json", summary)
        record("run_finished", summary=summary)
    except BaseException as error:
        record("run_failed", reason=str(error) or type(error).__name__)
        raise


async def full_evaluate(run, output, viewer=True):
    """Evaluate the saved policies with no optimizer or weight updates."""
    samplers = json.loads((run / "samplers.json").read_text())
    missing = [update for update in FULL_EVAL_UPDATES if not samplers.get(str(update))]
    if missing:
        raise ValueError(f"Missing sampler checkpoints in {run / 'samplers.json'} for updates {missing}")
    test = load_split("test", TEST_SIZES, TEST_BOARDS_PER_SIZE)
    config = json.loads((run / "config.json").read_text())
    config.update(evaluation_only=True, eval_boards_per_size=dict.fromkeys(FULL_EVAL_UPDATES, TEST_BOARDS_PER_SIZE))
    record = start_trace(output, config, viewer)
    try:
        client = tinker.ServiceClient(display_name=f"{run.name}-full-evaluation")
        evaluations = []
        for update in FULL_EVAL_UPDATES:
            sampler = await client.create_sampling_client(model_path=samplers[str(update)])
            await evaluate(update, test, sampler, output, record, evaluations,
                           count=TEST_BOARDS_PER_SIZE)
        summary = dict(status="completed", source_run=str(run), evaluated_updates=FULL_EVAL_UPDATES)
        write_json(output / "summary.json", summary)
        record("run_finished", summary=summary)
    except BaseException as error:
        record("run_failed", reason=str(error) or type(error).__name__)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New folder for results")
    parser.add_argument("--full-eval-from", type=Path, metavar="RUN",
                        help="Run the full evaluation using the saved samplers from RUN")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()
    if args.full_eval_from:
        run = args.full_eval_from.resolve()
        output = args.output or run / "full-evaluation"
        asyncio.run(full_evaluate(run, output.resolve(), not args.no_viewer))
    else:
        output = args.output or ROOT / "jobs/05-inkling"
        asyncio.run(train(output.resolve(), not args.no_viewer))
