"""Evaluate saved Inkling samplers on held-out Pips boards.

full_evaluate() loads the requested checkpoints. evaluate() also runs during
training on a smaller test set. Both use collect() to group games by board.
"""

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean, median

import tinker
from harbor.models.trajectories import Metrics, Trajectory
from harbor.models.trial.config import AgentConfig, TaskConfig, TrialConfig
from harbor.trial.trial import Trial

from pips_agent import INKLING, PipsAgent
from sampler import CONTEXT_RESERVE, REASONING_BUDGET, CappedSampler, reasoning_tokens

ROOT = Path(__file__).resolve().parent
TRAIN_SIZES = (14, 16, 18, 20)
TEST_SIZES = (*TRAIN_SIZES, 24)
CONCURRENCY = 15
EVAL_ATTEMPTS = 3
SMALL_EVAL_BOARDS_PER_SIZE = 5
TEST_BOARDS_PER_SIZE = 20
FULL_EVAL_UPDATES = (0, 100, 225)
REASONING_BUDGETS = sorted({*range(0, 64_000 + 1, 4_000), REASONING_BUDGET})


@dataclass
class Game:
    """One Harbor attempt. A reward of zero is a loss and None means scoring failed."""

    reward: float | None = None
    error: str | None = None
    turns: list[Metrics] = field(default_factory=list)
    generated: int = 0
    reasoning: int = 0
    forced_turns: int = 0
    forced_tokens: int = 0
    reasoning_to_first_place: int | None = None
    surprise: float = 0.0
    placements: int = 0
    dead_end: bool = False
    truncated: bool = False


async def full_evaluate(job, output, checkpoints, viewer=True):
    """Use identical inference settings at every checkpoint, including the baseline."""
    saved = json.loads((job / "samplers.json").read_text())
    if len(set(checkpoints)) != len(checkpoints) or any(
        str(update) not in saved for update in checkpoints
    ):
        raise ValueError(f"Choose distinct checkpoints from {list(saved)}")

    # Compare checkpoints under the same sampling rules used during training.
    original = json.loads((job / "config.json").read_text())
    config = inference_settings()
    for key in (
        "model",
        "effort",
        "placement_response",
        "max_reasoning_tokens_per_game",
        "temperature",
        "context_reserve",
        "train_sizes",
    ):
        if config[key] != original.get(key):
            raise ValueError(f"Job differs from the Inkling recipe at {key}")

    test = load_split("test", TEST_SIZES, TEST_BOARDS_PER_SIZE)
    config.update(
        evaluation_only=True, eval_boards_per_size=dict.fromkeys(checkpoints, TEST_BOARDS_PER_SIZE)
    )
    emit = start_trace(output, config, viewer)
    try:
        client = tinker.ServiceClient(display_name=f"{job.name}-full-evaluation")
        rows = []
        for update in checkpoints:
            client_sampler = await client.create_sampling_client(model_path=saved[str(update)])
            await evaluate(
                update,
                test,
                CappedSampler(client_sampler),
                output,
                emit,
                rows,
                count=TEST_BOARDS_PER_SIZE,
            )
        summary = dict(status="completed", evaluated_updates=checkpoints)
        write_json(output / "summary.json", summary)
        emit("run_finished", summary=summary)
    except BaseException as error:
        emit("run_failed", reason=str(error) or type(error).__name__)
        raise


async def evaluate(update, test, sampler, output, emit, rows, *, count):
    """Take the first count boards of each size so every checkpoint sees the same puzzles."""
    boards = [board for pool in test.values() for board in pool[:count]]
    step = f"eval-{update:03d}"
    start = time.monotonic()
    groups = await collect(
        boards, EVAL_ATTEMPTS, sampler, output, step, update, emit, training=False
    )
    scores = {board.name: [game.reward for game in group] for board, group in groups.items()}

    for board, rewards in scores.items():
        emit(
            "board_scored", step=step, board=board, baseline=mean(reward == 1 for reward in rewards)
        )

    metrics = rollout_metrics(groups)
    metrics.update(evaluation_metrics(groups))
    metrics.update(timing_metrics(groups, start))
    row = dict(update=update, boards_per_size=count, metrics=metrics, boards=scores)
    rows.append(row)
    append(output / "evaluations.jsonl", **row)
    plot_evaluations(output, rows)
    emit("step_finished", step=step, metrics=metrics, policy_version=update)
    print(f"Evaluation {update} solved {metrics['rollout/solve_rate']:.1%}", flush=True)


def inference_settings() -> dict:
    """Keep the sampling policy and evaluation protocol consistent across checkpoints."""
    return dict(
        model=INKLING,
        effort=PipsAgent.inkling_effort,
        temperature=PipsAgent.temperature,
        train_sizes=list(TRAIN_SIZES),
        test_sizes=list(TEST_SIZES),
        concurrency=CONCURRENCY,
        eval_attempts=EVAL_ATTEMPTS,
        placement_response="compact",
        max_reasoning_tokens_per_game=REASONING_BUDGET,
        context_reserve=CONTEXT_RESERVE,
    )


def load_split(split, sizes, count):
    """Validate the whole split before allocating a training client."""
    folder = ROOT / "dataset" / split
    boards = {size: sorted(folder.glob(f"pips-{size:02d}-*")) for size in sizes}
    if any(len(group) != count for group in boards.values()):
        raise ValueError(
            f"Expected {count} {split} boards per size. "
            "Rebuild with uv run dataset/build_tasks.py"
        )
    return boards


# Shared by evaluation and training


async def collect(boards, attempts, sampler, output, step, update, emit, *, training):
    """Run attempts concurrently and return each board’s games in attempt order."""
    event = partial(emit, step=step)
    snapshots = {
        board.name: json.loads((board / "environment/board.json").read_text()) for board in boards
    }
    event(
        "step_started",
        phase="training" if training else "evaluation",
        policy_version=update,
        attempts=attempts,
        boards=snapshots,
    )

    # Numeric batch IDs and string evaluation IDs share the same trace.
    step_folder = f"step-{step:03d}" if training else step
    directory = output / step_folder / "trials"
    slots = asyncio.Semaphore(CONCURRENCY)
    tasks_by_board = {}
    async with asyncio.TaskGroup() as pool:
        for board in boards:
            tasks_by_board[board] = [
                pool.create_task(play(board, attempt, directory, sampler, slots, event, training))
                for attempt in range(1, attempts + 1)
            ]
    # Read the original task lists so a faster trial cannot change its attempt number.
    return {board: [task.result() for task in tasks] for board, tasks in tasks_by_board.items()}


async def play(board, number, directory, sampler, slots, event, training):
    """Harbor owns the environment and verifier. All games share one frozen policy."""
    emit = partial(event, board=board.name, attempt=number)
    name = f"{board.name}-{number:02d}"
    path = directory / name
    config = TrialConfig(
        task=TaskConfig(path=board),
        agent=AgentConfig(
            import_path="pips_agent:PipsAgent", model_name=INKLING, skip_model_parsing=True
        ),
        trial_name=name,
        trials_dir=directory,
    )

    # The concurrency limit includes Docker setup and teardown.
    async with slots:
        emit("attempt_started", trial_dir=str(path.relative_to(directory.parent.parent)))
        trial = await Trial.create(config)
        trial.agent.sampling_client = sampler
        trial.agent.trace_event = emit
        result = await trial.run()
        game = read_game(result, trial.paths.agent_dir, training)

    record_attempt(emit, path, game)
    return game


def record_attempt(emit, path: Path, game: Game) -> None:
    """Link the trace to files relative to this Harbor trial."""
    files = [
        "agent/trajectory.json",
        "agent/model-responses.jsonl",
        "agent/pips-agent.jsonl",
        "result.json",
    ]
    emit(
        "attempt_finished",
        status="excluded" if game.error else "scored",
        reason=game.error,
        reward=game.reward,
        placements=game.placements,
        dead_end=game.dead_end,
        truncated=game.truncated,
        reasoning_tokens=game.reasoning,
        reasoning_to_first_place=game.reasoning_to_first_place,
        forced_turns=game.forced_turns,
        forced_tokens=game.forced_tokens,
        generated_tokens=game.generated,
        files=[name for name in files if (path / name).exists()],
        frames=sorted(
            str(frame.relative_to(path)) for frame in path.glob("artifacts/board-trace/*/*.png")
        ),
    )


def read_game(result, agent_dir: Path, training: bool) -> Game:
    """Join the verifier reward to the exact tokens recorded in the Harbor trajectory."""
    # A full context can end a valid game. Keep it if the verifier scored it.
    error = result.exception_info
    context_full = (
        error is not None
        and error.exception_message == "The prompt fills the model's context window."
    )
    if error and not context_full:
        return Game(error=f"{error.exception_type}: {error.exception_message}")
    rewards = (
        result.verifier_result.rewards if result.reward_valid and result.verifier_result else {}
    )
    reward = (rewards or {}).get("reward")
    if reward not in (0, 1):
        return Game(error="Missing or invalid verifier reward")

    game = Game(reward=reward)
    trajectory = Trajectory.model_validate_json((agent_dir / "trajectory.json").read_bytes())
    model_steps = [step for step in trajectory.steps if step.llm_call_count]
    if not model_steps:
        return Game(error="No model turns")
    for step in model_steps:
        turn = step.metrics
        reply_ids = turn.completion_token_ids
        if not reply_ids or not turn.prompt_token_ids or len(turn.logprobs or []) != len(reply_ids):
            raise ValueError("Incomplete trajectory")
        if not all(map(math.isfinite, turn.logprobs)):
            raise ValueError("Nonfinite sampler log probabilities")
        injected = forced_count(turn)
        game.forced_tokens += injected
        game.forced_turns += int(injected > 0)
        game.generated += len(reply_ids) - injected
        game.reasoning += reasoning_tokens(reply_ids)
        count_placements(step, game)
        # Summing negative log probabilities lets us average by token across games.
        game.surprise -= math.fsum(turn.logprobs)
    game.truncated = (
        context_full or (model_steps[-1].metrics.extra or {}).get("stop_reason") == "length"
    )
    # Evaluation can release the long per-turn histories immediately.
    if training:
        game.turns = [step.metrics for step in model_steps]
    return game


def count_placements(step, game: Game) -> None:
    """Count moves the server accepted, including the move that caused a dead end."""
    calls = step.tool_calls or []
    if not calls:
        return
    results = {
        result.source_call_id: json.loads(result.content) for result in step.observation.results
    }
    for call in calls:
        if call.function_name != "pips_place":
            continue
        if game.placements == 0:
            game.reasoning_to_first_place = game.reasoning
        result = results[call.tool_call_id]
        if result.get("exit_code") == 0:
            game.placements += 1
            if "Dead end. This board has no valid completion." in result.get("stdout", ""):
                game.dead_end = True
                return


def forced_spans(turn):
    """Return [start, end) offsets of headers the sampler inserted in this reply."""
    return (turn.extra or {}).get("forced_spans", [])


def forced_count(turn):
    return sum(end - start for start, end in forced_spans(turn))


# Metrics and checkpoint comparison


def rollout_metrics(groups: dict[Path, list[Game]]) -> dict:
    """Summarize the original games before the trainer filters any boards."""
    games = [game for group in groups.values() for game in group]
    scored = [game for game in games if game.reward is not None]
    if not scored:
        raise RuntimeError("No games scored. Check the Harbor trial logs.")

    # The solve rate includes every scheduled attempt. Mean reward excludes
    # trials for which Harbor could not report a valid verifier score.
    wins = sum(game.reward for game in scored)
    generated_tokens = sum(game.generated for game in scored)
    forced_games = [game for game in scored if game.forced_turns]
    first_place = [
        game.reasoning_to_first_place
        for game in scored
        if game.reasoning_to_first_place is not None
    ]
    win_lengths = [game.generated for game in scored if game.reward]
    loss_lengths = [game.generated for game in scored if not game.reward]

    metrics = {
        "rollout/attempts_launched": len(games),
        "rollout/forced_turns": sum(game.forced_turns for game in scored),
        "rollout/forced_games": len(forced_games),
        "rollout/forced_wins": sum(game.reward for game in forced_games),
        "rollout/attempts_scored": len(scored),
        "rollout/excluded": len(games) - len(scored),
        "rollout/timeout_rate": mean("AgentTimeoutError" in (game.error or "") for game in games),
        "rollout/mean_reward": wins / len(scored),
        "rollout/solve_rate": wins / len(games),
        "rollout/dead_end_rate": mean(game.dead_end for game in scored),
        "rollout/zero_placement_rate": mean(game.placements == 0 for game in scored),
        "rollout/truncation_rate": mean(game.truncated for game in scored),
        "rollout/avg_generated_tokens_per_attempt": mean(game.generated for game in scored),
        "rollout/median_reasoning_to_first_place": median(first_place) if first_place else None,
        "rollout/generated_tokens_per_solve": generated_tokens / wins if wins else None,
        "rollout/mean_tokens_win": mean(win_lengths) if win_lengths else None,
        "rollout/mean_tokens_loss": mean(loss_lengths) if loss_lengths else None,
        "rollout/avg_reasoning_tokens": mean(game.reasoning for game in scored),
        "rollout/sampled_entropy_nats": sum(game.surprise for game in scored) / generated_tokens,
    }
    metrics["rollout/forced_game_rate"] = len(forced_games) / len(scored)
    metrics["rollout/forced_solve_rate"] = (
        mean(game.reward for game in forced_games) if forced_games else None
    )
    for budget in (16_000, 24_000, 32_000, 40_000, 50_000):
        metrics[f"rollout/solved_by_{budget}_reasoning"] = sum(
            game.reward == 1 and game.reasoning <= budget for game in scored
        ) / len(games)

    games_by_size = defaultdict(list)
    for board, attempts in groups.items():
        games_by_size[board_size(board)].extend(attempts)
    for size, attempts in sorted(games_by_size.items()):
        metrics[f"size/{size}/solve_rate"] = mean(game.reward == 1 for game in attempts)
    return metrics


def evaluation_metrics(groups: dict[Path, list[Game]]) -> dict:
    """Score all scheduled attempts, counting missing scores as losses."""
    metrics = {}
    # Every board is held out. "Seen" refers only to its domino count.
    cohorts = {
        "all": TEST_SIZES,
        "seen": TRAIN_SIZES,
        "unseen": set(TEST_SIZES) - set(TRAIN_SIZES),
    }
    for label, sizes in cohorts.items():
        boards = [games for board, games in groups.items() if board_size(board) in sizes]
        if not boards:
            continue
        if any(len(games) != EVAL_ATTEMPTS for games in boards):
            raise ValueError(f"Expected {EVAL_ATTEMPTS} evaluation attempts per board")
        # Track both coverage (at least one win) and consistency (all attempts won).
        wins_per_board = [sum(game.reward == 1 for game in games) for games in boards]
        prefix = f"eval/{label}"
        metrics[f"{prefix}/boards"] = len(boards)
        metrics[f"{prefix}/pass@1"] = mean(wins_per_board) / EVAL_ATTEMPTS
        metrics[f"{prefix}/pass@{EVAL_ATTEMPTS}"] = mean(wins > 0 for wins in wins_per_board)
        metrics[f"{prefix}/pass^{EVAL_ATTEMPTS}"] = mean(
            wins == EVAL_ATTEMPTS for wins in wins_per_board
        )

        # These cutoffs summarize completed games. A stricter cap during play
        # could change the moves and would require a separate experiment.
        winning_lengths = [game.reasoning for games in boards for game in games if game.reward == 1]
        for budget in REASONING_BUDGETS:
            metrics[f"{prefix}/solved_by_{budget}"] = sum(
                length <= budget for length in winning_lengths
            ) / (EVAL_ATTEMPTS * len(boards))
    return metrics


def board_size(board: Path) -> int:
    """Read the domino count from the task name, for example 14 from pips-14-099."""
    return int(board.name.split("-")[1])


def timing_metrics(groups, start):
    seconds = time.monotonic() - start
    attempts = sum(len(group) for group in groups.values())
    return {"time/seconds": seconds, "time/games_per_hour": 3600 * attempts / seconds}


def plot_evaluations(output, rows):
    """Refresh the in-progress run chart. Publication figures live in results/."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.subplots()
    for size in TEST_SIZES:
        if size not in TRAIN_SIZES:
            ax.axvspan(
                size - 1,
                size + 1,
                color="#e4f5f1",
                label="Test-only sizes" if not ax.patches else None,
            )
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


# Run files and live debugger


def start_trace(output, config, viewer, *, resume=None):
    """Create a fresh run directory and return a callback shared by its trials."""
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config)
    trace = output / "training-trace.jsonl"

    def record(event, **fields):
        append(trace, version=1, event=event, **fields)

    if resume is None:
        record("run_started", config=config)
    else:
        record("run_resumed", config=config, from_update=resume)
    if viewer:
        launch_debugger(trace)
    return record


def launch_debugger(trace):
    with (trace.parent / "debugger.log").open("w") as log:
        debugger = subprocess.Popen(
            [sys.executable, str(ROOT / "debugger/server.py"), str(trace), "--follow-parent"],
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
        )
        with debugger.stdout as ready:
            print("Training debugger", ready.readline().strip(), flush=True)


def write_json(path: Path, value) -> None:
    """Replace a manifest atomically so a concurrent reader always sees complete JSON."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def append(destination: Path, **record) -> None:
    """Record one timestamped event or metrics row as a single JSON line."""
    row = {"time": datetime.now(UTC).isoformat(), **record}
    with destination.open("a") as stream:
        print(json.dumps(row, allow_nan=False), file=stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--job", type=Path, required=True, help="Training folder with saved samplers"
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=FULL_EVAL_UPDATES,
        help="Saved update numbers (default: 0 100 225)",
    )
    parser.add_argument("--output", type=Path, help="Fresh folder for evaluation artifacts")
    parser.add_argument(
        "--no-debugger", "--no-viewer", action="store_true", help="Skip the local trace viewer"
    )
    args = parser.parse_args()
    output = args.output or args.job / "full-evaluation-3x"
    asyncio.run(
        full_evaluate(args.job.resolve(), output.resolve(), args.checkpoints, not args.no_debugger)
    )


if __name__ == "__main__":
    main()
