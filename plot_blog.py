"""Run 'uv run plot_blog.py' to rebuild the charts and refresh notebook attachments."""

import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/evaluation"
ASSETS = ROOT / "assets"
ATTEMPTS = 3
BLUE, TEAL, ORANGE = "#3C6DDD", "#078878", "#D06132"
CHECKPOINTS = {
    0: ("Baseline", BLUE, "^--"),
    100: ("Update 100", ORANGE, "o-."),
    225: ("Update 225", TEAL, "s-"),
}
TEXT = "#697788"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 16,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.labelsize": 17,
    "axes.labelpad": 9,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "lines.linewidth": 3,
    "lines.markersize": 9,
    "legend.frameon": False,
}


def refresh_attachments():
    """Keep the notebook portable when copied to personal-site without assets/."""
    path = ROOT / "blog.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assets = {asset.name: asset for asset in ASSETS.glob("*.png")}
    changed = False
    for cell in notebook["cells"]:
        for name, data in cell.get("attachments", {}).items():
            if name not in assets:
                continue
            encoded = base64.b64encode(assets[name].read_bytes()).decode("ascii")
            if data.get("image/png") != encoded:
                data["image/png"] = encoded
                changed = True
    if changed:
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"Updated images in {path}")


def load_scores(update):
    """Select a checkpoint by update number, regardless of file order."""
    with (DATA / "verified-evaluations.jsonl").open() as file:
        evaluation = next(row for row in map(json.loads, file) if row["update"] == update)
    scores = evaluation["boards"]
    for board, attempts in scores.items():
        if len(attempts) != ATTEMPTS or not set(attempts) <= {0, 1}:
            raise ValueError(f"Expected three binary scores for {board}")
    recorded = tuple(
        evaluation["metrics"][f"eval/all/{name}"] for name in ("pass@1", "pass@3", "pass^3")
    )
    if pass_rates(scores.values()) != recorded:
        raise ValueError("The computed pass rates differ from the recorded evaluation")
    return scores


def pass_rates(scores):
    """Keep attempts grouped by board so we can measure consistency."""
    wins = [sum(attempts) for attempts in scores]
    return (
        mean(wins) / ATTEMPTS,  # pass@1 estimates single-game success.
        mean(count > 0 for count in wins),  # pass@3 requires at least one win.
        mean(count == ATTEMPTS for count in wins),  # pass^3 requires all three wins.
    )


def board_size(name):
    # Task IDs have the form pips-14-201.
    return int(name.split("-")[1])


def create_chart(title, ticks, ylabel, xlabel="Dominoes per board"):
    """Use the same 16:9 layout for all charts."""
    fig, ax = plt.subplots(figsize=(10, 5.625))
    fig.subplots_adjust(left=0.155, right=0.97, top=0.752, bottom=0.185)
    fig.suptitle(title, x=ax.get_position().x0, y=0.975, ha="left", fontsize=21)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style_axis(ax, ticks)
    return fig, ax


def style_axis(ax, ticks):
    ax.set_xticks(ticks)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="y", color=TEXT, alpha=0.27, linewidth=0.8)


def save_chart(fig, ax, filename):
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="center left",
            bbox_to_anchor=(ax.get_position().x0, 0.815),
            borderaxespad=0,
            borderpad=0,
            ncols=3,
            columnspacing=1.5,
            handletextpad=0.6,
            fontsize=17,
        )

    ASSETS.mkdir(exist_ok=True)
    output = ASSETS / filename
    fig.savefig(output, dpi=200, transparent=True)
    plt.close(fig)
    print(f"Saved {output}")


def pass_rates_by_size(scores):
    by_size = defaultdict(list)
    for board, attempts in scores.items():
        by_size[board_size(board)].append(attempts)
    sizes = sorted(by_size)
    single, any_win, all_wins = zip(*(pass_rates(by_size[size]) for size in sizes))

    return sizes, (single, any_win, all_wins)


def plot_pass_rates(scores):
    sizes, (single, any_win, all_wins) = pass_rates_by_size(scores)
    fig, ax = create_chart("Baseline model pass rate by board size", sizes, "Pass rate")
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(-0.05, 1.05)
    ax.plot(sizes, single, "o-", color=BLUE, label="pass@1")
    ax.plot(sizes, any_win, "s--", color=TEAL, label="pass@3")
    ax.plot(sizes, all_wins, "^-.", color=ORANGE, label="pass³")
    save_chart(fig, ax, "pips-baseline.png")


def load_reasoning(scores, filename):
    """Check each game's step counts against its saved total and verified outcome."""
    expected = {
        (board, attempt): reward
        for board, rewards in scores.items()
        for attempt, reward in enumerate(rewards, start=1)
    }
    games = []
    with (DATA / filename).open() as file:
        for row in csv.DictReader(file):
            board = row["board"]
            key = board, int(row["attempt"])
            solved = row["outcome"] == "solved"
            if expected.pop(key, None) != solved:
                raise ValueError(f"Unexpected, duplicate or inconsistent game: {key}")
            counts = json.loads(row["reasoning_by_step"])
            if not counts or sum(counts) != int(row["reasoning_tokens"]):
                raise ValueError(f"Step counts disagree with game total: {key}")
            games.append((board_size(board), solved, counts))
    if expected:
        raise ValueError(f"Missing reasoning counts for {len(expected)} games")

    return games


def reasoning_by_size(games):
    wins = defaultdict(list)
    losses = defaultdict(list)
    for size, solved, counts in games:
        group = wins if solved else losses
        group[size].append(sum(counts))

    sizes = sorted(wins.keys() | losses.keys())
    # Each game has equal weight, even when a size has many more losses than wins.
    overall = [mean(wins[size] + losses[size]) for size in sizes]
    won = [mean(wins[size]) if wins[size] else None for size in sizes]
    lost = [mean(losses[size]) if losses[size] else None for size in sizes]

    return sizes, (overall, won, lost)


def plot_reasoning_tokens(games):
    sizes, (overall, won, lost) = reasoning_by_size(games)
    fig, ax = create_chart(
        "Baseline model average reasoning tokens by board size", sizes, "Reasoning tokens"
    )
    ax.set_ylim(0, 50_000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
    ax.plot(sizes, overall, "o-", color=BLUE, label="All games")
    ax.plot(sizes, won, "s--", color=TEAL, label="Wins")
    ax.plot(sizes, lost, "^-.", color=ORANGE, label="Losses")
    save_chart(fig, ax, "pips-baseline-tokens-by-size.png")


def reasoning_by_step(games):
    """A step is one model response, including the initial call to pips_show."""
    by_step = defaultdict(list)
    for _, _, counts in games:
        # Include real zero-token turns, but never pad a finished game with zeros.
        for step, tokens in enumerate(counts, start=1):
            by_step[step].append(tokens)

    steps = sorted(by_step)
    averages = [mean(by_step[step]) for step in steps]
    return steps, averages


def plot_reasoning_by_step(games):
    steps, averages = reasoning_by_step(games)
    fig, ax = create_chart(
        "Baseline model average reasoning tokens by agent step",
        [1, *steps[1::2]],
        "Reasoning tokens",
        xlabel="Agent step",
    )
    fig.subplots_adjust(top=0.89, bottom=0.235)
    fig.text(
        ax.get_position().x0, 0.03,
        "Each bar is the average reasoning tokens of all the trials that reached that step",
        ha="left", va="bottom", fontsize=13.5,
    )
    ax.set_axisbelow(True)
    ax.set_xlim(0.4, steps[-1] + 0.6)
    ax.bar(steps, averages, width=0.72, color=BLUE)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
    ax.set_ylim(0, 22_000)
    ax.annotate(
        f"{averages[1]:,.0f} tokens", (2, averages[1]),
        xytext=(19, -16), textcoords="offset points", va="center", color=BLUE,
    )

    save_chart(fig, ax, "pips-baseline-tokens-by-step.png")


def plot_checkpoint(ax, sizes, values, update):
    """An open circle keeps update 100 visible where the checkpoints overlap."""
    label, color, style = CHECKPOINTS[update]
    ax.plot(
        sizes, values, style, color=color, label=label,
        markersize=12 if update == 100 else 7,
        markerfacecolor="none" if update == 100 else color,
        markeredgewidth=1.8,
    )


def plot_pass_comparison(scores):
    """Compare the three checkpoints separately for each definition of success."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(10, 5.625))
    fig.subplots_adjust(left=0.135, right=0.97, top=0.66, bottom=0.185, wspace=0.16)
    fig.suptitle("Pass rates by board size", x=0.135, y=0.975, ha="left", fontsize=21)

    for update in CHECKPOINTS:
        sizes, rates = pass_rates_by_size(scores[update])
        for ax, values in zip(axes, rates, strict=True):
            plot_checkpoint(ax, sizes, values, update)

    for ax, metric in zip(axes, ("pass@1", "pass@3", "pass³"), strict=True):
        style_axis(ax, sizes)
        ax.set_title(metric, fontsize=17, pad=10)
        ax.tick_params(axis="x", labelsize=14)
        ax.margins(x=0.08)

    axes[1].set_xlabel("Dominoes per board")
    axes[0].set_ylabel("Pass rate")
    axes[0].set_ylim(-0.06, 1.06)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save_chart(fig, axes[0], "pips-comparison.png")


def plot_reasoning_comparison(games):
    """Average all attempts together at each board size."""
    sizes = sorted({size for size, _, _ in games[0]})
    fig, ax = create_chart("Average reasoning tokens by board size", sizes, "Reasoning tokens")
    for update in CHECKPOINTS:
        _, (overall, _, _) = reasoning_by_size(games[update])
        plot_checkpoint(ax, sizes, overall, update)

    ax.set_ylim(0, 50_000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
    save_chart(fig, ax, "pips-comparison-tokens-by-size.png")


def plot_step_comparison(games):
    """Use the games that reached each step for that checkpoint's mean."""
    last_step = max(len(counts) for trials in games.values() for _, _, counts in trials)
    fig, ax = create_chart(
        "Average reasoning tokens by agent step",
        [1, *range(2, last_step + 1, 2)],
        "Reasoning tokens",
        xlabel="Agent step",
    )
    fig.subplots_adjust(bottom=0.24)
    ax.set_axisbelow(True)
    ax.set_xlim(0.4, last_step + 0.6)
    ax.set_yticks(range(0, 31_000, 5_000))
    ax.set_ylim(0, 32_000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))

    for index, update in enumerate(CHECKPOINTS):
        label, color, _ = CHECKPOINTS[update]
        steps, averages = reasoning_by_step(games[update])
        offset = (index - 1) * 0.28
        ax.bar([step + offset for step in steps], averages, width=0.27, color=color, label=label)
        ax.text(3, averages[1], f"{averages[1]:,.0f}", color=color, va="center")

    fig.text(
        ax.get_position().x0, 0.03,
        "Each bar averages the games that reached that step.",
        va="bottom", fontsize=13.5,
    )
    save_chart(fig, ax, "pips-comparison-tokens-by-step.png")


def plot_training_curve(steps, values, title, ylabel, color):
    """Overlay a trailing mean on the raw batch values, starting at the first full window."""
    window = 20
    smoothed = [mean(values[end - window : end]) for end in range(window, len(values) + 1)]
    ticks = [steps[0], *range(25, steps[-1] + 1, 25)]
    fig, ax = create_chart(title, ticks, ylabel, xlabel="Training step")
    ax.set_xlim(steps[0], steps[-1])
    ax.plot(steps, values, color=color, alpha=0.32, linewidth=1.6, label="Batch mean")
    ax.plot(steps[window - 1 :], smoothed, color=color, label=f"{window}-step moving average")
    return fig, ax


def plot_training_metrics():
    # Each logged step covers 24 games before filtering, even if the optimizer skipped it.
    with (ROOT / "results/training/metrics.jsonl").open() as file:
        batches = [json.loads(line) for line in file if line.strip()]

    steps = [batch["step"] for batch in batches]
    rewards = [batch["rollout/mean_reward"] for batch in batches]
    reasoning = [batch["rollout/avg_reasoning_tokens"] for batch in batches]

    fig, ax = plot_training_curve(
        steps, rewards, "Training reward by training step", "Mean reward", BLUE
    )
    ax.set_yticks([percent / 100 for percent in range(0, 101, 10)])
    ax.set_ylim(-0.02, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save_chart(fig, ax, "pips-training-reward.png")

    fig, ax = plot_training_curve(
        steps, reasoning, "Average reasoning tokens by training step", "Tokens per game", TEAL
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k"))
    save_chart(fig, ax, "pips-training-reasoning-tokens.png")


if __name__ == "__main__":
    scores = {update: load_scores(update) for update in CHECKPOINTS}
    if any(group.keys() != scores[0].keys() for group in scores.values()):
        raise ValueError("All evaluations must cover the same held-out boards")

    games = {}
    for update in CHECKPOINTS:
        name = "baseline" if update == 0 else f"update-{update}"
        games[update] = load_reasoning(scores[update], f"{name}-diagnostics.csv")

    with plt.rc_context(STYLE):
        plot_pass_rates(scores[0])
        plot_reasoning_tokens(games[0])
        plot_reasoning_by_step(games[0])
        plot_training_metrics()
        plot_pass_comparison(scores)
        plot_reasoning_comparison(games)
        plot_step_comparison(games)
    refresh_attachments()
