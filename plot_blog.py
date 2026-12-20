"""Run 'uv run plot_blog.py' to rebuild the baseline charts from saved results."""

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


def load_baseline():
    """Select the base model by update number, regardless of file order."""
    with (DATA / "verified-evaluations.jsonl").open() as file:
        baseline = next(row for row in map(json.loads, file) if row["update"] == 0)
    scores = baseline["boards"]
    for board, attempts in scores.items():
        if len(attempts) != ATTEMPTS or not set(attempts) <= {0, 1}:
            raise ValueError(f"Expected three binary scores for {board}")
    recorded = tuple(
        baseline["metrics"][f"eval/all/{name}"] for name in ("pass@1", "pass@3", "pass^3")
    )
    if pass_rates(scores.values()) != recorded:
        raise ValueError("The computed pass rates differ from the recorded baseline")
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
    ax.set_xticks(ticks)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis="y", color=TEXT, alpha=0.27, linewidth=0.8)
    return fig, ax


def save_chart(fig, ax, filename):
    if ax.get_legend_handles_labels()[0]:
        fig.legend(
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


def plot_pass_rates(scores):
    by_size = defaultdict(list)
    for board, attempts in scores.items():
        by_size[board_size(board)].append(attempts)
    sizes = sorted(by_size)
    single, any_win, all_wins = zip(*(pass_rates(by_size[size]) for size in sizes))

    fig, ax = create_chart("Baseline model pass rate by board size", sizes, "Pass rate")
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(-0.05, 1.05)
    ax.plot(sizes, single, "o-", color=BLUE, label="pass@1")
    ax.plot(sizes, any_win, "s--", color=TEAL, label="pass@3")
    ax.plot(sizes, all_wins, "^-.", color=ORANGE, label="pass³")
    save_chart(fig, ax, "pips-baseline.png")


def load_reasoning(scores):
    """Check each game's step counts against its saved total and verified outcome."""
    expected = {
        (board, attempt): reward
        for board, rewards in scores.items()
        for attempt, reward in enumerate(rewards, start=1)
    }
    games = []
    with (DATA / "baseline-diagnostics.csv").open() as file:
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


def plot_reasoning_tokens(games):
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

    fig, ax = create_chart(
        "Baseline model average reasoning tokens by board size", sizes, "Reasoning tokens"
    )
    ax.set_ylim(0, 50_000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n / 1000:g}k" if n else "0"))
    ax.plot(sizes, overall, "o-", color=BLUE, label="All games")
    ax.plot(sizes, won, "s--", color=TEAL, label="Wins")
    ax.plot(sizes, lost, "^-.", color=ORANGE, label="Losses")
    save_chart(fig, ax, "pips-baseline-tokens-by-size.png")


def plot_reasoning_by_step(games):
    """A step is one model response, including the initial call to pips_show."""
    by_step = defaultdict(list)
    for _, _, counts in games:
        # Include real zero-token turns, but never pad a finished game with zeros.
        for step, tokens in enumerate(counts, start=1):
            by_step[step].append(tokens)

    steps = sorted(by_step)
    averages = [mean(by_step[step]) for step in steps]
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


if __name__ == "__main__":
    scores = load_baseline()
    games = load_reasoning(scores)
    with plt.rc_context(STYLE):
        plot_pass_rates(scores)
        plot_reasoning_tokens(games)
        plot_reasoning_by_step(games)
