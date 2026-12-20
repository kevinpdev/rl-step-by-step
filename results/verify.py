# /// script
# requires-python = ">=3.13"
# dependencies = ["ortools==9.15.6755", "pillow==12.2.0"]
# ///
"""Recheck the 14 missing verifier scores and the published evaluation counts offline."""

import json
import sys
from pathlib import Path
from statistics import mean

# Reuse the exact game rules that powered the Docker server.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "dataset/generator/template/environment")
)

from game_server import Game
from pips import parse_cell, parse_tile
from puzzle import Placement, Puzzle, complete

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evaluation"
GENERATOR = ROOT.parent / "dataset/generator"
CHECKPOINTS = [0, 100, 225]
GAMES_PER_BOARD = 3
VERIFIER_TIMEOUTS = 14


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def replay_timeouts(puzzles: dict) -> dict:
    """Reapply the original tool arguments without sampling new moves."""
    moves_by_trial = {row["trial"]: row["moves"] for row in read_rows(DATA / "moves.jsonl")}
    recovered = {}
    for record in json.loads((DATA / "replayed-verifiers.json").read_text()):
        trial = record["trial"]
        puzzle = Puzzle.from_dict(puzzles[record["board"]])
        game = Game(puzzle, complete(puzzle))
        for move in moves_by_trial.pop(trial):
            placement = Placement(
                parse_tile(move["tile"], len(puzzle.tiles)),
                parse_cell(move["first_cell"], puzzle.size),
                parse_cell(move["second_cell"], puzzle.size),
            )
            game.place(placement)

        state = game.snapshot()
        if not state["finished"] or state["reward"] != record["reward"]:
            raise ValueError(f"Replayed outcome differs for {trial}")
        recovered[record["update"], trial] = state["reward"]

    if moves_by_trial or len(recovered) != VERIFIER_TIMEOUTS:
        raise ValueError("The saved moves and verifier timeouts do not match")
    return recovered


def verify_checkpoint(original, verified, recovered, puzzles):
    """Match each attempt, then check solve rate, coverage and consistency."""
    update = original["update"]
    if (
        original["boards"].keys() != verified["boards"].keys()
        or original["boards"].keys() != puzzles.keys()
    ):
        raise ValueError(f"Board set differs at update {update}")

    wins_per_board = []
    for board, scores in original["boards"].items():
        if len(scores) != GAMES_PER_BOARD:
            raise ValueError(f"Unexpected attempt count for {board}")
        # Replace only missing scores. Popping each recovery ensures it is used once.
        for index, reward in enumerate(scores):
            if reward is None:
                trial = f"{board}-{index + 1:02d}"
                scores[index] = recovered.pop((update, trial))
        if scores != verified["boards"][board]:
            raise ValueError(f"Score mismatch on {board} at update {update}")
        wins_per_board.append(sum(scores))

    expected = {
        "eval/all/pass@1": mean(wins_per_board) / GAMES_PER_BOARD,
        "eval/all/pass@3": mean(wins > 0 for wins in wins_per_board),
        "eval/all/pass^3": mean(wins == GAMES_PER_BOARD for wins in wins_per_board),
    }
    for metric, value in expected.items():
        if verified["metrics"][metric] != value:
            raise ValueError(f"{metric} differs at update {update}")

    attempts = len(puzzles) * GAMES_PER_BOARD
    print(f"Update {update} · {sum(wins_per_board):.0f}/{attempts} games solved")


def main() -> None:
    puzzles = {row["name"]: row["board"] for row in read_rows(GENERATOR / "boards/test.jsonl")}
    recovered = replay_timeouts(puzzles)
    raw = read_rows(DATA / "evaluations.jsonl")
    verified = read_rows(DATA / "verified-evaluations.jsonl")
    for records in (raw, verified):
        if [row["update"] for row in records] != CHECKPOINTS:
            raise ValueError("Unexpected evaluation checkpoints")
    for original, final in zip(raw, verified, strict=True):
        verify_checkpoint(original, final, recovered, puzzles)
    if recovered:
        raise ValueError("Some replayed scores were never used")


if __name__ == "__main__":
    main()
