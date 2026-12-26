# /// script
# requires-python = ">=3.13"
# dependencies = ["ortools==9.15.6755"]
# ///
"""Build one Harbor task per puzzle in boards/{train,test}.jsonl.

First validate every puzzle and find a solution. Then copy task/ into each
split and add the puzzle's board.json and reference solution/solve.sh.
"""

import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from shutil import copytree, ignore_patterns

DATASET_DIR = Path(__file__).resolve().parent
TASK_DIR = DATASET_DIR.parent / "task"

# Use the same rules and cell labels as the two containers.
sys.path.insert(0, str(TASK_DIR / "environment"))

from pips import cell_name
from puzzle import MAX_PIPS, CompletionUndecided, Puzzle, complete

RULES = {"sum =", "all equal", "all different"}


def main() -> None:
    counts = Counter()
    for relative_path, (board_data, script) in prepare_tasks().items():
        write_task(DATASET_DIR / relative_path, board_data, script)
        counts[relative_path.parent] += 1

    for destination, count in counts.items():
        print(f"Built {count} tasks in {DATASET_DIR.name}/{destination}/")


def validate_puzzle(puzzle: Puzzle) -> None:
    """Catch malformed tiles, clues and cell assignments before invoking CP-SAT."""
    if type(puzzle.size) is not int or not 1 <= puzzle.size <= 26:
        raise ValueError("Board size must fit the A–Z row labels.")

    if not puzzle.tiles or any(
        len(tile) != 2
        or any(type(value) is not int or not 0 <= value <= MAX_PIPS for value in tile)
        for tile in puzzle.tiles
    ):
        raise ValueError("The tray needs dominoes with two integer values from 0 to 6.")

    cells = []
    for region in puzzle.regions:
        if not region.cells or any(
            type(cell) is not int or not 0 <= cell < puzzle.size**2 for cell in region.cells
        ):
            raise ValueError("Each region needs valid cell indexes inside the board.")
        if region.rule not in RULES or (region.rule == "sum =" and type(region.target) is not int):
            raise ValueError("Use all equal, all different, or an exact integer sum.")
        cells.extend(region.cells)
    if len(set(cells)) != len(cells) or len(cells) != 2 * len(puzzle.tiles):
        raise ValueError("Each playable cell must belong to one region, with two cells per tile.")


def solve_script(board_data: bytes) -> str:
    """Turn a complete solution into CLI commands Harbor can replay."""
    puzzle = Puzzle.from_dict(json.loads(board_data))
    validate_puzzle(puzzle)
    moves = complete(puzzle)
    if moves is None:
        raise ValueError("The board has no solution.")

    lines = ["#!/bin/sh", "set -eu", ""]
    for move in moves:
        first = cell_name(move.first, puzzle.size)
        second = cell_name(move.second, puzzle.size)
        lines.append(f"pips place T{move.tile + 1} {first} {second}")
    return "\n".join(lines) + "\n"


def task_boards() -> Iterator[tuple[Path, bytes]]:
    """Yield the split-relative task path and the JSON to copy into its game server."""
    boards_dir = DATASET_DIR / "boards"
    for split in ("train", "test"):
        manifest = boards_dir / f"{split}.jsonl"

        for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
            try:
                entry = json.loads(line)
                name = entry["name"]
                if not re.fullmatch(r"pips-(?:[0-9]+|easy|medium|hard)-[0-9]+", name):
                    raise ValueError(f"Invalid task name {name!r}.")
                board = entry["board"]
                if "dominoes" in entry and entry["dominoes"] != len(board["tiles"]):
                    raise ValueError("The declared domino count must match the tray.")
                board_data = json.dumps(board, indent=2) + "\n"
            except (KeyError, TypeError, ValueError) as error:
                raise SystemExit(f"{manifest.name}:{line_number}: {error}") from error
            yield Path(split) / name, board_data.encode("utf-8")


def prepare_tasks() -> dict[Path, tuple[bytes, str]]:
    """Check both splits before writing anything, including duplicate IDs across splits."""
    tasks = {}
    seen_names = set()
    for relative_path, board_data in task_boards():
        if relative_path.name in seen_names:
            raise SystemExit(f"Duplicate task name: {relative_path.name}")
        seen_names.add(relative_path.name)
        try:
            tasks[relative_path] = (board_data, solve_script(board_data))
        except (KeyError, TypeError, ValueError, CompletionUndecided) as error:
            raise SystemExit(f"{relative_path}: {error}") from error

    if not tasks:
        raise SystemExit("No board files found in dataset/boards/.")

    return tasks


def write_task(task_dir: Path, board_data: bytes, script: str) -> None:
    copytree(
        TASK_DIR,
        task_dir,
        dirs_exist_ok=True,
        ignore=ignore_patterns("__pycache__", ".DS_Store"),
    )
    (task_dir / "environment/board.json").write_bytes(board_data)
    solve_path = task_dir / "solution/solve.sh"
    solve_path.parent.mkdir(exist_ok=True)
    solve_path.write_text(script, encoding="utf-8")
    solve_path.chmod(0o755)


if __name__ == "__main__":
    main()
