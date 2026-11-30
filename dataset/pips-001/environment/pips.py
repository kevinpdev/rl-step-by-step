#!/usr/bin/env python3
"""Command-line client for viewing the Pips board and placing a tile."""

import argparse
import json
import re
from contextlib import suppress
from urllib.error import HTTPError
from urllib.request import Request, urlopen


GAME_URL = "http://pips:8775"
GRID_SIZE = 8
TILE_COUNT = GRID_SIZE**2 // 2


def cell_name(index: int, size: int = GRID_SIZE) -> str:
    row, column = divmod(index, size)
    return f"{chr(ord('A') + row)}{column + 1}"


def parse_cell(value: str, size: int = GRID_SIZE) -> int:
    value = value.upper()
    if re.fullmatch(r"[A-Z][1-9][0-9]?", value):
        row = ord(value[0]) - ord("A")
        column = int(value[1:]) - 1
        if row < size and column < size:
            return row * size + column

    last_cell = cell_name(size**2 - 1, size)
    raise argparse.ArgumentTypeError(f"Use a cell from A1 through {last_cell}.")


def parse_tile(value: str, tile_count: int = TILE_COUNT) -> int:
    if re.fullmatch(r"T[1-9][0-9]{0,2}", value.upper()):
        tile_number = int(value[1:])
        if tile_number <= tile_count:
            return tile_number - 1

    raise argparse.ArgumentTypeError(f"Use a tile from T1 through T{tile_count}.")


def get_state(
    placement: dict[str, int] | None = None, *, trace_action: str | None = None
) -> dict:
    if placement is None:
        headers = {"X-Pips-Trace": trace_action} if trace_action else {}
        request = Request(f"{GAME_URL}/state", headers=headers)
    else:
        request = Request(
            f"{GAME_URL}/place",
            method="POST",
            data=json.dumps(placement).encode(),
            headers={"Content-Type": "application/json"},
        )

    with urlopen(request, timeout=30) as response:
        return json.load(response)


def print_grid(cell_labels: dict[int, str], size: int) -> None:
    column_width = max(map(len, cell_labels.values()), default=6) + 2
    columns = "".join(f"{column:^{column_width}}" for column in range(1, size + 1))
    print(f"    {columns.rstrip()}")
    for row in range(size):
        start = row * size
        labels = [cell_labels.get(cell, "--") for cell in range(start, start + size)]
        formatted_row = "".join(f"{label:^{column_width}}" for label in labels)
        row_letter = chr(ord("A") + row)
        print(f"{row_letter}   {formatted_row.rstrip()}")


def print_tile_rows(tiles: list[str], per_row: int) -> None:
    for start in range(0, len(tiles), per_row):
        print("  " + "   ".join(tiles[start : start + per_row]))


def print_board(state: dict) -> None:
    size = state["size"]
    regions = state["regions"]
    tiles = state["tiles"]

    region_at = {
        cell: number
        for number, region in enumerate(regions, start=1)
        for cell in region["cells"]
    }
    pips_at = {}
    placed_tiles = set()
    placed_labels = []
    for move in state["placements"]:
        tile = move["tile"]
        first = move["first"]
        second = move["second"]
        left, right = tiles[tile]
        pips_at[first] = left
        pips_at[second] = right
        placed_tiles.add(tile)
        placed_labels.append(
            f"T{tile + 1} {cell_name(first, size)}={left} {cell_name(second, size)}={right}"
        )

    cell_labels = {
        cell: f"[R{region} {pips_at.get(cell, '.')}]" for cell, region in region_at.items()
    }
    print("Board")
    print_grid(cell_labels, size)

    print("\nBoard legend")
    print("  [R1 .] empty in region R1   [R1 2] two pips in R1   -- outside the board")

    print("\nRegion clues")
    region_clues = []
    for number, region in enumerate(regions, start=1):
        coordinates = ", ".join(cell_name(cell, size) for cell in region["cells"])
        clue = region["rule"]
        target = region["target"]
        if target is not None:
            clue += f" {target}"
        region_clues.append((f"R{number} ({coordinates})", clue))

    heading = "Region (coordinates)"
    label_width = max([len(heading)] + [len(label) for label, _ in region_clues])
    print(f"  {heading:<{label_width}}  Clue")
    for label, clue in region_clues:
        print(f"  {label:<{label_width}}  {clue}")

    remaining_tiles = [
        f"T{tile + 1} {left}|{right}"
        for tile, (left, right) in enumerate(tiles)
        if tile not in placed_tiles
    ]
    print("\nAvailable tiles")
    print_tile_rows(remaining_tiles or ["None"], per_row=8)
    if placed_labels:
        print("\nPlaced tiles")
        print_tile_rows(placed_labels, per_row=4)

    if state["solved"]:
        print("\nSolved!")
    elif state["finished"]:
        print("\nDead end. This board has no valid completion.")
    if state["finished"]:
        print(state["message"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the board or place one domino.")
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("show", help="Show the board, clues, and remaining tiles.")
    place = commands.add_parser("place", help="Place one domino.")
    place.add_argument("tile")
    place.add_argument("first")
    place.add_argument("second")
    args = parser.parse_args()

    try:
        state = get_state(trace_action="show" if args.action != "place" else None)
        if args.action == "place":
            size = state["size"]
            move = {
                "tile": parse_tile(args.tile, len(state["tiles"])),
                "first": parse_cell(args.first, size),
                "second": parse_cell(args.second, size),
            }
            state = get_state(move)
        print_board(state)
    except argparse.ArgumentTypeError as error:
        with suppress(OSError):
            get_state(trace_action="invalid-placement")
        place.error(str(error))
    except HTTPError as error:
        parser.exit(1, f"{json.load(error)['error']}\n")


if __name__ == "__main__":
    main()
