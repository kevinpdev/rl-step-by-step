"""Board data and the search for a legal completion."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

from ortools.sat.python import cp_model


GRID_SIZE = 8  # Default for board files that omit "size".
MAX_PIPS = 6


@dataclass(frozen=True)
class Region:
    cells: tuple[int, ...]
    rule: str
    target: int | None = None

    def feasible(self, board: list[int | None]) -> bool:
        """Check whether the pips already in this region could satisfy its clue."""
        placed = [board[cell] for cell in self.cells if board[cell] is not None]
        match self.rule:
            case "all equal":
                return len(set(placed)) <= 1
            case "all different":
                return len(set(placed)) == len(placed)
            case "sum =":
                assert self.target is not None
                total = sum(placed)
                empty_cells = len(self.cells) - len(placed)
                return total <= self.target <= total + MAX_PIPS * empty_cells
            case _:
                raise ValueError(f"Unknown region rule {self.rule!r}")


@dataclass(frozen=True)
class Placement:
    tile: int
    first: int
    second: int


@dataclass(frozen=True)
class Puzzle:
    tiles: tuple[tuple[int, int], ...]
    regions: tuple[Region, ...]
    size: int = GRID_SIZE

    @cached_property
    def neighbors(self) -> dict[int, tuple[int, ...]]:
        """Map each playable cell to the playable cells sharing an edge."""
        cells = {cell for region in self.regions for cell in region.cells}
        neighbors = {}
        for cell in sorted(cells):
            row, column = divmod(cell, self.size)
            adjacent = []
            for row_offset, column_offset in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                neighbor_row = row + row_offset
                neighbor_column = column + column_offset
                if not (0 <= neighbor_row < self.size and 0 <= neighbor_column < self.size):
                    continue
                neighbor = neighbor_row * self.size + neighbor_column
                if neighbor in cells:
                    adjacent.append(neighbor)
            neighbors[cell] = tuple(adjacent)
        return neighbors

    @classmethod
    def from_dict(cls, data: dict) -> "Puzzle":
        tiles = tuple(tuple(tile) for tile in data["tiles"])
        regions = tuple(
            Region(tuple(region["cells"]), region["rule"], region["target"])
            for region in data["regions"]
        )
        return cls(tiles, regions, data.get("size", GRID_SIZE))


class CompletionUndecided(Exception):
    """The solver did not determine whether the position can be completed."""


def complete(
    puzzle: Puzzle,
    fixed: tuple[Placement, ...] = (),
    hint: tuple[Placement, ...] = (),
) -> tuple[Placement, ...] | None:
    """Find moves for the remaining tiles, or return None if none can finish the board."""
    board: list[int | None] = [None] * (puzzle.size**2)
    remaining_tiles = set(range(len(puzzle.tiles)))
    for move in fixed:
        board[move.first], board[move.second] = puzzle.tiles[move.tile]
        remaining_tiles.remove(move.tile)

    if not all(region.feasible(board) for region in puzzle.regions):
        return None
    if not remaining_tiles:
        return ()

    empty_cells = [cell for cell in puzzle.neighbors if board[cell] is None]
    model = cp_model.CpModel()
    choices = {}
    cover = defaultdict(list)

    # A Boolean marks each way of placing a specific tile on two empty cells.
    for tile in sorted(remaining_tiles):
        left, right = puzzle.tiles[tile]
        tile_choices = []
        for first in empty_cells:
            for second in puzzle.neighbors[first]:
                if board[second] is not None:
                    continue
                if left == right and first > second:
                    continue

                move = Placement(tile, first, second)
                selected = model.new_bool_var(f"tile_{tile}_at_{first}_{second}")
                choices[move] = selected
                tile_choices.append(selected)
                cover[first].append((selected, left))
                cover[second].append((selected, right))
        model.add_exactly_one(tile_choices)

    # Every empty cell is covered once and takes the pips of its selected tile half.
    values = list(board)
    for cell in empty_cells:
        model.add_exactly_one(selected for selected, _ in cover[cell])
        values[cell] = model.new_int_var(0, MAX_PIPS, f"pips_at_{cell}")
        model.add(values[cell] == sum(selected * pips for selected, pips in cover[cell]))

    for region in puzzle.regions:
        pips = [values[cell] for cell in region.cells]
        match region.rule:
            case "sum =":
                model.add(sum(pips) == region.target)
            case "all equal":
                for value in pips[1:]:
                    model.add(value == pips[0])
            case "all different":
                model.add_all_different(pips)

    # Reuse parts of the previous plan when those moves are still available.
    for move in hint:
        if move in choices:
            model.add_hint(choices[move], 1)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 20
    status = solver.solve(model)

    if status == cp_model.INFEASIBLE:
        return None
    if status == cp_model.UNKNOWN:
        raise CompletionUndecided("The solver could not certify that placement in time.")
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        raise RuntimeError(f"Invalid Pips solver model ({solver.status_name(status)}).")

    return tuple(move for move, selected in choices.items() if solver.boolean_value(selected))
