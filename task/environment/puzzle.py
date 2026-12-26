"""Find a legal way to fill the rest of a Pips board.

complete() fixes the moves already played. CP-SAT chooses one placement per
remaining tile, covers each empty cell once and enforces the region clues.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property

GRID_SIZE = 8  # Default for board files that omit "size".
MAX_PIPS = 6
SOLVER_TIMEOUT_SECONDS = 20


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
    """A zero-based tile index and the cells receiving its left and right values."""

    tile: int
    first: int
    second: int


@dataclass(frozen=True)
class Puzzle:
    """Cell indices run row by row through a square. Only cells in regions are playable."""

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


def add_tile_choices(model, puzzle, board, remaining_tiles, empty_cells):
    """Index each possible placement by tile and by the two cells it would fill."""
    choices = {}
    choices_by_cell = defaultdict(list)

    for tile in sorted(remaining_tiles):
        left, right = puzzle.tiles[tile]
        tile_choices = []
        for first in empty_cells:
            for second in puzzle.neighbors[first]:
                if board[second] is not None:
                    continue
                # Flipping a double gives the same placement. Encode it once.
                if left == right and first > second:
                    continue

                move = Placement(tile, first, second)
                selected = model.new_bool_var(f"tile_{tile}_at_{first}_{second}")
                choices[move] = selected
                tile_choices.append(selected)
                choices_by_cell[first].append((selected, left))
                choices_by_cell[second].append((selected, right))
        model.add_exactly_one(tile_choices)

    return choices, choices_by_cell


def add_cell_values(model, board, empty_cells, choices_by_cell):
    """Combine fixed pip counts and variables for cells still to be filled."""
    values = list(board)
    for cell in empty_cells:
        model.add_exactly_one(selected for selected, _ in choices_by_cell[cell])
        values[cell] = model.new_int_var(0, MAX_PIPS, f"pips_at_{cell}")
        # Exactly one Boolean is true, so only that tile half contributes.
        model.add(values[cell] == sum(selected * pips for selected, pips in choices_by_cell[cell]))

    return values


def add_region_clues(model, regions, values):
    for region in regions:
        pips = [values[cell] for cell in region.cells]
        match region.rule:
            case "sum =":
                model.add(sum(pips) == region.target)
            case "all equal":
                for value in pips[1:]:
                    model.add(value == pips[0])
            case "all different":
                model.add_all_different(pips)


def complete(
    puzzle: Puzzle,
    fixed: tuple[Placement, ...] = (),
    hint: tuple[Placement, ...] = (),
) -> tuple[Placement, ...] | None:
    """Return the remaining moves, () for a solved board, or None for a proven dead end.

    A timeout raises CompletionUndecided so the server can leave the board unchanged.
    """
    board: list[int | None] = [None] * (puzzle.size**2)
    remaining_tiles = set(range(len(puzzle.tiles)))
    for move in fixed:
        board[move.first], board[move.second] = puzzle.tiles[move.tile]
        remaining_tiles.remove(move.tile)

    # A violated clue proves a dead end without a solver call.
    if not all(region.feasible(board) for region in puzzle.regions):
        return None
    if not remaining_tiles:
        return ()

    # Checking completed boards and plotting results need only the puzzle rules.
    from ortools.sat.python import cp_model

    empty_cells = [cell for cell in puzzle.neighbors if board[cell] is None]
    model = cp_model.CpModel()
    choices, choices_by_cell = add_tile_choices(model, puzzle, board, remaining_tiles, empty_cells)
    values = add_cell_values(model, board, empty_cells, choices_by_cell)
    add_region_clues(model, puzzle.regions, values)

    # The server's previous solution is a hint. Only the played moves are binding.
    for move in hint:
        if move in choices:
            model.add_hint(choices[move], 1)

    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = SOLVER_TIMEOUT_SECONDS
    status = solver.solve(model)

    if status == cp_model.INFEASIBLE:
        return None
    # A timeout leaves feasibility open. The server can reject the request safely.
    if status == cp_model.UNKNOWN:
        raise CompletionUndecided("The solver could not certify that placement in time.")
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        raise RuntimeError(f"Invalid Pips solver model ({solver.status_name(status)}).")

    return tuple(move for move, selected in choices.items() if solver.boolean_value(selected))
