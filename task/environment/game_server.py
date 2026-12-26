"""Run one Harbor trial's puzzle in the game container.

GET /state shows the public board and reward. POST /place commits a legal
move. The server keeps a possible solution private to check the next move.
"""

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from board_trace import BoardTrace
from puzzle import CompletionUndecided, Placement, Puzzle, complete

GAME_OVER_MESSAGE = (
    "Game over. End your turn now with a brief final response. Make no more tool calls."
)


class Game:
    """Remember one way to finish the board so matching moves need no new search."""

    def __init__(self, puzzle: Puzzle, initial_solution: tuple[Placement, ...]):
        self.puzzle = puzzle
        self.remaining_solution = initial_solution
        self.placements: list[Placement] = []
        self.viable_placements = 0
        self.finished = False

    def snapshot(self) -> dict:
        """Return the same public state to the CLI, verifier and frame renderer."""
        # A dead end can fill the last cells. Count only moves that preserve a solution.
        solved = self.viable_placements == len(self.puzzle.tiles)
        state = {
            "size": self.puzzle.size,
            "tiles": self.puzzle.tiles,
            "regions": [asdict(region) for region in self.puzzle.regions],
            "placements": [asdict(move) for move in self.placements],
            "finished": self.finished,
            "solved": solved,
            "reward": float(solved),
        }
        if self.finished:
            state["message"] = GAME_OVER_MESSAGE
        return state

    def validate_move(self, move: Placement) -> None:
        """Check legality first. Even a legal placement can make the puzzle unsolvable."""
        if self.finished:
            raise ValueError(GAME_OVER_MESSAGE)

        tile = move.tile
        if type(tile) is not int or not 0 <= tile < len(self.puzzle.tiles):
            raise ValueError("Unknown tile.")

        neighbors = self.puzzle.neighbors
        for cell in (move.first, move.second):
            if type(cell) is not int or cell not in neighbors:
                raise ValueError("Both cells must be on the board.")
        if move.second not in neighbors[move.first]:
            raise ValueError("The cells must share an edge.")

        if any(previous.tile == tile for previous in self.placements):
            raise ValueError("That tile was already placed.")

        occupied = {
            cell for previous in self.placements for cell in (previous.first, previous.second)
        }
        if move.first in occupied or move.second in occupied:
            raise ValueError("Both cells must be empty.")

    def _continuation(self, move: Placement) -> tuple[Placement, ...] | None:
        """Return the remaining moves, an empty tuple for a win, or None for a dead end."""
        # A double has identical ends and works in either orientation.
        left, right = self.puzzle.tiles[move.tile]
        reverse_move = Placement(move.tile, move.second, move.first)
        # Any move in the cached solution leaves the other moves valid in any order.
        follows_solution = move in self.remaining_solution or (
            left == right and reverse_move in self.remaining_solution
        )
        if follows_solution:
            return tuple(
                planned for planned in self.remaining_solution if planned.tile != move.tile
            )
        return complete(self.puzzle, (*self.placements, move), hint=self.remaining_solution)

    def place(self, move: Placement) -> None:
        # Resolve the move before committing it so a solver timeout leaves the board intact.
        self.validate_move(move)
        continuation = self._continuation(move)
        self.placements.append(move)
        if continuation is None:
            self.finished = True
            return

        self.remaining_solution = continuation
        self.viable_placements += 1
        self.finished = self.viable_placements == len(self.puzzle.tiles)


class GameHandler(BaseHTTPRequestHandler):
    """One HTTP server per Harbor trial. All requests share that trial's game."""

    game: Game
    trace: BoardTrace

    def send_json(self, status: int, body: dict) -> None:
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path != "/state":
            self.send_json(404, {"error": "Unknown endpoint."})
            return

        state = self.game.snapshot()
        action = self.headers.get("X-Pips-Trace")
        if action == "show":
            self.trace.capture(state, "show")
        elif action == "invalid-placement":
            self.trace.capture(state, "rejected", "Invalid tile ID or cell label.")
        self.send_json(200, state)

    def reject_move(self, status: int, message: str) -> None:
        self.trace.capture(self.game.snapshot(), "rejected", message)
        self.send_json(status, {"error": message})

    def do_POST(self) -> None:
        if self.path != "/place":
            self.send_json(404, {"error": "Unknown endpoint."})
            return

        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1024:
                raise ValueError("Send one tile and two cells.")
            body = json.loads(self.rfile.read(size))
            self.game.place(Placement(**body))
        except CompletionUndecided as error:
            self.reject_move(503, f"{error} The board is unchanged.")
            return
        except (TypeError, ValueError) as error:
            self.reject_move(400, str(error))
            return

        state = self.game.snapshot()
        self.trace.capture(state, "place")
        self.send_json(200, state)


def main() -> None:
    board_path = Path(__file__).with_name("board.json")
    puzzle = Puzzle.from_dict(json.loads(board_path.read_text()))
    solution = complete(puzzle)
    if solution is None:
        raise RuntimeError(f"Board has no solution: {board_path}")

    GameHandler.game = Game(puzzle, solution)
    GameHandler.trace = BoardTrace(Path("/board-trace"))
    GameHandler.trace.capture(GameHandler.game.snapshot(), "start")
    HTTPServer(("0.0.0.0", 8775), GameHandler).serve_forever()


if __name__ == "__main__":
    main()
