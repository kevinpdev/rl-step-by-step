"""Render one game as a sequence of PNGs for the debugger.

BoardTrace.capture() receives the server's public snapshot. render_board()
lays out the grid and clues side by side, with the domino tray below.
"""

import logging
from contextlib import suppress
from datetime import UTC, datetime
from functools import cache
from itertools import count
from pathlib import Path
from textwrap import shorten

from PIL import Image, ImageDraw, ImageFont

PAPER = "#f5f2e9"
INK = "#223531"
MUTED = "#526760"
LINE = "#c8cfc2"
ACCENT = "#14644f"
ERROR = "#a12f3b"
TILE = "#fffdfa"
REGION_COLORS = (
    "#f3d3a9",
    "#c9e1cf",
    "#cddcf2",
    "#dfd3ee",
    "#bfe1dc",
    "#efcfd8",
    "#eadfa8",
    "#d9d8c9",
)

# Index by pip count. Each pair is a horizontal and vertical offset from center.
PIP_POSITIONS = (
    (),
    ((0, 0),),
    ((-1, -1), (1, 1)),
    ((-1, -1), (0, 0), (1, 1)),
    ((-1, -1), (1, -1), (-1, 1), (1, 1)),
    ((-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)),
    ((-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)),
)

MARGIN = 40
CELL_SIZE = 64
BOARD_LEFT = 64
BOARD_TOP = 180
TRAY_COLUMNS = 6
TRAY_ROW_HEIGHT = 63
CLUE_ROW_HEIGHT = 44

logger = logging.getLogger(__name__)


@cache
def font(size: int):
    return ImageFont.load_default(size=size)


def cell_name(cell: int, size: int) -> str:
    row, column = divmod(cell, size)
    return f"{chr(ord('A') + row)}{column + 1}"


def draw_pips(draw, value, center_x, center_y, spacing, radius, color=INK):
    for column, row in PIP_POSITIONS[value]:
        x = center_x + column * spacing
        y = center_y + row * spacing
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def draw_placed_tiles(draw, state: dict, highlight_last: bool) -> None:
    placements = state["placements"]
    for index, move in enumerate(placements):
        first_row, first_column = divmod(move["first"], state["size"])
        second_row, second_column = divmod(move["second"], state["size"])
        left = BOARD_LEFT + min(first_column, second_column) * CELL_SIZE
        top = BOARD_TOP + min(first_row, second_row) * CELL_SIZE
        right = BOARD_LEFT + (max(first_column, second_column) + 1) * CELL_SIZE
        bottom = BOARD_TOP + (max(first_row, second_row) + 1) * CELL_SIZE
        latest = highlight_last and index == len(placements) - 1
        outline = ACCENT if latest else INK
        draw.rounded_rectangle(
            (left + 4, top + 4, right - 4, bottom - 4),
            radius=9,
            outline=outline,
            width=4 if latest else 2,
        )
        if first_row == second_row:
            divider = left + CELL_SIZE
            draw.line((divider, top + 5, divider, bottom - 5), fill=outline, width=2)
        else:
            divider = top + CELL_SIZE
            draw.line((left + 5, divider, right - 5, divider), fill=outline, width=2)

        first, second = state["tiles"][move["tile"]]
        for row, column, value in (
            (first_row, first_column, first),
            (second_row, second_column, second),
        ):
            x = BOARD_LEFT + column * CELL_SIZE + CELL_SIZE // 2
            y = BOARD_TOP + row * CELL_SIZE + CELL_SIZE // 2 + 5
            draw_pips(draw, value, x, y, spacing=11, radius=4)


def draw_board(draw, state: dict, highlight_last: bool) -> None:
    size = state["size"]
    for index in range(size):
        offset = index * CELL_SIZE + CELL_SIZE // 2
        draw.text(
            (BOARD_LEFT + offset, BOARD_TOP - 16),
            str(index + 1),
            font=font(17),
            fill=MUTED,
            anchor="mm",
        )
        draw.text(
            (BOARD_LEFT - 18, BOARD_TOP + offset),
            chr(ord("A") + index),
            font=font(17),
            fill=MUTED,
            anchor="mm",
        )

    for index, region in enumerate(state["regions"]):
        color = REGION_COLORS[index % len(REGION_COLORS)]
        for cell in region["cells"]:
            row, column = divmod(cell, size)
            x = BOARD_LEFT + column * CELL_SIZE
            y = BOARD_TOP + row * CELL_SIZE
            draw.rounded_rectangle(
                (x + 1, y + 1, x + CELL_SIZE - 1, y + CELL_SIZE - 1),
                radius=7,
                fill=color,
            )
            draw.text((x + 10, y + 8), f"R{index + 1}", font=font(12), fill=MUTED)

    draw_placed_tiles(draw, state, highlight_last)


def draw_clues(draw, state: dict, left: int) -> None:
    draw.text((left, BOARD_TOP - 32), "Region clues", font=font(23), fill=INK)
    for index, region in enumerate(state["regions"]):
        y = BOARD_TOP + index * CLUE_ROW_HEIGHT
        color = REGION_COLORS[index % len(REGION_COLORS)]
        draw.rounded_rectangle((left, y, left + 37, y + 30), radius=6, fill=color)
        draw.text((left + 18, y + 15), f"R{index + 1}", font=font(13), fill=INK, anchor="mm")
        clue = (
            f"Sum to {region['target']}"
            if region["rule"] == "sum ="
            else region["rule"].capitalize()
        )
        draw.text((left + 50, y), clue, font=font(17), fill=INK)
        cells = ", ".join(cell_name(cell, state["size"]) for cell in region["cells"])
        draw.text(
            (left + 50, y + 21),
            shorten(cells, width=45, placeholder=" ..."),
            font=font(13),
            fill=MUTED,
        )


def draw_tray(draw, state: dict, width: int, top: int) -> None:
    used_tiles = {move["tile"] for move in state["placements"]}
    available = len(state["tiles"]) - len(used_tiles)
    draw.line((MARGIN, top - 16, width - MARGIN, top - 16), fill=LINE)
    draw.text((MARGIN, top), "Domino tray", font=font(23), fill=INK)
    draw.text(
        (width - MARGIN, top + 4), f"{available} available", font=font(15), fill=MUTED, anchor="ra"
    )
    tile_width = (width - 2 * MARGIN) // TRAY_COLUMNS

    # Keep used tiles in their slots so the tray stays aligned across frames.
    for index, (left, right) in enumerate(state["tiles"]):
        row, column = divmod(index, TRAY_COLUMNS)
        x = MARGIN + column * tile_width
        y = top + 36 + row * TRAY_ROW_HEIGHT
        used = index in used_tiles
        background = "#ebece4" if used else TILE
        pip_color = MUTED if used else INK
        draw.text((x, y + 9), f"T{index + 1}", font=font(14), fill=INK)
        if used:
            draw.text((x, y + 26), "Used", font=font(11), fill=MUTED)
        draw.rounded_rectangle(
            (x + 33, y, x + 105, y + 38),
            radius=7,
            fill=background,
            outline=LINE,
        )
        draw.line((x + 69, y + 2, x + 69, y + 36), fill=LINE)
        draw_pips(draw, left, x + 51, y + 19, spacing=8, radius=2.5, color=pip_color)
        draw_pips(draw, right, x + 87, y + 19, spacing=8, radius=2.5, color=pip_color)


def draw_outcome(image: Image.Image, board_size: int, outcome: str) -> None:
    draw = ImageDraw.Draw(image, "RGBA")
    label = outcome.upper()
    label_font = font(40)
    half_width = int(draw.textlength(label, font=label_font)) // 2 + 24
    center_x = max(BOARD_LEFT + board_size // 2, MARGIN + half_width)
    center_y = BOARD_TOP + board_size // 2
    color = ACCENT if outcome == "Solved" else ERROR
    draw.rounded_rectangle(
        (center_x - half_width, center_y - 36, center_x + half_width, center_y + 36),
        radius=12,
        fill=f"{color}e6",
    )
    draw.text(
        (center_x, center_y),
        label,
        font=label_font,
        fill=TILE,
        anchor="mm",
        stroke_width=1,
        stroke_fill=TILE,
    )


def event_label(state: dict, event: str) -> str:
    """Use the same tile and cell names as the agent's command line."""
    if event == "place":
        move = state["placements"][-1]
        first = cell_name(move["first"], state["size"])
        second = cell_name(move["second"], state["size"])
        return f"Placed T{move['tile'] + 1}  {first} to {second}"
    labels = {
        "start": "Opening board",
        "show": "Viewed board",
        "rejected": "Placement rejected",
    }
    return labels[event]


def render_board(state: dict, event: str, detail: str) -> Image.Image:
    board_size = state["size"] * CELL_SIZE
    clues_left = BOARD_LEFT + board_size + 52
    width = max(920, clues_left + 350)
    # Start the tray below both the board and the list of clues.
    tray_top = BOARD_TOP + max(board_size, len(state["regions"]) * CLUE_ROW_HEIGHT) + 35
    tray_rows = (len(state["tiles"]) + TRAY_COLUMNS - 1) // TRAY_COLUMNS
    height = tray_top + 36 + tray_rows * TRAY_ROW_HEIGHT + 12

    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((MARGIN, 28), "Pips", font=font(42), fill=INK)

    label = event_label(state, event)
    draw.text((MARGIN, 84), label, font=font(21), fill=INK)
    if detail:
        draw.text(
            (MARGIN, 112), shorten(detail, width=88, placeholder=" ..."), font=font(15), fill=MUTED
        )

    if state["solved"]:
        status = "Solved"
    elif state["finished"]:
        status = "Dead end"
    else:
        status = "In play"
    status_color = ERROR if status == "Dead end" else ACCENT
    draw.text((width - MARGIN, 41), status, font=font(21), fill=status_color, anchor="ra")
    summary = f"{len(state['placements'])} / {len(state['tiles'])} placed"
    summary += f"   |   Reward {state['reward']:.3f}"
    draw.text((width - MARGIN, 76), summary, font=font(15), fill=MUTED, anchor="ra")
    draw.line((MARGIN, 142, width - MARGIN, 142), fill=LINE)

    draw_board(draw, state, highlight_last=event == "place")
    draw_clues(draw, state, clues_left)
    draw_tray(draw, state, width, tray_top)

    outcome = "Move rejected" if event == "rejected" else status
    if outcome != "In play":
        draw_outcome(image, board_size, outcome)
    return image


class BoardTrace:
    """Write one numbered image per action, including invalid moves."""

    def __init__(self, directory: Path):
        start_time = datetime.now(UTC).strftime("%Y%m%dT%H%M%S-%fZ")
        self.directory = directory / start_time
        self.frames = count()

    def capture(self, state: dict, event: str, detail: str = "") -> None:
        """Save a frame without interrupting play if an image cannot be written."""
        path = self.directory / f"{next(self.frames):05d}-{event}.png"
        pending = path.with_suffix(".tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            render_board(state, event, detail).save(pending, format="PNG")
            pending.replace(path)
        except (OSError, ValueError):
            logger.exception("Could not save trace frame %s", path.name)
            with suppress(OSError):
                pending.unlink(missing_ok=True)
