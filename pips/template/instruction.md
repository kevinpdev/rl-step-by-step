Solve the Pips puzzle by placing all the available dominoes. Call `pips_show()`
to see the board, region clues, and available tiles.

To place a domino, call `pips_place(tile, first_cell, second_cell)`. Use a tile
ID from the tray and two empty cells that share an edge. The first cell gets
the tile's left value. The second gets its right value. Swap the cell order
to flip the tile.

In the grid, `[R1 .]` is an empty square in region R1, and `[R1 2]` holds
two pips in that region. `--` marks a space outside the board. Dominoes
may cross region boundaries.
Each region must satisfy its clue:

- `sum = N` means the pip values in the region must add up to N.
- `all equal` means every cell in the region must have the same value.
- `all different` means every cell in the region must have a distinct value.

Placements are permanent. There is no way to undo after a placement.
A solved board earns a reward of 1. Every unsolved board earns 0.
If a move makes the board impossible to complete, the game ends.

When the game reports `Game over`, give a brief final response and stop
using tools.

After every tool result, if the server has not reported `Game over`, call `pips_place` for your next move. Continue until the server ends the game.
