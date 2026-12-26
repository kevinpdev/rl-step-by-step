// Regenerate boards/{train,test}.jsonl from a local copy of Puzzle Almanac.
// Usage: node dataset/generate_boards.cjs /path/to/index.html
// For the checked-in boards, skip this step and run uv run dataset/build_tasks.py.

const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const BOARD_DIR = path.join(__dirname, "boards");
const RULES = { sum: "sum =", equal: "all equal", different: "all different" };

// Puzzle Almanac embeds its generator in HTML. Run only the helpers and puzzle
// code from trusted revision 3745735ac73038167065b3bf59935df3b3d31168.
function loadGenerator(filename) {
  const source = fs.readFileSync(filename, "utf8");

  function section(startMarker, endMarker) {
    const start = source.indexOf(startMarker);
    const end = source.indexOf(endMarker, start);
    if (start < 0 || end < 0) {
      throw new Error("Expected the Puzzle Almanac revision linked in README.md");
    }
    return source.slice(start, end);
  }

  const helpers = section("function mulberry32(", "function el(");
  const generator = section("function pipsNeighbors(", "const DOT_PATTERNS");
  const { generatePips, PIPS_TIER_CONFIG } = vm.runInNewContext(
    helpers + generator + "\n({ generatePips, PIPS_TIER_CONFIG })",
  );

  return (seed, dominoes) => {
    PIPS_TIER_CONFIG.custom = {
      cells: 2 * dominoes,
      regionRange: [2, 4],
      bias: { equalP: 0.35, diffP: 0.58 },
    };
    return generatePips(seed, "custom");
  };
}

// The game server numbers cells row by row in a square enclosing the puzzle.
function normalize(raw) {
  const { minR, maxR, minC, maxC } = raw.bounds;
  const size = Math.max(maxR - minR, maxC - minC) + 1;

  function cellIndex(cell) {
    const [row, col] = cell.split(",").map(Number);
    return (row - minR) * size + col - minC;
  }

  const regions = raw.constraints.map((clue) => ({
    cells: clue.cells.map(cellIndex).sort((a, b) => a - b),
    rule: RULES[clue.type],
    target: clue.type === "sum" ? clue.target : null,
  }));
  regions.sort((a, b) => a.cells[0] - b.cells[0]);
  return { size, tiles: raw.tray, regions };
}

// Move each orientation to the origin so empty margins cannot hide a duplicate.
function regionSignature(board, transpose, rowSign, colSign) {
  function transform(cell) {
    const row = Math.floor(cell / board.size);
    const col = cell % board.size;
    return transpose ? [rowSign * col, colSign * row] : [rowSign * row, colSign * col];
  }

  const regions = board.regions.map(({ rule, target, cells }) => ({
    rule,
    target,
    cells: cells.map(transform),
  }));
  const cells = regions.flatMap((region) => region.cells);
  const minRow = Math.min(...cells.map(([row]) => row));
  const minCol = Math.min(...cells.map(([, col]) => col));

  return regions
    .map(({ rule, target, cells }) => {
      const shifted = cells.map(([row, col]) => [row - minRow, col - minCol]).sort();
      return JSON.stringify([rule, target, shifted]);
    })
    .sort();
}

function signature(board) {
  // Ignore tile order and orientation. Choose one key across all eight board symmetries.
  const tray = board.tiles.map(([a, b]) => [Math.min(a, b), Math.max(a, b)]).sort();
  const variants = [];
  for (const transpose of [false, true]) {
    for (const rowSign of [-1, 1]) {
      for (const colSign of [-1, 1]) {
        const regions = regionSignature(board, transpose, rowSign, colSign);
        variants.push(JSON.stringify([tray, regions]));
      }
    }
  }
  return variants.sort()[0];
}

function main(filename) {
  if (!filename) throw new Error("Usage: node dataset/generate_boards.cjs /path/to/index.html");
  const generatePips = loadGenerator(filename);
  const splits = { train: [], test: [] };
  const used = new Set(); // Shared across splits so test puzzles cannot repeat training boards.

  function generate(split, dominoes, family, start, count) {
    let accepted = 0;
    for (let index = 1; accepted < count; index++) {
      const seed = "multi-turn-rl-visualized/" + family + "/" + dominoes + "/" + index;
      const board = normalize(generatePips(seed, dominoes));
      if (board.tiles.length !== dominoes || board.regions.some((region) => !region.rule)) {
        throw new Error("Invalid puzzle for seed " + seed);
      }
      const key = signature(board);
      if (used.has(key)) continue;
      used.add(key);

      // Rejected seeds leave no gaps in the public board IDs.
      const number = String(start + accepted).padStart(3, "0");
      const name = "pips-" + String(dominoes).padStart(2, "0") + "-" + number;
      splits[split].push(JSON.stringify({ name, dominoes, seed, board }));
      accepted++;
    }
  }

  for (const size of [14, 16, 18, 20]) {
    generate("train", size, "inkling-v1", 1, 200);
  }
  for (const size of [14, 16, 18, 20, 24]) {
    // Size 14 reuses the training seed stream. The shared set skips its first 200 boards.
    generate("test", size, size === 14 ? "inkling-v1" : "transfer-v1", 201, 20);
  }

  fs.mkdirSync(BOARD_DIR, { recursive: true });
  for (const [split, rows] of Object.entries(splits)) {
    fs.writeFileSync(path.join(BOARD_DIR, split + ".jsonl"), rows.join("\n") + "\n");
  }
}

main(process.argv[2]);
