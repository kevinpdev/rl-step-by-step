const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8');
const helpers = source.slice(source.indexOf('function mulberry32('), source.indexOf('function el('));
const generator = source.slice(source.indexOf('function pipsNeighbors('), source.indexOf('const DOT_PATTERNS'));
const generatePips = vm.runInNewContext(helpers + generator + `
      (seed, dominoes) => {
        PIPS_TIER_CONFIG.custom = {
          cells: 2 * dominoes,
          regionRange: [2, 4],
          bias: { equalP: 0.35, diffP: 0.58 }
        };
        return generatePips(seed, 'custom');
      }
    `);
const rules = { sum: 'sum =', equal: 'all equal', different: 'all different' };
const boardDir = path.join(__dirname, 'boards');

function normalize(raw) {
  const { minR, maxR, minC, maxC } = raw.bounds;
  const size = Math.max(maxR - minR, maxC - minC) + 1;
  const regions = raw.constraints.map((clue) => ({
    cells: clue.cells.map((cell) => {
      const [row, col] = cell.split(',').map(Number);
      return (row - minR) * size + col - minC;
    }).sort((a, b) => a - b),
    rule: rules[clue.type],
    target: clue.type === 'sum' ? clue.target : null,
  })).sort((a, b) => a.cells[0] - b.cells[0]);
  return { size, tiles: raw.tray, regions };
}

function signature(board) {
  const tray = board.tiles.map(([left, right]) => [Math.min(left, right), Math.max(left, right)]).sort();
  const variants = [];
  for (const transpose of [false, true]) {
    for (const rowSign of [-1, 1]) {
      for (const colSign of [-1, 1]) {
        const regions = board.regions.map(({ cells, rule, target }) => ({
          rule, target,
          cells: cells.map((cell) => {
            const row = Math.floor(cell / board.size);
            const col = cell % board.size;
            return transpose ? [rowSign * col, colSign * row] : [rowSign * row, colSign * col];
          }),
        }));
        const cells = regions.flatMap((region) => region.cells);
        const minRow = Math.min(...cells.map(([row]) => row));
        const minCol = Math.min(...cells.map(([, col]) => col));
        const translated = regions.map(({ cells, rule, target }) => JSON.stringify([
          rule, target, cells.map(([row, col]) => [row - minRow, col - minCol]).sort(),
        ])).sort();
        variants.push(JSON.stringify([tray, translated]));
      }
    }
  }
  return variants.sort()[0];
}


// Use Puzzle Almanac index.html at 3745735ac73038167065b3bf59935df3b3d31168.
// Discard duplicates even if the tray is reordered or the board is rotated.
const used = new Set();
const splits = { train: [], test: [] };

function generate(split, dominoes, family, start, count) {
  let accepted = 0;
  for (let index = 1; accepted < count; index++) {
    const seed = `multi-turn-rl-visualized/${family}/${dominoes}/${index}`;
    const board = normalize(generatePips(seed, dominoes));
    if (board.tiles.length !== dominoes || board.regions.some(region => !region.rule))
      throw new Error(seed);
    const key = signature(board);
    if (used.has(key)) continue;
    used.add(key);
    const number = String(start + accepted).padStart(3, '0');
    const name = `pips-${String(dominoes).padStart(2, '0')}-${number}`;
    splits[split].push(JSON.stringify({name, dominoes, seed, board}));
    accepted++;
  }
}

// Preserve the previous held-out boards for direct comparisons. For sizes
// 8–14 the test set continues the training seed stream, skipping the first 200.
for (const size of [8, 10, 12, 14, 16, 18]) {
  generate('train', size, 'inkling-v1', 1, 200);
}
for (const size of [8, 10, 12, 14, 16, 18, 20, 24]) {
  generate('test', size, size <= 14 ? 'inkling-v1' : 'transfer-v1', 201, 20);
}

fs.mkdirSync(boardDir, {recursive:true});
for (const [split, rows] of Object.entries(splits))
  fs.writeFileSync(path.join(boardDir, split + '.jsonl'), rows.join('\n') + '\n');
