// Nonogram solver: exact line solving (dynamic programming), probing, and
// depth-first backtracking. Deterministic: no clock, no randomness, no network;
// work is budgeted by counting line solves, never by wall time.
//
// A grid is an Int8Array, row-major: 0 unknown, 1 filled, 2 empty.
// puzzle.txt: "<width> <height>", then one clue line per row (top to bottom),
// then one per column (left to right); an empty clue is "0".
// solution.txt: one line per row, '#' filled and '.' empty.
//
// Speed: all line-solver scratch lives in reused module-level buffers
// (puzzles are at most 70x70, so the buffers are small and fixed); the
// search passes dirty lines down so a node only re-solves what changed.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

// Shared per-puzzle search state: the work counter and the budget flag.
interface SearchState {
  work: number; // line solves spent so far on this puzzle
  budget: number; // line solves allowed for this puzzle
  over: boolean; // true once the budget is spent
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): Clue =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// The clues of one solved line.
function lineClue(cells: Int8Array | number[]): Clue {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: Clue, b: Clue): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// Whether a fully decided grid satisfies every clue.
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const w = puzzle.width;
  const h = puzzle.height;
  for (let y = 0; y < h; y++) {
    if (!sameClue(lineClue(grid.subarray(y * w, (y + 1) * w)), puzzle.rows[y])) return false;
  }
  const col = new Int8Array(h);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) col[y] = grid[y * w + x];
    if (!sameClue(lineClue(col), puzzle.cols[x])) return false;
  }
  return true;
}

// --- Reused scratch for one line solve. Sized for the 70-cell maximum;
// --- a longer line (outside the stated limits) falls back to fresh arrays.
const MAXN = 70;
const MAXK = 35;
const scratch = {
  preEmpty: new Int32Array(MAXN + 1),
  preFilled: new Int32Array(MAXN + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXN + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXN + 2)),
  canEmpty: new Uint8Array(MAXN),
  fillDiff: new Int32Array(MAXN + 1),
  cntPreFilled: new Int32Array(MAXN + 1),
  cntPreEmpty: new Int32Array(MAXN + 1),
  cnt: new Float64Array((MAXK + 1) * (MAXN + 1)),
  rowBuf: new Int8Array(MAXN),
  rowOut: new Int8Array(MAXN),
  colBuf: new Int8Array(MAXN),
  colOut: new Int8Array(MAXN),
  dirtyRows: new Uint8Array(MAXN),
  dirtyCols: new Uint8Array(MAXN),
};

// One line solved exactly: every placement of the clue's blocks consistent
// with the line's known cells is considered, and `out` gets the cells all
// placements agree on. Returns false when no placement fits.
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const n = line.length;
  const k = clue.length;
  const useScratch = n <= MAXN && k <= MAXK;
  const preEmpty = useScratch ? scratch.preEmpty : new Int32Array(n + 1);
  const preFilled = useScratch ? scratch.preFilled : new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    preEmpty[i + 1] = preEmpty[i] + (line[i] === EMPTY ? 1 : 0);
    preFilled[i + 1] = preFilled[i] + (line[i] === FILLED ? 1 : 0);
  }
  // fwd[j][i]: blocks 0..j-1 fit inside cells [0, i).
  const fw = n + 1;
  const fwd = useScratch ? scratch.fwd : new Uint8Array((k + 1) * fw);
  fwd.fill(0, 0, (k + 1) * fw); // column 0 of rows 1..k is read, never written
  for (let i = 0; i <= n; i++) fwd[i] = preFilled[i] > 0 ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * fw;
    const prev = (j - 1) * fw;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && preEmpty[i] - preEmpty[s] === 0) {
        if (j === 1) {
          if (fwd[s] === 1) ok = 1;
        } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
          ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * fw + n] !== 1) return false;

  // bwd[j][i]: blocks j..k-1 fit inside cells [i, n).
  const bw = n + 2;
  const bwd = useScratch ? scratch.bwd : new Uint8Array((k + 1) * bw);
  bwd.fill(0, 0, (k + 1) * bw); // column n of rows 0..k-1 is read, never written
  for (let i = 0; i <= n; i++) bwd[k * bw + i] = preFilled[n] - preFilled[i] > 0 ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * bw;
    const next = (j + 1) * bw;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= n && preEmpty[e] - preEmpty[i] === 0) {
        if (j === k - 1) {
          if (bwd[k * bw + e] === 1) ok = 1;
        } else if (e < n && line[e] !== FILLED && bwd[next + e + 1] === 1) {
          ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out.
  const canEmpty = useScratch ? scratch.canEmpty : new Uint8Array(n);
  for (let c = 0; c < n; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * fw + c] === 1 && bwd[j * bw + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Mark every cell some placement fills, with a difference array.
  const fillDiff = useScratch ? scratch.fillDiff : new Int32Array(n + 1);
  for (let i = 0; i <= n; i++) fillDiff[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (preEmpty[s + len] - preEmpty[s] > 0) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * fw + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * bw + e] === 1
          : e < n && line[e] !== FILLED && bwd[(j + 1) * bw + e + 1] === 1;
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let cover = 0;
  for (let c = 0; c < n; c++) {
    cover += fillDiff[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    const canFill = cover > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Number of placements of a clue consistent with a line, capped at CAP so
// the count stays exact for small numbers and merely "large" above it.
const CAP = 1000000000;
function countPlacements(line: Int8Array, clue: Clue): number {
  const n = line.length;
  const k = clue.length;
  const useScratch = n <= MAXN && k <= MAXK;
  const preFilled = useScratch ? scratch.cntPreFilled : new Int32Array(n + 1);
  const preEmpty = useScratch ? scratch.cntPreEmpty : new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    preFilled[i + 1] = preFilled[i] + (line[i] === FILLED ? 1 : 0);
    preEmpty[i + 1] = preEmpty[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const fw = n + 1;
  const cnt = useScratch ? scratch.cnt : new Float64Array((k + 1) * fw);
  cnt.fill(0, 0, (k + 1) * fw); // column 0 of rows 1..k is read, never written
  for (let i = 0; i <= n; i++) cnt[i] = preFilled[i] > 0 ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * fw;
    const prev = (j - 1) * fw;
    for (let i = 1; i <= n; i++) {
      let total = 0;
      if (line[i - 1] !== FILLED) total += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && preEmpty[i] - preEmpty[s] === 0) {
        if (j === 1) total += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) total += cnt[prev + s - 1];
      }
      cnt[base + i] = total >= CAP ? CAP : total;
    }
  }
  return cnt[k * fw + n];
}

type SettleStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

// Line solving to a fixed point on `grid` (changed in place), starting from
// the dirty lines given (all of them by default). Each line actually solved
// spends one unit of the state's budget.
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  state: SearchState,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): SettleStatus {
  const w = puzzle.width;
  const h = puzzle.height;
  const rowDirty = dirtyRows ?? scratch.dirtyRows;
  const colDirty = dirtyCols ?? scratch.dirtyCols;
  if (dirtyRows === null) {
    for (let y = 0; y < h; y++) rowDirty[y] = 1;
  }
  if (dirtyCols === null) {
    for (let x = 0; x < w; x++) colDirty[x] = 1;
  }
  const rowBuf = scratch.rowBuf;
  const rowOut = scratch.rowOut;
  const colBuf = scratch.colBuf;
  const colOut = scratch.colOut;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < h; y++) {
      if (rowDirty[y] === 0) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < w; x++) {
        rowBuf[x] = grid[y * w + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      state.work++;
      if (state.work > state.budget) {
        state.over = true;
        return 'budget';
      }
      if (!solveLine(rowBuf.subarray(0, w), puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < w; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * w + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (colDirty[x] === 0) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < h; y++) {
        colBuf[y] = grid[y * w + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      state.work++;
      if (state.work > state.budget) {
        state.over = true;
        return 'budget';
      }
      if (!solveLine(colBuf.subarray(0, h), puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < h; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * w + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// One trial: set one cell on a copy and line-solve from its row and column.
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  state: SearchState,
): { grid: Int8Array; status: SettleStatus } {
  const g = grid.slice();
  g[cell] = value;
  const w = puzzle.width;
  const h = puzzle.height;
  const dr = new Uint8Array(h);
  const dc = new Uint8Array(w);
  dr[Math.floor(cell / w)] = 1;
  dc[cell % w] = 1;
  const status = lineSolve(puzzle, g, state, dr, dc);
  return { grid: g, status };
}

// Probing on `grid` (changed in place): line-solve, then try every unknown
// cell both ways; a value that contradicts is ruled out, and the cells both
// trials agree on are set. Repeats until a full pass moves nothing.
function probe(puzzle: Puzzle, grid: Int8Array, state: SearchState): SettleStatus {
  let status = lineSolve(puzzle, grid, state);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (state.over) return 'budget';
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, state);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (state.over) return 'budget';
      const b = trial(puzzle, grid, cell, EMPTY, state);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          status = lineSolve(puzzle, grid, state);
          if (status !== 'stuck') return status;
        }
      }
    }
  }
  return 'stuck';
}

// The cell to branch on: the first unknown cell of the line (row or column)
// with the fewest consistent placements. Ties go to the lowest row, then
// the lowest column, so the choice is deterministic.
function branchCell(puzzle: Puzzle, grid: Int8Array): number {
  const w = puzzle.width;
  const h = puzzle.height;
  const rowBuf = scratch.rowBuf;
  const colBuf = scratch.colBuf;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < h; y++) {
    let unknown = 0;
    let first = -1;
    for (let x = 0; x < w; x++) {
      rowBuf[x] = grid[y * w + x];
      if (rowBuf[x] === UNKNOWN) {
        unknown++;
        if (first < 0) first = y * w + x;
      }
    }
    if (unknown === 0) continue;
    const count = countPlacements(rowBuf.subarray(0, w), puzzle.rows[y]);
    if (count < bestCount) {
      bestCount = count;
      best = first;
    }
  }
  for (let x = 0; x < w; x++) {
    let unknown = 0;
    let first = -1;
    for (let y = 0; y < h; y++) {
      colBuf[y] = grid[y * w + x];
      if (colBuf[y] === UNKNOWN) {
        unknown++;
        if (first < 0) first = y * w + x;
      }
    }
    if (unknown === 0) continue;
    const count = countPlacements(colBuf.subarray(0, h), puzzle.cols[x]);
    if (count < bestCount) {
      bestCount = count;
      best = first;
    }
  }
  return best;
}

// Depth-first search for one solution. Probing runs at the root only; deeper
// nodes settle by line solving from the guessed cell's row and column.
// Returns the solved grid, or null when the budget ran out (the caller then
// answers with the partial grid).
function search(puzzle: Puzzle, state: SearchState): Int8Array | null {
  const root = new Int8Array(puzzle.width * puzzle.height);
  state.work = 0;
  state.budget = PROBE_BUDGET;
  state.over = false;
  const rootStatus = probe(puzzle, root, state);
  if (rootStatus === 'solved') return root;
  if (rootStatus === 'contradiction' || rootStatus === 'budget') return null;
  // Probing that leaves almost everything unknown has shown the puzzle is
  // out of reach of line solving and of backtracking on top of it; searching
  // it would only burn the wall. Answer with the partial grid instead.
  let unknown = 0;
  for (let i = 0; i < root.length; i++) if (root[i] === UNKNOWN) unknown++;
  if (unknown * 20 > root.length * 17) return null;
  state.work = 0;
  state.budget = DFS_BUDGET;
  state.over = false;

  const visit = (grid: Int8Array, cell: number): Int8Array | null => {
    if (state.over) return null;
    const w = puzzle.width;
    const h = puzzle.height;
    const dr = new Uint8Array(h);
    const dc = new Uint8Array(w);
    if (cell >= 0) {
      dr[Math.floor(cell / w)] = 1;
      dc[cell % w] = 1;
    } else {
      for (let y = 0; y < h; y++) dr[y] = 1;
      for (let x = 0; x < w; x++) dc[x] = 1;
    }
    const status = lineSolve(puzzle, grid, state, dr, dc);
    if (status === 'solved') return grid;
    if (status !== 'stuck') return null;
    const branch = branchCell(puzzle, grid);
    if (branch < 0) return null;
    for (const value of [FILLED, EMPTY]) {
      const next = grid.slice();
      next[branch] = value;
      const found = visit(next, branch);
      if (found !== null) return found;
      if (state.over) return null;
    }
    return null;
  };
  return visit(root, -1);
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budgets per puzzle, in line solves. Probing is what solves the
// mid-size puzzles (the practice set's hardest needs about 76,000), so its
// budget is generous; backtracking is only a backstop for puzzles probing
// nearly finishes, so its budget is small. Together they keep ten hard
// puzzles well inside the 60 second wall.
const PROBE_BUDGET = 150000;
const DFS_BUDGET = 60000;
const BUDGET_PER_PUZZLE = PROBE_BUDGET;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const state: SearchState = { work: 0, budget: BUDGET_PER_PUZZLE, over: false };
  const solved = search(puzzle, state);
  // An unsolved puzzle still gets a valid answer: the line-solved partial
  // grid with unknown cells left empty. Re-derive it deterministically.
  let grid: Int8Array;
  if (solved !== null) {
    grid = solved;
  } else {
    grid = new Int8Array(puzzle.width * puzzle.height);
    const fallback: SearchState = { work: 0, budget: BUDGET_PER_PUZZLE, over: false };
    lineSolve(puzzle, grid, fallback);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
