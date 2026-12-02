// Nonogram solver for make.fun bounty "Build the best nonogram solver, 2 December 2026".
//
// Approach (written from scratch in this session):
//   1. Exact line solver: forward/backward dynamic programming over a line's
//      clues finds every cell forced by the line's clues and the cells already
//      known, and detects contradictions.
//   2. Propagation: rows and columns are re-solved from a queue until a fixed
//      point, a contradiction, or a fully solved grid.
//   3. Search: depth-first, branching on the most constrained line — either by
//      trying each of its few consistent completions, or by guessing one cell.
//   4. Deterministic work budget: the search is cut off by counting line-solve
//      calls, never by the clock, so two runs are byte-identical. A puzzle that
//      runs out of budget still gets a valid (possibly partial) answer.
//
// Only Node builtins are used. TypeScript erasable syntax only (Node 22 strips
// types natively); no enums, no parameter properties, no namespaces.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in line-solve calls over the whole run. Tuned after
// measuring the practice set; the cap only guards the 60 s wall on a harder
// final set. Per-puzzle cap keeps one hard puzzle from starving the rest.
// The full-probe cap bounds the root probing pass of one puzzle. The biggest
// tier (60-70 a side, >= 3000 cells) has ~no chance within any affordable
// budget — the kit's own reference solver fails it at 2M work — so it gets
// a smaller cap, keeping the whole run well inside the 60 s wall.
const LINE_SOLVE_BUDGET = 1000000;
const PER_PUZZLE_LINE_SOLVE_BUDGET = 150000;
const BIG_PUZZLE_LINE_SOLVE_BUDGET = 60000;
const BIG_PUZZLE_CELLS = 3000;
const PROBE_LINE_SOLVE_BUDGET = 120000;

let puzzleBudget = PER_PUZZLE_LINE_SOLVE_BUDGET;

let lineSolvesTotal = 0;
let lineSolvesPuzzle = 0;

class BudgetOut extends Error {
  constructor() {
    super('work budget exhausted');
  }
}

function tick(): void {
  lineSolvesTotal++;
  lineSolvesPuzzle++;
  if (
    lineSolvesPuzzle > puzzleBudget ||
    lineSolvesTotal > LINE_SOLVE_BUDGET
  ) {
    throw new BudgetOut();
  }
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Workspace {
  fwd: Uint8Array;
  bwd: Uint8Array;
  cnt: Int32Array;
  prefE: Int32Array;
  prefF: Int32Array;
  diff: Int32Array;
  line: Int8Array;
  old: Int8Array;
  maxN: number;
  maxK: number;
}

function makeWorkspace(p: Puzzle): Workspace {
  const maxN = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  const size = (maxK + 1) * (maxN + 1);
  return {
    fwd: new Uint8Array(size),
    bwd: new Uint8Array(size),
    cnt: new Int32Array(size),
    prefE: new Int32Array(maxN + 1),
    prefF: new Int32Array(maxN + 1),
    diff: new Int32Array(maxN + 1),
    line: new Int8Array(maxN),
    old: new Int8Array(maxN),
    maxN,
    maxK,
  };
}

function fillPrefs(ws: Workspace, line: Int8Array, n: number): void {
  ws.prefE[0] = 0;
  ws.prefF[0] = 0;
  for (let x = 0; x < n; x++) {
    ws.prefE[x + 1] = ws.prefE[x] + (line[x] === EMPTY ? 1 : 0);
    ws.prefF[x + 1] = ws.prefF[x] + (line[x] === FILLED ? 1 : 0);
  }
}

// Fills ws.fwd / ws.bwd for one line.
// fwd[i][p]: the first i blocks can be placed inside cells [0, p), leaving
//   position p fresh (the cell before it is empty in the placement, or p is 0).
// bwd[i][p]: blocks i..k-1 can be placed inside cells [p, n), starting fresh.
// A placement is consistent with the line's known cells.
function computeTables(ws: Workspace, clue: number[], line: Int8Array, n: number): void {
  tick();
  const k = clue.length;
  const stride = n + 1;
  const { fwd, bwd } = ws;
  fillPrefs(ws, line, n);
  const { prefE } = ws;
  const total = (k + 1) * stride;
  fwd.fill(0, 0, total);
  fwd[0] = 1;
  for (let p = 0; p < n; p++) {
    for (let i = 0; i <= k; i++) {
      if (fwd[i * stride + p] === 0) continue;
      if (line[p] !== FILLED) fwd[i * stride + p + 1] = 1;
      if (i < k) {
        const b = clue[i];
        if (p + b <= n && prefE[p + b] - prefE[p] === 0) {
          if (p + b === n) fwd[(i + 1) * stride + n] = 1;
          else if (line[p + b] !== FILLED) fwd[(i + 1) * stride + p + b + 1] = 1;
        }
      }
    }
  }
  bwd.fill(0, 0, total);
  bwd[k * stride + n] = 1;
  for (let p = n - 1; p >= 0; p--) {
    bwd[k * stride + p] = line[p] !== FILLED && bwd[k * stride + p + 1] === 1 ? 1 : 0;
  }
  for (let i = k - 1; i >= 0; i--) {
    bwd[i * stride + n] = 0;
    const b = clue[i];
    for (let p = n - 1; p >= 0; p--) {
      let v = 0;
      if (line[p] !== FILLED && bwd[i * stride + p + 1] === 1) v = 1;
      if (
        v === 0 &&
        p + b <= n &&
        prefE[p + b] - prefE[p] === 0
      ) {
        if (p + b === n) v = bwd[(i + 1) * stride + n];
        else if (line[p + b] !== FILLED && bwd[(i + 1) * stride + p + b + 1] === 1) v = 1;
      }
      bwd[i * stride + p] = v;
    }
  }
}

// Solves one line exactly, writing forced cells into `line` in place.
// Returns -1 on contradiction, 0 when nothing changed, 1 when cells changed.
function solveLine(ws: Workspace, clue: number[], line: Int8Array, n: number): number {
  const k = clue.length;
  const stride = n + 1;
  computeTables(ws, clue, line, n);
  if (ws.fwd[k * stride + n] === 0) return -1;
  const { diff, prefE } = ws;
  for (let x = 0; x <= n; x++) diff[x] = 0;
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    for (let s = 0; s + b <= n; s++) {
      if (ws.fwd[i * stride + s] === 0) continue;
      if (prefE[s + b] - prefE[s] !== 0) continue;
      const next = s + b === n ? n : s + b + 1;
      if (s + b < n && line[s + b] === FILLED) continue;
      if (ws.bwd[(i + 1) * stride + next] === 0) continue;
      diff[s]++;
      diff[s + b]--;
    }
  }
  let run = 0;
  let changed = 0;
  for (let x = 0; x < n; x++) {
    run += diff[x];
    const possiblyFilled = run > 0;
    let possiblyEmpty = false;
    if (line[x] !== FILLED) {
      for (let i = 0; i <= k; i++) {
        if (ws.bwd[i * stride + x + 1] === 0) continue;
        if (ws.fwd[i * stride + x] === 1) {
          possiblyEmpty = true;
          break;
        }
        // The last prefix block may end exactly at x-1, with x itself as its
        // separator: fwd[i][x] misses that case, because fwd only records
        // positions left fresh after the separator that follows a block.
        if (i > 0) {
          const b = clue[i - 1];
          const s = x - b;
          if (
            s >= 0 &&
            ws.fwd[(i - 1) * stride + s] === 1 &&
            prefE[s + b] - prefE[s] === 0
          ) {
            possiblyEmpty = true;
            break;
          }
        }
      }
    }
    if (line[x] === UNKNOWN) {
      if (!possiblyEmpty) {
        line[x] = FILLED;
        changed++;
      } else if (!possiblyFilled) {
        line[x] = EMPTY;
        changed++;
      }
    } else if (line[x] === FILLED && !possiblyFilled) {
      return -1;
    } else if (line[x] === EMPTY && !possiblyEmpty) {
      return -1;
    }
  }
  return changed > 0 ? 1 : 0;
}

// Counts consistent completions of one line, capped at `cap`.
function countCompletions(
  ws: Workspace,
  clue: number[],
  line: Int8Array,
  n: number,
  cap: number,
): number {
  tick();
  const k = clue.length;
  const stride = n + 1;
  fillPrefs(ws, line, n);
  const { cnt, prefE } = ws;
  const total = (k + 1) * stride;
  cnt.fill(0, 0, total);
  cnt[0] = 1;
  for (let p = 0; p < n; p++) {
    for (let i = 0; i <= k; i++) {
      const c = cnt[i * stride + p];
      if (c === 0) continue;
      if (line[p] !== FILLED) {
        const t = cnt[i * stride + p + 1] + c;
        cnt[i * stride + p + 1] = t > cap ? cap : t;
      }
      if (i < k) {
        const b = clue[i];
        if (p + b <= n && prefE[p + b] - prefE[p] === 0) {
          const next = p + b === n ? n : p + b + 1;
          if (p + b === n || line[p + b] !== FILLED) {
            const t = cnt[(i + 1) * stride + next] + c;
            cnt[(i + 1) * stride + next] = t > cap ? cap : t;
          }
        }
      }
    }
  }
  return cnt[k * stride + n];
}

// Enumerates consistent completions of one line (at most `limit`), in
// deterministic order of increasing block starts. Only called when the count
// is small, so the recursion stays bounded.
function enumerateCompletions(
  ws: Workspace,
  clue: number[],
  line: Int8Array,
  n: number,
  limit: number,
): Int8Array[] {
  computeTables(ws, clue, line, n);
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const k = clue.length;
  const stride = n + 1;
  const rec = (i: number, pos: number): void => {
    if (out.length >= limit) return;
    if (i === k) {
      if (ws.prefF[n] - ws.prefF[pos] === 0) out.push(cur.slice());
      return;
    }
    const b = clue[i];
    for (let s = pos; s + b <= n; s++) {
      if (ws.prefF[s] - ws.prefF[pos] !== 0) break;
      if (ws.prefE[s + b] - ws.prefE[s] !== 0) continue;
      const next = s + b === n ? n : s + b + 1;
      if (s + b < n && line[s + b] === FILLED) continue;
      if (ws.bwd[(i + 1) * stride + next] === 0) continue;
      for (let x = s; x < s + b; x++) cur[x] = FILLED;
      rec(i + 1, next);
      for (let x = s; x < s + b; x++) cur[x] = EMPTY;
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

type PropResult = 'solved' | 'stuck' | 'contradiction';

function extractLine(
  grid: Int8Array,
  p: Puzzle,
  isRow: boolean,
  idx: number,
  out: Int8Array,
): number {
  const { width: w } = p;
  const n = isRow ? w : p.height;
  for (let i = 0; i < n; i++) {
    out[i] = grid[isRow ? idx * w + i : i * w + idx];
  }
  return n;
}

function writeLine(
  grid: Int8Array,
  p: Puzzle,
  isRow: boolean,
  idx: number,
  line: Int8Array,
  n: number,
): void {
  const { width: w } = p;
  for (let i = 0; i < n; i++) {
    grid[isRow ? idx * w + i : i * w + idx] = line[i];
  }
}

function propagate(
  grid: Int8Array,
  p: Puzzle,
  ws: Workspace,
  seed: number[] | null = null,
  changedOut: number[] | null = null,
): PropResult {
  const { width: w, height: h } = p;
  const rowDirty = new Uint8Array(h);
  const colDirty = new Uint8Array(w);
  const queue: number[] = [];
  const seedLine = (id: number): void => {
    if (id < h) {
      if (rowDirty[id] === 0) {
        rowDirty[id] = 1;
        queue.push(id);
      }
    } else {
      const x = id - h;
      if (colDirty[x] === 0) {
        colDirty[x] = 1;
        queue.push(id);
      }
    }
  };
  // A null seed means "everything": the first pass over a fresh grid. A
  // seed lists only the lines a single changed cell (or line) can affect;
  // the grid is otherwise already at a fixed point, so only those lines can
  // gain new information. This makes trial propagations cheap.
  if (seed === null) {
    for (let y = 0; y < h; y++) seedLine(y);
    for (let x = 0; x < w; x++) seedLine(h + x);
  } else {
    for (const id of seed) seedLine(id);
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    const isRow = id < h;
    const idx = isRow ? id : id - h;
    if (isRow) rowDirty[idx] = 0;
    else colDirty[idx] = 0;
    const clue = isRow ? p.rows[idx] : p.cols[idx];
    const n = extractLine(grid, p, isRow, idx, ws.line);
    ws.old.set(ws.line.subarray(0, n));
    const r = solveLine(ws, clue, ws.line, n);
    if (r < 0) return 'contradiction';
    if (r > 0) {
      for (let i = 0; i < n; i++) {
        if (ws.line[i] === ws.old[i]) continue;
        const pos = isRow ? idx * w + i : i * w + idx;
        grid[pos] = ws.line[i];
        if (changedOut !== null) changedOut.push(pos);
        if (isRow) seedLine(h + i);
        else seedLine(i);
      }
    }
  }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  return unknown === 0 ? 'solved' : 'stuck';
}

function countUnknown(grid: Int8Array): number {
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  return unknown;
}

function countUnknownInLine(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number): number {
  const { width: w } = p;
  const n = isRow ? w : p.height;
  let c = 0;
  for (let i = 0; i < n; i++) {
    if (grid[isRow ? idx * w + i : i * w + idx] === UNKNOWN) c++;
  }
  return c;
}

// The line ids (row id, or h + column id) a changed line affects: itself plus
// every perpendicular line crossing it.
function lineSeed(p: Puzzle, isRow: boolean, idx: number): number[] {
  const out: number[] = [];
  if (isRow) {
    out.push(idx);
    for (let x = 0; x < p.width; x++) out.push(p.height + x);
  } else {
    out.push(p.height + idx);
    for (let y = 0; y < p.height; y++) out.push(y);
  }
  return out;
}

// Trial propagation: set one cell, propagate from its row and column only,
// and report the outcome. The grid passed in is left untouched. The settled
// trial grid and the cells it changed are returned so the caller can reuse
// them (intersection of two trials, or adoption of the surviving one).
function trial(
  grid: Int8Array,
  p: Puzzle,
  ws: Workspace,
  pos: number,
  value: number,
): {
  status: 'contradiction' | 'ok';
  unknown: number;
  settled: Int8Array | null;
  changed: number[];
} {
  const child = grid.slice();
  child[pos] = value;
  const changed: number[] = [pos];
  const st = propagate(
    child,
    p,
    ws,
    [Math.floor(pos / p.width), p.height + (pos % p.width)],
    changed,
  );
  if (st === 'contradiction') {
    return { status: 'contradiction', unknown: -1, settled: null, changed };
  }
  return { status: 'ok', unknown: countUnknown(child), settled: child, changed };
}

// Full probing at the root of a puzzle: line solving, then every unknown cell
// tried both ways. A value that contradicts forces the cell to the other value
// (adopting the whole surviving trial grid); cells both trials agree on are
// set too. Passes repeat until a full pass moves nothing. Bounded by the
// probe work cap, so a loose puzzle cannot eat the whole budget.
function fullProbe(grid: Int8Array, p: Puzzle, ws: Workspace): PropResult {
  const startSolves = lineSolvesPuzzle;
  let st = propagate(grid, p, ws, null);
  if (st !== 'stuck') return st;
  for (let pass = 0; ; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (lineSolvesPuzzle - startSolves > PROBE_LINE_SOLVE_BUDGET) return 'stuck';
      const a = trial(grid, p, ws, cell, FILLED);
      if (a.status === 'contradiction') {
        const b = trial(grid, p, ws, cell, EMPTY);
        if (b.status === 'contradiction') return 'contradiction';
        if (b.settled !== null) grid.set(b.settled);
        moved = true;
        continue;
      }
      const b = trial(grid, p, ws, cell, EMPTY);
      if (b.status === 'contradiction') {
        if (a.settled !== null) grid.set(a.settled);
        moved = true;
        continue;
      }
      if (a.settled !== null && a.unknown === 0) {
        grid.set(a.settled);
        return 'solved';
      }
      if (b.settled !== null && b.unknown === 0) {
        grid.set(b.settled);
        return 'solved';
      }
      // Intersection: cells both trials settled the same way.
      if (a.settled !== null && b.settled !== null) {
        const seen = new Set<number>();
        let changed = false;
        for (const pos of [...a.changed, ...b.changed]) {
          if (seen.has(pos)) continue;
          seen.add(pos);
          if (
            grid[pos] === UNKNOWN &&
            a.settled[pos] !== UNKNOWN &&
            a.settled[pos] === b.settled[pos]
          ) {
            grid[pos] = a.settled[pos];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = propagate(grid, p, ws, null);
          if (r !== 'stuck') return r;
        }
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

interface ProbePick {
  kind: 'contradiction' | 'forced' | 'branch' | 'solved';
  pos: number;
  value: number;
  order: number[];
  solvedGrid: Int8Array | null;
}

// Probe candidate cells: try both values with propagation. A value that
// contradicts forces the cell to the other value; a trial that solves the
// puzzle ends the search at once. Otherwise pick the cell whose worse side
// still forces the most, and try its better side first.
function probeCells(
  grid: Int8Array,
  p: Puzzle,
  ws: Workspace,
  cands: number[],
  unknownBefore: number,
): ProbePick {
  let best: ProbePick | null = null;
  let bestScore = -1;
  let bestMaxGain = -1;
  for (const pos of cands) {
    const resF = trial(grid, p, ws, pos, FILLED);
    if (resF.status === 'contradiction') {
      return { kind: 'forced', pos, value: EMPTY, order: [EMPTY], solvedGrid: null };
    }
    if (resF.settled !== null && resF.unknown === 0) {
      return { kind: 'solved', pos, value: FILLED, order: [FILLED], solvedGrid: resF.settled };
    }
    const resE = trial(grid, p, ws, pos, EMPTY);
    if (resE.status === 'contradiction') {
      return { kind: 'forced', pos, value: FILLED, order: [FILLED], solvedGrid: null };
    }
    if (resE.settled !== null && resE.unknown === 0) {
      return { kind: 'solved', pos, value: EMPTY, order: [EMPTY], solvedGrid: resE.settled };
    }
    const gainF = unknownBefore - resF.unknown;
    const gainE = unknownBefore - resE.unknown;
    const score = Math.min(gainF, gainE);
    const maxGain = Math.max(gainF, gainE);
    if (score > bestScore || (score === bestScore && maxGain > bestMaxGain)) {
      bestScore = score;
      bestMaxGain = maxGain;
      best = {
        kind: 'branch',
        pos,
        value: gainF >= gainE ? FILLED : EMPTY,
        order: gainF >= gainE ? [FILLED, EMPTY] : [EMPTY, FILLED],
        solvedGrid: null,
      };
    }
  }
  if (best === null) return { kind: 'contradiction', pos: -1, value: EMPTY, order: [], solvedGrid: null };
  return best;
}

// Candidate cells to probe: unknown cells of the most constrained lines
// (fewest unknowns first), a few per line, deduplicated.
function candidateCells(
  grid: Int8Array,
  p: Puzzle,
  cands: { isRow: boolean; idx: number; unknown: number }[],
): number[] {
  const out: number[] = [];
  const seen = new Uint8Array(p.width * p.height);
  const take = (isRow: boolean, idx: number, limit: number): void => {
    const { width: w } = p;
    const n = isRow ? w : p.height;
    let got = 0;
    for (let i = 0; i < n && got < limit; i++) {
      const pos = isRow ? idx * w + i : i * w + idx;
      if (grid[pos] === UNKNOWN && seen[pos] === 0) {
        seen[pos] = 1;
        out.push(pos);
        got++;
      }
    }
  };
  for (let t = 0; t < Math.min(3, cands.length); t++) {
    take(cands[t]!.isRow, cands[t]!.idx, t === 0 ? 4 : 2);
  }
  return out;
}

function dfs(
  grid: Int8Array,
  p: Puzzle,
  ws: Workspace,
  depth: number,
  seed: number[] | null,
): boolean {
  if (depth > 6000) throw new BudgetOut();
  let curSeed: number[] | null = seed;
  for (;;) {
    const st = propagate(grid, p, ws, curSeed);
    if (st === 'contradiction') return false;
    if (st === 'solved') return true;
    const unknownBefore = countUnknown(grid);

    // Most constrained lines first: a line's slack (free cells beyond its
    // blocks) predicts how few consistent completions it has, far better
    // than its unknown count alone — a long line can hide few completions.
    const slackOf = (clue: number[], n: number): number => {
      let s = 0;
      for (const b of clue) s += b;
      return n - (s + clue.length - 1);
    };
    const cands: { isRow: boolean; idx: number; unknown: number; slack: number }[] = [];
    for (let y = 0; y < p.height; y++) {
      const u = countUnknownInLine(grid, p, true, y);
      if (u > 0) cands.push({ isRow: true, idx: y, unknown: u, slack: slackOf(p.rows[y], p.width) });
    }
    for (let x = 0; x < p.width; x++) {
      const u = countUnknownInLine(grid, p, false, x);
      if (u > 0) cands.push({ isRow: false, idx: x, unknown: u, slack: slackOf(p.cols[x], p.height) });
    }
    cands.sort((a, b) => a.slack - b.slack || a.unknown - b.unknown);

    // Branch on a whole line when it has few consistent completions. Count
    // every line with unknowns: a line with many unknowns can still hide
    // very few completions (known cells fragment it), and the slack order
    // alone misses those. Counting is O(k*n) a line, cheap against a search
    // node that guesses blind.
    let bestLine: { isRow: boolean; idx: number; unknown: number; slack: number } | null = null;
    let bestCount = Infinity;
    for (const c of cands) {
      const clue = c.isRow ? p.rows[c.idx] : p.cols[c.idx];
      const n = extractLine(grid, p, c.isRow, c.idx, ws.line);
      const count = countCompletions(ws, clue, ws.line, n, 65);
      if (count < 2) return false;
      if (count < bestCount) {
        bestCount = count;
        bestLine = c;
      }
    }
    if (bestLine !== null && bestCount <= 64) {
      const clue = bestLine.isRow ? p.rows[bestLine.idx] : p.cols[bestLine.idx];
      const n = extractLine(grid, p, bestLine.isRow, bestLine.idx, ws.line);
      const comps = enumerateCompletions(ws, clue, ws.line, n, 64);
      for (const comp of comps) {
        const child = grid.slice();
        writeLine(child, p, bestLine.isRow, bestLine.idx, comp, n);
        if (dfs(child, p, ws, depth + 1, lineSeed(p, bestLine.isRow, bestLine.idx))) {
          grid.set(child);
          return true;
        }
      }
      return false;
    }

    // Otherwise probe single cells and branch on the most informative one.
    const cells = candidateCells(grid, p, cands);
    if (cells.length === 0) return false;
    const pick = probeCells(grid, p, ws, cells, unknownBefore);
    if (pick.kind === 'contradiction') return false;
    if (pick.kind === 'solved' && pick.solvedGrid !== null) {
      grid.set(pick.solvedGrid);
      return true;
    }
    if (pick.kind === 'forced') {
      grid[pick.pos] = pick.value;
      curSeed = [Math.floor(pick.pos / p.width), p.height + (pick.pos % p.width)];
      continue;
    }
    for (const value of pick.order) {
      const child = grid.slice();
      child[pick.pos] = value;
      const seed2 = [Math.floor(pick.pos / p.width), p.height + (pick.pos % p.width)];
      if (dfs(child, p, ws, depth + 1, seed2)) {
        grid.set(child);
        return true;
      }
    }
    return false;
  }
}

function solvePuzzle(p: Puzzle): Int8Array {
  const ws = makeWorkspace(p);
  const grid = new Int8Array(p.width * p.height).fill(UNKNOWN);
  lineSolvesPuzzle = 0;
  puzzleBudget =
    p.width * p.height >= BIG_PUZZLE_CELLS
      ? BIG_PUZZLE_LINE_SOLVE_BUDGET
      : PER_PUZZLE_LINE_SOLVE_BUDGET;
  try {
    const probed = fullProbe(grid, p, ws);
    if (probed === 'solved') return grid;
    if (probed === 'stuck') dfs(grid, p, ws, 0, null);
  } catch (e) {
    if (!(e instanceof BudgetOut)) throw e;
  }
  return grid;
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function writeSolution(id: string, p: Puzzle, grid: Int8Array): void {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) {
      row += grid[y * p.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .sort()
    .filter((d) => /^i\d{3}$/.test(d));
  for (const id of ids) {
    let puzzle: Puzzle | null = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch {
      puzzle = null;
    }
    if (puzzle === null) continue;
    let grid: Int8Array;
    try {
      grid = solvePuzzle(puzzle);
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
    }
    writeSolution(id, puzzle, grid);
  }
}

main();
