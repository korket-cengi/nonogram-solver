// Nonogram solver: sound DP line solving + queued propagation + probing + line-branching DFS.
// Deterministic: all search bounded by work budgets, never by the clock,
// so two runs produce identical bytes. Node 22, stdlib only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, E = 1, F = 2; // unknown, empty, filled

// Sound line deduction (superset DP: never deduces a wrong cell, may miss some).
function lineDeduce(clue: number[], line: Int8Array): Int8Array | null {
  const n = line.length, k = clue.length;
  const pref = Array.from({ length: n + 1 }, () => new Uint8Array(k + 1));
  const suff = Array.from({ length: n + 1 }, () => new Uint8Array(k + 1));
  pref[0][0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (line[i - 1] !== F && pref[i - 1][j]) ok = 1;
      if (j > 0) {
        const b = clue[j - 1]!;
        const s = i - b;
        if (s >= 0 && pref[s][j - 1]) {
          let good = 1;
          for (let x = s; x < i; x++) if (line[x] === E) { good = 0; break; }
          if (good && (s === 0 || line[s - 1] !== F)) ok = 1;
        }
      }
      pref[i][j] = ok;
    }
  }
  suff[n][k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let ok = 0;
      if (line[i] !== F && suff[i + 1][j]) ok = 1;
      if (j < k) {
        const b = clue[j]!;
        const e = i + b;
        if (e <= n && suff[e][j + 1]) {
          let good = 1;
          for (let x = i; x < e; x++) if (line[x] === E) { good = 0; break; }
          if (good && (e === n || line[e] !== F)) ok = 1;
        }
      }
      suff[i][j] = ok;
    }
  }
  if (!pref[n][k]) return null;
  const out = new Int8Array(n);
  for (let x = 0; x < n; x++) {
    let canE = 0, canF = 0;
    for (let j = 0; j <= k; j++) if (pref[x][j] && suff[x + 1][j]) { canE = 1; break; }
    for (let j = 0; j < k && !canF; j++) {
      const b = clue[j]!;
      for (let s = x - b + 1; s <= x; s++) {
        const e = s + b;
        if (s < 0 || e > n || !pref[s][j] || !suff[e][j + 1]) continue;
        let good = 1;
        for (let y = s; y < e; y++) if (line[y] === E) { good = 0; break; }
        if (good) { canF = 1; break; }
      }
    }
    if (!canE && !canF) return null;
    out[x] = canF && !canE ? F : !canF && canE ? E : line[x];
  }
  return out;
}

// All placements of a line consistent with its known cells (null if over cap).
function placements(clue: number[], line: Int8Array, cap: number): Int8Array[] | null {
  const n = line.length, k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(E);
  const need = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) need[j] = need[j + 1]! + clue[j]! + (j + 1 < k ? 1 : 0);
  function rec(j: number, pos: number): void {
    if (out.length >= cap) return;
    if (j === k) {
      for (let x = pos; x < n; x++) if (line[x] === F) return;
      out.push(Int8Array.from(cur));
      return;
    }
    const b = clue[j]!;
    for (let s = pos; s + need[j]! <= n; s++) {
      let good = 1;
      for (let x = pos; x < s; x++) if (line[x] === F) { good = 0; break; }
      if (good) for (let x = s; x < s + b; x++) if (line[x] === E) { good = 0; break; }
      if (!good) {
        for (let x = pos; x < s; x++) if (line[x] === F) return;
        continue;
      }
      for (let x = s; x < s + b; x++) cur[x] = F;
      rec(j + 1, s + b + 1);
      for (let x = s; x < s + b; x++) cur[x] = E;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out.length >= cap ? null : out;
}

type Puz = { w: number; h: number; rows: number[][]; cols: number[][] };

function propagate(g: Int8Array, p: Puz, q: number[]): boolean {
  const { w, h } = p;
  const inQ = new Uint8Array(h + w);
  for (const id of q) inQ[id] = 1;
  const row = new Int8Array(w), col = new Int8Array(h);
  let head = 0;
  while (head < q.length) {
    const id = q[head++]!;
    inQ[id] = 0;
    if (id < h) {
      const y = id;
      for (let x = 0; x < w; x++) row[x] = g[y * w + x];
      const d = lineDeduce(p.rows[y]!, row);
      if (!d) return false;
      for (let x = 0; x < w; x++) {
        if (d[x] !== U && g[y * w + x] === U) {
          g[y * w + x] = d[x]!;
          const cid = h + x;
          if (!inQ[cid]) { q.push(cid); inQ[cid] = 1; }
        }
      }
    } else {
      const x = id - h;
      for (let y = 0; y < h; y++) col[y] = g[y * w + x];
      const d = lineDeduce(p.cols[x]!, col);
      if (!d) return false;
      for (let y = 0; y < h; y++) {
        if (d[y] !== U && g[y * w + x] === U) {
          g[y * w + x] = d[y]!;
          if (!inQ[y]) { q.push(y); inQ[y] = 1; }
        }
      }
    }
  }
  return true;
}

function solved(g: Int8Array): boolean {
  for (let i = 0; i < g.length; i++) if (g[i] === U) return false;
  return true;
}

function allLines(p: Puz): number[] {
  const q: number[] = [];
  for (let i = 0; i < p.h + p.w; i++) q.push(i);
  return q;
}

// Probing: tentatively set each unknown cell; if it contradicts, the opposite is forced.
function probe(g: Int8Array, p: Puz, maxProbes: number): boolean {
  const { w, h } = p;
  let probes = 0;
  for (let round = 0; round < 12; round++) {
    if (solved(g)) return true;
    let deduced = false;
    for (let idx = 0; idx < g.length; idx++) {
      if (g[idx] === U) {
        const y = Math.floor(idx / w), x = idx % w;
        for (const v of [F, E]) {
          if (probes++ >= maxProbes) return solved(g);
          const g2 = Int8Array.from(g);
          g2[idx] = v;
          if (!propagate(g2, p, [y, h + x])) {
            g[idx] = v === F ? E : F;
            if (!propagate(g, p, [y, h + x])) return false;
            deduced = true;
            break;
          }
        }
      }
    }
    if (!deduced) break;
  }
  return solved(g);
}

let nodes = 0;
function search(g: Int8Array, p: Puz, budget: number, seed: number[]): Int8Array | null {
  if (++nodes > budget) return null;
  if (!propagate(g, p, seed)) return null;
  if (solved(g)) return g;
  const { w, h } = p;
  // Branch on the line (row or column) with the fewest placements (>1, at most 64).
  let bestId = -1, bestPl: Int8Array[] | null = null;
  const line = new Int8Array(Math.max(w, h));
  outer: for (let y = 0; y < h; y++) {
    let unk = 0;
    for (let x = 0; x < w; x++) if (g[y * w + x] === U) unk++;
    if (!unk) continue;
    for (let x = 0; x < w; x++) line[x] = g[y * w + x];
    const pl = placements(p.rows[y]!, line.subarray(0, w), 65);
    if (pl && pl.length > 1 && (!bestPl || pl.length < bestPl.length)) { bestId = y; bestPl = pl; if (pl.length === 2) break outer; }
  }
  if (!bestPl) {
    outer2: for (let x = 0; x < w; x++) {
      let unk = 0;
      for (let y = 0; y < h; y++) if (g[y * w + x] === U) unk++;
      if (!unk) continue;
      for (let y = 0; y < h; y++) line[y] = g[y * w + x];
      const pl = placements(p.cols[x]!, line.subarray(0, h), 65);
      if (pl && pl.length > 1 && (!bestPl || pl.length < bestPl.length)) { bestId = h + x; bestPl = pl; if (pl.length === 2) break outer2; }
    }
  }
  if (!bestPl) return null;
  const isRow = bestId < h;
  const idx0 = isRow ? bestId : bestId - h;
  for (const pl of bestPl) {
    const g2 = Int8Array.from(g);
    const q: number[] = [];
    if (isRow) {
      for (let x = 0; x < w; x++) {
        if (pl[x] !== U && g2[idx0 * w + x] === U) { g2[idx0 * w + x] = pl[x]!; q.push(h + x); }
      }
    } else {
      for (let y = 0; y < h; y++) {
        if (pl[y] !== U && g2[y * w + idx0] === U) { g2[y * w + idx0] = pl[y]!; q.push(y); }
      }
    }
    const r = search(g2, p, budget, q);
    if (r) return r;
    if (nodes > budget) return null;
  }
  return null;
}

function solvePuzzle(p: Puz): Int8Array {
  const g = new Int8Array(p.w * p.h);
  if (!propagate(g, p, allLines(p))) return g;
  if (solved(g)) return g;
  if (probe(g, p, 120000)) return g;
  nodes = 0;
  const r = search(g, p, 20000 + 4 * p.w * p.h, allLines(p));
  return r ?? g;
}

function parsePuzzle(text: string): Puz {
  const lines = text.trimEnd().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (s: string | undefined) => (s === undefined || s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows: number[][] = [], cols: number[][] = [];
  for (let y = 0; y < h!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w!; x++) cols.push(clue(lines[1 + h! + x]));
  return { w: w!, h: h!, rows, cols };
}

const ids = readdirSync(I).sort();
const jobs = ids.map((id) => {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, p };
}).sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);

for (const { id, p } of jobs) {
  const g = solvePuzzle(p);
  const out: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === F ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
