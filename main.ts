// Nonogram solver for make.fun nonogram-solver-01-run-20261202 (program/v1, Node 22, no dependencies).
//
// These puzzles are planted random grids kept only when exact line solving stalls, so line
// propagation alone determines almost nothing on the large instances; the work is search.
// The solver therefore combines:
//   1. exact line solving by dynamic programming over block placements (forward/backward
//      reachability on (position, block) boundaries), propagated through a queue of dirty lines;
//   2. belief propagation on the row/column factor graph, where each line factor's messages are
//      the exact placement marginals of a weighted version of the same DP;
//   3. decimation: fix the cells belief propagation is most confident about, re-propagate
//      exactly, and backtrack over those decisions when one contradicts;
//   4. a depth-first search with probing and component decomposition as the exact fallback.
// Every budget is a fixed count of rounds/nodes/flips, never a clock reading, and the only
// randomness comes from a fixed-seed PRNG, so two executions write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const COUNT_CAP = 1e9;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].trim().split(/\s+/).map(Number);
  const width = head[0];
  const height = head[1];
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// Deterministic PRNG (mulberry32) seeded from the puzzle text.
function makeRng(seedText) {
  let h = 2166136261;
  for (let i = 0; i < seedText.length; i++) {
    h ^= seedText.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  let a = h >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Line dynamic programming
//
// A line of n cells with block lengths b[0..k-1]. Boundary states (pos, j):
// the first j blocks are placed inside cells [0, pos) and cell pos-1 is empty
// (or pos is 0). A block placed at pos occupies [pos, pos+b[j]) and lands on
// boundary pos+b[j]+1 (the separator cell), or on boundary n when it ends
// exactly at the line's end. All three line routines share this automaton.
// ---------------------------------------------------------------------------

// fits[j*n1+p] (n1 = n+1): block j may start at p given fixed states s[]:
// its cells hold no EMPTY and the cell right after it is not FILLED.
function blockFits(b, s, n) {
  const k = b.length;
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (s[i] === EMPTY ? 1 : 0);
  const fits = new Uint8Array(k * (n + 1));
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (emptyPref[p + len] - emptyPref[p] === 0 && (p + len === n || s[p + len] !== FILLED)) {
        fits[j * (n + 1) + p] = 1;
      }
    }
  }
  return fits;
}

// Exact analysis: forced cells, placement count (capped), per-cell fill
// counts. Returns {ok:false} when no placement fits the states.
function analyzeLine(b, s, n) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const fits = blockFits(b, s, n);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);

  const F = new Uint8Array(n1 * k1);
  F[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      if (!F[pos * k1 + j]) continue;
      if (pos < n && s[pos] !== FILLED) F[(pos + 1) * k1 + j] = 1;
      if (j < k && fits[j * n1 + pos]) F[nextOf(j, pos) * k1 + j + 1] = 1;
    }
  }
  if (!F[n * k1 + k]) return { ok: false };

  const B = new Uint8Array(n1 * k1);
  B[n * k1 + k] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let v = 0;
      if (pos < n && s[pos] !== FILLED && B[(pos + 1) * k1 + j]) v = 1;
      if (!v && j < k && fits[j * n1 + pos] && B[nextOf(j, pos) * k1 + j + 1]) v = 1;
      B[pos * k1 + j] = v;
    }
  }

  const fwd = new Float64Array(n1 * k1);
  const bwd = new Float64Array(n1 * k1);
  fwd[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const c = fwd[pos * k1 + j];
      if (!c) continue;
      if (pos < n && s[pos] !== FILLED) {
        fwd[(pos + 1) * k1 + j] = Math.min(COUNT_CAP, fwd[(pos + 1) * k1 + j] + c);
      }
      if (j < k && fits[j * n1 + pos]) {
        const q = nextOf(j, pos);
        fwd[q * k1 + j + 1] = Math.min(COUNT_CAP, fwd[q * k1 + j + 1] + c);
      }
    }
  }
  bwd[n * k1 + k] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let c = 0;
      if (pos < n && s[pos] !== FILLED) c += bwd[(pos + 1) * k1 + j];
      if (j < k && fits[j * n1 + pos]) c += bwd[nextOf(j, pos) * k1 + j + 1];
      bwd[pos * k1 + j] = Math.min(COUNT_CAP, c);
    }
  }
  const count = bwd[0];

  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  const fill = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (!fits[j * n1 + p] || !F[p * k1 + j]) continue;
      const q = nextOf(j, p);
      if (!B[q * k1 + j + 1]) continue;
      const ways = Math.min(COUNT_CAP, fwd[p * k1 + j] * bwd[q * k1 + j + 1]);
      for (let i = p; i < p + len; i++) {
        canFill[i] = 1;
        fill[i] = Math.min(COUNT_CAP, fill[i] + ways);
      }
      if (p + len < n) canEmpty[p + len] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (F[i * k1 + j] && B[(i + 1) * k1 + j]) {
        canEmpty[i] = 1;
        break;
      }
    }
  }

  const forced = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    if (canFill[i] && !canEmpty[i]) forced[i] = FILLED;
    else if (canEmpty[i] && !canFill[i]) forced[i] = EMPTY;
    else if (!canFill[i] && !canEmpty[i]) return { ok: false };
  }
  return { ok: true, forced, count, fill, F, B, fits };
}

// Weighted marginals for belief propagation: q[i] is the incoming belief that
// cell i is filled (from the perpendicular factor); fixed states s[] clamp
// placements. Returns p[i] = P(cell i filled) under placements weighted by
// prod(q) over filled cells and prod(1-q) over empty cells, or {ok:false}
// when no placement fits the fixed states. Computed in log space: with
// near-certain beliefs the raw products underflow double precision.
// Scaled-arithmetic marginals: every cell weight is doubled (filled 2q,
// empty 2(1-q)), which multiplies every placement's weight by the same 2^n
// and leaves the marginals unchanged while keeping the DP sums in a safe
// range for typical beliefs. Pure multiply-add, no transcendentals. When
// the beliefs are so extreme that the sums still underflow (Z = 0), falls
// back to the log-space computation.
function weightedMarginals(b, s, q, n, sc) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const fits = blockFitsInto(b, s, n, sc);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const blockW = sc.logBlockW;
  blockW.fill(0, 0, k * n1);
  // Block weights via prefix products of 2q (reset at q=0 cells, which
  // no fitting block can cover): one pass instead of a product loop
  // per block placement.
  const pref = sc.diff;
  pref[0] = 1;
  for (let i = 0; i < n; i++) pref[i + 1] = q[i] === 0 ? 1 : pref[i] * 2 * q[i];
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (!fits[j * n1 + p]) continue;
      let w = pref[p + len] / pref[p];
      if (p + len < n) w *= 2 * (1 - q[p + len]);
      blockW[j * n1 + p] = w;
    }
  }
  const fw = sc.lfw;
  const bw = sc.lbw;
  fw.fill(0, 0, n1 * k1);
  bw.fill(0, 0, n1 * k1);
  fw[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const c = fw[pos * k1 + j];
      if (!c) continue;
      if (pos < n && s[pos] !== FILLED) fw[(pos + 1) * k1 + j] += c * 2 * (1 - q[pos]);
      if (j < k && blockW[j * n1 + pos] > 0) fw[nextOf(j, pos) * k1 + j + 1] += c * blockW[j * n1 + pos];
    }
  }
  const Z = fw[n * k1 + k];
  if (!(Z > 0) || !Number.isFinite(Z)) return weightedMarginalsLog(b, s, q, n, sc);
  bw[n * k1 + k] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let c = 0;
      if (pos < n && s[pos] !== FILLED) c += 2 * (1 - q[pos]) * bw[(pos + 1) * k1 + j];
      if (j < k && blockW[j * n1 + pos] > 0) c += blockW[j * n1 + pos] * bw[nextOf(j, pos) * k1 + j + 1];
      bw[pos * k1 + j] = c;
    }
  }
  const p = sc.p;
  const diff = sc.diff;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let start = 0; start + len <= n; start++) {
      const w = blockW[j * n1 + start];
      if (!w) continue;
      const ways = (fw[start * k1 + j] * w * bw[nextOf(j, start) * k1 + j + 1]) / Z;
      if (!ways) continue;
      diff[start] += ways;
      diff[start + len] -= ways;
    }
  }
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += diff[i];
    p[i] = acc;
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) p[i] = 1;
    else if (s[i] === EMPTY) p[i] = 0;
    else p[i] = Math.min(1, Math.max(0, p[i]));
  }
  return { ok: true, p, fw, bw, blockW, Z, scaled: true };
}

function weightedMarginalsLog(b, s, q, n, sc) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const fits = blockFitsInto(b, s, n, sc);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const logQ = sc.logQ;
  const logNotQ = sc.logNotQ;
  for (let i = 0; i < n; i++) {
    logQ[i] = Math.log(q[i]);
    logNotQ[i] = Math.log(1 - q[i]);
  }
  // logBlockW[j*n1+p]: log weight of placing block j at p (covered cells and
  // the separator), -Infinity when the placement breaks a fixed state.
  const logBlockW = sc.logBlockW;
  logBlockW.fill(-Infinity, 0, k * n1);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (!fits[j * n1 + p]) continue;
      // Direct sum, not a sliding window: logQ is -Infinity on fixed EMPTY
      // cells, and window subtraction would turn that into NaN. fits[]
      // guarantees covered cells are not EMPTY, so the sum stays finite.
      let run = 0;
      for (let i = p; i < p + len; i++) run += logQ[i];
      logBlockW[j * n1 + p] = run + (p + len < n ? logNotQ[p + len] : 0);
    }
  }
  const logAdd = (a, c) => {
    if (a === -Infinity) return c;
    if (c === -Infinity) return a;
    return a > c ? a + Math.log1p(Math.exp(c - a)) : c + Math.log1p(Math.exp(a - c));
  };
  const lfw = sc.lfw;
  const lbw = sc.lbw;
  lfw.fill(-Infinity, 0, n1 * k1);
  lbw.fill(-Infinity, 0, n1 * k1);
  lfw[0] = 0;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const c = lfw[pos * k1 + j];
      if (c === -Infinity) continue;
      if (pos < n && s[pos] !== FILLED) {
        lfw[(pos + 1) * k1 + j] = logAdd(lfw[(pos + 1) * k1 + j], c + logNotQ[pos]);
      }
      if (j < k && logBlockW[j * n1 + pos] !== -Infinity) {
        const q2 = nextOf(j, pos);
        lfw[q2 * k1 + j + 1] = logAdd(lfw[q2 * k1 + j + 1], c + logBlockW[j * n1 + pos]);
      }
    }
  }
  const logZ = lfw[n * k1 + k];
  if (logZ === -Infinity) return { ok: false };
  lbw[n * k1 + k] = 0;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let c = -Infinity;
      if (pos < n && s[pos] !== FILLED) c = logAdd(c, logNotQ[pos] + lbw[(pos + 1) * k1 + j]);
      if (j < k && logBlockW[j * n1 + pos] !== -Infinity) {
        c = logAdd(c, logBlockW[j * n1 + pos] + lbw[nextOf(j, pos) * k1 + j + 1]);
      }
      lbw[pos * k1 + j] = c;
    }
  }
  const p = sc.p;
  p.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let start = 0; start + len <= n; start++) {
      const w = logBlockW[j * n1 + start];
      if (w === -Infinity) continue;
      const ways = Math.exp(lfw[start * k1 + j] + w + lbw[nextOf(j, start) * k1 + j + 1] - logZ);
      if (!ways) continue;
      for (let i = start; i < start + len; i++) p[i] += ways;
    }
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) p[i] = 1;
    else if (s[i] === EMPTY) p[i] = 0;
    else p[i] = Math.min(1, Math.max(0, p[i]));
  }
  return { ok: true, p, lfw, lbw, logBlockW, logZ };
}

// blockFits into scratch buffers (returns sc.fits).
function blockFitsInto(b, s, n, sc) {
  const k = b.length;
  const emptyPref = sc.emptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (s[i] === EMPTY ? 1 : 0);
  const fits = sc.fits;
  fits.fill(0, 0, k * (n + 1));
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (emptyPref[p + len] - emptyPref[p] === 0 && (p + len === n || s[p + len] !== FILLED)) {
        fits[j * (n + 1) + p] = 1;
      }
    }
  }
  return fits;
}

// Max-product line messages: like weightedMarginals but max-plus instead of
// sum-product. Returns mu[i], the factor-to-variable message for cell i
// (its own incoming belief divided out in log space). Max-product messages
// polarise toward a single most-likely placement pattern, which decimates
// far better than sum-product beliefs on instances where sum-product BP
// settles into a confidently wrong attractor.
function maxProductMessages(b, s, q, n, sc) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const fits = blockFitsInto(b, s, n, sc);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const logQ = sc.logQ;
  const logNotQ = sc.logNotQ;
  for (let i = 0; i < n; i++) {
    logQ[i] = Math.log(q[i]);
    logNotQ[i] = Math.log(1 - q[i]);
  }
  const blockScore = sc.logBlockW;
  blockScore.fill(-Infinity, 0, k * n1);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (!fits[j * n1 + p]) continue;
      let run = 0;
      for (let i = p; i < p + len; i++) run += logQ[i];
      blockScore[j * n1 + p] = run + (p + len < n ? logNotQ[p + len] : 0);
    }
  }
  const fw = sc.lfw;
  const bw = sc.lbw;
  fw.fill(-Infinity, 0, n1 * k1);
  bw.fill(-Infinity, 0, n1 * k1);
  fw[0] = 0;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const c = fw[pos * k1 + j];
      if (c === -Infinity) continue;
      if (pos < n && s[pos] !== FILLED) {
        const v = c + logNotQ[pos];
        if (v > fw[(pos + 1) * k1 + j]) fw[(pos + 1) * k1 + j] = v;
      }
      if (j < k && blockScore[j * n1 + pos] !== -Infinity) {
        const q2 = nextOf(j, pos);
        const v = c + blockScore[j * n1 + pos];
        if (v > fw[q2 * k1 + j + 1]) fw[q2 * k1 + j + 1] = v;
      }
    }
  }
  if (fw[n * k1 + k] === -Infinity) return { ok: false };
  bw[n * k1 + k] = 0;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let best = -Infinity;
      if (pos < n && s[pos] !== FILLED) best = Math.max(best, logNotQ[pos] + bw[(pos + 1) * k1 + j]);
      if (j < k && blockScore[j * n1 + pos] !== -Infinity) {
        best = Math.max(best, blockScore[j * n1 + pos] + bw[nextOf(j, pos) * k1 + j + 1]);
      }
      bw[pos * k1 + j] = best;
    }
  }
  const scoreCover = sc.scoreCover;
  const scoreEmpty = sc.scoreEmpty;
  scoreCover.fill(-Infinity, 0, n);
  scoreEmpty.fill(-Infinity, 0, n);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (blockScore[j * n1 + p] === -Infinity) continue;
      const q2 = nextOf(j, p);
      const total = fw[p * k1 + j] + blockScore[j * n1 + p] + bw[q2 * k1 + j + 1];
      if (total === -Infinity) continue;
      for (let i = p; i < p + len; i++) if (total > scoreCover[i]) scoreCover[i] = total;
      if (p + len < n) {
        const sepTotal = fw[p * k1 + j] + blockScore[j * n1 + p] + bw[(p + len + 1) * k1 + j + 1];
        if (sepTotal > scoreEmpty[p + len]) scoreEmpty[p + len] = sepTotal;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      const total = fw[i * k1 + j] + logNotQ[i] + bw[(i + 1) * k1 + j];
      if (total > scoreEmpty[i]) scoreEmpty[i] = total;
    }
  }
  const mu = sc.mu;
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) {
      mu[i] = 1;
      continue;
    }
    if (s[i] === EMPTY) {
      mu[i] = 0;
      continue;
    }
    const L = scoreCover[i] - logQ[i] - (scoreEmpty[i] - logNotQ[i]);
    mu[i] = 1 / (1 + Math.exp(-L));
  }
  return { ok: true, mu };
}
// Flip-cost tables for one line under a binary assignment x[] with fixed
// cells s[] (entailed states; placements breaking them are forbidden).
// Returns {cost, flipCost}: cost is the minimum flips to satisfy the clue,
// flipCost[i] is the line's cost after flipping cell i alone. Both come from
// forward/backward min-flip DP tables, so every cell's flip delta is O(1)
// once the tables exist.
function lineFlipTables(b, s, x, n, sc) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const fits = blockFitsInto(b, s, n, sc);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const coverFlips = sc.coverFlips;
  for (let j = 0; j < k; j++) {
    const len = b[j];
    let run = 0;
    for (let i = 0; i < len; i++) run += x[i] === 0 ? 1 : 0;
    for (let p = 0; p + len <= n; p++) {
      if (p > 0) run += (x[p + len - 1] === 0 ? 1 : 0) - (x[p - 1] === 0 ? 1 : 0);
      coverFlips[j * n1 + p] = run;
    }
  }
  const sepFlip = (j, p) => (p + b[j] < n && x[p + b[j]] === 1 ? 1 : 0);
  const INF = 1e9;
  const Df = sc.Df;
  const Db = sc.Db;
  Df.fill(INF, 0, n1 * k1);
  Db.fill(INF, 0, n1 * k1);
  Df[0] = 0;
  for (let pos = 0; pos <= n; pos++) {
    for (let j = 0; j <= k; j++) {
      const c = Df[pos * k1 + j];
      if (c >= INF) continue;
      if (pos < n && s[pos] !== FILLED) {
        const v = c + (x[pos] === 1 ? 1 : 0);
        if (v < Df[(pos + 1) * k1 + j]) Df[(pos + 1) * k1 + j] = v;
      }
      if (j < k && fits[j * n1 + pos]) {
        const q = nextOf(j, pos);
        const v = c + coverFlips[j * n1 + pos] + sepFlip(j, pos);
        if (v < Df[q * k1 + j + 1]) Df[q * k1 + j + 1] = v;
      }
    }
  }
  Db[n * k1 + k] = 0;
  for (let pos = n; pos >= 0; pos--) {
    for (let j = k; j >= 0; j--) {
      if (pos === n && j === k) continue;
      let best = INF;
      if (pos < n && s[pos] !== FILLED) best = Math.min(best, (x[pos] === 1 ? 1 : 0) + Db[(pos + 1) * k1 + j]);
      if (j < k && fits[j * n1 + pos]) {
        best = Math.min(best, coverFlips[j * n1 + pos] + sepFlip(j, pos) + Db[nextOf(j, pos) * k1 + j + 1]);
      }
      Db[pos * k1 + j] = best;
    }
  }
  const cost = Db[0];
  const costCover = sc.costCover;
  const costEmpty = sc.costEmpty;
  costCover.fill(INF, 0, n);
  costEmpty.fill(INF, 0, n);
  for (let j = 0; j < k; j++) {
    const len = b[j];
    for (let p = 0; p + len <= n; p++) {
      if (!fits[j * n1 + p]) continue;
      const q = nextOf(j, p);
      const total = Df[p * k1 + j] + coverFlips[j * n1 + p] + sepFlip(j, p) + Db[q * k1 + j + 1];
      if (total >= INF) continue;
      for (let i = p; i < p + len; i++) if (total < costCover[i]) costCover[i] = total;
      if (p + len < n) {
        const sepTotal = Df[p * k1 + j] + coverFlips[j * n1 + p] + (x[p + len] === 1 ? 1 : 0) + Db[(p + len + 1) * k1 + j + 1];
        if (sepTotal < costEmpty[p + len]) costEmpty[p + len] = sepTotal;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (s[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      const total = Df[i * k1 + j] + (x[i] === 1 ? 1 : 0) + Db[(i + 1) * k1 + j];
      if (total < costEmpty[i]) costEmpty[i] = total;
    }
  }
  const flipCost = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    flipCost[i] = (x[i] === 1 ? costEmpty[i] : costCover[i]) - 1;
  }
  return { cost, flipCost };
}

// Sample one placement of a line from its weighted distribution (the
// forward/backward tables of weightedMarginals): walk the boundary states,
// choosing skip vs place with the exact conditional probabilities. The
// seeded rng makes the sample stream deterministic.
function samplePlacement(b, s, q, n, tables, logNotQ, rng) {
  const k = b.length;
  const k1 = k + 1;
  const n1 = n + 1;
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const placement = new Int8Array(n).fill(EMPTY);
  let pos = 0;
  let j = 0;
  while (pos < n || j < k) {
    let pSkip = 0;
    let pPlace = 0;
    if (tables.scaled) {
      const here = tables.bw[pos * k1 + j];
      if (!(here > 0)) return null;
      if (pos < n && s[pos] !== FILLED) pSkip = (2 * (1 - q[pos]) * tables.bw[(pos + 1) * k1 + j]) / here;
      if (j < k && tables.blockW[j * n1 + pos] > 0) {
        pPlace = (tables.blockW[j * n1 + pos] * tables.bw[nextOf(j, pos) * k1 + j + 1]) / here;
      }
    } else {
      const here = tables.lbw[pos * k1 + j];
      if (pos < n && s[pos] !== FILLED) pSkip = Math.exp(logNotQ[pos] + tables.lbw[(pos + 1) * k1 + j] - here);
      if (j < k && tables.logBlockW[j * n1 + pos] !== -Infinity) {
        pPlace = Math.exp(tables.logBlockW[j * n1 + pos] + tables.lbw[nextOf(j, pos) * k1 + j + 1] - here);
      }
    }
    const total = pSkip + pPlace;
    if (!(total > 0)) return null;
    if (pPlace > 0 && (pSkip === 0 || rng() < pPlace / total)) {
      for (let i = pos; i < pos + b[j]; i++) placement[i] = FILLED;
      pos = nextOf(j, pos);
      j++;
    } else {
      pos++;
    }
  }
  return placement;
}

// Enumerate placements of a line consistent with its states (fixed order:
// blocks as far left as possible first), reusing an analyzeLine result.
function enumeratePlacements(b, s, n, an, limit) {
  const k = b.length;
  const n1 = n + 1;
  const k1 = k + 1;
  const out = [];
  const cur = new Int8Array(n).fill(EMPTY);
  const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
  const rec = (pos, j) => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (s[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    for (let p = pos; p + b[j] <= n; p++) {
      if (p > pos && s[p - 1] === FILLED) break;
      if (!an.fits[j * n1 + p]) continue;
      const q = nextOf(j, p);
      if (!an.B[q * k1 + j + 1]) continue;
      for (let i = p; i < p + b[j]; i++) cur[i] = FILLED;
      rec(q, j + 1);
      for (let i = p; i < p + b[j]; i++) cur[i] = EMPTY;
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Solver
//
// Lines are numbered 0..height-1 for rows, height..height+width-1 for
// columns. `trail` records every cell set from UNKNOWN so decisions can be
// undone to a mark.
// ---------------------------------------------------------------------------

class Solver {
  constructor(puzzle, seedText) {
    this.W = puzzle.width;
    this.H = puzzle.height;
    this.N = this.W * this.H;
    this.lineClue = [];
    this.lineIndex = [];
    for (let y = 0; y < this.H; y++) {
      this.lineClue.push(puzzle.rows[y]);
      const idx = new Int32Array(this.W);
      for (let x = 0; x < this.W; x++) idx[x] = y * this.W + x;
      this.lineIndex.push(idx);
    }
    for (let x = 0; x < this.W; x++) {
      this.lineClue.push(puzzle.cols[x]);
      const idx = new Int32Array(this.H);
      for (let y = 0; y < this.H; y++) idx[y] = y * this.W + x;
      this.lineIndex.push(idx);
    }
    this.grid = new Int8Array(this.N);
    this.trail = [];
    this.unknowns = this.N;
    this.rng = makeRng(seedText);
    this.mR = new Float64Array(this.N).fill(0.5); // row-factor messages
    this.mC = new Float64Array(this.N).fill(0.5); // column-factor messages
    this.belief = new Float64Array(this.N).fill(0.5);
    this.bpDirty = new Uint8Array(this.W + this.H).fill(1);
    this.bpTrailMark = 0;
    this.bpAllDirty = true;
    this.nodes = 0;
    this.nodeBudget = 0;
    this.work = 0;
    this.workBudget = Infinity;
    this.workCap = Infinity;
    this.exhausted = false;
    this.randomize = false;
    this.phase = null;
    this.conflictLine = -1;
    this.lineCache = new Map();
    this.infoCache = new Map();
    this.incomplete = false;
    this.stats = { bpRounds: 0, decimations: 0, backtracks: 0, flips: 0, restarts: 0, propLines: 0 };
    const maxN = Math.max(this.W, this.H);
    let maxK = 0;
    for (const clue of this.lineClue) if (clue.length > maxK) maxK = clue.length;
    this.scratch = {
      emptyPref: new Int32Array(maxN + 1),
      fits: new Uint8Array(maxK * (maxN + 1)),
      F: new Uint8Array((maxN + 1) * (maxK + 1)),
      B: new Uint8Array((maxN + 1) * (maxK + 1)),
      canFill: new Uint8Array(maxN),
      canEmpty: new Uint8Array(maxN),
      forced: new Int8Array(maxN),
      logQ: new Float64Array(maxN),
      logNotQ: new Float64Array(maxN),
      logBlockW: new Float64Array(maxK * (maxN + 1)),
      lfw: new Float64Array((maxN + 1) * (maxK + 1)),
      lbw: new Float64Array((maxN + 1) * (maxK + 1)),
      p: new Float64Array(maxN),
      diff: new Float64Array(maxN + 1),
      mu: new Float64Array(maxN),
      scoreCover: new Float64Array(maxN),
      scoreEmpty: new Float64Array(maxN),
      fwd: new Float64Array((maxN + 1) * (maxK + 1)),
      bwd: new Float64Array((maxN + 1) * (maxK + 1)),
      fill: new Float64Array(maxN),
      parent: new Int32Array(this.N),
      rootCount: new Int32Array(this.N),
      coverFlips: new Int32Array(maxK * (maxN + 1)),
      Df: new Int32Array((maxN + 1) * (maxK + 1)),
      Db: new Int32Array((maxN + 1) * (maxK + 1)),
      costCover: new Int32Array(maxN),
      costEmpty: new Int32Array(maxN),
    };
  }

  gather(line, buf) {
    const idx = this.lineIndex[line];
    for (let i = 0; i < idx.length; i++) buf[i] = this.grid[idx[i]];
    return idx.length;
  }

  setCell(idx, value) {
    const cur = this.grid[idx];
    if (cur === value) return true;
    if (cur !== UNKNOWN) return false;
    this.grid[idx] = value;
    this.trail.push(idx);
    this.unknowns--;
    return true;
  }

  undo(mark) {
    while (this.trail.length > mark) {
      const idx = this.trail.pop();
      if (this.phase) this.phase[idx] = this.grid[idx];
      this.grid[idx] = UNKNOWN;
      this.unknowns++;
    }
    this.bpAllDirty = true;
  }

  crossLine(line, i) {
    return line < this.H ? this.H + i : i;
  }

  // Exact propagation from dirty lines; false on contradiction.
  propagate(dirty) {
    const total = this.W + this.H;
    const inQueue = new Uint8Array(total);
    const queue = [];
    for (const line of dirty) {
      if (!inQueue[line]) {
        inQueue[line] = 1;
        queue.push(line);
      }
    }
    const states = new Int8Array(Math.max(this.W, this.H));
    let head = 0;
    while (head < queue.length) {
      const line = queue[head++];
      inQueue[line] = 0;
      this.stats.propLines++;
      this.work += 0.01;
      const n = this.gather(line, states);
      const forced = this.analyzeForcedCached(line, states, n);
      if (!forced) {
        this.conflictLine = line;
        return false;
      }
      const idx = this.lineIndex[line];
      for (let i = 0; i < n; i++) {
        const f = forced[i];
        if (!f || states[i] === f) continue;
        if (!this.setCell(idx[i], f)) {
          this.conflictLine = line;
          return false;
        }
        const cross = this.crossLine(line, i);
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      }
    }
    return true;
  }

  // Forced cells of a line (or null when no placement fits), computed with
  // reusable scratch buffers: propagation runs this thousands of times.
  // Results are memoised by (line, states): sibling search branches revisit
  // the same line states constantly.
  analyzeForcedCached(line, s, n) {
    const key = line + ':' + Buffer.from(s.buffer, s.byteOffset, n).toString('latin1');
    const hit = this.lineCache.get(key);
    if (hit !== undefined) return hit;
    const forced = this.analyzeForced(this.lineClue[line], s, n);
    const stored = forced ? forced.slice(0, n) : null;
    if (this.lineCache.size > 40000) this.lineCache.clear();
    this.lineCache.set(key, stored);
    return stored;
  }

  analyzeForced(b, s, n) {
    const k = b.length;
    const n1 = n + 1;
    const k1 = k + 1;
    const sc = this.scratch;
    const emptyPref = sc.emptyPref;
    emptyPref[0] = 0;
    for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (s[i] === EMPTY ? 1 : 0);
    const fits = sc.fits;
    fits.fill(0, 0, k * n1);
    for (let j = 0; j < k; j++) {
      const len = b[j];
      for (let p = 0; p + len <= n; p++) {
        if (emptyPref[p + len] - emptyPref[p] === 0 && (p + len === n || s[p + len] !== FILLED)) fits[j * n1 + p] = 1;
      }
    }
    const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
    const F = sc.F;
    const B = sc.B;
    F.fill(0, 0, n1 * k1);
    B.fill(0, 0, n1 * k1);
    F[0] = 1;
    for (let pos = 0; pos <= n; pos++) {
      for (let j = 0; j <= k; j++) {
        if (!F[pos * k1 + j]) continue;
        if (pos < n && s[pos] !== FILLED) F[(pos + 1) * k1 + j] = 1;
        if (j < k && fits[j * n1 + pos]) F[nextOf(j, pos) * k1 + j + 1] = 1;
      }
    }
    if (!F[n * k1 + k]) return null;
    B[n * k1 + k] = 1;
    for (let pos = n; pos >= 0; pos--) {
      for (let j = k; j >= 0; j--) {
        if (pos === n && j === k) continue;
        let v = 0;
        if (pos < n && s[pos] !== FILLED && B[(pos + 1) * k1 + j]) v = 1;
        if (!v && j < k && fits[j * n1 + pos] && B[nextOf(j, pos) * k1 + j + 1]) v = 1;
        B[pos * k1 + j] = v;
      }
    }
    const canFill = sc.canFill;
    const canEmpty = sc.canEmpty;
    canFill.fill(0, 0, n);
    canEmpty.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const len = b[j];
      for (let p = 0; p + len <= n; p++) {
        if (!fits[j * n1 + p] || !F[p * k1 + j]) continue;
        const q = nextOf(j, p);
        if (!B[q * k1 + j + 1]) continue;
        for (let i = p; i < p + len; i++) canFill[i] = 1;
        if (p + len < n) canEmpty[p + len] = 1;
      }
    }
    for (let i = 0; i < n; i++) {
      if (s[i] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (F[i * k1 + j] && B[(i + 1) * k1 + j]) {
          canEmpty[i] = 1;
          break;
        }
      }
    }
    const forced = sc.forced;
    forced.fill(0, 0, n);
    for (let i = 0; i < n; i++) {
      if (canFill[i] && !canEmpty[i]) forced[i] = FILLED;
      else if (canEmpty[i] && !canFill[i]) forced[i] = EMPTY;
      else if (!canFill[i] && !canEmpty[i]) return null;
    }
    return forced;
  }

  allLines() {
    const out = [];
    for (let l = 0; l < this.W + this.H; l++) out.push(l);
    return out;
  }

  // Placement count and per-cell fill counts of a line (scratch buffers, no
  // retained tables): what search needs to rank branch lines.
  analyzeInfo(b, s, n) {
    const k = b.length;
    const n1 = n + 1;
    const k1 = k + 1;
    const sc = this.scratch;
    const fits = blockFitsInto(b, s, n, sc);
    const nextOf = (j, p) => (p + b[j] === n ? n : p + b[j] + 1);
    const fwd = sc.fwd;
    const bwd = sc.bwd;
    fwd.fill(0, 0, n1 * k1);
    bwd.fill(0, 0, n1 * k1);
    fwd[0] = 1;
    for (let pos = 0; pos <= n; pos++) {
      for (let j = 0; j <= k; j++) {
        const c = fwd[pos * k1 + j];
        if (!c) continue;
        if (pos < n && s[pos] !== FILLED) fwd[(pos + 1) * k1 + j] = Math.min(COUNT_CAP, fwd[(pos + 1) * k1 + j] + c);
        if (j < k && fits[j * n1 + pos]) {
          const q = nextOf(j, pos);
          fwd[q * k1 + j + 1] = Math.min(COUNT_CAP, fwd[q * k1 + j + 1] + c);
        }
      }
    }
    if (!fwd[n * k1 + k]) return { ok: false, count: 0, fill: null };
    bwd[n * k1 + k] = 1;
    for (let pos = n; pos >= 0; pos--) {
      for (let j = k; j >= 0; j--) {
        if (pos === n && j === k) continue;
        let c = 0;
        if (pos < n && s[pos] !== FILLED) c += bwd[(pos + 1) * k1 + j];
        if (j < k && fits[j * n1 + pos]) c += bwd[nextOf(j, pos) * k1 + j + 1];
        bwd[pos * k1 + j] = Math.min(COUNT_CAP, c);
      }
    }
    const fill = sc.fill;
    fill.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const len = b[j];
      for (let p = 0; p + len <= n; p++) {
        if (!fits[j * n1 + p]) continue;
        const ways = Math.min(COUNT_CAP, fwd[p * k1 + j] * bwd[nextOf(j, p) * k1 + j + 1]);
        if (!ways) continue;
        for (let i = p; i < p + len; i++) fill[i] = Math.min(COUNT_CAP, fill[i] + ways);
      }
    }
    return { ok: true, count: bwd[0], fill };
  }

  // One belief-propagation sweep direction: update messages from every dirty
  // line of one orientation. `fromRows` true updates mR using mC as input. A
  // line whose incoming messages and fixed cells are unchanged since its last
  // update is skipped; changed messages dirty the perpendicular lines.
  bpSweep(fromRows, damping, mode = 'sum') {
    const { W, H, grid } = this;
    const msgIn = fromRows ? this.mC : this.mR;
    const msgOut = fromRows ? this.mR : this.mC;
    const lines = fromRows ? H : W;
    const states = new Int8Array(Math.max(W, H));
    const q = new Float64Array(Math.max(W, H));
    let maxChange = 0;
    for (let l = 0; l < lines; l++) {
      const line = fromRows ? l : H + l;
      if (!this.bpDirty[line]) continue;
      this.bpDirty[line] = 0;
      const idx = this.lineIndex[line];
      const n = idx.length;
      let hasUnknown = false;
      for (let i = 0; i < n; i++) {
        states[i] = grid[idx[i]];
        if (states[i] === UNKNOWN) hasUnknown = true;
        q[i] = states[i] === FILLED ? 1 : states[i] === EMPTY ? 0 : Math.min(0.999999, Math.max(0.000001, msgIn[idx[i]]));
      }
      if (!hasUnknown) continue;
      let mus;
      if (mode === 'max') {
        const res = maxProductMessages(this.lineClue[line], states, q, n, this.scratch);
        if (!res.ok) {
          if (process.env.MAKEFUN_DEBUG) console.error(`  bpSweep max infeasible line=${line} clue=${this.lineClue[line]}`);
          return false;
        }
        mus = res.mu;
      } else {
        const res = weightedMarginals(this.lineClue[line], states, q, n, this.scratch);
        if (!res.ok) return false;
        mus = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          if (states[i] !== UNKNOWN) continue;
          const p = Math.min(0.999999, Math.max(0.000001, res.p[i]));
          const a = p / q[i];
          const b = (1 - p) / (1 - q[i]);
          mus[i] = a / (a + b);
        }
      }
      for (let i = 0; i < n; i++) {
        if (states[i] !== UNKNOWN) continue;
        const mu = Math.min(0.999999, Math.max(0.000001, mus[i]));
        const next = damping * msgOut[idx[i]] + (1 - damping) * mu;
        const change = Math.abs(next - msgOut[idx[i]]);
        if (change > maxChange) maxChange = change;
        if (change > 2e-4) this.bpDirty[this.crossLine(line, i)] = 1;
        msgOut[idx[i]] = next;
      }
    }
    return maxChange;
  }

  // Run BP for at most `rounds` full rounds; false when a line has no
  // placement under the fixed cells (a contradiction).
  runBP(rounds, damping, mode = 'sum') {
    // Dirty-line skipping means a BP round usually touches a fraction
    // of the lines; charge accordingly.
    this.work += rounds * (this.W + this.H) * 0.06;
    if (this.work >= this.workCap) return true;
    if (this.bpAllDirty) {
      this.bpDirty.fill(1);
      this.bpAllDirty = false;
      this.bpTrailMark = this.trail.length;
    } else if (this.trail.length > this.bpTrailMark) {
      for (let t = this.bpTrailMark; t < this.trail.length; t++) {
        const idx = this.trail[t];
        this.bpDirty[Math.floor(idx / this.W)] = 1;
        this.bpDirty[this.H + (idx % this.W)] = 1;
      }
      this.bpTrailMark = this.trail.length;
    }
    for (let r = 0; r < rounds; r++) {
      this.stats.bpRounds++;
      const c1 = this.bpSweep(true, damping, mode);
      if (c1 === false) return false;
      const c2 = this.bpSweep(false, damping, mode);
      if (c2 === false) return false;
      if (Math.max(c1, c2) < 5e-4) break;
    }
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === FILLED) this.belief[i] = 1;
      else if (this.grid[i] === EMPTY) this.belief[i] = 0;
      else {
        const a = this.mR[i] * this.mC[i];
        const b = (1 - this.mR[i]) * (1 - this.mC[i]);
        this.belief[i] = a / (a + b);
      }
    }
    return true;
  }

  // Decimation: repeatedly fix the most confident unknown cells (a batch,
  // at least one), propagate exactly, and backtrack over single-cell
  // decisions when a batch contradicts. Returns true when solved.
  // Decimation: fix batches of the cells BP is most confident about and
  // propagate exactly. A batch that contradicts is demoted to a single-cell
  // decision on its top cell; single decisions are backtracked
  // chronologically, batches are committed (a wrong batch cell is recovered
  // by later phases, which reset the grid). Returns 'solved', 'stalled'
  // (budget spent), or 'failed' (decisions exhausted).
  decimate(maxSteps, backtrackCap = 300, damping = 0.5, mode = 'sum') {
    const decisions = []; // {idx, value, mark, flipped}
    let lastBatch = null; // {mark, idx, value}
    const backtracksAtStart = this.stats.backtracks;
    const decide = (idx, value, flipped) => {
      const mark = this.trail.length;
      this.setCell(idx, value);
      const row = Math.floor(idx / this.W);
      const col = this.H + (idx % this.W);
      if (this.propagate([row, col])) {
        decisions.push({ idx, value, mark, flipped });
        return true;
      }
      this.undo(mark);
      return false;
    };
    const backtrack = () => {
      if (lastBatch) {
        const { mark, idx, value } = lastBatch;
        lastBatch = null;
        this.undo(mark);
        this.stats.backtracks++;
        if (decide(idx, value, false)) return true;
        if (decide(idx, value === FILLED ? EMPTY : FILLED, true)) return true;
      }
      while (decisions.length > 0) {
        const d = decisions.pop();
        this.undo(d.mark);
        this.stats.backtracks++;
        if (d.flipped) continue;
        if (decide(d.idx, d.value === FILLED ? EMPTY : FILLED, true)) return true;
      }
      return false;
    };

    for (let step = 0; step < maxSteps && this.work < this.workCap; step++) {
      if (this.unknowns === 0) return 'solved';
      if (this.stats.backtracks - backtracksAtStart > backtrackCap) return 'stalled';
      if (!this.runBP(step === 0 ? 80 : 10, damping, mode)) {
        if (!backtrack()) return 'failed';
        continue;
      }
      if (process.env.MAKEFUN_DEBUG_BP && step < 30) {
        let hi = 0;
        let mid = 0;
        for (let i = 0; i < this.N; i++) {
          if (this.grid[i] !== UNKNOWN) continue;
          const c = Math.abs(this.belief[i] - 0.5);
          if (c > 0.49) hi++;
          else if (c > 0.4) mid++;
        }
        console.error(`  step ${step} unknowns=${this.unknowns} conf>0.99:${hi} conf>0.9:${mid} decisions=${decisions.length}`);
      }
      const ranked = [];
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNKNOWN) ranked.push(i);
      }
      ranked.sort((a, b) => Math.abs(this.belief[b] - 0.5) - Math.abs(this.belief[a] - 0.5) || a - b);
      if (ranked.length === 0) return 'solved';
      const topConf = Math.abs(this.belief[ranked[0]] - 0.5);
      let batchSize = 1;
      if (topConf > 0.45) {
        batchSize = Math.max(1, Math.floor(ranked.length / 20));
        while (batchSize < ranked.length && Math.abs(this.belief[ranked[batchSize]] - 0.5) > 0.49) batchSize++;
      }
      const mark = this.trail.length;
      const dirty = new Set();
      for (let t = 0; t < batchSize; t++) {
        const idx = ranked[t];
        this.setCell(idx, this.belief[idx] >= 0.5 ? FILLED : EMPTY);
        dirty.add(Math.floor(idx / this.W));
        dirty.add(this.H + (idx % this.W));
      }
      this.stats.decimations++;
      if (this.propagate([...dirty])) {
        lastBatch = { mark, idx: ranked[0], value: this.belief[ranked[0]] >= 0.5 ? FILLED : EMPTY };
        continue;
      }
      this.undo(mark);
      lastBatch = null;
      const top = ranked[0];
      const value = this.belief[top] >= 0.5 ? FILLED : EMPTY;
      if (decide(top, value, false)) continue;
      if (decide(top, value === FILLED ? EMPTY : FILLED, true)) continue;
      if (!backtrack()) return 'failed';
    }
    return this.unknowns === 0 ? 'solved' : 'stalled';
  }

  // Probe one cell: try both values with exact propagation. Returns
  // {contradiction} when one value is impossible (the other is forced), or
  // {agreed} with cells both trials set alike (also forced), or {} when the
  // probe learns nothing. The grid is restored before returning.
  probeCell(idx) {
    const row = Math.floor(idx / this.W);
    const col = this.H + (idx % this.W);
    const trials = [];
    for (const value of [FILLED, EMPTY]) {
      const mark = this.trail.length;
      this.setCell(idx, value);
      const ok = this.propagate([row, col]);
      if (!ok) {
        this.undo(mark);
        return { contradiction: value };
      }
      trials.push(new Map(this.trail.slice(mark).map((i) => [i, this.grid[i]])));
      this.undo(mark);
    }
    const [a, b] = trials;
    const agreed = [];
    for (const [i, v] of a) if (b.get(i) === v) agreed.push([i, v]);
    return { agreed };
  }

  // Probing decimation: BP ranks the candidates, exact probing turns its
  // confident-but-wrong cells into forced deductions. Each round probes the
  // most confident unknown cells until one yields forced cells; when probing
  // learns nothing, the top cell becomes a backtrackable decision. Starts
  // from the clean propagated state: probing's entailments are only sound
  // relative to decisions it can itself undo.
  probeDecimate(maxRounds, backtrackCap = 400) {
    this.undo(0);
    this.propagate(this.allLines());
    const decisions = [];
    const backtracksAtStart = this.stats.backtracks;
    const decide = (idx, value, flipped) => {
      const mark = this.trail.length;
      this.setCell(idx, value);
      const row = Math.floor(idx / this.W);
      const col = this.H + (idx % this.W);
      if (this.propagate([row, col])) {
        decisions.push({ idx, value, mark, flipped });
        return true;
      }
      this.undo(mark);
      return false;
    };
    const backtrack = () => {
      while (decisions.length > 0) {
        const d = decisions.pop();
        this.undo(d.mark);
        this.stats.backtracks++;
        if (d.flipped) continue;
        if (decide(d.idx, d.value === FILLED ? EMPTY : FILLED, true)) return true;
      }
      return false;
    };
    const applyForced = (cells) => {
      const mark = this.trail.length;
      const dirty = new Set();
      for (const [i, v] of cells) {
        if (!this.setCell(i, v)) {
          this.undo(mark);
          return false;
        }
        dirty.add(Math.floor(i / this.W));
        dirty.add(this.H + (i % this.W));
      }
      if (!this.propagate([...dirty])) {
        this.undo(mark);
        return false;
      }
      return true;
    };

    for (let round = 0; round < maxRounds && this.work < this.workCap; round++) {
      if (this.unknowns === 0) return 'solved';
      if (this.stats.backtracks - backtracksAtStart > backtrackCap) return 'stalled';
      if (!this.runBP(round === 0 ? 80 : 10, 0.5)) {
        if (process.env.MAKEFUN_DEBUG) console.error(`  probe round ${round}: runBP contradiction, decisions=${decisions.length} unknowns=${this.unknowns}`);
        if (!backtrack()) return 'failed';
        continue;
      }
      if (process.env.MAKEFUN_DEBUG && round < 20) console.error(`  probe round ${round}: unknowns=${this.unknowns} decisions=${decisions.length}`);
      const ranked = [];
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNKNOWN) ranked.push(i);
      }
      ranked.sort((a, b) => Math.abs(this.belief[b] - 0.5) - Math.abs(this.belief[a] - 0.5) || a - b);
      if (ranked.length === 0) return 'solved';
      let progressed = false;
      const probeLimit = Math.min(48, ranked.length);
      for (let c = 0; c < probeLimit; c++) {
        const idx = ranked[c];
        if (this.grid[idx] !== UNKNOWN) continue;
        const res = this.probeCell(idx);
        if (res.contradiction !== undefined) {
          const forced = res.contradiction === FILLED ? EMPTY : FILLED;
          if (applyForced([[idx, forced]])) {
            progressed = true;
            break;
          }
          if (!backtrack()) return 'failed';
          progressed = true;
          break;
        }
        if (res.agreed && res.agreed.length > 0) {
          if (applyForced(res.agreed)) {
            progressed = true;
            break;
          }
          if (!backtrack()) return 'failed';
          progressed = true;
          break;
        }
      }
      if (progressed) continue;
      // Probing learned nothing: decide the most confident cell.
      const top = ranked[0];
      const value = this.belief[top] >= 0.5 ? FILLED : EMPTY;
      if (decide(top, value, false)) continue;
      if (decide(top, value === FILLED ? EMPTY : FILLED, true)) continue;
      if (!backtrack()) return 'failed';
    }
    return this.unknowns === 0 ? 'solved' : 'stalled';
  }

  // Min-conflicts local search over a binary grid, starting from the current
  // grid (decimated cells kept, unknowns rounded by belief). Cells fixed by
  // pure propagation from the empty grid (logically entailed) never flip.
  // A line's cost is its minimum flips to satisfy its clue; flip deltas come
  // from cached per-line DP tables, so each flip is cheap. Deterministic:
  // seeded PRNG, fixed flip budget.
  localSearch(flipBudget, entailed) {
    const { W, H, N } = this;
    const x = new Uint8Array(N);
    const lineX = new Uint8Array(Math.max(W, H));
    const lineS = new Int8Array(Math.max(W, H));
    const lineCost = new Int32Array(W + H);
    const cache = new Array(W + H).fill(null);
    const version = new Int32Array(W + H);
    const cacheVersion = new Int32Array(W + H).fill(-1);
    const tables = (line) => {
      if (cacheVersion[line] === version[line]) return cache[line];
      const idx = this.lineIndex[line];
      for (let i = 0; i < idx.length; i++) {
        lineX[i] = x[idx[i]];
        lineS[i] = entailed[idx[i]];
      }
      cache[line] = lineFlipTables(this.lineClue[line], lineS, lineX, idx.length, this.scratch);
      cacheVersion[line] = version[line];
      return cache[line];
    };
    const initFromGrid = () => {
      for (let i = 0; i < N; i++) {
        if (this.grid[i] === FILLED) x[i] = 1;
        else if (this.grid[i] === EMPTY) x[i] = 0;
        else x[i] = this.belief[i] >= 0.5 ? 1 : 0;
      }
    };
    const initRandom = () => {
      for (let i = 0; i < N; i++) {
        if (entailed[i] === FILLED) x[i] = 1;
        else if (entailed[i] === EMPTY) x[i] = 0;
        else x[i] = this.rng() < this.belief[i] ? 1 : 0;
      }
    };
    const refreshCosts = () => {
      let t = 0;
      for (let l = 0; l < W + H; l++) {
        version[l]++;
        lineCost[l] = tables(l).cost;
        t += lineCost[l];
      }
      return t;
    };

    initFromGrid();
    let cost = refreshCosts();
    let best = x.slice();
    let bestCost = cost;
    let sinceImprove = 0;
    const restartAfter = 20000;
    const tabuUntil = new Int32Array(N);
    const weights = new Float64Array(W + H).fill(1);

    for (let flip = 0; flip < flipBudget && cost > 0 && this.work < this.workCap; flip++) {
      this.stats.flips++;
      this.work += 0.2;
      const violated = [];
      for (let l = 0; l < W + H; l++) if (lineCost[l] > 0) violated.push(l);
      if (violated.length === 0) break;
      const line = violated[Math.floor(this.rng() * violated.length)];
      const idx = this.lineIndex[line];
      const lt = tables(line);
      // Candidate flips: free cells whose flip does not hurt this line,
      // best line-delta first, capped so cross-line evaluation stays cheap.
      const cand = [];
      for (let i = 0; i < idx.length; i++) {
        const cell = idx[i];
        if (entailed[cell] !== UNKNOWN) continue;
        if (lt.flipCost[i] > lt.cost) continue;
        cand.push({ cell, pos: i, lineDelta: lt.flipCost[i] - lt.cost });
      }
      cand.sort((a, b) => a.lineDelta - b.lineDelta || a.cell - b.cell);
      let bestDelta = Infinity;
      let bestCell = -1;
      let bestNewRowCost = 0;
      let bestNewColCost = 0;
      let fallbackCell = -1;
      let fallbackDelta = Infinity;
      let fallbackRow = 0;
      let fallbackCol = 0;
      const evalLimit = Math.min(10, cand.length);
      for (let t = 0; t < evalLimit; t++) {
        const { cell, pos, lineDelta } = cand[t];
        const cross = this.crossLine(line, pos);
        const ct = tables(cross);
        const crossPos = line < H ? Math.floor(cell / W) : cell % W;
        const crossDelta = ct.flipCost[crossPos] - ct.cost;
        const row = Math.floor(cell / W);
        const col = H + (cell % W);
        const wDelta = weights[row] * (line < H ? lineDelta : crossDelta) + weights[col] * (line < H ? crossDelta : lineDelta);
        const newRowCost = line < H ? lt.flipCost[pos] : ct.flipCost[crossPos];
        const newColCost = line < H ? ct.flipCost[crossPos] : lt.flipCost[pos];
        if (wDelta < fallbackDelta) {
          fallbackDelta = wDelta;
          fallbackCell = cell;
          fallbackRow = newRowCost;
          fallbackCol = newColCost;
        }
        const tabu = tabuUntil[cell] > flip && cost + (newRowCost - lineCost[row]) + (newColCost - lineCost[col]) >= bestCost;
        if (!tabu && wDelta < bestDelta) {
          bestDelta = wDelta;
          bestCell = cell;
          bestNewRowCost = newRowCost;
          bestNewColCost = newColCost;
        }
      }
      if (bestCell < 0) {
        bestCell = fallbackCell;
        bestNewRowCost = fallbackRow;
        bestNewColCost = fallbackCol;
        bestDelta = fallbackDelta;
      }
      if (bestCell < 0) {
        sinceImprove = restartAfter;
      } else {
        // Dynamic local search: at a weighted local minimum, raise the
        // weights of violated lines so the search is pushed out of it.
        if (bestDelta >= 0) {
          let maxW = 0;
          for (const l of violated) {
            weights[l] += 1;
            if (weights[l] > maxW) maxW = weights[l];
          }
          if (maxW > 100) for (let l = 0; l < W + H; l++) weights[l] = Math.max(1, weights[l] / 2);
        }
        let cell = bestCell;
        let newRowCost = bestNewRowCost;
        let newColCost = bestNewColCost;
        if (bestDelta >= 0 && this.rng() < 0.2 && cand.length > 0) {
          const pick = cand[Math.floor(this.rng() * Math.min(cand.length, 10))];
          cell = pick.cell;
          const row = Math.floor(cell / W);
          const col = H + (cell % W);
          newRowCost = tables(row).flipCost[cell % W];
          newColCost = tables(col).flipCost[row];
        }
        const row = Math.floor(cell / W);
        const col = H + (cell % W);
        x[cell] ^= 1;
        tabuUntil[cell] = flip + 10 + Math.floor(this.rng() * 10);
        cost += newRowCost - lineCost[row] + (newColCost - lineCost[col]);
        lineCost[row] = newRowCost;
        lineCost[col] = newColCost;
        version[row]++;
        version[col]++;
      }
      if (cost < bestCost) {
        bestCost = cost;
        best = x.slice();
        sinceImprove = 0;
        if (process.env.MAKEFUN_DEBUG && bestCost % 10 === 0) console.error(`  ls flip=${flip} bestCost=${bestCost}`);
      } else if (++sinceImprove >= restartAfter) {
        this.stats.restarts++;
        if (this.stats.restarts % 2 === 1) {
          x.set(best);
          for (let i = 0; i < N; i++) {
            if (entailed[i] === UNKNOWN && this.rng() < 0.03) x[i] ^= 1;
          }
        } else {
          initRandom();
        }
        weights.fill(1);
        cost = refreshCosts();
        sinceImprove = 0;
      }
    }
    if (bestCost === 0) {
      this.stats.bestCost = 0;
      for (let i = 0; i < N; i++) this.grid[i] = best[i] === 1 ? FILLED : EMPTY;
      this.unknowns = 0;
      return true;
    }
    // bestGrid consumers (deltaInfo, the exact finishes) expect
    // FILLED/EMPTY cell values; this search works in 0/1. Convert, and
    // keep the incumbent when this round did not actually beat it —
    // overwriting bestGrid with a worse 0/1 grid silently corrupted
    // every later finish's cost tables.
    const converted = new Int8Array(N);
    for (let i = 0; i < N; i++) converted[i] = best[i] === 1 ? FILLED : EMPTY;
    const convertedCost = this.deltaInfo(converted).totalCost;
    const incumbentCost = this.bestGrid ? this.deltaInfo(this.bestGrid).totalCost : Infinity;
    if (convertedCost < incumbentCost) {
      this.bestGrid = converted;
      this.stats.bestCost = convertedCost;
    } else {
      this.stats.bestCost = incumbentCost;
    }
    return false;
  }

  // --- exact DFS fallback (component decomposition + probing) -------------

  smallestComponent() {
    const { grid } = this;
    const parent = this.scratch.parent;
    const rootCount = this.scratch.rootCount;
    const find = (a) => {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    for (let i = 0; i < this.N; i++) parent[i] = grid[i] === UNKNOWN ? i : -1;
    for (const idx of this.lineIndex) {
      let first = -1;
      for (const i of idx) {
        if (grid[i] !== UNKNOWN) continue;
        if (first < 0) first = i;
        else {
          const ra = find(first);
          const rb = find(i);
          if (ra !== rb) parent[ra] = rb;
        }
      }
    }
    const touched = [];
    let bestRoot = -1;
    let bestSize = Infinity;
    for (let i = 0; i < this.N; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const r = find(i);
      if (rootCount[r] === 0) touched.push(r);
      rootCount[r]++;
    }
    for (const r of touched) {
      if (rootCount[r] < bestSize) {
        bestSize = rootCount[r];
        bestRoot = r;
      }
      rootCount[r] = 0;
    }
    if (bestRoot < 0) return null;
    const cells = [];
    for (let i = 0; i < this.N; i++) {
      if (grid[i] === UNKNOWN && find(i) === bestRoot) cells.push(i);
    }
    return cells;
  }

  probe(cells, info) {
    const { W, H } = this;
    const candidates = cells
      .map((idx) => {
        const rc = info.get(Math.floor(idx / W))?.an.count ?? Infinity;
        const cc = info.get(H + (idx % W))?.an.count ?? Infinity;
        return { idx, score: Math.min(rc, cc) };
      })
      .sort((a, b) => a.score - b.score || a.idx - b.idx);
    for (let c = 0; c < Math.min(5, candidates.length); c++) {
      const idx = candidates[c].idx;
      if (this.grid[idx] !== UNKNOWN) continue;
      const row = Math.floor(idx / W);
      const col = H + (idx % W);
      const trials = [];
      let contradiction = -1;
      for (const value of [FILLED, EMPTY]) {
        const mark = this.trail.length;
        this.setCell(idx, value);
        const ok = this.propagate([row, col]);
        if (!ok) {
          contradiction = value;
          this.undo(mark);
          break;
        }
        trials.push(new Map(this.trail.slice(mark).map((i) => [i, this.grid[i]])));
        this.undo(mark);
      }
      if (contradiction >= 0) {
        const mark = this.trail.length;
        this.setCell(idx, contradiction === FILLED ? EMPTY : FILLED);
        if (!this.propagate([row, col])) {
          this.undo(mark);
          // Both values of this cell contradict: some fixed cell on
          // its lines (or the propagation conflict line) is wrong.
          // Name them so knotRepair frees suspects precisely instead
          // of by belief margin alone.
          this.probeConflict = [row, col, this.conflictLine];
          return null;
        }
        return true;
      }
      const [a, b] = trials;
      const agreed = [];
      for (const [i, v] of a) if (b.get(i) === v) agreed.push([i, v]);
      if (agreed.length > 0) {
        const mark = this.trail.length;
        const dirty = new Set();
        for (const [i, v] of agreed) {
          this.setCell(i, v);
          dirty.add(Math.floor(i / W));
          dirty.add(H + (i % W));
        }
        if (!this.propagate([...dirty])) {
          this.undo(mark);
          this.probeConflict = [row, col, this.conflictLine];
          return null;
        }
        return true;
      }
    }
    return false;
  }

  search() {
    if (this.exhausted) return false;
    if (this.work >= this.workCap) {
      this.exhausted = true;
      return false;
    }
    // Charge per node tracks the propagation a node actually triggers,
    // which is local to the branched component; the old rate
    // (4 + unknowns * 0.02) starved every exact finish to a handful of
    // nodes per phase slice.
    this.work += 0.5 + this.unknowns * 0.0012;
    if (++this.nodes > this.nodeBudget) {
      this.exhausted = true;
      return false;
    }
    if (process.env.MAKEFUN_DEBUG && this.nodes % 200 === 0) console.error(`  search nodes=${this.nodes} unknowns=${this.unknowns} propLines=${this.stats.propLines}`);
    if (this.unknowns === 0) return true;
    const cells = this.smallestComponent();
    if (!cells) return true;
    const { W, H } = this;
    const states = new Int8Array(Math.max(W, H));
    const info = new Map();
    let branchLine = -1;
    let branchCount = Infinity;
    const lineSet = new Set();
    for (const idx of cells) {
      lineSet.add(Math.floor(idx / W));
      lineSet.add(H + (idx % W));
    }
    for (const line of lineSet) {
      const n = this.gather(line, states);
      // Cache per-line placement counts by line state: most lines are
      // unchanged between search nodes, and recomputing their DP each
      // node dominated node cost.
      const key = line + ':' + String.fromCharCode(...states.subarray(0, n));
      let cached = this.infoCache.get(key);
      if (!cached) {
        const an = this.analyzeInfo(this.lineClue[line], states, n);
        cached = { ok: an.ok, count: an.count, fill: an.fill ? an.fill.slice(0, n) : null };
        if (this.infoCache.size > 30000) this.infoCache.clear();
        this.infoCache.set(key, cached);
      }
      info.set(line, { an: cached, states: states.slice(0, n) });
      if (cached.ok && cached.count >= 2 && cached.count < branchCount) {
        branchCount = cached.count;
        branchLine = line;
      }
    }
    const probed = cells.length <= 250 ? this.probe(cells, info) : false;
    if (probed === null) return false;
    if (probed) {
      const mark = this.trail.length;
      if (this.search()) return true;
      this.undo(mark);
      return false;
    }
    if (branchLine >= 0) {
      // Branch on placements of the tightest line: enumerate them all when
      // there are few, otherwise sample from the BP-weighted distribution
      // and try the best-scoring candidates. Fixing a whole line constrains
      // far more than fixing one cell.
      const { an, states: lineStates } = info.get(branchLine);
      const idx = this.lineIndex[branchLine];
      const n = idx.length;
      let placements;
      if (branchCount <= 600) {
        const full = analyzeLine(this.lineClue[branchLine], lineStates, n);
        if (!full.ok) return false;
        placements = enumeratePlacements(this.lineClue[branchLine], lineStates, n, full, 600);
      } else {
        const perp = branchLine < H ? this.mC : this.mR;
        const q = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          q[i] = lineStates[i] === FILLED ? 1 : lineStates[i] === EMPTY ? 0 : Math.min(0.999999, Math.max(0.000001, perp[idx[i]]));
        }
        const tables = weightedMarginals(this.lineClue[branchLine], lineStates, q, n, this.scratch);
        if (!tables.ok) return false;
        const seen = new Map();
        for (let t = 0; t < 64; t++) {
          const pl = samplePlacement(this.lineClue[branchLine], lineStates, q, n, tables, this.scratch.logNotQ, this.rng);
          if (!pl) continue;
          const key = String.fromCharCode(...pl);
          if (!seen.has(key)) seen.set(key, pl);
        }
        placements = [...seen.values()];
        // Always offer the incumbent's own placement for this line when
        // it is clue-consistent: it is the single most likely correct
        // placement and sampling may miss it.
        if (this.bestGrid) {
          const pl = new Int8Array(n);
          let consistent = true;
          for (let i = 0; i < n; i++) {
            pl[i] = lineStates[i] !== UNKNOWN ? lineStates[i] : this.bestGrid[idx[i]];
            if (lineStates[i] !== UNKNOWN && pl[i] !== lineStates[i]) consistent = false;
          }
          if (consistent) {
            const blocks = [];
            let run = 0;
            for (let i = 0; i < n; i++) {
              if (pl[i] === FILLED) run++;
              else if (run > 0) { blocks.push(run); run = 0; }
            }
            if (run > 0) blocks.push(run);
            const clue = this.lineClue[branchLine];
            if (blocks.length === clue.length && blocks.every((v, i) => v === clue[i])) placements.push(pl);
          }
        }
      }
      const scored = placements.map((placement) => {
        let score = 0;
        for (let i = 0; i < n; i++) {
          if (lineStates[i] !== UNKNOWN) continue;
          score += placement[i] === FILLED ? this.belief[idx[i]] : 1 - this.belief[idx[i]];
          // The incumbent grid is usually right on most cells; trying
          // placements that agree with it first finds LNS solutions
          // orders of magnitude sooner.
          if (this.bestGrid && !this.noBestBonus && placement[i] === this.bestGrid[idx[i]]) score += 1.5;
        }
        if (this.randomize) score += this.rng() * 3;
        return { placement, score };
      });
      scored.sort((a, b) => b.score - a.score);
      // Trying every placement of a loose line is hopeless; cap the
      // tries and mark the search incomplete so callers do not mistake
      // a truncated failure for a proof of unsatisfiability.
      const tryLimit = branchCount <= 600 ? scored.length : Math.min(48, scored.length);
      if (tryLimit < scored.length) this.incomplete = true;
      for (let t = 0; t < tryLimit; t++) {
        const { placement } = scored[t];
        const mark = this.trail.length;
        const dirty = [branchLine];
        let ok = true;
        for (let i = 0; i < n; i++) {
          if (lineStates[i] === UNKNOWN) {
            if (!this.setCell(idx[i], placement[i])) {
              ok = false;
              break;
            }
            dirty.push(this.crossLine(branchLine, i));
          }
        }
        if (ok && this.propagate(dirty) && this.search()) return true;
        this.undo(mark);
        if (this.exhausted) return false;
      }
      return false;
    }
    // Branch on the cell belief propagation is most confident about (falling
    // back to the tightest line when beliefs are flat), likelier value first.
    let bestIdx = -1;
    let bestConf = -1;
    let bestScore = Infinity;
    for (const idx of cells) {
      const conf = Math.abs(this.belief[idx] - 0.5);
      const rc = info.get(Math.floor(idx / W))?.an.count ?? Infinity;
      const cc = info.get(H + (idx % W))?.an.count ?? Infinity;
      const score = Math.min(rc, cc);
      if (conf > bestConf || (conf === bestConf && score < bestScore)) {
        bestConf = conf;
        bestScore = score;
        bestIdx = idx;
      }
    }
    const order = this.belief[bestIdx] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (this.randomize && this.rng() < 0.2) order.reverse();
    const row = Math.floor(bestIdx / W);
    const col = H + (bestIdx % W);
    for (const value of order) {
      const mark = this.trail.length;
      this.setCell(bestIdx, value);
      if (this.propagate([row, col]) && this.search()) return true;
      this.undo(mark);
      if (this.exhausted) return false;
    }
    return false;
  }

  // Lookahead decimation: probe every unknown cell in both values with
  // exact propagation. A branch that contradicts forces the other value
  // (failed literal); cells forced identically in both branches are forced
  // outright; otherwise decide the cell whose branches force the most
  // (product heuristic), with chronological backtracking. Probing uses the
  // exact line DP, so it sees consequences BP cannot.
  lookaheadDecimate(probeBudget) {
    // Start from a clean state: decimation's permanent batch commits can
    // leave a propagation-consistent but unsatisfiable residue.
    this.undo(0);
    this.propagate(this.allLines());
    const decisions = []; // {idx, value, mark, flipped}
    let probes = 0;
    const probe = (idx, value) => {
      const mark = this.trail.length;
      this.setCell(idx, value);
      const row = Math.floor(idx / this.W);
      const col = this.H + (idx % this.W);
      const ok = this.propagate([row, col]);
      let forced = null;
      let forcedVals = null;
      if (ok) {
        forced = this.trail.slice(mark + 1);
        forcedVals = forced.map((c) => this.grid[c]);
      }
      this.undo(mark);
      return { ok, forced, forcedVals };
    };
    const applyCells = (cells) => {
      const dirty = [];
      for (const [idx, value] of cells) {
        if (this.grid[idx] !== UNKNOWN) {
          if (this.grid[idx] !== value) return false;
          continue;
        }
        if (!this.setCell(idx, value)) return false;
        dirty.push(Math.floor(idx / this.W), this.H + (idx % this.W));
      }
      return this.propagate(dirty);
    };
    const backtrack = () => {
      while (decisions.length > 0) {
        const d = decisions.pop();
        this.undo(d.mark);
        if (d.flipped) continue;
        const nd = { idx: d.idx, value: d.value === FILLED ? EMPTY : FILLED, mark: this.trail.length, flipped: true };
        decisions.push(nd);
        if (applyCells([[nd.idx, nd.value]])) return true;
        decisions.pop();
      }
      return false;
    };
    while (probes < probeBudget) {
      if (this.unknowns === 0) return true;
      this.runBP(25, 0.5);
      const order = [];
      for (let i = 0; i < this.N; i++) if (this.grid[i] === UNKNOWN) order.push(i);
      order.sort((a, b) => Math.abs(this.belief[b] - 0.5) - Math.abs(this.belief[a] - 0.5));
      let appliedForcing = false;
      let bestCell = -1;
      let bestScore = -1;
      let bestValue = FILLED;
      let contradiction = false;
      for (const idx of order) {
        if (probes >= probeBudget) break;
        if (this.grid[idx] !== UNKNOWN) continue;
        probes++;
        const f = probe(idx, FILLED);
        if (!f.ok) {
          if (!applyCells([[idx, EMPTY]])) {
            contradiction = true;
            break;
          }
          appliedForcing = true;
          continue;
        }
        const e = probe(idx, EMPTY);
        if (!e.ok) {
          if (!applyCells([[idx, FILLED]])) {
            contradiction = true;
            break;
          }
          appliedForcing = true;
          continue;
        }
        // Cells forced to the same value in both branches are forced now.
        const eMap = new Map();
        e.forced.forEach((c, t) => eMap.set(c, e.forcedVals[t]));
        const common = [];
        f.forced.forEach((c, t) => {
          if (eMap.get(c) === f.forcedVals[t]) common.push([c, f.forcedVals[t]]);
        });
        if (common.length > 0) {
          if (!applyCells(common)) {
            contradiction = true;
            break;
          }
          appliedForcing = true;
        }
        const score = f.forced.length * e.forced.length + f.forced.length + e.forced.length;
        if (score > bestScore) {
          bestScore = score;
          bestCell = idx;
          bestValue = f.forced.length > e.forced.length ? FILLED : e.forced.length > f.forced.length ? EMPTY : this.belief[idx] >= 0.5 ? FILLED : EMPTY;
        }
      }
      if (this.unknowns === 0) return true;
      if (contradiction) {
        if (!backtrack()) return false;
        continue;
      }
      if (appliedForcing) continue;
      if (bestCell < 0) return this.unknowns === 0;
      const d = { idx: bestCell, value: bestValue, mark: this.trail.length, flipped: false };
      decisions.push(d);
      if (!applyCells([[bestCell, bestValue]])) {
        decisions.pop();
        if (!backtrack()) return false;
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  lookahead probes=${probes} decisions=${decisions.length} unknowns=${this.unknowns}`);
    }
    return this.unknowns === 0;
  }

  // Backtrackable BP decimation: batches of confident cells are committed
  // for speed, but every committed cell is an individual decision frame, so
  // a contradiction — immediate or exposed later by probing — backtracks
  // chronologically (flipping the most recent unflipped decision) instead
  // of painting the search into an unsatisfiable corner. Probing rounds on
  // small residues add failed-literal and common-consequence forcings.
  decimate2(stepBudget, probeBudget, mode) {
    const frames = []; // {idx, value, mark, flipped}
    let probes = 0;
    let steps = 0;
    const applyFrame = (f) => {
      if (!this.setCell(f.idx, f.value)) return false;
      return this.propagate([Math.floor(f.idx / this.W), this.H + (f.idx % this.W)]);
    };
    const backtrack = () => {
      while (frames.length > 0) {
        const f = frames.pop();
        this.undo(f.mark);
        if (f.flipped) continue;
        const nf = { idx: f.idx, value: f.value === FILLED ? EMPTY : FILLED, mark: this.trail.length, flipped: true };
        frames.push(nf);
        if (applyFrame(nf)) return true;
        frames.pop();
      }
      return false;
    };
    const probe = (idx, value) => {
      this.work += 0.15;
      const mark = this.trail.length;
      this.setCell(idx, value);
      const ok = this.propagate([Math.floor(idx / this.W), this.H + (idx % this.W)]);
      let forced = null;
      let forcedVals = null;
      if (ok) {
        forced = this.trail.slice(mark + 1);
        forcedVals = forced.map((c) => this.grid[c]);
      }
      this.undo(mark);
      return { ok, forced, forcedVals };
    };
    const applyCells = (cells) => {
      const dirty = [];
      for (const [idx, value] of cells) {
        if (this.grid[idx] !== UNKNOWN) {
          if (this.grid[idx] !== value) return false;
          continue;
        }
        if (!this.setCell(idx, value)) return false;
        dirty.push(Math.floor(idx / this.W), this.H + (idx % this.W));
      }
      return this.propagate(dirty);
    };
    // One probing round; returns 'ok' | 'contradiction' | 'budget'.
    const probingRound = () => {
      let applied = false;
      for (let idx = 0; idx < this.N; idx++) {
        if (probes >= probeBudget) return applied ? 'ok' : 'budget';
        if (this.grid[idx] !== UNKNOWN) continue;
        probes++;
        const f = probe(idx, FILLED);
        if (!f.ok) {
          if (!applyCells([[idx, EMPTY]])) return 'contradiction';
          applied = true;
          continue;
        }
        const e = probe(idx, EMPTY);
        if (!e.ok) {
          if (!applyCells([[idx, FILLED]])) return 'contradiction';
          applied = true;
          continue;
        }
        const eMap = new Map();
        e.forced.forEach((c, t) => eMap.set(c, e.forcedVals[t]));
        const common = [];
        f.forced.forEach((c, t) => {
          if (eMap.get(c) === f.forcedVals[t]) common.push([c, f.forcedVals[t]]);
        });
        if (common.length > 0) {
          if (!applyCells(common)) return 'contradiction';
          applied = true;
        }
      }
      return 'ok';
    };

    while (steps < stepBudget && this.work < this.workCap) {
      if (this.unknowns === 0) return true;
      steps++;
      if (mode === 'max') this.runBP(8, 0.5, 'max');
      else if (mode === 'sum') this.runBP(8, 0.5);
      if (this.unknowns <= 1500 && probes < probeBudget && steps % 4 === 0) {
        const r = probingRound();
        if (r === 'contradiction') {
          if (!backtrack()) return false;
          continue;
        }
        if (this.unknowns === 0) return true;
        if (mode === 'max') this.runBP(8, 0.5, 'max');
        else if (mode === 'sum') this.runBP(8, 0.5);
      }
      // Rank unknown cells by BP confidence.
      const ranked = [];
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNKNOWN) ranked.push(i);
      }
      ranked.sort((a, b) => Math.abs(this.belief[b] - 0.5) - Math.abs(this.belief[a] - 0.5));
      if (ranked.length === 0) return true;
      const batchSize = Math.max(1, Math.min(40, Math.floor(ranked.length / 20)));
      const batch = ranked.slice(0, batchSize);
      const batchStartMark = this.trail.length;
      const batchFrames = [];
      for (const idx of batch) {
        const f = { idx, value: this.belief[idx] >= 0.5 ? FILLED : EMPTY, mark: this.trail.length, flipped: false };
        batchFrames.push(f);
        frames.push(f);
        this.setCell(idx, f.value);
      }
      const dirty = [];
      for (const idx of batch) dirty.push(Math.floor(idx / this.W), this.H + (idx % this.W));
      if (this.propagate(dirty)) continue;
      // Batch contradiction: undo it, replay cells one by one.
      this.undo(batchStartMark);
      frames.length -= batchFrames.length;
      let replayOk = true;
      for (const bf of batchFrames) {
        const f = { idx: bf.idx, value: bf.value, mark: this.trail.length, flipped: false };
        frames.push(f);
        if (applyFrame(f)) continue;
        // This cell contradicts: flip it.
        frames.pop();
        this.undo(f.mark);
        const nf = { idx: bf.idx, value: bf.value === FILLED ? EMPTY : FILLED, mark: this.trail.length, flipped: true };
        frames.push(nf);
        if (!applyFrame(nf)) {
          frames.pop();
          replayOk = false;
          break;
        }
      }
      if (!replayOk && !backtrack()) {
        if (process.env.MAKEFUN_DEBUG) console.error(`  decimate2 exhausted mode=${mode} steps=${steps} unknowns=${this.unknowns} work=${Math.round(this.work)}/${Math.round(this.workCap)}`);
        return false;
      }
      if (process.env.MAKEFUN_DEBUG && steps % 20 === 0) {
        console.error(`  decimate2 steps=${steps} frames=${frames.length} unknowns=${this.unknowns} probes=${probes}`);
      }
    }
    if (process.env.MAKEFUN_DEBUG) console.error(`  decimate2 exit mode=${mode} steps=${steps} frames=${frames.length} unknowns=${this.unknowns} work=${Math.round(this.work)}/${Math.round(this.workCap)}`);
    return this.unknowns === 0;
  }

  // Line-based local search. Cost of a line = minimum Hamming distance to
  // a clue-satisfying placement (DP). A move re-places one violated line
  // optimally against the current cross-line flip deltas (weighted DP), so
  // each move can fix dozens of cells at once. Deterministic PRNG drives
  // perturbation and restarts.
  buildCostTables(line, cells) {
    const b = this.lineClue[line];
    const n = cells.length;
    const k = b.length;
    const k1 = k + 1;
    const emptyPrefix = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) emptyPrefix[i + 1] = emptyPrefix[i] + (cells[i] === EMPTY ? 1 : 0);
    const blockCost = (pos, j) => emptyPrefix[pos + b[j]] - emptyPrefix[pos];
    const sepCost = (pos, j) => (pos + b[j] < n && cells[pos + b[j]] === FILLED ? 1 : 0);
    const nextOf = (j, pos) => (pos + b[j] === n ? n : pos + b[j] + 1);
    const INF = 1e9;
    const F = new Float64Array((n + 1) * k1).fill(INF);
    F[0] = 0;
    for (let pos = 0; pos <= n; pos++) {
      for (let j = 0; j <= k; j++) {
        const d = F[pos * k1 + j];
        if (d >= INF) continue;
        if (pos < n) {
          const nd = d + (cells[pos] === FILLED ? 1 : 0);
          if (nd < F[(pos + 1) * k1 + j]) F[(pos + 1) * k1 + j] = nd;
        }
        if (j < k && pos + b[j] <= n) {
          const q = nextOf(j, pos);
          const nd = d + blockCost(pos, j) + sepCost(pos, j);
          if (nd < F[q * k1 + j + 1]) F[q * k1 + j + 1] = nd;
        }
      }
    }
    const B = new Float64Array((n + 1) * k1).fill(INF);
    B[n * k1 + k] = 0;
    for (let pos = n; pos >= 0; pos--) {
      for (let j = k; j >= 0; j--) {
        if (pos === n && j === k) continue;
        let best = INF;
        if (pos < n) best = Math.min(best, (cells[pos] === FILLED ? 1 : 0) + B[(pos + 1) * k1 + j]);
        if (j < k && pos + b[j] <= n) best = Math.min(best, blockCost(pos, j) + sepCost(pos, j) + B[nextOf(j, pos) * k1 + j + 1]);
        B[pos * k1 + j] = best;
      }
    }
    return { F, B, cost: F[n * k1 + k], blockCost, sepCost, nextOf, k1 };
  }

  costWithCell(line, cells, tables, i, v) {
    const b = this.lineClue[line];
    const n = cells.length;
    const k = b.length;
    const { F, B, blockCost, sepCost, nextOf, k1 } = tables;
    let best = Infinity;
    if (v === EMPTY) {
      const mismatch = cells[i] === FILLED ? 1 : 0;
      for (let j = 0; j <= k; j++) {
        const cand = F[i * k1 + j] + mismatch + B[(i + 1) * k1 + j];
        if (cand < best) best = cand;
      }
      for (let j = 0; j < k; j++) {
        const pos = i - b[j];
        if (pos < 0) continue;
        const cand = F[pos * k1 + j] + blockCost(pos, j) + mismatch + B[nextOf(j, pos) * k1 + j + 1];
        if (cand < best) best = cand;
      }
    } else {
      for (let j = 0; j < k; j++) {
        for (let pos = Math.max(0, i - b[j] + 1); pos <= i && pos + b[j] <= n; pos++) {
          const cand = F[pos * k1 + j] + blockCost(pos, j) + sepCost(pos, j) + B[nextOf(j, pos) * k1 + j + 1];
          if (cand < best) best = cand;
        }
      }
    }
    return best;
  }

  // Placement of `line` minimising sum of per-cell weights wF/wE.
  weightedPlacement(line, wF, wE) {
    const b = this.lineClue[line];
    const n = wF.length;
    const k = b.length;
    const k1 = k + 1;
    const nextOf = (j, pos) => (pos + b[j] === n ? n : pos + b[j] + 1);
    const wFpre = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) wFpre[i + 1] = wFpre[i] + wF[i];
    const INF = Infinity;
    const F = new Float64Array((n + 1) * k1).fill(INF);
    const par = new Int32Array((n + 1) * k1).fill(-1);
    const parKind = new Int8Array((n + 1) * k1);
    F[0] = 0;
    for (let pos = 0; pos <= n; pos++) {
      for (let j = 0; j <= k; j++) {
        const d = F[pos * k1 + j];
        if (d === INF) continue;
        if (pos < n && d + wE[pos] < F[(pos + 1) * k1 + j]) {
          F[(pos + 1) * k1 + j] = d + wE[pos];
          par[(pos + 1) * k1 + j] = pos * k1 + j;
          parKind[(pos + 1) * k1 + j] = 0;
        }
        if (j < k && pos + b[j] <= n) {
          const q = nextOf(j, pos);
          const nd = d + (wFpre[pos + b[j]] - wFpre[pos]) + (pos + b[j] < n ? wE[pos + b[j]] : 0);
          if (nd < F[q * k1 + j + 1]) {
            F[q * k1 + j + 1] = nd;
            par[q * k1 + j + 1] = pos * k1 + j;
            parKind[q * k1 + j + 1] = 1;
          }
        }
      }
    }
    const placement = new Int8Array(n).fill(EMPTY);
    let node = n * k1 + k;
    while (node > 0) {
      const p = par[node];
      if (p < 0) break;
      if (parKind[node] === 1) {
        const pos = Math.floor(p / k1);
        const j = p % k1;
        for (let i = pos; i < pos + b[j]; i++) placement[i] = FILLED;
      }
      node = p;
    }
    return { placement, weight: F[n * k1 + k] };
  }

  lineLocalSearch(moveBudget, restarts, seedSalt = 0) {
    const totalLines = this.W + this.H;
    // A fixed salt per call keeps the run deterministic while letting
    // the second line-LS round sample different restarts instead of
    // replaying the first round's random stream on a similar grid.
    let rngState = (0x9e3779b9 ^ Math.imul(seedSalt + 1, 0x85ebca6b)) >>> 0;
    if (rngState === 0) rngState = 0x9e3779b9;
    const rand = () => {
      rngState ^= rngState << 13;
      rngState ^= rngState >>> 17;
      rngState ^= rngState << 5;
      return (rngState >>> 0) / 4294967296;
    };
    const bin = new Int8Array(this.N);
    // The incumbent from earlier phases is the grid to beat; restarts
    // below seed from it and only replace it on a strict improvement.
    let bestBin = this.bestGrid ? Int8Array.from(this.bestGrid) : null;
    let bestCost = bestBin ? this.deltaInfo(bestBin).totalCost : Infinity;
    // A complete grid satisfying every clue of one orientation: sample
    // each line's placement from the BP marginals of the crossing
    // messages. Starting a restart row- or column-consistent reaches a
    // far lower cost than rounding beliefs cell by cell.
    const sampledInit = (fromRows, temper) => {
      const states = new Int8Array(Math.max(this.W, this.H));
      const q = new Float64Array(Math.max(this.W, this.H));
      const lines = fromRows ? this.H : this.W;
      for (let l = 0; l < lines; l++) {
        const line = fromRows ? l : this.H + l;
        const idx = this.lineIndex[line];
        const n = idx.length;
        const msg = fromRows ? this.mC : this.mR;
        for (let i = 0; i < n; i++) {
          states[i] = this.grid[idx[i]];
          const m = states[i] === FILLED ? 1 : states[i] === EMPTY ? 0 : msg[idx[i]];
          q[i] = Math.min(0.999999, Math.max(0.000001, 0.5 + (m - 0.5) * temper));
        }
        const tables = weightedMarginals(this.lineClue[line], states, q, n, this.scratch);
        const pl = tables.ok ? samplePlacement(this.lineClue[line], states, q, n, tables, this.scratch.logNotQ, rand) : null;
        for (let i = 0; i < n; i++) bin[idx[i]] = pl ? pl[i] : this.belief[idx[i]] >= 0.5 ? FILLED : EMPTY;
      }
    };
    const initBin = (noise, restartIdx) => {
      if (restartIdx === 0 && this.decimateSeed) {
        // Seed from decimate2's partial grid: its decided cells are
        // propagation-checked BP decisions, and its beliefs rank the
        // rest better than the post-reset beliefs do.
        const sg = this.decimateSeed.grid;
        const sb = this.decimateSeed.belief;
        for (let i = 0; i < this.N; i++) {
          bin[i] = sg[i] !== UNKNOWN ? sg[i] : sb[i] >= 0.5 ? FILLED : EMPTY;
        }
        return;
      }
      if (restartIdx === 1) { sampledInit(true, 1); return; }
      if (restartIdx === 2) { sampledInit(false, 1); return; }
      if (restartIdx === 3) { sampledInit(true, 0.55); return; }
      if (restartIdx === 4) { sampledInit(false, 0.55); return; }
      if (restartIdx >= 5 && bestBin) {
        // Perturb the incumbent only where it is itself unsure: low
        // flip-delta cells and cells BP is not confident about.
        const { delta } = this.deltaInfo(bestBin);
        for (let i = 0; i < this.N; i++) {
          let v = bestBin[i];
          if (this.grid[i] === UNKNOWN && (delta[i] <= 4 || Math.abs(this.belief[i] - 0.5) < 0.25) && rand() < 0.3) {
            v = v === FILLED ? EMPTY : FILLED;
          }
          bin[i] = v;
        }
        return;
      }
      for (let i = 0; i < this.N; i++) {
        let v = this.grid[i] !== UNKNOWN ? this.grid[i] : this.belief[i] >= 0.5 ? FILLED : EMPTY;
        if (noise > 0 && this.grid[i] === UNKNOWN && Math.abs(this.belief[i] - 0.5) < 0.3 && rand() < noise) {
          v = v === FILLED ? EMPTY : FILLED;
        }
        bin[i] = v;
      }
    };
    const lineCells = new Array(totalLines);
    const tables = new Array(totalLines);
    const costs = new Float64Array(totalLines);
    const dirty = new Uint8Array(totalLines);
    const rebuildLine = (line) => {
      const idx = this.lineIndex[line];
      const cells = new Int8Array(idx.length);
      for (let i = 0; i < idx.length; i++) cells[i] = bin[idx[i]];
      lineCells[line] = cells;
      tables[line] = this.buildCostTables(line, cells);
      costs[line] = tables[line].cost;
      dirty[line] = 0;
    };
    const ensureTables = (line) => {
      if (dirty[line]) rebuildLine(line);
    };
    // Deltas of flipping each cell of `line` on its cross line's cost.
    const crossDeltas = (line, noiseAmt) => {
      const idx = this.lineIndex[line];
      const n = idx.length;
      const deltas = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const cell = idx[i];
        const cross = this.crossLine(line, i);
        ensureTables(cross);
        const crossPos = line < this.H ? Math.floor(cell / this.W) : cell % this.W;
        const cur = bin[cell];
        const flippedCost = this.costWithCell(cross, lineCells[cross], tables[cross], crossPos, cur === FILLED ? EMPTY : FILLED);
        deltas[i] = flippedCost - costs[cross] + (noiseAmt > 0 ? rand() * noiseAmt : 0);
      }
      return deltas;
    };
    const applyPlacement = (line, placement, deltas) => {
      const idx = this.lineIndex[line];
      for (let i = 0; i < idx.length; i++) {
        const cell = idx[i];
        if (bin[cell] !== placement[i]) {
          bin[cell] = placement[i];
          const cross = this.crossLine(line, i);
          costs[cross] += deltas[i];
          dirty[cross] = 1;
        }
      }
      costs[line] = 0;
      dirty[line] = 1;
    };
    let moves = 0;
    // Near-best grid from each restart, for the voting LNS finish:
    // cells where diverse restarts disagree are the likeliest errors.
    this.restartGrids = [];
    for (let restart = 0; restart <= restarts; restart++) {
      initBin(restart === 0 ? 0 : 0.25, restart);
      // moveBudget is per restart: a shared budget let the first restart
      // consume everything, so the diverse later inits never ran.
      let movesThisRestart = 0;
      let restartBestBin = null;
      let restartBestCost = Infinity;
      for (let line = 0; line < totalLines; line++) rebuildLine(line);
      let totalCost = 0;
      for (let line = 0; line < totalLines; line++) totalCost += costs[line];
      const tabuUntil = new Int32Array(totalLines);
      const lineWeight = new Float64Array(totalLines).fill(1);
      let sideways = 0;
      let sinceImprove = 0;
      while (movesThisRestart < moveBudget && this.work < this.workCap) {
        if (totalCost === 0) break;
        let pickLine = -1;
        let pickCost = 0;
        let pickScore = -1;
        for (let line = 0; line < totalLines; line++) {
          const c = costs[line];
          if (c === 0) continue;
          const score = c * lineWeight[line];
          if (moves < tabuUntil[line] && score <= pickScore) continue;
          if (score > pickScore || pickLine < 0) {
            pickScore = score;
            pickCost = c;
            pickLine = line;
          }
        }
        if (pickLine < 0) break;
        const idx = this.lineIndex[pickLine];
        const n = idx.length;
        const deltas = crossDeltas(pickLine, 0);
        const wF = new Float64Array(n);
        const wE = new Float64Array(n);
        for (let i = 0; i < n; i++) {
          const w = deltas[i] * lineWeight[this.crossLine(pickLine, i)];
          if (bin[idx[i]] === FILLED) wE[i] = w;
          else wF[i] = w;
        }
        const { placement, weight } = this.weightedPlacement(pickLine, wF, wE);
        const gain = pickCost * lineWeight[pickLine] - weight;
        moves++;
        movesThisRestart++;
        // Measured LS move cost is ~0.24ms on the reference VM
        // (~0.7 work units at 3 units/ms); charging 1.0 starved the
        // restarts the diverse inits exist for.
        this.work += 0.6;
        if (gain > 0 || (gain === 0 && sideways < 30)) {
          if (gain === 0) sideways++;
          else sideways = 0;
          tabuUntil[pickLine] = moves + 7;
          applyPlacement(pickLine, placement, deltas);
        } else {
          sideways = 0;
          const violated = [];
          for (let line = 0; line < totalLines; line++) if (costs[line] > 0) violated.push(line);
          const line = violated[Math.floor(rand() * violated.length)];
          const lidx = this.lineIndex[line];
          const ln = lidx.length;
          const pdeltas = crossDeltas(line, 2);
          const pwF = new Float64Array(ln);
          const pwE = new Float64Array(ln);
          for (let i = 0; i < ln; i++) {
            if (bin[lidx[i]] === FILLED) pwE[i] = pdeltas[i];
            else pwF[i] = pdeltas[i];
          }
          const p = this.weightedPlacement(line, pwF, pwE);
          tabuUntil[line] = moves + 7;
          applyPlacement(line, p.placement, pdeltas);
        }
        totalCost = 0;
        for (let line = 0; line < totalLines; line++) totalCost += costs[line];
        sinceImprove++;
        if (sinceImprove >= 150) {
          sinceImprove = 0;
          for (let line = 0; line < totalLines; line++) {
            if (costs[line] > 0) lineWeight[line] = Math.min(50, lineWeight[line] + 1);
          }
        }
        if (totalCost < restartBestCost) {
          restartBestCost = totalCost;
          restartBestBin = Int8Array.from(bin);
        }
        if (totalCost < bestCost) {
          sinceImprove = 0;
          bestCost = totalCost;
          bestBin = Int8Array.from(bin);
          if (process.env.MAKEFUN_DEBUG) console.error(`  lineLS moves=${moves} restart=${restart} bestCost=${bestCost}`);
          if (bestCost === 0) break;
        }
      }
      if (restartBestBin && restartBestCost <= bestCost + 15) this.restartGrids.push(restartBestBin);
      // A single-digit incumbent is knot-finish territory: extra LS
      // restarts shave cost marginally while burning the wall time
      // the exact finish needs (s2 i008 spent 8309 flips reaching
      // the same bestCost 3 the shipped slice reached in 3218).
      // Exit at cost <=2 at once, or at <=5 once three restarts
      // have had their chance to refine below it (exiting at 3 or 5
      // immediately regressed fresh2 i007, whose knot needs the
      // cost-2 incumbent its later restarts find).
      if (bestCost <= 2 || (bestCost <= 5 && restart >= 2) || this.work >= this.workCap) break;
    }
    this.stats.flips += moves;
    if (bestBin) {
      this.bestGrid = bestBin;
      this.stats.bestCost = bestCost;
      if (bestCost === 0) {
        this.undo(0);
        for (let i = 0; i < this.N; i++) this.setCell(i, bestBin[i]);
        return this.verify();
      }
    }
    return false;
  }

  // Large-neighbourhood exact finish: from the best binary grid, free only
  // the suspicious cells (low flip-delta in both lines, or in violated
  // lines), fix everything else, and solve the subproblem exactly with
  // propagation + DFS. Escalates the free set deterministically.
  lnsFinish() {
    if (!this.bestGrid) return false;
    const bin = this.bestGrid;
    const totalLines = this.W + this.H;
    const lineCells = new Array(totalLines);
    const tables = new Array(totalLines);
    for (let line = 0; line < totalLines; line++) {
      const idx = this.lineIndex[line];
      const cells = new Int8Array(idx.length);
      for (let i = 0; i < idx.length; i++) cells[i] = bin[idx[i]];
      lineCells[line] = cells;
      tables[line] = this.buildCostTables(line, cells);
    }
    const delta = new Float64Array(this.N);
    for (let cell = 0; cell < this.N; cell++) {
      const row = Math.floor(cell / this.W);
      const col = this.H + (cell % this.W);
      const flipped = bin[cell] === FILLED ? EMPTY : FILLED;
      const dRow = this.costWithCell(row, lineCells[row], tables[row], cell % this.W, flipped) - tables[row].cost;
      const dCol = this.costWithCell(col, lineCells[col], tables[col], row, flipped) - tables[col].cost;
      delta[cell] = dRow + dCol;
    }
    const byDelta = Array.from({ length: this.N }, (_, i) => i).sort((a, b) => delta[a] - delta[b]);
    for (const K of [150, 400, 900, 1700, 2600]) {
      const free = new Uint8Array(this.N);
      let freeCount = 0;
      for (let t = 0; t < Math.min(K, this.N); t++) {
        free[byDelta[t]] = 1;
        freeCount++;
      }
      for (let cell = 0; cell < this.N; cell++) {
        if (free[cell]) continue;
        const row = Math.floor(cell / this.W);
        const col = this.H + (cell % this.W);
        if ((tables[row].cost > 0 || tables[col].cost > 0) && delta[cell] <= 6) {
          free[cell] = 1;
          freeCount++;
        }
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  lns K=${K} free=${freeCount}`);
      if (freeCount === 0 || freeCount > 3200) continue;
      // Fix the non-free cells; whenever propagation exposes a wrong fixed
      // cell, free its line's fixed cells and retry.
      let consistent = false;
      for (let attempt = 0; attempt < 80 && !consistent; attempt++) {
        this.undo(0);
        if (!this.propagate(this.allLines())) return false;
        let conflictCell = -1;
        const dirty = [];
        for (let cell = 0; cell < this.N; cell++) {
          if (free[cell]) continue;
          if (this.grid[cell] === UNKNOWN) {
            if (!this.setCell(cell, bin[cell])) {
              conflictCell = cell;
              break;
            }
            dirty.push(Math.floor(cell / this.W), this.H + (cell % this.W));
          } else if (this.grid[cell] !== bin[cell]) {
            conflictCell = cell;
            break;
          }
        }
        if (conflictCell >= 0) {
          const row = Math.floor(conflictCell / this.W);
          const col = this.H + (conflictCell % this.W);
          for (const line of [row, col]) {
            for (const c of this.lineIndex[line]) {
              if (!free[c]) {
                free[c] = 1;
                freeCount++;
              }
            }
          }
          continue;
        }
        if (!this.propagate(dirty)) {
          const line = this.conflictLine;
          if (line < 0) break;
          // Free the conflict line's cells plus the fixed cells of the
          // crossing lines that forced values into it.
          const idx = this.lineIndex[line];
          for (let i = 0; i < idx.length; i++) {
            const c = idx[i];
            if (!free[c]) {
              free[c] = 1;
              freeCount++;
            }
            if (this.grid[c] !== UNKNOWN) {
              const cross = this.crossLine(line, i);
              for (const cc of this.lineIndex[cross]) {
                if (!free[cc]) {
                  free[cc] = 1;
                  freeCount++;
                }
              }
            }
          }
          continue;
        }
        consistent = true;
      }
      if (!consistent) continue;
      if (process.env.MAKEFUN_DEBUG) console.error(`  lns K=${K} consistent free=${freeCount} unknowns=${this.unknowns}`);
      if (this.unknowns === 0) return this.verify();
      this.nodes = 0;
      this.exhausted = false;
      this.nodeBudget = Math.min(20000, Math.max(0, (this.workCap - this.work) / 1.0));
      if (this.search() && this.verify()) return true;
      if (process.env.MAKEFUN_DEBUG) console.error(`  lns K=${K} failed nodes=${this.nodes} unknowns=${this.unknowns}`);
    }
    return false;
  }

  // Per-cell flip deltas and line costs for a binary grid.
  deltaInfo(bin) {
    const totalLines = this.W + this.H;
    const lineCells = new Array(totalLines);
    const tables = new Array(totalLines);
    const costs = new Float64Array(totalLines);
    let totalCost = 0;
    for (let line = 0; line < totalLines; line++) {
      const idx = this.lineIndex[line];
      const cells = new Int8Array(idx.length);
      for (let i = 0; i < idx.length; i++) cells[i] = bin[idx[i]];
      lineCells[line] = cells;
      tables[line] = this.buildCostTables(line, cells);
      costs[line] = tables[line].cost;
      totalCost += costs[line];
    }
    const delta = new Float64Array(this.N);
    for (let cell = 0; cell < this.N; cell++) {
      const row = Math.floor(cell / this.W);
      const col = this.H + (cell % this.W);
      const flipped = bin[cell] === FILLED ? EMPTY : FILLED;
      delta[cell] =
        this.costWithCell(row, lineCells[row], tables[row], cell % this.W, flipped) -
        costs[row] +
        (this.costWithCell(col, lineCells[col], tables[col], row, flipped) - costs[col]);
    }
    return { delta, costs, totalCost };
  }

  // Component LNS: free every suspicious cell (in a violated line with a
  // low flip-delta) plus a margin ring, fix only the confident cells to
  // the best grid, and let exact search solve the resulting components.
  // Proven-unsat subproblems escalate the suspicious threshold.
  clusterLNS() {
    if (!this.bestGrid) return false;
    const bin = this.bestGrid;
    const { delta, costs: tables, totalCost } = this.deltaInfo(bin);
    if (totalCost === 0) {
      this.undo(0);
      for (let i = 0; i < this.N; i++) this.setCell(i, bin[i]);
      return this.verify();
    }
    for (const [threshold, margin] of [[4, 0], [8, 1]]) {
      const free = new Uint8Array(this.N);
      let freeCount = 0;
      const dilate = (cell) => {
        const cx = cell % this.W;
        const cy = Math.floor(cell / this.W);
        for (let dy = -margin; dy <= margin; dy++) {
          for (let dx = -margin; dx <= margin; dx++) {
            const x = cx + dx;
            const y = cy + dy;
            if (x < 0 || y < 0 || x >= this.W || y >= this.H) continue;
            const c = y * this.W + x;
            if (!free[c]) {
              free[c] = 1;
              freeCount++;
            }
          }
        }
      };
      for (let cell = 0; cell < this.N; cell++) {
        const row = Math.floor(cell / this.W);
        const col = this.H + (cell % this.W);
        if (((tables[row] > 0 || tables[col] > 0) && delta[cell] <= threshold) || delta[cell] <= 2) dilate(cell);
      }
      let consistent = false;
      for (let attempt = 0; attempt < 80 && !consistent && this.work < this.workCap; attempt++) {
        this.undo(0);
        if (!this.propagate(this.allLines())) return false;
        let conflictCell = -1;
        const dirty = [];
        for (let cell = 0; cell < this.N; cell++) {
          if (free[cell]) continue;
          if (this.grid[cell] === UNKNOWN) {
            if (!this.setCell(cell, bin[cell])) {
              conflictCell = cell;
              break;
            }
            dirty.push(Math.floor(cell / this.W), this.H + (cell % this.W));
          } else if (this.grid[cell] !== bin[cell]) {
            conflictCell = cell;
            break;
          }
        }
        if (conflictCell >= 0) {
          const row = Math.floor(conflictCell / this.W);
          const col = this.H + (conflictCell % this.W);
          for (const line of [row, col]) {
            for (const c of this.lineIndex[line]) {
              if (!free[c]) {
                free[c] = 1;
                freeCount++;
              }
            }
          }
          continue;
        }
        if (!this.propagate(dirty)) {
          const line = this.conflictLine;
          if (line < 0) break;
          const idx = this.lineIndex[line];
          for (let i = 0; i < idx.length; i++) {
            const c = idx[i];
            if (!free[c]) {
              free[c] = 1;
              freeCount++;
            }
            if (this.grid[c] !== UNKNOWN) {
              const cross = this.crossLine(line, i);
              for (const cc of this.lineIndex[cross]) {
                if (!free[cc]) {
                  free[cc] = 1;
                  freeCount++;
                }
              }
            }
          }
          continue;
        }
        consistent = true;
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  componentLNS threshold=${threshold} margin=${margin} free=${freeCount} consistent=${consistent} unknowns=${this.unknowns}`);
      if (!consistent) continue;
      if (this.unknowns === 0) {
        if (this.verify()) return true;
        continue;
      }
      this.nodes = 0;
      this.exhausted = false;
      // Reserve a share of the remaining work for the next escalation.
      const share = threshold >= 8 ? 1.0 : 0.45;
      this.nodeBudget = Math.min(3000, Math.max(0, ((this.workCap - this.work) * share) / 4.0));
      if (this.search() && this.verify()) return true;
      if (process.env.MAKEFUN_DEBUG) console.error(`  componentLNS threshold=${threshold} failed nodes=${this.nodes} exhausted=${this.exhausted} unknowns=${this.unknowns}`);
    }
    return false;
  }

  // Belief-guided LNS finish. Fix only the cells where clean BP belief
  // strongly agrees with the best grid; free everything else (including
  // uncertain cells inside violated lines). When exact search refutes
  // the fixed set, free the next batch of fixed cells whose agreement
  // margin is smallest and retry — a shallow refutation means a wrong
  // fixed cell is near the surface, and margin order frees the least
  // trustworthy fixings first.
  beliefLNS() {
    if (!this.bestGrid) return false;
    const bin = this.bestGrid;
    // Clean BP beliefs, unbiased by any decimation decisions.
    this.undo(0);
    if (!this.propagate(this.allLines())) return false;
    this.mR.fill(0.5);
    this.mC.fill(0.5);
    this.bpAllDirty = true;
    this.runBP(80, 0.5);
    const belief = Float64Array.from(this.belief);
    const { costs } = this.deltaInfo(bin);
    const margin = new Float64Array(this.N);
    for (let cell = 0; cell < this.N; cell++) {
      margin[cell] = bin[cell] === FILLED ? belief[cell] : 1 - belief[cell];
    }
    const free = new Uint8Array(this.N);
    let freeCount = 0;
    const freeCell = (cell) => {
      if (!free[cell]) {
        free[cell] = 1;
        freeCount++;
      }
    };
    // Voting across diverse line-LS restarts: a cell the restarts
    // disagree on is freed even when BP agrees with the incumbent,
    // because BP and line-LS errors are correlated.
    const grids = this.restartGrids && this.restartGrids.length >= 3 ? this.restartGrids : null;
    for (let cell = 0; cell < this.N; cell++) {
      const row = Math.floor(cell / this.W);
      const col = this.H + (cell % this.W);
      const inViolated = costs[row] > 0 || costs[col] > 0;
      let disagree = false;
      if (grids) {
        const v0 = grids[0][cell];
        for (let g = 1; g < grids.length; g++) {
          if (grids[g][cell] !== v0) {
            disagree = true;
            break;
          }
        }
      }
      if ((disagree && margin[cell] < 0.92) || margin[cell] < 0.75 || (inViolated && Math.abs(belief[cell] - 0.5) < 0.42)) freeCell(cell);
    }
    // Fixed cells in increasing margin order, for refutation-driven freeing.
    const fixedByMargin = [];
    for (let cell = 0; cell < this.N; cell++) if (!free[cell]) fixedByMargin.push(cell);
    fixedByMargin.sort((a, b) => margin[a] - margin[b] || a - b);
    let freePtr = 0;
    for (let iter = 0; iter < 12 && this.work < this.workCap; iter++) {
      // Build the subproblem: fix non-free cells to the best grid,
      // freeing whole lines whenever fixing or propagation conflicts.
      let consistent = false;
      for (let attempt = 0; attempt < 120 && !consistent && this.work < this.workCap; attempt++) {
        this.undo(0);
        if (!this.propagate(this.allLines())) return false;
        let conflictCell = -1;
        const dirty = [];
        for (let cell = 0; cell < this.N; cell++) {
          if (free[cell]) continue;
          if (this.grid[cell] === UNKNOWN) {
            if (!this.setCell(cell, bin[cell])) {
              conflictCell = cell;
              break;
            }
            dirty.push(Math.floor(cell / this.W), this.H + (cell % this.W));
          } else if (this.grid[cell] !== bin[cell]) {
            conflictCell = cell;
            break;
          }
        }
        if (conflictCell >= 0) {
          const row = Math.floor(conflictCell / this.W);
          const col = this.H + (conflictCell % this.W);
          for (const line of [row, col]) for (const c of this.lineIndex[line]) freeCell(c);
          continue;
        }
        if (!this.propagate(dirty)) {
          const line = this.conflictLine;
          if (line < 0) break;
          const idx = this.lineIndex[line];
          for (let i = 0; i < idx.length; i++) {
            const c = idx[i];
            freeCell(c);
            if (this.grid[c] !== UNKNOWN) {
              const cross = this.crossLine(line, i);
              for (const cc of this.lineIndex[cross]) freeCell(cc);
            }
          }
          continue;
        }
        consistent = true;
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  beliefLNS iter=${iter} free=${freeCount} consistent=${consistent} unknowns=${this.unknowns}`);
      if (!consistent) break;
      if (this.unknowns === 0) {
        if (this.verify()) return true;
        break;
      }
      this.runBP(40, 0.5);
      this.nodes = 0;
      this.exhausted = false;
      this.incomplete = false;
      const nodeCap = Math.min(4000, 600 + iter * 600);
      this.nodeBudget = Math.min(nodeCap, Math.max(0, (this.workCap - this.work) / 2.5));
      if (this.search() && this.verify()) return true;
      if (process.env.MAKEFUN_DEBUG) console.error(`  beliefLNS iter=${iter} search failed nodes=${this.nodes} exhausted=${this.exhausted} incomplete=${this.incomplete} unknowns=${this.unknowns}`);
      if (this.exhausted || this.incomplete) break;
      // Refuted: the fixed set is wrong somewhere. Free the next batch
      // of least-trusted fixed cells and retry.
      let freed = 0;
      while (freePtr < fixedByMargin.length && freed < 200) {
        const cell = fixedByMargin[freePtr++];
        if (!free[cell]) {
          freeCell(cell);
          freed++;
        }
      }
      if (freed === 0) break;
    }
    return false;
  }

  // Fixed cells sharing a row or column with at least one knot cell:
  // the frontier where a wrong fixed value can still poison the knot.
  touchingCells(knot) {
    const { W, H, N } = this;
    const touchedLines = new Uint8Array(W + H);
    for (let i = 0; i < N; i++) {
      if (!knot[i]) continue;
      touchedLines[Math.floor(i / W)] = 1;
      touchedLines[H + (i % W)] = 1;
    }
    const touching = [];
    for (let i = 0; i < N; i++) {
      if (knot[i]) continue;
      if (touchedLines[Math.floor(i / W)] || touchedLines[H + (i % W)]) touching.push(i);
    }
    return touching;
  }

  // Conflict-driven knot repair. Start from the violated lines of the
  // best grid, fix everything else, and propagate. A propagation
  // contradiction names a line whose fixed cells cannot all be right:
  // free that line and the crossing lines that forced values into it,
  // then retry. This grows the free set only where the incumbent is
  // provably wrong, unlike ring expansion which frees the whole grid
  // in one step. A consistent subproblem goes to exact search; a
  // refuted one frees the least-trusted fixed cells touching the knot.
  knotRepair(entailed, variant = 0) {
    if (!this.bestGrid) return false;
    const { W, H, N } = this;
    const bin = this.bestGrid;
    const { costs, delta } = this.deltaInfo(bin);
    const knotLines = new Set();
    for (let line = 0; line < W + H; line++) if (costs[line] > 0) knotLines.add(line);
    if (knotLines.size === 0) return false;
    // The second repair call runs a gentler, deeper variant so it does
    // not replay the first call's trajectory on a barely-changed
    // incumbent: fewer lines freed per conflict, more cells freed per
    // refutation, and a larger starting search budget.
    // Gentle conflict growth reaches a consistent knot with far
    // fewer unknowns (169 vs 804 on s3 i010 at 4 vs 8 lines per
    // conflict), and gentle refutation freeing keeps each retry
    // cheap enough for the phase slice to afford several rounds.
    const freePerConflict = variant === 0 ? 5 : 3;
    const freePerRefutation = variant === 0 ? 12 : 16;
    const budgetBase = variant === 0 ? 500 : 900;
    // Belief margins rank fixed cells by trust for refutation freeing.
    const margin = new Float64Array(N);
    for (let i = 0; i < N; i++) margin[i] = bin[i] === FILLED ? this.belief[i] : 1 - this.belief[i];
    // Individually freed cells: search-driven expansion releases single
    // suspect cells instead of whole lines, growing the knot gently.
    const freedCells = new Set();
    for (let round = 0; round < 60 && this.work < this.workCap; round++) {
      const knot = new Uint8Array(N);
      let knotSize = 0;
      for (const line of knotLines) {
        for (const cell of this.lineIndex[line]) {
          if (!knot[cell]) {
            knot[cell] = 1;
            knotSize++;
          }
        }
      }
      for (const cell of freedCells) {
        if (!knot[cell]) {
          knot[cell] = 1;
          knotSize++;
        }
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  knotRepair top round=${round} lines=${knotLines.size} cells=${knotSize} work=${Math.round(this.work)}/${Math.round(this.workCap)}`);
      // No knot-size cutoff before propagation: on hard incumbents the
      // conflict-driven growth legitimately passes 3400 cells before
      // the fixed remainder becomes consistent, and cutting there
      // abandoned the repair before any search ran (s2 i007, s3 i010
      // in final profiling). A consistent large knot still fixes
      // hundreds of incumbent cells, which is exactly the constraint
      // exact search needs; the round cap and the work cap bound the
      // growth instead.
      this.undo(0);
      this.trail = [];
      this.unknowns = 0;
      for (let i = 0; i < N; i++) {
        if (knot[i] && entailed[i] === UNKNOWN) {
          this.grid[i] = UNKNOWN;
          this.unknowns++;
        } else {
          this.grid[i] = entailed[i] !== UNKNOWN ? entailed[i] : bin[i];
        }
      }
      this.bpAllDirty = true;
      if (!this.propagate(this.allLines())) {
        const line = this.conflictLine;
        if (process.env.MAKEFUN_DEBUG) console.error(`  knotRepair round=${round} lines=${knotLines.size} cells=${knotSize} conflict=${line}`);
        if (line < 0) break;
        knotLines.add(line);
        const idx = this.lineIndex[line];
        // Crossing lines of knot cells that propagation forced into
        // this line are the suspects. Free only the few least trusted
        // per round (forced value disagreeing with the incumbent
        // first, then smallest belief margin) so the knot grows
        // gradually instead of swallowing the grid.
        const suspects = [];
        for (let i = 0; i < idx.length; i++) {
          if (knot[idx[i]] && this.grid[idx[i]] !== UNKNOWN) suspects.push(i);
        }
        suspects.sort((a, b) => {
          const da = this.grid[idx[a]] !== bin[idx[a]] ? 0 : 1;
          const db = this.grid[idx[b]] !== bin[idx[b]] ? 0 : 1;
          return da - db || margin[idx[a]] - margin[idx[b]] || a - b;
        });
        const before = knotLines.size;
        for (let t = 0; t < Math.min(freePerConflict, suspects.length); t++) knotLines.add(this.crossLine(line, suspects[t]));
        if (knotLines.size === before) {
          // Every suspect line is already free, so the contradiction
          // must involve fixed cells of the conflict line itself:
          // free the crossing lines of its least trusted fixed cells.
          const fixed = [];
          for (let i = 0; i < idx.length; i++) if (!knot[idx[i]]) fixed.push(i);
          fixed.sort((a, b) => margin[idx[a]] - margin[idx[b]] || a - b);
          for (let t = 0; t < Math.min(freePerConflict, fixed.length); t++) knotLines.add(this.crossLine(line, fixed[t]));
          if (knotLines.size === before) {
            // Second-order forcing: the values forced into the conflict
            // line come from its crossing lines, so release the least
            // trusted fixed cells of those crossing lines first.
            let touching = [];
            for (let i = 0; i < idx.length; i++) {
              const cross = this.crossLine(line, i);
              for (const cell of this.lineIndex[cross]) if (!knot[cell]) touching.push(cell);
            }
            if (touching.length === 0) touching = this.touchingCells(knot);
            touching.sort((a, b) => margin[a] - margin[b] || a - b);
            if (touching.length === 0) break;
            for (let t = 0; t < Math.min(24, touching.length); t++) freedCells.add(touching[t]);
          }
        }
        continue;
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  knotRepair round=${round} lines=${knotLines.size} cells=${knotSize} unknowns=${this.unknowns}`);
      if (this.unknowns === 0) {
        if (this.verify()) return true;
        break;
      }
      // 16 BP rounds suffice here: beliefs arrive sharp from the LS
      // phases, and 40 rounds charged ~330 work per knot round,
      // starving the freeing rounds that actually close hard knots.
      this.runBP(16, 0.5);
      // The node budget scales with the subproblem and grows across
      // rounds: a flat 600-node cap starved consistent knots with
      // 1300+ unknowns (fresh1 i008 exhausted every attempt while
      // freed cells only added unknowns). A budget-spent search
      // (exhausted) is not a refutation, so deepen once on the same
      // knot before freeing cells; only a completed refutation (or a
      // structurally truncated one) releases suspect cells.
      let budget = Math.min(12000, budgetBase + Math.round(this.unknowns * 1.5) + round * 400);
      // Inside the knot the incumbent is wrong by construction (these
      // are its violated lines), so the placement bonus for agreeing
      // with it steers search back into the same dead ends; order by
      // BP belief alone here, as restartSearch does whole-puzzle.
      this.noBestBonus = true;
      this.probeConflict = null;
      for (let attempt = 0; attempt < 2; attempt++) {
        this.nodes = 0;
        this.exhausted = false;
        this.incomplete = false;
        this.nodeBudget = budget;
        if (this.search() && this.verify()) {
          this.noBestBonus = false;
          return true;
        }
        if (process.env.MAKEFUN_DEBUG) console.error(`  knotRepair round=${round} attempt=${attempt} budget=${budget} search failed nodes=${this.nodes} exhausted=${this.exhausted} incomplete=${this.incomplete} unknowns=${this.unknowns}`);
        if (!this.exhausted || this.work >= this.workCap) break;
        budget *= 3;
      }
      this.noBestBonus = false;
      if (this.work >= this.workCap) break;
      // Refuted or truncated: release suspect fixed cells and retry.
      // A probe contradiction names the lines a wrong fixed cell
      // must sit on, so those lines' least-trusted fixed cells go
      // first; belief-margin order over the whole knot frontier is
      // the fallback. Margin-only freeing needed 15+ rounds on s3
      // i010 (refutations of 1, 7, 15, 47... nodes) and ran out of
      // slice before reaching the wrong cells.
      const pool = [];
      const inPool = new Set();
      if (this.probeConflict) {
        for (const line of this.probeConflict) {
          if (line == null || line < 0) continue;
          for (const cell of this.lineIndex[line]) {
            if (!knot[cell] && entailed[cell] === UNKNOWN && !inPool.has(cell)) {
              inPool.add(cell);
              pool.push(cell);
            }
          }
        }
        // Flip-delta first: a wrong incumbent cell is one whose
        // flip barely raises (or lowers) line costs, which BP
        // margin alone misses when beliefs are confidently wrong.
        pool.sort((a, b) => delta[a] - delta[b] || margin[a] - margin[b] || a - b);
      }
      const touching = this.touchingCells(knot).filter((c) => !inPool.has(c) && entailed[c] === UNKNOWN);
      touching.sort((a, b) => delta[a] - delta[b] || margin[a] - margin[b] || a - b);
      const ordered = pool.concat(touching);
      if (ordered.length === 0) break;
      for (let t = 0; t < Math.min(freePerRefutation, ordered.length); t++) freedCells.add(ordered[t]);
    }
    this.grid.fill(UNKNOWN);
    this.trail = [];
    this.unknowns = N;
    this.bpAllDirty = true;
    this.propagate(this.allLines());
    return false;
  }

  // Exact finish from a near-solution binary grid: free only the cells of
  // violated lines (expanding ring by ring to neighbouring lines when the
  // knot is unsatisfiable or too tight), fix everything else, and run DFS.
  finishKnot(entailed) {
    if (!this.bestGrid) return false;
    const { W, H, N } = this;
    const x = this.bestGrid;
    const lineX = new Uint8Array(Math.max(W, H));
    const lineS = new Int8Array(Math.max(W, H));
    const violated = new Set();
    for (let line = 0; line < W + H; line++) {
      const idx = this.lineIndex[line];
      for (let i = 0; i < idx.length; i++) {
        lineX[i] = x[idx[i]];
        lineS[i] = entailed[idx[i]];
      }
      if (lineFlipTables(this.lineClue[line], lineS, lineX, idx.length, this.scratch).cost > 0) violated.add(line);
    }
    if (violated.size === 0) return false;
    let knotLines = new Set(violated);
    for (let ring = 0; ring < 4 && this.work < this.workCap; ring++) {
      const knot = new Uint8Array(N);
      let knotSize = 0;
      for (const line of knotLines) {
        for (const cell of this.lineIndex[line]) {
          if (entailed[cell] === UNKNOWN && !knot[cell]) {
            knot[cell] = 1;
            knotSize++;
          }
        }
      }
      this.undo(0);
      this.trail = [];
      this.unknowns = 0;
      for (let i = 0; i < N; i++) {
        if (knot[i]) {
          this.grid[i] = UNKNOWN;
          this.unknowns++;
        } else {
          this.grid[i] = x[i] === 1 ? FILLED : EMPTY;
        }
      }
      this.bpAllDirty = true;
      if (this.propagate(this.allLines())) {
        this.runBP(40, 0.5);
        this.nodes = 0;
        this.exhausted = false;
        // Tight early rings are cheap to refute or solve; do not let one
        // ring burn the whole slice before the knot can expand. A ring
        // whose propagation leaves few unknowns gets a deep budget:
        // those subproblems are exactly the ones search can close.
        const ringShare = ring >= 2 ? 1.0 : 0.5;
        this.incomplete = false;
        this.nodeBudget = Math.min(this.unknowns <= 400 ? 4000 : 1500, Math.max(0, ((this.workCap - this.work) * ringShare) / 2.5));
        if (this.search() && this.verify()) return true;
      }
      if (process.env.MAKEFUN_DEBUG) console.error(`  knot ring ${ring}: lines=${knotLines.size} cells=${knotSize} unknowns=${this.unknowns} nodes=${this.nodes} exhausted=${this.exhausted} incomplete=${this.incomplete}`);
      // Expanding to nearly the whole grid makes the subproblem the
      // original puzzle; search cannot close that on this budget.
      if (knotSize > 2500) break;
      // Expand: add every line sharing a cell with the knot.
      const next = new Set(knotLines);
      for (let i = 0; i < N; i++) {
        if (!knot[i]) continue;
        next.add(Math.floor(i / W));
        next.add(H + (i % W));
      }
      if (next.size === knotLines.size) break;
      knotLines = next;
    }
    // Restore the clean propagated state for later phases.
    this.grid.fill(UNKNOWN);
    this.trail = [];
    this.unknowns = N;
    this.bpAllDirty = true;
    this.propagate(this.allLines());
    return false;
  }

  // DFS with restarts: chronological backtracking thrashes on hard residues,
  // so run the search under growing node budgets, randomising branch order
  // (seeded) after the first restart. Each restart begins from the clean
  // propagated state with fresh beliefs.
  restartSearch(totalBudget) {
    let spent = 0;
    let budget = 3000;
    for (let restart = 0; spent < totalBudget && this.work < this.workCap; restart++) {
      this.undo(0);
      this.propagate(this.allLines());
      this.runBP(80, 0.5);
      this.randomize = restart > 0;
      this.nodes = 0;
      this.exhausted = false;
      this.incomplete = false;
      // Whole-puzzle search orders placements by BP belief alone: the
      // incumbent grid's wrong cells otherwise steer every restart
      // into the same dead end.
      this.noBestBonus = true;
      this.nodeBudget = Math.min(budget, totalBudget - spent, Math.max(0, (this.workCap - this.work) / 6.0));
      const found = this.search() && this.verify();
      this.noBestBonus = false;
      if (found) {
        this.randomize = false;
        return true;
      }
      spent += this.nodes;
      budget *= 2;
      if (process.env.MAKEFUN_DEBUG) console.error(`  restart ${restart}: nodes=${this.nodes} spent=${spent}/${totalBudget} unknowns=${this.unknowns}`);
    }
    this.randomize = false;
    return false;
  }

  verify() {
    if (this.unknowns !== 0) return false;
    const states = new Int8Array(Math.max(this.W, this.H));
    for (let line = 0; line < this.W + this.H; line++) {
      const n = this.gather(line, states);
      const an = analyzeLine(this.lineClue[line], states, n);
      if (!an.ok || an.count !== 1) return false;
    }
    return true;
  }

  solve() {
    const t0 = Date.now();
    const dbg = (m) => {
      if (process.env.MAKEFUN_DEBUG) console.error(`  [phase] ${m} t=${((Date.now() - t0) / 1000).toFixed(1)}s unknowns=${this.unknowns} bpRounds=${this.stats.bpRounds} decimations=${this.stats.decimations} backtracks=${this.stats.backtracks} flips=${this.stats.flips} restarts=${this.stats.restarts} nodes=${this.nodes} bestCost=${this.stats.bestCost ?? '-'}`);
    };
    // Phase 1: exact propagation; snapshot the entailed cells for local search.
    if (!this.propagate(this.allLines())) return false;
    const entailed = this.grid.slice();
    if (this.unknowns === 0) return true;
    dbg('after propagate');
    // Phase 2: belief-propagation decimation with backtracking.
    const cap = (f) => {
      this.workCap = Math.min(this.workBudget, f * this.workBudget);
    };
    // Large puzzles: decimation stalls with thousands of unknowns and
    // its partial state seeds line-LS no better than clean BP beliefs
    // do, so spend that wall time on line-LS restarts and the exact
    // finishes instead. Smaller puzzles keep the decimation path.
    if (this.N >= 3600) {
      // Some large puzzles fall to decimation alone; try it first with
      // a small slice before the line-LS / knot-repair pipeline.
      cap(0.13);
      if (this.decimate2(300, 20000, 'sum') && this.verify()) return true;
      dbg('decimate2 incomplete');
      // Keep decimate2's partial grid and beliefs as the line-LS seed:
      // discarding them forced LS to re-derive the same structure
      // from raw beliefs, and its slice ran out after ~1 restart at
      // bestCost 23 on s3 i010, where the seeded search reaches
      // single digits and the knot finish closes.
      // Only seed when decimate2 decided most cells: a seed grid
      // that is still half belief-rounded starts LS worse than the
      // plain belief rounding does (s2 i008, 2086 unknowns left).
      this.decimateSeed = this.unknowns <= 1600 ? { grid: this.grid.slice(), belief: this.belief.slice() } : null;
      this.undo(0);
      this.trail = [];
      this.unknowns = this.N;
      this.grid.fill(UNKNOWN);
      this.bpAllDirty = true;
      this.propagate(this.allLines());
      cap(0.41);
      this.runBP(120, 0.5);
      if (this.lineLocalSearch(3500, 8, 0) && this.verify()) return true;
      dbg('line local search incomplete');
      // Knot1 either closes in its first rounds or not at all; a
      // leaner slice hands its tail to LS2/knot2, which solve the
      // puzzles knot1 leaves (s2 i007) without burning wall time.
      cap(0.60);
      if (this.knotRepair(entailed, 0)) return true;
      dbg('knot repair incomplete');
      // The second LS round gets a different seed stream so its
      // incumbent differs enough for the second repair to explore a
      // different knot, instead of replaying the first; the wider
      // knot2 slice affords the extra freeing rounds hard knots
      // need after their first refutation.
      cap(0.76);
      this.runBP(50, 0.5);
      if (this.lineLocalSearch(3500, 9, 1) && this.verify()) return true;
      dbg('line local search2 incomplete');
      cap(0.97);
      if (this.knotRepair(entailed, 1)) return true;
      dbg('knot repair2 incomplete');
      cap(0.99);
      if (this.restartSearch(20000)) return true;
      dbg('restart search incomplete');
      cap(0.995);
      if (this.beliefLNS()) return true;
      dbg('belief lns2 incomplete');
      cap(1.0);
      if (this.probeDecimate(1200, 5000) === 'solved' && this.verify()) return true;
      dbg('probe decimate incomplete');
      this.undo(0);
      this.propagate(this.allLines());
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNKNOWN) this.setCell(i, this.belief[i] >= 0.5 ? FILLED : EMPTY);
      }
      return this.verify();
    }
    cap(0.2);
    if (this.decimate2(300, 20000, 'sum') && this.verify()) return true;
    dbg('decimate2 incomplete');
    // Multi-restart line local search from clean BP beliefs, then the
    // exact finishes. Profiling the shipped solver on stress sets
    // showed guided decimation, cell-flip search and restart DFS
    // barely moving the best cost while the exact finishes starved at
    // a handful of search nodes; the caps below move their budget to
    // line-LS restarts and to beliefLNS / knot / cluster finishes.
    const flipBudget = 120000;
    // Keep decimate2's partial state: its decisions and sharpened BP
    // messages seed line-LS far better than clean beliefs do.
    cap(0.42);
    this.runBP(60, 0.5);
    if (this.lineLocalSearch(2500, 7) && this.verify()) return true;
    dbg('line local search incomplete');
    cap(0.66);
    if (this.beliefLNS()) return true;
    dbg('belief lns incomplete');
    cap(0.72);
    if (this.finishKnot(entailed)) return true;
    dbg('knot finish incomplete');
    cap(0.76);
    if (this.clusterLNS()) return true;
    dbg('cluster lns incomplete');
    // Second line-LS round, seeded from the incumbent best grid.
    cap(0.88);
    this.runBP(50, 0.5);
    if (this.lineLocalSearch(2500, 7) && this.verify()) return true;
    dbg('line local search2 incomplete');
    cap(0.96);
    if (this.beliefLNS()) return true;
    dbg('belief lns2 incomplete');
    cap(0.98);
    if (this.finishKnot(entailed)) return true;
    dbg('knot finish4 incomplete');
    // Guided decimation with the improved best grid.
    cap(0.98);
    if (this.bestGrid) {
      this.undo(0);
      this.propagate(this.allLines());
      const { delta } = this.deltaInfo(this.bestGrid);
      for (let i = 0; i < this.N; i++) {
        const conf = Math.min(0.49, 0.05 + Math.max(0, delta[i]) * 0.03);
        this.belief[i] = this.bestGrid[i] === FILLED ? 0.5 + conf : 0.5 - conf;
      }
      if (this.decimate2(300, 20000, 'guide') && this.verify()) return true;
      dbg('guided decimate2 incomplete');
    }
    // Phase 3b: max-product decimation from a clean state (messages reset).
    cap(0.99);
    this.undo(0);
    this.propagate(this.allLines());
    this.mR.fill(0.5);
    this.mC.fill(0.5);
    this.bpAllDirty = true;
    if (this.decimate(800, 60, 0.5, 'max') === 'solved' && this.verify()) return true;
    dbg('max decimate incomplete');
    // Phase 5: min-conflicts local search from the current grid.
    this.runBP(60, 0.5);
    if (this.localSearch(flipBudget, entailed) && this.verify()) return true;
    dbg('local search failed');
    if (this.finishKnot(entailed)) return true;
    dbg('knot finish2 incomplete');
    // Phase 5: probing decimation (BP ranks, exact propagation decides).
    cap(1.0);
    if (this.probeDecimate(800, 150) === 'solved' && this.verify()) return true;
    dbg('probe decimate incomplete');
    if (this.unknowns <= 800) {
      this.nodes = 0;
      this.exhausted = false;
      this.nodeBudget = Math.min(10000, Math.max(0, (this.workCap - this.work) / 1.0));
      if (this.search() && this.verify()) return true;
      dbg('dfs from probe state failed');
    }
    // Phase 6: decimation again with a longer leash from a clean state.
    cap(1.0);
    this.undo(0);
    this.propagate(this.allLines());
    if (this.decimate(1500, 20000, 0.3) === 'solved' && this.verify()) return true;
    dbg('decimate2 incomplete');
    if (this.probeDecimate(1500, 20000) === 'solved' && this.verify()) return true;
    dbg('probe decimate2 incomplete');
    if (this.unknowns <= 800) {
      this.nodes = 0;
      this.exhausted = false;
      this.nodeBudget = Math.min(3000, Math.max(0, (this.workCap - this.work) / 4.0));
      if (this.search() && this.verify()) return true;
      dbg('dfs2 failed');
    }
    this.runBP(60, 0.5);
    if (this.localSearch(flipBudget, entailed) && this.verify()) return true;
    dbg('local search2 failed');
    if (this.finishKnot(entailed)) return true;
    dbg('knot finish3 incomplete');
    this.undo(0);
    this.propagate(this.allLines());
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === UNKNOWN) this.setCell(i, this.belief[i] >= 0.5 ? FILLED : EMPTY);
    }
    return this.verify();
  }

  text() {
    const { W, H, grid } = this;
    const lines = [];
    for (let y = 0; y < H; y++) {
      let row = '';
      for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
      lines.push(row);
    }
    return lines.join('\n') + '\n';
  }
}

// ---------------------------------------------------------------------------
// Entry point: answer every instance in the input directory.
// ---------------------------------------------------------------------------

const entries = readdirSync(INPUT_DIR)
  .sort()
  .map((id) => {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    return { id, text, puzzle, area: puzzle.width * puzzle.height };
  })
  .sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
let totalWork = 0;
// Work units track wall time at roughly 3 units per millisecond on
// the reference VM; the caps below keep a worst-case set (four large
// puzzles burning their full budget) inside the 60s limit while
// giving exact search a usable node budget.
const TOTAL_WORK_BUDGET = 62000;
for (const { id, text, puzzle, area } of entries) {
  const solver = new Solver(puzzle, text);
  const areaCap = area >= 3600 ? 17500 : area >= 1600 ? 6000 : area >= 400 ? 3000 : 1800;
  solver.workBudget = Math.min(areaCap, Math.max(800, TOTAL_WORK_BUDGET - totalWork));
  const solved = solver.solve();
  totalWork += solver.work;
  if (process.env.MAKEFUN_DEBUG) {
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${solver.nodes} ` +
        `bpRounds=${solver.stats.bpRounds} decimations=${solver.stats.decimations} ` +
        `backtracks=${solver.stats.backtracks} flips=${solver.stats.flips} restarts=${solver.stats.restarts}`,
    );
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), solver.text());
}
