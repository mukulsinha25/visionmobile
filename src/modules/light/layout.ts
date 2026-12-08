/**
 * Where each part should be on the lamp, so a missing part can be marked at its place.
 * `layout.json` holds the 8 part spots of one lamp of each kind (written by training/light/layout.py; must match it).
 * fitLayout() finds the transform (rotation, scale, tilt, mirror) that puts the most spots on parts that were found;
 * spots with no part found nearby are the missing parts.
 */
import data from './layout.json';
export interface Pt { cls: number; x: number; y: number; }
/** 2x3 affine matrix [a, b, tx, c, d, ty]: x' = a x + b y + tx, y' = c x + d y + ty. */
type M = [number, number, number, number, number, number];
export interface Spot extends Pt { found: boolean; /** Set by the caller when a part of another kind sits in this empty place. */ wrong?: string; }
export interface Fit { spots: Spot[]; /** Size of one layout unit in frame pixels (about the lamp's radius). */ scale: number; matched: number; }
const LOOSE = 0.35;
const INLIER: number = data.inlier;
const LAYOUTS: Pt[][] = data.layouts;
const apply = (m: M, p: { x: number; y: number }) => ({ x: m[0] * p.x + m[1] * p.y + m[2], y: m[3] * p.x + m[4] * p.y + m[5] });
const scaleOf = (m: M) => Math.sqrt(Math.abs(m[0] * m[4] - m[1] * m[3]));
/** Similarity (optionally mirrored first, x -> -x) mapping a1->b1 and a2->b2. */
function simFromPairs(a1: Pt, a2: Pt, b1: Pt, b2: Pt, mirror: boolean): M | null {
  const ax1 = mirror ? -a1.x : a1.x, ax2 = mirror ? -a2.x : a2.x;
  const vax = ax2 - ax1, vay = a2.y - a1.y, vbx = b2.x - b1.x, vby = b2.y - b1.y;
  const na = Math.hypot(vax, vay);
  if (na < 1e-6) return null;
  const s = Math.hypot(vbx, vby) / na, ang = Math.atan2(vby, vbx) - Math.atan2(vay, vax);
  const c = s * Math.cos(ang), sn = s * Math.sin(ang);
  // R = [[c, -sn], [sn, c]] (times diag(-1, 1) when mirrored)
  const a = mirror ? -c : c, b = -sn, cc = mirror ? -sn : sn, d = c;
  return [a, b, b1.x - (a * a1.x + b * a1.y), cc, d, b1.y - (cc * a1.x + d * a1.y)];
}
/** Greedy one-to-one match of spots to found parts of the same type within radius * scale. Returns spot -> found index (or -1). */
function match(m: M, layout: Pt[], found: Pt[], radius: number): { pairs: number[]; P: { x: number; y: number }[] } {
  const P = layout.map((p) => apply(m, p)), lim = radius * scaleOf(m);
  const cand: [number, number, number][] = [];
  for (let i = 0; i < layout.length; i++) for (let j = 0; j < found.length; j++) {
    if (layout[i].cls !== found[j].cls) continue;
    const d = Math.hypot(P[i].x - found[j].x, P[i].y - found[j].y);
    if (d <= lim) cand.push([d, i, j]);
  }
  cand.sort((u, v) => u[0] - v[0]);
  const pairs = layout.map(() => -1), usedJ = new Set<number>();
  for (const [, i, j] of cand) if (pairs[i] < 0 && !usedJ.has(j)) { pairs[i] = j; usedJ.add(j); }
  return { pairs, P };
}
/** Least-squares affine mapping src -> dst (3+ points). */
function affineLsq(src: Pt[], dst: Pt[]): M | null {
  let sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, n = src.length;
  let bx = [0, 0, 0], by = [0, 0, 0];
  for (let k = 0; k < n; k++) {
    const { x, y } = src[k], u = dst[k].x, v = dst[k].y;
    sxx += x * x; sxy += x * y; syy += y * y; sx += x; sy += y;
    bx = [bx[0] + x * u, bx[1] + y * u, bx[2] + u]; by = [by[0] + x * v, by[1] + y * v, by[2] + v];
  }
  const A = [[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]];
  const det = (q: number[][]) => q[0][0] * (q[1][1] * q[2][2] - q[1][2] * q[2][1]) - q[0][1] * (q[1][0] * q[2][2] - q[1][2] * q[2][0]) + q[0][2] * (q[1][0] * q[2][1] - q[1][1] * q[2][0]);
  const D = det(A);
  if (Math.abs(D) < 1e-9) return null;
  const solve = (b: number[]) => [0, 1, 2].map((c) => det(A.map((row, r) => row.map((val, k) => (k === c ? b[r] : val)))) / D);
  const [a, bb, tx] = solve(bx), [c, d, ty] = solve(by);
  return [a, bb, tx, c, d, ty];
}
function fitOne(layout: Pt[], found: Pt[]): { key: [number, number]; m: M; pairs: number[]; P: { x: number; y: number }[] } | null {
  const rough: { hits: number; m: M }[] = [];
  for (let i = 0; i < found.length; i++) for (let j = 0; j < found.length; j++) {
    if (i === j) continue;
    for (let a = 0; a < layout.length; a++) {
      if (layout[a].cls !== found[i].cls) continue;
      for (let b = 0; b < layout.length; b++) {
        if (a === b || layout[b].cls !== found[j].cls) continue;
        for (const mir of [false, true]) {
          const m = simFromPairs(layout[a], layout[b], found[i], found[j], mir);
          if (!m || scaleOf(m) <= 0) continue;
          rough.push({ hits: match(m, layout, found, LOOSE).pairs.filter((p) => p >= 0).length, m });
        }
      }
    }
  }
  rough.sort((u, v) => v.hits - u.hits);
  let best: ReturnType<typeof fitOne> = null;
  for (const r of rough.slice(0, 40)) {
    let m = r.m;
    for (let it = 0; it < 3; it++) {
      const { pairs } = match(m, layout, found, it === 0 ? LOOSE : INLIER);
      const idx = pairs.map((f, s) => [s, f]).filter(([, f]) => f >= 0);
      if (idx.length < 3) break;
      const next = affineLsq(idx.map(([s]) => layout[s]), idx.map(([, f]) => found[f]));
      if (!next) break;
      m = next;
    }
    const { pairs, P } = match(m, layout, found, INLIER);
    const sc = Math.max(scaleOf(m), 1e-9);
    let hits = 0, err = 0;
    pairs.forEach((f, s) => { if (f >= 0) { hits++; err += Math.hypot(P[s].x - found[f].x, P[s].y - found[f].y) / sc; } });
    const key: [number, number] = [hits, -err];
    if (!best || key[0] > best.key[0] || (key[0] === best.key[0] && key[1] > best.key[1])) best = { key, m, pairs, P };
  }
  return best;
}
/** Fit both lamp layouts to the found part centres and keep the one that explains the most parts. Null if under 4 parts. */
export function fitLayout(found: Pt[]): Fit | null {
  if (found.length < 4) return null;
  let best: { r: NonNullable<ReturnType<typeof fitOne>>; layout: Pt[] } | null = null;
  for (const layout of LAYOUTS) {
    const r = fitOne(layout, found);
    if (r && (!best || r.key[0] > best.r.key[0] || (r.key[0] === best.r.key[0] && r.key[1] > best.r.key[1]))) best = { r, layout };
  }
  if (!best || best.r.key[0] < 4) return null;
  const { r, layout } = best;
  return { spots: layout.map((p, s) => ({ cls: p.cls, x: r.P[s].x, y: r.P[s].y, found: r.pairs[s] >= 0 })), scale: scaleOf(r.m), matched: r.key[0] };
}
