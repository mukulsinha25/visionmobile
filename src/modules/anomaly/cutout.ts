/**
 * Cuts the lit switch out of a camera frame so the model only sees the switch (no stand, fixture, table or orange light spill).
 * Must match cut_out() in training/switch/switch_crop.py, which prepared the training photos. The steps and numbers are the same:
 *  1. glow pixels on a copy with long side FIND: purple to magenta, saturated and bright. Keep the largest blob and every blob at
 *     least KEEP of its size (the stem can be separate from the octagon). Too little glow = no part.
 *  2. square around those blobs plus MARGIN on each side, drawn at S x S (outside the frame = black).
 *  3. glow pixels again on a GRID x GRID copy of that square; the switch blobs; close gaps of CLOSE cells; fill holes (the dark centre
 *     disc is enclosed by the ring); grow GROW cells. Pixels outside this mask become black.
 *  4. inside the mask, warm pixels (bright, green above blue: orange/yellow light spill) become black.
 */
const FIND = 160;
const GRID = 80;
const MARGIN = 0.08;
const GROW = 2;
const CLOSE = 4;
const MIN_BLOB = 0.004;
const KEEP = 0.1;
const WARM_MIN = 90;

/** Purple to magenta glow. Same integer tests as glow() in switch_crop.py. */
function glowMask(d: Uint8ClampedArray, n: number): Uint8Array {
  const m = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    const hue = (b * 10 > g * 16 && b * 10 >= r * 9) || (r * 10 > g * 16 && b * 10 > g * 16);
    m[i] = hue && mx > 115 && (mx - mn) * 100 > mx * 40 ? 1 : 0;
  }
  return m;
}

/** Keeps the largest 8-connected blob and every blob at least KEEP of its size. */
function largest(m: Uint8Array, W: number, H: number): { mask: Uint8Array; count: number } {
  const lab = new Int32Array(W * H);
  const sizes: number[] = [0];
  const stack: number[] = [];
  for (let s = 0; s < W * H; s++) {
    if (!m[s] || lab[s]) continue;
    const id = sizes.length; let size = 0;
    lab[s] = id; stack.push(s);
    while (stack.length) {
      const p = stack.pop()!; size++;
      const x = p % W, y = (p / W) | 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
        const q = ny * W + nx;
        if (m[q] && !lab[q]) { lab[q] = id; stack.push(q); }
      }
    }
    sizes.push(size);
  }
  const out = new Uint8Array(W * H);
  if (sizes.length === 1) return { mask: out, count: 0 };
  const max = Math.max(...sizes);
  let count = 0;
  for (let i = 0; i < W * H; i++) if (lab[i] && sizes[lab[i]] >= max * KEEP) { out[i] = 1; count++; }
  return { mask: out, count };
}

/** One step of 3x3 dilation (grow) or erosion (shrink); cells outside the grid count as empty. */
function step(m: Uint8Array, N: number, grow: boolean): Uint8Array {
  const o = new Uint8Array(N * N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    let any = 0, all = 1;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      const v = nx >= 0 && ny >= 0 && nx < N && ny < N ? m[ny * N + nx] : 0;
      any |= v; all &= v;
    }
    o[y * N + x] = grow ? any : all;
  }
  return o;
}

/** Fills enclosed holes: background not connected (4-connected) to the border becomes foreground. */
function fillHoles(m: Uint8Array, N: number): Uint8Array {
  const outside = new Uint8Array(N * N);
  const stack: number[] = [];
  for (let i = 0; i < N; i++) for (const p of [i, (N - 1) * N + i, i * N, i * N + N - 1]) if (!m[p] && !outside[p]) { outside[p] = 1; stack.push(p); }
  while (stack.length) {
    const p = stack.pop()!, x = p % N, y = (p / N) | 0;
    for (const [nx, ny] of [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]]) {
      if (nx < 0 || ny < 0 || nx >= N || ny >= N) continue;
      const q = ny * N + nx;
      if (!m[q] && !outside[q]) { outside[q] = 1; stack.push(q); }
    }
  }
  const o = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) o[i] = outside[i] ? 0 : 1;
  return o;
}

export interface Cut {
  /** Square in frame pixels that was drawn into the model input. */
  x: number; y: number; side: number;
  /** Share of the S x S input that is switch (not blacked out). */
  coverage: number;
}

export class SwitchCutter {
  private find = document.createElement('canvas');
  private fctx = this.find.getContext('2d', { willReadFrequently: true })!;
  private grid = document.createElement('canvas');
  private gctx = this.grid.getContext('2d', { willReadFrequently: true })!;
  constructor() { this.grid.width = this.grid.height = GRID; }

  /**
   * Draws the cut-out switch into `out` (an S x S canvas context) and returns where it came from, or null when no lit part is in view.
   */
  cut(frame: CanvasImageSource, w: number, h: number, out: CanvasRenderingContext2D, S: number): Cut | null {
    // 1. find the glowing part on a small copy
    const k = FIND / Math.max(w, h);
    const fw = Math.max(1, Math.round(w * k)), fh = Math.max(1, Math.round(h * k));
    if (this.find.width !== fw || this.find.height !== fh) { this.find.width = fw; this.find.height = fh; }
    this.fctx.imageSmoothingQuality = 'high';
    this.fctx.drawImage(frame, 0, 0, fw, fh);
    const fd = this.fctx.getImageData(0, 0, fw, fh).data;
    const { mask, count } = largest(glowMask(fd, fw * fh), fw, fh);
    if (count < MIN_BLOB * fw * fh) return null;
    let x0 = fw, y0 = fh, x1 = -1, y1 = -1;
    for (let i = 0; i < fw * fh; i++) if (mask[i]) {
      const x = i % fw, y = (i / fw) | 0;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
    }
    const bx0 = x0 / k, bx1 = (x1 + 1) / k, by0 = y0 / k, by1 = (y1 + 1) / k;
    const side = Math.max(bx1 - bx0, by1 - by0) * (1 + 2 * MARGIN);
    // Whole pixels, like PIL's crop in switch_crop.py.
    const sx = Math.round((bx0 + bx1) / 2 - side / 2), sy = Math.round((by0 + by1) / 2 - side / 2);
    const sideR = Math.round((bx0 + bx1) / 2 + side / 2) - sx;
    // 2. the square, at S x S; parts outside the frame stay black
    out.fillStyle = '#000'; out.fillRect(0, 0, S, S);
    // Large downscale (e.g. 1500 -> 320): 'high' keeps the fine mesh texture closer to PIL's filtered resize.
    out.imageSmoothingEnabled = true; out.imageSmoothingQuality = 'high';
    const cx0 = Math.max(0, sx), cy0 = Math.max(0, sy), cx1 = Math.min(w, sx + sideR), cy1 = Math.min(h, sy + sideR);
    const r = S / sideR;
    out.drawImage(frame, cx0, cy0, cx1 - cx0, cy1 - cy0, (cx0 - sx) * r, (cy0 - sy) * r, (cx1 - cx0) * r, (cy1 - cy0) * r);
    // 3. switch mask on a GRID x GRID copy of the square
    this.gctx.imageSmoothingQuality = 'high';
    this.gctx.drawImage(out.canvas, 0, 0, S, S, 0, 0, GRID, GRID);
    let m: Uint8Array = largest(glowMask(this.gctx.getImageData(0, 0, GRID, GRID).data, GRID * GRID), GRID, GRID).mask;
    // close gaps: grow then shrink CLOSE cells, on a grid padded by CLOSE + 1 so the border does not cut the ring
    const P = GRID + 2 * (CLOSE + 1), pad = new Uint8Array(P * P);
    for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) pad[(y + CLOSE + 1) * P + x + CLOSE + 1] = m[y * GRID + x];
    let q: Uint8Array = pad;
    for (let i = 0; i < CLOSE; i++) q = step(q, P, true);
    for (let i = 0; i < CLOSE; i++) q = step(q, P, false);
    m = new Uint8Array(GRID * GRID);
    for (let y = 0; y < GRID; y++) for (let x = 0; x < GRID; x++) m[y * GRID + x] = q[(y + CLOSE + 1) * P + x + CLOSE + 1];
    m = fillHoles(m, GRID);
    for (let i = 0; i < GROW; i++) m = step(m, GRID, true);
    // 4. black out everything outside the mask, and warm (orange) pixels inside it
    const img = out.getImageData(0, 0, S, S), d = img.data, cell = S / GRID;
    let kept = 0;
    for (let y = 0; y < S; y++) {
      const gy = Math.min(GRID - 1, (y / cell) | 0);
      for (let x = 0; x < S; x++) {
        const p = (y * S + x) * 4, gx = Math.min(GRID - 1, (x / cell) | 0);
        const g = d[p + 1], b = d[p + 2];
        const warm = Math.max(d[p], g, b) > WARM_MIN && g * 10 > b * 11;
        if (!m[gy * GRID + gx] || warm) { d[p] = d[p + 1] = d[p + 2] = 0; } else kept++;
      }
    }
    out.putImageData(img, 0, 0);
    return { x: sx, y: sy, side: sideR, coverage: kept / (S * S) };
  }
}
