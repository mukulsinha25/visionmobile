/**
 * Lamp area for the second detection pass. With the phone high above the lamp (a stand at about 5 ft) the lamp is small in
 * the frame, and shrinking the whole frame into the 640 px model input leaves the pins and washers a few pixels wide. So the
 * app finds the lamp first (pass 1 on the whole frame, or the area followed from the last frame), then runs the model on
 * that area cut from the full-resolution frame. Tested in training/light/sim_twopass.py.
 */
import { fitLayout } from './layout';
import type { Box } from '../../core/yolo';

export interface Rect { x: number; y: number; w: number; h: number; }

/** Layout units (lamp radius = 1) added around the fitted part places: the lamp body reaches beyond its parts. */
const MARGIN = 0.8;
/** Without a layout fit: share of the parts' extent added on each side. */
const LOOSE_MARGIN = 0.6;

function clamp(x1: number, y1: number, x2: number, y2: number, W: number, H: number): Rect | null {
  x1 = Math.max(0, x1); y1 = Math.max(0, y1); x2 = Math.min(W, x2); y2 = Math.min(H, y2);
  const w = x2 - x1, h = y2 - y1;
  return w > 16 && h > 16 ? { x: Math.round(x1), y: Math.round(y1), w: Math.round(w), h: Math.round(h) } : null;
}

/** Area around the lamp, from the parts found (frame pixels). Null if too few parts to tell where the lamp is. */
export function lampArea(boxes: Box[], W: number, H: number): Rect | null {
  const fit = fitLayout(boxes.map((b) => ({ cls: b.cls, x: b.x + b.w / 2, y: b.y + b.h / 2 })));
  if (fit) {
    const xs = fit.spots.map((s) => s.x), ys = fit.spots.map((s) => s.y), m = MARGIN * fit.scale;
    return clamp(Math.min(...xs) - m, Math.min(...ys) - m, Math.max(...xs) + m, Math.max(...ys) + m, W, H);
  }
  if (boxes.length < 2) return null;
  const x1 = Math.min(...boxes.map((b) => b.x)), y1 = Math.min(...boxes.map((b) => b.y));
  const x2 = Math.max(...boxes.map((b) => b.x + b.w)), y2 = Math.max(...boxes.map((b) => b.y + b.h));
  const s = Math.max(x2 - x1, y2 - y1) * LOOSE_MARGIN;
  return clamp(x1 - s, y1 - s, x2 + s, y2 + s, W, H);
}

/** True if the area is most of the frame, so cropping gains nothing. */
export function nearlyWhole(r: Rect, W: number, H: number): boolean { return r.w * r.h > 0.8 * W * H; }

/** The last lamp area, kept as a share of the frame so it survives a restart (the stand does not move). */
const KEY = 'visionkit.light.lampArea';
export function remember(r: Rect, W: number, H: number) {
  localStorage.setItem(KEY, JSON.stringify({ x: r.x / W, y: r.y / H, w: r.w / W, h: r.h / H, W, H }));
}
export function remembered(W: number, H: number): Rect | null {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? 'null');
    if (!v || Math.abs(v.W / v.H - W / H) > 0.05) return null;   // frame turned (portrait <-> landscape): not valid
    return clamp(v.x * W, v.y * H, (v.x + v.w) * W, (v.y + v.h) * H, W, H);
  } catch { return null; }
}

/**
 * Overlapping tiles (2 across, 3 down, 25% overlap) for finding a lamp too small to see on the whole frame: each tile goes
 * to the model at a larger scale. Tested in training/light/sim_tiles.py.
 */
export function tiles(W: number, H: number, nx = 2, ny = 3, ov = 0.25): Rect[] {
  const tw = (W / nx) * (1 + ov), th = (H / ny) * (1 + ov), out: Rect[] = [];
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
    const x = Math.min(Math.max(0, (i * W) / nx - (tw * ov) / 2), W - tw), y = Math.min(Math.max(0, (j * H) / ny - (th * ov) / 2), H - th);
    out.push({ x: Math.round(x), y: Math.round(y), w: Math.round(tw), h: Math.round(th) });
  }
  return out;
}
