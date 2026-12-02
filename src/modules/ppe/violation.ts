import { iou, type Box } from '../../core/yolo';
import type { PersonStatus } from './assess';

export interface Rect { x: number; y: number; w: number; h: number; }

/** A violation must last this long (and span at least MIN_FRAMES frames) before a photo is taken, to ignore one-frame glitches. */
export const STABLE_MS = 700;
export const MIN_FRAMES = 3;
/**
 * People shorter than this fraction of the frame height are ignored for violation photos. The detector misses PPE on small, distant
 * people (it flagged workers wearing hard hats in testing), and a photo log of false violations would be misleading.
 */
export const MIN_PERSON_HEIGHT = 0.25;
/** Face smaller than this (shorter side, in pixels of the ~8 MP photo) or blurrier than MIN_SHARPNESS counts as "not clear".
 *  MIN_SHARPNESS was chosen from 147 labelled faces of the PPE test set: sharp faces scored 110+ (10th percentile), the same faces blurred scored 13 or less. */
export const MIN_FACE_PX = 140;
export const MIN_SHARPNESS = 40;

interface Track { box: Box; frames: number; since: number; missed: number; captured: boolean; }

/**
 * Follows people from frame to frame so that each person who stays in violation is photographed once,
 * and a person who leaves and comes back (or someone new) is photographed again.
 */
export class ViolationTracker {
  private tracks: Track[] = [];

  /** Returns true when someone has been in violation long enough and has not been photographed yet. */
  update(people: PersonStatus[], frameH: number, now = performance.now()): boolean {
    const used = new Set<Track>();
    for (const p of people) {
      let best: Track | null = null, bestIou = 0.3;
      for (const t of this.tracks) {
        if (used.has(t)) continue;
        const o = iou(t.box, p.person);
        if (o > bestIou) { best = t; bestIou = o; }
      }
      const t = best ?? { box: p.person, frames: 0, since: now, missed: 0, captured: false };
      if (!best) this.tracks.push(t);
      used.add(t);
      t.box = p.person; t.missed = 0;
      const reliable = p.person.h >= frameH * MIN_PERSON_HEIGHT; // too small in the frame: do not trust a "missing" result
      if (p.missing.length && reliable) { if (t.frames === 0) t.since = now; t.frames++; } else { t.frames = 0; }
    }
    for (const t of this.tracks) if (!used.has(t)) t.missed++;
    this.tracks = this.tracks.filter((t) => t.missed <= 8);
    return this.tracks.some((t) => !t.captured && t.frames >= MIN_FRAMES && now - t.since >= STABLE_MS);
  }

  /** Call after a photo was saved: everyone currently in violation was in that photo. */
  markCaptured() { for (const t of this.tracks) if (t.frames > 0) t.captured = true; }
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));

/** Moves/shrinks a rectangle so it lies inside the image. */
export function fitInside(r: Rect, W: number, H: number): Rect {
  const w = Math.min(r.w, W), h = Math.min(r.h, H);
  return { x: clamp(r.x, 0, W - w), y: clamp(r.y, 0, H - h), w, h };
}

export interface CropPlan { rect: Rect; clarity: 'clear' | 'zoomed' | 'unclear'; }

/**
 * Decides the photo framing for one person.
 * - Face large and sharp: whole person with a small margin.
 * - Face found but small: zoom to head and shoulders (the crop keeps the original pixels, nothing is invented).
 * - Face found but blurry, or no face found: zoom on the likely head area and mark the face as unclear.
 */
export function planCrop(person: Rect, face: Rect | null, sharp: number, W: number, H: number): CropPlan {
  const bigEnough = !!face && Math.min(face.w, face.h) >= MIN_FACE_PX;
  const sharpEnough = sharp >= MIN_SHARPNESS;
  if (face && bigEnough && sharpEnough) {
    const m = 0.12;
    return { rect: fitInside({ x: person.x - person.w * m, y: person.y - person.h * m, w: person.w * (1 + 2 * m), h: person.h * (1 + 2 * m) }, W, H), clarity: 'clear' };
  }
  // Zoom: head and shoulders, with the face (or the estimated head position) near the top-center.
  let cx: number, top: number, w: number;
  if (face) { cx = face.x + face.w / 2; w = face.w * 3.6; top = face.y - face.h * 0.6; }
  else { cx = person.x + person.w / 2; w = Math.max(person.w * 0.9, person.h * 0.28); top = person.y - person.h * 0.02; }
  const rect = fitInside({ x: cx - w / 2, y: top, w, h: w * 1.3 }, W, H);
  return { rect, clarity: face && sharpEnough ? 'zoomed' : 'unclear' };
}

/** Picks the face (preferred) or head box that sits in the upper half of a person's box. */
export function faceOf(person: Rect, faceBoxes: Box[], headBoxes: Box[]): Box | null {
  const inside = (b: Box) => {
    const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
    return cx >= person.x && cx <= person.x + person.w && cy >= person.y && cy <= person.y + person.h * 0.5;
  };
  const best = (l: Box[]) => l.filter(inside).sort((a, b) => b.score - a.score)[0] ?? null;
  return best(faceBoxes) ?? best(headBoxes);
}
