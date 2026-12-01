import type { Box } from '../../core/yolo';

/** Reported class order; the module maps SH17 class ids to this order. */
export const PPE_CLASSES = ['person', 'helmet', 'vest', 'gloves', 'glasses', 'mask'] as const;
export type PpeItem = Exclude<(typeof PPE_CLASSES)[number], 'person'>;
export const PPE_ITEMS: PpeItem[] = ['helmet', 'vest', 'gloves', 'glasses', 'mask'];

const HEAD_ITEMS = new Set<PpeItem>(['helmet', 'glasses', 'mask']);

export interface PersonStatus { person: Box; worn: PpeItem[]; missing: PpeItem[]; compliant: boolean; }

/**
 * Assign each PPE detection to the person whose box contains its center.
 * Head items (helmet, glasses, mask) must also sit in the upper 45% of the person box.
 * If boxes overlap, the smallest containing person wins.
 */
export function assess(boxes: Box[], required: Set<PpeItem>): PersonStatus[] {
  const people = boxes.filter((b) => b.cls === 0);
  const worn = people.map(() => new Set<PpeItem>());
  for (const b of boxes) {
    if (b.cls === 0) continue;
    const item = PPE_CLASSES[b.cls] as PpeItem;
    const cx = b.x + b.w / 2, cy = b.y + b.h / 2;
    let best = -1, bestArea = Infinity;
    people.forEach((p, i) => {
      if (cx < p.x || cx > p.x + p.w || cy < p.y || cy > p.y + p.h) return;
      if (HEAD_ITEMS.has(item) && cy > p.y + p.h * 0.45) return;
      if (p.w * p.h < bestArea) { best = i; bestArea = p.w * p.h; }
    });
    if (best >= 0) worn[best].add(item);
  }
  return people.map((person, i) => {
    const missing = PPE_ITEMS.filter((it) => required.has(it) && !worn[i].has(it));
    return { person, worn: [...worn[i]], missing, compliant: missing.length === 0 };
  });
}
