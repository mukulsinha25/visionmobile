import { tx } from './db';
/** A switch part flagged as bad by the Switch parts module: one photo, stored on the device. */
export interface SwitchFlag {
  id?: number;
  createdAt: number;
  /** Anomaly score of the part and the threshold in force when it was flagged. */
  score: number;
  threshold: number;
  width: number;
  height: number;
  /** Full photo with the suspicious area outlined. */
  photo: Blob;
  /** The same moment without any drawing, for review. */
  clean: Blob;
  thumb: Blob;
}
export const addFlag = (f: SwitchFlag) => tx<IDBValidKey>('flags', 'readwrite', (s) => s.add(f));
export const listFlags = async () => (await tx<SwitchFlag[]>('flags', 'readonly', (s) => s.getAll())).sort((a, b) => b.createdAt - a.createdAt);
export const deleteFlag = (id: number) => tx<undefined>('flags', 'readwrite', (s) => s.delete(id));
export const countFlags = () => tx<number>('flags', 'readonly', (s) => s.count());
export const flagPhotoName = (f: SwitchFlag, clean = false) => `switch-flag-${f.id ?? 'new'}${clean ? '-clean' : ''}.jpg`;
const cell = (x: string | number) => `"${String(x).replace(/"/g, '""')}"`;
export function flagsToCsv(list: SwitchFlag[]): Blob {
  const head = ['Flag ID', 'Date and time', 'Anomaly score', 'Threshold', 'Photo size', 'Photo file'];
  const rows = list.map((f) => [f.id ?? '', new Date(f.createdAt).toLocaleString(), f.score.toFixed(2), f.threshold.toFixed(2), `${f.width}x${f.height}`, flagPhotoName(f)]);
  return new Blob(['\ufeff' + [head, ...rows].map((r) => r.map(cell).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' });
}
