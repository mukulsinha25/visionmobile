import { tx } from './db';
/** A part flagged as bad by Switch parts or Light: one photo, stored on the device. */
export interface SwitchFlag {
  id?: number;
  createdAt: number;
  /** Module name, e.g. 'Switch parts' or 'Light'. Missing on flags saved before Light existed (those are all switch parts). */
  module?: string;
  /** Switch parts: anomaly score of the part and the threshold in force when it was flagged. */
  score?: number;
  threshold?: number;
  /** Light: what was missing, e.g. "1 grey cap". */
  reason?: string;
  width: number;
  height: number;
  /** Full photo with the suspicious area (Switch) or the parts found (Light) marked. */
  photo: Blob;
  /** The same moment without any drawing, for review. */
  clean: Blob;
  thumb: Blob;
}
export const addFlag = (f: SwitchFlag) => tx<IDBValidKey>('flags', 'readwrite', (s) => s.add(f));
export const listFlags = async () => (await tx<SwitchFlag[]>('flags', 'readonly', (s) => s.getAll())).sort((a, b) => b.createdAt - a.createdAt);
export const deleteFlag = (id: number) => tx<undefined>('flags', 'readwrite', (s) => s.delete(id));
export const countFlags = () => tx<number>('flags', 'readonly', (s) => s.count());
export const flagPhotoName = (f: SwitchFlag, clean = false) => `flag-${f.id ?? 'new'}${clean ? '-clean' : ''}.jpg`;
const cell = (x: string | number) => `"${String(x).replace(/"/g, '""')}"`;
export function flagsToCsv(list: SwitchFlag[]): Blob {
  const head = ['Flag ID', 'Date and time', 'Module', 'Reason', 'Anomaly score', 'Threshold', 'Photo size', 'Photo file'];
  const rows = list.map((f) => [f.id ?? '', new Date(f.createdAt).toLocaleString(), f.module ?? 'Switch parts', f.reason ?? '', f.score?.toFixed(2) ?? '', f.threshold?.toFixed(2) ?? '', `${f.width}x${f.height}`, flagPhotoName(f)]);
  return new Blob(['\ufeff' + [head, ...rows].map((r) => r.map(cell).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' });
}
