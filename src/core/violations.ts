import { tx } from './db';

/** A PPE violation captured automatically: one photo of the person, stored on the device. */
export interface Violation {
  id?: number;
  createdAt: number;
  module: string;
  /** PPE items that were required but not found. */
  missing: string[];
  /** All PPE items required at the time. */
  required: string[];
  /**
   * clear: the face was sharp and large enough in the photo.
   * zoomed: it was not, so the photo was cropped tighter on the head and shoulders.
   * unclear: no usable face even after zooming (too far away, blurred, or facing away).
   */
  faceClarity: 'clear' | 'zoomed' | 'unclear';
  /** Size of the saved photo. */
  width: number;
  height: number;
  photo: Blob;
  thumb: Blob;
}

export const addViolation = (v: Violation) => tx<IDBValidKey>('violations', 'readwrite', (s) => s.add(v));
export const listViolations = async () => (await tx<Violation[]>('violations', 'readonly', (s) => s.getAll())).sort((a, b) => b.createdAt - a.createdAt);
export const deleteViolation = (id: number) => tx<undefined>('violations', 'readwrite', (s) => s.delete(id));
export const countViolations = () => tx<number>('violations', 'readonly', (s) => s.count());

export const violationPhotoName = (v: Violation) => `ppe-violation-${v.id ?? 'new'}.jpg`;

const cell = (x: string | number) => `"${String(x).replace(/"/g, '""')}"`;
export function violationsToCsv(list: Violation[]): Blob {
  const head = ['Violation ID', 'Date and time', 'Module', 'Missing PPE', 'Required PPE', 'Face clarity', 'Photo size', 'Photo file'];
  const rows = list.map((v) => [v.id ?? '', new Date(v.createdAt).toLocaleString(), v.module, v.missing.join('; '), v.required.join('; '), v.faceClarity, `${v.width}x${v.height}`, violationPhotoName(v)]);
  return new Blob(['\ufeff' + [head, ...rows].map((r) => r.map(cell).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' });
}
