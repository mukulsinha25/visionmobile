/** Rejection reports, stored on the device in IndexedDB. Nothing is uploaded. */
export interface Report {
  id?: number;
  createdAt: number;
  status: 'Rejected';
  partNumber: string;
  /** One or more defect reasons. `reason` is the same list as text, kept for older readers. */
  reasonIds: string[];
  reasons: string[];
  reason: string;
  quantity: number;
  station: string;
  operator: string;
  module: string;
  transcript: string;
  /** One or more photos of the same rejected part (about 8 MP each). */
  photos: Blob[];
  /** Small versions of `photos` for lists. Older reports do not have them. */
  thumbs?: Blob[];
  /** Photo of the operator, taken with the front camera when the report was saved. Missing if it could not be taken. */
  operatorPhoto?: Blob;
  operatorThumb?: Blob;
}

const DB = 'visionkit';
const STORE = 'reports';

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'id', autoIncrement: true });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx<T>(mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise((resolve, reject) => {
    const t = db.transaction(STORE, mode);
    const r = fn(t.objectStore(STORE));
    t.oncomplete = () => { db.close(); resolve(r.result); };
    t.onerror = () => { db.close(); reject(t.error); };
    t.onabort = () => { db.close(); reject(t.error); };
  });
}

export const addReport = (r: Report) => tx<IDBValidKey>('readwrite', (s) => s.add(r));
/** Older reports stored a single `photo`; expose them as `photos` too. */
const normalize = (r: Report & { photo?: Blob; reasonId?: string }): Report => ({
  ...r,
  photos: r.photos ?? (r.photo ? [r.photo] : []),
  reasonIds: r.reasonIds ?? (r.reasonId ? [r.reasonId] : []),
  reasons: r.reasons ?? (r.reason ? [r.reason] : []),
});
export const listReports = async () =>
  (await tx<Report[]>('readonly', (s) => s.getAll())).map(normalize).sort((a, b) => b.createdAt - a.createdAt);
export const deleteReport = (id: number) => tx<undefined>('readwrite', (s) => s.delete(id));
export const countReports = () => tx<number>('readonly', (s) => s.count());

const csvCell = (v: string | number) => `"${String(v).replace(/"/g, '""')}"`;

/** CSV with a UTF-8 BOM so Excel shows Hindi text correctly. */
export function reportsToCsv(reports: Report[]): Blob {
  const head = ['Report ID', 'Date and time', 'Status', 'Part number', 'Defect reason', 'Quantity', 'Station / line', 'Operator', 'Module', 'Defect photo files', 'Operator photo file', 'Notes / voice transcript'];
  const rows = reports.map((r) => [
    r.id ?? '', new Date(r.createdAt).toLocaleString(), r.status, r.partNumber, r.reasons.join('; '), r.quantity, r.station, r.operator,
    r.module, photoNames(r).join('; '), operatorPhotoName(r), r.transcript,
  ]);
  const text = [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
  return new Blob(['\ufeff' + text], { type: 'text/csv;charset=utf-8' });
}

export const photoNames = (r: Report) => r.photos.map((_, i) => `reject-${r.id ?? 'new'}-${i + 1}.jpg`);

export const operatorPhotoName = (r: Report) => (r.operatorPhoto ? `operator-${r.id ?? 'new'}.jpg` : '');
