/**
 * URL of a file in public/models with its content hash added (?v=...). The offline cache keeps files by URL, so a retrained
 * model saved under the same file name still reaches phones that already have the old one.
 */
export function modelUrl(file: string): string {
  const v = __MODEL_HASHES__[file];
  return `${import.meta.env.BASE_URL}models/${file}${v ? `?v=${v}` : ''}`;
}

/** When a model file was pushed, as dd-mm-hh:mm in the phone's time zone, or '' if unknown. */
export function modelDate(file: string): string {
  const iso = __MODEL_DATES__[file];
  if (!iso) return '';
  const d = new Date(iso), p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getDate())}-${p(d.getMonth() + 1)}-${p(d.getHours())}:${p(d.getMinutes())}`;
}
/** Deletes cached copies of models whose version is no longer current (each retrained model would otherwise stay on the phone). */
export async function dropOldModelCopies(): Promise<void> {
  if (!('caches' in self)) return;
  // The cache used before model URLs had versions: everything in it is out of date (models and runtime files).
  await caches.delete('visionkit-assets');
  for (const name of await caches.keys()) {
    const cache = await caches.open(name);
    for (const req of await cache.keys()) {
      const u = new URL(req.url);
      const i = u.pathname.lastIndexOf('/models/');
      if (i < 0) continue;
      const file = decodeURIComponent(u.pathname.slice(i + 8));
      const current = __MODEL_HASHES__[file];
      if (current && u.searchParams.get('v') !== current) await cache.delete(req);
    }
  }
}
