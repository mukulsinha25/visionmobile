/** Photos are kept between MIN_MP and MAX_MP megapixels to save storage. */
export const TARGET_MP = 8;
export const MAX_MP = 10;

const canvasToBlob = (c: HTMLCanvasElement | OffscreenCanvas, type: string, q: number) =>
  new Promise<Blob | null>((res) => ('convertToBlob' in c ? c.convertToBlob({ type, quality: q }).then(res, () => res(null)) : c.toBlob(res, type, q)));

/**
 * Makes sure a still photo is at most MAX_MP megapixels and a reasonable file size.
 * Re-encodes as JPEG only when needed. Returns the final size too.
 */
export async function normalizeStill(blob: Blob): Promise<{ blob: Blob; width: number; height: number }> {
  const bmp = await createImageBitmap(blob); // applies EXIF rotation
  const { width: w, height: h } = bmp;
  const mp = (w * h) / 1e6;
  const tooBig = mp > MAX_MP;
  if (!tooBig && blob.size < 4_000_000 && blob.type === 'image/jpeg') { bmp.close(); return { blob, width: w, height: h }; }
  const s = tooBig ? Math.sqrt(TARGET_MP / mp) : 1;
  const W = Math.round(w * s), H = Math.round(h * s);
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  c.getContext('2d')!.drawImage(bmp, 0, 0, W, H);
  bmp.close();
  const out = await canvasToBlob(c, 'image/jpeg', 0.85);
  c.width = c.height = 0; // free the pixel memory right away
  return { blob: out ?? blob, width: W, height: H };
}

/** Small JPEG for lists and strips, so full-size photos never have to be decoded just to show a thumbnail. */
export async function makeThumb(src: Blob | HTMLCanvasElement, size = 240): Promise<Blob> {
  const w0 = src instanceof Blob ? 0 : src.width;
  let bmp: ImageBitmap;
  if (src instanceof Blob) {
    try { bmp = await createImageBitmap(src, { resizeWidth: size, resizeQuality: 'medium' }); }
    catch { bmp = await createImageBitmap(src); }
  } else bmp = await createImageBitmap(src);
  void w0;
  const s = Math.min(1, size / Math.max(bmp.width, bmp.height));
  const W = Math.max(1, Math.round(bmp.width * s)), H = Math.max(1, Math.round(bmp.height * s));
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  c.getContext('2d')!.drawImage(bmp, 0, 0, W, H);
  bmp.close();
  const out = await canvasToBlob(c, 'image/jpeg', 0.7);
  return out ?? new Blob();
}

/**
 * Sharpness score of an image region: variance of the Laplacian of a grayscale copy.
 * The region is measured at its own pixel size (capped at 128 px on the long side), never enlarged,
 * so a small but sharp face is not mistaken for a blurry one. Higher is sharper.
 */
export function sharpness(src: CanvasImageSource, sx: number, sy: number, sw: number, sh: number): number {
  const k = Math.min(1, 128 / Math.max(sw, sh));
  const W = Math.max(8, Math.round(sw * k)), H = Math.max(8, Math.round(sh * k));
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(src, sx, sy, sw, sh, 0, 0, W, H);
  const d = g.getImageData(0, 0, W, H).data;
  const gray = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) gray[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
  let sum = 0, sum2 = 0, n = 0;
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x;
    const l = gray[i - 1] + gray[i + 1] + gray[i - W] + gray[i + W] - 4 * gray[i];
    sum += l; sum2 += l * l; n++;
  }
  c.width = c.height = 0;
  const mean = sum / n;
  return sum2 / n - mean * mean;
}
