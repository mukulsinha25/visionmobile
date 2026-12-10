import { createSession, ort, type Backend } from './ort';

export interface Box { x: number; y: number; w: number; h: number; score: number; cls: number; }

export function iou(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}

export function nms(dets: Box[], iouThr: number, max = 100): Box[] {
  dets.sort((a, b) => b.score - a.score);
  const keep: Box[] = [];
  for (const d of dets) {
    if (keep.every((k) => k.cls !== d.cls || iou(k, d) < iouThr)) keep.push(d);
    if (keep.length >= max) break;
  }
  return keep;
}

export type Resize = 'letterbox' | 'stretch';

/** Runs a YOLO11 ONNX detector (output [1, 4+nc, N]) on a video frame. Boxes come back in frame pixels. */
export class YoloRunner {
  backend!: Backend;
  private session!: ort.InferenceSession;
  private canvas = document.createElement('canvas');
  private cctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
  private input: Float32Array;

  /** `classes`: model class ids to keep, in the order they should be reported (output cls = index in this list). */
  constructor(private size: number, private resize: Resize, private conf: number, private iouThr: number, private classes?: number[]) {
    this.canvas.width = this.canvas.height = size;
    this.input = new Float32Array(3 * size * size);
  }

  async init(model: ArrayBuffer) {
    const { session, backend } = await createSession(model);
    this.session = session;
    this.backend = backend;
  }

  /**
   * `classes` overrides the constructor's class list for this call (e.g. to also look for faces in a still photo).
   * `roi`: run on this area of the frame only (frame pixels); boxes still come back in whole-frame pixels.
   */
  detect(frame: HTMLVideoElement | ImageBitmap, classes?: number[], roi?: { x: number; y: number; w: number; h: number }): Promise<{ boxes: Box[]; frameW: number; frameH: number }> {
    // The input buffer and canvas are shared, so run one detection at a time (live frames and still photos can overlap).
    const run = this.queue.then(() => this.detectNow(frame, classes, roi));
    this.queue = run.then(() => undefined, () => undefined);
    return run;
  }

  private queue: Promise<void> = Promise.resolve();

  private async detectNow(frame: HTMLVideoElement | ImageBitmap, classes?: number[], roi?: { x: number; y: number; w: number; h: number }): Promise<{ boxes: Box[]; frameW: number; frameH: number }> {
    const S = this.size;
    const FW = frame instanceof HTMLVideoElement ? frame.videoWidth : frame.width;
    const FH = frame instanceof HTMLVideoElement ? frame.videoHeight : frame.height;
    const ox = roi?.x ?? 0, oy = roi?.y ?? 0, fw = roi?.w ?? FW, fh = roi?.h ?? FH;
    let sx: number, sy: number, padX = 0, padY = 0;
    if (this.resize === 'stretch') {
      this.cctx.drawImage(frame, ox, oy, fw, fh, 0, 0, S, S);
      sx = S / fw; sy = S / fh;
    } else {
      const s = Math.min(S / fw, S / fh);
      const nw = Math.round(fw * s), nh = Math.round(fh * s);
      padX = (S - nw) / 2; padY = (S - nh) / 2;
      this.cctx.fillStyle = 'rgb(114,114,114)';
      this.cctx.fillRect(0, 0, S, S);
      this.cctx.drawImage(frame, ox, oy, fw, fh, padX, padY, nw, nh);
      sx = sy = s;
    }
    const px = this.cctx.getImageData(0, 0, S, S).data;
    const plane = S * S, t = this.input;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      t[i] = px[p] / 255; t[plane + i] = px[p + 1] / 255; t[2 * plane + i] = px[p + 2] / 255;
    }
    const inTensor = new ort.Tensor('float32', t, [1, 3, S, S]);
    const out = await this.session.run({ [this.session.inputNames[0]]: inTensor });
    const o = out[this.session.outputNames[0]];
    const data = (o.data as Float32Array).slice();
    const [, nAttr, nBox] = o.dims as number[];
    inTensor.dispose(); o.dispose();
    const ids = classes ?? this.classes ?? Array.from({ length: nAttr - 4 }, (_, c) => c);
    const boxes: Box[] = [];
    for (let i = 0; i < nBox; i++) {
      let best = 0, cls = -1;
      for (let k = 0; k < ids.length; k++) { const s = data[(4 + ids[k]) * nBox + i]; if (s > best) { best = s; cls = k; } }
      if (best < this.conf) continue;
      const cx = data[i], cy = data[nBox + i], w = data[2 * nBox + i], h = data[3 * nBox + i];
      const x1 = Math.max(0, (cx - w / 2 - padX) / sx), y1 = Math.max(0, (cy - h / 2 - padY) / sy);
      const x2 = Math.min(fw, (cx + w / 2 - padX) / sx), y2 = Math.min(fh, (cy + h / 2 - padY) / sy);
      boxes.push({ x: x1 + ox, y: y1 + oy, w: x2 - x1, h: y2 - y1, score: best, cls });
    }
    return { boxes: nms(boxes, this.iouThr), frameW: FW, frameH: FH };
  }

  dispose() { void this.session?.release(); }
}
