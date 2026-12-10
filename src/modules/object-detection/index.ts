import { modelUrl } from '../../core/models';
import type { DrawOptions, Frame, LoadProgress, ModelVariant, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { createSession, ort, type Backend } from '../../core/ort';
import { COCO_LABELS } from './labels';

const INPUT = 320;
const CONF = 0.35;
const IOU = 0.45;

interface Variant extends ModelVariant { file: string; }
// Only DEFAULT_VARIANT is offered in the UI. The others stay defined so they can be switched back on (see `variants` below).
const VARIANTS: Variant[] = [
  { id: 'n', label: 'Fast · YOLO11n', hint: 'Best for most phones', sizeBytes: 10_615_287, file: `yolo11n-coco-${INPUT}.onnx` },
  { id: 'm', label: 'Accurate · YOLO11m', hint: 'Slower; high-end phones only', sizeBytes: 40_344_089, file: `yolo11m-coco-${INPUT}-fp16.onnx` },
  { id: 'm32', label: 'Accurate · YOLO11m (full precision)', hint: 'Largest; use if fp16 misbehaves on your device', sizeBytes: 80_547_497, file: `yolo11m-coco-${INPUT}.onnx` },
];

const DEFAULT_VARIANT = VARIANTS.find((v) => v.id === 'm')!;

export interface Detection { x: number; y: number; w: number; h: number; score: number; cls: number; }
export interface DetectionResult { detections: Detection[]; frameW: number; frameH: number; }

const metadata: ModuleMetadata = {
  id: 'object-detection',
  name: 'Object Detection',
  icon: '🔍',
  description: 'Detects 80 everyday object types (people, vehicles, tools, bottles…).',
  maturity: 'ready',
  sizeBytes: DEFAULT_VARIANT.sizeBytes,
  accent: '#2563eb',
  // To offer a model choice again, add: variants: VARIANTS.map(({ file: _f, ...v }) => v),
};

function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter + 1e-9);
}

function nms(dets: Detection[]): Detection[] {
  dets.sort((a, b) => b.score - a.score);
  const keep: Detection[] = [];
  for (const d of dets) {
    if (keep.every((k) => k.cls !== d.cls || iou(k, d) < IOU)) keep.push(d);
    if (keep.length >= 50) break;
  }
  return keep;
}

class ObjectDetection implements VisionModule<DetectionResult> {
  metadata: ModuleMetadata = metadata;
  backend: Backend | undefined;
  variantLabel: string;
  modelFile: string;
  private session!: ort.InferenceSession;
  private canvas = document.createElement('canvas');
  private cctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
  private input = new Float32Array(3 * INPUT * INPUT);

  constructor(private variant: Variant) {
    this.canvas.width = this.canvas.height = INPUT;
    this.variantLabel = variant.label.split('·').pop()!.trim();
    this.modelFile = variant.file;
  }

  async load(onProgress: LoadProgress) {
    const url = modelUrl(this.variant.file);
    const buf = await fetchWithProgress(url, onProgress, this.variant.sizeBytes);
    const { session, backend } = await createSession(buf);
    this.session = session;
    this.backend = backend;
  }

  async infer(frame: Frame): Promise<DetectionResult> {
    const fw = frame.videoWidth, fh = frame.videoHeight;
    // Letterbox into INPUT x INPUT, grey padding.
    const scale = Math.min(INPUT / fw, INPUT / fh);
    const nw = Math.round(fw * scale), nh = Math.round(fh * scale);
    const padX = (INPUT - nw) / 2, padY = (INPUT - nh) / 2;
    this.cctx.fillStyle = 'rgb(114,114,114)';
    this.cctx.fillRect(0, 0, INPUT, INPUT);
    this.cctx.drawImage(frame, padX, padY, nw, nh);
    const px = this.cctx.getImageData(0, 0, INPUT, INPUT).data;
    const plane = INPUT * INPUT;
    const t = this.input;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      t[i] = px[p] / 255;
      t[plane + i] = px[p + 1] / 255;
      t[2 * plane + i] = px[p + 2] / 255;
    }
    const inTensor = new ort.Tensor('float32', t, [1, 3, INPUT, INPUT]);
    const out = await this.session.run({ [this.session.inputNames[0]]: inTensor });
    const o = out[this.session.outputNames[0]];
    const data = (o.data as Float32Array).slice(); // copy, then free the runtime-owned tensors
    const [, nAttr, nBox] = o.dims as number[]; // [1, 4+nc, N]
    inTensor.dispose();
    o.dispose();
    const nc = nAttr - 4;
    const dets: Detection[] = [];
    for (let i = 0; i < nBox; i++) {
      let best = 0, cls = -1;
      for (let c = 0; c < nc; c++) {
        const s = data[(4 + c) * nBox + i];
        if (s > best) { best = s; cls = c; }
      }
      if (best < CONF) continue;
      const cx = data[i], cy = data[nBox + i], w = data[2 * nBox + i], h = data[3 * nBox + i];
      // Map back to frame pixels, clamped to the frame.
      const x1 = Math.max(0, (cx - w / 2 - padX) / scale), y1 = Math.max(0, (cy - h / 2 - padY) / scale);
      const x2 = Math.min(fw, (cx + w / 2 - padX) / scale), y2 = Math.min(fh, (cy + h / 2 - padY) / scale);
      dets.push({ x: x1, y: y1, w: x2 - x1, h: y2 - y1, score: best, cls });
    }
    return { detections: nms(dets), frameW: fw, frameH: fh };
  }

  draw(ctx: CanvasRenderingContext2D, r: DetectionResult, { mirror }: DrawOptions) {
    const { width: W } = ctx.canvas;
    const lw = Math.max(2, W / 320);
    const fs = Math.max(12, Math.round(W / 40));
    ctx.lineWidth = lw;
    ctx.font = `600 ${fs}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    for (const d of r.detections) {
      const x = mirror ? W - d.x - d.w : d.x; // preview is mirrored, so flip boxes (text stays readable)
      const color = `hsl(${(d.cls * 47) % 360} 90% 55%)`;
      ctx.strokeStyle = color;
      ctx.strokeRect(x, d.y, d.w, d.h);
      const label = `${COCO_LABELS[d.cls] ?? d.cls} ${Math.round(d.score * 100)}%`;
      const tw = ctx.measureText(label).width + 8;
      const ty = d.y - fs - 4 >= 0 ? d.y - fs - 4 : d.y;
      ctx.fillStyle = color;
      ctx.fillRect(x, ty, tw, fs + 4);
      ctx.fillStyle = '#000';
      ctx.fillText(label, x + 4, ty + 2);
    }
  }

  dispose() { void this.session?.release(); }
}

export const objectDetectionEntry: ModuleEntry = {
  metadata,
  create: async (variantId) => new ObjectDetection(VARIANTS.find((v) => v.id === variantId) ?? DEFAULT_VARIANT),
};
