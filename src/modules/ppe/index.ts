import type { DrawOptions, Frame, LoadProgress, ModelVariant, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { YoloRunner, type Box } from '../../core/yolo';
import { assess, PPE_ITEMS, type PersonStatus, type PpeItem } from './assess';

const INPUT = 416;
interface Variant extends ModelVariant { file: string; label2: string; }
// Only DEFAULT_VARIANT is offered in the UI. The others stay defined so they can be switched back on (see `variants` below).
const VARIANTS: Variant[] = [
  { id: 'n', label: 'Fast · YOLOv8n', label2: 'YOLOv8n', hint: 'Lowest accuracy (mAP50 0.62)', sizeBytes: 12_181_340, file: `yolov8n-sh17-${INPUT}.onnx` },
  { id: 's', label: 'Balanced · YOLOv8s', label2: 'YOLOv8s', hint: 'Better (mAP50 0.74), about 3x slower', sizeBytes: 22_346_088, file: `yolov8s-sh17-${INPUT}-fp16.onnx` },
  { id: 'm', label: 'Accurate · YOLOv8m', label2: 'YOLOv8m', hint: 'Best (mAP50 0.79); high-end phones only', sizeBytes: 51_794_165, file: `yolov8m-sh17-${INPUT}-fp16.onnx` },
];
const DEFAULT_VARIANT = VARIANTS.find((v) => v.id === 'm')!;
// SH17 class ids (official sh17.yaml order) for: person, helmet, vest, gloves, glasses, mask. Must match PPE_CLASSES order.
const SH17_IDS = [0, 10, 16, 9, 8, 5];
const STORAGE_KEY = 'visionkit.ppe.required';

const metadata: ModuleMetadata = {
  id: 'ppe',
  name: 'PPE Compliance',
  icon: '🦺',
  description: 'Checks each person for helmet, vest, gloves, glasses and mask. Pick what is required in Settings.',
  maturity: 'beta',
  sizeBytes: DEFAULT_VARIANT.sizeBytes,
  accent: '#ea580c',
  // To offer a model choice again, add: variants: VARIANTS.map(({ file: _f, label2: _l, ...v }) => v),
};

export interface PpeResult { boxes: Box[]; people: PersonStatus[]; frameW: number; frameH: number; }

const LABELS: Record<PpeItem, string> = { helmet: 'Helmet', vest: 'Vest', gloves: 'Gloves', glasses: 'Glasses', mask: 'Mask' };
const COLORS = ['', '#facc15', '#fb923c', '#22d3ee', '#a3e635', '#e879f9'];

function loadRequired(): Set<PpeItem> {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null') as PpeItem[] | null;
    if (saved) return new Set(saved.filter((s) => PPE_ITEMS.includes(s)));
  } catch { /* ignore corrupt storage */ }
  return new Set<PpeItem>(['helmet', 'vest']);
}

class Ppe implements VisionModule<PpeResult> {
  metadata = metadata;
  backend: string | undefined;
  variantLabel: string;
  private required = loadRequired();
  constructor(private variant: Variant) { this.variantLabel = variant.label2; }
  private runner = new YoloRunner(INPUT, 'letterbox', 0.3, 0.5, SH17_IDS);

  async load(onProgress: LoadProgress) {
    let buf: ArrayBuffer | null = await fetchWithProgress(`${import.meta.env.BASE_URL}models/${this.variant.file}`, onProgress, this.variant.sizeBytes);
    await this.runner.init(buf);
    buf = null;
    this.backend = this.runner.backend;
  }

  async infer(frame: Frame): Promise<PpeResult> {
    const { boxes, frameW, frameH } = await this.runner.detect(frame);
    return { boxes, people: assess(boxes, this.required), frameW, frameH };
  }

  settingsPanel(): HTMLElement {
    const box = document.createElement('div');
    const h = document.createElement('div');
    h.textContent = 'Required PPE';
    h.style.fontWeight = '700';
    box.append(h);
    for (const item of PPE_ITEMS) {
      const label = document.createElement('label');
      label.style.cssText = 'display:flex;align-items:center;gap:10px;padding:8px 0;font-size:16px';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = this.required.has(item);
      cb.style.cssText = 'width:22px;height:22px';
      cb.onchange = () => {
        if (cb.checked) this.required.add(item); else this.required.delete(item);
        localStorage.setItem(STORAGE_KEY, JSON.stringify([...this.required]));
      };
      label.append(cb, LABELS[item]);
      box.append(label);
    }
    return box;
  }

  draw(ctx: CanvasRenderingContext2D, r: PpeResult, { mirror }: DrawOptions) {
    const W = ctx.canvas.width;
    const fs = Math.max(12, Math.round(W / 40));
    ctx.font = `700 ${fs}px system-ui, sans-serif`;
    ctx.textBaseline = 'top';
    const flipX = (x: number, w: number) => (mirror ? W - x - w : x);
    // PPE items: thin boxes
    ctx.lineWidth = Math.max(1.5, W / 480);
    for (const b of r.boxes) {
      if (b.cls === 0) continue;
      ctx.strokeStyle = COLORS[b.cls];
      ctx.strokeRect(flipX(b.x, b.w), b.y, b.w, b.h);
    }
    // People: green when compliant, red with the missing list otherwise
    ctx.lineWidth = Math.max(3, W / 240);
    for (const s of r.people) {
      const b = s.person, x = flipX(b.x, b.w);
      const color = s.compliant ? '#22c55e' : '#ef4444';
      ctx.strokeStyle = color;
      ctx.strokeRect(x, b.y, b.w, b.h);
      const label = s.compliant ? 'Compliant' : `Missing: ${s.missing.map((m) => LABELS[m]).join(', ')}`;
      const tw = ctx.measureText(label).width + 10;
      const ty = b.y - fs - 6 >= 0 ? b.y - fs - 6 : b.y;
      ctx.fillStyle = color;
      ctx.fillRect(x, ty, tw, fs + 6);
      ctx.fillStyle = '#fff';
      ctx.fillText(label, x + 5, ty + 3);
    }
  }

  dispose() { this.runner.dispose(); }
}

export const ppeEntry: ModuleEntry = { metadata, create: async (variantId) => new Ppe(VARIANTS.find((v) => v.id === variantId) ?? DEFAULT_VARIANT) };
