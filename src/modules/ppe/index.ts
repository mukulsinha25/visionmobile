import { modelUrl } from '../../core/models';
import type { DrawOptions, Frame, LoadProgress, ModelVariant, ModuleContext, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { YoloRunner, type Box } from '../../core/yolo';
import { assess, PPE_ITEMS, type PersonStatus, type PpeItem } from './assess';
import { faceOf, MIN_PERSON_HEIGHT, planCrop, ViolationTracker } from './violation';
import { makeThumb, sharpness } from '../../core/imaging';
import { addViolation } from '../../core/violations';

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
// Face and head classes of the same model, used only to frame the violation photo.
const FACE_ID = 3, HEAD_ID = 12;
const AUTO_KEY = 'visionkit.ppe.autoPhoto';
const COOLDOWN_MS = 4000;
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
  modelFile: string;
  private required = loadRequired();
  constructor(private variant: Variant) { this.variantLabel = variant.label2; this.modelFile = variant.file; }
  private runner = new YoloRunner(INPUT, 'letterbox', 0.3, 0.5, SH17_IDS);
  private ctx: ModuleContext | null = null;
  private tracker = new ViolationTracker();
  private capturing = false;
  private lastCaptureAt = 0;
  private autoPhoto = localStorage.getItem(AUTO_KEY) !== 'off'; // on by default

  attach(ctx: ModuleContext) { this.ctx = ctx; }

  async load(onProgress: LoadProgress) {
    let buf: ArrayBuffer | null = await fetchWithProgress(modelUrl(this.variant.file), onProgress, this.variant.sizeBytes);
    await this.runner.init(buf);
    buf = null;
    this.backend = this.runner.backend;
  }

  async infer(frame: Frame): Promise<PpeResult> {
    const { boxes, frameW, frameH } = await this.runner.detect(frame);
    const people = assess(boxes, this.required);
    // Always update the tracker so it follows people; take a photo only when someone has been in violation long enough.
    const due = this.tracker.update(people, frameH);
    if (due && this.autoPhoto && this.ctx && !this.capturing && Date.now() - this.lastCaptureAt > COOLDOWN_MS) void this.captureViolation(frame);
    return { boxes, people, frameW, frameH };
  }

  /** One high-resolution photo, then one cropped picture per person who is missing required PPE (face zoom when needed). */
  private async captureViolation(preview: HTMLVideoElement) {
    this.capturing = true;
    let bmp: ImageBitmap | null = null;
    try {
      const still = await this.ctx!.takeStill();
      bmp = await createImageBitmap(still ?? preview); // falls back to the preview frame if no still can be taken
      // Look again in the photo itself: positions in the preview do not map exactly onto a differently framed still.
      const ppe = (await this.runner.detect(bmp)).boxes;
      const violators = assess(ppe, this.required).filter((p) => !p.compliant && p.person.h >= bmp!.height * MIN_PERSON_HEIGHT)
        .sort((a, b) => b.person.w * b.person.h - a.person.w * a.person.h).slice(0, 3);
      if (!violators.length) return; // they put it on, or left the view, before the photo was taken
      const faces = (await this.runner.detect(bmp, [FACE_ID, HEAD_ID])).boxes; // cls 0 = face, 1 = head
      const W = bmp.width, H = bmp.height;
      for (const v of violators) {
        const face = faceOf(v.person, faces.filter((b) => b.cls === 0), faces.filter((b) => b.cls === 1));
        const sharp = face ? sharpness(bmp, face.x, face.y, face.w, face.h) : 0;
        const { rect, clarity } = planCrop(v.person, face, sharp, W, H);
        const c = document.createElement('canvas'); c.width = Math.round(rect.w); c.height = Math.round(rect.h);
        c.getContext('2d')!.drawImage(bmp, rect.x, rect.y, rect.w, rect.h, 0, 0, c.width, c.height);
        const photo = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.88));
        if (!photo) continue;
        await addViolation({
          createdAt: Date.now(), module: metadata.name, missing: v.missing, required: [...this.required], faceClarity: clarity,
          width: c.width, height: c.height, photo, thumb: await makeThumb(c),
        });
        c.width = c.height = 0;
        this.ctx!.notify(`PPE violation photo saved · missing ${v.missing.map((m) => LABELS[m]).join(', ')}${clarity === 'clear' ? '' : clarity === 'zoomed' ? ' · zoomed on face' : ' · face not clear'}`);
      }
      this.tracker.markCaptured();
    } catch (e) {
      this.ctx?.notify(`Could not save violation photo: ${(e as Error).message}`);
    } finally {
      bmp?.close();
      this.lastCaptureAt = Date.now();
      this.capturing = false;
    }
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
    const auto = document.createElement('label');
    auto.style.cssText = 'display:flex;align-items:center;gap:10px;padding:12px 0 4px;font-size:15px;border-top:1px solid #475569;margin-top:8px';
    const acb = document.createElement('input');
    acb.type = 'checkbox'; acb.checked = this.autoPhoto; acb.style.cssText = 'width:22px;height:22px';
    acb.onchange = () => { this.autoPhoto = acb.checked; localStorage.setItem(AUTO_KEY, acb.checked ? 'on' : 'off'); };
    auto.append(acb, 'Photo when someone is missing required PPE');
    box.append(auto);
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
