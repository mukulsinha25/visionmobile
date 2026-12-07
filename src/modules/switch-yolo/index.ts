import { modelUrl } from '../../core/models';
import type { DrawOptions, Frame, LoadProgress, ModelVariant, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { createSession, ort, type Backend } from '../../core/ort';
import { SwitchCutter } from '../anomaly/cutout';

/**
 * Switch GOOD/BAD with a YOLO11 classification model (sizes n and m), for comparing with the anomaly-based "Switch parts" card.
 * Trained by training/switch/train_switch_cls.py on the cut-out switch in gray; this module prepares the frame the same way:
 * cutout.ts (= switch_crop.py) at 320 px, resized to 224 px, gray (PIL "L" weights) as 3 channels, 0..1.
 */
const CUT = 320;
const META_FILE = 'switch-cls-meta.json';
interface Variant extends ModelVariant { file: string; short: string; }
const VARIANTS: Variant[] = [
  { id: 'n', label: 'YOLO N (fast)', short: 'YOLO11n-cls', hint: 'Smallest and fastest', sizeBytes: 6_161_080, file: 'switch-cls-n-224.onnx' },
  { id: 'm', label: 'YOLO M (larger)', short: 'YOLO11m-cls', hint: 'Larger, slower; may be more accurate', sizeBytes: 20_747_446, file: 'switch-cls-m-224.onnx' },
];
/** Frames in a row with the same verdict before it is shown. */
const STABLE = 3;
const THR_KEY = 'visionkit.switchyolo.threshold';

const metadata: ModuleMetadata = {
  id: 'switch-yolo', name: 'Switch N & M', icon: '🔘', accent: '#9333ea', maturity: 'beta',
  description: 'Try YOLO N or M on the lit switch: the whole switch is judged GOOD or BAD (no defect location). Background is ignored.',
  sizeBytes: VARIANTS[0].sizeBytes,
  variants: VARIANTS.map(({ file: _f, short: _s, ...v }) => v),
};

interface Meta { size: number; gray: boolean; classes: string[]; }
type State = 'nopart' | 'checking' | 'ok' | 'bad';
export interface SwitchYoloResult { state: State; pBad: number; threshold: number; area: { x: number; y: number; w: number; h: number } }

class SwitchYolo implements VisionModule<SwitchYoloResult> {
  metadata: ModuleMetadata;
  backend: Backend | undefined;
  variantLabel: string;
  private session!: ort.InferenceSession;
  private meta!: Meta;
  private cutter = new SwitchCutter();
  private cut = document.createElement('canvas');
  private cctx = this.cut.getContext('2d', { willReadFrequently: true })!;
  private small = document.createElement('canvas');
  private sctx = this.small.getContext('2d', { willReadFrequently: true })!;
  private input!: Float32Array;
  private threshold = Number(localStorage.getItem(THR_KEY)) || 0.5;
  private last: State = 'checking'; private run = 0;

  constructor(private variant: Variant) {
    this.variantLabel = variant.short;
    this.metadata = { ...metadata, name: `Switch ${variant.id.toUpperCase()}`, sizeBytes: variant.sizeBytes };
    this.cut.width = this.cut.height = CUT;
  }

  async load(onProgress: LoadProgress) {
    const res = await fetch(modelUrl(META_FILE));
    if (!res.ok) throw new Error('Model settings are missing (switch-cls-meta.json).');
    this.meta = await res.json();
    let buf: ArrayBuffer | null = await fetchWithProgress(modelUrl(this.variant.file), onProgress, this.variant.sizeBytes);
    const { session, backend } = await createSession(buf);
    buf = null;
    this.session = session; this.backend = backend;
    const S = this.meta.size;
    this.small.width = this.small.height = S;
    this.input = new Float32Array(3 * S * S);
  }

  async infer(frame: Frame): Promise<SwitchYoloResult> {
    const w = frame.videoWidth, h = frame.videoHeight;
    const c = this.cutter.cut(frame, w, h, this.cctx, CUT);
    if (!c) {
      const side = Math.min(w, h);
      this.last = 'nopart'; this.run = 0;
      return { state: 'nopart', pBad: 0, threshold: this.threshold, area: { x: (w - side) / 2, y: (h - side) / 2, w: side, h: side } };
    }
    const S = this.meta.size;
    this.sctx.imageSmoothingQuality = 'high';
    this.sctx.drawImage(this.cut, 0, 0, CUT, CUT, 0, 0, S, S);
    const d = this.sctx.getImageData(0, 0, S, S).data, plane = S * S, t = this.input;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      // PIL convert('L'): L = (299 R + 587 G + 114 B) / 1000, rounded down; repeated in all 3 channels
      const v = this.meta.gray ? Math.floor((d[p] * 299 + d[p + 1] * 587 + d[p + 2] * 114) / 1000) / 255 : -1;
      t[i] = v >= 0 ? v : d[p] / 255; t[plane + i] = v >= 0 ? v : d[p + 1] / 255; t[2 * plane + i] = v >= 0 ? v : d[p + 2] / 255;
    }
    const tensor = new ort.Tensor('float32', t, [1, 3, S, S]);
    const out = await this.session.run({ [this.session.inputNames[0]]: tensor });
    const o = out[this.session.outputNames[0]];
    const probs = Array.from(o.data as Float32Array);
    tensor.dispose(); o.dispose();
    const pBad = probs[this.meta.classes.indexOf('bad')];
    const v: State = pBad >= this.threshold ? 'bad' : 'ok';
    this.run = v === this.last ? this.run + 1 : 1; this.last = v;
    return { state: this.run >= STABLE ? v : 'checking', pBad, threshold: this.threshold, area: { x: c.x, y: c.y, w: c.side, h: c.side } };
  }

  settingsPanel(): HTMLElement {
    const box = document.createElement('div');
    const title = document.createElement('div'); title.textContent = this.metadata.name; title.style.fontWeight = '700';
    const label = document.createElement('label'); label.style.cssText = 'display:block;padding:8px 0;font-size:15px';
    const val = document.createElement('span');
    const show = () => { val.textContent = ` ${Math.round(this.threshold * 100)}%`; };
    const slider = document.createElement('input');
    slider.type = 'range'; slider.min = '0.2'; slider.max = '0.9'; slider.step = '0.05'; slider.value = String(this.threshold);
    slider.style.cssText = 'width:100%;margin-top:6px';
    slider.oninput = () => { this.threshold = Number(slider.value); localStorage.setItem(THR_KEY, slider.value); show(); };
    label.append('Call it BAD when the model is at least', val, ' sure', slider);
    const hint = document.createElement('div'); hint.style.cssText = 'font-size:13px;opacity:.8';
    hint.textContent = 'Lower = flags more (more false alarms). Higher = flags less (may miss defects).';
    show(); box.append(title, label, hint);
    return box;
  }

  draw(ctx: CanvasRenderingContext2D, r: SwitchYoloResult, { mirror }: DrawOptions) {
    const W = ctx.canvas.width;
    const flipX = (x: number, w: number) => (mirror ? W - x - w : x);
    const color = r.state === 'bad' ? '#ef4444' : r.state === 'ok' ? '#22c55e' : '#94a3b8';
    ctx.lineWidth = Math.max(2, W / 400); ctx.strokeStyle = color; ctx.setLineDash([W / 60, W / 90]);
    ctx.strokeRect(flipX(r.area.x, r.area.w), r.area.y, r.area.w, r.area.h); ctx.setLineDash([]);
    const pct = `${Math.round(r.pBad * 100)}% bad`;
    const text = { nopart: 'No lit switch in view', checking: `Checking… ${pct}`, ok: `GOOD · ${pct}`, bad: `BAD · ${pct}` }[r.state];
    const fs = Math.max(14, Math.round(W / 22));
    ctx.font = `800 ${fs}px system-ui, sans-serif`; ctx.textBaseline = 'top';
    const tw = ctx.measureText(text).width + 20;
    // At the top of the switch area (the Reject part button sits at the bottom of the screen), below the FPS readout.
    const x = Math.min(Math.max(4, flipX(r.area.x + r.area.w / 2 - tw / 2, tw)), W - tw - 4);
    const y = Math.max(ctx.canvas.height * 0.12, r.area.y + 8);
    ctx.fillStyle = color; ctx.fillRect(x, y, tw, fs + 14);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + 10, y + 7);
  }

  dispose() { void this.session?.release(); }
}

export const switchYoloEntry: ModuleEntry = {
  metadata,
  create: async (variantId) => new SwitchYolo(VARIANTS.find((v) => v.id === variantId) ?? VARIANTS[0]),
};
