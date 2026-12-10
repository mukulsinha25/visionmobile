import { modelUrl } from '../../core/models';
import type { DrawOptions, Frame, LoadProgress, ModuleContext, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { createSession, ort, type Backend } from '../../core/ort';
import { makeThumb } from '../../core/imaging';
import { addFlag } from '../../core/switchFlags';
/**
 * Good-only anomaly detection (PatchCore style). One model per part type, built by training/switch/build_*.py from photos of
 * good parts. The ONNX file holds the feature extractor and the memory bank of good patches and outputs a map of how far each
 * patch is from the nearest good patch. A part is bad when the worst cells of that map are above the threshold.
 */
export interface AnomalyConfig {
  id: string; name: string; icon: string; accent: string; description: string;
  modelFile: string; metaFile: string; modelBytes: number;
  /** 'crop': the middle square of the frame. 'letterbox': the whole frame, padded with black (must match training). */
  fit: 'crop' | 'letterbox';
  /** True when the part glows (switch): a frame without the glow means no part is in view. */
  needsGlow: boolean;
  /** Mean gray change between frames: below `still` the part is held still, above `move` something was moved. Looser for hand-held use. */
  still: number; move: number;
}
interface Meta { size: number; grid: number; threshold: number; topk?: number; }
/** The part must look bad on this many still frames in a row before it is flagged. */
const BAD_FRAMES = 3;
/** Share of bright purple pixels a good switch shows is about 8.5-11%; below this no part is in the fixture. */
const MIN_GLOW = 0.04;
const COOLDOWN_MS = 3000;
type State = 'nopart' | 'moving' | 'ok' | 'bad' | 'flagged';
export interface AnomalyResult {
  state: State; score: number; threshold: number;
  /** Anomaly map (grid x grid). Model pixel m is frame pixel (fx0 + m * k); a cell is 8 model pixels wide. */
  map: Float32Array; grid: number; fx0: number; fy0: number; k: number;
  /** Area of the frame the model looks at. */
  area: { x: number; y: number; w: number; h: number };
}
/** Bounding box (in grid cells) of the cells above the threshold, or null. */
function hotBox(map: Float32Array, grid: number, thr: number) {
  let x0 = grid, y0 = grid, x1 = -1, y1 = -1;
  for (let i = 0; i < map.length; i++) if (map[i] > thr) {
    const x = i % grid, y = (i / grid) | 0;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  return x1 < 0 ? null : { x0, y0, x1: x1 + 1, y1: y1 + 1 };
}
/** Score = mean of the `topk` highest cells (1 = the single worst cell). Must match how the threshold was chosen in training. */
function scoreOf(map: Float32Array, topk: number): number {
  if (topk <= 1) { let m = 0; for (let i = 0; i < map.length; i++) if (map[i] > m) m = map[i]; return m; }
  const s = Array.from(map).sort((a, b) => b - a);
  let sum = 0; for (let i = 0; i < topk; i++) sum += s[i];
  return sum / topk;
}
class AnomalyModule implements VisionModule<AnomalyResult> {
  metadata: ModuleMetadata;
  backend: Backend | undefined;
  variantLabel = 'Anomaly · ResNet18';
  private session!: ort.InferenceSession;
  private meta!: Meta;
  private canvas = document.createElement('canvas');
  private cctx = this.canvas.getContext('2d', { willReadFrequently: true })!;
  private small = document.createElement('canvas');
  private sctx = this.small.getContext('2d', { willReadFrequently: true })!;
  private input!: Float32Array;
  private prevGray: Float32Array | null = null;
  private stillRun = 0; private badRun = 0; private movingRun = 0;
  private armed = true;
  private capturing = false;
  private flaggedAt = 0;
  private sensKey: string; private autoKey: string;
  private sensitivity: number;
  private autoPhoto: boolean;
  private ctx: ModuleContext | null = null;
  get modelFile() { return this.cfg.modelFile; }
  constructor(private cfg: AnomalyConfig) {
    this.metadata = { id: cfg.id, name: cfg.name, icon: cfg.icon, description: cfg.description, maturity: 'beta', sizeBytes: cfg.modelBytes, accent: cfg.accent, autoReject: true };
    this.sensKey = `visionkit.${cfg.id}.sensitivity`; this.autoKey = `visionkit.${cfg.id}.autoPhoto`;
    this.sensitivity = Number(localStorage.getItem(this.sensKey)) || 1;
    this.autoPhoto = localStorage.getItem(this.autoKey) !== 'off';
  }
  attach(ctx: ModuleContext) { this.ctx = ctx; }
  async load(onProgress: LoadProgress) {
    const res = await fetch(modelUrl(this.cfg.metaFile));
    if (!res.ok) throw new Error(`Model settings are missing (${this.cfg.metaFile}).`);
    this.meta = await res.json();
    let buf: ArrayBuffer | null = await fetchWithProgress(modelUrl(this.cfg.modelFile), onProgress, this.cfg.modelBytes);
    const { session, backend } = await createSession(buf);
    buf = null;
    this.session = session; this.backend = backend;
    const S = this.meta.size;
    this.canvas.width = this.canvas.height = S;
    this.small.width = this.small.height = 32;
    this.input = new Float32Array(3 * S * S);
  }
  private get threshold() { return this.meta.threshold * this.sensitivity; }
  /** Share of glowing purple pixels and a gray thumbnail, both from a 32x32 copy of the model's input. */
  private glowAndGray(): { glow: number; gray: Float32Array } {
    this.sctx.drawImage(this.canvas, 0, 0, 32, 32);
    const d = this.sctx.getImageData(0, 0, 32, 32).data;
    const gray = new Float32Array(1024);
    let glow = 0;
    for (let i = 0; i < 1024; i++) {
      const r = d[i * 4], g = d[i * 4 + 1], b = d[i * 4 + 2];
      gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      if (b >= r * 0.9 && b > g * 1.6 && mx > 115 && (mx - mn) / (mx + 1e-6) > 0.4) glow++;
    }
    return { glow: glow / 1024, gray };
  }
  async infer(frame: Frame): Promise<AnomalyResult> {
    const S = this.meta.size, grid = this.meta.grid;
    const w = frame.videoWidth, h = frame.videoHeight;
    let fx0: number, fy0: number, k: number;
    let area: AnomalyResult['area'];
    if (this.cfg.fit === 'crop') {
      const side = Math.min(w, h);
      fx0 = (w - side) / 2; fy0 = (h - side) / 2; k = side / S;
      area = { x: fx0, y: fy0, w: side, h: side };
      this.cctx.drawImage(frame, fx0, fy0, side, side, 0, 0, S, S);
    } else {
      const s = Math.min(S / w, S / h), nw = w * s, nh = h * s, padX = (S - nw) / 2, padY = (S - nh) / 2;
      this.cctx.fillStyle = '#000'; this.cctx.fillRect(0, 0, S, S);
      this.cctx.drawImage(frame, padX, padY, nw, nh);
      fx0 = -padX / s; fy0 = -padY / s; k = 1 / s;
      area = { x: 0, y: 0, w, h };
    }
    const px = this.cctx.getImageData(0, 0, S, S).data;
    const plane = S * S, t = this.input;
    for (let i = 0, p = 0; i < plane; i++, p += 4) {
      t[i] = px[p] / 255; t[plane + i] = px[p + 1] / 255; t[2 * plane + i] = px[p + 2] / 255;
    }
    const { glow, gray } = this.glowAndGray();
    let motion = 0;
    if (this.prevGray) { for (let i = 0; i < 1024; i++) motion += Math.abs(gray[i] - this.prevGray[i]); motion /= 1024; }
    this.prevGray = gray;
    const empty = this.cfg.needsGlow && glow < MIN_GLOW;
    // Something was moved (a part put in or taken out): the next bad part gets flagged again.
    this.movingRun = motion > this.cfg.move ? this.movingRun + 1 : 0;
    if (empty || this.movingRun >= 2) this.armed = true;
    this.stillRun = motion < this.cfg.still ? this.stillRun + 1 : 0;
    const zero = new Float32Array(grid * grid);
    const out = (state: State, score = 0, map = zero): AnomalyResult => ({ state, score, threshold: this.threshold, map, grid, fx0, fy0, k, area });
    if (empty) { this.badRun = 0; return out('nopart'); }
    if (this.stillRun < 2) { this.badRun = 0; return out('moving'); } // wait until the part is held still
    const tensor = new ort.Tensor('float32', t, [1, 3, S, S]);
    const res = await this.session.run({ [this.session.inputNames[0]]: tensor });
    const o = res[this.session.outputNames[0]];
    const map = (o.data as Float32Array).slice();
    tensor.dispose(); o.dispose();
    const score = scoreOf(map, this.meta.topk ?? 1);
    const bad = score > this.threshold;
    this.badRun = bad ? this.badRun + 1 : 0;
    if (this.badRun >= BAD_FRAMES && this.autoPhoto && this.armed && !this.capturing && Date.now() - this.flaggedAt > COOLDOWN_MS) {
      this.armed = false;
      void this.flag(frame, score, map, grid, fx0, fy0, k);
    }
    // 'flagged' = this bad part has already been photographed; it is not photographed again until a part is moved or removed.
    return out(bad ? (this.badRun >= BAD_FRAMES && !this.armed ? 'flagged' : 'bad') : 'ok', score, map);
  }
  /** Saves one high-resolution photo with the differing area outlined, plus the same photo without drawing. */
  private async flag(preview: HTMLVideoElement, score: number, map: Float32Array, grid: number, fx0: number, fy0: number, k: number) {
    this.capturing = true;
    let bmp: ImageBitmap | null = null;
    try {
      const still = this.ctx ? await this.ctx.takeStill() : null;
      bmp = await createImageBitmap(still ?? preview);
      const scale = Math.min(1, 2200 / Math.max(bmp.width, bmp.height));
      const W = Math.round(bmp.width * scale), H = Math.round(bmp.height * scale);
      const clean = document.createElement('canvas'); clean.width = W; clean.height = H;
      clean.getContext('2d')!.drawImage(bmp, 0, 0, W, H);
      const marked = document.createElement('canvas'); marked.width = W; marked.height = H;
      const g = marked.getContext('2d')!;
      g.drawImage(clean, 0, 0);
      const box = hotBox(map, grid, this.threshold);
      // The outline is computed on the preview; it only fits the photo when the photo has the same shape as the preview.
      const sameShape = Math.abs(bmp.width / bmp.height - preview.videoWidth / preview.videoHeight) < 0.02;
      if (box && sameShape) {
        const r = W / preview.videoWidth, c = 8 * k;
        g.strokeStyle = '#ef4444'; g.lineWidth = Math.max(4, W / 300);
        g.strokeRect((fx0 + box.x0 * c) * r, (fy0 + box.y0 * c) * r, (box.x1 - box.x0) * c * r, (box.y1 - box.y0) * c * r);
      }
      const toBlob = (c: HTMLCanvasElement) => new Promise<Blob | null>((res) => c.toBlob(res, 'image/jpeg', 0.88));
      const [photo, plain] = await Promise.all([toBlob(marked), toBlob(clean)]);
      if (!photo || !plain) return;
      await addFlag({ createdAt: Date.now(), module: this.cfg.name, score, threshold: this.threshold, width: W, height: H, photo, clean: plain, thumb: await makeThumb(marked) });
      clean.width = clean.height = marked.width = marked.height = 0;
      this.ctx?.notify(`Bad part flagged and photo saved · score ${score.toFixed(2)} (limit ${this.threshold.toFixed(2)})`);
    } catch (e) {
      this.ctx?.notify(`Could not save flagged photo: ${(e as Error).message}`);
    } finally {
      bmp?.close();
      this.flaggedAt = Date.now();
      this.capturing = false;
    }
  }
  settingsPanel(): HTMLElement {
    const box = document.createElement('div');
    const title = document.createElement('div');
    title.textContent = this.cfg.name; title.style.fontWeight = '700';
    const label = document.createElement('label');
    label.style.cssText = 'display:block;padding:8px 0;font-size:15px';
    const val = document.createElement('span');
    const showVal = () => { val.textContent = ` ${this.threshold.toFixed(2)} (default ${this.meta.threshold.toFixed(2)})`; };
    const slider = document.createElement('input');
    slider.type = 'range'; slider.min = '0.7'; slider.max = '1.5'; slider.step = '0.05'; slider.value = String(this.sensitivity);
    slider.style.cssText = 'width:100%;margin-top:6px';
    slider.oninput = () => { this.sensitivity = Number(slider.value); localStorage.setItem(this.sensKey, slider.value); showVal(); };
    label.append('Flag a part when its score is above', val, slider);
    const hint = document.createElement('div');
    hint.style.cssText = 'font-size:13px;opacity:.8';
    hint.textContent = 'Lower = flags more (more false alarms). Higher = flags less (may miss small defects).';
    showVal();
    const auto = document.createElement('label');
    auto.style.cssText = 'display:flex;align-items:center;gap:10px;padding:12px 0 4px;font-size:15px;border-top:1px solid #475569;margin-top:8px';
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = this.autoPhoto; cb.style.cssText = 'width:22px;height:22px';
    cb.onchange = () => { this.autoPhoto = cb.checked; localStorage.setItem(this.autoKey, cb.checked ? 'on' : 'off'); };
    auto.append(cb, 'Take a photo when a bad part is found');
    box.append(title, label, hint, auto);
    return box;
  }
  draw(ctx: CanvasRenderingContext2D, r: AnomalyResult, { mirror }: DrawOptions) {
    const W = ctx.canvas.width;
    const flipX = (x: number, w: number) => (mirror ? W - x - w : x);
    const color = r.state === 'bad' || r.state === 'flagged' ? '#ef4444' : r.state === 'ok' ? '#22c55e' : '#94a3b8';
    // Guide square (switch) or frame edge (light): the area the model looks at.
    ctx.lineWidth = Math.max(2, W / 400);
    ctx.strokeStyle = color; ctx.setLineDash([W / 60, W / 90]);
    ctx.strokeRect(flipX(r.area.x, r.area.w), r.area.y, r.area.w, r.area.h);
    ctx.setLineDash([]);
    if (r.state === 'bad' || r.state === 'flagged') {
      const c = 8 * r.k;
      ctx.fillStyle = 'rgba(239,68,68,0.28)';
      for (let i = 0; i < r.map.length; i++) if (r.map[i] > r.threshold) {
        ctx.fillRect(flipX(r.fx0 + (i % r.grid) * c, c), r.fy0 + ((i / r.grid) | 0) * c, c, c);
      }
      const b = hotBox(r.map, r.grid, r.threshold);
      if (b) { ctx.lineWidth = Math.max(3, W / 240); ctx.strokeRect(flipX(r.fx0 + b.x0 * c, (b.x1 - b.x0) * c), r.fy0 + b.y0 * c, (b.x1 - b.x0) * c, (b.y1 - b.y0) * c); }
    }
    const text = {
      nopart: 'No part in view', moving: 'Hold the part still', ok: `GOOD · ${r.score.toFixed(2)}`,
      bad: `BAD · ${r.score.toFixed(2)}`, flagged: `BAD · flagged · ${r.score.toFixed(2)}`,
    }[r.state];
    const fs = Math.max(14, Math.round(W / 22));
    ctx.font = `800 ${fs}px system-ui, sans-serif`; ctx.textBaseline = 'top';
    const tw = ctx.measureText(text).width + 20;
    const x = flipX(r.area.x + r.area.w / 2 - tw / 2, tw), y = r.area.y + r.area.h - fs - 22;
    ctx.fillStyle = color; ctx.fillRect(x, y, tw, fs + 14);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + 10, y + 7);
  }
  dispose() { void this.session?.release(); }
}
export function anomalyEntry(cfg: AnomalyConfig): ModuleEntry {
  const metadata: ModuleMetadata = { id: cfg.id, name: cfg.name, icon: cfg.icon, description: cfg.description, maturity: 'beta', sizeBytes: cfg.modelBytes, accent: cfg.accent, autoReject: true };
  return { metadata, create: async () => new AnomalyModule(cfg) };
}
