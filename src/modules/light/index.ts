import { modelUrl } from '../../core/models';
import type { DrawOptions, Frame, LoadProgress, ModelVariant, ModuleContext, ModuleEntry, ModuleMetadata, VisionModule } from '../../core/module';
import { fetchWithProgress } from '../../core/download';
import { YoloRunner, type Box } from '../../core/yolo';
import { makeThumb } from '../../core/imaging';
import { addFlag } from '../../core/switchFlags';
import { fitLayout, type Spot } from './layout';
import { lampArea, nearlyWhole, remember, remembered, tiles, type Rect } from './roi';
/**
 * Tail lamp check: a YOLO11n detector finds the oval washer, round washer, grey caps and white pins on the back of the lamp.
 * The lamp is GOOD when each is found at its own place (1 oval washer, 1 round washer, 4 grey caps, 2 white pins),
 * otherwise BAD and photographed. A round washer in the oval washer's place (or the other way round) is BAD.
 * Model: training/light/train_light.py.
 */
const INPUT = 640;
/** Same parts and rules, two model sizes (training/light/train_light.py, SIZE=n or m). The 'Light' card uses n. */
interface Variant extends ModelVariant { file: string; short: string; }
const VARIANTS: Variant[] = [
  { id: 'n', label: 'YOLO N (fast)', short: 'YOLO11n parts', hint: 'The current Light model', sizeBytes: 10_666_440, file: `light-parts-${INPUT}.onnx` },
  { id: 'm', label: 'YOLO M (larger)', short: 'YOLO11m parts', hint: 'Larger model, slower; may find small parts better', sizeBytes: 40_234_824, file: `light-parts-${INPUT}-m-fp16.onnx` },
];
const MODEL_BYTES = VARIANTS[0].sizeBytes;
const PARTS = [
  { id: 'gasket_oval', one: 'oval washer', many: 'oval washers', need: 1, color: '#fb923c' },
  { id: 'gasket_round', one: 'round washer', many: 'round washers', need: 1, color: '#4ade80' },
  { id: 'grey_cap', one: 'grey cap', many: 'grey caps', need: 4, color: '#22d3ee' },
  { id: 'white_pin', one: 'white pin', many: 'white pins', need: 2, color: '#e879f9' },
] as const;
const CONF_KEY = 'visionkit.light.conf';
const AUTO_KEY = 'visionkit.light.autoPhoto';
/** Detections needed before the frame counts as "a lamp is in view". */
const MIN_PARTS_IN_VIEW = 4;
/** Score for pass 1 (finding where the lamp is on the whole frame): lower than the counting score, small parts score low. */
const LOCATE_CONF = 0.15;
/** Frames in a row without the lamp in the followed area before searching the whole frame again. */
const LOST_FRAMES = 2;
/** How often the lamp area is saved for the next start (ms). */
const REMEMBER_MS = 2000;
/** Camera preview asked for: 1080p, so a lamp seen from a stand (about 5 ft) still has enough pixels once cut out. */
const PREVIEW = { width: 1920, height: 1080 };
/** Frames in a row with the same verdict before it is shown as final / a photo is taken. */
const STABLE_FRAMES = 4;
const COOLDOWN_MS = 3000;
/** Frames in a row with no lamp before the next bad lamp is photographed again. */
const REARM_EMPTY_FRAMES = 3;
const metadata: ModuleMetadata = {
  id: 'light',
  name: 'Light',
  icon: '💡',
  description: 'Checks the back of a tail lamp for its oval washer, round washer, 4 grey caps and 2 white pins, each at its place. A lamp with a part missing or swapped is flagged and photographed.',
  maturity: 'beta',
  sizeBytes: MODEL_BYTES,
  accent: '#d97706',
  autoReject: true,
  previewSize: PREVIEW,
};
type State = 'nolamp' | 'checking' | 'ok' | 'bad' | 'flagged';
export interface LightResult {
  state: State; boxes: Box[]; counts: number[]; missing: string;
  /** Places where a part should be but none was found (from the fitted lamp layout), and the lamp size in pixels. */
  holes: Spot[]; scale: number;
  /** Frame area the parts were looked for in (null: the whole frame). */
  area?: Rect | null;
}
/**
 * What is missing and where. With a fitted layout, every layout spot without a part is missing (this also catches a
 * missing part hidden by a false detection elsewhere). Without one (too few parts found), fall back to counting.
 */
export function assess(boxes: Box[]): { counts: number[]; missing: string; holes: Spot[]; scale: number } {
  const counts = countParts(boxes);
  const fit = fitLayout(boxes.map((b) => ({ cls: b.cls, x: b.x + b.w / 2, y: b.y + b.h / 2 })));
  if (!fit) return { counts, missing: missingText(counts), holes: [], scale: 0 };
  const holes = fit.spots.filter((s) => !s.found);
  const short = PARTS.map(() => 0);
  for (const h of holes) short[h.cls]++;
  const placed = PARTS.map((p, k) => p.need - short[k]); // parts found at their places; extra detections elsewhere do not count
  // A washer of the other kind sitting in an empty washer place: say so instead of only "missing".
  const swaps: string[] = [];
  for (const h of holes) {
    if (h.cls !== OVAL && h.cls !== ROUND) continue;
    const other = h.cls === OVAL ? ROUND : OVAL;
    const near = boxes.some((b) => b.cls === other && Math.hypot(b.x + b.w / 2 - h.x, b.y + b.h / 2 - h.y) < SWAP_RADIUS * fit.scale);
    if (near) { h.wrong = PARTS[other].one; swaps.push(`${PARTS[h.cls].one} (${PARTS[other].one} in its place)`); }
  }
  // Text follows "missing ...": swapped places first, then the rest by count.
  const rest = [...placed];
  for (const h of holes) if (h.wrong) rest[h.cls]++;
  const missing = [...swaps, missingText(rest)].filter(Boolean).join(', ');
  return { counts: placed, missing, holes, scale: fit.scale };
}
const OVAL = 0, ROUND = 1;
/** How close (layout units, lamp radius = 1) a washer must be to an empty washer place to count as put there. */
const SWAP_RADIUS = 0.45;
/** Red ring and label at each missing part. */
function drawHoles(g: CanvasRenderingContext2D, holes: Spot[], scale: number, flipX: (x: number) => number, W: number) {
  const r = Math.max(14, scale * 0.13), fs = Math.max(13, Math.round(W / 45));
  g.lineWidth = Math.max(4, W / 160); g.strokeStyle = '#ef4444';
  g.font = `800 ${fs}px system-ui, sans-serif`; g.textBaseline = 'middle';
  for (const h of holes) {
    const x = flipX(h.x);
    g.beginPath(); g.arc(x, h.y, r, 0, Math.PI * 2); g.stroke();
    const t = h.wrong ? `${h.wrong} here: needs ${PARTS[h.cls].one}` : `missing ${PARTS[h.cls].one}`, tw = g.measureText(t).width + 12;
    const tx = Math.min(Math.max(4, x - tw / 2), W - tw - 4), ty = h.y + r + fs * 0.9;
    g.fillStyle = '#ef4444'; g.fillRect(tx, ty - fs * 0.7, tw, fs * 1.4);
    g.fillStyle = '#fff'; g.fillText(t, tx + 6, ty);
  }
}
/** Overlap of two boxes as a share of the smaller one. */
function overlapSmall(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return (ix * iy) / (Math.min(a.w * a.h, b.w * b.h) + 1e-9);
}
/**
 * NMS (IoU 0.5) can keep two boxes on one part when they are shifted; a duplicate would hide a missing part.
 * Two boxes of the same part type that share more than half of the smaller box count as one (the stronger is kept).
 */
export function dedupe(boxes: Box[]): Box[] {
  const out: Box[] = [];
  for (const b of [...boxes].sort((p, q) => q.score - p.score)) {
    if (out.every((k) => k.cls !== b.cls || overlapSmall(k, b) <= 0.5)) out.push(b);
  }
  return out;
}
export function countParts(boxes: Box[]): number[] {
  const c = PARTS.map(() => 0);
  for (const b of boxes) c[b.cls]++;
  return c;
}
/** "1 grey cap, 2 washers", or '' when nothing is missing. */
export function missingText(counts: number[]): string {
  return PARTS.map((p, k) => {
    const n = p.need - counts[k];
    return n > 0 ? `${n} ${n === 1 ? p.one : p.many}` : '';
  }).filter(Boolean).join(', ');
}
class Light implements VisionModule<LightResult> {
  metadata: ModuleMetadata;
  backend: string | undefined;
  variantLabel: string;
  modelFile: string;
  constructor(private variant: Variant, cardName = metadata.name) {
    this.variantLabel = variant.short;
    this.modelFile = variant.file;
    this.metadata = { ...metadata, name: cardName, sizeBytes: variant.sizeBytes };
  }
  private conf = Number(localStorage.getItem(CONF_KEY)) || 0.3;
  private runner = new YoloRunner(INPUT, 'letterbox', 0.1, 0.5);
  private ctx: ModuleContext | null = null;
  private autoPhoto = localStorage.getItem(AUTO_KEY) !== 'off';
  private lastVerdict: 'ok' | 'bad' | null = null;
  private run = 0;
  private emptyRun = 0;
  private armed = true;
  private capturing = false;
  private flaggedAt = 0;
  attach(ctx: ModuleContext) { this.ctx = ctx; }
  async load(onProgress: LoadProgress) {
    let buf: ArrayBuffer | null = await fetchWithProgress(modelUrl(this.variant.file), onProgress, this.variant.sizeBytes);
    await this.runner.init(buf);
    buf = null;
    this.backend = this.runner.backend;
  }
  /** Area followed from frame to frame, frames without the lamp in it, and the remembered area's turn. */
  private follow: Rect | null = null;
  private lost = 0;
  private tryRemembered = false;
  private rememberedAt = 0;
  private tile = 0;
  /**
   * Parts on the lamp, in frame pixels. With a known area (followed or remembered) the model runs on that area only.
   * Otherwise pass 1 runs on the whole frame to find the lamp, and pass 2 on the lamp area cut from the full-size frame.
   * If pass 1 cannot place the lamp (too small), tiles of the frame are searched: `allTiles` for a still photo, else one
   * tile per frame in turn, so the live view stays fast while no lamp is in view.
   */
  private async findParts(src: HTMLVideoElement | ImageBitmap, W: number, H: number, hint: Rect | null, allTiles = false): Promise<{ boxes: Box[]; area: Rect | null }> {
    const keep = (b: Box[], conf: number) => dedupe(b.filter((x) => x.score >= conf));
    if (hint) {
      const b = keep((await this.runner.detect(src, undefined, hint)).boxes, this.conf);
      if (b.length >= MIN_PARTS_IN_VIEW) return { boxes: b, area: hint };
    }
    const raw = (await this.runner.detect(src)).boxes;
    const whole = keep(raw, this.conf);
    let a = lampArea(keep(raw, LOCATE_CONF), W, H);
    if (!a && whole.length < MIN_PARTS_IN_VIEW) {
      const all = tiles(W, H);
      const look = allTiles ? all : [all[this.tile++ % all.length]];
      let best: Box[] = [];
      for (const t of look) {
        const found = keep((await this.runner.detect(src, undefined, t)).boxes, LOCATE_CONF);
        if (found.length > best.length) best = found;
      }
      a = lampArea(best, W, H);
    }
    if (!a || nearlyWhole(a, W, H)) return { boxes: whole, area: null };
    const b = keep((await this.runner.detect(src, undefined, a)).boxes, this.conf);
    return b.length >= whole.length ? { boxes: b, area: a } : { boxes: whole, area: null };
  }
  async infer(frame: Frame): Promise<LightResult> {
    const W = frame.videoWidth, H = frame.videoHeight;
    if (this.follow && (this.follow.x + this.follow.w > W || this.follow.y + this.follow.h > H)) this.follow = null; // frame turned
    const hint = this.follow ?? (this.tryRemembered ? remembered(W, H) : null);
    const { boxes, area } = await this.findParts(frame, W, H, hint);
    // Follow the lamp: next frame's area from this frame's parts.
    const next = boxes.length >= MIN_PARTS_IN_VIEW ? lampArea(boxes, W, H) : null;
    if (next && !nearlyWhole(next, W, H)) {
      this.follow = next; this.lost = 0;
      if (Date.now() - this.rememberedAt > REMEMBER_MS) { remember(next, W, H); this.rememberedAt = Date.now(); }
    } else if (next) { this.follow = null; this.lost = 0; }
    else if (this.follow && ++this.lost >= LOST_FRAMES) this.follow = null;
    if (!this.follow) this.tryRemembered = !this.tryRemembered;   // searching: whole frame and the remembered place in turn
    if (boxes.length < MIN_PARTS_IN_VIEW) {
      this.lastVerdict = null; this.run = 0;
      if (++this.emptyRun >= REARM_EMPTY_FRAMES) this.armed = true; // lamp taken away: the next bad lamp gets its own photo
      return { state: 'nolamp', boxes, counts: countParts(boxes), missing: '', holes: [], scale: 0, area };
    }
    const { counts, missing, holes, scale } = assess(boxes);
    this.emptyRun = 0;
    const verdict = missing ? 'bad' : 'ok';
    this.run = verdict === this.lastVerdict ? this.run + 1 : 1;
    this.lastVerdict = verdict;
    if (this.run < STABLE_FRAMES) return { state: 'checking', boxes, counts, missing, holes, scale, area };
    if (verdict === 'ok') return { state: 'ok', boxes, counts, missing, holes, scale, area };
    if (this.armed && this.autoPhoto && !this.capturing && Date.now() - this.flaggedAt > COOLDOWN_MS) {
      this.armed = false;
      void this.flag(frame, missing);
    }
    return { state: this.armed ? 'bad' : 'flagged', boxes, counts, missing, holes, scale, area };
  }
  /** One high-resolution photo with the parts found marked, the same photo without drawing, and what was missing. */
  private async flag(preview: HTMLVideoElement, missingLive: string) {
    this.capturing = true;
    let bmp: ImageBitmap | null = null;
    try {
      const still = this.ctx ? await this.ctx.takeStill() : null;
      bmp = await createImageBitmap(still ?? preview);
      // Check the photo itself: it is sharper than the preview, and the boxes must fit the photo.
      const found = (await this.findParts(bmp, bmp.width, bmp.height, null, true)).boxes;
      const a = found.length >= MIN_PARTS_IN_VIEW ? assess(found) : null;
      const missing = a ? a.missing : missingLive;
      if (!missing) { this.ctx?.notify('Looked again in the photo: all parts found, not flagged'); return; }
      const scale = Math.min(1, 2200 / Math.max(bmp.width, bmp.height));
      const W = Math.round(bmp.width * scale), H = Math.round(bmp.height * scale);
      const clean = document.createElement('canvas'); clean.width = W; clean.height = H;
      clean.getContext('2d')!.drawImage(bmp, 0, 0, W, H);
      const marked = document.createElement('canvas'); marked.width = W; marked.height = H;
      const g = marked.getContext('2d')!;
      g.drawImage(clean, 0, 0);
      g.lineWidth = Math.max(3, W / 350);
      for (const b of found) { g.strokeStyle = PARTS[b.cls].color; g.strokeRect(b.x * scale, b.y * scale, b.w * scale, b.h * scale); }
      if (a) drawHoles(g, a.holes.map((h) => ({ ...h, x: h.x * scale, y: h.y * scale })), a.scale * scale, (x) => x, W);
      const fs = Math.max(18, Math.round(W / 30));
      g.font = `800 ${fs}px system-ui, sans-serif`; g.textBaseline = 'top';
      const text = `BAD · missing ${missing}`;
      g.fillStyle = '#ef4444'; g.fillRect(0, 0, g.measureText(text).width + 20, fs + 16);
      g.fillStyle = '#fff'; g.fillText(text, 10, 8);
      const toBlob = (c: HTMLCanvasElement) => new Promise<Blob | null>((res) => c.toBlob(res, 'image/jpeg', 0.88));
      const [photo, plain] = await Promise.all([toBlob(marked), toBlob(clean)]);
      if (!photo || !plain) return;
      await addFlag({ createdAt: Date.now(), module: metadata.name, reason: missing, width: W, height: H, photo, clean: plain, thumb: await makeThumb(marked) });
      clean.width = clean.height = marked.width = marked.height = 0;
      this.ctx?.notify(`Bad lamp flagged and photo saved · missing ${missing}`);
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
    title.textContent = 'Light'; title.style.fontWeight = '700';
    const label = document.createElement('label');
    label.style.cssText = 'display:block;padding:8px 0;font-size:15px';
    const val = document.createElement('span');
    const showVal = () => { val.textContent = ` ${this.conf.toFixed(2)} (default 0.30)`; };
    const slider = document.createElement('input');
    slider.type = 'range'; slider.min = '0.1'; slider.max = '0.6'; slider.step = '0.05'; slider.value = String(this.conf);
    slider.style.cssText = 'width:100%;margin-top:6px';
    slider.oninput = () => { this.conf = Number(slider.value); localStorage.setItem(CONF_KEY, slider.value); showVal(); };
    label.append('Count a part when the detector is at least this sure:', val, slider);
    const hint = document.createElement('div');
    hint.style.cssText = 'font-size:13px;opacity:.8';
    hint.textContent = 'Higher = more lamps flagged (parts must be clearer to count). Lower = fewer flagged (may miss a missing part).';
    showVal();
    const auto = document.createElement('label');
    auto.style.cssText = 'display:flex;align-items:center;gap:10px;padding:12px 0 4px;font-size:15px;border-top:1px solid #475569;margin-top:8px';
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = this.autoPhoto; cb.style.cssText = 'width:22px;height:22px';
    cb.onchange = () => { this.autoPhoto = cb.checked; localStorage.setItem(AUTO_KEY, cb.checked ? 'on' : 'off'); };
    auto.append(cb, 'Take a photo when a lamp has a part missing');
    box.append(title, label, hint, auto);
    return box;
  }
  draw(ctx: CanvasRenderingContext2D, r: LightResult, { mirror }: DrawOptions) {
    const W = ctx.canvas.width, H = ctx.canvas.height;
    const flipX = (x: number, w: number) => (mirror ? W - x - w : x);
    ctx.lineWidth = Math.max(2, W / 400);
    for (const b of r.boxes) { ctx.strokeStyle = PARTS[b.cls].color; ctx.strokeRect(flipX(b.x, b.w), b.y, b.w, b.h); }
    if (r.area) { // the area being checked: thin dashed frame
      ctx.save(); ctx.setLineDash([10, 8]); ctx.strokeStyle = 'rgba(255,255,255,0.7)';
      ctx.strokeRect(mirror ? W - r.area.x - r.area.w : r.area.x, r.area.y, r.area.w, r.area.h); ctx.restore();
    }
    if (r.state === 'bad' || r.state === 'flagged') drawHoles(ctx, r.holes, r.scale, (x) => (mirror ? W - x : x), W);
    const color = r.state === 'bad' || r.state === 'flagged' ? '#ef4444' : r.state === 'ok' ? '#22c55e' : '#64748b';
    const counts = PARTS.map((p, k) => `${r.counts[k]}/${p.need} ${p.many}`).join(' · ');
    const head = {
      nolamp: 'Show the back of the lamp', checking: 'Checking…', ok: 'GOOD · all parts found',
      bad: `BAD · missing ${r.missing}`, flagged: `BAD · flagged · missing ${r.missing}`,
    }[r.state];
    // Banner fits the frame width: the text gets smaller (down to 85%), then wraps after commas.
    const maxW = W - 48;
    let fs = Math.max(14, Math.round(W / 26));
    ctx.textBaseline = 'top';
    const width = (t: string, size: number, weight: number) => { ctx.font = `${weight} ${size}px system-ui, sans-serif`; return ctx.measureText(t).width; };
    while (fs > 14 && (width(head, fs, 800) > maxW || width(counts, Math.round(fs * 0.7), 600) > maxW) && fs > Math.round(W / 26) * 0.85) fs--;
    const lines: string[] = [];
    for (const part of head.split(/(?<=,) /)) {
      const cur = lines.length ? lines[lines.length - 1] : '';
      if (cur && width(`${cur} ${part}`, fs, 800) <= maxW) lines[lines.length - 1] = `${cur} ${part}`; else lines.push(part);
    }
    const small = Math.round(fs * 0.7);
    const w1 = Math.max(...lines.map((l) => width(l, fs, 800))), w2 = width(counts, small, 600);
    const lh = Math.round(fs * 1.15);
    const bw = Math.min(W - 8, Math.max(w1, w2) + 24), bh = lh * lines.length + small + 22, y = H - bh - 12, x = (W - bw) / 2;
    ctx.fillStyle = color; ctx.fillRect(x, y, bw, bh);
    ctx.fillStyle = '#fff';
    ctx.font = `800 ${fs}px system-ui, sans-serif`;
    lines.forEach((l, i) => ctx.fillText(l, x + 12, y + 8 + i * lh));
    ctx.font = `600 ${small}px system-ui, sans-serif`; ctx.fillText(counts, x + 12, y + 10 + lh * lines.length);
  }
  dispose() { this.runner.dispose(); }
}
export const lightEntry: ModuleEntry = { metadata, create: async () => new Light(VARIANTS[0]) };

/** 'Light N & M' card: the same check with a choice of model size. Flags still go to the Light tab (module: 'Light'). */
const nmMetadata: ModuleMetadata = {
  ...metadata, id: 'light-nm', name: 'Light N & M', accent: '#b45309',
  description: 'The Light check with a choice of model: YOLO N (current) or YOLO M (larger). Compare them on the same lamps.',
  variants: VARIANTS.map(({ file: _f, short: _s, ...v }) => v),
};
export const lightNMEntry: ModuleEntry = {
  metadata: nmMetadata,
  create: async (variantId) => {
    const v = VARIANTS.find((x) => x.id === variantId) ?? VARIANTS[0];
    return new Light(v, `Light ${v.id.toUpperCase()}`);
  },
};
