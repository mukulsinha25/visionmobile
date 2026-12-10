import './style.css';
import { registerSW } from 'virtual:pwa-register';
import { dropOldModelCopies, modelDate } from './core/models';
import { registry } from './core/registry';
import { Camera, CameraError } from './core/camera';
import { PerfMonitor } from './core/perf';
import { formatBytes } from './core/download';
import type { ModuleEntry, VisionModule } from './core/module';
import { countReports } from './core/reports';
import { openRejectForm, type Draft, type Face, type Shot } from './ui/rejectForm';
import { makeThumb, normalizeStill } from './core/imaging';
import { reportsScreen } from './ui/reportsScreen';
import { violationsScreen } from './ui/violationsScreen';
import { countViolations } from './core/violations';
import { flagsScreen } from './ui/flagsScreen';
import { countFlags } from './core/switchFlags';

const app = document.getElementById('app')!;
const BADGES = { ready: 'Ready', beta: 'Beta', demo: 'Demo – needs plant data' } as const;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls = '', text = ''): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

function show(...nodes: Node[]) { app.replaceChildren(...nodes); }

function unsupportedReason(): string | null {
  if (typeof WebAssembly === 'undefined') return 'This browser does not support WebAssembly.';
  if (!Camera.supported()) return 'Camera access is unavailable. Open this page over HTTPS in a current Chrome or Safari.';
  return null;
}

function landing() {
  const root = el('div', 'landing');

  // Top bar: menu button, logo, title
  const bar = el('div', 'topbar');
  const menuBtn = el('button', 'menubtn', '☰');
  menuBtn.setAttribute('aria-label', 'Menu');
  const logo = el('img', 'logo'); logo.src = `${import.meta.env.BASE_URL}icon.svg`; logo.alt = '';
  bar.append(menuBtn, logo, el('span', 'apptitle', 'VisionKit'));

  const menu = el('div', 'menu');
  menu.hidden = true;
  // Saved rejections are opened from the menu only (the landing page shows just the modules).
  const bReports = el('button', '', '📋 Object Rejection');
  bReports.onclick = () => void reportsScreen(show, landing);
  void countReports().then((n) => { bReports.textContent = `📋 Object Rejection (${n})`; }).catch(() => {});
  const bViol = el('button', '', '⚠ PPE violations');
  bViol.onclick = () => void violationsScreen(show, landing);
  void countViolations().then((n) => { bViol.textContent = `⚠ PPE violations (${n})`; }).catch(() => {});
  const bFlags = el('button', '', '🔘 Flagged parts');
  bFlags.onclick = () => void flagsScreen(show, landing);
  void countFlags().then((n) => { bFlags.textContent = `🔘 Flagged parts (${n})`; }).catch(() => {});
  menu.append(bReports, bViol, bFlags, el('p', 'privacy', `Version ${__BUILD__}`), el('p', 'privacy', 'Camera images are processed on this device and never uploaded. Rejection reports are saved on this device only. Voice input uses your browser\'s speech service.'));
  menuBtn.onclick = () => { menu.hidden = !menu.hidden; };

  const reason = unsupportedReason();
  const grid = el('div', 'grid');
  for (const entry of registry) {
    const m = entry.metadata;
    const card = el('button', 'tile');
    const badge = el('span', 'tilebadge', m.icon);
    badge.style.background = m.accent ?? '#2563eb';
    card.append(
      badge,
      el('span', 'tilemeta', m.variants ? `${m.variants.length} models` : `1 model · ${formatBytes(m.sizeBytes)}`),
      el('span', 'tilename', m.name),
      el('span', 'tiledesc', m.description),
      el('span', `badge ${m.maturity}`, BADGES[m.maturity]),
    );
    card.disabled = !!reason;
    card.onclick = () => (m.variants ? chooseModel(entry) : open(entry, undefined, m.sizeBytes, m.name));
    grid.append(card);
  }
  root.append(bar, menu);
  if (reason) root.append(el('p', 'error', reason));
  root.append(grid);
  show(root);
}

/** Cards with more than one model: pick one in a small sheet, then open it. */
function chooseModel(entry: ModuleEntry) {
  const m = entry.metadata;
  const sheet = el('div', 'sheet');
  const card = el('div', 'sheetcard choose');
  card.append(el('h2', '', m.name), el('p', 'sub', 'Choose a model to try.'));
  for (const v of m.variants ?? []) {
    const b = el('button', 'tile choice');
    const badge = el('span', 'tilebadge', m.icon); badge.style.background = m.accent ?? '#2563eb';
    b.append(badge, el('span', 'tilemeta', `${formatBytes(v.sizeBytes)} download`), el('span', 'tilename', v.label), el('span', 'tiledesc', v.hint));
    b.onclick = () => { sheet.remove(); void open(entry, v.id, v.sizeBytes, `${m.name} · ${v.label}`); };
    card.append(b);
  }
  const cancel = el('button', '', 'Cancel'); cancel.onclick = () => sheet.remove();
  card.append(cancel);
  sheet.onclick = (e) => { if (e.target === sheet) sheet.remove(); };
  sheet.append(card); document.body.append(sheet);
}

async function open(entry: ModuleEntry, variantId: string | undefined, sizeBytes: number, what: string) {
  const label = el('div', '', `Downloading ${what} (${formatBytes(sizeBytes)})…`);
  const fill = el('div');
  const bar = el('div', 'bar'); bar.append(fill);
  const wrap = el('div', 'center'); wrap.append(label, bar);
  show(wrap);
  try {
    const mod = await entry.create(variantId);
    await mod.load((loaded, total) => {
      fill.style.width = `${Math.min(100, (loaded / total) * 100)}%`;
      label.textContent = `Downloading ${what}: ${formatBytes(loaded)} / ${formatBytes(total)}`;
      if (loaded >= total) label.textContent = 'Starting model…';
    });
    await cameraScreen(mod);
  } catch (e) {
    const wrap = el('div', 'center');
    const back = el('button', 'primary', 'Back');
    back.onclick = landing;
    wrap.append(el('div', 'error', e instanceof CameraError ? e.message : `Something went wrong: ${(e as Error).message}`), back);
    show(wrap);
  }
}

async function cameraScreen(mod: VisionModule) {
  const root = el('div', 'camera');
  const wrap = el('div', 'stagewrap');
  const stage = el('div', 'stage');
  const video = el('video');
  video.setAttribute('playsinline', '');
  video.muted = true;
  const overlay = el('canvas');
  const hud = el('div', 'hud', 'starting…');
  const bReject = el('button', 'reject-fab', '🚫 Reject part');
  bReject.hidden = !!mod.metadata.autoReject; // modules that reject automatically do not need the manual button
  stage.append(video, overlay, hud, bReject);
  wrap.append(stage);
  const controls = el('div', 'controls');
  const bBack = el('button', '', '‹ Back');
  const bFlip = el('button', '', '🔄 Flip');
  const bSettings = el('button', '', '⚙ Settings');
  bSettings.hidden = !mod.settingsPanel;
  const bTorch = el('button', '', '🔦 Light');
  bTorch.hidden = true;
  const bPause = el('button', '', '⏸ Pause');
  const bSnap = el('button', 'primary', '📸 Save');
  controls.append(bBack, bFlip, bSettings, bTorch, bPause, bSnap);
  root.append(wrap, controls);
  show(root);
  // Fit the stage inside the available area, keeping the video's aspect ratio (portrait and landscape).
  const fit = () => {
    const ar = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 16 / 9;
    const w = Math.min(wrap.clientWidth, wrap.clientHeight * ar);
    stage.style.width = `${w}px`;
    stage.style.height = `${w / ar}px`;
  };
  fit(); addEventListener('resize', fit); addEventListener('orientationchange', fit);
  // Rotating the phone changes the video's shape (and the available area). Keep the overlay canvas and the stage in step.
  const syncSize = () => {
    if (!video.videoWidth) return;
    if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) { overlay.width = video.videoWidth; overlay.height = video.videoHeight; last = null; }
    fit();
  };
  video.addEventListener('resize', syncSize);           // the stream changed size (e.g. portrait <-> landscape)
  const ro = new ResizeObserver(() => syncSize());      // the area on screen changed size
  ro.observe(wrap);

  const cam = new Camera(video);
  if (mod.metadata.previewSize) cam.size = mod.metadata.previewSize;
  const perf = new PerfMonitor();
  let torchOn = false;
  let running = true, paused = false, last: unknown = null;
  const octx = overlay.getContext('2d')!;
  const notify = (text: string) => {
    const t = el('div', 'toast', text); stage.append(t); setTimeout(() => t.remove(), 4500);
  };
  mod.attach?.({ takeStill: async () => (await cam.takeStill())?.blob ?? null, notify });

  const startCam = async (facing: 'user' | 'environment') => {
    await cam.start(facing);
    video.classList.toggle('mirror', cam.mirrored);
    overlay.width = video.videoWidth; overlay.height = video.videoHeight;
    fit();
    perf.reset(); last = null;
    // The torch turns off when the stream restarts, so reset the button too.
    torchOn = false;
    bTorch.textContent = '🔦 Light';
    bTorch.hidden = !cam.torchSupported;
  };
  try { await startCam('environment'); }
  catch (e) {
    // Desktop or single-camera devices may lack a back camera; any failure other than that is final.
    if (e instanceof CameraError && e.kind === 'notfound') await startCam('user'); else throw e;
  }

  let flipping = false;
  bFlip.onclick = async () => {
    if (flipping) return; flipping = true;
    try { await startCam(cam.facing === 'user' ? 'environment' : 'user'); if (paused) video.pause(); }
    catch (e) { hud.textContent = (e as Error).message; }
    flipping = false;
  };
  let panel: HTMLElement | null = null;
  bSettings.onclick = () => {
    if (panel) { panel.remove(); panel = null; return; }
    panel = el('div', 'panel');
    panel.append(mod.settingsPanel!());
    stage.append(panel);
  };
  bTorch.onclick = async () => {
    const want = !torchOn;
    torchOn = await cam.setTorch(want);
    bTorch.textContent = torchOn ? '🔦 Light on' : '🔦 Light';
    if (want && !torchOn) hud.textContent = 'Flashlight is not available on this camera.';
  };
  bPause.onclick = () => {
    paused = !paused;
    if (paused) video.pause(); else void video.play();
    bPause.textContent = paused ? '▶ Resume' : '⏸ Pause';
  };
  /** Current video frame (mirrored like the preview) with the detection overlay drawn on top. */
  const composeSnapshot = (): HTMLCanvasElement => {
    const c = document.createElement('canvas');
    c.width = video.videoWidth; c.height = video.videoHeight;
    const g = c.getContext('2d')!;
    if (cam.mirrored) { g.translate(c.width, 0); g.scale(-1, 1); }
    g.drawImage(video, 0, 0);
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(overlay, 0, 0);
    return c;
  };
  bSnap.onclick = () => {
    composeSnapshot().toBlob((b) => {
      if (!b) return;
      const a = document.createElement('a');
      a.href = URL.createObjectURL(b);
      a.download = `visionkit-${mod.metadata.id}-${Date.now()}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    }, 'image/png');
  };
  // ---- Reject mode: take one or more photos from the live camera, then fill in the details ----
  const MAX_SHOTS = 6;
  let shots: Shot[] = [];
  let draft: Draft | undefined;
  const bar = el('div', 'rejectbar');
  const shotStrip = el('div', 'shotstrip');
  const bCancelReject = el('button', '', '✕ Cancel');
  const bCapture = el('button', 'primary', '📸 Capture');
  const bDone = el('button', 'reject', 'Details ›');
  const row = el('div', 'row'); row.append(bCancelReject, bCapture, bDone);
  bar.append(shotStrip, row);
  bar.hidden = true;
  root.insertBefore(bar, controls); // below the video, so the video shrinks instead of being covered

  const renderBar = () => {
    shotStrip.replaceChildren();
    shots.forEach((sh, i) => {
      const w = el('div', 'ph');
      const img = el('img'); const url = URL.createObjectURL(sh.thumb); img.src = url; img.onload = () => URL.revokeObjectURL(url);
      const x = el('button', 'phx', '×'); x.setAttribute('aria-label', `Remove photo ${i + 1}`);
      x.onclick = () => { shots.splice(i, 1); renderBar(); };
      w.append(img, x); shotStrip.append(w);
    });
    shotStrip.hidden = shots.length === 0;
    requestAnimationFrame(fit);
    bCapture.textContent = `📸 Capture (${shots.length})`;
    bCapture.disabled = shots.length >= MAX_SHOTS;
    bDone.disabled = shots.length === 0;
  };
  const enterReject = () => {
    bar.hidden = false; bReject.hidden = true; renderBar(); fit();
  };
  const exitReject = () => {
    bar.hidden = true; bReject.hidden = !!mod.metadata.autoReject; shots = []; draft = undefined; fit();
  };
  bReject.onclick = enterReject;
  bCancelReject.onclick = exitReject;
  bCapture.onclick = async () => {
    if (shots.length >= MAX_SHOTS || video.readyState < 2 || cam.busy) return;
    bCapture.disabled = true;
    const label = bCapture.textContent;
    bCapture.textContent = 'Capturing…';
    try {
      // Raw preview frame: used for barcode lookup and as a fallback photo.
      const raw = document.createElement('canvas');
      raw.width = video.videoWidth; raw.height = video.videoHeight;
      raw.getContext('2d')!.drawImage(video, 0, 0);
      // Defect photo: a separate high-resolution still (about 8 MP, never above 10 MP).
      let blob: Blob | null = (await cam.takeStill())?.blob ?? null;
      if (!blob) {
        // The browser could not deliver a still; use the preview frame so the report is not blocked.
        blob = await new Promise<Blob | null>((r) => raw.toBlob(r, 'image/jpeg', 0.9));
        if (blob) hud.textContent = 'Photo saved at preview resolution (high-res not supported here)';
      }
      if (!blob) return;
      shots.push({ blob, thumb: await makeThumb(blob), frame: raw });
      const flash = el('div', 'flash'); stage.append(flash); setTimeout(() => flash.remove(), 120);
    } finally {
      bCapture.textContent = label;
      renderBar();
    }
  };
  /**
   * Front-camera photo of the operator. Most phones cannot run two cameras at once, so the back camera is stopped,
   * the front camera takes the photo after a short countdown, then the back camera is started again.
   */
  const captureOperatorFace = async (): Promise<Face | null> => {
    const prevFacing = cam.facing;
    flipping = true;
    cam.stop();
    const box = el('div', 'facecap');
    const v = el('video'); v.setAttribute('playsinline', ''); v.muted = true;
    const msg = el('div', 'facemsg', 'Look at the front camera');
    box.append(v, msg);
    document.body.append(box);
    let stream: MediaStream | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'user' }, width: { ideal: 1280 }, height: { ideal: 720 } } });
      v.srcObject = stream;
      await v.play();
      for (let n = 3; n >= 1; n--) { msg.textContent = `Look at the front camera… ${n}`; await new Promise((r) => setTimeout(r, 700)); }
      const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext('2d')!.drawImage(v, 0, 0);
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.85));
      if (!blob) return null;
      const out = { blob: (await normalizeStill(blob)).blob, thumb: await makeThumb(c) };
      c.width = c.height = 0;
      return out;
    } catch { return null; }
    finally {
      stream?.getTracks().forEach((t) => t.stop());
      box.remove();
      try { await startCam(prevFacing); } catch (e) { hud.textContent = (e as Error).message; }
      flipping = false;
    }
  };
  bDone.onclick = async () => {
    if (!shots.length) return;
    paused = true; video.pause(); // freeze while filling in the form
    const r = await openRejectForm({ shots, moduleName: mod.metadata.name, draft, captureOperator: captureOperatorFace });
    shots = r.shots; draft = r.draft;
    if (!bPause.textContent?.startsWith('▶')) { paused = false; void video.play(); }
    if (r.result === 'saved') { exitReject(); hud.textContent = 'Saved as Rejected'; }
    else if (r.result === 'cancel') exitReject();
    else renderBar(); // 'more': stay in capture mode and keep what was typed
  };
  bBack.onclick = () => {
    running = false; removeEventListener('resize', fit); removeEventListener('orientationchange', fit);
    ro.disconnect(); video.removeEventListener('resize', syncSize);
    cam.stop(); mod.dispose?.();
    landing();
  };

  const MIN_FRAME_MS = 70; // cap near 14 FPS to limit heat and memory churn
  const tick = async () => {
    while (running) {
      if (paused || document.hidden || video.readyState < 2 || flipping || cam.busy) { await new Promise((r) => setTimeout(r, 50)); continue; }
      if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) { syncSize(); continue; } // video changed shape: resync first
      const t0 = performance.now();
      try {
        last = await mod.infer(video);
      } catch (e) { hud.textContent = `Inference error: ${(e as Error).message}`; await new Promise((r) => setTimeout(r, 500)); continue; }
      const t1 = performance.now();
      perf.record(t1 - t0, t1);
      octx.clearRect(0, 0, overlay.width, overlay.height);
      mod.draw(octx, last, { mirror: cam.mirrored });
      hud.textContent = `${perf.fps.toFixed(1)} FPS\n${perf.inferMs.toFixed(0)} ms · ${mod.backend ?? ''}${mod.variantLabel ? ' · ' + mod.variantLabel : ''}${mod.modelFile && modelDate(mod.modelFile) ? '\nModel ' + modelDate(mod.modelFile) : ''}`;
      await new Promise((r) => setTimeout(r, Math.max(0, MIN_FRAME_MS - (performance.now() - t0))));
    }
  };
  void tick();
}

// Install/refresh the offline cache. With autoUpdate the page reloads itself once a new version has been downloaded,
// and we check for a new version every time the app is opened or comes back to the foreground.
registerSW({
  immediate: true,
  onRegisteredSW(_url, reg) {
    if (!reg) return;
    void reg.update();
    document.addEventListener('visibilitychange', () => { if (!document.hidden) void reg.update(); });
  },
});

landing();
void dropOldModelCopies().catch(() => {});
