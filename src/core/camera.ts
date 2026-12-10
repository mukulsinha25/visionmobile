import { MAX_MP, TARGET_MP, normalizeStill } from './imaging';

export type Facing = 'user' | 'environment';

export class CameraError extends Error {
  constructor(public kind: 'denied' | 'unsupported' | 'notfound' | 'other', message: string) { super(message); }
}

export class Camera {
  private stream: MediaStream | null = null;
  facing: Facing = 'environment';
  /** Preview size asked for (landscape numbers; the phone turns it in portrait). A module may ask for more. */
  size = { width: 1280, height: 720 };
  constructor(private video: HTMLVideoElement) {}

  static supported(): boolean {
    return !!navigator.mediaDevices?.getUserMedia;
  }

  async start(facing: Facing = this.facing): Promise<void> {
    if (!Camera.supported()) throw new CameraError('unsupported', 'This browser cannot access the camera (needs HTTPS and a modern browser).');
    this.stop();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: facing }, width: { ideal: this.size.width }, height: { ideal: this.size.height } },
      });
    } catch (e) {
      const name = (e as DOMException).name;
      if (name === 'NotAllowedError' || name === 'SecurityError') throw new CameraError('denied', 'Camera permission was denied. Allow camera access in your browser settings and reload.');
      if (name === 'NotFoundError' || name === 'OverconstrainedError') throw new CameraError('notfound', 'No matching camera was found on this device.');
      throw new CameraError('other', `Could not start the camera: ${(e as Error).message}`);
    }
    this.facing = facing;
    this.video.srcObject = this.stream;
    this.video.muted = true;
    this.video.playsInline = true;
    await this.video.play();
    if (!this.video.videoWidth) {
      await new Promise<void>((r) => this.video.addEventListener('loadedmetadata', () => r(), { once: true }));
    }
  }

  private get track(): MediaStreamTrack | undefined { return this.stream?.getVideoTracks()[0]; }

  /** True if the active camera exposes a torch (usually Android Chrome back camera; not iOS Safari). */
  get torchSupported(): boolean {
    const caps = this.track?.getCapabilities?.() as (MediaTrackCapabilities & { torch?: boolean }) | undefined;
    return !!caps?.torch;
  }

  async setTorch(on: boolean): Promise<boolean> {
    if (!this.torchSupported) return false;
    try {
      await this.track!.applyConstraints({ advanced: [{ torch: on } as MediaTrackConstraintSet] });
      return on;
    } catch { return false; }
  }

  /** True while a still photo is being taken; the preview loop should skip frames. */
  busy = false;

  /**
   * Takes a high-resolution still (about 8 MP, never above 10 MP) from the active camera, separate from the preview.
   * Uses ImageCapture where available (Chrome/Android). Otherwise briefly asks the preview for a larger size (iOS Safari).
   * Returns null if no still could be taken.
   */
  async takeStill(): Promise<{ blob: Blob; width: number; height: number } | null> {
    const track = this.track;
    if (!track || this.busy) return null;
    this.busy = true;
    try {
      const raw = (await this.stillViaImageCapture(track)) ?? (await this.stillViaVideo(track));
      return raw ? await normalizeStill(raw) : null;
    } catch { return null; } finally { this.busy = false; }
  }

  private async stillViaImageCapture(track: MediaStreamTrack): Promise<Blob | null> {
    type Range = { min?: number; max?: number; step?: number };
    const IC = (window as unknown as { ImageCapture?: new (t: MediaStreamTrack) => {
      getPhotoCapabilities(): Promise<{ imageWidth?: Range; imageHeight?: Range }>;
      takePhoto(o?: { imageWidth?: number; imageHeight?: number }): Promise<Blob>;
    } }).ImageCapture;
    if (!IC) return null;
    try {
      const ic = new IC(track);
      const caps = await ic.getPhotoCapabilities();
      const mw = caps.imageWidth?.max, mh = caps.imageHeight?.max;
      const opts: { imageWidth?: number; imageHeight?: number } = {};
      if (mw && mh) {
        // Full sensor size if it is at most the target; otherwise scale down to the target, keeping the aspect ratio.
        const k = Math.min(1, Math.sqrt((TARGET_MP * 1e6) / (mw * mh)));
        const snap = (v: number, r: Range | undefined, max: number) => {
          const step = r?.step || 1;
          return Math.min(max, Math.max(r?.min ?? 1, Math.round((v * k) / step) * step));
        };
        opts.imageWidth = snap(mw, caps.imageWidth, mw);
        opts.imageHeight = snap(mh, caps.imageHeight, mh);
        if ((opts.imageWidth * opts.imageHeight) / 1e6 > MAX_MP) return null; // should not happen, fall back
      }
      return await ic.takePhoto(opts);
    } catch { return null; }
  }

  private async stillViaVideo(track: MediaStreamTrack): Promise<Blob | null> {
    const v = this.video;
    const before = { w: v.videoWidth, h: v.videoHeight };
    try {
      // 3840x2160 is 8.3 MP. Ask for it for a moment, grab one frame, then go back to the preview size.
      await track.applyConstraints({ width: { ideal: 3840 }, height: { ideal: 2160 } });
      const t0 = performance.now();
      while (v.videoWidth === before.w && performance.now() - t0 < 1500) await new Promise((r) => setTimeout(r, 60));
      await new Promise((r) => setTimeout(r, 150)); // let the first full-size frame arrive
      const c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
      c.getContext('2d')!.drawImage(v, 0, 0);
      const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/jpeg', 0.9));
      c.width = c.height = 0;
      return blob;
    } catch { return null; }
    finally { try { await track.applyConstraints({ width: { ideal: this.size.width }, height: { ideal: this.size.height } }); } catch { /* keep going */ } }
  }

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  get mirrored(): boolean { return this.facing === 'user'; }
}
