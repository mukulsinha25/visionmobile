export type Facing = 'user' | 'environment';

export class CameraError extends Error {
  constructor(public kind: 'denied' | 'unsupported' | 'notfound' | 'other', message: string) { super(message); }
}

export class Camera {
  private stream: MediaStream | null = null;
  facing: Facing = 'environment';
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
        video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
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

  stop() {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  get mirrored(): boolean { return this.facing === 'user'; }
}
