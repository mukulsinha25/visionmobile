export type Maturity = 'ready' | 'beta' | 'demo';

export interface ModuleMetadata {
  id: string;
  name: string;
  icon: string;
  description: string;
  maturity: Maturity;
  /** Approximate download size in bytes, shown before download. */
  sizeBytes: number;
  note?: string;
  /** Card badge color on the landing page. */
  accent?: string;
  /** The module flags and photographs bad parts itself, so the manual "Reject part" button is hidden. */
  autoReject?: boolean;
  /** Optional model choices shown on the card; the first is the default. */
  variants?: ModelVariant[];
  /** Camera preview size to ask for (default 1280x720). Larger costs speed; the Light check needs it for small lamps. */
  previewSize?: { width: number; height: number };
}

export interface ModelVariant {
  id: string;
  label: string;
  hint: string;
  sizeBytes: number;
}

export interface LoadProgress {
  (loaded: number, total: number): void;
}

export interface DrawOptions {
  /** True when the preview is mirrored (front camera). Results stay in raw frame coordinates. */
  mirror: boolean;
}

export type Frame = HTMLVideoElement;

/** What the camera screen offers a module that needs more than the live preview. */
export interface ModuleContext {
  /** A high-resolution photo (about 8 MP) from the active camera, or null if the browser cannot take one. */
  takeStill(): Promise<Blob | null>;
  /** Short message shown on the camera screen for a few seconds. */
  notify(text: string): void;
}

export interface VisionModule<R = unknown> {
  metadata: ModuleMetadata;
  load(onProgress: LoadProgress): Promise<void>;
  infer(frame: Frame): Promise<R>;
  draw(ctx: CanvasRenderingContext2D, results: R, opts: DrawOptions): void;
  /** Execution backend in use after load, for display. */
  backend?: string;
  /** Label of the model variant in use, for display. */
  variantLabel?: string;
  /** Model file in public/models, to show when it was pushed. */
  modelFile?: string;
  /** Optional module-specific settings UI, opened from a gear button on the camera screen. */
  settingsPanel?(): HTMLElement;
  /** Called once after load, with the camera screen's helpers. */
  attach?(ctx: ModuleContext): void;
  dispose?(): void;
}

export interface ModuleEntry {
  metadata: ModuleMetadata;
  /** Lazy import so a module's code and model are only fetched when selected. */
  create: (variantId?: string) => Promise<VisionModule<any>>;
}
