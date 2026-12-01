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
  /** Optional model choices shown on the card; the first is the default. */
  variants?: ModelVariant[];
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

export interface VisionModule<R = unknown> {
  metadata: ModuleMetadata;
  load(onProgress: LoadProgress): Promise<void>;
  infer(frame: Frame): Promise<R>;
  draw(ctx: CanvasRenderingContext2D, results: R, opts: DrawOptions): void;
  /** Execution backend in use after load, for display. */
  backend?: string;
  /** Label of the model variant in use, for display. */
  variantLabel?: string;
  /** Optional module-specific settings UI, opened from a gear button on the camera screen. */
  settingsPanel?(): HTMLElement;
  dispose?(): void;
}

export interface ModuleEntry {
  metadata: ModuleMetadata;
  /** Lazy import so a module's code and model are only fetched when selected. */
  create: (variantId?: string) => Promise<VisionModule<any>>;
}
