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
  dispose?(): void;
}

export interface ModuleEntry {
  metadata: ModuleMetadata;
  /** Lazy import so a module's code and model are only fetched when selected. */
  create: () => Promise<VisionModule<any>>;
}
