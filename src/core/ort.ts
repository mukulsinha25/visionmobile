import * as ort from 'onnxruntime-web/webgpu';

// Multi-threaded WASM needs cross-origin isolation, which GitHub Pages cannot provide.
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

export type Backend = 'webgpu' | 'wasm';

export async function createSession(model: ArrayBuffer): Promise<{ session: ort.InferenceSession; backend: Backend }> {
  const bytes = new Uint8Array(model);
  if ('gpu' in navigator) {
    try {
      const session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
      return { session, backend: 'webgpu' };
    } catch (e) {
      console.warn('WebGPU unavailable, falling back to WASM', e);
    }
  }
  const session = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  return { session, backend: 'wasm' };
}

export { ort };
