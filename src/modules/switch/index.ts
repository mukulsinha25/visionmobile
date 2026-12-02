import type { ModuleEntry } from '../../core/module';
import { anomalyEntry } from '../anomaly';
export const switchEntry: ModuleEntry = anomalyEntry({
  id: 'switch', name: 'Switch parts', icon: '🔘', accent: '#7c3aed',
  description: 'Compares the lit switch part in the fixture with photos of good parts. Anything that looks different is flagged and photographed.',
  modelFile: 'switch-anomaly-320.onnx', metaFile: 'switch-meta.json', modelBytes: 17_441_789,
  fit: 'crop', needsGlow: true, still: 3, move: 8,
});
