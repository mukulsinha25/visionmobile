import type { ModuleEntry } from './module';
import { objectDetectionEntry } from '../modules/object-detection';

/** Adding a module = one folder in src/modules + one entry here. */
export const registry: ModuleEntry[] = [objectDetectionEntry];
