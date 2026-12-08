import type { ModuleEntry } from './module';
import { objectDetectionEntry } from '../modules/object-detection';
import { ppeEntry } from '../modules/ppe';
import { switchEntry } from '../modules/switch';
import { lightEntry, lightNMEntry } from '../modules/light';

/** Adding a module = one folder in src/modules + one entry here. */
export const registry: ModuleEntry[] = [objectDetectionEntry, ppeEntry, switchEntry, lightEntry, lightNMEntry];
