import type { ModuleEntry } from './module';
import { objectDetectionEntry } from '../modules/object-detection';
import { ppeEntry } from '../modules/ppe';
import { switchEntry } from '../modules/switch';
import { lightEntry } from '../modules/light';
import { switchYoloEntry } from '../modules/switch-yolo';

/** Adding a module = one folder in src/modules + one entry here. */
export const registry: ModuleEntry[] = [objectDetectionEntry, ppeEntry, switchEntry, switchYoloEntry, lightEntry];
