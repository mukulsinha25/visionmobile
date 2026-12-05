"""Simulated missing parts on the production-line photos. For each new photo, with the fold model that never saw it:
 - unedited photo: the app's logic (layout fit, parts must be at their places) must say GOOD;
 - each of its 8 labelled parts painted over (cv2.inpaint), one at a time: the app's logic must say that part is missing.
Painting over is not the same as a really missing part (the empty socket looks different), so this is a rough check only."""
import json, cv2, numpy as np
from ultralytics import YOLO
from labels import CLASSES
from check_labels import boxes
from layout import fit_any, layout_of, REFS
from train_light import FOLDS
CONF = 0.3
layouts = [layout_of(r) for r in REFS]
def app_verdict(model, im):
    r = model.predict(im, imgsz=640, conf=CONF, iou=0.5, verbose=False, device='mps')[0]
    found = [(int(c), (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]
    if len(found) < 4: return None, []
    best = fit_any(layouts, found)
    if best is None: return None, []
    _, M, m, P, scale, li = best
    return P, [(layouts[li][s][0], P[s]) for s, f in m if f is None]      # holes: (class, position)
tot = ok_good = 0; caught = missed = wrong = 0; rows = []
for i, fold in enumerate(FOLDS):
    model = YOLO(f'data/runs/fold{i}/weights/last.pt')
    for n in [x for x in fold if x[0] == 'N']:
        _, bx = boxes(n); im = cv2.imread(f'data/fold{i}/images/val/{n}.jpg')
        _, holes = app_verdict(model, im); tot += 1
        good = not holes; ok_good += good
        line = f'{n}: unedited {"GOOD" if good else "BAD (" + ", ".join(CLASSES[c] for c, _ in holes) + ")"} | painted over:'
        for k, x1, y1, x2, y2 in bx:
            mask = np.zeros(im.shape[:2], np.uint8); pad = 4
            cv2.rectangle(mask, (max(0, x1 - pad), max(0, y1 - pad)), (x2 + pad, y2 + pad), 255, -1)
            ed = cv2.inpaint(im, mask, 7, cv2.INPAINT_TELEA)
            _, holes = app_verdict(model, ed)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            hit = any(c == k and np.hypot(p[0] - cx, p[1] - cy) < 1.5 * max(x2 - x1, y2 - y1, 20) for c, p in holes)
            if hit: caught += 1; line += f' {CLASSES[k][:5]}✓'
            elif holes: wrong += 1; line += f' {CLASSES[k][:5]}~'
            else: missed += 1; line += f' {CLASSES[k][:5]}✗'
        rows.append(line); print(line, flush=True)
print(f'\nunedited production photos judged GOOD: {ok_good}/{tot}')
print(f'painted-over parts: caught at the right place {caught}, flagged BAD but elsewhere {wrong}, missed (said GOOD) {missed} of {caught + wrong + missed}')
