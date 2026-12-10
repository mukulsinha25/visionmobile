"""Automatic lamp crop (what the app will do, src/modules/light): pass 1 runs the model on the whole frame and finds the lamp
(layout fit of the parts it sees, or just the parts' extent), pass 2 runs it again on that area cut from the full-resolution
frame. Held-out photos (cv fold models) placed in a portrait frame at a given lamp size, as in sim_height.py.
    ../switch/.venv/bin/python sim_twopass.py"""
import numpy as np
import train_light2 as T
from labels2 import boxes2, truth_good
from validate_n import img, det, is_good, names, good, bad, P, fold_of, models
from sim_height import shot
MARGIN = 0.8        # layout units added around the fitted part places (lamp radius = 1)
def roi_from(dets, W, H):
    found = [(k, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for k, x1, y1, x2, y2 in dets]
    if len(found) >= 4:
        b = T.LY.fit_any(T.LAYOUTS, found)
        if b is not None and b[0][0] >= 4:
            (_, _), M, m, Pp, scale, li = b
            x1, y1 = Pp[:, 0].min() - MARGIN * scale, Pp[:, 1].min() - MARGIN * scale
            x2, y2 = Pp[:, 0].max() + MARGIN * scale, Pp[:, 1].max() + MARGIN * scale
            return square(x1, y1, x2, y2, W, H)
    if len(found) >= 2:
        xs = [d[1] for d in dets] + [d[3] for d in dets]; ys = [d[2] for d in dets] + [d[4] for d in dets]
        w, h = max(xs) - min(xs), max(ys) - min(ys); s = max(w, h)
        return square(min(xs) - s * 0.6, min(ys) - s * 0.6, max(xs) + s * 0.6, max(ys) + s * 0.6, W, H)
    return None
def square(x1, y1, x2, y2, W, H):
    """Clamp to the frame, as roi.ts does (a rectangle; the model letterboxes it)."""
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 16 or y2 - y1 < 16: return None
    if (x2 - x1) * (y2 - y1) > 0.8 * W * H: return None      # nearly the whole frame: no crop
    return int(x1), int(y1), int(x2), int(y2)
LOCATE_CONF = 0.15     # as in src/modules/light/index.ts
def det_conf(n, im, conf): return T.predict(models[fold_of[n]], im, conf)
def two_pass(n, frame):
    H, W = frame.shape[:2]
    d1 = det(n, frame)
    r = roi_from(det_conf(n, frame, LOCATE_CONF), W, H)
    if r is None: return d1, None
    x1, y1, x2, y2 = r
    d2 = det(n, frame[y1:y2, x1:x2])
    d2 = [(k, a + x1, b + y1, c + x1, e + y1) for k, a, b, c, e in d2]
    if len(d2) < len(d1): return d1, None
    # one more round from the pass-2 result (the app keeps following the lamp frame to frame)
    r2 = roi_from(d2, W, H)
    if r2 is not None:
        x1, y1, x2, y2 = r2
        d3 = det(n, frame[y1:y2, x1:x2]); d2 = [(k, a + x1, b + y1, c + x1, e + y1) for k, a, b, c, e in d3]
    return d2, r
print('two-pass automatic crop: good lamps GOOD | bad lamps BAD (lamp width as share of a portrait frame)')
for label, fw in (('1080x1920 preview', 1080), ('720x1280 preview', 720)):
    print(label)
    for s in (0.9, 0.6, 0.45, 0.35, 0.25, 0.18):
        g = b = nolamp = 0
        for n in names:
            d, r = two_pass(n, shot(img(n), boxes2(n), fw, s, 'now', hash(n) % 1000))
            nolamp += r is None
            ok = is_good(d) == truth_good(n)
            if truth_good(n): g += ok
            else: b += ok
        print(f'   lamp {s:.0%} of width  {P(g, len(good))} | {P(b, len(bad))}   (lamp not found in pass 1: {nolamp})', flush=True)
