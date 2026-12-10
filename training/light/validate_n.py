"""Accuracy of the 4-class N model, measured honestly: every photo is judged by the cv fold model that never saw it
(train_light2.py cv; same recipe as the shipped model, which was trained on all photos and so cannot be tested on them).
Verdicts use the app's rule (layout fit: each of the 8 places filled by the right part type).
  A. parts: per part type, labelled parts found (recall) and detections that are real parts (precision), conf 0.3
  B. lamps: good lamps GOOD, bad lamps BAD
  C. angle: photos rotated in 30 degree steps, and tilted (perspective) like a camera held at an angle
  D. phone: the 720x1280 preview the app analyses: lamp filling the frame, soft, compressed
  E. missing (simulated): each part of every good photo painted over in turn -> must be BAD, with the ring at that place
  F. swap (simulated): on good photos the oval and round washer are cut out and put in each other's place, or one washer
     is moved to the other's place -> must be BAD. Pasting is not the same as a real swap, so E and F are rough checks.
    ../switch/.venv/bin/python validate_n.py > validate_n.txt"""
import cv2, numpy as np
from ultralytics import YOLO
import train_light2 as T
from labels2 import boxes2, CLASSES2, truth_good
from angle_test import rotate, tilt
from sim_phone import phone_frame
CONF = 0.3
NAMES = ['oval washer', 'round washer', 'grey cap', 'white pin']
models = [YOLO(f'{T.D}/runs/fold{i}_{T.TAG}/weights/last.pt') for i in range(3)]
fold_of = {n: i for i, f in enumerate(T.FOLDS) for n in f}
def img(n): return cv2.imread(f'{T.D}/fold{fold_of[n]}_{T.TAG}/images/val/{n}.jpg')
def det(n, im): return T.predict(models[fold_of[n]], im, CONF)
def holes(dets):
    """None if no lamp fit, else list of (class, x, y) of the empty places."""
    found = [(k, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for k, x1, y1, x2, y2 in dets]
    if len(found) < 4: return None
    b = T.LY.fit_any(T.LAYOUTS, found)
    if b is None or b[0][0] < 4: return None
    (_, _), M, m, P, scale, li = b
    return [(T.LAYOUTS[li][s][0], *P[s]) for s, f in m if f is None]
def is_good(dets):
    h = holes(dets); return h is not None and not h
def centre(b): return (b[1] + b[3]) / 2, (b[2] + b[4]) / 2
def match_parts(dets, gt):
    """(hits per class, labelled per class, true detections per class, detections per class)"""
    hit, n, tp, nd = [0] * 4, [0] * 4, [0] * 4, [0] * 4
    used = set()
    for g in gt:
        n[g[0]] += 1; cx, cy = centre(g); s = max(g[3] - g[1], g[4] - g[2])
        for j, d in enumerate(dets):
            if j in used or d[0] != g[0]: continue
            dx, dy = centre(d)
            if abs(dx - cx) < 0.6 * s and abs(dy - cy) < 0.6 * s: hit[g[0]] += 1; used.add(j); break
    for j, d in enumerate(dets): nd[d[0]] += 1; tp[d[0]] += j in used
    return hit, n, tp, nd
def inpaint(im, b, pad=4):
    m = np.zeros(im.shape[:2], np.uint8)
    cv2.rectangle(m, (max(0, int(b[1]) - pad), max(0, int(b[2]) - pad)), (int(b[3]) + pad, int(b[4]) + pad), 255, -1)
    return cv2.inpaint(im, m, 7, cv2.INPAINT_TELEA)
def paste(im, crop, cx, cy):
    h, w = crop.shape[:2]; x0, y0 = int(cx - w / 2), int(cy - h / 2)
    if h < 4 or w < 4 or x0 < 0 or y0 < 0 or x0 + w > im.shape[1] or y0 + h > im.shape[0]: return False
    m = np.zeros((h, w), np.float32); cv2.ellipse(m, (w // 2, h // 2), (max(1, w // 2), max(1, h // 2)), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (5, 5), 0)[..., None]
    im[y0:y0 + h, x0:x0 + w] = (crop * m + im[y0:y0 + h, x0:x0 + w] * (1 - m)).astype(np.uint8); return True
def cut(im, b):
    x1, y1 = max(0, int(b[1])), max(0, int(b[2])); return im[y1:int(b[4]), x1:int(b[3])].copy()
names = T.NAMES
good = [n for n in names if truth_good(n)]; bad = [n for n in names if not truth_good(n)]
P = lambda a, b: f'{a}/{b} ({a / max(b, 1):.0%})'

def main():
    # A + B
    H, N, TP, ND = [0] * 4, [0] * 4, [0] * 4, [0] * 4; wrong = []
    for n in names:
        d = det(n, img(n)); h, c, tp, nd = match_parts(d, boxes2(n))
        for k in range(4): H[k] += h[k]; N[k] += c[k]; TP[k] += tp[k]; ND[k] += nd[k]
        if is_good(d) != truth_good(n): wrong.append(n)
    print(f'A. parts on {len(names)} held-out photos, conf {CONF}')
    for k in range(4): print(f'   {NAMES[k]:12s} found {P(H[k], N[k])} | detections that are real parts {P(TP[k], ND[k])}')
    gk = sum(1 for n in good if n not in wrong); bk = sum(1 for n in bad if n not in wrong)
    print(f'B. lamps: good lamps GOOD {P(gk, len(good))} | bad lamps BAD {P(bk, len(bad))} | wrong: {wrong or "-"}', flush=True)

    # C
    print('C. angle (good lamps GOOD | bad lamps BAD)')
    tests = [('rotated', a) for a in range(30, 360, 30)] + [('tilt', (f, s)) for f in (0.2, 0.35, 0.5) for s in ('top', 'left')]
    tot_g = tot_b = ok_g = ok_b = 0
    for t in tests:
        g = b = 0; wl = []
        for n in names:
            im = img(n); x = rotate(im, t[1]) if t[0] == 'rotated' else tilt(im, *t[1])
            ok = is_good(det(n, x)) == truth_good(n)
            if truth_good(n): g += ok
            else: b += ok
            if not ok: wl.append(n)
        tot_g += len(good); tot_b += len(bad); ok_g += g; ok_b += b
        label = f'rotated {t[1]}°' if t[0] == 'rotated' else f'tilt {int(t[1][0] * 100)}% {t[1][1]}'
        print(f'   {label:16s} {P(g, len(good))} | {P(b, len(bad))}' + (f'  wrong: {" ".join(wl)}' if wl else ''), flush=True)
    print(f'   all angles     {P(ok_g, tot_g)} | {P(ok_b, tot_b)}')

    # D
    print('D. phone preview 720x1280 (two random framings per photo)')
    CONDS = [('whole lamp, sharp', (0.75, 0, 90)), ('lamp fills width', (1.0, 0, 90)),
             ('fills width, soft + compressed', (1.0, 1.2, 55)), ('cut off at sides, soft', (1.25, 1.2, 55))]
    for label, p in CONDS:
        H2, N2 = [0] * 4, [0] * 4; g = b = gn = bn = 0
        for n in names:
            for s in range(2):
                f, gt = phone_frame(img(n), boxes2(n), *p, seed=hash((n, s)) % 1000)
                d = det(n, f); h, c, _, _ = match_parts(d, gt)
                for k in range(4): H2[k] += h[k]; N2[k] += c[k]
                if len(gt) == len(boxes2(n)):         # whole lamp in frame: the verdict must be right
                    if truth_good(n): gn += 1; g += is_good(d)
                    else: bn += 1; b += not is_good(d)
        print(f'   {label:30s} parts found ' + ' | '.join(f'{NAMES[k].split()[0]} {H2[k] / max(N2[k], 1):.0%}' for k in range(4))
              + f' || lamps fully in view: good GOOD {P(g, gn)}, bad BAD {P(b, bn)}', flush=True)

    # E
    caught = elsewhere = missed = 0; per = {k: [0, 0] for k in range(4)}
    for n in good:
        im0 = img(n)
        for g in boxes2(n):
            h = holes(det(n, inpaint(im0, g))); cx, cy = centre(g); s = max(g[3] - g[1], g[4] - g[2], 20)
            per[g[0]][1] += 1
            if h is None or not h:
                if h is None: elsewhere += 1
                else: missed += 1
                continue
            if any(c == g[0] and np.hypot(x - cx, y - cy) < 1.5 * s for c, x, y in h): caught += 1; per[g[0]][0] += 1
            else: elsewhere += 1
    tot = caught + elsewhere + missed
    print(f'E. one part painted over on {len(good)} good photos: BAD with ring at that place {P(caught, tot)}, BAD but ring elsewhere / no lamp {elsewhere}, said GOOD {missed}')
    print('   ' + ' | '.join(f'{NAMES[k]} {P(*per[k])}' for k in range(4)), flush=True)

    # F
    res = {'both swapped': [0, 0], 'round washer in oval place': [0, 0], 'oval washer in round place': [0, 0]}
    for n in good:
        bx = boxes2(n); o = next(b for b in bx if b[0] == 0); r = next(b for b in bx if b[0] == 1)
        im0 = img(n); co, cr = cut(im0, o), cut(im0, r)
        base = inpaint(inpaint(im0, o), r)
        cases = {'both swapped': [(cr, centre(o)), (co, centre(r))],
                 'round washer in oval place': [(cr, centre(o))],
                 'oval washer in round place': [(co, centre(r))]}
        for k, ps in cases.items():
            x = base.copy()
            if not all(paste(x, c, *p) for c, p in ps): continue
            res[k][1] += 1; res[k][0] += not is_good(det(n, x))
    print('F. washer swaps pasted on good photos: flagged BAD ' + ' | '.join(f'{k} {P(*v)}' for k, v in res.items()))

if __name__ == '__main__':
    main()
