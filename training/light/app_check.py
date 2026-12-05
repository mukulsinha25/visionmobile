"""Run public/models/light-parts-640.onnx exactly like the app (src/core/yolo.ts + src/modules/light): letterbox with gray 114,
per-class NMS at IoU 0.5, then count parts at the app's confidence. Frames are resized to 1280 px like a camera preview.

    ../switch/.venv/bin/python app_check.py [conf] [name-to-print-boxes]
"""
import json, sys, cv2, numpy as np, onnxruntime as ort
from labels import L
from candidates import load
S = 640
CONF = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
SHOW = sys.argv[2] if len(sys.argv) > 2 else None
sess = ort.InferenceSession('../../public/models/light-parts-640.onnx')


def prep(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); h, w = rgb.shape[:2]; k = min(S / w, S / h)
    nw, nh = round(w * k), round(h * k); c = np.full((S, S, 3), 114, np.uint8)
    px, py = (S - nw) // 2, (S - nh) // 2
    c[py:py + nh, px:px + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return c.transpose(2, 0, 1)[None].astype(np.float32) / 255


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def detect(x, conf, iou_thr=0.5):
    o = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    sc = o[4:]; cls = sc.argmax(0); best = sc.max(0); keep = best >= conf
    b = o[:4, keep].T; cls = cls[keep]; best = best[keep]
    dets = sorted([((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), int(c), float(s)) for (cx, cy, w, h), c, s in zip(b, cls, best)], key=lambda d: -d[2])
    kept = []
    for d in dets:
        if all(k[1] != d[1] or iou(k[0], d[0]) < iou_thr for k in kept): kept.append(d)
    # Same rule as dedupe() in src/modules/light: two boxes of one part type that share more than half of the smaller box are one part.
    out = []
    for d in kept:
        if all(k[1] != d[1] or overlap_small(k[0], d[0]) <= 0.5 for k in out): out.append(d)
    return out


def overlap_small(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) + 1e-9)


if __name__ == '__main__':
    right = 0
    for n in L:
        im = load(json.load(open(f'data/cands/{n}.json'))['path'])
        k = 1280 / max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k)
        d = detect(prep(im), CONF); cnt = [sum(1 for x in d if x[1] == c) for c in range(3)]
        good = cnt[0] >= 2 and cnt[1] >= 4 and cnt[2] >= 2
        want = n[0] != 'B'   # G* and N* (production line) are good lamps, B* bad
        right += good == want
        print(n, cnt, 'GOOD' if good else 'BAD', '' if good == want else '<-- wrong')
        if n == SHOW:
            for bb, c, s in d: print('   ', c, [round(v) for v in bb], round(s, 2))
    print(f'conf {CONF}: {right}/{len(L)} right')
