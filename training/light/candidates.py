"""Step 1 of labeling: find bright, low-colour blobs on the lamp (washers, grey caps, white pins and other light parts)
and draw them numbered, so a person can say which number is which part. Writes data/cands/<name>.json and a preview .jpg."""
import glob, json, os, cv2, numpy as np
from PIL import Image, ImageOps
ROOT = os.path.join(os.path.dirname(__file__), '../../Lighting')
OUT = os.path.join(os.path.dirname(__file__), 'data/cands'); os.makedirs(OUT, exist_ok=True)
LONG = 1000


def load(p):
    im = ImageOps.exif_transpose(Image.open(p)).convert('RGB'); im.thumbnail((LONG, LONG))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def housing_mask(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    dark = (g < 70).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2: return np.ones_like(g, bool)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(m); cv2.drawContours(hull, cs, -1, 1, -1)
    return hull.astype(bool)


def candidates(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    light = ((v > 110) & (s < 110)).astype(np.uint8)
    light &= housing_mask(bgr).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(light)
    out = []
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if a < 60 or a > 12000 or max(w, hh) > 200 or max(w, hh) / max(1, min(w, hh)) > 3.5: continue
        out.append([int(x), int(y), int(w), int(hh)])
    return out


def main():
    paths = [(f'G{i}', p) for i, p in enumerate(sorted(glob.glob(os.path.join(ROOT, 'Good Light', '*.jp*g'))))] + \
            [(f'B{i}', p) for i, p in enumerate(sorted(glob.glob(os.path.join(ROOT, 'Bad Light', '*.jp*g'))))]
    for name, p in paths:
        bgr = load(p); c = candidates(bgr)
        vis = bgr.copy()
        for k, (x, y, w, h) in enumerate(c):
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(vis, str(k), (x, max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(f'{OUT}/{name}.jpg', vis)
        json.dump({'path': p, 'size': [bgr.shape[1], bgr.shape[0]], 'boxes': c}, open(f'{OUT}/{name}.json', 'w'))
        print(name, len(c))


if __name__ == '__main__':
    main()
