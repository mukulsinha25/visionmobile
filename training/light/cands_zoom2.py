"""Zoomed version of cands_sheet2.py: the photo at 2x label scale, cropped to the lamp housing, candidate numbers drawn.
Two photos per sheet, data/cz2_<first>.jpg. Usage: cands_zoom2.py X11 X12 ..."""
import json, os, sys, cv2, numpy as np
from PIL import Image, ImageOps
from candidates import housing_mask, load
from new_photos2 import NEW2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
dr = json.load(open(f'{D}/draft2.json'))
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255)]
names = sys.argv[1:] or [n for n in NEW2 if n[0] == 'X']
Z = 2
def tile(n):
    c = json.load(open(f'{D}/cands/{n}.json'))
    small = load(c['path'])
    im = ImageOps.exif_transpose(Image.open(c['path'])).convert('RGB'); im.thumbnail((1000 * Z, 1000 * Z))
    im = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    m = housing_mask(small); ys, xs = np.nonzero(m)
    x0, y0, x1, y1 = max(0, xs.min() - 20), max(0, ys.min() - 20), xs.max() + 20, ys.max() + 20
    for cl, a, b, cc, d, s in dr[n]['det']:
        cv2.rectangle(im, (a * Z - 6, b * Z - 6), (cc * Z + 6, d * Z + 6), COL[cl], 2)
    for k, (x, y, w, h) in enumerate(c['boxes']):
        cv2.rectangle(im, (x * Z, y * Z), ((x + w) * Z, (y + h) * Z), (0, 255, 255), 2)
        p = (x * Z, max(20, y * Z - 5))
        cv2.putText(im, str(k), p, 0, 1.0, (0, 0, 0), 5); cv2.putText(im, str(k), p, 0, 1.0, (0, 255, 255), 2)
    crop = im[y0 * Z:y1 * Z, x0 * Z:x1 * Z]
    cv2.putText(crop, n, (10, 50), 0, 1.6, (0, 0, 255), 4)
    t = np.full((1100, 1100, 3), 255, np.uint8); s = 1100 / max(crop.shape[:2]); r = cv2.resize(crop, None, fx=s, fy=s)
    t[:r.shape[0], :r.shape[1]] = r
    return t
for i in range(0, len(names), 2):
    g = [tile(n) for n in names[i:i + 2]]
    g += [np.full((1100, 1100, 3), 255, np.uint8)] * (2 - len(g))
    cv2.imwrite(f'{D}/cz2_{names[i]}.jpg', np.hstack(g))
