"""Numbered candidate blobs (yellow) and the live model's boxes (thin, by class) on the second-batch photos, 4 per sheet,
so each photo's parts can be picked by number: data/cs2_*.jpg. Usage: cands_sheet2.py X11 X12 ... (default: all X)."""
import json, os, sys, cv2, numpy as np
from candidates import load
from new_photos2 import NEW2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
dr = json.load(open(f'{D}/draft2.json'))
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255)]
names = sys.argv[1:] or [n for n in NEW2 if n[0] == 'X']
tiles = []
for n in names:
    c = json.load(open(f'{D}/cands/{n}.json'))
    im = load(c['path'])
    for cl, x1, y1, x2, y2, s in dr[n]['det']:
        cv2.rectangle(im, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), COL[cl], 2)
    for k, (x, y, w, h) in enumerate(c['boxes']):
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(im, str(k), (x, max(14, y - 3)), 0, 0.7, (0, 0, 0), 4); cv2.putText(im, str(k), (x, max(14, y - 3)), 0, 0.7, (0, 255, 255), 2)
    cv2.putText(im, n, (10, 45), 0, 1.5, (0, 0, 255), 4)
    t = np.full((1000, 1000, 3), 255, np.uint8); s = 1000 / max(im.shape[:2]); r = cv2.resize(im, None, fx=s, fy=s)
    t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
for i in range(0, len(tiles), 2):
    g = tiles[i:i + 2] + [np.full((1000, 1000, 3), 255, np.uint8)] * (2 - len(tiles[i:i + 2]))
    cv2.imwrite(f'{D}/cs2_{names[i]}.jpg', np.hstack(g))
print(len(tiles))
