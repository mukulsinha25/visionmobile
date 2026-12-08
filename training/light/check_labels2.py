"""Draw labels2 on the second-batch photos (oval = orange, round = green, cap = cyan, pin = magenta): data/check2_*.jpg,
and print the part counts per photo."""
import os, sys, cv2, numpy as np
from labels2 import boxes2, path2, CLASSES2
from candidates import load
from new_photos2 import NEW2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
COL = [(0, 140, 255), (0, 220, 0), (255, 255, 0), (255, 0, 255)]
names = sys.argv[1:] or list(NEW2)
tiles = []
for n in names:
    bx = boxes2(n); c = [sum(1 for b in bx if b[0] == k) for k in range(4)]
    print(n, 'oval/round/cap/pin', c)
    im = load(path2(n))
    for k, x1, y1, x2, y2 in bx: cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), COL[k], 4)
    cv2.putText(im, f'{n} o{c[0]} r{c[1]} c{c[2]} p{c[3]}', (10, 45), 0, 1.4, (0, 0, 255), 4)
    t = np.full((600, 600, 3), 255, np.uint8); s = 600 / max(im.shape[:2]); r = cv2.resize(im, None, fx=s, fy=s)
    t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
for i in range(0, len(tiles), 9):
    g = tiles[i:i + 9] + [np.full((600, 600, 3), 255, np.uint8)] * (9 - len(tiles[i:i + 9]))
    cv2.imwrite(f'{D}/check2_{i // 9}.jpg', np.vstack([np.hstack(g[j:j + 3]) for j in (0, 3, 6)]))
