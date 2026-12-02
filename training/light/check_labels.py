"""Draw the labels on every photo (washer = orange, grey cap = cyan, white pin = magenta) into data/check_*.jpg sheets."""
import json, os, cv2, numpy as np
from labels import L, CLASSES
from candidates import load
D = os.path.join(os.path.dirname(__file__), 'data')
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255)]


def boxes(name):
    c = json.load(open(f'{D}/cands/{name}.json'))
    out = []
    for k, items in enumerate(L[name]):
        for it in items:
            if isinstance(it, int): x, y, w, h = c['boxes'][it]; out.append((k, x, y, x + w, y + h))
            else: out.append((k, *it))
    return c, out


if __name__ == '__main__':
    tiles = []
    for name in L:
        c, bx = boxes(name)
        im = load(c['path'])
        for k, x1, y1, x2, y2 in bx:
            cv2.rectangle(im, (x1, y1), (x2, y2), COL[k], 4)
        counts = [sum(1 for b in bx if b[0] == k) for k in range(3)]
        cv2.putText(im, f'{name} w{counts[0]} c{counts[1]} p{counts[2]}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
        t = np.full((500, 500, 3), 255, np.uint8); s = 500 / max(im.shape[:2]); r = cv2.resize(im, None, fx=s, fy=s)
        t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
    for i in range(0, len(tiles), 6):
        grp = tiles[i:i + 6] + [np.full((500, 500, 3), 255, np.uint8)] * (6 - len(tiles[i:i + 6]))
        cv2.imwrite(f'{D}/check_{i // 6}.jpg', np.vstack([np.hstack(grp[:3]), np.hstack(grp[3:])]))
