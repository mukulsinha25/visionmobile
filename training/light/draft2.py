"""Draft labels for the second batch (new_photos2.py): candidate blobs (data/cands/<n>.json), the live model's boxes, and the
layout fit (washer spot 0 = oval, 1 = round). Each layout spot takes the nearest model box of its type, else the nearest blob.
Writes data/draft2.json and data/draft2_*.jpg (spots numbered, blob-filled spots marked '?') for checking by eye."""
import json, os, cv2, numpy as np
from candidates import load, candidates
from app_check import detect, prep
from layout import fit_any, layout_of, REFS
from new_photos2 import NEW2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255), (0, 220, 0)]   # oval, cap, pin, round
SPOT_NAME = lambda cls, s: ('oval' if s == 0 else 'round') if cls == 0 else ['', 'cap', 'pin'][cls]
layouts = [layout_of(r) for r in REFS]
out, tiles = {}, []
for n, p in NEW2.items():
    im = load(p)
    c = candidates(im)
    json.dump({'path': p, 'size': [im.shape[1], im.shape[0]], 'boxes': c}, open(f'{D}/cands/{n}.json', 'w'))
    k = 1280 / max(im.shape[:2]); big = cv2.resize(im, None, fx=k, fy=k)
    d = detect(prep(big), 0.3)
    h, w = big.shape[:2]; lk = min(640 / w, 640 / h); px, py = (640 - round(w * lk)) // 2, (640 - round(h * lk)) // 2
    det = [(cl, round((b[0] - px) / lk / k), round((b[1] - py) / lk / k), round((b[2] - px) / lk / k), round((b[3] - py) / lk / k), s) for b, cl, s in d]
    found = [(cl, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for cl, x1, y1, x2, y2, s in det if cl in (0, 1)]
    best = fit_any(layouts, found) if len(found) >= 3 else None
    labels, notes, spots = [], [], []
    if best:
        (hits, _), M, m, P, scale, li = best
        lay = layouts[li]
        wi = 0
        for s, f in m:
            cls = lay[s][0]; x, y = P[s]; name = SPOT_NAME(cls, s if cls == 0 else -1)
            spots.append((name, x, y))
            if f is not None:
                cl, x1, y1, x2, y2, _ = [b for b in det if b[0] in (0, 1)][f]
                labels.append([name, x1, y1, x2, y2, 'model']); continue
            # pins: the model has a pin class; take the nearest model pin box, else nearest blob
            pins = [b for b in det if b[0] == 2] if cls == 2 else []
            pool = [(b[1], b[2], b[3] - b[1], b[4] - b[2], 'model') for b in pins] + [(*b, 'blob') for b in c]
            bc = min(pool, key=lambda b: np.hypot(b[0] + b[2] / 2 - x, b[1] + b[3] / 2 - y), default=None)
            if bc and np.hypot(bc[0] + bc[2] / 2 - x, bc[1] + bc[3] / 2 - y) < 0.25 * scale:
                labels.append([name, bc[0], bc[1], bc[0] + bc[2], bc[1] + bc[3], bc[4]])
                if bc[4] == 'blob': notes.append(f'{name} from blob')
            else:
                notes.append(f'{name} NONE')
    out[n] = {'labels': labels, 'notes': notes, 'det': det}
    print(n.ljust(4), f'{len(labels)} labels |', '; '.join(notes))
    vis = im.copy()
    for i, (name, x1, y1, x2, y2, src) in enumerate(labels):
        col = COL[{'oval': 0, 'cap': 1, 'pin': 2, 'round': 3}[name]]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 3)
        cv2.putText(vis, f'{i}{"?" if src == "blob" else ""}', (int(x1), int(y1) - 4), 0, 0.9, col, 2)
    for name, x, y in spots:
        if not any(l[0] == name and abs((l[1] + l[3]) / 2 - x) + abs((l[2] + l[4]) / 2 - y) < 60 for l in labels):
            cv2.circle(vis, (int(x), int(y)), 30, (0, 0, 255), 3)
    cv2.putText(vis, n, (10, 45), 0, 1.5, (0, 0, 255), 4)
    t = np.full((800, 800, 3), 255, np.uint8); s = 800 / max(vis.shape[:2]); r = cv2.resize(vis, None, fx=s, fy=s)
    t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
json.dump(out, open(f'{D}/draft2.json', 'w'), indent=1)
for i in range(0, len(tiles), 4):
    g = tiles[i:i + 4] + [np.full((800, 800, 3), 255, np.uint8)] * (4 - len(tiles[i:i + 4]))
    cv2.imwrite(f'{D}/draft2_{i // 4}.jpg', np.vstack([np.hstack(g[:2]), np.hstack(g[2:])]))
