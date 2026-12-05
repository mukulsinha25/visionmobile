"""Run the current app model on the new photos like the app does, and draw the boxes for checking (data/pre_*.jpg)."""
import json, cv2, numpy as np
from app_check import detect, prep
from candidates import load
from new_photos import NEW, hand
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255)]
out, tiles = {}, []
for n, p in NEW.items():
    im = load(p)                                   # 1000 px long side, same copy the labels use
    k = 1280 / max(im.shape[:2]); big = cv2.resize(im, None, fx=k, fy=k)
    d = detect(prep(big), 0.3)
    # detect() gives boxes on the 640 px letterboxed input: undo the letterbox (as in app_check.prep), then the 1280 resize.
    h, w = big.shape[:2]; lk = min(640 / w, 640 / h); px, py = (640 - round(w * lk)) // 2, (640 - round(h * lk)) // 2
    to_im = lambda b: [round((b[0] - px) / lk / k), round((b[1] - py) / lk / k), round((b[2] - px) / lk / k), round((b[3] - py) / lk / k)]
    bx = [(c, *to_im(b), round(s, 2)) for b, c, s in d]
    out[n] = bx
    cnt = [sum(1 for b in bx if b[0] == c) for c in range(3)]
    print(n, hand(n).ljust(5), 'washer/cap/pin', cnt)
    vis = im.copy()
    for i, (c, x1, y1, x2, y2, s) in enumerate(bx):
        cv2.rectangle(vis, (x1, y1), (x2, y2), COL[c], 3); cv2.putText(vis, str(i), (x1, y1 - 4), 0, 0.8, COL[c], 2)
    cv2.putText(vis, f'{n} {hand(n)} w{cnt[0]} c{cnt[1]} p{cnt[2]}', (10, 40), 0, 1.2, (0, 0, 255), 3)
    t = np.full((700, 700, 3), 255, np.uint8); s = 700 / max(vis.shape[:2]); r = cv2.resize(vis, None, fx=s, fy=s)
    t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
json.dump(out, open('data/pre.json', 'w'), indent=1)
for i in range(0, len(tiles), 4):
    g = tiles[i:i + 4] + [np.full((700, 700, 3), 255, np.uint8)] * (4 - len(tiles[i:i + 4]))
    cv2.imwrite(f'data/pre_{i // 4}.jpg', np.vstack([np.hstack(g[:2]), np.hstack(g[2:])]))
