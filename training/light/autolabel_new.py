"""Draft labels for the new photos: fit the 8-part lamp layout to the current model's washer/cap detections, then for each
layout spot take the nearest model box of that type, or else (white pins, which the model misses) the nearest bright blob from
candidates.py. Everything off the lamp is left unlabelled. Result: data/auto_new.json + data/auto_*.jpg for checking by eye."""
import json, cv2, numpy as np
from layout import fit_any, layout_of, REFS, apply
from candidates import load
from new_photos import NEW, hand
COL = [(0, 140, 255), (255, 255, 0), (255, 0, 255)]
layouts = [layout_of(r) for r in REFS]
pre = json.load(open('data/pre.json'))
out, tiles = {}, []
for n, p in NEW.items():
    det = [b for b in pre[n] if b[0] in (0, 1)]                      # washers and caps from the model
    found = [(c, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for c, x1, y1, x2, y2, s in det]
    best = fit_any(layouts, found)
    (hits, _), M, m, P, scale, li = best
    lay = layouts[li]
    cands = json.load(open(f'data/cands/{n}.json'))['boxes']
    labels, notes = [], []
    for s, f in m:
        cls = lay[s][0]; x, y = P[s]
        if f is not None:
            c, x1, y1, x2, y2, _sc = det[f]; labels.append([cls, x1, y1, x2, y2]); continue
        # not matched to a model box: nearest candidate blob within 0.25 layout units
        best_c = min(cands, key=lambda b: np.hypot(b[0] + b[2] / 2 - x, b[1] + b[3] / 2 - y), default=None)
        if best_c is not None and np.hypot(best_c[0] + best_c[2] / 2 - x, best_c[1] + best_c[3] / 2 - y) < 0.25 * scale:
            bx, by, bw, bh = best_c; labels.append([cls, bx, by, bx + bw, by + bh]); notes.append(f'{["washer","cap","pin"][cls]} from blob')
        else:
            notes.append(f'{["washer","cap","pin"][cls]} NOT FOUND near ({x:.0f},{y:.0f})')
    out[n] = {'labels': labels, 'notes': notes, 'matched_model': hits, 'layout': REFS[li]}
    cnt = [sum(1 for l in labels if l[0] == k) for k in range(3)]
    print(n, hand(n).ljust(5), 'layout', REFS[li], '| model boxes matched', hits, '| labels w/c/p', cnt, '|', '; '.join(notes))
    im = load(p)
    for k, (cls, x1, y1, x2, y2) in enumerate(labels): cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), COL[cls], 4)
    for s in range(len(lay)): cv2.circle(im, (int(P[s][0]), int(P[s][1])), 5, (0, 0, 255), -1)
    cv2.putText(im, f'{n} w{cnt[0]} c{cnt[1]} p{cnt[2]}', (10, 40), 0, 1.3, (0, 0, 255), 3)
    t = np.full((700, 700, 3), 255, np.uint8); k = 700 / max(im.shape[:2]); r = cv2.resize(im, None, fx=k, fy=k)
    t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
json.dump(out, open('data/auto_new.json', 'w'), indent=1)
for i in range(0, len(tiles), 4):
    g = tiles[i:i + 4] + [np.full((700, 700, 3), 255, np.uint8)] * (4 - len(tiles[i:i + 4]))
    cv2.imwrite(f'data/auto_{i // 4}.jpg', np.vstack([np.hstack(g[:2]), np.hstack(g[2:])]))
