"""Where each part should be: a layout of the 8 parts (from the good photos), fitted to the parts found in a frame.
A layout spot with no part found nearby is a missing part, and its position is where the app draws it.

    ../switch/.venv/bin/python layout.py          # build data/layout.json (also copied into src/modules/light/layout.json)
                                                  # and draw found/missing on every photo -> data/layout_*.jpg
The fit is a similarity transform (rotate, scale, shift, optional mirror for the other-hand lamp), found by trying every
pair of found parts against every pair of layout spots of the same type and keeping the one that explains the most parts.
Must match fitLayout() in src/modules/light/index.ts.
"""
import json, os, itertools, numpy as np, cv2
from labels import L, EXPECTED, CLASSES
from check_labels import boxes
from candidates import load
D = os.path.join(os.path.dirname(__file__), 'data')
LOOSE = 0.35    # radius for the rough first fit
INLIER = 0.22   # max distance (in layout units: RMS radius of the layout = 1) to count a part as "at this spot"


def centers(name):
    _, bx = boxes(name)
    return [(k, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for k, x1, y1, x2, y2 in bx]


def sim_from_pairs(a1, a2, b1, b2, mirror):
    """Transform M (2x3) mapping layout points a1->b1, a2->b2, mirrored first (x -> -x) if asked."""
    A1 = np.array([-a1[0], a1[1]]) if mirror else np.array(a1, float)
    A2 = np.array([-a2[0], a2[1]]) if mirror else np.array(a2, float)
    va, vb = A2 - A1, np.array(b2, float) - np.array(b1, float)
    na = np.hypot(*va)
    if na < 1e-6: return None
    s = np.hypot(*vb) / na; ang = np.arctan2(vb[1], vb[0]) - np.arctan2(va[1], va[0])
    R = s * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    if mirror: R = R @ np.diag([-1, 1])
    t = np.array(b1, float) - R @ np.array(a1, float)
    return np.hstack([R, t[:, None]])


def apply(M, p): return M[:, :2] @ np.asarray(p, float).T + M[:, 2:3]


def match(M, layout, found, scale, radius=None):
    """Greedy one-to-one match of layout spots to found parts of the same type. Returns list of (spot, found idx or None)."""
    P = apply(M, [l[1:3] for l in layout]).T
    pairs = sorted(((np.hypot(*(P[i] - found[j][1:3])), i, j) for i in range(len(layout)) for j in range(len(found))
                    if layout[i][0] == found[j][0]))
    used_i, used_j, m = set(), set(), {}
    for d, i, j in pairs:
        if d > (radius or INLIER) * scale or i in used_i or j in used_j: continue
        used_i.add(i); used_j.add(j); m[i] = j
    return [(i, m.get(i)) for i in range(len(layout))], P


def affine_lsq(src, dst):
    """Least-squares affine (2x3) mapping src points to dst points (handles tilt and mirror)."""
    A = np.hstack([np.asarray(src, float), np.ones((len(src), 1))])
    X, *_ = np.linalg.lstsq(A, np.asarray(dst, float), rcond=None)
    return X.T


def fit(layout, found):
    """Best transform of the layout onto the found parts: most matched parts, then smallest error.
    1) every pair of found parts vs every same-type pair of spots gives a rough similarity fit (loose radius);
    2) the best rough fits are refined with an affine fit on their matches (tight radius), twice."""
    rough = []
    for (i, j) in itertools.permutations(range(len(found)), 2):
        for (a, b) in itertools.permutations(range(len(layout)), 2):
            if layout[a][0] != found[i][0] or layout[b][0] != found[j][0]: continue
            for mir in (False, True):
                M = sim_from_pairs(layout[a][1:3], layout[b][1:3], found[i][1:3], found[j][1:3], mir)
                if M is None: continue
                scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
                if scale <= 0: continue
                m, _ = match(M, layout, found, scale, LOOSE)
                rough.append((sum(1 for _, f in m if f is not None), M, scale))
    rough.sort(key=lambda r: -r[0])
    best = None
    for hits0, M, scale in rough[:40]:
        for _ in range(3):
            m, P = match(M, layout, found, scale, LOOSE if _ == 0 else INLIER)
            pairs = [(s, f) for s, f in m if f is not None]
            if len(pairs) < 3: break
            M = affine_lsq([layout[s][1:3] for s, _f in pairs], [found[f][1:3] for _s, f in pairs])
            scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
        m, P = match(M, layout, found, scale, INLIER)
        hits = [(s, f) for s, f in m if f is not None]
        err = sum(np.hypot(*(P[s] - found[f][1:3])) for s, f in hits) / max(scale, 1e-9)
        key = (len(hits), -err)
        if best is None or key > best[0]: best = (key, M, m, P, scale)
    return best


REFS = ['G0', 'G8']   # one lamp of each kind; the tilt between flange and housing is too large for one layout to fit both


def layout_of(ref):
    c = centers(ref); p = np.array([x[1:3] for x in c], float); mu = p.mean(0); r = np.sqrt(((p - mu) ** 2).sum(1).mean())
    return [(x[0], (x[1] - mu[0]) / r, (x[2] - mu[1]) / r) for x in c]


def fit_any(layouts, found):
    """Fit every layout and keep the one that explains the most found parts (then the smallest error)."""
    best = None
    for li, lay in enumerate(layouts):
        b = fit(lay, found)
        if b and (best is None or b[0] > best[0]): best = (*b, li)
    return best


def build():
    layouts = [layout_of(r) for r in REFS]
    out = {'inlier': INLIER, 'layouts': [[{'cls': int(c), 'x': round(float(x), 4), 'y': round(float(y), 4)} for c, x, y in lay] for lay in layouts]}
    json.dump(out, open(f'{D}/layout.json', 'w'), indent=1)
    json.dump(out, open(os.path.join(os.path.dirname(__file__), '../../src/modules/light/layout.json'), 'w'), indent=1)
    return layouts


def check(layouts):
    tiles = []
    for n in L:
        f = centers(n)
        _, M, m, P, scale, li = fit_any(layouts, f); layout = layouts[li]
        im = load(json.load(open(f'{D}/cands/{n}.json'))['path'])
        miss = []
        for s, j in m:
            x, y = P[s]
            if j is None:
                miss.append(CLASSES[layout[s][0]])
                cv2.circle(im, (int(x), int(y)), int(scale * 0.12), (0, 0, 255), 5)
            else:
                cv2.circle(im, (int(x), int(y)), 6, (0, 255, 0), -1)
        cv2.putText(im, f'{n} missing: {", ".join(miss) or "-"}', (10, 40), 0, 1.1, (0, 0, 255), 3)
        t = np.full((500, 500, 3), 255, np.uint8); k = 500 / max(im.shape[:2]); r = cv2.resize(im, None, fx=k, fy=k)
        t[:r.shape[0], :r.shape[1]] = r; tiles.append(t)
        print(n, 'missing', miss)
    for i in range(0, len(tiles), 6):
        g = tiles[i:i + 6] + [np.full((500, 500, 3), 255, np.uint8)] * (6 - len(tiles[i:i + 6]))
        cv2.imwrite(f'{D}/layout_{i // 6}.jpg', np.vstack([np.hstack(g[:3]), np.hstack(g[3:])]))


if __name__ == '__main__':
    check(build())
