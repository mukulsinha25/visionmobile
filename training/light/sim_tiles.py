"""sim_twopass.py plus a tiled search: when pass 1 on the whole frame cannot place the lamp, the frame is split into a 2x3 grid
of overlapping tiles (each half the frame width, a third of its height plus overlap), the tile with the most parts gives the lamp."""
import train_light2 as T
from labels2 import boxes2, truth_good
from validate_n import img, det, is_good, names, good, bad, P
from sim_height import shot
import sim_twopass as S
def tiles(W, H, nx=2, ny=3, ov=0.25):
    tw, th = W / nx * (1 + ov), H / ny * (1 + ov)
    for i in range(nx):
        for j in range(ny):
            x = min(max(0, i * W / nx - tw * ov / 2), W - tw); y = min(max(0, j * H / ny - th * ov / 2), H - th)
            yield int(x), int(y), int(x + tw), int(y + th)
def search(n, frame):
    d, r = S.two_pass(n, frame)
    if r is not None or len(d) >= 4: return d, 'pass1'
    H, W = frame.shape[:2]; best = []
    for x1, y1, x2, y2 in tiles(W, H):
        t = S.det_conf(n, frame[y1:y2, x1:x2], S.LOCATE_CONF)
        t = [(k, a + x1, b + y1, c + x1, e + y1) for k, a, b, c, e in t]
        if len(t) > len(best): best = t
    r = S.roi_from(best, W, H)
    if r is None: return d, 'none'
    x1, y1, x2, y2 = r
    d2 = [(k, a + x1, b + y1, c + x1, e + y1) for k, a, b, c, e in det(n, frame[y1:y2, x1:x2])]
    r2 = S.roi_from(d2, W, H)
    if r2 is not None:
        x1, y1, x2, y2 = r2; d2 = [(k, a + x1, b + y1, c + x1, e + y1) for k, a, b, c, e in det(n, frame[y1:y2, x1:x2])]
    return d2, 'tiles'
print('two-pass + tiled search, 1080x1920 preview: good lamps GOOD | bad lamps BAD')
for s in (0.45, 0.35, 0.25, 0.18, 0.14):
    g = b = 0
    for n in names:
        d, how = search(n, shot(img(n), boxes2(n), 1080, s, 'now', hash(n) % 1000))
        ok = is_good(d) == truth_good(n)
        if truth_good(n): g += ok
        else: b += ok
    print(f'   lamp {s:.0%} of width  {P(g, len(good))} | {P(b, len(bad))}', flush=True)
