"""Phone held higher (e.g. mounted at 5 ft): the lamp gets small in the frame. Held-out photos (cv fold models of train_light2)
are shrunk so the lamp spans a share of the frame width, then judged with the app's rule:
  now:   the whole 720x1280 portrait preview is letterboxed into the 640 px model input (what the app does today)
  crop:  the lamp area (1.4x the lamp) is cut from a higher-resolution frame and given to the model alone
         (needs a 'region' the lamp sits in; frame of 1080x1920 or 2160x3840)
    ../switch/.venv/bin/python sim_height.py"""
import cv2, numpy as np
import train_light2 as T
from labels2 import boxes2, truth_good
from validate_n import img, det, is_good, names, good, bad, P
def lamp_box(bx):
    xs = [b[1] for b in bx] + [b[3] for b in bx]; ys = [b[2] for b in bx] + [b[4] for b in bx]
    return min(xs), min(ys), max(xs), max(ys)
def shot(im, bx, frame_w, share, mode, seed):
    """Image the model gets: lamp `share` of a portrait frame `frame_w` wide (16:9)."""
    x1, y1, x2, y2 = lamp_box(bx); lw = (x2 - x1) * 1.15
    k = share * frame_w / lw
    small = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 0.6)
    small = cv2.imdecode(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], cv2.IMREAD_COLOR)
    cx, cy = (x1 + x2) / 2 * k, (y1 + y2) / 2 * k
    if mode == 'now':
        W, H = frame_w, frame_w * 16 // 9
        rng = np.random.default_rng(seed); ox, oy = rng.uniform(-0.15, 0.15) * W, rng.uniform(-0.15, 0.15) * H
        M = np.float32([[1, 0, W / 2 + ox - cx], [0, 1, H / 2 + oy - cy]])
        return cv2.warpAffine(small, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    side = max(x2 - x1, y2 - y1) * k * 1.4                     # square region around the lamp
    M = np.float32([[1, 0, side / 2 - cx], [0, 1, side / 2 - cy]])
    return cv2.warpAffine(small, M, (int(side), int(side)), borderMode=cv2.BORDER_REPLICATE)
if __name__ == '__main__':
    CASES = [('now, 720p preview', 720, 'now'), ('crop, 1080p frame', 1080, 'crop'), ('crop, 4K frame', 2160, 'crop')]
    SHARES = [0.9, 0.6, 0.45, 0.35, 0.25, 0.18]
    print('lamp width as share of the frame width (portrait) -> good lamps GOOD | bad lamps BAD')
    for label, fw, mode in CASES:
        print(label)
        for s in SHARES:
            g = b = 0
            for n in names:
                ok = is_good(det(n, shot(img(n), boxes2(n), fw, s, mode, hash(n) % 1000))) == truth_good(n)
                if truth_good(n): g += ok
                else: b += ok
            print(f'   lamp {s:.0%} of width ({int(s * fw)} px)  {P(g, len(good))} | {P(b, len(bad))}', flush=True)
