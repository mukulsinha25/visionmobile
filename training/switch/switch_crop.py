"""Cut the switch out of a photo: find the glowing part, crop a square around it, black out everything else
(fixture, wooden stand, table). Must match cutOut() in src/modules/anomaly/cutout.ts.

Steps (all on small grids so the phone can do it every frame):
 1. glow pixels on a copy with long side 160: purple to magenta, i.e. green is clearly the lowest channel,
    saturated and bright. Keep the largest blob and any blob at least 10% of its size (the switch).
 2. square crop around that blob plus 8% margin, resized to S x S.
 3. glow pixels again on an 80 x 80 copy of the crop; the switch blobs; close gaps of up to 4 cells; fill holes (the
    dark centre disc is enclosed by the glowing ring); grow 2 cells. Pixels outside this mask become black.
 4. inside the mask, black out warm pixels (orange/yellow light spill and wood seen through the edge): bright pixels whose
    green is above their blue. The switch itself is purple to magenta (blue above green), and its dark centre is not bright.
"""
import numpy as np
from PIL import Image
from scipy import ndimage

S = 320
FIND = 160   # long side of the copy used to find the switch
GRID = 80    # mask grid on the crop (4 px cells at 320)
MARGIN = 0.08
GROW = 2
CLOSE = 4
MIN_BLOB = 0.004  # blob must cover at least this share of the FIND copy, else "no part"
WARM_MIN = 90     # brightness (max channel) above which a pixel with green > blue counts as warm light, not switch


def warm(a):
    """a: H x W x 3 uint8 -> bool. Orange/yellow/beige: bright, and green above blue (the switch has blue above green)."""
    a = a.astype(np.int32); g, b = a[..., 1], a[..., 2]
    return (a.max(2) > WARM_MIN) & (g * 10 > b * 11)
def glow(a):
    """a: H x W x 3 uint8 -> bool. Glow from blue-purple to magenta, saturated and bright:
    blue-purple: b > 1.6 g and b >= 0.9 r;  magenta: r > 1.6 g and b > 1.6 g."""
    a = a.astype(np.int32); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = np.maximum(np.maximum(r, g), b); mn = np.minimum(np.minimum(r, g), b)
    hue = ((b * 10 > g * 16) & (b * 10 >= r * 9)) | ((r * 10 > g * 16) & (b * 10 > g * 16))
    return hue & (mx > 115) & ((mx - mn) * 100 > mx * 40)


KEEP = 0.1   # keep every blob at least this share of the largest (the stem can be separate from the octagon)


def largest(mask):
    """The switch: the largest glowing blob plus any blob at least KEEP of its size."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0: return mask & False
    sizes = np.asarray(ndimage.sum(mask, lab, range(1, n + 1)))
    keep = np.nonzero(sizes >= sizes.max() * KEEP)[0] + 1
    return np.isin(lab, keep)


def cut_out(im: Image.Image):
    """Returns (S x S RGB image with background black, (x, y, side) of the crop in the photo) or (None, None)."""
    W, H = im.size; k = FIND / max(W, H)
    small = np.asarray(im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.BILINEAR))
    blob = largest(glow(small))
    if blob.sum() < MIN_BLOB * blob.size: return None, None
    ys, xs = np.nonzero(blob)
    x0, x1, y0, y1 = xs.min() / k, (xs.max() + 1) / k, ys.min() / k, (ys.max() + 1) / k
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    crop = im.crop(tuple(round(v) for v in box)).resize((S, S), Image.BILINEAR)  # outside the photo -> black
    g = np.asarray(crop.resize((GRID, GRID), Image.BILINEAR))
    m = largest(glow(g))
    # close small gaps in the glowing ring (dilate then erode CLOSE cells), fill the enclosed centre, then grow GROW cells
    st = np.ones((3, 3), bool)
    pad = np.pad(m, CLOSE + 1)
    pad = ndimage.binary_erosion(ndimage.binary_dilation(pad, st, iterations=CLOSE), st, iterations=CLOSE, border_value=0)
    m = ndimage.binary_fill_holes(pad[CLOSE + 1:-CLOSE - 1, CLOSE + 1:-CLOSE - 1])
    m = ndimage.binary_dilation(m, st, iterations=GROW)
    full = np.kron(m, np.ones((S // GRID, S // GRID), bool))
    out = np.asarray(crop).copy(); out[~full | warm(out)] = 0
    return Image.fromarray(out), (box[0], box[1], side)
