"""Does the classifier judge the switch, or the camera? Held-out photos (5-fold models) are re-tested after making them look like
the other camera: GOOD photos made WhatsApp-like (downscaled, strong JPEG, slight blur); BAD photos made sharper/cleaner
(upscaled, sharpened, saved at high quality). A model that looks at the part should not change its answer."""
import io, json, sys, random, numpy as np
from PIL import Image, ImageFilter, ImageOps
from ultralytics import YOLO
import train_switch_cls as T
size = sys.argv[1]
items = T.photos(); g = T.groups(items); ug = sorted(set(g)); random.Random(T.SEED).shuffle(ug)
fold_of = {}
for lab in ('good', 'bad'):
    gl = [x for x in ug if items[g.index(x)][1] == lab]
    for k, x in enumerate(gl): fold_of[x] = k % T.FOLDS
def whatsapp(im):
    w, h = im.size; s = im.resize((w // 3, h // 3), Image.BILINEAR).filter(ImageFilter.GaussianBlur(0.8))
    b = io.BytesIO(); s.save(b, 'JPEG', quality=35); return Image.open(io.BytesIO(b.getvalue())).convert('RGB').resize((w, h), Image.BILINEAR)
def clean(im):
    b = io.BytesIO(); im.filter(ImageFilter.UnsharpMask(2, 120, 2)).save(b, 'JPEG', quality=97); return Image.open(io.BytesIO(b.getvalue())).convert('RGB')
res = {'good': [0, 0, 0], 'bad': [0, 0, 0]}   # [n, right as is, right after camera change]
for f in range(T.FOLDS):
    m = YOLO(f'{T.D}/runs/cv_{size}_{f}/weights/last.pt')
    for (name, lab, im), gi in zip(items, g):
        if fold_of[gi] != f: continue
        p0 = T.prob_bad(m, im); p1 = T.prob_bad(m, (whatsapp if lab == 'good' else clean)(im))
        r = res[lab]; r[0] += 1; r[1] += (p0 >= 0.5) == (lab == 'bad'); r[2] += (p1 >= 0.5) == (lab == 'bad')
print(f'YOLO11{size}-cls held-out: good photos right {res["good"][1]}/{res["good"][0]}, after making them WhatsApp-like {res["good"][2]}/{res["good"][0]}')
print(f'YOLO11{size}-cls held-out: bad photos right {res["bad"][1]}/{res["bad"][0]}, after making them sharper/cleaner {res["bad"][2]}/{res["bad"][0]}')
