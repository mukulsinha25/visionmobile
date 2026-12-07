"""YOLO11 classification (GOOD / BAD) for the switch, sizes n and m, trained on the cut-out switch only.
    .venv/bin/python train_switch_cls.py cv  <n|m>     # 5-fold test: every photo is judged by a model that never saw it
    .venv/bin/python train_switch_cls.py final <n|m>  # train on all photos and export public/models/switch-cls-<n|m>-224.onnx
Input: switch_crop.cut_out (stand, fixture, background and orange glow blacked out), then GRAY (as 3 channels): the same switch
photographs purple on one camera and pink on another, so colour must not decide GOOD or BAD. Training copies are rotated by
0/90/180/270 degrees (the switch can lie any way round) and the good photos are repeated so both classes have similar counts.
Must match src/modules/switch-yolo (cut-out, gray, 224 px)."""
import glob, json, os, shutil, sys, random
import numpy as np
from PIL import Image, ImageOps
from ultralytics import YOLO
from switch_crop import cut_out
HERE = os.path.dirname(os.path.abspath(__file__))
GOOD, BAD = os.path.join(HERE, '../../Switch/Good_Switch'), os.path.join(HERE, '../../Switch/Bad_Switch_Parts')
D = os.path.join(HERE, 'data_cls')
OUT = os.path.join(HERE, '../../public/models')
IMG = 224; FOLDS = 5; SEED = 0
EPOCHS = {'n': 60, 'm': 40}
def photos():
    """[(name, label, gray cut-out)]; photos without a lit switch are skipped (the app shows 'No part in view' for those)."""
    out = []
    for label, d in (('good', GOOD), ('bad', BAD)):
        for p in sorted(glob.glob(d + '/*.jp*g')):
            c, _ = cut_out(ImageOps.exif_transpose(Image.open(p)).convert('RGB'))
            if c is None: print('  skipped (no lit switch):', os.path.basename(p)); continue
            out.append((os.path.basename(p), label, c.convert('L').convert('RGB')))
    return out
def groups(items):
    """Near-identical cut-outs (same part photographed twice) share a group, so they never end up on both sides of a test."""
    g = list(range(len(items))); f = [np.asarray(c.convert('L').resize((64, 64)), float) for _, _, c in items]
    for i in range(len(items)):
        for j in range(i):
            if items[i][1] == items[j][1] == 'bad' and np.abs(f[i] - f[j]).mean() < 3: g[i] = g[j]
    return g
def write(root, items, train):
    for _, lab, _ in items: os.makedirs(f'{root}/{"train" if train else "val"}/{lab}', exist_ok=True)
    n_good = sum(1 for x in items if x[1] == 'good'); n_bad = len(items) - n_good
    rep = {'good': max(1, round(n_bad / max(1, n_good))) if train else 1, 'bad': 1}
    for name, lab, im in items:
        stem = os.path.splitext(name)[0]
        for r in range(rep[lab]):
            for deg in ((0, 90, 180, 270) if train else (0,)):
                im.rotate(deg).save(f'{root}/{"train" if train else "val"}/{lab}/{stem}_r{deg}_{r}.png')
def train(root, size, name):
    m = YOLO(f'yolo11{size}-cls.pt')
    m.train(data=root, imgsz=IMG, epochs=EPOCHS[size], batch=16, device='mps', project=f'{D}/runs', name=name, exist_ok=True,
            fliplr=0.5, flipud=0.5, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, erasing=0.2, auto_augment='randaugment',
            patience=0, plots=False, verbose=False, seed=SEED, workers=0)
    return YOLO(f'{D}/runs/{name}/weights/last.pt')
def prob_bad(model, im):
    r = model.predict(im, imgsz=IMG, verbose=False, device='mps')[0]
    return float(r.probs.data[[k for k, v in r.names.items() if v == 'bad'][0]])
def cv(size):
    items = photos(); g = groups(items)
    ug = sorted(set(g)); random.Random(SEED).shuffle(ug)
    # stratified: deal good groups and bad groups round-robin over the folds
    fold_of = {}
    for lab in ('good', 'bad'):
        gl = [x for x in ug if items[g.index(x)][1] == lab]
        for k, x in enumerate(gl): fold_of[x] = k % FOLDS
    res = []
    for f in range(FOLDS):
        root = f'{D}/cv_{size}_{f}'; shutil.rmtree(root, ignore_errors=True)
        tr = [it for it, gi in zip(items, g) if fold_of[gi] != f]; te = [it for it, gi in zip(items, g) if fold_of[gi] == f]
        write(root, tr, True); write(root, te, False)
        model = train(root, size, f'cv_{size}_{f}')
        for name, lab, im in te:
            res.append((name, lab, [prob_bad(model, im.rotate(d)) for d in (0, 90, 180, 270)]))
        print(f'fold {f} done', flush=True)
    json.dump(res, open(f'{D}/cv_{size}.json', 'w'), indent=1)
    report(res, size)
def report(res, size):
    print(f'\n== YOLO11{size}-cls, 5-fold test (each photo judged by a model that never saw it), 4 rotations per photo')
    for thr in (0.3, 0.5, 0.7):
        g = [r for r in res if r[1] == 'good']; b = [r for r in res if r[1] == 'bad']
        gg = sum(p < thr for r in g for p in r[2]); bb = sum(p >= thr for r in b for p in r[2])
        print(f'  BAD when p(bad) >= {thr}: good switches judged GOOD {gg}/{4 * len(g)} | bad switches judged BAD {bb}/{4 * len(b)}')
    wrong = [(r[0], r[1], [round(p, 2) for p in r[2]]) for r in res if any((p >= 0.5) != (r[1] == 'bad') for p in r[2])]
    for w in wrong: print('   wrong at 0.5:', w)
def final(size):
    items = photos(); root = f'{D}/all_{size}'; shutil.rmtree(root, ignore_errors=True)
    write(root, items, True); write(root, items[:4], False)   # val split is required by ultralytics; not used for choosing
    model = train(root, size, f'all_{size}')
    p = model.export(format='onnx', imgsz=IMG, opset=17, simplify=True, dynamic=False)
    dst = os.path.join(OUT, f'switch-cls-{size}-{IMG}.onnx')
    if size == 'm':   # fp16 weights (float32 input/output) to halve the download
        import onnx
        from onnxconverter_common import float16
        onnx.save(float16.convert_float_to_float16(onnx.load(p), keep_io_types=True), dst)
    else: shutil.copy(p, dst)
    names = YOLO(f'{D}/runs/all_{size}/weights/last.pt').names
    meta = os.path.join(OUT, 'switch-cls-meta.json')
    m = json.load(open(meta)) if os.path.exists(meta) else {}
    m.update({'size': IMG, 'gray': True, 'classes': [names[k] for k in sorted(names)], size: {'bytes': os.path.getsize(dst)}})
    json.dump(m, open(meta, 'w'), indent=1)
    print('wrote', dst, os.path.getsize(dst), 'classes', m['classes'])
if __name__ == '__main__':
    {'cv': cv, 'final': final, 'report': lambda s: report(json.load(open(f'{D}/cv_{s}.json')), s)}[sys.argv[1]](sys.argv[2])
