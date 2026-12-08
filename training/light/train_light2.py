"""Train the 4-class Light parts detector (oval washer, round washer, grey cap, white pin) and test it like the app.
    ../switch/.venv/bin/python train_light2.py cv       # 3-fold cv: each photo judged by a model that never saw it
    ../switch/.venv/bin/python train_light2.py final    # train on all photos, export public/models/light-parts-640.onnx
    SIZE=m ... final                                    # the larger model for the 'Light N & M' card (fp16)
    ../switch/.venv/bin/python train_light2.py layout   # write layout.json (4 classes) for the app
A lamp is GOOD when the fitted lamp layout finds every one of its 8 spots filled by the right part type (as in the app),
so a round washer in the oval washer's spot leaves the oval spot empty -> BAD. The simple count rule is reported as well.
"""
import json, os, shutil, sys
import numpy as np, cv2
from ultralytics import YOLO
from labels2 import boxes2, path2, names2, CLASSES2, EXPECTED2, UNSURE, truth_good
from train_light import FOLDS as OLD_FOLDS
from candidates import load
import layout as LY
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
IMGSZ = 640
EPOCHS = int(os.environ.get('EPOCHS', 150))
SIZE = os.environ.get('SIZE', 'n')
TAG = '4c' + ('' if SIZE == 'n' else f'_{SIZE}')
NAMES = names2()
# Second batch: the S* good photos are one lamp shot many times, so they stay in one fold. X* bad photos in blocks
# of consecutive shots.
S = [n for n in NAMES if n[0] == 'S']
X = [n for n in NAMES if n[0] == 'X']
xi = lambda n: int(n[1:])
FOLDS = [OLD_FOLDS[0] + [n for n in X if xi(n) <= 23],
         OLD_FOLDS[1] + S + [n for n in X if 24 <= xi(n) <= 36],
         OLD_FOLDS[2] + [n for n in X if xi(n) >= 37]]
assert sorted(sum(FOLDS, [])) == sorted(NAMES)
REFS = ['G0', 'G8']
def centers2(name):
    return [(k, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for k, x1, y1, x2, y2 in boxes2(name)]
def layout_of2(ref):
    c = centers2(ref); p = np.array([x[1:3] for x in c], float); mu = p.mean(0); r = np.sqrt(((p - mu) ** 2).sum(1).mean())
    return [(x[0], (x[1] - mu[0]) / r, (x[2] - mu[1]) / r) for x in c]
LAYOUTS = [layout_of2(r) for r in REFS]
def write_dataset(root, train, val):
    for split, names in (('train', train), ('val', val)):
        os.makedirs(f'{root}/images/{split}', exist_ok=True); os.makedirs(f'{root}/labels/{split}', exist_ok=True)
        for n in names:
            im = load(path2(n)); h, w = im.shape[:2]
            cv2.imwrite(f'{root}/images/{split}/{n}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(f'{root}/labels/{split}/{n}.txt', 'w') as f:
                for k, x1, y1, x2, y2 in boxes2(n):
                    f.write(f'{k} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
    yml = f'{root}/data.yaml'
    open(yml, 'w').write(f'path: {root}\ntrain: images/train\nval: images/val\nnames: {json.dumps(CLASSES2)}\n')
    return yml
def train(yml, name):
    m = YOLO(f'yolo11{SIZE}.pt')
    m.train(data=yml, imgsz=IMGSZ, epochs=EPOCHS, batch=8, device='mps', project=f'{D}/runs', name=name, exist_ok=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.5, translate=0.15, mosaic=1.0, hsv_v=0.4, hsv_s=0.4,
            close_mosaic=20, patience=0, plots=False, verbose=False, seed=0, workers=0)
    return f'{D}/runs/{name}/weights/last.pt'
def predict(model, im, conf):
    r = model.predict(im, imgsz=IMGSZ, conf=conf, iou=0.5, verbose=False, device='mps')[0]
    return [(int(c), *map(float, b)) for c, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy())]
def judge(dets):
    """(count verdict, layout verdict, what the layout says is missing)"""
    c = [sum(1 for d in dets if d[0] == k) for k in range(4)]
    count_ok = all(c[k] >= EXPECTED2[n] for k, n in enumerate(CLASSES2))
    found = [(k, (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1)) for k, x1, y1, x2, y2 in dets]
    if len(found) < 4: return count_ok, False, 'no lamp'
    b = LY.fit_any(LAYOUTS, found)
    if b is None or b[0][0] < 4: return count_ok, False, 'no fit'
    (_, _), M, m, P, scale, li = b
    miss = [CLASSES2[LAYOUTS[li][s][0]] for s, f in m if f is None]
    return count_ok, not miss, ','.join(miss)
def cv():
    results = {}
    for i, test in enumerate(FOLDS):
        trainset = [n for n in NAMES if n not in test]
        root = f'{D}/fold{i}_{TAG}'; shutil.rmtree(root, ignore_errors=True)
        yml = write_dataset(root, trainset, test)
        w = train(yml, f'fold{i}_{TAG}')
        m = YOLO(w)
        extra = sorted(UNSURE) if i == 0 else []   # unlabelled photos: judged by the fold-0 model (never trained on them)
        for n in test + extra:
            im = load(path2(n))
            results[n] = {str(conf): predict(m, im, conf) for conf in (0.2, 0.3, 0.4)}
        json.dump(results, open(f'{D}/cv_results_{TAG}.json', 'w'))
    report(results)
def report(results):
    for conf in ('0.2', '0.3', '0.4'):
        rows = {'good_ok': 0, 'good_n': 0, 'bad_ok': 0, 'bad_n': 0, 'cnt_ok': 0}
        wrong = []
        for n, r in results.items():
            cnt_ok, lay_ok, miss = judge(r[conf]); want = truth_good(n)
            rows['good_n' if want else 'bad_n'] += 1
            if lay_ok == want: rows['good_ok' if want else 'bad_ok'] += 1
            else: wrong.append(f'{n}:{"GOOD" if lay_ok else "BAD(" + miss + ")"}')
            rows['cnt_ok'] += cnt_ok == want
        print(f'conf {conf}: good lamps passed {rows["good_ok"]}/{rows["good_n"]}, bad lamps caught {rows["bad_ok"]}/{rows["bad_n"]}'
              f' (count rule: {rows["cnt_ok"]}/{len(results)} right) · wrong: {" ".join(wrong) or "-"}')
    swaps = ['X20', 'X26', 'X37', 'X40']
    for conf in ('0.3',):
        print('swapped washers @0.3:', ' '.join(f'{n}:{judge(results[n][conf])[2] or "GOOD!"}' for n in swaps if n in results))
def build_layout():
    out = {'inlier': LY.INLIER, 'layouts': [[{'cls': int(c), 'x': round(float(x), 4), 'y': round(float(y), 4)} for c, x, y in lay] for lay in LAYOUTS]}
    for p in (f'{D}/layout4.json', os.path.join(HERE, '../../src/modules/light/layout.json')):
        json.dump(out, open(p, 'w'), indent=1)
    print('layout spots', [[CLASSES2[c] for c, *_ in lay] for lay in LAYOUTS])
def final():
    root = f'{D}/all_{TAG}'; shutil.rmtree(root, ignore_errors=True)
    yml = write_dataset(root, NAMES, NAMES)
    w = train(yml, f'all_{TAG}')
    p = YOLO(w).export(format='onnx', imgsz=IMGSZ, opset=17, simplify=True, dynamic=False)
    if SIZE == 'n':
        dst = os.path.join(HERE, f'../../public/models/light-parts-{IMGSZ}.onnx'); shutil.copy(p, dst)
    else:
        import onnx
        from onnxconverter_common import float16
        dst = os.path.join(HERE, f'../../public/models/light-parts-{IMGSZ}-{SIZE}-fp16.onnx')
        mdl = float16.convert_float_to_float16(onnx.load(p), keep_io_types=True, op_block_list=['Resize'])
        del mdl.graph.value_info[:]
        onnx.save(mdl, dst)
    print('wrote', dst, os.path.getsize(dst))
if __name__ == '__main__':
    {'cv': cv, 'final': final, 'layout': build_layout,
     'report': lambda: report(json.load(open(f'{D}/cv_results_{TAG}.json')))}[sys.argv[1]]()
