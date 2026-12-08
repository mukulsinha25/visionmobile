"""Train the Light parts detector (washer, grey cap, white pin) and test the "count the parts" rule.

    ../switch/.venv/bin/python train_light.py cv      # 3-fold cross-validation: each photo is judged by a model that never saw it
    ../switch/.venv/bin/python train_light.py final   # train on all photos and export public/models/light-parts-640.onnx

A lamp is GOOD when the detector finds at least 2 washers, 4 grey caps and 2 white pins, otherwise BAD.
"""
import json, os, shutil, sys
import numpy as np
from ultralytics import YOLO
from labels import L, CLASSES, EXPECTED
from check_labels import boxes
from candidates import load
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
IMGSZ = 640
EPOCHS = int(os.environ.get('EPOCHS', 150))
# Model size: n (default, the live 'Light' model) or m (larger, for the 'Light N & M' card). SIZE=m ../switch/.venv/bin/python train_light.py final
SIZE = os.environ.get('SIZE', 'n')
TAG = '' if SIZE == 'n' else f'_{SIZE}'
# Folds keep near-duplicate shots of the same lamp together (G0-G2; B1-B5), so a test photo never has a twin in training.
# Production-line photos N*: consecutive shots (likely the same lamp) stay in one fold; each fold has right- and left-hand lamps.
FOLDS = [['G0', 'G1', 'G2', 'G9', 'B6', 'B7', 'B0', 'N1', 'N3', 'N4', 'N13', 'N14', 'N15'],
         ['G4', 'G5', 'G10', 'G11', 'B1', 'B2', 'B3', 'B4', 'B5', 'N5', 'N6', 'N8', 'N16', 'N17', 'N18'],
         ['G6', 'G7', 'G8', 'G12', 'G13', 'B8', 'B9', 'N9', 'N10', 'N11', 'N12', 'N19', 'N20', 'N21']]
assert sorted(sum(FOLDS, [])) == sorted(L)


def write_dataset(root, train, val):
    for split, names in (('train', train), ('val', val)):
        os.makedirs(f'{root}/images/{split}', exist_ok=True); os.makedirs(f'{root}/labels/{split}', exist_ok=True)
        for n in names:
            c, bx = boxes(n)
            im = load(c['path']); h, w = im.shape[:2]
            cv2.imwrite(f'{root}/images/{split}/{n}.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(f'{root}/labels/{split}/{n}.txt', 'w') as f:
                for k, x1, y1, x2, y2 in bx:
                    f.write(f'{k} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
    yml = f'{root}/data.yaml'
    open(yml, 'w').write(f'path: {root}\ntrain: images/train\nval: images/val\nnames: {json.dumps(CLASSES)}\n')
    return yml


def train(yml, name):
    m = YOLO(f'yolo11{SIZE}.pt')
    m.train(data=yml, imgsz=IMGSZ, epochs=EPOCHS, batch=8, device='mps', project=f'{D}/runs', name=name, exist_ok=True,
            degrees=180, flipud=0.5, fliplr=0.5, scale=0.5, translate=0.15, mosaic=1.0, hsv_v=0.4, hsv_s=0.4,
            close_mosaic=20, patience=0, plots=False, verbose=False, seed=0, workers=0)
    return f'{D}/runs/{name}/weights/last.pt'


def counts(model, path, conf):
    r = model.predict(path, imgsz=IMGSZ, conf=conf, iou=0.5, verbose=False, device='mps')[0]
    cls = r.boxes.cls.cpu().numpy().astype(int)
    return [int((cls == k).sum()) for k in range(3)]


def verdict(c):
    return 'GOOD' if all(c[k] >= EXPECTED[n] for k, n in enumerate(CLASSES)) else 'BAD'


def truth(n):
    return [len(x) for x in L[n]]


def cv():
    results = {}
    for i, test in enumerate(FOLDS):
        trainset = [n for n in L if n not in test]
        root = f'{D}/fold{i}{TAG}'; shutil.rmtree(root, ignore_errors=True)
        yml = write_dataset(root, trainset, test)
        w = train(yml, f'fold{i}{TAG}')
        m = YOLO(w)
        for n in test:
            results[n] = {str(conf): counts(m, f'{root}/images/val/{n}.jpg', conf) for conf in (0.15, 0.25, 0.35, 0.5)}
    json.dump(results, open(f'{D}/cv_results{TAG}.json', 'w'), indent=1)
    report(results)


def report(results):
    for conf in ('0.15', '0.25', '0.35', '0.5'):
        ok = 0; rows = []
        for n in L:
            c = results[n][conf]; t = truth(n)
            want = 'BAD' if n[0] == 'B' else 'GOOD'; got = verdict(c); ok += got == want
            exact = sum(min(a, b) for a, b in zip(c, t))
            rows.append(f'{n}:{got[0]}{"" if got == want else "!"}{c}')
        print(f'conf {conf}: {ok}/{len(L)} lamps right ·', ' '.join(rows))


def final():
    root = f'{D}/all{TAG}'; shutil.rmtree(root, ignore_errors=True)
    names = list(L)
    yml = write_dataset(root, names, names)
    w = train(yml, f'all{TAG}')
    p = YOLO(w).export(format='onnx', imgsz=IMGSZ, opset=17, simplify=True, dynamic=False)
    if SIZE == 'n':
        dst = os.path.join(HERE, f'../../public/models/light-parts-{IMGSZ}.onnx'); shutil.copy(p, dst)
    else:   # fp16 weights, float32 input/output: half the download
        import onnx
        from onnxconverter_common import float16
        dst = os.path.join(HERE, f'../../public/models/light-parts-{IMGSZ}-{SIZE}-fp16.onnx')
        mdl = float16.convert_float_to_float16(onnx.load(p), keep_io_types=True, op_block_list=['Resize'])
        del mdl.graph.value_info[:]   # stale fp16 type hints break Resize casts; ORT re-infers shapes
        onnx.save(mdl, dst)
    print('wrote', dst, os.path.getsize(dst))


if __name__ == '__main__':
    {'cv': cv, 'final': final, 'report': lambda: report(json.load(open(f'{D}/cv_results{TAG}.json')))}[sys.argv[1]]()
