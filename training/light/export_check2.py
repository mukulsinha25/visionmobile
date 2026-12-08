"""Run an exported ONNX model exactly like the app (letterbox, per-class NMS, dedupe; see app_check.py) on every photo and
apply train_light2.judge. This only checks the export and the app pipeline: the final model was trained on these photos.
    ../switch/.venv/bin/python export_check2.py [model.onnx]"""
import sys, cv2, numpy as np, onnxruntime as ort
MODEL = sys.argv[1] if len(sys.argv) > 1 else '../../public/models/light-parts-640.onnx'
sys.argv = sys.argv[:1]   # app_check reads its own arguments at import
import app_check as A
from labels2 import path2, names2, UNSURE, truth_good
from candidates import load
import train_light2 as T
A.sess = ort.InferenceSession(MODEL)
ok, wrong = 0, []
names = names2() + sorted(UNSURE)
for n in names:
    im = load(path2(n)); k = 1280 / max(im.shape[:2]); big = cv2.resize(im, None, fx=k, fy=k)
    d = A.detect(A.prep(big), 0.3)
    dets = [(c, *b) for b, c, s in d]
    _, lay_ok, miss = T.judge(dets)
    if lay_ok == truth_good(n): ok += 1
    else: wrong.append(f'{n}:{miss or "GOOD"}')
print(f'{ok}/{len(names)} right', wrong)
