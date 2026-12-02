"""Show what the trained model finds on one photo: python debug_one.py B5 [weights] -> /tmp/<name>_pred.jpg"""
import json, sys, cv2
from ultralytics import YOLO
from candidates import load
name = sys.argv[1]
m = YOLO(sys.argv[2] if len(sys.argv) > 2 else 'data/runs/all/weights/last.pt')
im = load(json.load(open(f'data/cands/{name}.json'))['path'])
for sz in (1000, 1280):
    k = sz / max(im.shape[:2]); x = cv2.resize(im, None, fx=k, fy=k)
    r = m.predict(x, imgsz=640, conf=0.2, verbose=False)[0]
    print(sz, [(int(c), [round(v / k) for v in b], round(s, 2)) for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()) if c == 1])
r = m.predict(im, imgsz=640, conf=0.2, verbose=False)[0]
v = im.copy()
for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
    x1, y1, x2, y2 = map(int, b)
    cv2.rectangle(v, (x1, y1), (x2, y2), [(0, 140, 255), (255, 255, 0), (255, 0, 255)][int(c)], 3)
    cv2.putText(v, f'{s:.2f}', (x1, y1 - 4), 0, 0.6, (0, 0, 255), 2)
cv2.imwrite(f'/tmp/{name}_pred.jpg', v)
