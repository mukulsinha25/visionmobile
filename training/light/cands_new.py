"""candidates.py step 1 for the new production-line photos only (does not touch the existing G*/B* candidate files).
Also writes the current model's boxes (data/pre.json) on the same preview, so the labels can reuse them."""
import json, cv2, numpy as np
from candidates import load, candidates, OUT
from new_photos import NEW
pre = json.load(open('data/pre.json'))
for name, p in NEW.items():
    bgr = load(p); c = candidates(bgr)
    vis = bgr.copy()
    for k, (x, y, w, h) in enumerate(c):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(vis, str(k), (x, max(12, y - 3)), 0, 0.6, (0, 0, 255), 2)
    json.dump({'path': p, 'boxes': c}, open(f'{OUT}/{name}.json', 'w'))
    cv2.imwrite(f'{OUT}/{name}.jpg', vis)
    print(name, len(c), 'candidates')
