"""Score the official SH17 YOLOv8n weights on our 810-image test split, on the 6 PPE classes only.
Builds a 17-class (official yaml order) copy of the test labels, then runs ultralytics val with classes filtered.
Usage: python eval_sh17_weights.py <weights.pt> [imgsz]
"""
import json, shutil, sys
from pathlib import Path
from ultralytics import YOLO

SRC = Path("data/sh17_raw/SH17-dataset-1/test")
DST = Path("data/sh17_eval17")
# Roboflow export class -> official sh17.yaml class id (see convert_to_yolo.py for how this was verified)
RF2OFFICIAL = {0: 0, 1: 1, 2: 10, 3: 11, 4: 12, 5: 13, 6: 6, 7: 15, 8: 16, 9: 2, 10: 3, 11: 4, 12: 5, 13: 14, 14: 7, 15: 8, 16: 9}
OFFICIAL_NAMES = ["person", "ear", "ear-mufs", "face", "face-guard", "face-mask", "foot", "tool", "glasses", "gloves",
                  "helmet", "hands", "head", "medical-suit", "shoes", "safety-suit", "safety-vest"]
PPE_IDS = [0, 10, 16, 9, 8, 5]  # person, helmet, vest, gloves, glasses, mask

if not DST.exists():
    (DST / "images/test").mkdir(parents=True)
    (DST / "labels/test").mkdir(parents=True)
    d = json.load(open(SRC / "_annotations.coco.json"))
    rf = {c["id"]: int(c["name"]) for c in d["categories"] if c["name"].isdigit()}
    anns = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    for im in d["images"]:
        W, H = im["width"], im["height"]
        lines = []
        for a in anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            lines.append(f"{RF2OFFICIAL[rf[a['category_id']]]} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        shutil.copy(SRC / im["file_name"], DST / "images/test" / im["file_name"])
        (DST / "labels/test" / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
    (DST / "eval17.yaml").write_text(
        f"path: {DST.resolve()}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(OFFICIAL_NAMES))
    )

weights = sys.argv[1]
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640
m = YOLO(weights)
r = m.val(data=str(DST / "eval17.yaml"), split="test", imgsz=imgsz, classes=PPE_IDS, device="mps", batch=16, plots=False, verbose=True)
print("RESULT mAP50 %.3f mAP50-95 %.3f (6 PPE classes, imgsz %d)" % (r.box.map50, r.box.map, imgsz))
for i, c in enumerate(r.box.ap_class_index):
    print("  %-12s mAP50 %.3f" % (OFFICIAL_NAMES[c], r.box.ap50[i]))
