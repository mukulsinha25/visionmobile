"""Convert the SH17 Roboflow COCO export to a YOLO dataset with 6 PPE classes.
The Roboflow export uses its own numeric class names. Mapping verified by eye with probe_classes.py:
0 person, 1 ear, 2 helmet, 3 hands, 4 head, 5 medical-suit, 6 foot, 7 safety-suit, 8 safety-vest,
9 ear-muffs, 10 face, 11 face-guard, 12 face-mask (medical), 13 shoes, 14 tool, 15 glasses, 16 gloves
(This differs from the official sh17.yaml order, so do not reuse that file with this export.)
"""
import json, shutil
from pathlib import Path

SRC = Path("data/sh17_raw/SH17-dataset-1")
DST = Path("data/ppe_yolo")
KEEP = {0: "person", 2: "helmet", 8: "vest", 16: "gloves", 15: "glasses", 12: "mask"}  # export class -> our name
NAMES = list(KEEP.values())
REMAP = {sh: i for i, sh in enumerate(KEEP)}

counts = {n: 0 for n in NAMES}
for split, out in [("train", "train"), ("valid", "val"), ("test", "test")]:
    d = json.load(open(SRC / split / "_annotations.coco.json"))
    cat_to_sh = {c["id"]: int(c["name"]) for c in d["categories"] if c["name"].isdigit()}
    by_img = {}
    for a in d["annotations"]:
        sh = cat_to_sh.get(a["category_id"])
        if sh in REMAP:
            by_img.setdefault(a["image_id"], []).append((REMAP[sh], a["bbox"]))
    (DST / "images" / out).mkdir(parents=True, exist_ok=True)
    (DST / "labels" / out).mkdir(parents=True, exist_ok=True)
    n = 0
    for im in d["images"]:
        src = SRC / split / im["file_name"]
        if not src.exists():
            continue
        W, H = im["width"], im["height"]
        lines = []
        for cls, (x, y, w, h) in by_img.get(im["id"], []):
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}")
            counts[NAMES[cls]] += 1
        shutil.copy(src, DST / "images" / out / im["file_name"])
        (DST / "labels" / out / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
        n += 1
    print(split, n, "images")
print("instances:", counts)
(DST / "ppe.yaml").write_text(
    f"path: {DST.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
)
