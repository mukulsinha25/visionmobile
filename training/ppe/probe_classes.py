import json, random
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
S = Path("data/sh17_raw/SH17-dataset-1/train")
d = json.load(open(S / "_annotations.coco.json"))
name = {c["id"]: c["name"] for c in d["categories"]}
imgs = {i["id"]: i for i in d["images"]}
by = {}
for a in d["annotations"]: by.setdefault(name[a["category_id"]], []).append(a)
random.seed(0)
sheet = Image.new("RGB", (8 * 110, 17 * 130), "black"); dr = ImageDraw.Draw(sheet)
for r, k in enumerate(sorted(by, key=lambda x: int(x) if x.isdigit() else -1)):
    if not k.isdigit(): continue
    anns = by[k]; ws = [a["bbox"][2] * a["bbox"][3] for a in anns]
    print(k, len(anns), "median area", sorted(ws)[len(ws) // 2])
    big = [a for a in anns if a["bbox"][2] > 25 and a["bbox"][3] > 25]
    dr.text((2, r * 130 + 2), f"class {k}", fill="yellow")
    for c, a in enumerate(random.sample(big, min(7, len(big)))):
        x, y, w, h = a["bbox"]
        im = Image.open(S / imgs[a["image_id"]]["file_name"]).convert("RGB").crop((x, y, x + w, y + h)).resize((100, 100))
        sheet.paste(im, (c * 110 + 5, r * 130 + 16))
sheet.save("classes_probe.jpg")
