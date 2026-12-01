"""Draw converted labels on a few training images to eyeball the class mapping."""
import random
from pathlib import Path
from PIL import Image, ImageDraw
NAMES = ["person", "helmet", "vest", "gloves", "glasses", "mask"]
imgs = sorted(Path("data/ppe_yolo/images/train").glob("*.jpg"))
random.seed(1)
tiles = []
for p in random.sample(imgs, 6):
    im = Image.open(p).convert("RGB"); d = ImageDraw.Draw(im); W, H = im.size
    for l in (Path("data/ppe_yolo/labels/train") / (p.stem + ".txt")).read_text().split("\n"):
        if not l: continue
        c, cx, cy, w, h = l.split(); c = int(c); cx, cy, w, h = [float(v) for v in (cx, cy, w, h)]
        b = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
        d.rectangle(b, outline=["red", "yellow", "orange", "cyan", "lime", "magenta"][c], width=2); d.text((b[0] + 2, b[1] + 2), NAMES[c], fill="white")
    tiles.append(im.resize((420, 420)))
sheet = Image.new("RGB", (1260, 840))
for i, t in enumerate(tiles): sheet.paste(t, ((i % 3) * 420, (i // 3) * 420))
sheet.save("labels_check.jpg")
