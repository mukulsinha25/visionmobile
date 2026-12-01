"""Fine-tune YOLO11n on the 6-class PPE dataset (run convert_to_yolo.py first).
Usage: python train_ppe.py [epochs] [imgsz]     Resume an interrupted run: python train_ppe.py resume
"""
import sys
from ultralytics import YOLO

if len(sys.argv) > 1 and sys.argv[1] == "resume":
    YOLO("runs/ppe/yolo11n/weights/last.pt").train(resume=True)
    sys.exit()
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 40
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 512
YOLO("yolo11n.pt").train(
    data="data/ppe_yolo/ppe.yaml", epochs=epochs, imgsz=imgsz, batch=16, device="mps", workers=4,
    project="runs/ppe", name="yolo11n", exist_ok=True, patience=15, cos_lr=True, close_mosaic=5, plots=False,
)
