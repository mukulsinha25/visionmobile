"""Export the official SH17 YOLOv8n weights to static-shape ONNX for the browser.
Usage: python export_sh17.py [imgsz]   (default 416). Weights: sh17_weights/yolo8n.pt, downloaded from
https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8n.pt
"""
import shutil, sys
from ultralytics import YOLO
imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 416
path = YOLO("sh17_weights/yolo8n.pt").export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
dst = f"../../public/models/yolov8n-sh17-{imgsz}.onnx"
shutil.copy(path, dst)
print("wrote", dst)
