"""Export COCO-pretrained YOLO11n to a static-shape ONNX file for the browser.
Usage: python export_coco_yolo11n.py [imgsz]   (default 320)
"""
import shutil, sys
from ultralytics import YOLO

imgsz = int(sys.argv[1]) if len(sys.argv) > 1 else 320
path = YOLO("yolo11n.pt").export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
shutil.copy(path, f"../public/models/yolo11n-coco-{imgsz}.onnx")
print("wrote", f"../public/models/yolo11n-coco-{imgsz}.onnx")
