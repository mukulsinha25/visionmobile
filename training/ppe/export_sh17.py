"""Export official SH17 weights to static-shape ONNX for the browser.
Usage: python export_sh17.py <n|s|m> [imgsz] [--fp16]      (default imgsz 416)
Weights: sh17_weights/yolo8<size>.pt from https://github.com/ahmadmughees/SH17dataset/releases/tag/v1
--fp16 stores weights as float16 but keeps float32 inputs/outputs (about half the file size).
"""
import shutil, sys
from ultralytics import YOLO
size = sys.argv[1]
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 416
fp16 = "--fp16" in sys.argv
path = YOLO(f"sh17_weights/yolo8{size}.pt").export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
dst = f"../../public/models/yolov8{size}-sh17-{imgsz}{'-fp16' if fp16 else ''}.onnx"
if fp16:
    import onnx
    from onnxconverter_common import float16
    m = float16.convert_float_to_float16(onnx.load(path), keep_io_types=True, op_block_list=["Resize"])
    del m.graph.value_info[:]  # stale fp16 type hints break Resize casts; ORT re-infers shapes
    onnx.save(m, dst)
else:
    shutil.copy(path, dst)
print("wrote", dst)
