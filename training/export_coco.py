"""Export a COCO-pretrained YOLO11 model to static-shape ONNX for the browser.
Usage: python export_coco.py <n|m> [imgsz] [--fp16]
fp16 stores weights as float16 but keeps float32 inputs/outputs.
"""
import shutil, sys
from ultralytics import YOLO

size = sys.argv[1]
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 320
fp16 = "--fp16" in sys.argv
path = YOLO(f"yolo11{size}.pt").export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False)
out = f"../public/models/yolo11{size}-coco-{imgsz}{'-fp16' if fp16 else ''}.onnx"
if fp16:
    import onnx
    from onnxconverter_common import float16
    m = float16.convert_float_to_float16(onnx.load(path), keep_io_types=True, op_block_list=["Resize"])
    del m.graph.value_info[:]  # stale fp16 type hints break Resize casts; ORT re-infers shapes
    onnx.save(m, out)
else:
    shutil.copy(path, out)
print("wrote", out)
