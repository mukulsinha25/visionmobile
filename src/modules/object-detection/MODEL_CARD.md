# Object Detection

| | |
|---|---|
| Model | Ultralytics YOLO11n, COCO-pretrained, exported to ONNX (static 320x320, fp32) |
| File | `public/models/yolo11n-coco-320.onnx` (about 10.1 MB) |
| Source | https://github.com/ultralytics/ultralytics (`yolo11n.pt`), exported with `training/export_coco_yolo11n.py` |
| Dataset | COCO 2017 (train), https://cocodataset.org |
| License | AGPL-3.0 (Ultralytics). The whole repo is AGPL-3.0 because of this model. |
| Classes | The 80 COCO classes (see `labels.ts`) |
| Post-processing | Confidence 0.35, class-wise NMS at IoU 0.45, in JS |

## Accuracy
Ultralytics reports about 39.5 mAP50-95 for YOLO11n at 640 px on COCO val. This build runs at 320 px, so
expect noticeably lower accuracy, especially for small or distant objects. We have not yet measured
mAP at 320 px; that number will be added here.

## Speed
Not yet benchmarked on a mid-range Android phone. The target is 12–25 FPS with WebGPU and 4–9 FPS with WASM.
Measured values will be added after device testing.

## Known limitations
- COCO has no industrial classes (no helmets, pallets, tools beyond a few like scissors). It is a general-purpose demo.
- Small objects and objects far from the camera are often missed at 320 px.
- Accuracy drops in low light, motion blur, and unusual viewpoints.
- Not a safety system. Do not use it for safety-critical decisions.
