# Object Detection

| | |
|---|---|
| Models | Ultralytics YOLO11n and YOLO11m, COCO-pretrained, exported to ONNX (static 320x320). The user picks one on the card. |
| Files | `yolo11n-coco-320.onnx` (10.6 MB, fp32), `yolo11m-coco-320-fp16.onnx` (40.3 MB, fp16 weights, fp32 I/O), `yolo11m-coco-320.onnx` (80.5 MB, fp32) in `public/models/` |
| Source | https://github.com/ultralytics/ultralytics (`yolo11n.pt`), exported with `training/export_coco.py` |
| Dataset | COCO 2017 (train), https://cocodataset.org |
| License | AGPL-3.0 (Ultralytics). The whole repo is AGPL-3.0 because of this model. |
| Classes | The 80 COCO classes (see `labels.ts`) |
| Post-processing | Confidence 0.35, class-wise NMS at IoU 0.45, in JS |

## Accuracy
Ultralytics reports about 39.5 mAP50-95 (n) and 51.5 (m) at 640 px on COCO val. This build runs at 320 px, so
expect noticeably lower accuracy, especially for small or distant objects. We have not yet measured
mAP at 320 px; that number will be added here.

## Speed
Not yet benchmarked on a phone. In headless desktop Chromium on WASM, n ran at about 14 FPS and m at about 3 FPS, so expect m to be several times slower than n on a phone.
The fp16 medium model fell back from WebGPU to WASM in our test.
Nano target: The target is 12–25 FPS with WebGPU and 4–9 FPS with WASM.
Measured values will be added after device testing.

## Known limitations
- COCO has no industrial classes (no helmets, pallets, tools beyond a few like scissors). It is a general-purpose demo.
- Small objects and objects far from the camera are often missed at 320 px.
- Accuracy drops in low light, motion blur, and unusual viewpoints.
- Not a safety system. Do not use it for safety-critical decisions.
