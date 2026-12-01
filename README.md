# VisionKit

Manufacturing vision AI that runs entirely in your phone's browser. No video or images leave the device.

**Status:** build step 1 of 5. Landing page, camera screen (front/back), and the Object Detection module.

## Modules

| Module | Status | Accuracy |
|---|---|---|
| Object Detection (YOLO11n or YOLO11m, COCO; user chooses) | Ready | See [model card](src/modules/object-detection/MODEL_CARD.md). Not yet measured at 320 px. |
| PPE Compliance (YOLOv8 n/s/m, SH17; user chooses) | Beta | mAP50 0.62 (n), 0.74 (s), 0.79 (m) on 6 classes at 416 px. Misses many items; see [model card](src/modules/ppe/MODEL_CARD.md). **Dataset is non-commercial.** |

More modules are planned (Pose, Code Reader, Fire & Smoke, Surface Defect).

## Develop

    npm ci
    npm run dev       # http://localhost:5173 (camera needs HTTPS or localhost)
    npm run build

To re-export the model: `cd training && python -m venv .venv && .venv/bin/pip install ultralytics onnx onnxslim onnxruntime && .venv/bin/python export_coco.py n 320`

## Add a module
Create `src/modules/<name>/` implementing `VisionModule` (`load`, `infer`, `draw`, `metadata`) plus a `MODEL_CARD.md`, then add one entry to `src/core/registry.ts`.

## Deploy
Push to `main`. In the repo settings, set Pages source to "GitHub Actions". `.github/workflows/deploy.yml` builds and publishes.

## Known limitations
- Runs on WebGPU when available, otherwise WASM. iOS Safari before iOS 26 has no WebGPU, so expect lower FPS.
- WASM is single-threaded (GitHub Pages cannot send the headers threads require).
- Automatic input-resolution lowering is not implemented yet (planned for step 5).

## License
AGPL-3.0 (see `LICENSE`), because the models are from Ultralytics YOLO.
