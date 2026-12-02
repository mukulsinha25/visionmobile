# VisionKit

Manufacturing vision AI that runs entirely in your phone's browser. No video or images leave the device.

**Status:** build step 1 of 5. Landing page, camera screen (front/back), and the Object Detection module.

## Modules

| Module | Status | Accuracy |
|---|---|---|
| Object Detection (YOLO11m fp16, COCO) | Ready | See [model card](src/modules/object-detection/MODEL_CARD.md). Not yet measured at 320 px. |
| PPE Compliance (YOLOv8m, SH17) | Beta | mAP50 0.79 on 6 classes at 416 px (YOLOv8n and s scored 0.62 and 0.74; they are hidden in the app). Misses many items; see [model card](src/modules/ppe/MODEL_CARD.md). **Dataset is non-commercial.** |

More modules are planned (Pose, Code Reader, Fire & Smoke, Surface Defect).

## PPE violation photos
In PPE Compliance, when someone is missing required PPE for about a second, the app saves one photo of that person, cropped
tighter on the face when the face is small or not sharp. Photos are listed under **PPE violations** (CSV export, delete) and stay
on the device. People far from the camera are skipped because the detector is unreliable at that size. Turn it off in Settings.
These photos show identifiable people: check your company policy and inform workers first.

## Reject a part (photo + voice)
On any camera screen, **Reject part** opens a capture bar. The camera stays live, so the operator can take up to 6 photos (📸 Capture), remove any with ×, then tap **Details** to open a form: part number, defect reason,
quantity, station/line, operator and timestamp. "Add more photos" in the form goes back to the camera without losing what was typed. Tap the mic (or hold it) and speak in Hindi, English or mixed
(for example "part number 4521, scratch and dent, quantity 3, station 5, operator Ramesh"; several defect reasons can be selected); every field stays editable.
Defect photos are separate high-resolution stills (about 8 MP, never above 10 MP, roughly 1.5-3 MB each), taken with the back camera;
the live preview stays at 720p so detection stays fast. When the report is saved, the front camera takes a photo of the operator
(the app switches cameras for about 2 seconds and then back). If that photo cannot be taken, the app asks before saving without it.
Operator photos are personal data: check your company policy and get the operators' consent before using this on the shop floor.
Reports are stored on the device (IndexedDB) and listed under **Rejected parts**, where they can be exported as CSV or deleted.
Nothing is sent to a server; the planned ERP/tool integration is not built yet.

Voice limitations: it uses the browser's own speech service (Chrome: Google, Safari: Apple), so the audio is processed by them and it
needs internet. On iPhone it needs Siri & Dictation enabled. Accuracy on a noisy shop floor is not measured; use a headset or earbud
microphone and check the text it shows before saving.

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
- High-resolution stills depend on the browser: Chrome on Android uses the camera's photo mode; iOS Safari briefly requests a 4K (8.3 MP) stream. Browsers or cameras that cannot do either save the photo at preview resolution.

## License
AGPL-3.0 (see `LICENSE`), because the models are from Ultralytics YOLO.
