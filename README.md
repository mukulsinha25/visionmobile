# VisionKit

Manufacturing vision AI that runs entirely in your phone's browser. No video or images leave the device.

**Status:** build step 1 of 5. Landing page, camera screen (front/back), and the Object Detection module.

## Modules

| Module | Status | Accuracy |
|---|---|---|
| Object Detection (YOLO11m fp16, COCO) | Ready | See [model card](src/modules/object-detection/MODEL_CARD.md). Not yet measured at 320 px. |
| PPE Compliance (YOLOv8m, SH17) | Beta | mAP50 0.79 on 6 classes at 416 px (YOLOv8n and s scored 0.62 and 0.74; they are hidden in the app). Misses many items; see [model card](src/modules/ppe/MODEL_CARD.md). **Dataset is non-commercial.** |
| Switch parts (anomaly detection, ResNet18) | Beta | Learns only from photos of good parts; see below. |
| Light (YOLO11n, 3 part types) | Beta | 23/23 lamps right in 3-fold cross-validation on 23 photos; see below. |

More modules are planned (Pose, Code Reader, Fire & Smoke, Surface Defect).

## PPE violation photos
In PPE Compliance, when someone is missing required PPE for about a second, the app saves one photo of that person, cropped
tighter on the face when the face is small or not sharp. Photos are listed under ☰ → **PPE violations** (CSV export, delete) and stay
on the device. People far from the camera are skipped because the detector is unreliable at that size. Turn it off in Settings.
These photos show identifiable people: check your company policy and inform workers first.

## Switch parts (good-only anomaly detection)
The model is trained only on photos of good parts (`Good_Switch`). Anything that does not look like them is flagged as bad, including defect types never seen before.
It is PatchCore style: a pretrained ResNet18 turns the middle square of the camera view into patch features, and each patch is compared with the nearest good patch (stored inside the ONNX file).
The score is the worst patch. Above the threshold the part is BAD, the differing area is outlined, and one high-resolution photo is saved under ☰ → **Flagged parts** → **Switch Rejection** (CSV export, delete).
Each bad part is photographed once; move or remove the part to re-arm. Frames are only judged when the part is held still and its purple glow is visible.
Use it with the phone fixed over the fixture and the part inside the dashed square. Settings has a sensitivity slider.
Rebuild after adding good photos: `cd training/switch && python3.11 -m venv .venv && .venv/bin/pip install torch torchvision onnx onnxruntime numpy pillow scikit-learn && .venv/bin/python build_switch.py <good_dir> <bad_dir>`.
The script prints leave-one-out scores of the good photos (the threshold is 1.15 x their maximum) and writes `public/models/switch-anomaly-320.onnx` and `switch-meta.json`.
Limits: built from 10 good photos (copies in the folder are skipped), so expect false alarms until more good photos (30+, varied position and lighting) are added. The 42 photos in `Bad_Switch_Parts` were taken by hand outside the fixture, so they cannot measure accuracy; re-check with bad parts photographed in the fixture. Small defects and a mirrored logo may score low because patches are matched without their position.

## Light (tail lamp parts check)
Shows the back of a tail lamp to the camera. A YOLO11n detector finds the **oval washer**, **round washer**, **grey caps** and **white pins**.
The lamp is GOOD when each part is at its own place: 1 oval washer, 1 round washer, 4 grey caps, 2 white pins. Otherwise it is BAD, the screen says what is missing, and one
high-resolution photo (parts marked, plus a plain copy) is saved under ☰ → **Flagged parts** → **Light Rejection** with the reason. The photo is checked again
before saving. Each bad lamp is photographed once; take it out of view to re-arm.
A missing part is marked with a red ring and "missing grey cap" (etc.) at the place where it should be, on screen and on the photo.
A washer in the other washer's place (round washer in the oval washer's place, or the other way round) is BAD and is shown as such.
The place comes from a layout of the 8 parts (one lamp of each hand, `src/modules/light/layout.json`, built by `training/light/train_light2.py layout`)
fitted to the parts that were found. With fewer than 4 parts found there is no fit; the app then only says what is missing.
**Phone on a stand (lamp small in the frame).** The Light cards ask for a 1080p preview. The app finds the lamp on the whole frame,
then runs the model again on the lamp area cut from the full-size frame (dashed box on screen), and follows it from frame to frame.
If the lamp is too small to find on the whole frame, it searches 6 overlapping tiles, one per frame; the last lamp area is remembered
for the next start. Simulated on held-out photos (`training/light/sim_twopass.py`, `sim_tiles.py`), good lamps passed / bad lamps caught
with the lamp at 45% of the frame width (a stand at about 5 ft): 95% / 100% (before: 40% / 100%); at 25%: 88% / 100%; at 18%: 31% / 100%.
Tested end to end in Chromium with a fake 1080x1920 camera (`make_stand_video.py`). Not yet tested with real stand photos.
Switch parts and Light reject automatically, so the manual **Reject part** button is hidden there. Settings: detector confidence (default 0.30) and auto-photo.
Accuracy: 3-fold cross-validation on 87 photos (38 good; 49 bad: missing grey caps, missing washers, and 4 with the round washer in the oval washer's place), each judged by a model that had not seen it,
plus 4 bad photos left out of training (a grey ring-shaped part on the round washer mount): 42/42 good lamps passed and 49/49 bad lamps caught at confidence 0.2, 0.3 and 0.4.
The good photos come from few lamps (one lamp shot 10 times in the last batch), so check it on the line. There are no photos of an oval washer in the round washer's place; that case was only tested on moved label boxes.
Defects other than a missing or swapped washer, grey cap or white pin (cracks, wrong bulb, wire colour) are not checked.
Retrain: labels are in `training/light/labels2.py` (first photos from `labels.py`, washers typed by `washer_types.py`; new photos drafted by `draft2.py`, checked with `check_labels2.py`);
`cd training/light && ../switch/.venv/bin/python train_light2.py cv` (cross-validation) and `... train_light2.py final` (writes `public/models/light-parts-640.onnx`; `SIZE=m` for the larger model); `export_check2.py` replays the app on the photos.
The photos (`Lighting/`) are not in git.

## Reject a part (photo + voice)
On any camera screen, **Reject part** opens a capture bar. The camera stays live, so the operator can take up to 6 photos (📸 Capture), remove any with ×, then tap **Details** to open a form: part number, defect reason,
quantity, station/line, operator and timestamp. "Add more photos" in the form goes back to the camera without losing what was typed. Tap the mic (or hold it) and speak in Hindi, English or mixed
(for example "part number 4521, scratch and dent, quantity 3, station 5, operator Ramesh"; several defect reasons can be selected); every field stays editable.
Defect photos are separate high-resolution stills (about 8 MP, never above 10 MP, roughly 1.5-3 MB each), taken with the back camera;
the live preview stays at 720p so detection stays fast. When the report is saved, the front camera takes a photo of the operator
(the app switches cameras for about 2 seconds and then back). If that photo cannot be taken, the app asks before saving without it.
Operator photos are personal data: check your company policy and get the operators' consent before using this on the shop floor.
Reports are stored on the device (IndexedDB) and listed under ☰ → **Object Rejection**, where they can be exported as CSV or deleted.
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
