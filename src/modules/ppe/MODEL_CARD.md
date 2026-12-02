# PPE Compliance

| | |
|---|---|
| Models | YOLOv8n, YOLOv8s and YOLOv8m trained by the SH17 authors on all 17 SH17 classes, exported to ONNX (static 416x416). The user picks one on the card. |
| Files | `yolov8n-sh17-416.onnx` (12.2 MB, fp32), `yolov8s-sh17-416-fp16.onnx` (22.3 MB), `yolov8m-sh17-416-fp16.onnx` (51.8 MB). fp16 files store weights as float16 with float32 inputs and outputs. |
| Weights source | https://github.com/ahmadmughees/SH17dataset/releases (`yolo8n.pt`) |
| Dataset | SH17: 8,099 images, 17 classes (Ahmad & Rahimi, 2024), https://github.com/ahmadmughees/SH17dataset |
| License | Dataset: **CC BY-NC-SA 4.0 (non-commercial)**. Model code: AGPL-3.0 (Ultralytics). Do not use this module commercially without checking the dataset terms. |
| Classes used | person, helmet, safety-vest, gloves, glasses, face-mask (the other 11 SH17 classes are ignored in the browser) |
| Post-processing | Confidence 0.30, class-wise NMS at IoU 0.5, then a rule-based match of PPE to persons |

## How "Compliant / Missing" is decided
Each PPE box is assigned to the smallest person box that contains its center. Helmet, glasses and mask must also sit in the
upper 45% of that person box. A person is "Compliant" when every item the user marked as required (gear button) was found.
Gloves count as present if at least one glove is found on that person. The default requirement is helmet + vest.

## Violation photos
When a person is missing required PPE for about 0.7 s (3+ frames in a row), the app takes one high-resolution still (about 8 MP),
runs the detector again on that still, and saves one cropped photo per person in violation (up to 3 per still) in **PPE violations**.
Each person is photographed once while they stay in view; there is a 4 s pause between photos. It can be turned off in Settings.

Face framing: the same model's *face* and *head* classes locate the face in the still.
- Face at least 140 px and sharp: the photo shows the whole person (`Face clear`).
- Face smaller, or no face found: the photo is cropped to head and shoulders (`Zoomed on face` / `Face not clear`).
  This is a crop of the 8 MP photo (digital zoom). It cannot add detail the camera did not capture, and the app does not
  control the camera's optical zoom.
- Sharpness is the variance of the Laplacian of the face region. The cutoff (40) was chosen on 147 labelled faces from the
  test set: sharp faces scored 110 or more (10th percentile), the same faces blurred scored 13 or less.

People shorter than a quarter of the frame height are ignored for photos. In testing, the model reported "missing helmet" on
distant workers who were wearing hard hats, and a photo log of false violations would be misleading. Stand within a few meters.

Violation photos show identifiable people. Check your company policy and inform workers before using this feature.

## Accuracy (measured)
Scored with `training/ppe/eval_sh17_weights.py` on 810 test images, 6 classes only, from the original fp32 `.pt` weights:

| Model | mAP50 at 416 | mAP50 at 640 | Speed in headless desktop Chromium (WASM, 416) |
|---|---|---|---|
| YOLOv8n | 0.62 | 0.63 | about 12 FPS |
| YOLOv8s | 0.74 | 0.75 | about 4 FPS |
| YOLOv8m | 0.79 | 0.82 | about 1.4 FPS |

The fp16 files were not re-scored; they ran correctly in the browser. Phones will be slower than the desktop speeds above.
Per-class results for YOLOv8n at 416 px:

| Class | mAP50 at 416 | Test instances |
|---|---|---|
| person | 0.85 | 1536 |
| safety-vest | 0.66 | 60 |
| face-mask | 0.60 | 85 |
| helmet | 0.56 | 82 |
| gloves | 0.54 | 294 |
| glasses | 0.50 | 174 |

Helmet and vest have few test instances, so their numbers are noisy.
The test images come from a Roboflow re-export of SH17 that stretches every image to 640x640, so results on original photos or
live video may differ. We could not verify whether these test images were part of the authors' training set, so the numbers may be optimistic.
The authors report 58.0 mAP50 (all 17 classes) for this model on their own test split.

## Known limitations
- Recall on the test set was 0.53 (640 px), so about half of PPE items are missed. A "Compliant" label is not proof of compliance.
- Small or distant people and PPE (wide factory shots) are often missed. Stand within a few meters.
- Gloves, glasses and masks are the weakest classes. For safety decisions, require only helmet and vest.
- Training photos are mostly stock photography (Pexels), not your plant's lighting, uniforms or colors.
- Person-to-PPE matching is geometric and can mix up people who overlap.
- Not a safety system. Do not use it for enforcement or safety-critical decisions.

## Reproduce
`training/ppe/`: `download_sh17.py`, `convert_to_yolo.py` (our own 6-class fine-tune, not used in the shipped models),
`eval_sh17_weights.py`, `export_sh17.py <n|s|m> 416 [--fp16]`. We also started fine-tuning YOLO11n ourselves (`train_ppe.py`) but stopped it
at epoch 9 (mAP50 about 0.30) after the official weights scored 0.62.
