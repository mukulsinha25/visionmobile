# PPE Compliance

| | |
|---|---|
| Model | YOLOv8n trained by the SH17 authors on all 17 SH17 classes, exported to ONNX (static 416x416, fp32) |
| File | `public/models/yolov8n-sh17-416.onnx` (12.2 MB) |
| Weights source | https://github.com/ahmadmughees/SH17dataset/releases (`yolo8n.pt`) |
| Dataset | SH17: 8,099 images, 17 classes (Ahmad & Rahimi, 2024), https://github.com/ahmadmughees/SH17dataset |
| License | Dataset: **CC BY-NC-SA 4.0 (non-commercial)**. Model code: AGPL-3.0 (Ultralytics). Do not use this module commercially without checking the dataset terms. |
| Classes used | person, helmet, safety-vest, gloves, glasses, face-mask (the other 11 SH17 classes are ignored in the browser) |
| Post-processing | Confidence 0.30, class-wise NMS at IoU 0.5, then a rule-based match of PPE to persons |

## How "Compliant / Missing" is decided
Each PPE box is assigned to the smallest person box that contains its center. Helmet, glasses and mask must also sit in the
upper 45% of that person box. A person is "Compliant" when every item the user marked as required (gear button) was found.
Gloves count as present if at least one glove is found on that person. The default requirement is helmet + vest.

## Accuracy (measured)
Scored with `training/ppe/eval_sh17_weights.py` on 810 test images, 6 classes only, mAP50 at 416 px: **0.62** (mAP50-95 0.385).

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
`training/ppe/`: `download_sh17.py`, `convert_to_yolo.py` (our own 6-class fine-tune, not used in the shipped model),
`eval_sh17_weights.py`, `export_sh17.py`. We also started fine-tuning YOLO11n ourselves (`train_ppe.py`) but stopped it
at epoch 9 (mAP50 about 0.30) after the official weights scored 0.62.
