# models/

Model files are not stored in git. Get them with:

```bash
python scripts/download_models.py          # pretrained models
python scripts/train_activity.py           # your activity model
```

| File | What | Source |
|---|---|---|
| `yolo11n.pt` | person + object detector (COCO, includes "cell phone") | Ultralytics (AGPL-3.0) - auto-downloads if missing |
| `face_detection_yunet_2023mar.onnx` | face detector | OpenCV Zoo |
| `face_recognition_sface_2021dec.onnx` | face embeddings (128 numbers) | OpenCV Zoo |
| `pose_landmarker_lite.task` | 33 body landmarks (`_full` / `_heavy` are more accurate, slower) | MediaPipe |
| `activity_classifier.joblib` | your Random Forest / SVM activity model | `scripts/train_activity.py` |
| `activity_lstm.pt` (optional) | your LSTM activity model | `scripts/train_activity_lstm.py` |
| `phone_detector.pt` (optional) | your fine-tuned phone detector | `notebooks/02_finetune_phone_detector_colab.ipynb` |

Paths are set in `config/settings.yaml` under `models:`.
Only load `.joblib` / `.pt` files you trained yourself: these formats can run code when opened.
