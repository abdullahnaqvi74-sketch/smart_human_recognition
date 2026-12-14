---
paths:
  - "smart-human-recognition/shr/activity/**"
  - "smart-human-recognition/shr/pose/features.py"
  - "smart-human-recognition/scripts/train_*.py"
  - "smart-human-recognition/scripts/collect_activity_data.py"
  - "smart-human-recognition/scripts/evaluate_*.py"
  - "smart-human-recognition/scripts/make_synthetic_activity_data.py"
  - "smart-human-recognition/notebooks/**"
---

# Activity model and evaluation rules

- **Train/live parity.** The saved bundle stores `window_size`, `stride`, `sample_rate_hz`,
  `min_visibility`, `max_missing_ratio` and `feature_version`. The live pipeline uses the bundle's values.
  Any new preprocessing parameter goes into the bundle too.
- **Features.** If you change `pose/features.py` (count, order, normalisation), bump `FEATURE_VERSION`,
  update the feature count in `docs/ARCHITECTURE.md`, and tell the user that existing models must be
  retrained. Features stay scale- and rate-invariant (divide by torso length, use per-second rates).
- **No leakage.** Split by participant (`GroupShuffleSplit` on participant ID). Never split adjacent
  windows of one clip across train and test. Any new model type uses the same split for comparison.
- **Synthetic data** (`shr/activity/synthetic.py`) exists only to test code paths. Never present its
  metrics as results, and keep it out of `data/activity/raw/`.
- **Honest reporting.** Report per-class precision/recall/F1 and the confusion matrix, not only accuracy.
  Write outputs to `reports/`. Do not tune on the test split.
  - RF/SVM (`shr/activity/train.py`) already does this: `reports/activity/activity_report.json` and
    `confusion_matrix_*.png`.
  - The LSTM (`train_lstm`) picks its best epoch on a **validation** split, grouped by participant and taken
    from the training people only. The test set is scored once, at the end. Its summary returns
    `fit_groups`, `val_groups` and `test_groups`, which must not overlap. It still reports only accuracy and
    macro F1 and writes nothing to `reports/`. Adding a per-class report there would be a welcome improvement.
- **LSTM interface.** Sequence models implement `predict(lms, times) -> (label, prob) | None` and the
  `window_size` / `stride` / `sample_rate_hz` attributes, so the pipeline treats them like the sklearn
  classifier. Import torch lazily (`_torch()` in `lstm.py`). It is installed anyway as a dependency of
  ultralytics, but the activity code must not need it unless a `.pt` model is used.
- **Notebooks** must never carry face images, snapshots or personal video to Colab:
  - Notebook 01 asks for a zip of the whole project. Tell the user to zip it **without** `data/`, `.env` and
    `models/`, and to upload landmark CSVs (`activity_raw.zip`) separately.
  - Notebook 02 uploads a phone **image** dataset. That is fine for licensed object images, but never for
    pictures of enrolled people.
  - Do not add cells that mount or upload `data/face_eval/`, `data/snapshots/` or `.env`.
- **Overwrites:**
  - `scripts/train_activity.py` overwrites `models/activity_classifier.joblib`.
  - `scripts/train_activity_lstm.py` overwrites `models/activity_lstm.pt`. To use that model, set
    `models.activity_classifier` to the `.pt` path.

  Before running either, say what it overwrites and suggest a backup.
