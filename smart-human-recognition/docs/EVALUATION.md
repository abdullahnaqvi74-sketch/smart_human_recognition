# Evaluation guide (Phase 12)

Report measured numbers from **your** camera setting, and say how they were measured.
Never report results from synthetic data.

## What to measure and how

| Module | Metric | How |
|---|---|---|
| Camera | FPS, CPU % | `python scripts/check_camera.py` |
| Whole pipeline | FPS and ms per stage | `python scripts/run_live.py --headless --debug --source test_clip.mp4` |
| Tracking | ID switches when people cross / are hidden | count by hand on 3-5 recorded clips |
| Face recognition | FMR, FNMR, EER, chosen thresholds | `python scripts/evaluate_face_threshold.py` |
| Attendance | correct / wrong / missed records per session | compare with a manual register for 2-3 sessions |
| Activity | accuracy, macro F1, per-class precision/recall, confusion matrix | `python scripts/train_activity.py` -> `reports/activity/` |
| Objects | precision, recall, mAP50, mAP50-95 | `python scripts/evaluate_object_detector.py --data ...` |
| Review engine | false alerts per hour of normal behaviour; detection of staged events | staged test sessions |
| Software | automated tests | `python -m pytest` |

## Results table templates

**Face recognition** (N people, M images, camera, lighting)

| Threshold | FMR | FNMR | Notes |
|---|---|---|---|
| review = 0.xx | | | |
| match = 0.xx | | | |

**Activity** (split by participant; test participants: ...)

| Model | Accuracy | Macro F1 | Worst class |
|---|---|---|---|
| Random Forest | | | |
| SVM | | | |
| LSTM (optional) | | | |

**Speed** (laptop CPU/GPU, resolution, inference size)

| Configuration | FPS | detect ms | face ms | pose ms |
|---|---|---|---|---|
| all modules | | | | |
| no pose | | | | |

**Review engine** (minutes of normal behaviour: ...)

| Indicator | Staged events | Flagged | False alerts / hour |
|---|---|---|---|
| phone visible | | | |
| head turned | | | |
| head down | | | |
| hand raised | | | |
| leaning | | | |
| hands out of view | | | |
| another person very close | | | |
| seat left empty | | | |

## Test cases to run in the real room

1. Enrolled student walks in -> marked present once (not twice).
2. Enrolled student arrives after the late threshold -> marked late.
3. Non-enrolled person -> shown as Unknown; review item after the set time; no attendance record.
4. Two similar-looking people -> no automatic match (needs review) or correct match; never the wrong record.
5. Photo of an enrolled student held to the camera -> note the result (motivates liveness, EXTENDING #1).
6. Camera unplugged during a session -> app reports it and recovers when restarted.
7. Person sits behind a desk (legs hidden) -> no crash; activity uncertain or sitting.
8. Admin corrects a record -> reason required; audit log entry present.
9. Session closed -> absent students marked; export opens in Excel.
10. Retention purge -> old review items and snapshots removed; attendance kept.

## Limitations to state honestly

* Single camera, controlled lighting, small number of participants.
* Thresholds were tuned on a small group; error rates will differ for other people and rooms.
* Head orientation is a rough ratio, not a true angle.
* Stair direction needs a camera view that shows the climb.
* Not production-grade biometric security (see ETHICS_AND_PRIVACY.md).
