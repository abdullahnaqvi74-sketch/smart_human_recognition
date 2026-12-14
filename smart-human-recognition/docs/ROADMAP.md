# Development roadmap: 12 phases

Build the camera pipeline first, then identity and attendance, then pose and activity, and finish with the
database, dashboard and testing. Run each module on its own before joining it to the others.
The code for every phase is already in place - your job in each phase is to **run it, test it in your
setting, measure it, and improve it**.

## Foundation - weeks 1-2

### P1 Environment setup
- [ ] Create the virtual environment and install `requirements.txt` (see README)
- [ ] Run `python scripts/setup_project.py`
- [ ] Record your package versions: `pip freeze > reports/environment.txt`
- **Done when** the webcam opens from Python: `python scripts/check_camera.py`

### P2 Camera proof of concept - needs P1
- [ ] Try the built-in webcam and a USB webcam (`--source 1`)
- [ ] Record baseline FPS and CPU use from `check_camera.py`
- Code: `shr/camera/capture.py`

### P3 Person detection and tracking - needs P2
- [ ] `python scripts/run_live.py --no-face --no-pose --no-alerts --debug`
- [ ] Try `processing.inference_size` 640 / 480 / 320 and note FPS
- [ ] Test occlusion and two people crossing: do track IDs swap?
- Code: `shr/tracking/detector.py`

## Identity - weeks 2-3

### P4 Face enrolment and recognition - needs P2
- [ ] Enrol consenting volunteers in the dashboard (*Face enrolment*)
- [ ] Collect separate test photos in `data/face_eval/<person>/`
- [ ] Run `python scripts/evaluate_face_threshold.py` and update `face.match_threshold` / `review_threshold`
- **Done when** false matches and false rejections are measured
- Code: `shr/face/`, `app/views/enrollment.py`

### P5 Attendance - needs P4
- [ ] Create a session, open it, run the live view, close it
- [ ] Check: one record per student, late status, absent on close, correction with audit entry, export
- Code: `shr/services/attendance.py`, `app/views/attendance.py`

## Intelligence - weeks 4-7

### P6 Pose estimation - needs P2
- [ ] `python scripts/run_live.py --no-face --no-activity` and check the skeletons
- [ ] Compare `pose_landmarker_lite` and `_full` (`download_models.py --pose full`) for speed and quality
- Code: `shr/pose/estimator.py`, `shr/pose/features.py`

### P7 Activity model - needs P6
- [ ] Collect labelled clips: `python scripts/collect_activity_data.py --participant P01` (see DATA_COLLECTION.md)
- [ ] Explore the data: `notebooks/03_explore_activity_data.ipynb`
- [ ] Train: `python scripts/train_activity.py` (split by participant - never by adjacent frames)
- [ ] Read `reports/activity/`: which classes are confused? Collect more of those
- [ ] Only if needed: `python scripts/train_activity_lstm.py`
- Code: `shr/activity/`

### P8 Object detection - needs P2
- [ ] Test the pretrained detector on phones in your room (`run_live.py --debug`)
- [ ] If it misses too much: annotate or find a licensed dataset and fine-tune (`notebooks/02_...`)
- [ ] Measure precision, recall, mAP: `python scripts/evaluate_object_detector.py --data ...`
- Code: `shr/tracking/detector.py`

### P9 Behaviour review engine - needs P6, P8
- [ ] Turn on `processing.debug_overlay` and calibrate `alerts.yaw_threshold` / `pitch_down_threshold`
- [ ] Stage normal behaviour for 10+ minutes and count false alerts per hour
- [ ] Adjust `*_min_seconds` and `cooldown_seconds` to keep false alerts low
- Code: `shr/alerts/`

## Product - weeks 8-10

### P10 Database and dashboard - needs P5, P7, P9
- [ ] Create viewer, reviewer and admin accounts and check each sees the right pages
- [ ] Confirm writes never block the video (watch FPS while events are saved)
- Code: `shr/db/`, `shr/services/`, `app/`

### P11 Integration and optimisation - needs P3-P10
- [ ] `python scripts/run_live.py --headless --debug` and record per-stage timings
- [ ] Tune `face_every_n_frames`, `max_pose_people`, `inference_size`
- [ ] Test camera loss (unplug USB), missing landmarks (sit behind a desk), unknown faces
- Code: `shr/pipeline/`

### P12 Final validation - needs P11
- [ ] Run your test cases in the real camera setting (see EVALUATION.md)
- [ ] `python -m pytest` passes
- [ ] Record measured metrics and limitations; write the guide, report, slides; record the demo video
  (`run_live.py --record demo.mp4`)

## Suggested 10-week schedule

| Week | Goal | Main work |
|---|---|---|
| 1 | Webcam prototype | Environment, project structure, camera test |
| 2 | Live detection | Person detection, tracking, face pipeline |
| 3 | Attendance prototype | Enrolment and attendance database |
| 4 | Live skeleton overlay | Pose estimation, landmark extraction |
| 5 | Prepared dataset | Activity data collection and labelling |
| 6 | Activity classifier | Model training and evaluation |
| 7 | Event prototype | Object detection, behaviour review rules |
| 8 | Integrated interface | Dashboard and database integration |
| 9 | Stable prototype | End-to-end testing, optimisation |
| 10 | Final submission | Documentation, slides, demonstration |

For a solo project, drop some advanced modules (e.g. stairs, LSTM, fine-tuned phone detector) or stretch the timeline.
