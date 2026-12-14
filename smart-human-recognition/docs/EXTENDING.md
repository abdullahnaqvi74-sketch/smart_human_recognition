# What you can add next

Each idea says **what** it is, **where** to change the code, and how hard it is
(★ = an afternoon, ★★ = a few days, ★★★ = a week or more).
Always add a test in `tests/` for new logic, and update the ethics notes if you collect new kinds of data.

## Recognition and attendance

### 1. Liveness / anti-spoofing ★★
Stop someone holding up a photo of a classmate. Ideas: ask for a blink or head turn during enrolment and
check-in; or add a small anti-spoofing model (e.g. from OpenCV Zoo / Silent-Face).
**Where:** a new `shr/face/liveness.py`; call it in `Pipeline._update_faces` before `identity.observe`,
and only count a match as confirmed if the liveness check passes.

### 2. ArcFace or FaceNet embeddings ★★
Compare SFace with a stronger model (InsightFace ArcFace via ONNX). **Where:** a new class next to
`shr/face/embedder.py` with the same `model_name` and `embed(frame, face)`; choose it in
`Pipeline._build_face`. Templates store `model_name`, so re-enrol and pass `model_name` to
`StudentService.gallery_templates()`. Re-run `evaluate_face_threshold.py` - thresholds differ per model.

### 3. Timetable import ★
Create sessions automatically from a CSV timetable (name, room, group, start, end).
**Where:** a new `scripts/import_timetable.py` calling `services.attendance.create_session(...)`; optionally
open/close sessions automatically from the live loop when the clock passes start/end.

### 4. Student self-service and challenges ★★
The design says people can challenge records. Add a "student" role that sees only their own records and
can submit a challenge that lands in the review queue. **Where:** `shr/services/users.py` (new role),
a new `app/views/my_attendance.py`, `AlertService.create(alert_type="attendance_challenge", ...)`.

## Pose and activity

### 5. Hand-raise detection ★
Wrist above the nose for more than 1 s. **Where:** a rule in `shr/alerts/engine.py` or a new
`shr/pose/gestures.py` using `landmarks.LEFT_WRIST/RIGHT_WRIST/NOSE`; show it in `pipeline/overlay.py`.
Log it as a positive event (participation), not an alert.

### 6. Fall detection ★★
A fast drop of the hip centre followed by lying still. Add a "fallen/lying" activity class with staged
data, or a rule on `vertical_velocity_mean` + trunk lean. Raise a **high** priority item immediately.

### 7. YOLO-pose backend ★★
`yolo11n-pose.pt` gives boxes, track IDs and 17 keypoints in one call - much faster with many people.
**Where:** a `YoloPoseEstimator` that maps COCO keypoints to the 33-point layout (fill the rest with low
visibility). You must retrain the activity model on the new landmarks.

### 8. Better sequence models ★★★
Try a GRU, a 1-D CNN or a small Transformer in `shr/activity/lstm.py` (same `predict(lms, times)` interface).
Compare against Random Forest with the same participant split.

### 9. Anomaly detection ★★
The design mentions an "optional anomaly model". Train an `IsolationForest` on window features from normal
sessions; flag windows with a very low score as a **low** priority review item.
**Where:** `shr/alerts/anomaly.py`, called from `Pipeline._update_alerts`.

## Objects and zones

### 10. More objects ★
Add COCO classes to `detection.object_classes` (e.g. `"laptop"`, `"book"`, `"backpack"`). For new objects,
fine-tune with notebook 02.

### 11. Occupancy heatmap ★
Accumulate foot points per session into a 2-D histogram and show it as an image in `app/views/zones.py`.
Store only the aggregated grid, not per-person tracks.

### 12. Zone editor in the dashboard ★★
Click on a camera snapshot to draw lines/polygons (e.g. with `streamlit-drawable-canvas`) and save them to
`config/settings.yaml`.

## System

### 13. Notifications ★
Send high-priority review items to email or Microsoft Teams (incoming webhook).
**Where:** `shr/pipeline/writer.py` after `alerts.create(...)`, in a background thread; never send images.

### 14. REST API ★★
A FastAPI app (`api/main.py`) that reuses `shr.services.Services` for a mobile app or the college VLE.

### 15. Multi-camera ★★★
One `LiveSession` per camera (each in its own process), with a `camera_id` column on events.
Cross-camera re-identification is a research project in itself.

### 16. Faster inference ★★
Export YOLO to ONNX/OpenVINO (`model.export(format="openvino")`) and point `models.person_detector` to it.
Use `scripts/run_live.py --headless --debug` before and after to measure the gain.

### 17. Try YOLO26 ★
Newer Ultralytics models (e.g. `yolo26n.pt`) may be faster or more accurate. Change `models.person_detector`
and compare FPS and detection quality on your own clips.

### 18. Docker ★★
A `Dockerfile` for the dashboard (camera access in Docker is OS-specific; keep the live loop native).

## Privacy features (recommended)

### 19. Blur non-enrolled faces in snapshots ★
Before `_save_image` in `shr/pipeline/writer.py`, blur every face that is not the flagged person.

### 20. Automatic retention ★
Run `scripts/purge_old_data.py --yes` daily with Windows Task Scheduler or cron (unattended runs are
audited as "system"; add `--user <admin>` when running it by hand), and show the last purge date on the
Overview page.

## Ideas to approach with great care

Emotion recognition, "engagement scores", or ranking students by behaviour are scientifically weak and can
cause real harm and unfair decisions. If you explore them, do it only as a research discussion with ethics
approval, never as a feature that affects a person.
