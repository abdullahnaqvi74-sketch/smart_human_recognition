# Smart Human Recognition & Intelligent Activity Monitoring System

A webcam application that recognises enrolled people, records attendance, reads body pose to classify
activities, spots selected objects such as phones, and raises alerts **for a person to review**.
Models are trained in the cloud (Colab or Kaggle) or on your laptop, and run live on your own laptop.

> **Safeguards are part of the design.** A single uncertain face match never creates a record. Alerts are
> prompts to look, never evidence. Only enrol people who have given informed consent.
> Read [docs/ETHICS_AND_PRIVACY.md](docs/ETHICS_AND_PRIVACY.md) before using real people's data.

## Online demo

The demo holds **fictional people only** and has no camera. The real system runs on the laptop.

| Part | Where | Deployed from |
|---|---|---|
| Landing page | Vercel (`site/`) | GitHub `main`, automatically |
| Dashboard | Render: https://shr-dashboard-demo.onrender.com | GitHub `main`, automatically |
| Database | Supabase PostgreSQL, schema `shr` | tables and demo data made by `scripts/prepare_demo.py` |

Render settings: build `cd smart-human-recognition && pip install -r requirements-cloud.txt`; start
`cd smart-human-recognition && python scripts/prepare_demo.py && streamlit run app/main.py --server.port $PORT
--server.address 0.0.0.0 --server.headless true`; environment `PYTHON_VERSION`, `SHR_DEMO_MODE=1`,
`SHR_DATABASE_URL`, `SHR_TEMPLATE_KEY` (a separate demo key), `SHR_DEMO_ADMIN_PASSWORD`,
`SHR_DEMO_GUEST_PASSWORD`. Never set `SHR_DEMO_MODE` on the laptop.

---

## How it works

It is not one model. It is a pipeline of several. Every camera frame goes through these steps:

```mermaid
flowchart LR
    CAM[Camera<br/>webcam / USB / video] --> CAP[Frame capture<br/>OpenCV]
    CAP --> TRK[People tracking<br/>YOLO + ByteTrack]
    TRK --> FACE[Face recognition<br/>YuNet + SFace]
    TRK --> POSE[Pose estimation<br/>MediaPipe]
    TRK --> OBJ[Object detection<br/>YOLO - phones]
    TRK --> ZONE[Zone monitoring<br/>lines and polygons]
    FACE --> ATT[Attendance<br/>once per session]
    POSE --> ACT[Activity model<br/>RF / SVM / LSTM]
    POSE -.head direction.-> ALR
    OBJ --> ALR[Review alerts<br/>rule engine]
    ZONE --> ZEV[Zone events<br/>entry / exit]
    ATT --> DB[(Database<br/>SQLite / MySQL)]
    ACT --> DB
    ALR --> DB
    ZEV --> DB
    DB --> UI[Streamlit dashboard]
```

Training and live use are separate. You train in a notebook, copy the model file into `models/`,
and the laptop runs everything live. More diagrams are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Quick start

You need Python 3.11 (3.10 to 3.12 also work), VS Code, a webcam and an internet connection for the first setup.

**1. Open the folder in VS Code.** Unzip the project, then *File > Open Folder*. Accept the recommended
extensions when VS Code asks (Python, Jupyter, Ruff, Mermaid preview).

**2. Create a virtual environment** in the VS Code terminal (*Terminal > New Terminal*):

| Windows (PowerShell) | macOS / Linux |
|---|---|
| `py -3.11 -m venv .venv` | `python3.11 -m venv .venv` |
| `.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |

Then press `Ctrl+Shift+P` > *Python: Select Interpreter* and choose `.venv`.

> If PowerShell blocks the activate script, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
> Conda also works: `conda create -n human_ai python=3.11` then `conda activate human_ai`.

**3. Install the packages**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt     # tests, linting, Jupyter
pip install -e .                        # lets every script import the shr package
```

NVIDIA GPU? Install PyTorch with CUDA from [pytorch.org](https://pytorch.org) **before** `requirements.txt`.

**4. Set up the project** (folders, encryption key, database, first admin account)

```bash
python scripts/setup_project.py
```

**5. Download the pretrained models** (YOLO, YuNet, SFace, MediaPipe Pose)

```bash
python scripts/download_models.py
```

**6. Check the camera** (Phase 1 is done when this works)

```bash
python scripts/check_camera.py
```

**7. Run it**

```bash
streamlit run app/main.py        # the dashboard opens in your browser
python scripts/run_live.py       # or: the live view in a desktop window (fastest, best for demos)
```

Everything also runs from VS Code: *Run and Debug* (`Ctrl+Shift+D`) has ready-made launch entries, and
*Terminal > Run Task* has the common commands.

---

## Using it for a class session

1. **Enrol students** (*Face enrolment*, admin): record consent, take 3+ photos, save. Photos are not kept;
   only an encrypted face template is stored.
2. **Create and open a session** (*Attendance*): name, room, group, start time, late-after minutes.
3. **Start the live view** (*Live view* or `python scripts/run_live.py --session-id <id>`), choosing that session.
4. A student is marked **present** (or **late**) only after several confident face matches.
   Uncertain faces go to the **review queue** instead.
5. **Review** flagged items (*Review queue*): dismiss, add a note, or confirm who an unknown person is.
6. **Close the session**. Everyone on the roster without a record is marked absent. Admins can correct
   any record with a reason; every change is in the audit log. Export to CSV or Excel.

The activity timeline, zone history and reports pages fill in as the system runs.

---

## Project structure

```
smart-human-recognition/
├── app/                      Streamlit dashboard
│   ├── main.py               entry point and role-based menu
│   └── views/                one file per page (live view, enrolment, attendance, review queue, ...)
├── shr/                      the Python package (all the logic)
│   ├── camera/               webcam / video / RTSP reader with a background thread
│   ├── tracking/             YOLO person + object detection with ByteTrack
│   ├── face/                 YuNet detector, SFace embeddings, quality checks, matching, identity rules
│   ├── pose/                 MediaPipe Pose Landmarker and pose features
│   ├── activity/             dataset, training (RF / SVM / LSTM), live classifier, synthetic test data
│   ├── alerts/               head orientation and the conservative review rule engine
│   ├── zones/                entry/exit lines and restricted polygons
│   ├── pipeline/             joins every module; overlay drawing; background database writer
│   ├── db/                   SQLAlchemy tables and connection
│   ├── services/             the single service layer (users, students, attendance, alerts, reports, ...)
│   ├── security/             password hashing and template encryption
│   ├── ui/                   helpers shared by the dashboard pages
│   └── config.py             loads and validates config/settings.yaml
├── scripts/                  command-line tools (setup, models, camera check, data collection, training, evaluation)
├── notebooks/                Colab notebooks for training + a local data-exploration notebook
├── config/settings.yaml      every setting in one place
├── tests/                    pytest suite (runs without a camera or model files)
├── docs/                     architecture, roadmap, extending, data collection, evaluation, ethics
├── models/                   model files (downloaded or trained; not in git)
├── data/                     database, recordings, snapshots (personal data; not in git)
└── reports/                  evaluation reports and plots
```

---

## Build it phase by phase

Each module runs on its own before you join it to the others. The full checklist with "done when" criteria
is in [docs/ROADMAP.md](docs/ROADMAP.md).

| Phase | What | Where | Try it |
|---|---|---|---|
| P1-P2 | Environment, camera | `shr/camera/` | `python scripts/check_camera.py` |
| P3 | Person detection + tracking | `shr/tracking/` | `python scripts/run_live.py --no-face --no-pose --no-alerts` |
| P4 | Face enrolment + recognition | `shr/face/`, `app/views/enrollment.py` | dashboard, then `scripts/evaluate_face_threshold.py` |
| P5 | Attendance | `shr/services/attendance.py` | dashboard *Attendance* |
| P6 | Pose estimation | `shr/pose/` | `python scripts/run_live.py --no-face --no-activity` |
| P7 | Activity model | `shr/activity/` | `scripts/collect_activity_data.py`, `scripts/train_activity.py` |
| P8 | Object detection | `shr/tracking/`, notebook 02 | `scripts/evaluate_object_detector.py` |
| P9 | Review engine | `shr/alerts/` | `python scripts/run_live.py --debug` |
| P10 | Database + dashboard | `shr/db/`, `shr/services/`, `app/` | `streamlit run app/main.py` |
| P11 | Integration + speed | `shr/pipeline/` | `python scripts/run_live.py --headless --debug` |
| P12 | Validation | `docs/EVALUATION.md` | `python -m pytest` and your real test cases |

No activity data yet? `python scripts/make_synthetic_activity_data.py` creates fake recordings so you can
test the training code. Never report results from synthetic data.

---

## Settings you will change most

All in `config/settings.yaml`. A typo there gives a clear error instead of a silent default.

| Setting | What it does |
|---|---|
| `camera.source` | `0` built-in webcam, `1` USB webcam, or a video file / RTSP URL |
| `processing.inference_size` | YOLO input size; use `480` or `320` on a slow laptop |
| `face.match_threshold`, `face.review_threshold` | set them from `scripts/evaluate_face_threshold.py` |
| `face.confirmations_required` | how many matches before attendance is recorded |
| `activity.sample_rate_hz`, `activity.window_size` | must match how the model was trained (stored in the model file) |
| `alerts.*_min_seconds`, `alerts.cooldown_seconds` | how long something must last before a review item |
| `alerts.yaw_threshold`, `alerts.pitch_down_threshold` | calibrate with `processing.debug_overlay: true` |
| `alerts.lean_threshold`, `alerts.close_person_ratio` | exam-mode posture indicators; calibrate with `debug_overlay` |
| `exam.seats_file`, `exam.seat_empty_min_seconds` | exam seats, saved in `config/seats.yaml`; edit them in Exam view → Seat map → Edit seat layout (admin), or `python scripts/make_seat_grid.py --rows 3 --cols 4 --save` |
| `detection.object_classes` | add `"book"` / `"laptop"` during an exam to flag them as well as phones |
| `zones` | entry lines and restricted areas, as fractions of the frame |
| `database.url` | SQLite by default; MySQL by URL (see `.env.example`) |
| `privacy.retention_days` | how long monitoring data is kept |

---

## Training in the cloud

* `notebooks/01_train_activity_colab.ipynb` - train the activity model (upload only landmark CSVs, never video).
* `notebooks/02_finetune_phone_detector_colab.ipynb` - fine-tune YOLO on a phone dataset (GPU runtime).
* `notebooks/03_explore_activity_data.ipynb` - check your recordings and make report figures (local).

Bring the trained file back into `models/`. A Colab notebook cannot see your webcam and is not needed for the demo.

---

## Tests

```bash
python -m pytest
```

The tests use fake models and a temporary database, so they run without a camera, model files or your data.
They cover zones, features, training, face rules, alerts, services, the full pipeline and every dashboard page.

---

## What you can add next

See [docs/EXTENDING.md](docs/EXTENDING.md) for 20 ideas with the exact files to change. Popular ones:
liveness (anti-photo) check for attendance, hand-raise detection, fall detection, timetable import,
email/Teams notifications for high-priority items, a FastAPI backend for a mobile app, multi-camera support,
ONNX/OpenVINO export for speed, and blurring of non-enrolled faces in snapshots.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera does not open | Close Teams/Zoom/browser tabs using it; try `camera.source: 1`; on Windows try `camera.backend: dshow`; allow camera access in OS privacy settings |
| `Face detector model not found` | `python scripts/download_models.py` |
| `No face-template encryption key` | `python scripts/setup_project.py` |
| Everyone shows as Unknown | Enrol students first; check thresholds with `evaluate_face_threshold.py`; improve lighting |
| Very low FPS | `processing.inference_size: 320`, `face_every_n_frames: 5`, `max_pose_people: 3`; switch off modules you do not need |
| Activity is always "uncertain" | Train a model; collect more data per class; check `activity.sample_rate_hz` matches training |
| `ModuleNotFoundError: shr` | Run commands from the project folder, or run `pip install -e .` |
| Model downloads fail | Download in a browser from the URLs in `scripts/download_models.py` and place files in `models/` |
| mediapipe will not install | Use Python 3.10-3.12 in a fresh virtual environment |

---

## Licences

Check every model, library and dataset licence before sharing or deploying. Notably, Ultralytics YOLO is
**AGPL-3.0**: sharing a modified version as a service has obligations. OpenCV Zoo and MediaPipe models have
their own terms. Public datasets (e.g. on Roboflow) each carry their own licence.

Built from the project design document. Models, metrics and thresholds are proposals and must be validated
in your own camera setting.
