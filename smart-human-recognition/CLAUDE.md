# Smart Human Recognition & Intelligent Activity Monitoring

University ML project. A webcam pipeline recognises enrolled (consenting) students, records attendance,
classifies activity from body pose, spots phones, logs zone crossings and raises **review items for a
human**. It runs live on a laptop; models are trained in Colab/Kaggle or locally.

**This project processes biometric data.** The safeguards are requirements, not decoration. Read
`.claude/rules/privacy-safeguards.md` (workspace root) and `docs/ETHICS_AND_PRIVACY.md` before touching
face, attendance, alert, snapshot or retention code.

## Layout

The workspace opened in VS Code is the parent folder; **this folder is the project root**. Run every
command from here. `shr/config.py` resolves all config paths against this folder (`PROJECT_ROOT`).

```
app/main.py, app/views/*.py   Streamlit dashboard; role-based menu; one file per page
shr/                          the package; all logic lives here
  config.py                   pydantic Settings loaded from config/settings.yaml + .env
  camera/                     threaded capture that keeps only the newest frame
  tracking/detector.py        YOLO person+object detection, ByteTrack track IDs
  face/                       YuNet detector, SFace embedder, quality, gallery (match), identity (confirm)
  pose/                       MediaPipe landmarker, 33-landmark layout, window features (FEATURE_VERSION)
  activity/                   dataset, RF/SVM/LSTM training, live classifier, smoothing, synthetic data
  alerts/                     head orientation, duration tracking, conservative rule engine
  zones/monitor.py            entry/exit lines and restricted polygons (fractions of the frame)
  pipeline/                   pipeline.py joins everything; events.py; writer.py (DB thread); overlay.py
  db/                         SQLAlchemy models + Database (SQLite WAL by default, MySQL by URL)
  services/                   the ONLY layer that touches the database (Services facade)
  security/                   PBKDF2-SHA256 password hashing, Fernet face-template encryption
  ui/common.py                dashboard helpers: get_services(), require_role(), ROLE_RANK
scripts/                      CLI tools: setup, download models, camera check, collect/train/evaluate, purge
config/settings.yaml          every tunable setting
tests/                        pytest; fake models + temp DB; no camera or model files needed
docs/                         ARCHITECTURE, ROADMAP (12 phases), EXTENDING (20 ideas), EVALUATION, ethics
models/, data/                weights and personal data; git-ignored, never commit
```

## Environment and commands

The `python` on PATH is **3.15**, which mediapipe does not support. Use a 3.11 virtual environment:

```powershell
py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt; pip install -e .
python scripts/setup_project.py      # folders, .env with SHR_TEMPLATE_KEY, DB tables, first admin
python scripts/download_models.py    # YOLO, YuNet, SFace, MediaPipe pose -> models/
```

| Task | Command |
|---|---|
| Tests (all) | `python -m pytest` |
| One test | `python -m pytest tests/test_alerts.py -k cooldown` |
| Lint | `ruff check .` (add `--fix` only for safe fixes) |
| Dashboard | `streamlit run app/main.py` |
| Live window | `python scripts/run_live.py [--session-id N] [--no-face --no-pose ...] [--debug] [--headless]` |
| Benchmark | `python scripts/run_live.py --headless --debug --max-frames 300` |
| Fake activity data | `python scripts/make_synthetic_activity_data.py` (never report results from it) |
| Train activity | `python scripts/train_activity.py` (overwrites `models/activity_classifier.joblib`) |

Without the venv, tests fail at import time (cv2, mediapipe, streamlit). Say so; do not "fix" imports.

## Architecture you must preserve

**Frame flow** (`Pipeline.process`):
1. Track people.
2. Faces, on every Nth frame.
3. Pose, at the sample rate: the activity model's `sample_rate_hz` if one is loaded, otherwise
   `activity.sample_rate_hz`.
4. Activity, on a sliding window.
5. Attach each object to a person whose box, expanded by 10%, contains it. The nearest visible wrist
   (visibility ≥ 0.5) decides; the box centre is used when no wrist is visible.
6. Zones.
7. Alert rules.
8. Events are handed to the injected `sink`. `LiveSession` wires that to `EventWriter.submit`, which uses
   `put_nowait`.

The video loop **never** waits on the database or disk. Do not add DB calls, file I/O or network calls
inside `Pipeline`.

**Adding a new kind of event:** dataclass in `pipeline/events.py` → add it to the `PipelineEvent` union →
a branch in `EventWriter.handle` → a service method → a test in `tests/test_pipeline.py`.

**Graceful degradation:** a missing or broken **face, pose or activity** model turns that module off with
a message in `self.warnings`, instead of crashing. New optional modules follow the same `_build_*`
try/except pattern. The YOLO tracker is the exception: it is required, so `PersonObjectTracker` raises
on a bad model and `LiveSession` re-raises.

**Dependency injection:** `Pipeline(..., tracker=, face_detector=, embedder=, pose_estimator=,
activity_classifier=)` accepts fakes. Tests rely on this. Keep heavy imports (ultralytics, mediapipe)
lazy, inside `_build_*` or the class that needs them.

**Identity:** `face/gallery.py` returns match / needs_review / unknown for one embedding.
`face/identity.py` needs `confirmations_required` matches to the same student inside the window.
`TrackState.student_id` is set **only** when status is `matched`. A tracker ID is a temporary label and
never an identity.

**Activity train/live parity:** the model bundle stores `window_size`, `stride` and `sample_rate_hz`, and
the pipeline uses those over `settings.yaml`. If you change `pose/features.py`, bump `FEATURE_VERSION`
and say the model must be retrained. Train/test splits are **by participant** (`GroupShuffleSplit`),
never by window.

**Services:** all reads and writes go through `shr/services/` via `Services(settings)`. Use
`with self.db.session() as s:` (it commits or rolls back), and call `record_audit(s, actor_id, ...)` in
the **same** session for any change made by a person. Services return plain dicts or DataFrames, not ORM
objects. Validation errors raise `ValueError` with a message fit for the UI.

**Config:** every section uses `extra="forbid"`. A new key in `settings.yaml` needs a field in the
matching model in `shr/config.py` (and the reverse), with the same default in both. The one deliberate
exception is `zones`: it defaults to `[]` in code, while the YAML defines two example zones. Put cross-field
checks in a `model_validator`. Use `settings.model_path(name)` and `resolve_path()` for paths.
`get_settings()` is cached; tests call `get_settings.cache_clear()`.

**Dashboard:** each page starts with `user = require_role("viewer"|"reviewer"|"admin")` and gets data
from `services = get_services()`. A new page must be registered in `app/main.py` under the right role,
and added to `PAGES` in `tests/test_ui_smoke.py`. Pages that list review items call `review_notice()`.

## Code style

- Python ≥3.10 syntax, `from __future__ import annotations` at the top of every module except
  `__init__.py` files and constant-only modules such as `pose/landmarks.py`, type hints
  on public functions, `X | None` rather than `Optional`.
- Ruff: line length 100, rules E F I B UP (E501 ignored). Imports sorted (isort via ruff).
- Module docstring at the top saying what the file does and which phase it belongs to. Comments
  explain *why*, in plain English for a student audience (UK spelling in user-facing text).
- `logging.getLogger(__name__)`, never `print`, inside `shr/`. Scripts may print with `[ok]` / `[!]`.
- Event timestamps are Unix floats (`time.time()`). DB columns are naive local datetimes
  (`db.models.now_local()`); the writer converts with `_dt()`.

## Testing

- Every new piece of logic gets a test in `tests/`. Use the `settings`, `services`, `admin_id` and
  `rng` fixtures from `conftest.py`. They set a temporary DB and a fresh `SHR_TEMPLATE_KEY`, so tests
  never touch `data/` or the real `.env`.
- No camera, network or real model files in tests. Use fakes like those in `tests/test_pipeline.py`.
- Pass an explicit `now=` to `Pipeline.process` and the engines, so timing tests are deterministic.
- After changes run `python -m pytest` and `ruff check .`, and report the actual result.

## Do not

- Weaken any safeguard listed in `.claude/rules/privacy-safeguards.md`.
- Read, print, rotate or regenerate `SHR_TEMPLATE_KEY` / `.env`. Changing the key makes every stored
  template unreadable.
- Store raw face photos, or log embeddings or names at INFO level or above.
- Load `.joblib` / `.pt` files that you did not train yourself (they can run code).
- Commit or copy anything from `data/` or `models/`. Add new data paths to `.gitignore`.
- Add emotion recognition, "engagement scores" or behaviour ranking of students (see `docs/EXTENDING.md`).

## Where to look

- Design and diagrams: `docs/ARCHITECTURE.md`. Phase checklist: `docs/ROADMAP.md`.
- Feature ideas with exact files to change: `docs/EXTENDING.md`.
- Metrics and test cases: `docs/EVALUATION.md`. Data collection rules: `docs/DATA_COLLECTION.md`.
- Ultralytics YOLO is AGPL-3.0. Flag licence implications when adding models or datasets.
