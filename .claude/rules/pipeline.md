---
paths:
  - "smart-human-recognition/shr/pipeline/**"
  - "smart-human-recognition/shr/camera/**"
  - "smart-human-recognition/shr/tracking/**"
  - "smart-human-recognition/shr/face/**"
  - "smart-human-recognition/shr/pose/**"
  - "smart-human-recognition/shr/alerts/**"
  - "smart-human-recognition/shr/zones/**"
  - "smart-human-recognition/scripts/run_live.py"
---

# Live pipeline rules

- **The video loop never blocks.** No database calls, file writes, network calls or `time.sleep` inside
  `Pipeline` or the modules it calls per frame. Produce an event; `EventWriter` (its own thread) persists it.
  `sink` exceptions are caught and logged. Keep it that way.
- **New event type:** a dataclass in `events.py` (Unix-float times, optional `image` with `repr=False`) →
  add it to the `PipelineEvent` union → a branch in `EventWriter.handle` → a service method → a test.
- **Degrade, don't crash.** Build optional components (face, pose, activity, and anything new) in a
  `_build_*` method wrapped in try/except. On failure, set the component to `None`, append a plain-English
  message to `self.warnings`, and switch the matching `PipelineOptions` flag off. The person tracker is
  required and is allowed to raise.
- **Injectable parts.** Every model-backed component is a constructor keyword so tests can pass fakes.
  Import ultralytics, mediapipe and torch lazily.
- **Time is a parameter.** Functions take `now: float` instead of calling `time.time()` deep inside,
  so tests stay deterministic.
- **Coordinates:** pixel `bbox` = `np.ndarray [x1, y1, x2, y2]` float32. Zones and
  `settings.zones` points are fractions of the frame (0–1). Landmarks are `(33, 4)` arrays:
  x, y in pixels, z, visibility. Index them with the constants in `shr/pose/landmarks.py`.
- **Performance:** expensive steps are rate-limited (`face_every_n_frames`, pose at `sample_rate_hz`,
  `max_pose_people`, largest people first). Keep any new per-frame step under these budgets and wrap
  it in `with timer("name"):` so `--debug` shows its cost.
- **Alert engine:** behavioural indicators need a minimum duration (`DurationTracker` with gap
  tolerance). `restricted_zone` is the deliberate exception: it fires as soon as someone is inside. Priority
  comes from the number of indicators (restricted zone counts double). The cooldown blocks repeats
  unless the priority rises. A new indicator gets an `alerts.*_min_seconds` setting and a test in
  `tests/test_alerts.py`.
- **Face thresholds** come from `scripts/evaluate_face_threshold.py` on real data. Never change the
  defaults in `settings.yaml` / `config.py` to make a test pass.
