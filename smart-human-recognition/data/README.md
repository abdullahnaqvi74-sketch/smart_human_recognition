# data/

This folder holds **personal data**. It is excluded from git. Keep it on an encrypted disk.

| Path | Contents |
|---|---|
| `shr.db` | SQLite database (students, encrypted face templates, sessions, attendance, review items, audit log) |
| `snapshots/` | cropped images attached to review items (deleted by the retention clean-up) |
| `activity/raw/` | your activity recordings: one CSV of pose landmarks per clip (no video) |
| `activity/synthetic/` | fake recordings for testing the code only |
| `face_eval/<person>/` | test photos for `scripts/evaluate_face_threshold.py` - delete after evaluation |
| `datasets/` | object-detection datasets (YOLO format) |

Delete a person's data on request: *Face enrolment > Enrolled students > Delete biometric data*, plus their
recordings in `activity/raw/` (files start with their participant code).
