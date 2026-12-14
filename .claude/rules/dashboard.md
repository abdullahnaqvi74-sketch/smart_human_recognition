---
paths:
  - "smart-human-recognition/app/**"
  - "smart-human-recognition/shr/ui/**"
  - "smart-human-recognition/.streamlit/**"
---

# Streamlit dashboard rules

- Every page in `app/views/` except `login.py` begins with `user = require_role("<role>")` from
  `shr.ui.common`, then `services = get_services()`. Roles per page:
  - viewer: overview, attendance, activity, zones, reports
  - reviewer: live_view, review_queue, exam
  - admin: enrollment, admin

  Inside `attendance.py`, managing sessions needs reviewer and corrections need admin.
- A new page must be registered in `app/main.py` under the matching role section, **and** added to `PAGES`
  in `tests/test_ui_smoke.py`. The smoke tests render each page with and without data.
- Data access goes through services only: no SQLAlchemy and no `Database` in pages. Snapshot images
  are read through `snapshot_path()`. These pages may also use pipeline or face modules for their
  camera work: `live_view.py` and `zones.py` (`Camera`, `LiveSession`, overlay) and `enrollment.py`
  (face detector, embedder, quality).
- Every service call that changes data passes the signed-in user's id. Existing pages pass it
  positionally (`services.users.set_role(uid, role, user["id"])`). Follow the service's signature.
- Pages that list review items call `review_notice()`, as `review_queue.py`, `exam.py`, `overview.py` and
  `reports.py` do. Review-queue actions are dismiss, annotate or confirm identity; never "punish", "report" or similar.
- Respect `settings().processing.show_names` wherever a page shows identities. Show "Registered student"
  when it is off, as the overlay and the live-view table do.
- Use the shared helpers (`fmt_dt`, `session_label`, `show_table`, `PRIORITY_ICON`) rather than new formatting.
- Destructive or high-impact admin actions need a confirmation checkbox, and the button stays disabled
  until it is ticked. This already applies to:
  - data purge, role change and user deactivation (`admin.py`)
  - deleting biometric data, deleting a student completely (also needs a reason and the typed
    student code) and student deactivation (`enrollment.py`)
  - deleting dismissed test review items (`review_queue.py`, admin only, reason required)

  Reactivating needs no confirmation.
- Service calls that can raise `ValueError` are wrapped in try/except, and the page shows the message
  with `st.error`.
- Pages must render with an empty database and with the camera off. `AppTest` runs them headless.
