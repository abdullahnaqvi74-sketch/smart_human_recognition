# Privacy and safeguard rules (always apply)

This system processes biometric data (face templates) about real people. Each rule below is enforced
in code, and each one has a test or a doc reference. Never remove, bypass or weaken one, even "temporarily"
or "for testing". If a request would need that, stop and explain the conflict instead.

| Rule | Enforced in |
|---|---|
| No enrolment without `consent_given=True` and a non-empty `consent_version` | `shr/services/students.py` |
| Only encrypted templates are stored; enrolment photos are discarded | `app/views/enrollment.py`, `shr/security/crypto.py` |
| `gallery_templates()` returns only active, consenting students | `shr/services/students.py` |
| One uncertain match never creates a record; below `match_threshold` or under `min_margin` → unknown / needs review | `shr/face/gallery.py` |
| Attendance needs `confirmations_required` matches to the same student | `shr/face/identity.py` |
| `TrackState.student_id` is only set when identity status is `matched`; track IDs are never identities | `shr/pipeline/state.py` |
| Automatic (face) attendance is recorded only while a session is open; one record per student per session; auto-records never overwrite an existing record. Before a session opens, corrections may only mark `excused` | `shr/services/attendance.py`, DB unique constraint |
| Corrections require a reason; every human-initiated change writes `record_audit` | `shr/services/*` |
| Alerts are review prompts; a person dismisses or annotates them; the system never decides misconduct | `shr/alerts/engine.py`, `app/views/review_queue.py` |
| Role checks: viewer < reviewer < admin; enrolment and corrections are admin-only | `app/main.py`, `shr/ui/common.py` |
| Right to erasure: `delete_templates()` removes biometric data; `delete_student()` (admin, reason + typed student code) deletes the student, templates and attendance, unlinks review items/activity/zone events, audits without the name or code, and replaces any code/name in that student's earlier audit entries with "[erased]" | `shr/services/students.py`, `app/views/enrollment.py` |
| Retention purge deletes monitoring data older than `privacy.retention_days` | `shr/services/retention.py` |
| Early deletion of review items: admin only, dismissed items only, reason required, one audit entry; the audit log itself is never deleted | `shr/services/retention.py`, `app/views/review_queue.py` |
| `processing.show_names: false` hides names on screen (video overlay and live-view table) | `shr/pipeline/overlay.py`, `app/views/live_view.py` |
| The online demo (Render + Supabase) holds fictional people only: `SHR_DEMO_MODE=1` turns off the camera pages and enrolment face photos, and demo data is only written in demo mode | `shr/demo_data.py`, `app/views/live_view.py`, `app/views/enrollment.py`, `docs/ETHICS_AND_PRIVACY.md` |

## Wording

- In code, UI text and docs, say "review item", "flagged for review" or "indicator". Never write "cheating",
  "suspicious", "violation" or "misconduct" about a person.
- A new alert reason must describe what was **observed** and for how long, e.g.
  `"Looking down for 16 s"`. It must not say what the observation means.

## Secrets and personal data

- Never read, print, edit, rotate or regenerate `.env` / `SHR_TEMPLATE_KEY`. If the key is missing,
  tell the user to run `python scripts/setup_project.py` (it never overwrites an existing key).
- Never open images in `data/snapshots/` or `data/face_eval/`, and never send their contents, names or
  embeddings to any external service.
- Use participant codes (P01), never names, in file names, sample data and test fixtures (fictional
  names like "Ada Lovelace" are fine in tests).
- Do not log embeddings, decrypted templates or full names at INFO or above.
- Audit entries about a student identify them by student number (`entity_id`) only; never copy the
  student code or name into `details`.

## New data or features

- New personal data needs: a retention path in `RetentionService`, a `.gitignore` entry, and an update
  to `docs/ETHICS_AND_PRIVACY.md`. Tell the user the consent form may need a new tick box.
- Decline to build emotion recognition, engagement scoring or ranking of individuals as features.
  Explain why (see the end of `docs/EXTENDING.md`).
