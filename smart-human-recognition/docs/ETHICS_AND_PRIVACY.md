# Ethics, consent and privacy

Face images and face templates are **biometric data**. In the UK and EU this is "special category" data
under UK GDPR / GDPR. A university project must have approval under your institution's research-ethics
and data-protection policies **before** any real deployment. This guide is not legal advice; ask your
data-protection officer.

## Safeguards built into the code

| Rule | Where |
|---|---|
| A student cannot be enrolled without a recorded consent confirmation and consent version | `services/students.py` |
| Photos are never stored; only encrypted templates (key in `.env`, not in the database) | `app/views/enrollment.py`, `security/crypto.py` |
| A single uncertain match never creates a record; below threshold = Unknown / Needs review | `face/gallery.py`, `face/identity.py` |
| Tracking IDs are never treated as identities | `pipeline/state.py` |
| Alerts are prompts to look; a person dismisses or annotates; the system never decides misconduct | `alerts/engine.py`, `app/views/review_queue.py` |
| Corrections need a reason; every admin action is audited | `services/attendance.py`, `services/audit.py` |
| Role-based access (viewer / reviewer / admin) | `app/main.py`, `ui/common.py` |
| A student's biometric data can be deleted at any time (right to erasure) | `services/students.py` |
| Monitoring data is deleted after the retention period | `services/retention.py`, `scripts/purge_old_data.py` |
| Names can be hidden on screen (`processing.show_names: false`) | `pipeline/overlay.py` |

## Before you start - checklist

- [ ] Ethics approval from your institution (or confirmation that it is not required for your test setting)
- [ ] Data protection impact assessment (DPIA) if you go beyond a small, consenting test group
- [ ] Participant information sheet and consent form (template below), signed before any data is collected
- [ ] Visible notice in the room while the camera runs
- [ ] A named person responsible for the data; a list of who can access it
- [ ] Retention period agreed (set `privacy.retention_days`)
- [ ] `.env` (encryption key) kept private and backed up separately from the database
- [ ] Laptop disk encryption on (BitLocker / FileVault)
- [ ] Licences checked for every model, library and dataset

## Consent form template (adapt with your supervisor)

> **Project:** Smart Human Recognition & Intelligent Activity Monitoring System (university project)
> **Researcher:** [name, email] **Supervisor:** [name, email] **Consent form version:** 1.0
>
> I understand that:
> 1. My face will be photographed to create an encrypted face template used to record my attendance in test
>    sessions. The photos themselves are not kept.
> 2. The camera will estimate my body pose to classify activities (e.g. sitting, walking) and may flag events
>    (e.g. a phone visible) for a person to review. Flags are not evidence of misconduct.
> 3. [If applicable] Short pose recordings (numbers only, no video) will be used to train a model.
> 4. My data will be stored on [device], accessed only by [names], and deleted by [date] or earlier on request.
> 5. Taking part is voluntary. I can withdraw at any time without giving a reason, and my face template and
>    recordings will be deleted.
> 6. Results may appear in the project report only in anonymised, aggregated form.
>
> ☐ I agree to face enrolment for attendance ☐ I agree to pose recordings for training
> ☐ I agree to snapshots being stored with review items for up to [N] days
> ☐ [Exams only] I understand that during a monitored exam the camera may flag observed posture (hand raised,
>   head turned, leaning, hands out of view, someone very close) for the invigilator to review
>
> Name ______________ Signature ______________ Date ________

Record the consent version in `privacy.consent_version`; the dashboard stores it with each enrolment.

## Exam invigilation indicators

Posture indicators (`hand_raised`, `leaning`, `hands_hidden`, `close_person`, plus the existing head and phone
indicators) help an invigilator decide **where to look**. They are not a "cheating detector":

* Each one describes what the camera saw and for how long ("Leaning towards the left of the image for 9 s").
  It never says what that means. People lean to stretch, hide their hands to keep warm, and turn their heads
  to think.
* Every item goes to the review queue. The invigilator dismisses it or adds a note. The system never decides
  misconduct and never scores or ranks students.
* A raised hand adds nothing to an item's priority, because it is usually a request for help.
* **Seats** (`exam.seats`): each review item can record the seat name where it happened, and a seat that
  was in use and then stays empty raises a "Seat A1 empty for 3 min" item. The seat name is stored in the
  review-item row (`review_alerts.seat`), so the same retention purge (`privacy.retention_days`) deletes it.
  No seating plan linking names to seats is stored; a seat is matched to a person only through a
  confirmed face, as everywhere else.
* Students must be told before the exam that it is monitored. Add the exam tick box above to the consent form.

## Withdrawing consent (deleting a student)

Face enrolment → Enrolled students → Manage a student offers three levels:

| Action | What happens |
|---|---|
| Delete biometric data | Face templates deleted; the student and attendance history stay |
| Deactivate | No longer recognised or added to new rosters; everything is kept and can be reactivated |
| Delete this student completely | Student, face templates and attendance records deleted. Review items, activity and zone events are kept but no longer linked to the person. Needs a reason and the typed student code |

The audit log records that a student was deleted, by whom, when, why and how many records, but not the
name or code. Enrolment and edits never copy the code or name into the audit log (entries use the internal
student number), and a full deletion replaces any code or name left in that student's older audit entries
with "[erased]" while keeping the entries themselves. Free-text notes and reasons are not changed, so do not
write names in them. A running camera keeps the old face gallery until it is restarted.

## Removing test data

Review items made while testing the camera can be removed early: Review queue → show **Dismissed** →
**Delete test items** (admin only). Only dismissed items can be chosen, a reason is required, and their
snapshots are deleted too. The audit log keeps one entry saying who deleted which items and why; the audit
log itself is never deleted, so the oversight record stays complete.

## The online demo (Render + Supabase)

There is a public demo of the dashboard: the landing page on Vercel, the dashboard on Render and its
database on Supabase. **It holds fictional people only** (P01-P12, made-up records). Real student data,
face templates and snapshots stay on the laptop's local database and never go to these services.

The code enforces this. With `SHR_DEMO_MODE=1` (set only on Render):

- the Live view and the zone camera check are turned off (a cloud server has no webcam anyway);
- enrolment cannot add face photos, so no templates are ever stored in the cloud;
- a banner on every page says the data is fictional;
- `scripts/prepare_demo.py` fills an empty database with fictional data, and refuses to run without
  demo mode, so it can never mix fake records into the real database.

The demo uses its own database login (it can see only the `shr` schema, which Supabase's public web API
cannot reach), its own encryption key and its own admin password, all set as Render environment variables
and none shared with the laptop. Using the cloud for **real** students would need the university's
approval, a data-processing agreement with the providers, an updated consent form and this document
rewritten first.

## Out of scope for the first prototype

One camera in a controlled classroom or lab. Multi-camera use, remote access and production-grade biometric
security (hardware key storage, penetration testing, formal accuracy and bias audits) are future work.
