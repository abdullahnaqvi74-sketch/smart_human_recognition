# Architecture

Open this file in VS Code with *Markdown: Open Preview* (`Ctrl+Shift+V`). The diagrams need the
recommended "Markdown Preview Mermaid Support" extension.

## 1. One frame through the pipeline

`shr/pipeline/pipeline.py` - `Pipeline.process(frame)` runs these steps in order:

```mermaid
flowchart TD
    F[Frame from camera] --> D[1. Detect + track people and objects<br/><code>tracking/detector.py</code>]
    D --> T[Update track states<br/>forget tracks missing > 2 s]
    T --> FA{Every Nth frame?}
    FA -- yes --> FR[2. Detect faces, give each face to a track,<br/>match, confirm identity<br/><code>face/</code>]
    FA -- no --> P
    FR --> P[3. Pose per person at 10 Hz<br/><code>pose/estimator.py</code>]
    P --> A[4. Activity on a 2-second window<br/><code>activity/classifier.py</code>]
    A --> O[5. Attach objects to the nearest hand]
    O --> Z[6. Zone crossings<br/><code>zones/monitor.py</code>]
    Z --> R[7. Review rules<br/><code>alerts/engine.py</code>]
    R --> E[8. Events -> queue -> writer thread]
```

If a model file is missing, that step switches itself off with a warning. You can build and test one
module at a time.

## 2. Threads: why the video never waits for the database

```mermaid
flowchart LR
    subgraph Camera thread
      C[read frames<br/>keep only the newest]
    end
    subgraph Main loop
      M[process frame<br/>draw overlay<br/>show]
    end
    subgraph Writer thread
      W[save events<br/>write snapshots]
    end
    C -- newest frame --> M
    M -- events, put_nowait --> Q[(queue)]
    Q --> W
    W --> DB[(SQLite / MySQL)]
    UI[Dashboard pages] --> DB
```

* `shr/camera/capture.py` - a background reader keeps only the newest frame. A slow frame drops old frames
  instead of building up delay.
* `shr/pipeline/writer.py` - the database writer runs in its own thread. The video loop only puts events on
  a queue (`put_nowait`), so a slow disk never freezes the video.
* SQLite runs in WAL mode so the dashboard can read while the writer writes.

## 3. How a face becomes an attendance record

```mermaid
stateDiagram-v2
    [*] --> unknown
    unknown --> pending: one match
    pending --> matched: N matches to the SAME student within the window
    pending --> needs_review: N uncertain readings
    unknown --> needs_review: N uncertain readings
    needs_review --> matched: N clear matches
    matched --> needs_review: N matches to a DIFFERENT student (conflict)
    matched --> matched: re-checked every 30 s
```

* `face/gallery.py` returns **match**, **needs_review** or **unknown** for one embedding.
* `face/identity.py` turns several of these into a confirmed identity (see the diagram).
* Only `matched` creates `AttendanceObserved`. The service (`services/attendance.py`) writes it only if the
  session is open, and the database allows one record per student per session.
* `needs_review` creates one review item. A reviewer can confirm who it is, which records attendance with an
  audit entry.
* The tracker's ID (`person #3`) is never an identity. It is a temporary label.

## 4. Activity: training and live use match

```mermaid
flowchart LR
    subgraph Training
      R[Recordings<br/>CSV of landmarks] --> RS[Resample to 10 Hz] --> W1[Windows of 20 samples] --> F1[86 window features] --> M[RF / SVM<br/>split by participant]
    end
    M -- model file stores window size + sample rate --> L
    subgraph Live
      P[Pose at 10 Hz per track] --> W2[Last 20 samples] --> F2[Same 86 features] --> L[Classifier] --> S[Smoothing<br/>majority vote] --> SEG[Activity segments]
    end
```

The features (`pose/features.py`) are divided by torso length and measured per second, so distance to
the camera and frame rate matter less.

## 5. Database

```mermaid
erDiagram
    users ||--o{ audit_log : writes
    students ||--o{ face_templates : has
    students ||--o{ attendance : has
    class_sessions ||--o{ attendance : contains
    class_sessions ||--o{ activity_logs : contains
    class_sessions ||--o{ review_alerts : contains
    class_sessions ||--o{ zone_events : contains
    students ||--o{ review_alerts : about
    users {
        int id
        string username
        string role
        bool active
    }
    students {
        int id
        string student_code
        string full_name
        string group_name
        bool consent_given
        string consent_version
    }
    face_templates {
        int id
        int student_id
        bytes embedding_encrypted
        string model_name
    }
    class_sessions {
        int id
        string name
        datetime scheduled_start
        int late_after_minutes
        string status
        string group_name
    }
    attendance {
        int id
        int student_id
        int session_id
        string status
        string method
        bool corrected
        string correction_reason
    }
    activity_logs {
        int id
        int track_id
        string activity
        datetime started_at
        datetime ended_at
    }
    review_alerts {
        int id
        string alert_type
        string priority
        text reasons
        string status
        string reviewer_note
    }
    zone_events {
        int id
        string zone_name
        string event_type
        int track_id
    }
    audit_log {
        int id
        int user_id
        string action
        string entity
        text details
    }
```

All reads and writes go through `shr/services/` ("database access through one service layer").
To move to MySQL: `pip install pymysql`, then set `SHR_DATABASE_URL=mysql+pymysql://user:pass@host/shr` in `.env`.

## 6. Roles

| Role | Can |
|---|---|
| viewer | Overview, attendance (read), activity, zones, reports |
| reviewer | + live view, create/open/close sessions, review queue |
| admin | + face enrolment, attendance corrections, users, audit log, data retention |
