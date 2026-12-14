"""Smart Human Recognition & Intelligent Activity Monitoring System.

The package is organised by module, matching the design document:

    shr.camera      - reading frames from a webcam, USB camera, video file or RTSP stream
    shr.tracking    - YOLO person/object detection with ByteTrack tracking
    shr.face        - YuNet face detection, SFace embeddings, matching and identity confirmation
    shr.pose        - MediaPipe Pose Landmarker and pose features
    shr.activity    - activity dataset, training (Random Forest / SVM / LSTM) and live classifier
    shr.alerts      - head orientation and the conservative review-alert rule engine
    shr.zones       - entry/exit lines and restricted polygons
    shr.pipeline    - joins every module into one per-frame pipeline, overlay and database writer
    shr.db          - SQLAlchemy models and database connection
    shr.services    - the single service layer the dashboard and scripts use
    shr.security    - password hashing and face-template encryption
    shr.ui          - helpers shared by the Streamlit pages
"""

__version__ = "0.1.0"
