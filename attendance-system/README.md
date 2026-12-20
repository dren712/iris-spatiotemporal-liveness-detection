# AI Based Face Vote Detection System (Web2 Mobile + FastAPI + Admin Panel)

Implementation of the **AI Based Face Vote Detection System** (Pimpri Chinchwad Polytechnic, Computer Engineering, Group No. 36), integrating the `MobileNetV3-Small + LSTM` spatio-temporal iris liveness architecture from [`dren712/iris-spatiotemporal-liveness-detection`](https://github.com/dren712/iris-spatiotemporal-liveness-detection).

## Features

- **Web2 Mobile Classroom Scanner (`/mobile` and `/`)**:
  - Student Roll No. / ID entry or QR code scan (`BarcodeDetector` + manual fallback).
  - Live front-camera 16-frame capture (or video/image upload fallback) with face oval alignment.
  - Real-time verification result (Attendance Marked vs. Fake Attempt Rejected & Logged).
- **FastAPI Backend (`app/main.py`)**:
  - Face detection (OpenCV Haar Cascade) + 576-d `MobileNetV3-Small` face embedding cosine similarity.
  - 16-frame (`224×224`) `MobileNetV3-Small + LSTM` iris liveness detection (`Real` vs `Replay`).
  - Automatically loads `models/final_mobilenetv3_lstm.pt` if provided; falls back to ImageNet-pretrained backbone + spatio-temporal motion/glare calibration when private weights are absent.
- **Admin Web Panel (`/admin`)**:
  - Role-based login (`admin / admin123`, `teacher / teacher123`).
  - Dashboard KPIs, Students Master & Photo/Embedding Enrollment, Classes/Subjects, Attendance Records & CSV Export, Fake Attempt Logs with evidence snapshots, Reports, Biometric Fingerprint Machine Sync, User Management, and System Settings.
- **Database (`sql/mysql_schema.sql`)**:
  - Full MySQL Community Edition schema provided in `sql/mysql_schema.sql`.
  - Runs out-of-the-box with SQLite (`data/attendance.db`) or connects to MySQL via `DATABASE_URL=mysql+pymysql://user:pass@localhost:3306/face_vote_attendance`.

## Quick Start

```bash
cd /Users/darshangaikwad/.gemini/antigravity/scratch/ai-face-vote-attendance
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open:
- Mobile Classroom Scanner: `http://127.0.0.1:8000/mobile`
- Admin Web Panel: `http://127.0.0.1:8000/admin`

## Run Tests

```bash
.venv/bin/pytest -q
```
