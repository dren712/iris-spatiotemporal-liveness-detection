---
title: Face Iris Attendance
emoji: 🎓
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
---

# Face & Iris Attendance (AI Based Face Vote Detection System)

FastAPI + PyTorch (`MobileNetV3-Small + LSTM`) + OpenCV classroom attendance system with:
- **Mobile Scanner UI:** `/mobile` (and `/`)
- **Admin Web Panel:** `/admin` (demo logins: `admin / admin123`, `teacher / teacher123` — change in production!)
- **Health Check:** `/health`

## Optional Environment Variables / Secrets
- `DATABASE_URL`: Cloud MySQL connection URL (e.g. `mysql+pymysql://USER:PASS@HOST:PORT/face_vote_attendance`). Defaults to local SQLite (`data/attendance.db`) if unset.
- `APP_SECRET_KEY`: Random strong secret for HMAC bearer tokens.
- `MODEL_URL`: Optional HTTPS URL to download `final_mobilenetv3_lstm.pt` automatically at startup.
- `HF_TOKEN`: Optional token if `MODEL_URL` points to a private Hugging Face model repository.
- `FACE_MATCH_THRESHOLD`: Default `0.62`.
- `LIVENESS_THRESHOLD`: Default `0.50`.
