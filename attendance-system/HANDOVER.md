# Project Handover Guide — AI Based Face Vote Detection System

**Group No. 36** · Pimpri Chinchwad Polytechnic (Computer Engineering, Odd Sem 2026–2027)  
Model architecture adapted from `iris-spatiotemporal-liveness-detection` (`MobileNetV3-Small + LSTM`, 16 × 224 × 224 frames).

---

## 1. Quick Start (Run on Any Laptop)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open in browser:
- **Mobile Classroom Scanner:** `http://127.0.0.1:8000/mobile` (also served at `/`)
- **Admin Web Panel:** `http://127.0.0.1:8000/admin`
- **Health Check:** `http://127.0.0.1:8000/health`

**Demo Logins (change before any public deployment):**
- Admin: `admin` / `admin123`
- Teacher: `teacher` / `teacher123`

Pre-seeded Roll Numbers (Group 36): `138`, `142`, `143`, `144` (QR tokens: `PCP-CO-138`, etc.)

---

## 2. How to Run a Smooth Demo Tomorrow

1. **Best & safest demo setup (no cloud risk):** Run the server on one laptop. Connect to the webcam on that laptop in Chrome (`localhost` allows camera access over HTTP without SSL!).
   - *Tip:* On a separate phone over plain HTTP (`http://<laptop-ip>:8000`), mobile browsers block `getUserMedia` camera access. For phone camera demos, either use the **file/video upload fallback** on `/mobile`, forward the port over **HTTPS** (e.g. `ngrok` / Cloudflare Tunnel), or deploy the backend via Docker.
2. **Enroll a real face photo first:**
   - Open `/admin` → **Students** → upload a clear front-facing photo for Roll No. `138` (or a group member's roll number). This computes and stores the real 576-d `MobileNetV3-Small` face embedding.
3. **Show the 3 key flows:**
   - **Genuine live scan** → **Attendance Marked** (green) with date/time, face match %, and liveness %.
   - **Photo / static screen spoof** → **Rejected & Logged** (red) with saved evidence snapshot visible in `/admin` → **Fake Attempt Logs**.
   - **Admin Panel** → **Attendance Records** (filter + CSV export), **Reports** (by class, student, spoof breakdown, daily, monthly), and **Fingerprint Machine** sync.

---

## 3. Deploying Online (Optional, After Handover)

- **Backend (PyTorch + FastAPI + OpenCV):** Use the included `Dockerfile` on **Hugging Face Spaces (Docker, free 16 GB RAM CPU)**, **Render**, or **Railway**. Do **not** deploy PyTorch directly to Vercel serverless functions (exceeds 250 MB bundle limit).
- **Database:** SQLite (`data/attendance.db`) works automatically out of the box. For persistent cloud MySQL, run `sql/mysql_schema.sql` on **Aiven / TiDB Cloud / Railway MySQL** and set:
  ```bash
  export DATABASE_URL="mysql+pymysql://USER:PASS@HOST:PORT/face_vote_attendance"
  ```
- **Frontend:** `/mobile` and `/admin` can be hosted on Vercel with `vercel.json` rewrites proxying `/api/*` and `/static/uploads/*` to your Docker backend URL.
- **Android App:** Wrap the HTTPS `/mobile` URL with **Capacitor** to build an installable `.apk` with native camera permission (no separate iOS developer account needed for the Android demo).

---

## 4. What to Know for Viva / Honest Limitations

- **Trained liveness checkpoint:** The upstream research repository keeps its private dataset and `.pt` weights private. Right now the app runs the exact `MobileNetV3-Small + LSTM` architecture with ImageNet-pretrained backbone + spatio-temporal motion/sharpness/glare calibration. When you obtain a trained checkpoint, place it at `models/final_mobilenetv3_lstm.pt` — it will automatically load with `strict=True` (supports `state_dict` and `model_state_dict` formats).
- **Face/Iris ROI detector:** If `opencv-python-headless` lacks `CascadeClassifier` on a given machine, `app/services/ai_pipeline.py` falls back cleanly to a centered face/eye-band ROI.
- **Tests:** Run `PYTHONPATH=. python -m pytest -v` (3 end-to-end tests covering pages, lookup, photo enrollment, spoof rejection, live acceptance, fingerprint sync, reports, and settings validation).
