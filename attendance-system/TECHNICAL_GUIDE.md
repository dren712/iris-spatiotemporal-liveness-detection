# Technical Deep-Dive Guide — AI Based Face Vote Detection System

**Institution:** Pimpri Chinchwad Polytechnic, Nigdi, Pune (Computer Engineering, Odd Sem 2026–2027)  
**Group:** No. 36 (`138` Pratiksha Shelke, `142` Monali Bhelke, `143` Palak Nandale, `144` Gayatri Pawar)  
**Guides:** Mrs. P.S. Unde (Project Guide) · Prof. M.S. Malkar (H.O.D., CO Dept.)  
**Liveness Model Source:** `dren712/iris-spatiotemporal-liveness-detection` (`MobileNetV3-Small + LSTM`)

---

## 1. High-Level System Architecture

The application implements a **two-stage biometric attendance pipeline** where attendance is only marked when **both** conditions hold:

```
Claimed Identity Match (Face Embedding Cosine Similarity >= Threshold)
AND
Live Person Detected (MobileNetV3-Small + LSTM Liveness Score >= Threshold)
```

### Component Mapping

| Synopsis Module | Implementation Path | Purpose |
|---|---|---|
| **1–2. Student Input & Mobile Device** | `app/templates/mobile.html`, `app/static/js/mobile.js`, `app/static/css/mobile.css` | Web2 mobile-first scanner (Roll No./QR lookup, 16-frame `getUserMedia` capture, file upload fallback) |
| **3. Backend Server (FastAPI)** | `app/main.py`, `app/routes/verification.py`, `app/routes/admin.py` | REST API, HTML serving, auth, CSV export, file uploads |
| **3a. AI Pipeline** | `app/models/liveness_model.py`, `app/services/ai_pipeline.py` | Face/eye ROI extraction, 576-d face embedding match, 16-frame `MobileNetV3-Small + LSTM` liveness |
| **4. Database (MySQL / SQLite)** | `sql/mysql_schema.sql`, `app/database.py`, `app/models/db_models.py` | 8 relational tables; SQLite default for local runs, MySQL via `DATABASE_URL` |
| **5–6. Decision & Logging** | `app/routes/verification.py` | Saves `AttendanceRecord` on pass, or saves snapshot + `FakeAttemptLog` on rejection |
| **7. Admin Web Panel** | `app/templates/admin.html`, `app/static/js/admin.js`, `app/static/css/admin.css` | Dashboard, Students, Classes, Attendance, Fake Logs, Daily/Monthly Reports, Fingerprint Sync, Users, Settings |
| **8. Fingerprint Machine** | `app/routes/admin.py` (`/api/fingerprint/*`) | Enrollment & attendance sync logging linked to the same database |

---

## 2. End-to-End Verification Data Flow

1. **Class Selection & Student Lookup:**
   - Mobile UI loads `GET /api/public/classes`.
   - Student enters Roll No. (e.g., `138`) or scans QR token (`PCP-CO-138`) via `BarcodeDetector`.
   - `GET /api/public/student-lookup/{identifier}` verifies the student exists and checks if a face template is enrolled.
2. **16-Frame Capture:**
   - `<video>` draws 16 JPEG frames onto an offscreen `<canvas>` at ~85 ms intervals (~1.4 seconds total).
   - Frames are sent as `multipart/form-data` to `POST /api/verify-attendance` (`identifier`, `class_id`, `frames[]` or `video`).
3. **Frame Normalization (`sample_16_frames`):**
   - If the upload has fewer or more than 16 frames (e.g. a video file or single image), `np.linspace(0, n - 1, 16).astype(np.int64)` uniformly samples/repeats to exactly **16 chronologically ordered frames** — matching `src/data/frame_sampler.py` in the source research repository.
4. **Stage 1 — Face Detection & Identity Verification:**
   - `detect_face_and_iris()` attempts OpenCV Haar Cascade (`haarcascade_frontalface_default.xml` + `haarcascade_eye.xml`).
   - *Environment note:* If `opencv-python-headless` lacks `cv2.CascadeClassifier`, it falls back cleanly to a centered face ROI (`15%–85%`) and eye-band ROI (`25%–50%` vertical).
   - The face crop is resized to `224×224` RGB, ImageNet-normalized, and passed through the `MobileNetV3-Small` backbone (`cnn.classifier = nn.Identity()`), yielding a **576-dimensional** embedding vector.
   - The vector is L2-normalized and compared against the student's stored `face_iris_templates.face_embedding_json` using rescaled cosine similarity:
     ```text
     raw_cos = (a · b) / (||a|| * ||b||)     # range [-1, 1]
     score   = (raw_cos + 1.0) / 2.0         # range [0, 1]
     ```
   - `identity_match = (score >= face_match_threshold)` (default `0.62`).
5. **Stage 2 — Spatio-Temporal Iris Liveness (`MobileNetV3LSTM`):**
   - Exact tensor pipeline:
     ```text
     Input frames:   [B=1, T=16, C=3, H=224, W=224]
     ImageNet norm:  mean = (0.485, 0.456, 0.406), std = (0.229, 0.224, 0.225)
     Flatten time:   [16, 3, 224, 224] -> shared MobileNetV3-Small -> [16, 576]
     Reshape seq:    [1, 16, 576]
     LSTM:           nn.LSTM(576, 256, num_layers=1, batch_first=True, bidirectional=False)
     Final hidden:   [1, 256] -> Dropout(0.3) -> Linear(256, 2) -> logits [Real=0, Replay=1]
     ```
   - Parameter count: **1,781,538** total (backbone frozen at inference).
   - **Checkpoint loading (`_load_checkpoint_if_available`):**
     - Checks `models/final_mobilenetv3_lstm.pt`.
     - Supports `payload['state_dict']` (the exact format written by the upstream repo's `src/training/core.py`) as well as `payload['model_state_dict']`.
     - Loads with **`strict=True`** so missing/mismatched weights can never be silently ignored.
   - **Without private trained weights (current default):**
     - Because the upstream repo does not distribute its private dataset or `.pt` weights, the pipeline combines the `MobileNetV3LSTM` forward pass (`0.25` weight) with deterministic spatio-temporal cues (`0.75` weight):
       - `motion_score = 1 - exp(-temporal_motion / 1.8)` (mean absolute inter-frame pixel diff across the 16 frames)
       - `sharp_score = min(1.0, laplacian_variance / 120.0)`
       - `glare_penalty = min(0.45, glare_ratio * 3.0)` (fraction of saturated pixels > 245, penalizing phone screen replays)
     - Note: When `models/final_mobilenetv3_lstm.pt` **is** present, `liveness_score` comes purely from `softmax(logits)[0]`.
6. **Decision & Persistence:**
   - **If `identity_match AND is_live`:** inserts into `attendance_records` with `marked_date`, `marked_time`, `verification_method='face_iris'`, scores, and `status='Present'`.
   - **Otherwise:** classifies `reason` (`Photo` if `temporal_motion < 0.45`, `Screen Replay` if `glare_ratio > 0.08`, `Video` for other low-liveness sequences, or `Identity Mismatch`), saves the middle frame as a JPEG under `app/static/uploads/fake_attempts/`, and inserts into `fake_attempt_logs`.

---

## 3. Database Schema (8 Tables)

Defined identically in `sql/mysql_schema.sql` (MySQL Community Edition) and `app/models/db_models.py` (SQLAlchemy ORM):

1. `users` — Admin/Teacher accounts (`username`, `full_name`, `role`, `password_hash`, `is_active`)
2. `classes_subjects` — Subject catalog (`code`, `name`, `department`, `semester`, `teacher_name`)
3. `students_master` — Student registry (`roll_no`, `full_name`, `qr_token`, `photo_path`, `fingerprint_enrolled`, `fingerprint_template_id`)
4. `face_iris_templates` — 1:1 with `students_master` (`face_embedding_json` storing 576 floats, `iris_reference_meta`)
5. `attendance_records` — Verified entries (`student_id`, `class_id`, `marked_date`, `marked_time`, `verification_method`, `face_match_score`, `liveness_score`, `status`)
6. `fake_attempt_logs` — Rejected attempts (`claimed_roll_no`, `student_id`, `class_id`, `reason`, `face_match_score`, `liveness_score`, `details`, `evidence_image_path`)
7. `fingerprint_device_logs` — USB/LAN fingerprint enrollment & sync history
8. `system_settings` — Key-value runtime thresholds (`face_match_threshold`, `liveness_threshold`, `fingerprint_device_ip`, etc.)

---

## 4. Security Measures

- **Password hashing:** `hashlib.pbkdf2_hmac("sha256", ..., 100_000)` with random 16-byte per-user salt (`app/services/auth_service.py`).
- **Bearer tokens:** HMAC-SHA256 signed base64url JSON payload with expiration (`TOKEN_TTL_SECONDS`, default 24 h) verified via `hmac.compare_digest`.
- **XSS prevention:** `escapeHtml()` applied to all dynamic DOM interpolations in `app/static/js/admin.js` and `app/static/js/mobile.js`.
- **Settings validation:** `PUT /api/settings` accepts only `ALLOWED_SETTING_KEYS` and enforces `0.0 <= threshold <= 1.0`.
- **Disk hygiene:** `DELETE /api/fake-attempts/{id}` removes the associated evidence JPEG from disk.
- **Change before production:** Replace default `APP_SECRET_KEY`, change seeded passwords (`admin123` / `teacher123`), restrict CORS `allow_origins` to your deployed frontend domain, and serve strictly over HTTPS.

---

## 5. REST API Reference

**Public (Mobile Scanner):**
- `GET /health` — Service health probe
- `GET /api/public/classes` — Class/subject dropdown list
- `GET /api/public/student-lookup/{identifier}` — Lookup by Roll No. or QR token
- `POST /api/verify-attendance` — Multipart form: `identifier`, `class_id`, `frames[]` (or `video`)

**Authenticated Admin/Teacher (`Authorization: Bearer <token>`):**
- `POST /api/auth/login`, `GET /api/auth/me`
- `GET /api/dashboard/stats`
- `GET / POST / DELETE /api/students`, `POST /api/students/{id}/photo`
- `GET / POST / DELETE /api/classes`
- `GET /api/attendance`, `GET /api/attendance/export` (CSV download)
- `GET / DELETE /api/fake-attempts`
- `GET /api/reports/summary` (by class, by student, spoof breakdown, **daily**, **monthly**)
- `GET / POST /api/users` (admin role required for `POST`)
- `GET /api/fingerprint/status`, `POST /api/fingerprint/enroll`, `POST /api/fingerprint/sync`
- `GET / PUT /api/settings`

---

## 6. Deployment Notes

- **Why PyTorch cannot run on Vercel serverless:** `torch` + `torchvision` + `opencv-python-headless` exceed Vercel's 250 MB unzipped function limit, and SQLite/uploads require persistent storage.
- **Recommended production topology:**
  - **Backend:** Included `Dockerfile` deployed to **Hugging Face Spaces (Docker, free 16 GB RAM CPU)**, **Render**, or **Railway**.
  - **Database:** Cloud MySQL (**Aiven / TiDB Cloud / Railway MySQL**) initialized with `sql/mysql_schema.sql` and connected via `DATABASE_URL`.
  - **Frontend:** `/mobile` and `/admin` hosted on Vercel with `vercel.json` rewrites proxying `/api/*` and `/static/uploads/*`.
  - **Android APK:** Wrap the HTTPS `/mobile` URL with **Capacitor** for native `CAMERA` permission without maintaining a separate Kotlin UI.

---

## 7. Quick Viva / Handover Q&A

**Q: Why MobileNetV3-Small + LSTM instead of only a CNN?**  
A: A single-frame CNN only inspects spatial texture, so a sharp printed photo or phone screen can fool it. Sampling 16 ordered frames and feeding their 576-d features into an LSTM captures **temporal cues** across time (micro-motion, blink/gaze variation, replay artifacts) while keeping the model compact (~1.78M parameters).

**Q: How does the system prevent one student from marking attendance for another?**  
A: Two-stage verification: the student enters/scans a claimed Roll No. or ID, and the backend compares the live face's 576-d embedding against the **specific student's registered template**. Even a live person fails with `Identity Mismatch` if they don't match the claimed ID.

**Q: Is the upstream research model's accuracy (`100%` on 34 test videos) guaranteed in a classroom?**  
A: No. As documented in the upstream repository README, that test set had only 34 videos, subject independence could not be verified, and a later 3-seed controlled ablation found mean pooling outperformed LSTM on the stronger retrospective split. Prospective classroom testing with your own enrolled dataset and a trained `.pt` checkpoint is required before claiming real-world accuracy.

**Q: How do we test it if the laptop/phone has no camera?**  
A: The `/mobile` page includes a file upload fallback (`video/*,image/*`) right below the capture button, and `tests/test_end_to_end.py` tests the full pipeline synthetically via `pytest`.
