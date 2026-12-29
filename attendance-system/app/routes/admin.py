"""Admin Web Panel REST API routes (Dashboard, Students, Classes, Logs, Reports, Users, Fingerprint, Settings)."""
import csv
from datetime import date, datetime, timezone
import io
import json
from pathlib import Path
from typing import Optional
import uuid

import numpy as np
from PIL import Image
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import BASE_DIR, DATABASE_URL, LIVENESS_CHECKPOINT_PATH, STUDENT_UPLOAD_DIR
from app.database import get_db
from app.models.db_models import (
    AttendanceRecord,
    ClassSubject,
    FaceIrisTemplate,
    FakeAttemptLog,
    FingerprintDeviceLog,
    Student,
    SystemSetting,
    User,
)
from app.services.ai_pipeline import get_ai_pipeline
from app.services.auth_service import (
    create_access_token,
    get_current_user,
    hash_password,
    require_teacher,
    verify_password,
)

router = APIRouter(prefix="/api", tags=["Admin"])


# --- Auth ---
class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == payload.username.strip()).first()
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    if user.role not in ("teacher", "admin"):
        raise HTTPException(status_code=403, detail="Only teachers and admins can sign in")
    token = create_access_token(user.id, user.username, user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "full_name": user.full_name,
            "role": user.role,
        },
    }


@router.get("/auth/me")
def me(current_user: User = Depends(get_current_user)):
    return {
        "id": current_user.id,
        "username": current_user.username,
        "full_name": current_user.full_name,
        "role": current_user.role,
    }


# --- Dashboard ---
@router.get("/dashboard/stats")
def dashboard_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    today = date.today()
    total_students = db.query(Student).count()
    total_classes = db.query(ClassSubject).count()
    today_present = db.query(AttendanceRecord).filter(AttendanceRecord.marked_date == today).count()
    total_attendance = db.query(AttendanceRecord).count()
    total_fake = db.query(FakeAttemptLog).count()
    fingerprint_enrolled = db.query(Student).filter(Student.fingerprint_enrolled == True).count()

    recent_att = (
        db.query(AttendanceRecord)
        .order_by(AttendanceRecord.created_at.desc())
        .limit(6)
        .all()
    )
    recent_fake = (
        db.query(FakeAttemptLog)
        .order_by(FakeAttemptLog.attempted_at.desc())
        .limit(6)
        .all()
    )

    pipeline = get_ai_pipeline()
    return {
        "kpis": {
            "total_students": total_students,
            "total_classes": total_classes,
            "today_present": today_present,
            "total_attendance": total_attendance,
            "total_fake_attempts": total_fake,
            "fingerprint_enrolled": fingerprint_enrolled,
        },
        "system": {
            "db_backend": (
                "PostgreSQL (Supabase)"
                if DATABASE_URL.startswith(("postgres://", "postgresql"))
                else ("MySQL" if DATABASE_URL.startswith("mysql") else "SQLite (MySQL-compatible schema)")
            ),
            "liveness_model": "MobileNetV3-Small + LSTM (16x224x224)",
            "checkpoint_loaded": pipeline.checkpoint_loaded,
        },
        "recent_attendance": [
            {
                "id": r.id,
                "roll_no": r.student.roll_no if r.student else "-",
                "student_name": r.student.full_name if r.student else "-",
                "class_code": r.class_subject.code if r.class_subject else "-",
                "marked_date": str(r.marked_date),
                "marked_time": str(r.marked_time),
                "method": r.verification_method,
                "liveness_label": r.liveness_label,
            }
            for r in recent_att
        ],
        "recent_fake_attempts": [
            {
                "id": f.id,
                "claimed_roll_no": f.claimed_roll_no,
                "student_name": f.student.full_name if f.student else "Unknown",
                "reason": f.reason,
                "liveness_score": f.liveness_score,
                "attempted_at": f.attempted_at.strftime("%Y-%m-%d %H:%M:%S"),
                "evidence_url": f.evidence_image_path,
            }
            for f in recent_fake
        ],
    }


# --- Students ---
@router.get("/students")
def list_students(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    students = db.query(Student).order_by(Student.roll_no).all()
    return [
        {
            "id": s.id,
            "roll_no": s.roll_no,
            "full_name": s.full_name,
            "department": s.department,
            "semester": s.semester,
            "email": s.email,
            "qr_token": s.qr_token,
            "photo_url": s.photo_path,
            "has_face_template": s.template is not None,
            "fingerprint_enrolled": s.fingerprint_enrolled,
            "fingerprint_template_id": s.fingerprint_template_id,
            "is_active": s.is_active,
        }
        for s in students
    ]


@router.post("/students")
def create_student(
    roll_no: str = Form(...),
    full_name: str = Form(...),
    department: str = Form("Computer Engineering"),
    semester: str = Form("Final Year"),
    email: Optional[str] = Form(None),
    photo: Optional[UploadFile] = File(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    roll = roll_no.strip()
    if db.query(Student).filter(Student.roll_no == roll).first():
        raise HTTPException(status_code=400, detail=f"Roll No. {roll} already exists")

    photo_url = None
    embedding_json = None
    if photo is not None:
        raw = photo.file.read()
        try:
            with Image.open(io.BytesIO(raw)) as im:
                img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid student photo image")
        fname = f"student_{roll}_{uuid.uuid4().hex[:6]}.jpg"
        Image.fromarray(img).save(str(STUDENT_UPLOAD_DIR / fname), format="JPEG", quality=90)
        photo_url = f"/static/uploads/students/{fname}"
        _, emb = get_ai_pipeline().extract_face_embedding(img)
        embedding_json = json.dumps(emb)

    student = Student(
        roll_no=roll,
        full_name=full_name.strip(),
        department=department.strip(),
        semester=semester.strip(),
        email=email.strip() if email else None,
        qr_token=f"PCP-CO-{roll}",
        photo_path=photo_url,
    )
    db.add(student)
    db.flush()

    if embedding_json:
        db.add(
            FaceIrisTemplate(
                student_id=student.id,
                face_embedding_json=embedding_json,
                iris_reference_meta="Enrolled via Admin Web Panel photo upload",
            )
        )
    db.commit()
    db.refresh(student)
    return {"id": student.id, "roll_no": student.roll_no, "full_name": student.full_name, "qr_token": student.qr_token}


@router.post("/students/{student_id}/photo")
def update_student_photo(
    student_id: int,
    photo: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")

    raw = photo.file.read()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    fname = f"student_{student.roll_no}_{uuid.uuid4().hex[:6]}.jpg"
    Image.fromarray(img).save(str(STUDENT_UPLOAD_DIR / fname), format="JPEG", quality=90)
    student.photo_path = f"/static/uploads/students/{fname}"

    face_detected, emb = get_ai_pipeline().extract_face_embedding(img)
    emb_json = json.dumps(emb)
    if student.template:
        student.template.face_embedding_json = emb_json
        student.template.iris_reference_meta = f"Updated photo (face_detected={face_detected})"
    else:
        db.add(
            FaceIrisTemplate(
                student_id=student.id,
                face_embedding_json=emb_json,
                iris_reference_meta=f"Enrolled photo (face_detected={face_detected})",
            )
        )
    db.commit()
    return {"status": "ok", "face_detected": face_detected, "photo_url": student.photo_path}


class StudentUpdate(BaseModel):
    roll_no: str
    full_name: str
    department: str = "Computer Engineering"
    semester: str = "Final Year"
    email: Optional[str] = None
    is_active: bool = True


@router.put("/students/{student_id}")
def update_student(
    student_id: int,
    payload: StudentUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    new_roll = payload.roll_no.strip()
    if not new_roll or not payload.full_name.strip():
        raise HTTPException(status_code=400, detail="Roll No. and Full Name are required")
    existing = db.query(Student).filter(Student.roll_no == new_roll, Student.id != student_id).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Roll No. {new_roll} is already used by another student")

    student.roll_no = new_roll
    student.qr_token = f"PCP-CO-{new_roll}"
    student.full_name = payload.full_name.strip()
    student.department = payload.department.strip() or "Computer Engineering"
    student.semester = payload.semester.strip() or "Final Year"
    student.email = payload.email.strip() if payload.email and payload.email.strip() else None
    student.is_active = bool(payload.is_active)
    db.commit()
    db.refresh(student)
    return {
        "id": student.id,
        "roll_no": student.roll_no,
        "full_name": student.full_name,
        "qr_token": student.qr_token,
        "is_active": student.is_active,
    }


@router.delete("/students/{student_id}")
def delete_student(
    student_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    db.delete(student)
    db.commit()
    return {"deleted": True}


# --- Classes / Subjects ---
class ClassCreate(BaseModel):
    code: str
    name: str
    department: str = "Computer Engineering"
    semester: str = "Odd Sem 2026-2027"
    teacher_name: Optional[str] = "Mrs. P.S. Unde"


@router.get("/classes")
def list_classes(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    counts = dict(
        db.query(AttendanceRecord.class_id, func.count(AttendanceRecord.id))
        .group_by(AttendanceRecord.class_id)
        .all()
    )
    return [
        {
            "id": c.id,
            "code": c.code,
            "name": c.name,
            "department": c.department,
            "semester": c.semester,
            "teacher_name": c.teacher_name,
            "attendance_count": int(counts.get(c.id, 0)),
        }
        for c in db.query(ClassSubject).order_by(ClassSubject.code).all()
    ]


@router.post("/classes")
def create_class(
    payload: ClassCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    code = payload.code.strip().upper()
    name = payload.name.strip()
    if not code or not name:
        raise HTTPException(status_code=400, detail="Subject code and name are required")
    if db.query(ClassSubject).filter(ClassSubject.code == code).first():
        raise HTTPException(status_code=400, detail="Subject code already exists")
    cls = ClassSubject(
        code=code,
        name=name,
        department=payload.department.strip() or "Computer Engineering",
        semester=payload.semester.strip() or "Odd Sem 2026-2027",
        teacher_name=payload.teacher_name.strip() if payload.teacher_name else current_user.full_name,
    )
    db.add(cls)
    db.commit()
    db.refresh(cls)
    return {"id": cls.id, "code": cls.code, "name": cls.name}


@router.put("/classes/{class_id}")
def update_class(
    class_id: int,
    payload: ClassCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    cls = db.query(ClassSubject).filter(ClassSubject.id == class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Subject not found")
    code = payload.code.strip().upper()
    name = payload.name.strip()
    if not code or not name:
        raise HTTPException(status_code=400, detail="Subject code and name are required")
    dup = db.query(ClassSubject).filter(ClassSubject.code == code, ClassSubject.id != class_id).first()
    if dup:
        raise HTTPException(status_code=400, detail=f"Subject code {code} already exists")
    cls.code = code
    cls.name = name
    cls.department = payload.department.strip() or "Computer Engineering"
    cls.semester = payload.semester.strip() or "Odd Sem 2026-2027"
    cls.teacher_name = payload.teacher_name.strip() if payload.teacher_name else None
    db.commit()
    db.refresh(cls)
    return {"id": cls.id, "code": cls.code, "name": cls.name}


@router.delete("/classes/{class_id}")
def delete_class(
    class_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    cls = db.query(ClassSubject).filter(ClassSubject.id == class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Class not found")
    db.delete(cls)
    db.commit()
    return {"deleted": True}


# --- Attendance Records ---
@router.get("/attendance")
def list_attendance(
    class_id: Optional[int] = None,
    marked_date: Optional[str] = None,
    roll_no: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    q = db.query(AttendanceRecord).join(Student).join(ClassSubject)
    if class_id:
        q = q.filter(AttendanceRecord.class_id == class_id)
    if marked_date:
        q = q.filter(AttendanceRecord.marked_date == date.fromisoformat(marked_date))
    if roll_no:
        q = q.filter(Student.roll_no.ilike(f"%{roll_no.strip()}%"))
    rows = q.order_by(AttendanceRecord.marked_date.desc(), AttendanceRecord.marked_time.desc()).all()
    return [
        {
            "id": r.id,
            "roll_no": r.student.roll_no,
            "student_name": r.student.full_name,
            "class_code": r.class_subject.code,
            "class_name": r.class_subject.name,
            "marked_date": str(r.marked_date),
            "marked_time": str(r.marked_time),
            "method": r.verification_method,
            "face_match_score": r.face_match_score,
            "liveness_score": r.liveness_score,
            "liveness_label": r.liveness_label,
            "status": r.status,
        }
        for r in rows
    ]


@router.get("/attendance/export")
def export_attendance_csv(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    rows = (
        db.query(AttendanceRecord)
        .join(Student)
        .join(ClassSubject)
        .order_by(AttendanceRecord.marked_date.desc(), AttendanceRecord.marked_time.desc())
        .all()
    )
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Roll No", "Student Name", "Class Code", "Class Name", "Date", "Time", "Method", "Face Score", "Liveness Score", "Status"])
    for r in rows:
        writer.writerow([
            r.id, r.student.roll_no, r.student.full_name,
            r.class_subject.code, r.class_subject.name,
            r.marked_date, r.marked_time, r.verification_method,
            r.face_match_score, r.liveness_score, r.status,
        ])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance_report.csv"},
    )


# --- Fake Attempt Logs ---
@router.get("/fake-attempts")
def list_fake_attempts(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    rows = db.query(FakeAttemptLog).order_by(FakeAttemptLog.attempted_at.desc()).all()
    return [
        {
            "id": f.id,
            "claimed_roll_no": f.claimed_roll_no,
            "student_name": f.student.full_name if f.student else "Unknown",
            "class_code": f.class_subject.code if f.class_subject else "-",
            "reason": f.reason,
            "face_match_score": f.face_match_score,
            "liveness_score": f.liveness_score,
            "details": f.details,
            "evidence_url": f.evidence_image_path,
            "attempted_at": f.attempted_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
        for f in rows
    ]


@router.delete("/fake-attempts/{log_id}")
def delete_fake_attempt(
    log_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    row = db.query(FakeAttemptLog).filter(FakeAttemptLog.id == log_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="Log not found")
    if row.evidence_image_path and row.evidence_image_path.startswith("/static/"):
        file_path = BASE_DIR / "app" / row.evidence_image_path.lstrip("/")
        if file_path.exists() and file_path.is_file():
            file_path.unlink(missing_ok=True)
    db.delete(row)
    db.commit()
    return {"deleted": True}


# --- Reports ---
@router.get("/reports/summary")
def reports_summary(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    by_class = (
        db.query(ClassSubject.code, ClassSubject.name, func.count(AttendanceRecord.id))
        .outerjoin(AttendanceRecord, ClassSubject.id == AttendanceRecord.class_id)
        .group_by(ClassSubject.id)
        .all()
    )
    by_student = (
        db.query(Student.roll_no, Student.full_name, func.count(AttendanceRecord.id))
        .outerjoin(AttendanceRecord, Student.id == AttendanceRecord.student_id)
        .group_by(Student.id)
        .order_by(Student.roll_no)
        .all()
    )
    spoof_breakdown = (
        db.query(FakeAttemptLog.reason, func.count(FakeAttemptLog.id))
        .group_by(FakeAttemptLog.reason)
        .all()
    )
    all_records = db.query(AttendanceRecord.marked_date).all()
    daily_counts: dict[str, int] = {}
    monthly_counts: dict[str, int] = {}
    for (dt,) in all_records:
        d_key = dt.isoformat()
        m_key = dt.strftime("%Y-%m")
        daily_counts[d_key] = daily_counts.get(d_key, 0) + 1
        monthly_counts[m_key] = monthly_counts.get(m_key, 0) + 1

    return {
        "by_class": [{"code": c, "name": n, "count": cnt} for c, n, cnt in by_class],
        "by_student": [{"roll_no": r, "full_name": n, "count": cnt} for r, n, cnt in by_student],
        "spoof_breakdown": [{"reason": r, "count": cnt} for r, cnt in spoof_breakdown],
        "daily": [{"date": k, "count": v} for k, v in sorted(daily_counts.items(), reverse=True)],
        "monthly": [{"month": k, "count": v} for k, v in sorted(monthly_counts.items(), reverse=True)],
    }


# --- Users ---
class UserCreate(BaseModel):
    username: str
    full_name: str
    role: str = "teacher"
    password: str


@router.get("/users")
def list_users(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    return [
        {
            "id": u.id,
            "username": u.username,
            "full_name": u.full_name,
            "role": u.role,
            "is_active": u.is_active,
        }
        for u in db.query(User).order_by(User.id).all()
    ]


@router.post("/users")
def create_user(
    payload: UserCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin role required")
    if db.query(User).filter(User.username == payload.username.strip()).first():
        raise HTTPException(status_code=400, detail="Username already exists")
    u = User(
        username=payload.username.strip(),
        full_name=payload.full_name.strip(),
        role=payload.role if payload.role in ("admin", "teacher") else "teacher",
        password_hash=hash_password(payload.password),
    )
    db.add(u)
    db.commit()
    db.refresh(u)
    return {"id": u.id, "username": u.username, "role": u.role}


# --- Biometric Fingerprint Machine ---
class FingerprintEnrollRequest(BaseModel):
    student_id: int
    template_id: Optional[str] = None


class FingerprintSyncRequest(BaseModel):
    roll_no: str
    class_id: int


@router.get("/fingerprint/status")
def fingerprint_status(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    logs = db.query(FingerprintDeviceLog).order_by(FingerprintDeviceLog.synced_at.desc()).limit(20).all()
    ip_setting = db.query(SystemSetting).filter(SystemSetting.setting_key == "fingerprint_device_ip").first()
    return {
        "device_name": "PC-Poly-FP-01 (Optical USB/LAN)",
        "connection": ip_setting.setting_value if ip_setting else "192.168.1.45:4370 (USB/LAN)",
        "online": True,
        "logs": [
            {
                "id": l.id,
                "student_name": l.student.full_name if l.student else "-",
                "roll_no": l.student.roll_no if l.student else "-",
                "template_id": l.fingerprint_template_id,
                "action_type": l.action_type,
                "status": l.status,
                "synced_at": l.synced_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for l in logs
        ],
    }


@router.post("/fingerprint/enroll")
def fingerprint_enroll(
    payload: FingerprintEnrollRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    student = db.query(Student).filter(Student.id == payload.student_id).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    tpl_id = payload.template_id or f"FP-{student.roll_no}"
    student.fingerprint_enrolled = True
    student.fingerprint_template_id = tpl_id
    db.add(
        FingerprintDeviceLog(
            student_id=student.id,
            fingerprint_template_id=tpl_id,
            action_type="enroll",
            status="Enrolled",
        )
    )
    db.commit()
    return {"enrolled": True, "template_id": tpl_id}


@router.post("/fingerprint/sync")
def fingerprint_sync(
    payload: FingerprintSyncRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    student = db.query(Student).filter(Student.roll_no == payload.roll_no.strip()).first()
    if not student:
        raise HTTPException(status_code=404, detail="Student not found")
    if not student.fingerprint_enrolled:
        raise HTTPException(status_code=400, detail="Student fingerprint is not enrolled on device")
    cls = db.query(ClassSubject).filter(ClassSubject.id == payload.class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Class not found")

    now = datetime.now()
    rec = AttendanceRecord(
        student_id=student.id,
        class_id=cls.id,
        marked_date=now.date(),
        marked_time=now.time().replace(microsecond=0),
        verification_method="fingerprint",
        face_match_score=1.0,
        liveness_score=1.0,
        liveness_label="Real",
        status="Present",
    )
    db.add(rec)
    db.add(
        FingerprintDeviceLog(
            student_id=student.id,
            fingerprint_template_id=student.fingerprint_template_id or f"FP-{student.roll_no}",
            action_type="attendance_sync",
            status="Synced",
        )
    )
    db.commit()
    return {"synced": True, "student": student.full_name, "class": cls.code}


# --- Settings ---
@router.get("/settings")
def get_settings(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    rows = db.query(SystemSetting).all()
    data = {r.setting_key: r.setting_value for r in rows}
    data["checkpoint_path"] = str(LIVENESS_CHECKPOINT_PATH)
    data["checkpoint_loaded"] = str(get_ai_pipeline().checkpoint_loaded)
    return data


ALLOWED_SETTING_KEYS = {
    "face_match_threshold",
    "liveness_threshold",
    "institution_name",
    "department_name",
    "fingerprint_device_ip",
}


@router.put("/settings")
def update_settings(
    payload: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    for k, v in payload.items():
        if k not in ALLOWED_SETTING_KEYS:
            continue
        if k in ("face_match_threshold", "liveness_threshold"):
            try:
                val = float(v)
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"Invalid numeric value for {k}")
            if not 0.0 <= val <= 1.0:
                raise HTTPException(status_code=400, detail=f"{k} must be between 0.0 and 1.0")
        row = db.query(SystemSetting).filter(SystemSetting.setting_key == k).first()
        if row:
            row.setting_value = str(v)
            row.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
        else:
            db.add(SystemSetting(setting_key=k, setting_value=str(v)))
    db.commit()
    return {"updated": True}
