"""Student verification & attendance marking API routes (Mobile Web2 Scanner)."""
from datetime import date, datetime
import json
from pathlib import Path
from typing import List, Optional
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.config import (
    DEFAULT_FACE_MATCH_THRESHOLD,
    DEFAULT_LIVENESS_THRESHOLD,
    FAKE_UPLOAD_DIR,
    STUDENT_UPLOAD_DIR,
)
from app.database import get_db
from app.models.db_models import (
    AttendanceRecord,
    ClassSubject,
    FaceIrisTemplate,
    FakeAttemptLog,
    Student,
    SystemSetting,
    User,
)
from app.services.ai_pipeline import get_ai_pipeline
from app.services.auth_service import require_teacher

router = APIRouter(prefix="/api", tags=["Verification"])


def _get_threshold(db: Session, key: str, default: float) -> float:
    row = db.query(SystemSetting).filter(SystemSetting.setting_key == key).first()
    if row:
        try:
            return float(row.setting_value)
        except ValueError:
            pass
    return default


def _decode_uploaded_frames(files: List[UploadFile]) -> List[np.ndarray]:
    frames = []
    for f in files:
        raw = f.file.read()
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


def _decode_video_file(video_file: UploadFile) -> List[np.ndarray]:
    tmp_path = FAKE_UPLOAD_DIR / f"_tmp_{uuid.uuid4().hex}.webm"
    try:
        with open(tmp_path, "wb") as out:
            out.write(video_file.file.read())
        cap = cv2.VideoCapture(str(tmp_path))
        frames = []
        while len(frames) < 48:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        return frames
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@router.get("/public/classes")
def list_public_classes(db: Session = Depends(get_db)):
    classes = db.query(ClassSubject).order_by(ClassSubject.code).all()
    return [
        {
            "id": c.id,
            "code": c.code,
            "name": c.name,
            "department": c.department,
            "teacher_name": c.teacher_name,
        }
        for c in classes
    ]


@router.get("/public/student-lookup/{identifier}")
def lookup_student(identifier: str, db: Session = Depends(get_db)):
    ident = identifier.strip()
    student = (
        db.query(Student)
        .filter((Student.roll_no == ident) | (Student.qr_token == ident))
        .first()
    )
    if not student:
        raise HTTPException(status_code=404, detail=f"Student '{ident}' not found")
    return {
        "id": student.id,
        "roll_no": student.roll_no,
        "full_name": student.full_name,
        "department": student.department,
        "semester": student.semester,
        "qr_token": student.qr_token,
        "has_face_template": student.template is not None,
        "photo_url": student.photo_path,
    }


@router.post("/public/enroll-student")
def enroll_student_public(
    roll_no: str = Form(...),
    full_name: str = Form(...),
    department: str = Form("Computer Engineering"),
    semester: str = Form("Final Year"),
    email: Optional[str] = Form(None),
    update_existing: bool = Form(False),
    photo: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_teacher),
):
    """Capture and register a student with a live face photo & 576-d embedding (Teacher only)."""
    roll = roll_no.strip()
    name = full_name.strip()
    if not roll or not name:
        raise HTTPException(status_code=400, detail="Roll No. and Full Name are required.")

    raw = photo.file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid face photo image.")

    student = db.query(Student).filter(Student.roll_no == roll).first()
    updated = False
    if student:
        if not update_existing:
            raise HTTPException(
                status_code=400,
                detail=f"Roll No. {roll} is already enrolled. Enable 'Update existing' to replace photo.",
            )
        updated = True
    else:
        student = Student(
            roll_no=roll,
            full_name=name,
            department=department.strip() or "Computer Engineering",
            semester=semester.strip() or "Final Year",
            email=email.strip() if email and email.strip() else None,
            qr_token=f"PCP-CO-{roll}",
        )
        db.add(student)
        db.flush()

    fname = f"student_{roll}_{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(str(STUDENT_UPLOAD_DIR / fname), img)
    photo_url = f"/static/uploads/students/{fname}"
    student.photo_path = photo_url
    if updated:
        student.full_name = name
        student.department = department.strip() or student.department
        student.semester = semester.strip() or student.semester
        if email and email.strip():
            student.email = email.strip()

    face_detected, emb = get_ai_pipeline().extract_face_embedding(img)
    emb_json = json.dumps(emb)
    if student.template:
        student.template.face_embedding_json = emb_json
        student.template.iris_reference_meta = f"Captured via Mobile Enroll (face_detected={face_detected})"
    else:
        db.add(
            FaceIrisTemplate(
                student_id=student.id,
                face_embedding_json=emb_json,
                iris_reference_meta=f"Captured via Mobile Enroll (face_detected={face_detected})",
            )
        )
    db.commit()
    db.refresh(student)

    return {
        "status": "updated" if updated else "enrolled",
        "updated": updated,
        "id": student.id,
        "roll_no": student.roll_no,
        "full_name": student.full_name,
        "qr_token": student.qr_token,
        "face_detected": face_detected,
        "photo_url": student.photo_path,
    }


@router.post("/verify-attendance")
def verify_attendance(
    identifier: str = Form(..., description="Roll No. or QR token"),
    class_id: int = Form(...),
    frames: Optional[List[UploadFile]] = File(default=None),
    video: Optional[UploadFile] = File(default=None),
    db: Session = Depends(get_db),
):
    ident = identifier.strip()
    student = (
        db.query(Student)
        .filter((Student.roll_no == ident) | (Student.qr_token == ident))
        .first()
    )
    if not student:
        raise HTTPException(status_code=404, detail=f"Student '{ident}' is not registered.")

    cls = db.query(ClassSubject).filter(ClassSubject.id == class_id).first()
    if not cls:
        raise HTTPException(status_code=404, detail="Selected class/subject not found.")

    decoded_frames: List[np.ndarray] = []
    if frames:
        decoded_frames.extend(_decode_uploaded_frames(frames))
    if not decoded_frames and video is not None:
        decoded_frames.extend(_decode_video_file(video))

    if not decoded_frames:
        raise HTTPException(status_code=400, detail="No valid camera frames or video received.")

    pipeline = get_ai_pipeline()
    face_thresh = _get_threshold(db, "face_match_threshold", DEFAULT_FACE_MATCH_THRESHOLD)
    live_thresh = _get_threshold(db, "liveness_threshold", DEFAULT_LIVENESS_THRESHOLD)

    reg_emb_json = student.template.face_embedding_json if student.template else None
    result = pipeline.verify(
        frames_bgr=decoded_frames,
        registered_embedding_json=reg_emb_json,
        face_threshold=face_thresh,
        liveness_threshold=live_thresh,
    )

    now = datetime.now()
    if result.identity_match and result.is_live:
        record = AttendanceRecord(
            student_id=student.id,
            class_id=cls.id,
            marked_date=now.date(),
            marked_time=now.time().replace(microsecond=0),
            verification_method="face_iris",
            face_match_score=result.face_match_score,
            liveness_score=result.liveness_score,
            liveness_label=result.liveness_label,
            status="Present",
        )
        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "decision": "ACCEPTED",
            "attendance_marked": True,
            "record_id": record.id,
            "student": {"roll_no": student.roll_no, "full_name": student.full_name},
            "class_subject": {"code": cls.code, "name": cls.name},
            "marked_date": str(record.marked_date),
            "marked_time": str(record.marked_time),
            "verification": {
                "face_detected": result.face_detected,
                "iris_extracted": result.iris_extracted,
                "identity_match": result.identity_match,
                "face_match_score": result.face_match_score,
                "is_live": result.is_live,
                "liveness_score": result.liveness_score,
                "liveness_label": result.liveness_label,
                "temporal_motion": result.temporal_motion,
                "non_rigid_motion": result.non_rigid_motion,
                "screen_replay_score": result.screen_replay_score,
                "checkpoint_loaded": result.checkpoint_loaded,
                "frames_processed": 16,
            },
        }

    # Fake Attempt / Rejection Handling
    reason = result.rejection_reason or "Identity Mismatch"
    mid_frame = decoded_frames[len(decoded_frames) // 2]
    evidence_filename = f"fake_{student.roll_no}_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    evidence_path = FAKE_UPLOAD_DIR / evidence_filename
    cv2.imwrite(str(evidence_path), mid_frame)
    evidence_url = f"/static/uploads/fake_attempts/{evidence_filename}"

    fake_log = FakeAttemptLog(
        claimed_roll_no=student.roll_no,
        student_id=student.id,
        class_id=cls.id,
        reason=reason,
        face_match_score=result.face_match_score,
        liveness_score=result.liveness_score,
        details=(
            f"FaceMatch={result.face_match_score:.2f} (thresh {face_thresh:.2f}), "
            f"Liveness={result.liveness_score:.2f} (thresh {live_thresh:.2f}), "
            f"RawMotion={result.temporal_motion:.2f}, NonRigid={result.non_rigid_motion:.2f}, "
            f"ScreenCue={result.screen_replay_score:.2f}"
        ),
        evidence_image_path=evidence_url,
    )
    db.add(fake_log)
    db.commit()
    db.refresh(fake_log)

    return {
        "decision": "REJECTED",
        "attendance_marked": False,
        "fake_log_id": fake_log.id,
        "reason": reason,
        "evidence_url": evidence_url,
        "student": {"roll_no": student.roll_no, "full_name": student.full_name},
        "class_subject": {"code": cls.code, "name": cls.name},
        "verification": {
            "face_detected": result.face_detected,
            "iris_extracted": result.iris_extracted,
            "identity_match": result.identity_match,
            "face_match_score": result.face_match_score,
            "is_live": result.is_live,
            "liveness_score": result.liveness_score,
            "liveness_label": result.liveness_label,
            "temporal_motion": result.temporal_motion,
            "non_rigid_motion": result.non_rigid_motion,
            "screen_replay_score": result.screen_replay_score,
            "checkpoint_loaded": result.checkpoint_loaded,
            "frames_processed": 16,
        },
    }
