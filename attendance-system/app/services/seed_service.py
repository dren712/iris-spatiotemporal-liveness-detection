"""Seed initial users, Group 36 students, classes, and system settings."""
from datetime import date, datetime, time, timedelta, timezone
import json
import numpy as np
from sqlalchemy.orm import Session

from app.config import DEFAULT_FACE_MATCH_THRESHOLD, DEFAULT_LIVENESS_THRESHOLD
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
from app.services.auth_service import hash_password


def _synthetic_embedding(seed: int) -> str:
    rng = np.random.default_rng(seed)
    vec = rng.normal(0, 1, size=576).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    return json.dumps(vec.tolist())


def seed_database(db: Session):
    """Populate initial data idempotently on first startup."""
    if db.query(User).count() == 0:
        db.add_all(
            [
                User(
                    username="admin",
                    full_name="Prof. M.S. Malkar (H.O.D.)",
                    role="admin",
                    password_hash=hash_password("admin123"),
                ),
                User(
                    username="teacher",
                    full_name="Mrs. P.S. Unde (Project Guide)",
                    role="teacher",
                    password_hash=hash_password("teacher123"),
                ),
            ]
        )
        db.commit()

    if db.query(ClassSubject).count() == 0:
        db.add_all(
            [
                ClassSubject(
                    code="CO6I-AI",
                    name="Artificial Intelligence & Biometrics",
                    department="Computer Engineering",
                    semester="Odd Sem 2026-2027",
                    teacher_name="Mrs. P.S. Unde",
                ),
                ClassSubject(
                    code="CO6I-CAP",
                    name="Final Year Capstone Project",
                    department="Computer Engineering",
                    semester="Odd Sem 2026-2027",
                    teacher_name="Prof. M.S. Malkar",
                ),
                ClassSubject(
                    code="CO6I-SEC",
                    name="Network & Information Security",
                    department="Computer Engineering",
                    semester="Odd Sem 2026-2027",
                    teacher_name="Mrs. P.S. Unde",
                ),
            ]
        )
        db.commit()

    if db.query(Student).count() == 0:
        group36 = [
            ("138", "Pratiksha Sanjay Shelke", "pratiksha.138@pcpolytechnic.edu", True, "FP-138"),
            ("142", "Monali Vishwas Bhelke", "monali.142@pcpolytechnic.edu", True, "FP-142"),
            ("143", "Palak Sahebrao Nandale", "palak.143@pcpolytechnic.edu", False, None),
            ("144", "Gayatri Anil Pawar", "gayatri.144@pcpolytechnic.edu", False, None),
        ]
        for idx, (roll, name, email, fp_ok, fp_id) in enumerate(group36, start=1):
            st = Student(
                roll_no=roll,
                full_name=name,
                department="Computer Engineering",
                semester="Final Year (Group 36)",
                email=email,
                qr_token=f"PCP-CO-{roll}",
                fingerprint_enrolled=fp_ok,
                fingerprint_template_id=fp_id,
            )
            db.add(st)
            db.flush()
            db.add(
                FaceIrisTemplate(
                    student_id=st.id,
                    face_embedding_json=_synthetic_embedding(1000 + int(roll)),
                    iris_reference_meta="Default seeded template; upload student photo in Admin Panel to calibrate",
                )
            )
        db.commit()

        # Seed a few sample attendance and fake-attempt logs for dashboard visualization
        students = db.query(Student).all()
        first_class = db.query(ClassSubject).first()
        if students and first_class:
            today = date.today()
            db.add_all(
                [
                    AttendanceRecord(
                        student_id=students[0].id,
                        class_id=first_class.id,
                        marked_date=today,
                        marked_time=time(9, 5, 12),
                        verification_method="face_iris",
                        face_match_score=0.94,
                        liveness_score=0.91,
                        liveness_label="Real",
                        status="Present",
                    ),
                    AttendanceRecord(
                        student_id=students[1].id,
                        class_id=first_class.id,
                        marked_date=today - timedelta(days=1),
                        marked_time=time(9, 8, 40),
                        verification_method="fingerprint",
                        face_match_score=1.0,
                        liveness_score=1.0,
                        liveness_label="Real",
                        status="Present",
                    ),
                ]
            )
            db.add(
                FakeAttemptLog(
                    claimed_roll_no="143",
                    student_id=students[2].id,
                    class_id=first_class.id,
                    reason="Screen Replay",
                    face_match_score=0.81,
                    liveness_score=0.22,
                    details="MobileNetV3-Small + LSTM detected static screen glare replay attack",
                    attempted_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=2),
                )
            )
            db.add(
                FingerprintDeviceLog(
                    device_name="PC-Poly-FP-01 (USB/LAN)",
                    student_id=students[1].id,
                    fingerprint_template_id="FP-142",
                    action_type="attendance_sync",
                    status="Synced",
                )
            )
            db.commit()

    defaults = {
        "face_match_threshold": str(DEFAULT_FACE_MATCH_THRESHOLD),
        "liveness_threshold": str(DEFAULT_LIVENESS_THRESHOLD),
        "institution_name": "Pimpri Chinchwad Polytechnic, Nigdi, Pune",
        "department_name": "Department of Computer Engineering (Group 36)",
        "fingerprint_device_ip": "192.168.1.45:4370 (USB/LAN)",
    }
    for k, v in defaults.items():
        if not db.query(SystemSetting).filter(SystemSetting.setting_key == k).first():
            db.add(SystemSetting(setting_key=k, setting_value=v))
    db.commit()
