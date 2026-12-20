"""SQLAlchemy ORM models for the AI Based Face Vote Detection System."""
from datetime import date, datetime, time, timezone


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    Time,
)
from sqlalchemy.orm import relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    role = Column(String(32), nullable=False, default="teacher")  # admin | teacher
    password_hash = Column(String(255), nullable=False)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)


class ClassSubject(Base):
    __tablename__ = "classes_subjects"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(32), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False)
    department = Column(String(120), nullable=False, default="Computer Engineering")
    semester = Column(String(32), nullable=False, default="Odd Sem 2026-2027")
    teacher_name = Column(String(120), nullable=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)


class Student(Base):
    __tablename__ = "students_master"

    id = Column(Integer, primary_key=True, index=True)
    roll_no = Column(String(32), unique=True, nullable=False, index=True)
    full_name = Column(String(120), nullable=False)
    department = Column(String(120), nullable=False, default="Computer Engineering")
    semester = Column(String(32), nullable=False, default="Final Year")
    email = Column(String(160), nullable=True)
    qr_token = Column(String(128), unique=True, nullable=False)
    photo_path = Column(String(255), nullable=True)
    fingerprint_enrolled = Column(Boolean, nullable=False, default=False)
    fingerprint_template_id = Column(String(64), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime, nullable=False, default=utc_now)

    template = relationship(
        "FaceIrisTemplate",
        back_populates="student",
        uselist=False,
        cascade="all, delete-orphan",
    )


class FaceIrisTemplate(Base):
    __tablename__ = "face_iris_templates"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(
        Integer,
        ForeignKey("students_master.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    face_embedding_json = Column(Text, nullable=False)
    iris_reference_meta = Column(Text, nullable=True)
    updated_at = Column(DateTime, nullable=False, default=utc_now)

    student = relationship("Student", back_populates="template")


class AttendanceRecord(Base):
    __tablename__ = "attendance_records"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(
        Integer,
        ForeignKey("students_master.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    class_id = Column(
        Integer,
        ForeignKey("classes_subjects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    marked_date = Column(Date, nullable=False, default=date.today, index=True)
    marked_time = Column(Time, nullable=False, default=lambda: datetime.now().time().replace(microsecond=0))
    verification_method = Column(String(32), nullable=False, default="face_iris")
    face_match_score = Column(Float, nullable=False, default=0.0)
    liveness_score = Column(Float, nullable=False, default=0.0)
    liveness_label = Column(String(32), nullable=False, default="Real")
    status = Column(String(32), nullable=False, default="Present")
    created_at = Column(DateTime, nullable=False, default=utc_now)

    student = relationship("Student")
    class_subject = relationship("ClassSubject")


class FakeAttemptLog(Base):
    __tablename__ = "fake_attempt_logs"

    id = Column(Integer, primary_key=True, index=True)
    claimed_roll_no = Column(String(32), nullable=False, index=True)
    student_id = Column(
        Integer,
        ForeignKey("students_master.id", ondelete="SET NULL"),
        nullable=True,
    )
    class_id = Column(
        Integer,
        ForeignKey("classes_subjects.id", ondelete="SET NULL"),
        nullable=True,
    )
    reason = Column(String(64), nullable=False)  # Photo | Screen Replay | Video | Identity Mismatch | No Face Detected
    face_match_score = Column(Float, nullable=False, default=0.0)
    liveness_score = Column(Float, nullable=False, default=0.0)
    details = Column(Text, nullable=True)
    evidence_image_path = Column(String(255), nullable=True)
    attempted_at = Column(DateTime, nullable=False, default=utc_now, index=True)

    student = relationship("Student")
    class_subject = relationship("ClassSubject")


class FingerprintDeviceLog(Base):
    __tablename__ = "fingerprint_device_logs"

    id = Column(Integer, primary_key=True, index=True)
    device_name = Column(String(120), nullable=False, default="PC-Poly-FP-01 (USB/LAN)")
    student_id = Column(
        Integer,
        ForeignKey("students_master.id", ondelete="SET NULL"),
        nullable=True,
    )
    fingerprint_template_id = Column(String(64), nullable=False)
    action_type = Column(String(32), nullable=False)  # enroll | attendance_sync
    status = Column(String(32), nullable=False, default="Synced")
    synced_at = Column(DateTime, nullable=False, default=utc_now)

    student = relationship("Student")


class SystemSetting(Base):
    __tablename__ = "system_settings"

    setting_key = Column(String(64), primary_key=True)
    setting_value = Column(String(255), nullable=False)
    updated_at = Column(DateTime, nullable=False, default=utc_now)
