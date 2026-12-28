"""Application configuration with MySQL/SQLite and AI model settings."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
if os.getenv("VERCEL"):
    RUNTIME_DIR = Path("/tmp/face-vote-attendance")
    DATA_DIR = RUNTIME_DIR / "data"
    UPLOAD_DIR = RUNTIME_DIR / "uploads"
else:
    DATA_DIR = BASE_DIR / "data"
    UPLOAD_DIR = BASE_DIR / "app" / "static" / "uploads"
STUDENT_UPLOAD_DIR = UPLOAD_DIR / "students"
FAKE_UPLOAD_DIR = UPLOAD_DIR / "fake_attempts"

for d in (DATA_DIR, STUDENT_UPLOAD_DIR, FAKE_UPLOAD_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Default to SQLite for zero-config local execution; set DATABASE_URL for MySQL:
# e.g. mysql+pymysql://root:password@localhost:3306/face_vote_attendance
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{DATA_DIR / 'attendance.db'}",
)

SECRET_KEY = os.getenv("APP_SECRET_KEY", "pc-polytechnic-group36-face-vote-secret-2026")
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", "86400"))

# AI & Liveness configuration (matching iris-spatiotemporal-liveness-detection)
LIVENESS_CHECKPOINT_PATH = Path(
    os.getenv(
        "LIVENESS_CHECKPOINT_PATH",
        str(MODELS_DIR / "final_mobilenetv3_lstm.pt"),
    )
)
SEQUENCE_LENGTH = 16
IMAGE_SIZE = 224
DEFAULT_FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.62"))
DEFAULT_LIVENESS_THRESHOLD = float(os.getenv("LIVENESS_THRESHOLD", "0.50"))
