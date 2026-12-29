"""End-to-end API and AI pipeline tests for AI Based Face Vote Detection System."""
import io
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


def _make_jpeg_bytes(seed: int = 0, shift: int = 0) -> bytes:
    """Create a synthetic textured image with natural spatial detail."""
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 210, size=(240, 240, 3), dtype=np.uint8)
    cv2.circle(img, (120 + shift, 120), 55, (200, 170, 140), -1)
    cv2.circle(img, (100 + shift, 105), 8, (30, 30, 30), -1)
    cv2.circle(img, (140 + shift, 105), 8, (30, 30, 30), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_pages_and_health(client):
    assert client.get("/health").status_code == 200
    assert client.get("/mobile").status_code == 200
    assert client.get("/admin").status_code == 200


def test_public_lookup_and_classes(client):
    classes_res = client.get("/api/public/classes")
    assert classes_res.status_code == 200
    assert len(classes_res.json()) >= 1

    st_res = client.get("/api/public/student-lookup/138")
    assert st_res.status_code == 200
    assert st_res.json()["roll_no"] == "138"

    qr_res = client.get("/api/public/student-lookup/PCP-CO-138")
    assert qr_res.status_code == 200
    assert qr_res.json()["roll_no"] == "138"


def test_admin_auth_and_verification_flow(client):
    login_res = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Enroll photo for student 138 (first student)
    students = client.get("/api/students", headers=headers).json()
    s138 = next(s for s in students if s["roll_no"] == "138")

    photo_bytes = _make_jpeg_bytes(seed=42, shift=0)
    up_res = client.post(
        f"/api/students/{s138['id']}/photo",
        headers=headers,
        files={"photo": ("138.jpg", io.BytesIO(photo_bytes), "image/jpeg")},
    )
    assert up_res.status_code == 200

    classes = client.get("/api/public/classes").json()
    cls_id = classes[0]["id"]

    # 1. Static identical frames -> rejected as Photo spoof
    static_files = [
        ("frames", (f"f_{i}.jpg", io.BytesIO(photo_bytes), "image/jpeg"))
        for i in range(16)
    ]
    spoof_res = client.post(
        "/api/verify-attendance",
        data={"identifier": "138", "class_id": str(cls_id)},
        files=static_files,
    )
    assert spoof_res.status_code == 200
    spoof_data = spoof_res.json()
    assert spoof_data["decision"] == "REJECTED"
    assert spoof_data["reason"] == "Photo"

    # 2. Live-like sequence with subtle temporal motion matching student 138 -> ACCEPTED
    live_files = [
        ("frames", (f"f_{i}.jpg", io.BytesIO(_make_jpeg_bytes(seed=42 + i, shift=(i % 5) - 2)), "image/jpeg"))
        for i in range(16)
    ]
    live_res = client.post(
        "/api/verify-attendance",
        data={"identifier": "138", "class_id": str(cls_id)},
        files=live_files,
    )
    assert live_res.status_code == 200
    live_data = live_res.json()
    assert live_data["decision"] == "ACCEPTED"
    assert live_data["attendance_marked"] is True

    # 2b. Shaken phone-screen photo spoof (bright glowing screen box + rigid hand jitter) -> REJECTED
    base_screen = np.full((240, 240, 3), 20, dtype=np.uint8)
    cv2.rectangle(base_screen, (45, 25), (195, 215), (215, 220, 235), -1)  # bright phone screen
    cv2.circle(base_screen, (120, 120), 42, (200, 170, 140), -1)
    cv2.circle(base_screen, (105, 108), 6, (30, 30, 30), -1)
    cv2.circle(base_screen, (135, 108), 6, (30, 30, 30), -1)
    phone_files = []
    for i in range(16):
        dx = (i % 4) - 1
        dy = ((i + 1) % 3) - 1
        shifted = np.roll(np.roll(base_screen, dx, axis=1), dy, axis=0)
        ok, sbuf = cv2.imencode(".jpg", shifted)
        assert ok
        phone_files.append(("frames", (f"p_{i}.jpg", io.BytesIO(sbuf.tobytes()), "image/jpeg")))
    phone_res = client.post(
        "/api/verify-attendance",
        data={"identifier": "138", "class_id": str(cls_id)},
        files=phone_files,
    )
    assert phone_res.status_code == 200
    phone_data = phone_res.json()
    assert phone_data["decision"] == "REJECTED"
    assert phone_data["reason"] in ("Screen Replay", "Photo")

    # 3. Fingerprint sync endpoint
    fp_res = client.post(
        "/api/fingerprint/sync",
        headers=headers,
        json={"roll_no": "138", "class_id": cls_id},
    )
    assert fp_res.status_code == 200
    assert fp_res.json()["synced"] is True

    # 4. Reports include daily and monthly aggregations
    rep_res = client.get("/api/reports/summary", headers=headers)
    assert rep_res.status_code == 200
    rep_data = rep_res.json()
    assert "daily" in rep_data and len(rep_data["daily"]) >= 1
    assert "monthly" in rep_data and len(rep_data["monthly"]) >= 1

    # 5. Settings validation rejects out-of-range thresholds
    bad_set = client.put("/api/settings", headers=headers, json={"face_match_threshold": "1.5"})
    assert bad_set.status_code == 400


def test_public_enroll_student_capture(client):
    photo_bytes = _make_jpeg_bytes(seed=99, shift=0)

    # Unauthenticated enrollment must be blocked (teachers only)
    unauth = client.post(
        "/api/public/enroll-student",
        data={"roll_no": "999", "full_name": "Unauthorized Student"},
        files={"photo": ("999.jpg", io.BytesIO(photo_bytes), "image/jpeg")},
    )
    assert unauth.status_code == 401

    # Teacher login succeeds and can enroll + edit students & subjects
    login_res = client.post("/api/auth/login", json={"username": "teacher", "password": "teacher123"})
    assert login_res.status_code == 200
    headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    res = client.post(
        "/api/public/enroll-student",
        headers=headers,
        data={
            "roll_no": "999",
            "full_name": "Demo Captured Student",
            "email": "demo999@pcpolytechnic.edu",
            "update_existing": "true",
        },
        files={"photo": ("999.jpg", io.BytesIO(photo_bytes), "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["roll_no"] == "999"
    assert body["qr_token"] == "PCP-CO-999"

    # Lookup immediately shows enrolled template
    lk = client.get("/api/public/student-lookup/999")
    assert lk.status_code == 200
    assert lk.json()["has_face_template"] is True

    # Edit student
    upd_st = client.put(
        f"/api/students/{body['id']}",
        headers=headers,
        json={
            "roll_no": "999",
            "full_name": "Demo Updated Student",
            "email": "updated999@pcpolytechnic.edu",
            "department": "Computer Engineering",
            "semester": "Final Year",
            "is_active": True,
        },
    )
    assert upd_st.status_code == 200
    assert upd_st.json()["full_name"] == "Demo Updated Student"

    # Create + Edit + Delete subject
    cls_res = client.post(
        "/api/classes",
        headers=headers,
        json={"code": "CO6I-TMP", "name": "Temp Subject", "teacher_name": "Mrs. P.S. Unde"},
    )
    assert cls_res.status_code == 200
    cls_id = cls_res.json()["id"]
    upd_cls = client.put(
        f"/api/classes/{cls_id}",
        headers=headers,
        json={"code": "CO6I-TMP", "name": "Updated Subject", "teacher_name": "Mrs. P.S. Unde"},
    )
    assert upd_cls.status_code == 200
    classes_list = client.get("/api/classes", headers=headers).json()
    assert any(c["id"] == cls_id and c["name"] == "Updated Subject" and "attendance_count" in c for c in classes_list)
    assert client.delete(f"/api/classes/{cls_id}", headers=headers).status_code == 200

    # Clean up test student
    del_res = client.delete(f"/api/students/{body['id']}", headers=headers)
    assert del_res.status_code == 200
