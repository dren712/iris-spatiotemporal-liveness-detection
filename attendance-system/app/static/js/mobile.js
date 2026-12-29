const classSelect = document.getElementById("classSelect");

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}
const rollInput = document.getElementById("rollInput");
const lookupBtn = document.getElementById("lookupBtn");
const lookupError = document.getElementById("lookupError");
const studentCard = document.getElementById("studentCard");
const startCaptureBtn = document.getElementById("startCaptureBtn");

const qrScanBtn = document.getElementById("qrScanBtn");
const qrScannerBox = document.getElementById("qrScannerBox");
const qrVideo = document.getElementById("qrVideo");
const qrStatus = document.getElementById("qrStatus");
const stopQrBtn = document.getElementById("stopQrBtn");

const step1 = document.getElementById("step-1");
const step2 = document.getElementById("step-2");
const step3 = document.getElementById("step-3");
const pill1 = document.getElementById("pill-1");
const pill2 = document.getElementById("pill-2");
const pill3 = document.getElementById("pill-3");

const liveVideo = document.getElementById("liveVideo");
const scanOverlay = document.getElementById("scanOverlay");
const captureBtn = document.getElementById("captureBtn");
const backToStep1Btn = document.getElementById("backToStep1Btn");
const captureProgressWrap = document.getElementById("captureProgressWrap");
const captureProgressBar = document.getElementById("captureProgressBar");
const captureStatusText = document.getElementById("captureStatusText");
const videoUploadInput = document.getElementById("videoUploadInput");
const uploadVerifyBtn = document.getElementById("uploadVerifyBtn");
const verifyError = document.getElementById("verifyError");
const captureCanvas = document.getElementById("captureCanvas");

const nextStudentBtn = document.getElementById("nextStudentBtn");

let selectedStudent = null;
let liveStream = null;
let qrStream = null;
let qrTimer = null;

async function loadClasses() {
  const res = await fetch("/api/public/classes");
  const classes = await res.json();
  classSelect.innerHTML = classes
    .map((c) => `<option value="${c.id}">${c.code} — ${c.name}</option>`)
    .join("");
}

function setStep(stepNum) {
  step1.classList.toggle("d-none", stepNum !== 1);
  step2.classList.toggle("d-none", stepNum !== 2);
  step3.classList.toggle("d-none", stepNum !== 3);

  [pill1, pill2, pill3].forEach((p, idx) => {
    p.classList.remove("active", "done");
    if (idx + 1 < stepNum) p.classList.add("done");
    if (idx + 1 === stepNum) p.classList.add("active");
  });
}

async function lookupStudent(identifier) {
  lookupError.classList.add("d-none");
  studentCard.classList.add("d-none");
  const id = identifier.trim();
  if (!id) return;

  try {
    const res = await fetch(`/api/public/student-lookup/${encodeURIComponent(id)}`);
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Student not found");
    }
    const st = await res.json();
    selectedStudent = st;
    const initials = st.full_name
      .split(" ")
      .slice(0, 2)
      .map((w) => w[0])
      .join("")
      .toUpperCase();
    document.getElementById("studentInitials").textContent = initials;
    document.getElementById("studentName").textContent = `${st.full_name} (Roll ${st.roll_no})`;
    document.getElementById("studentMeta").textContent = `${st.department} • ${st.semester}`;
    const badge = document.getElementById("templateBadge");
    if (st.has_face_template) {
      badge.className = "badge bg-success-subtle text-success mt-1";
      badge.textContent = "Face Template Registered";
    } else {
      badge.className = "badge bg-warning-subtle text-warning mt-1";
      badge.textContent = "No Photo Enrolled (Admin Enroll Needed)";
    }
    studentCard.classList.remove("d-none");
  } catch (e) {
    lookupError.textContent = e.message;
    lookupError.classList.remove("d-none");
  }
}

lookupBtn.addEventListener("click", () => lookupStudent(rollInput.value));
rollInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") lookupStudent(rollInput.value);
});
document.querySelectorAll(".chip-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    rollInput.value = btn.dataset.roll;
    lookupStudent(btn.dataset.roll);
  });
});

// QR Scanning using native BarcodeDetector when available
function stopQrCamera() {
  if (qrTimer) clearInterval(qrTimer);
  qrTimer = null;
  if (qrStream) {
    qrStream.getTracks().forEach((t) => t.stop());
    qrStream = null;
  }
  qrScannerBox.classList.add("d-none");
}

qrScanBtn.addEventListener("click", async () => {
  qrScannerBox.classList.remove("d-none");
  try {
    qrStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    qrVideo.srcObject = qrStream;
    if ("BarcodeDetector" in window) {
      const detector = new BarcodeDetector({ formats: ["qr_code"] });
      qrTimer = setInterval(async () => {
        try {
          const codes = await detector.detect(qrVideo);
          if (codes.length > 0) {
            const val = codes[0].rawValue;
            rollInput.value = val;
            stopQrCamera();
            lookupStudent(val);
          }
        } catch (_) {}
      }, 350);
    } else {
      qrStatus.textContent = "Browser BarcodeDetector not supported; enter Roll No. or QR token above.";
    }
  } catch (err) {
    qrStatus.textContent = "Camera unavailable. Please enter Roll No. manually.";
  }
});

stopQrBtn.addEventListener("click", stopQrCamera);

async function startLiveCamera() {
  verifyError.classList.add("d-none");
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    liveVideo.srcObject = liveStream;
    scanOverlay.textContent = "Look at camera • Hold steady";
  } catch (err) {
    scanOverlay.textContent = "Camera unavailable • Use upload below";
  }
}

function stopLiveCamera() {
  if (liveStream) {
    liveStream.getTracks().forEach((t) => t.stop());
    liveStream = null;
  }
}

startCaptureBtn.addEventListener("click", () => {
  if (!selectedStudent) return;
  stopQrCamera();
  document.getElementById("activeStudentBadge").textContent =
    `Roll ${selectedStudent.roll_no} • ${selectedStudent.full_name}`;
  setStep(2);
  startLiveCamera();
});

backToStep1Btn.addEventListener("click", () => {
  stopLiveCamera();
  setStep(1);
});

async function capture16FramesAndVerify() {
  if (!liveStream) {
    verifyError.textContent = "Live camera is not active. Use the upload option below.";
    verifyError.classList.remove("d-none");
    return;
  }
  verifyError.classList.add("d-none");
  captureBtn.disabled = true;
  captureProgressWrap.classList.remove("d-none");
  captureProgressBar.style.width = "0%";

  const w = liveVideo.videoWidth || 480;
  const h = liveVideo.videoHeight || 640;
  captureCanvas.width = w;
  captureCanvas.height = h;
  const ctx = captureCanvas.getContext("2d");

  const blobs = [];
  scanOverlay.textContent = "Blink naturally & hold steady...";
  for (let i = 0; i < 16; i++) {
    ctx.drawImage(liveVideo, 0, 0, w, h);
    const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.88));
    blobs.push(blob);
    const pct = Math.round(((i + 1) / 16) * 100);
    captureProgressBar.style.width = `${pct}%`;
    captureStatusText.textContent = `Capturing frame ${i + 1}/16 (blink naturally)...`;
    await new Promise((r) => setTimeout(r, 110));
  }

  captureStatusText.textContent = "Running Face Verification & MobileNetV3-Small + LSTM Liveness...";
  const formData = new FormData();
  formData.append("identifier", selectedStudent.roll_no);
  formData.append("class_id", classSelect.value);
  blobs.forEach((b, idx) => formData.append("frames", b, `frame_${idx}.jpg`));

  await submitVerification(formData);
  captureBtn.disabled = false;
  captureProgressWrap.classList.add("d-none");
}

captureBtn.addEventListener("click", capture16FramesAndVerify);

uploadVerifyBtn.addEventListener("click", async () => {
  const file = videoUploadInput.files[0];
  if (!file) {
    verifyError.textContent = "Please choose a video or image file first.";
    verifyError.classList.remove("d-none");
    return;
  }
  verifyError.classList.add("d-none");
  uploadVerifyBtn.disabled = true;
  captureStatusText.textContent = "Processing uploaded sample through AI pipeline...";

  const formData = new FormData();
  formData.append("identifier", selectedStudent.roll_no);
  formData.append("class_id", classSelect.value);
  if (file.type.startsWith("image/")) {
    formData.append("frames", file, file.name);
  } else {
    formData.append("video", file, file.name);
  }

  await submitVerification(formData);
  uploadVerifyBtn.disabled = false;
});

async function submitVerification(formData) {
  try {
    const res = await fetch("/api/verify-attendance", {
      method: "POST",
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Verification failed");
    stopLiveCamera();
    renderResult(data);
    setStep(3);
  } catch (err) {
    verifyError.textContent = err.message;
    verifyError.classList.remove("d-none");
  }
}

function renderResult(data) {
  const banner = document.getElementById("resultBanner");
  const icon = document.getElementById("resultIcon");
  const title = document.getElementById("resultTitle");
  const subtitle = document.getElementById("resultSubtitle");
  const evidenceWrap = document.getElementById("evidenceWrap");
  const evidenceImg = document.getElementById("evidenceImg");

  const v = data.verification;
  document.getElementById("resFaceScore").textContent =
    `${Math.round(v.face_match_score * 100)}% (${v.identity_match ? "Match" : "Mismatch"})`;
  document.getElementById("resLiveScore").textContent =
    `${Math.round(v.liveness_score * 100)}% (${v.liveness_label})`;

  if (data.attendance_marked) {
    banner.className = "result-banner accepted text-center p-3 rounded-4 mb-3";
    icon.className = "bi bi-check-circle-fill fs-1 text-success";
    title.textContent = "Attendance Marked";
    subtitle.textContent = `${data.student.full_name} • ${data.marked_date} ${data.marked_time}`;
    evidenceWrap.classList.add("d-none");
  } else {
    banner.className = "result-banner rejected text-center p-3 rounded-4 mb-3";
    icon.className = "bi bi-shield-exclamation fs-1 text-danger";
    title.textContent = `Rejected: ${data.reason}`;
    subtitle.textContent = "Spoof / mismatch attempt logged for admin review.";
    if (data.evidence_url) {
      evidenceImg.src = data.evidence_url;
      evidenceWrap.classList.remove("d-none");
    } else {
      evidenceWrap.classList.add("d-none");
    }
  }

  document.getElementById("resultDetailsList").innerHTML = `
    <li class="list-group-item d-flex justify-content-between"><span>Student</span><strong>${escapeHtml(data.student.full_name)} (${escapeHtml(data.student.roll_no)})</strong></li>
    <li class="list-group-item d-flex justify-content-between"><span>Class</span><strong>${escapeHtml(data.class_subject.code)}</strong></li>
    <li class="list-group-item d-flex justify-content-between"><span>Frames Processed</span><strong>${Number(v.frames_processed)} (224&times;224)</strong></li>
    <li class="list-group-item d-flex justify-content-between"><span>Face / Iris ROI</span><strong>${v.face_detected ? "Detected" : "Fallback"} / ${v.iris_extracted ? "Extracted" : "Full"}</strong></li>
    <li class="list-group-item d-flex justify-content-between"><span>Model Checkpoint</span><strong>${v.checkpoint_loaded ? "Trained .pt" : "ImageNet + Temporal"}</strong></li>
  `;
}

nextStudentBtn.addEventListener("click", () => {
  rollInput.value = "";
  selectedStudent = null;
  studentCard.classList.add("d-none");
  setStep(1);
});

// --- Mode Switch & Enroll Student (Capture Live Data) ---
const modeVerifyBtn = document.getElementById("modeVerifyBtn");
const modeEnrollBtn = document.getElementById("modeEnrollBtn");
const verifyStepPills = document.getElementById("verifyStepPills");
const enrollPanel = document.getElementById("enroll-panel");

const enrollForm = document.getElementById("enrollForm");
const enrollVideo = document.getElementById("enrollVideo");
const enrollPreview = document.getElementById("enrollPreview");
const enrollOval = document.getElementById("enrollOval");
const enrollCaptureBtn = document.getElementById("enrollCaptureBtn");
const enrollRetakeBtn = document.getElementById("enrollRetakeBtn");
const enrollPhotoInput = document.getElementById("enrollPhotoInput");
const enrollError = document.getElementById("enrollError");
const enrollSuccess = document.getElementById("enrollSuccess");
const enrollSubmitBtn = document.getElementById("enrollSubmitBtn");
const enrollGoVerifyBtn = document.getElementById("enrollGoVerifyBtn");

let enrollStream = null;
let capturedEnrollBlob = null;
let lastEnrolledRoll = "";
let teacherToken = localStorage.getItem("fv_token") || "";

const enrollAuthGate = document.getElementById("enrollAuthGate");
const enrollFormWrap = document.getElementById("enrollFormWrap");
const enrollLoginForm = document.getElementById("enrollLoginForm");
const enrollLoginError = document.getElementById("enrollLoginError");
const enrollLogoutBtn = document.getElementById("enrollLogoutBtn");

function updateEnrollAccessUI() {
  const authed = Boolean(teacherToken);
  enrollAuthGate.classList.toggle("d-none", authed);
  enrollFormWrap.classList.toggle("d-none", !authed);
  if (authed) {
    startEnrollCamera();
  } else {
    stopEnrollCamera();
  }
}

enrollLoginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  enrollLoginError.classList.add("d-none");
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: document.getElementById("enrollLoginUser").value.trim(),
        password: document.getElementById("enrollLoginPass").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Invalid teacher credentials");
    teacherToken = data.access_token;
    localStorage.setItem("fv_token", teacherToken);
    enrollLoginForm.reset();
    updateEnrollAccessUI();
  } catch (err) {
    enrollLoginError.textContent = err.message;
    enrollLoginError.classList.remove("d-none");
  }
});

enrollLogoutBtn.addEventListener("click", () => {
  teacherToken = "";
  localStorage.removeItem("fv_token");
  updateEnrollAccessUI();
});

async function startEnrollCamera() {
  try {
    enrollStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    enrollVideo.srcObject = enrollStream;
    enrollVideo.classList.remove("d-none");
    enrollOval.classList.remove("d-none");
    enrollPreview.classList.add("d-none");
  } catch (_) {
    enrollError.textContent = "Camera unavailable — upload a face photo below.";
    enrollError.classList.remove("d-none");
  }
}

function stopEnrollCamera() {
  if (enrollStream) {
    enrollStream.getTracks().forEach((t) => t.stop());
    enrollStream = null;
  }
}

function setMode(mode) {
  const isEnroll = mode === "enroll";
  modeVerifyBtn.classList.toggle("active", !isEnroll);
  modeVerifyBtn.setAttribute("aria-selected", String(!isEnroll));
  modeEnrollBtn.classList.toggle("active", isEnroll);
  modeEnrollBtn.setAttribute("aria-selected", String(isEnroll));

  verifyStepPills.classList.toggle("d-none", isEnroll);
  enrollPanel.classList.toggle("d-none", !isEnroll);

  if (isEnroll) {
    stopQrCamera();
    stopLiveCamera();
    step1.classList.add("d-none");
    step2.classList.add("d-none");
    step3.classList.add("d-none");
    enrollError.classList.add("d-none");
    enrollSuccess.classList.add("d-none");
    enrollGoVerifyBtn.classList.add("d-none");
    capturedEnrollBlob = null;
    enrollRetakeBtn.classList.add("d-none");
    updateEnrollAccessUI();
  } else {
    stopEnrollCamera();
    setStep(1);
  }
}

modeVerifyBtn.addEventListener("click", () => setMode("verify"));
modeEnrollBtn.addEventListener("click", () => setMode("enroll"));

enrollCaptureBtn.addEventListener("click", async () => {
  if (!enrollStream) {
    await startEnrollCamera();
    if (!enrollStream) return;
  }
  const w = enrollVideo.videoWidth || 640;
  const h = enrollVideo.videoHeight || 480;
  captureCanvas.width = w;
  captureCanvas.height = h;
  const ctx = captureCanvas.getContext("2d");
  ctx.drawImage(enrollVideo, 0, 0, w, h);
  capturedEnrollBlob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.9));
  enrollPreview.src = URL.createObjectURL(capturedEnrollBlob);
  enrollPreview.classList.remove("d-none");
  enrollVideo.classList.add("d-none");
  enrollOval.classList.add("d-none");
  enrollRetakeBtn.classList.remove("d-none");
  enrollError.classList.add("d-none");
});

enrollRetakeBtn.addEventListener("click", () => {
  capturedEnrollBlob = null;
  enrollPhotoInput.value = "";
  enrollPreview.classList.add("d-none");
  enrollVideo.classList.remove("d-none");
  enrollOval.classList.remove("d-none");
  enrollRetakeBtn.classList.add("d-none");
});

enrollPhotoInput.addEventListener("change", () => {
  const file = enrollPhotoInput.files[0];
  if (!file) return;
  capturedEnrollBlob = file;
  enrollPreview.src = URL.createObjectURL(file);
  enrollPreview.classList.remove("d-none");
  enrollVideo.classList.add("d-none");
  enrollOval.classList.add("d-none");
  enrollRetakeBtn.classList.remove("d-none");
  enrollError.classList.add("d-none");
});

enrollForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  enrollError.classList.add("d-none");
  enrollSuccess.classList.add("d-none");
  enrollGoVerifyBtn.classList.add("d-none");

  if (!capturedEnrollBlob) {
    enrollError.textContent = "Please capture a face photo or upload an image first.";
    enrollError.classList.remove("d-none");
    return;
  }

  enrollSubmitBtn.disabled = true;
  const fd = new FormData();
  fd.append("roll_no", document.getElementById("enrollRoll").value.trim());
  fd.append("full_name", document.getElementById("enrollName").value.trim());
  fd.append("email", document.getElementById("enrollEmail").value.trim());
  fd.append("department", document.getElementById("enrollDept").value.trim());
  fd.append("semester", document.getElementById("enrollSem").value.trim());
  fd.append("update_existing", document.getElementById("enrollUpdateExisting").checked ? "true" : "false");
  fd.append("photo", capturedEnrollBlob, "enroll.jpg");

  try {
    const res = await fetch("/api/public/enroll-student", {
      method: "POST",
      headers: teacherToken ? { Authorization: `Bearer ${teacherToken}` } : {},
      body: fd,
    });
    if (res.status === 401 || res.status === 403) {
      teacherToken = "";
      localStorage.removeItem("fv_token");
      updateEnrollAccessUI();
      throw new Error("Teacher session expired. Please sign in again.");
    }
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Enrollment failed");
    lastEnrolledRoll = data.roll_no;
    enrollSuccess.textContent = `${data.updated ? "Updated" : "Enrolled"} ${data.full_name} (Roll ${data.roll_no}) · QR: ${data.qr_token}`;
    enrollSuccess.classList.remove("d-none");
    enrollGoVerifyBtn.classList.remove("d-none");
  } catch (err) {
    enrollError.textContent = err.message;
    enrollError.classList.remove("d-none");
  } finally {
    enrollSubmitBtn.disabled = false;
  }
});

enrollGoVerifyBtn.addEventListener("click", () => {
  setMode("verify");
  rollInput.value = lastEnrolledRoll;
  lookupStudent(lastEnrolledRoll);
});

loadClasses();
