let token = localStorage.getItem("fv_token") || "";

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const loginView = document.getElementById("loginView");
const adminShell = document.getElementById("adminShell");
const loginForm = document.getElementById("loginForm");
const loginError = document.getElementById("loginError");

async function api(url, opts = {}) {
  const headers = opts.headers || {};
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(url, { ...opts, headers });
  if (res.status === 401) {
    logout();
    throw new Error("Session expired");
  }
  return res;
}

function logout() {
  token = "";
  localStorage.removeItem("fv_token");
  adminShell.classList.add("d-none");
  loginView.classList.remove("d-none");
}

document.getElementById("logoutBtn").addEventListener("click", logout);

loginForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  loginError.classList.add("d-none");
  const username = document.getElementById("loginUser").value;
  const password = document.getElementById("loginPass").value;
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Login failed");
    token = data.access_token;
    localStorage.setItem("fv_token", token);
    initShell(data.user);
  } catch (err) {
    loginError.textContent = err.message;
    loginError.classList.remove("d-none");
  }
});

async function initShell(user) {
  loginView.classList.add("d-none");
  adminShell.classList.remove("d-none");
  document.getElementById("currentUserBadge").textContent = `${user.full_name} (${user.role})`;
  await loadDashboard();
}

// Tab switching
document.querySelectorAll("#sidebarNav .nav-link").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#sidebarNav .nav-link").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.add("d-none"));
    document.getElementById(`tab-${tab}`).classList.remove("d-none");
    document.getElementById("pageTitle").textContent = btn.textContent.trim();

    if (tab === "dashboard") loadDashboard();
    if (tab === "students") loadStudents();
    if (tab === "classes") loadClasses();
    if (tab === "attendance") loadAttendance();
    if (tab === "fake") loadFakeAttempts();
    if (tab === "reports") loadReports();
    if (tab === "fingerprint") loadFingerprint();
    if (tab === "users") loadUsers();
    if (tab === "settings") loadSettings();
  });
});

async function loadDashboard() {
  const res = await api("/api/dashboard/stats");
  const d = await res.json();
  const k = d.kpis;
  const cards = [
    ["Total Students", k.total_students, "primary"],
    ["Today Present", k.today_present, "success"],
    ["Total Attendance", k.total_attendance, "info"],
    ["Fake Attempts", k.total_fake_attempts, "danger"],
  ];
  document.getElementById("kpiCards").innerHTML = cards
    .map(
      ([label, val, color]) => `
      <div class="col-6 col-md-3">
        <div class="card border-0 shadow-sm rounded-4 p-3">
          <div class="small text-secondary">${label}</div>
          <div class="h3 fw-bold text-${color} mb-0">${val}</div>
        </div>
      </div>`
    )
    .join("");

  document.getElementById("systemInfoBanner").innerHTML = `
    <div><strong>AI Model:</strong> ${d.system.liveness_model} (${d.system.checkpoint_loaded ? "Trained .pt Loaded" : "ImageNet + Temporal Calibration"})</div>
    <div><strong>Database:</strong> ${d.system.db_backend}</div>
  `;

  document.getElementById("recentAttBody").innerHTML = d.recent_attendance
    .map(
      (r) => `<tr><td>${escapeHtml(r.roll_no)}</td><td>${escapeHtml(r.student_name)}</td><td>${escapeHtml(r.class_code)}</td><td>${escapeHtml(r.marked_date)} ${escapeHtml(r.marked_time)}</td><td><span class="badge bg-success-subtle text-success">${escapeHtml(r.method)}</span></td></tr>`
    )
    .join("");

  document.getElementById("recentFakeBody").innerHTML = d.recent_fake_attempts
    .map(
      (f) => `<tr><td>${escapeHtml(f.claimed_roll_no)}</td><td><span class="badge bg-danger-subtle text-danger">${escapeHtml(f.reason)}</span></td><td>${Math.round(f.liveness_score * 100)}%</td><td>${escapeHtml(f.attempted_at)}</td></tr>`
    )
    .join("");
}

let studentsCache = [];
let classesCache = [];
let activeCamStudentId = null;
let adminCamStream = null;

async function refreshTeacherOptions() {
  try {
    const res = await api("/api/users");
    if (!res.ok) return;
    const users = await res.json();
    document.getElementById("teacherOptions").innerHTML = users
      .map((u) => `<option value="${escapeHtml(u.full_name)}"></option>`)
      .join("");
  } catch (_) {}
}

async function loadStudents() {
  const res = await api("/api/students");
  const rows = await res.json();
  studentsCache = rows;
  document.getElementById("studentsBody").innerHTML = rows
    .map(
      (s) => `
      <tr>
        <td class="fw-bold">${escapeHtml(s.roll_no)}</td>
        <td>
          ${escapeHtml(s.full_name)}
          ${s.is_active === false ? '<span class="badge bg-secondary ms-1">Inactive</span>' : ""}
        </td>
        <td>
          <button type="button" class="btn btn-sm btn-outline-dark py-0 px-2" onclick="openQrModal(${Number(s.id)})">
            <i class="bi bi-qr-code me-1"></i>${escapeHtml(s.qr_token)}
          </button>
        </td>
        <td>${s.has_face_template ? '<span class="badge bg-success">Registered</span>' : '<span class="badge bg-warning">Missing</span>'}</td>
        <td>${s.fingerprint_enrolled ? `<span class="badge bg-info text-dark">${escapeHtml(s.fingerprint_template_id)}</span>` : `<button class="btn btn-outline-secondary btn-sm" onclick="enrollFp(${Number(s.id)})">Enroll FP</button>`}</td>
        <td class="d-flex flex-wrap gap-1">
          <button class="btn btn-sm btn-outline-success" title="Live Camera Face Capture" onclick="openCamEnroll(${Number(s.id)})"><i class="bi bi-camera"></i></button>
          <label class="btn btn-sm btn-outline-primary mb-0" title="Upload Photo">
            <i class="bi bi-upload"></i><input type="file" accept="image/*" hidden onchange="uploadStudentPhoto(${Number(s.id)}, this.files[0])" />
          </label>
          <button class="btn btn-sm btn-outline-secondary" title="Edit Student" onclick="openEditStudent(${Number(s.id)})"><i class="bi bi-pencil"></i></button>
          <button class="btn btn-sm btn-outline-danger" title="Delete Student" onclick="deleteStudent(${Number(s.id)})"><i class="bi bi-trash"></i></button>
        </td>
      </tr>`
    )
    .join("");
}

window.openEditStudent = (id) => {
  const s = studentsCache.find((x) => x.id === id);
  if (!s) return;
  document.getElementById("editStudentId").value = s.id;
  document.getElementById("editStudentRoll").value = s.roll_no;
  document.getElementById("editStudentName").value = s.full_name;
  document.getElementById("editStudentEmail").value = s.email || "";
  document.getElementById("editStudentDept").value = s.department || "Computer Engineering";
  document.getElementById("editStudentSem").value = s.semester || "Final Year";
  document.getElementById("editStudentActive").checked = s.is_active !== false;
  new bootstrap.Modal(document.getElementById("editStudentModal")).show();
};

document.getElementById("editStudentForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const id = document.getElementById("editStudentId").value;
  const res = await api(`/api/students/${id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      roll_no: document.getElementById("editStudentRoll").value,
      full_name: document.getElementById("editStudentName").value,
      email: document.getElementById("editStudentEmail").value,
      department: document.getElementById("editStudentDept").value,
      semester: document.getElementById("editStudentSem").value,
      is_active: document.getElementById("editStudentActive").checked,
    }),
  });
  if (res.ok) {
    bootstrap.Modal.getInstance(document.getElementById("editStudentModal")).hide();
    loadStudents();
  } else {
    alert((await res.json()).detail || "Update failed");
  }
});

window.openQrModal = (id) => {
  const s = studentsCache.find((x) => x.id === id);
  if (!s) return;
  document.getElementById("qrModalName").textContent = `${s.full_name} (Roll ${s.roll_no})`;
  document.getElementById("qrModalMeta").textContent = `${s.department} • ${s.semester}`;
  document.getElementById("qrModalToken").textContent = s.qr_token;
  document.getElementById("qrModalImg").src =
    `https://api.qrserver.com/v1/create-qr-code/?size=200x200&data=${encodeURIComponent(s.qr_token)}`;
  new bootstrap.Modal(document.getElementById("qrModal")).show();
};

function stopAdminCam() {
  if (adminCamStream) {
    adminCamStream.getTracks().forEach((t) => t.stop());
    adminCamStream = null;
  }
}

document.getElementById("cameraEnrollModal").addEventListener("hidden.bs.modal", stopAdminCam);

window.openCamEnroll = async (id) => {
  const s = studentsCache.find((x) => x.id === id);
  if (!s) return;
  activeCamStudentId = id;
  document.getElementById("camEnrollTitle").textContent = `Capture Face — ${s.full_name} (${s.roll_no})`;
  document.getElementById("camEnrollStatus").textContent = "Align student face and click Capture & Save Embedding.";
  new bootstrap.Modal(document.getElementById("cameraEnrollModal")).show();
  try {
    adminCamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    document.getElementById("adminCamVideo").srcObject = adminCamStream;
  } catch (_) {
    document.getElementById("camEnrollStatus").textContent = "Camera unavailable — use the upload icon instead.";
  }
};

document.getElementById("adminCamSaveBtn").addEventListener("click", async () => {
  if (!adminCamStream || !activeCamStudentId) return;
  const video = document.getElementById("adminCamVideo");
  const canvas = document.getElementById("adminCamCanvas");
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.9));
  const fd = new FormData();
  fd.append("photo", blob, "capture.jpg");
  const res = await api(`/api/students/${activeCamStudentId}/photo`, { method: "POST", body: fd });
  if (res.ok) {
    stopAdminCam();
    bootstrap.Modal.getInstance(document.getElementById("cameraEnrollModal")).hide();
    loadStudents();
  } else {
    document.getElementById("camEnrollStatus").textContent = (await res.json()).detail || "Failed to save face";
  }
});

document.getElementById("addStudentForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(e.target);
  const res = await api("/api/students", { method: "POST", body: fd });
  if (res.ok) {
    e.target.reset();
    loadStudents();
  } else {
    alert((await res.json()).detail || "Failed");
  }
});

window.uploadStudentPhoto = async (id, file) => {
  if (!file) return;
  const fd = new FormData();
  fd.append("photo", file);
  const res = await api(`/api/students/${id}/photo`, { method: "POST", body: fd });
  if (res.ok) loadStudents();
};

window.enrollFp = async (id) => {
  const res = await api("/api/fingerprint/enroll", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ student_id: id }),
  });
  if (res.ok) loadStudents();
};

window.deleteStudent = async (id) => {
  if (!confirm("Delete student?")) return;
  await api(`/api/students/${id}`, { method: "DELETE" });
  loadStudents();
};

async function loadClasses() {
  refreshTeacherOptions();
  const res = await api("/api/classes");
  const rows = await res.json();
  classesCache = rows;
  document.getElementById("classesBody").innerHTML = rows
    .map(
      (c) => `<tr>
        <td class="fw-bold">${escapeHtml(c.code)}</td>
        <td>${escapeHtml(c.name)}</td>
        <td>${escapeHtml(c.semester || "-")}</td>
        <td>${escapeHtml(c.teacher_name || "-")}</td>
        <td><span class="badge bg-primary-subtle text-primary">${Number(c.attendance_count || 0)}</span></td>
        <td class="d-flex gap-1">
          <button class="btn btn-sm btn-outline-secondary" title="Edit Subject" onclick="openEditClass(${Number(c.id)})"><i class="bi bi-pencil"></i></button>
          <button class="btn btn-sm btn-outline-danger" title="Delete Subject" onclick="deleteClass(${Number(c.id)})"><i class="bi bi-trash"></i></button>
        </td>
      </tr>`
    )
    .join("");
}

window.openEditClass = (id) => {
  const c = classesCache.find((x) => x.id === id);
  if (!c) return;
  document.getElementById("editClassId").value = c.id;
  document.getElementById("editClassCode").value = c.code;
  document.getElementById("editClassName").value = c.name;
  document.getElementById("editClassDept").value = c.department || "Computer Engineering";
  document.getElementById("editClassSem").value = c.semester || "Odd Sem 2026-2027";
  document.getElementById("editClassTeacher").value = c.teacher_name || "";
  new bootstrap.Modal(document.getElementById("editClassModal")).show();
};

document.getElementById("editClassForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const id = document.getElementById("editClassId").value;
  const res = await api(`/api/classes/${id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      code: document.getElementById("editClassCode").value,
      name: document.getElementById("editClassName").value,
      department: document.getElementById("editClassDept").value,
      semester: document.getElementById("editClassSem").value,
      teacher_name: document.getElementById("editClassTeacher").value,
    }),
  });
  if (res.ok) {
    bootstrap.Modal.getInstance(document.getElementById("editClassModal")).hide();
    loadClasses();
  } else {
    alert((await res.json()).detail || "Update failed");
  }
});

document.getElementById("addClassForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target).entries());
  const res = await api("/api/classes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.ok) {
    e.target.reset();
    loadClasses();
  }
});

window.deleteClass = async (id) => {
  await api(`/api/classes/${id}`, { method: "DELETE" });
  loadClasses();
};

async function loadAttendance() {
  const roll = document.getElementById("filterRoll").value;
  const dt = document.getElementById("filterDate").value;
  const params = new URLSearchParams();
  if (roll) params.set("roll_no", roll);
  if (dt) params.set("marked_date", dt);
  const res = await api(`/api/attendance?${params.toString()}`);
  const rows = await res.json();
  document.getElementById("attendanceBody").innerHTML = rows
    .map(
      (r) => `<tr><td>${escapeHtml(r.roll_no)}</td><td>${escapeHtml(r.student_name)}</td><td>${escapeHtml(r.class_code)}</td><td>${escapeHtml(r.marked_date)}</td><td>${escapeHtml(r.marked_time)}</td><td>${escapeHtml(r.method)}</td><td>${Math.round(r.face_match_score * 100)}%</td><td>${Math.round(r.liveness_score * 100)}%</td><td><span class="badge bg-success">${escapeHtml(r.status)}</span></td></tr>`
    )
    .join("");
}

document.getElementById("filterAttBtn").addEventListener("click", loadAttendance);
document.getElementById("exportCsvBtn").addEventListener("click", async () => {
  const res = await api("/api/attendance/export");
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "attendance_report.csv";
  a.click();
});

async function loadFakeAttempts() {
  const res = await api("/api/fake-attempts");
  const rows = await res.json();
  document.getElementById("fakeBody").innerHTML = rows
    .map(
      (f) => `<tr>
        <td>${escapeHtml(f.attempted_at)}</td>
        <td>${escapeHtml(f.claimed_roll_no)}</td>
        <td>${escapeHtml(f.student_name)}</td>
        <td><span class="badge bg-danger">${escapeHtml(f.reason)}</span></td>
        <td>${Math.round(f.face_match_score * 100)}%</td>
        <td>${Math.round(f.liveness_score * 100)}%</td>
        <td>${f.evidence_url ? `<button class="btn btn-sm btn-outline-secondary" onclick="showEvidence('${escapeHtml(f.evidence_url)}')">View</button>` : "-"}</td>
        <td><button class="btn btn-sm btn-outline-danger" onclick="deleteFake(${Number(f.id)})"><i class="bi bi-trash"></i></button></td>
      </tr>`
    )
    .join("");
}

window.showEvidence = (url) => {
  document.getElementById("modalEvidenceImg").src = url;
  new bootstrap.Modal(document.getElementById("evidenceModal")).show();
};

window.deleteFake = async (id) => {
  await api(`/api/fake-attempts/${id}`, { method: "DELETE" });
  loadFakeAttempts();
};

async function loadReports() {
  const res = await api("/api/reports/summary");
  const d = await res.json();
  document.getElementById("reportByClass").innerHTML = d.by_class
    .map((c) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(c.code)}</span><strong>${Number(c.count)}</strong></li>`)
    .join("");
  document.getElementById("reportByStudent").innerHTML = d.by_student
    .map((s) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(s.roll_no)} ${escapeHtml(s.full_name)}</span><strong>${Number(s.count)}</strong></li>`)
    .join("");
  document.getElementById("reportSpoofs").innerHTML = d.spoof_breakdown
    .map((x) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(x.reason)}</span><strong class="text-danger">${Number(x.count)}</strong></li>`)
    .join("");
  document.getElementById("reportDaily").innerHTML = (d.daily || [])
    .map((x) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(x.date)}</span><strong>${Number(x.count)}</strong></li>`)
    .join("");
  document.getElementById("reportMonthly").innerHTML = (d.monthly || [])
    .map((x) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(x.month)}</span><strong>${Number(x.count)}</strong></li>`)
    .join("");
}

async function loadFingerprint() {
  const [stRes, clsRes] = await Promise.all([api("/api/fingerprint/status"), api("/api/classes")]);
  const st = await stRes.json();
  const classes = await clsRes.json();
  document.getElementById("fpDeviceName").textContent = st.device_name;
  document.getElementById("fpDeviceConn").textContent = st.connection;
  document.getElementById("fpClassSelect").innerHTML = classes
    .map((c) => `<option value="${c.id}">${c.code} — ${c.name}</option>`)
    .join("");
  document.getElementById("fpLogsBody").innerHTML = st.logs
    .map(
      (l) => `<tr><td>${l.synced_at}</td><td>${l.roll_no}</td><td>${l.student_name}</td><td><code>${l.template_id}</code></td><td>${l.action_type}</td><td><span class="badge bg-success">${l.status}</span></td></tr>`
    )
    .join("");
}

document.getElementById("fpSyncForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const roll_no = document.getElementById("fpRollInput").value;
  const class_id = Number(document.getElementById("fpClassSelect").value);
  const res = await api("/api/fingerprint/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ roll_no, class_id }),
  });
  if (res.ok) {
    loadFingerprint();
  } else {
    alert((await res.json()).detail || "Sync failed");
  }
});

async function loadUsers() {
  const res = await api("/api/users");
  const rows = await res.json();
  document.getElementById("usersBody").innerHTML = rows
    .map((u) => `<tr><td>${u.id}</td><td>${u.username}</td><td>${u.full_name}</td><td><span class="badge bg-secondary">${u.role}</span></td><td>${u.is_active ? "Active" : "Inactive"}</td></tr>`)
    .join("");
}

document.getElementById("addUserForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target).entries());
  const res = await api("/api/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (res.ok) {
    e.target.reset();
    loadUsers();
  } else {
    alert((await res.json()).detail || "Failed");
  }
});

async function loadSettings() {
  const res = await api("/api/settings");
  const s = await res.json();
  document.getElementById("setFaceThresh").value = s.face_match_threshold || "0.62";
  document.getElementById("setLiveThresh").value = s.liveness_threshold || "0.50";
  document.getElementById("setFpIp").value = s.fingerprint_device_ip || "";
  document.getElementById("setCkptPath").value = s.checkpoint_path || "";
}

document.getElementById("settingsForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const res = await api("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      face_match_threshold: document.getElementById("setFaceThresh").value,
      liveness_threshold: document.getElementById("setLiveThresh").value,
      fingerprint_device_ip: document.getElementById("setFpIp").value,
    }),
  });
  if (res.ok) {
    const msg = document.getElementById("settingsSavedMsg");
    msg.classList.remove("d-none");
    setTimeout(() => msg.classList.add("d-none"), 2000);
  }
});

// Auto-resume session if token exists
if (token) {
  api("/api/auth/me")
    .then((r) => (r.ok ? r.json() : Promise.reject()))
    .then((u) => initShell(u))
    .catch(() => logout());
}
