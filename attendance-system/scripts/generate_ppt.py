"""Generate a clean, simple 10-slide PowerPoint presentation for Project Handover."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

# Restrained institutional palette (no flashy AI-slop gradients)
NAVY = RGBColor(0x11, 0x18, 0x27)      # #111827 primary ink / dark slide
SLATE = RGBColor(0x47, 0x55, 0x69)     # #475569 secondary text
BG_LIGHT = RGBColor(0xF6, 0xF8, 0xFA)  # #F6F8FA light canvas
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xDD, 0xE3, 0xEA)
BLUE = RGBColor(0x1D, 0x4E, 0xD8)      # #1D4ED8 accent
GREEN = RGBColor(0x05, 0x96, 0x69)     # #059669 accepted / live
RED = RGBColor(0xDC, 0x26, 0x26)       # #DC2626 spoof / rejected

FONT = "Calibri"


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, kicker, title):
    tb_k = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.9), Inches(0.35))
    tf_k = tb_k.text_frame
    tf_k.word_wrap = True
    p = tf_k.paragraphs[0]
    p.text = kicker.upper()
    p.font.name = FONT
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = BLUE

    tb_t = slide.shapes.add_textbox(Inches(0.7), Inches(0.75), Inches(11.9), Inches(0.65))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    p = tf_t.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = NAVY

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.42), Inches(11.9), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()


def add_footer(slide, page_num, total=10):
    tb = slide.shapes.add_textbox(Inches(0.7), Inches(6.95), Inches(10.0), Inches(0.35))
    p = tb.text_frame.paragraphs[0]
    p.text = "AI Based Face Vote Detection System  ·  PC Polytechnic, Group No. 36"
    p.font.name = FONT
    p.font.size = Pt(10)
    p.font.color.rgb = SLATE

    tb_n = slide.shapes.add_textbox(Inches(11.5), Inches(6.95), Inches(1.1), Inches(0.35))
    pn = tb_n.text_frame.paragraphs[0]
    pn.text = f"{page_num} / {total}"
    pn.alignment = PP_ALIGN.RIGHT
    pn.font.name = FONT
    pn.font.size = Pt(10)
    pn.font.color.rgb = SLATE


def add_card(slide, left, top, width, height, title, bullets, accent=BLUE, title_size=15, body_size=13):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)
    box.adjustments[0] = 0.04

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, Inches(0.08), height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(left + Inches(0.25), top + Inches(0.18), width - Inches(0.4), height - Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = FONT
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = FONT
        p.font.size = Pt(body_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(5)


def add_flow_node(slide, left, top, width, height, label, sub, bg_color=WHITE, fg_color=NAVY, border_color=BORDER):
    node = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    node.fill.solid()
    node.fill.fore_color.rgb = bg_color
    node.line.color.rgb = border_color
    node.line.width = Pt(1.2)
    node.adjustments[0] = 0.08
    tf = node.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.text = label
    p.font.name = FONT
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = fg_color
    if sub:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.text = sub
        p2.font.name = FONT
        p2.font.size = Pt(10)
        p2.font.color.rgb = fg_color if bg_color != WHITE else SLATE
        p2.space_before = Pt(4)


def add_arrow(slide, left, top, width):
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, left, top, width, Inches(0.26))
    arr.fill.solid()
    arr.fill.fore_color.rgb = BLUE
    arr.line.fill.background()


def build_deck(output_path: Path):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Title ---
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, NAVY)

    accent_line = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(1.85), Inches(1.1), Inches(0.08))
    accent_line.fill.solid()
    accent_line.fill.fore_color.rgb = BLUE
    accent_line.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(2.15), Inches(11.5), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "AI Based Face Vote\nDetection System"
    p.font.name = FONT
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Two-Stage Classroom Attendance: Face Identity Verification + MobileNetV3-Small + LSTM Iris Liveness"
    p2.font.name = FONT
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
    p2.space_before = Pt(16)

    meta = s1.shapes.add_textbox(Inches(0.9), Inches(5.45), Inches(11.5), Inches(1.3))
    mtf = meta.text_frame
    mtf.word_wrap = True
    mp1 = mtf.paragraphs[0]
    mp1.text = "Pimpri Chinchwad Polytechnic, Nigdi, Pune  ·  Computer Engineering (Odd Sem 2026–2027)"
    mp1.font.name = FONT
    mp1.font.size = Pt(14)
    mp1.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    mp2 = mtf.add_paragraph()
    mp2.text = "Group No. 36:  Pratiksha Shelke (138)  ·  Monali Bhelke (142)  ·  Palak Nandale (143)  ·  Gayatri Pawar (144)"
    mp2.font.name = FONT
    mp2.font.size = Pt(13)
    mp2.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    mp2.space_before = Pt(6)

    mp3 = mtf.add_paragraph()
    mp3.text = "Guide: Mrs. P.S. Unde   ·   H.O.D.: Prof. M.S. Malkar"
    mp3.font.name = FONT
    mp3.font.size = Pt(13)
    mp3.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    mp3.space_before = Pt(4)

    # --- Slide 2: Problem Statement ---
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, BG_LIGHT)
    add_header(s2, "01 · Problem Statement", "Why Ordinary Attendance Systems Fail")
    add_card(
        s2, Inches(0.7), Inches(1.85), Inches(5.75), Inches(4.5),
        "Traditional Attendance Issues",
        [
            "Manual roll calls and signature sheets waste classroom time.",
            "ID cards and signatures can easily be forged for proxy attendance.",
            "No centralized audit trail or automated spoof-attempt logging.",
            "Reporting daily and monthly attendance requires manual effort.",
        ],
        accent=SLATE, title_size=18, body_size=15,
    )
    add_card(
        s2, Inches(6.85), Inches(1.85), Inches(5.75), Inches(4.5),
        "Presentation Attacks on Plain Face Recognition",
        [
            "Printed photograph held in front of the camera.",
            "Digital photo displayed on another student's phone screen.",
            "Prerecorded or replayed video of the student.",
            "Without liveness detection, standard CNN matching accepts fakes.",
        ],
        accent=RED, title_size=18, body_size=15,
    )
    add_footer(s2, 2)

    # --- Slide 3: Proposed Solution ---
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, BG_LIGHT)
    add_header(s3, "02 · Proposed Solution", "Two-Stage Verification Before Marking Attendance")
    add_card(
        s3, Inches(0.7), Inches(1.85), Inches(3.75), Inches(3.8),
        "Stage 1: Claimed ID",
        [
            "Student enters Roll No. or scans QR ID card.",
            "System retrieves that student's stored 576-d face template.",
            "Blocks using another student's face.",
        ],
        accent=BLUE, title_size=17, body_size=14,
    )
    add_card(
        s3, Inches(4.78), Inches(1.85), Inches(3.75), Inches(3.8),
        "Stage 2: Iris Liveness",
        [
            "Captures 16 ordered camera frames.",
            "MobileNetV3-Small + LSTM checks temporal liveness cues.",
            "Rejects photos, screen replays, and videos.",
        ],
        accent=GREEN, title_size=17, body_size=14,
    )
    add_card(
        s3, Inches(8.85), Inches(1.85), Inches(3.75), Inches(3.8),
        "Audit & Admin Panel",
        [
            "Marks attendance only if BOTH stages pass.",
            "Saves spoof snapshot & reason to Fake Attempt Logs.",
            "Includes Reports, CSV export & Fingerprint sync.",
        ],
        accent=NAVY, title_size=17, body_size=14,
    )
    banner = s3.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(5.95), Inches(11.9), Inches(0.7))
    banner.fill.solid()
    banner.fill.fore_color.rgb = RGBColor(0xEC, 0xFD, 0xF5)
    banner.line.color.rgb = GREEN
    banner.line.width = Pt(1)
    btf = banner.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    bp.text = "Attendance Rule:   Identity Match (≥ 0.62)   AND   Iris Liveness Real (≥ 0.50)   →   MARK PRESENT"
    bp.font.name = FONT
    bp.font.size = Pt(15)
    bp.font.bold = True
    bp.font.color.rgb = GREEN
    add_footer(s3, 3)

    # --- Slide 4: System Architecture ---
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, BG_LIGHT)
    add_header(s4, "03 · Architecture", "End-to-End System Flow")

    nodes = [
        ("1. Student Input", "Roll No. / QR Scan\nClass Selection", WHITE, NAVY, BORDER),
        ("2. Mobile Web2 UI", "/mobile Scanner\n16-Frame Capture", WHITE, NAVY, BORDER),
        ("3. FastAPI Server", "Face Verify +\nMobileNetV3 + LSTM", NAVY, WHITE, NAVY),
        ("4. Database", "MySQL / SQLite\n8 Relational Tables", WHITE, NAVY, BORDER),
        ("5. Admin Panel", "/admin Dashboard\nLogs, Reports, FP", WHITE, NAVY, BORDER),
    ]
    x = 0.65
    for idx, (lbl, sub, bg, fg, bd) in enumerate(nodes):
        add_flow_node(s4, Inches(x), Inches(2.5), Inches(2.05), Inches(1.45), lbl, sub, bg, fg, bd)
        if idx < len(nodes) - 1:
            add_arrow(s4, Inches(x + 2.13), Inches(3.1), Inches(0.28))
        x += 2.48

    add_card(
        s4, Inches(0.7), Inches(4.55), Inches(5.75), Inches(1.85),
        "If Accepted (Match AND Live)",
        [
            "Record student ID, class, date, time, method & scores.",
            "Show green confirmation card on classroom scanner.",
        ],
        accent=GREEN, title_size=15, body_size=13,
    )
    add_card(
        s4, Inches(6.85), Inches(4.55), Inches(5.75), Inches(1.85),
        "If Rejected (Spoof OR Mismatch)",
        [
            "Save frame snapshot to /static/uploads/fake_attempts/.",
            "Log reason (Photo / Screen Replay / Video / Mismatch).",
        ],
        accent=RED, title_size=15, body_size=13,
    )
    add_footer(s4, 4)

    # --- Slide 5: AI Pipeline ---
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, BG_LIGHT)
    add_header(s5, "04 · AI & Deep Learning", "MobileNetV3-Small + LSTM Spatio-Temporal Pipeline")

    pipe = [
        ("16 Frames", "Uniformly sampled\n224 × 224 RGB"),
        ("MobileNetV3-Small", "Shared CNN backbone\nImageNet normalized"),
        ("576-d Vectors", "16 × 576 ordered\nfeature sequence"),
        ("LSTM (256)", "1-layer unidirectional\nDropout = 0.3"),
        ("Linear (256, 2)", "Real (0) vs Replay (1)\nSoftmax score"),
    ]
    px = 0.65
    for idx, (lbl, sub) in enumerate(pipe):
        add_flow_node(
            s5, Inches(px), Inches(2.25), Inches(2.05), Inches(1.4), lbl, sub,
            NAVY if idx in (1, 3) else WHITE, WHITE if idx in (1, 3) else NAVY, NAVY if idx in (1, 3) else BORDER,
        )
        if idx < len(pipe) - 1:
            add_arrow(s5, Inches(px + 2.13), Inches(2.82), Inches(0.28))
        px += 2.48

    add_card(
        s5, Inches(0.7), Inches(4.25), Inches(11.9), Inches(2.15),
        "Key Implementation Details",
        [
            "Model size: 1,781,538 parameters (lightweight enough for CPU inference on standard laptops).",
            "Face Identity Verification reuses the 576-d MobileNetV3-Small embedding with L2-normalized cosine similarity.",
            "Trained checkpoint loading supports strict=True with payload['state_dict'] at models/final_mobilenetv3_lstm.pt.",
            "Fallback mode (no private .pt bundled): combines ImageNet backbone with temporal motion, sharpness & glare penalty.",
        ],
        accent=BLUE, title_size=16, body_size=14,
    )
    add_footer(s5, 5)

    # --- Slide 6: Spoof Handling ---
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, BG_LIGHT)
    add_header(s6, "05 · Anti-Spoofing", "Fake Attempt Classification & Evidence Logging")
    add_card(
        s6, Inches(0.7), Inches(1.9), Inches(2.75), Inches(3.2),
        "Photo Attack",
        ["Static printed photo.", "Low inter-frame motion (< 0.45).", "Rejected & logged as 'Photo'."],
        accent=RED, title_size=16, body_size=13,
    )
    add_card(
        s6, Inches(3.75), Inches(1.9), Inches(2.75), Inches(3.2),
        "Screen Replay",
        ["Face shown on phone/laptop.", "High glare ratio (> 0.08).", "Logged as 'Screen Replay'."],
        accent=RED, title_size=16, body_size=13,
    )
    add_card(
        s6, Inches(6.8), Inches(1.9), Inches(2.75), Inches(3.2),
        "Video Replay",
        ["Prerecorded video clip.", "Low liveness score (< 0.50).", "Rejected & logged as 'Video'."],
        accent=RED, title_size=16, body_size=13,
    )
    add_card(
        s6, Inches(9.85), Inches(1.9), Inches(2.75), Inches(3.2),
        "Identity Mismatch",
        ["Live person, wrong Roll No.", "Cosine score < 0.62.", "Logged as 'Identity Mismatch'."],
        accent=SLATE, title_size=16, body_size=13,
    )
    add_card(
        s6, Inches(0.7), Inches(5.45), Inches(11.9), Inches(1.05),
        "Admin Review Workflow",
        ["Every rejected attempt saves a timestamped evidence image viewable inside /admin → Fake Attempt Logs."],
        accent=BLUE, title_size=14, body_size=13,
    )
    add_footer(s6, 6)

    # --- Slide 7: Tech Stack & Database ---
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, BG_LIGHT)
    add_header(s7, "06 · Tech Stack & Database", "Clean, Maintainable Architecture")
    add_card(
        s7, Inches(0.7), Inches(1.85), Inches(5.75), Inches(4.5),
        "Software Stack",
        [
            "Backend: Python 3.12 + FastAPI + Uvicorn",
            "AI / CV: PyTorch, torchvision, OpenCV, NumPy, Pillow",
            "Frontend: HTML5, CSS3, JavaScript, Bootstrap 5",
            "Mobile UI: Responsive Web2 view with WebRTC camera",
            "Auth: PBKDF2-SHA256 hashing + HMAC bearer tokens",
            "Testing: pytest end-to-end suite (3/3 passing)",
        ],
        accent=BLUE, title_size=17, body_size=14,
    )
    add_card(
        s7, Inches(6.85), Inches(1.85), Inches(5.75), Inches(4.5),
        "Database (8 Tables — MySQL & SQLite)",
        [
            "users (Admin / Teacher accounts)",
            "classes_subjects (Course & teacher mapping)",
            "students_master (Roll No., QR token, fingerprint ID)",
            "face_iris_templates (576-d face embeddings)",
            "attendance_records & fake_attempt_logs",
            "fingerprint_device_logs & system_settings",
        ],
        accent=GREEN, title_size=17, body_size=14,
    )
    add_footer(s7, 7)

    # --- Slide 8: Live Demo Walkthrough ---
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, BG_LIGHT)
    add_header(s8, "07 · Live Demo Steps", "How to Demonstrate the Project")
    steps = [
        ("Step 1 · Start Server", "Run uvicorn app.main:app on port 8000.\nOpen /admin with admin / admin123."),
        ("Step 2 · Enroll Student", "Students tab → upload a clear front photo for Roll No. 138 (saves real 576-d embedding)."),
        ("Step 3 · Verify on /mobile", "Live face scan → green Attendance Marked.\nStatic photo/screen → red Rejected & Logged."),
        ("Step 4 · Review in /admin", "Show Fake Attempt evidence photo, Daily/Monthly Reports, CSV export & Fingerprint sync."),
    ]
    y = 1.9
    for idx, (t, desc) in enumerate(steps):
        add_card(s8, Inches(0.7), Inches(y), Inches(11.9), Inches(1.0), t, [desc.replace("\n", "  ")], accent=BLUE if idx % 2 == 0 else GREEN, title_size=15, body_size=13)
        y += 1.18
    add_footer(s8, 8)

    # --- Slide 9: Deployment & Mobile App Plan ---
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, BG_LIGHT)
    add_header(s9, "08 · Deployment & Mobile APK", "Running Online & On Android Phones")
    add_card(
        s9, Inches(0.7), Inches(1.9), Inches(3.75), Inches(4.3),
        "Frontend (Vercel)",
        [
            "Hosts /mobile and /admin UI with instant HTTPS.",
            "vercel.json rewrites proxy /api/* to the backend.",
            "Required so mobile cameras allow getUserMedia.",
        ],
        accent=BLUE, title_size=16, body_size=13,
    )
    add_card(
        s9, Inches(4.78), Inches(1.9), Inches(3.75), Inches(4.3),
        "AI Backend (Docker)",
        [
            "PyTorch + OpenCV exceed Vercel's 250 MB limit.",
            "Deploy Dockerfile on Hugging Face Spaces (16 GB free) or Render.",
            "Connect Cloud MySQL via DATABASE_URL.",
        ],
        accent=NAVY, title_size=16, body_size=13,
    )
    add_card(
        s9, Inches(8.85), Inches(1.9), Inches(3.75), Inches(4.3),
        "Android APK (Capacitor)",
        [
            "Wraps the HTTPS /mobile Web2 app into a real .apk.",
            "Easy to install & demo on any Android phone.",
            "Same codebase can export iOS later.",
        ],
        accent=GREEN, title_size=16, body_size=13,
    )
    add_footer(s9, 9)

    # --- Slide 10: Limitations & Next Steps ---
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, BG_LIGHT)
    add_header(s10, "09 · Honest Notes & Next Steps", "Key Points for Viva & Future Work")
    add_card(
        s10, Inches(0.7), Inches(1.9), Inches(5.75), Inches(4.2),
        "Current Limitations to Know",
        [
            "Private trained .pt weights are not distributed by the upstream repo (currently ImageNet + temporal calibration).",
            "Headless OpenCV lacks Haar Cascade here, so ROI falls back to centered face/eye band.",
            "Seeded demo credentials (admin123) must be changed before public deployment.",
        ],
        accent=RED, title_size=16, body_size=13,
    )
    add_card(
        s10, Inches(6.85), Inches(1.9), Inches(5.75), Inches(4.2),
        "Recommended Next Steps",
        [
            "Train/place final_mobilenetv3_lstm.pt in models/ for full learned liveness inference.",
            "Add MediaPipe FaceMesh / full OpenCV for tighter iris-region cropping.",
            "Deploy Docker backend + MySQL + Vercel + Capacitor Android APK.",
        ],
        accent=GREEN, title_size=16, body_size=13,
    )
    add_footer(s10, 10)

    prs.save(str(output_path))
    print(f"Saved presentation to {output_path}")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "AI_Face_Vote_Attendance_Presentation.pptx"
    build_deck(out)
