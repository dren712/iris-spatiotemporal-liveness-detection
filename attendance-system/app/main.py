"""FastAPI entry point for AI Based Face Vote Detection System."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.database import Base, SessionLocal, engine
from app.routes import admin, verification
from app.services.seed_service import seed_database

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="AI Based Face Vote Detection System",
    description="Classroom Face Verification & MobileNetV3-Small + LSTM Iris Liveness Attendance System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_code_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/static/js/", "/static/css/")):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
app.include_router(verification.router)
app.include_router(admin.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-face-vote-attendance"}


@app.get("/", response_class=HTMLResponse)
def landing_page(request: Request):
    return templates.TemplateResponse(request, "mobile.html")


@app.get("/mobile", response_class=HTMLResponse)
def mobile_scanner_page(request: Request):
    return templates.TemplateResponse(request, "mobile.html")


@app.get("/admin", response_class=HTMLResponse)
def admin_panel_page(request: Request):
    return templates.TemplateResponse(request, "admin.html")
