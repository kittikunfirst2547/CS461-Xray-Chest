"""FastAPI web app: upload a chest X-ray, get NORMAL / PNEUMONIA + Grad-CAM.

Run:  uvicorn app.main:app --reload
"""
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .imaging import InvalidImageError
from .predictor import MODEL_PATH, Predictor

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png"}

app = FastAPI(title="Pneumonia X-ray Screening", version="1.0.0")


@lru_cache(maxsize=1)
def _load_predictor() -> Predictor:
    return Predictor()


def get_predictor() -> Predictor:
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"ไม่พบไฟล์โมเดล {MODEL_PATH.name} ในโฟลเดอร์ models/ "
                   "(คัดลอกจาก Google Drive หลังรัน notebook)",
        )
    return _load_predictor()


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_file_present": MODEL_PATH.exists()}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), predictor: Predictor = Depends(get_predictor)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="รองรับเฉพาะไฟล์ JPG หรือ PNG")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="ไฟล์ใหญ่เกิน 10 MB")
    try:
        result = predictor.predict(data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": file.filename, **result}
