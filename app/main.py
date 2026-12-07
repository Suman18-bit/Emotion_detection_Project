from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.predictor import EmotionPredictor

STATIC_DIR = Path(__file__).parent / "static"
MAX_BYTES = 5 * 1024 * 1024

app = FastAPI(title="Emotion Detection")
predictor = EmotionPredictor()


@app.get("/api/health")
def health():
    return {"status": "ok", "classes": predictor.class_names}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Please upload an image file (JPG, PNG or WebP).")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 5 MB.")
    try:
        return predictor.predict(raw)
    except Exception:
        raise HTTPException(422, "That image could not be read. Try a different one.")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
