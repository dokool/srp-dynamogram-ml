from __future__ import annotations

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel, Field

from backend.config import ALLOWED_ORIGINS
from backend.database.base import Base, engine, get_db
from backend.database.repository import FeedbackRepo, PredictionRepo
from backend.ml_pipeline import run_inference

# Инициализация таблиц при старте
Base.metadata.create_all(bind=engine)
logger.success("PostgreSQL tables created/checked")

app = FastAPI(title="DynamoML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeResponse(BaseModel):
    prediction_id: int
    probabilities: list[float]

class FeedbackRequest(BaseModel):
    prediction_id: int
    like: int = Field(ge=0, le=1, description="1 - верно, 0 - неверно")
    comment: str | None = Field(default=None, max_length=500)


AVAILABLE_MODELS = [
    {"id": "cnn", "name": "1D-CNN (Глубокое обучение)"},
    {"id": "svm", "name": "SVM (Классический ML)"},
]

@app.get("/api/models")
async def list_models() -> dict:
    """Получить список доступных моделей."""
    return {"models": AVAILABLE_MODELS, "default": "cnn"}


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...), model: str = Form("cnn"), db = Depends(get_db)):
    logger.info(f"POST /api/analyze - model={model}")
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(400, "Пустой файл")

    logger.info(f"Running inference with model '{model}' on {len(content)} bytes")
    result = run_inference(model, content)
    result = result[0].tolist()
    pred = PredictionRepo.create(db, model, result)
    logger.success(f"Prediction saved to DB: id={pred.id}, model={model}")
    return AnalyzeResponse(prediction_id=pred.id, probabilities=result)

@app.post("/api/feedback")
async def submit_feedback(data: FeedbackRequest, db = Depends(get_db)):
    if not PredictionRepo.exists(db, data.prediction_id):
        logger.warning(f"Prediction ID not found: {data.prediction_id}")
        raise HTTPException(404, "Prediction ID not found")
    if FeedbackRepo.exists(db, data.prediction_id):
        logger.debug(f"Existing feedback found for prediction_id={data.prediction_id},\
            deleting old one")
        FeedbackRepo.delete(db, data.prediction_id)
    FeedbackRepo.create(db, data.prediction_id, data.like, data.comment)
    logger.success(f"Feedback saved: prediction_id={data.prediction_id},\
        like={data.like}, comment={"yes" if data.comment else None}")
    return {"status": "ok"}

@app.get("/api/health")
def health():
    return {"status": "ok"}
