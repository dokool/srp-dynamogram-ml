from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="DynamoML API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO указать конкретные
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AVAILABLE_MODELS = [
    {"id": "cnn", "name": "1D-CNN (Глубокое обучение)"},
    {"id": "svm", "name": "SVM (Классический ML)"},
    {"id": "ddd", "name": "Залупа"},
]

@app.get("/api/models")
async def list_models() -> dict:
    """Получить список доступных моделей."""
    return {"models": AVAILABLE_MODELS, "default": "cnn"}


def predict_dynamogram(file_bytes: bytes) -> dict:
    # TODO: загрузка модели и предсказание
    return {
        "prediction_id": "550e8400-e29b-41d4-a716-446655440000",
        "probabilities": [0.72, 0.15, 0.04, 0.03, 0.02, 0.01, 0.01, 0.005, 0.003, 0.001, 0.0005, 0.0003, 0.0002]
    }

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(400, "Пустой файл")

    result = predict_dynamogram(content)
    # TODO: сохранить result в PostgreSQL
    return result

@app.get("/health")
def health():
    return {"status": "ok"}
