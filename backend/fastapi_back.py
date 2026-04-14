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


def predict_dynamogram(file_bytes: bytes) -> dict:
    # TODO: загрузка модели и предсказание
    return {
        "status": "normal",
        "confidence": 0.94,
        "details": "Отклонений не выявлено. Работа в штатном режиме.",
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
