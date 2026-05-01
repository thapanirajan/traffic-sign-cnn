from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .utils import ModelName, enrich_with_groq_alert, predict

app = FastAPI(title="Traffic Sign Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/predict")
async def api_predict(
    file: UploadFile = File(...),
    model: ModelName = "improved",
) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        image_bytes = await file.read()
        result = predict(image_bytes=image_bytes, model_name=model)
        print(result)
        result_groq = await enrich_with_groq_alert(result)
        print("---------GROQ alert-----------")
        print(result_groq)
        return result_groq
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}") from e
