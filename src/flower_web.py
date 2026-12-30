from contextlib import asynccontextmanager
from pathlib import Path

from PIL import UnidentifiedImageError
from fastapi import FastAPI, UploadFile, HTTPException
from omegaconf import OmegaConf
from keras.models import load_model

from src.predict import prepare_image, predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.config = OmegaConf.load(PROJECT_ROOT / 'config/config.yaml')
    app.state.model = load_model(PROJECT_ROOT / app.state.config.model.path)
    yield
    print('Closing app')

app = FastAPI(lifespan=lifespan)

@app.get('/health')
async def health():
    return {"status": "ok"}

@app.post('/predict')
def predict_flower(file: UploadFile):
    try:
        f_bytes = file.file.read()
        image = prepare_image(app.state.config, f_bytes)
        pred_class, confidence = predict(app.state.model, image, app.state.config.data.class_names)
        return {"prediction": pred_class, "confidence": float(confidence)}
    except UnidentifiedImageError as e:
        raise HTTPException(status_code=400, detail=f"This file isn't a readable image")
