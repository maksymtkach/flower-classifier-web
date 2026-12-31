from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from keras.models import load_model
from omegaconf import OmegaConf
from PIL import UnidentifiedImageError

from src.predict import predict, prepare_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the config and the model once, when the app starts."""
    app.state.config = OmegaConf.load(PROJECT_ROOT / "config/config.yaml")
    app.state.model = load_model(PROJECT_ROOT / app.state.config.model.path)
    app.state.project_root = PROJECT_ROOT
    yield
    print("Closing app")


app = FastAPI(lifespan=lifespan)


@app.get("/health")
async def health():
    """Report that the app is running."""
    return {"status": "ok"}


@app.get("/")
async def home():
    """Show the upload page."""
    return FileResponse(app.state.project_root / "src" / "templates" / "index.html")


@app.post("/predict")
def predict_flower(file: UploadFile):
    """Return the flower in an uploaded photo, or a 400 error if it isn't an image."""
    try:
        f_bytes = file.file.read()
        image = prepare_image(app.state.config, f_bytes)
        pred_class, confidence = predict(
            app.state.model, image, app.state.config.data.class_names
        )
        return {"prediction": pred_class, "confidence": float(confidence)}
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="This file isn't a readable image")
