from io import BytesIO
from pathlib import Path

import hydra
import keras.models
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def prepare_image(config, image_bytes):
    """Turn the bytes of an image file into an RGB batch of one for the model."""
    image = Image.open(BytesIO(image_bytes))
    image = image.convert("RGB")
    image = image.resize(
        (config.image.width, config.image.height), Image.Resampling.BILINEAR
    )
    return np.expand_dims(np.array(image), axis=0)


def predict(model, image_array, categories):
    """Run inference on a single image; returns the predicted category and p(predicted category)."""
    pred = model.predict(image_array, verbose=0)
    return categories[int(np.argmax(pred))], np.max(pred)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(config) -> None:
    """Classify one test photo to check that prediction works."""
    raw_bytes = list((PROJECT_ROOT / "data" / "split" / "test" / "daisy").glob("*"))[
        1
    ].read_bytes()
    model = keras.models.load_model(config.model.path)
    image_array = prepare_image(config, raw_bytes)
    print(predict(model, image_array, config.data.class_names))


if __name__ == "__main__":
    main()
