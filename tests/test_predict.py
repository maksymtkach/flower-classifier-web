import numpy as np
import pytest
from PIL import UnidentifiedImageError

from src.predict import predict, prepare_image


@pytest.mark.parametrize(
    ("mode", "color"),
    [("RGB", (255, 0, 0)), ("RGBA", (255, 0, 0, 128)), ("L", 128)],
    ids=["normal", "transparent", "black-and-white"],
)
def test_prepare_image_returns_batch_of_one(config, make_image_bytes, mode, color):
    result = prepare_image(config, make_image_bytes(mode=mode, color=color))

    assert result.shape == (1, 224, 224, 3)


def test_prepare_image_keeps_rgb_order(config, make_image_bytes):
    """A red image must stay red: swapped channels would give wrong answers without an error."""
    result = prepare_image(config, make_image_bytes(color=(255, 0, 0)))

    assert result[0, 0, 0].tolist() == [255, 0, 0]


def test_prepare_image_does_not_rescale(config, make_image_bytes):
    """Rescaling happens inside the model, so pixel values must stay between 0 and 255."""
    result = prepare_image(config, make_image_bytes(color=(200, 200, 200)))

    assert result.max() == 200


def test_prepare_image_rejects_other_files(config):
    with pytest.raises(UnidentifiedImageError):
        prepare_image(config, b"this is not an image")


def test_predict_returns_most_likely_class(config, fake_model):
    image = np.zeros((1, 224, 224, 3))

    name, confidence = predict(fake_model, image, config.data.class_names)

    assert name == "sunflowers"
    assert confidence == pytest.approx(0.7)
