"""Fixtures shared by all tests: pytest passes them to any test that names them as a parameter."""

from io import BytesIO
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

matplotlib.use("Agg")  # draw figures in memory, so no window or screen is needed

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def config():
    """Return the project's real configuration."""
    return OmegaConf.load(PROJECT_ROOT / "config" / "config.yaml")


@pytest.fixture
def make_image_bytes():
    """Return a function that builds a small image and encodes it like an uploaded file."""

    def _make(mode="RGB", color=(255, 0, 0), size=(300, 200), image_format="PNG"):
        buffer = BytesIO()
        Image.new(mode, size, color).save(buffer, format=image_format)
        return buffer.getvalue()

    return _make


class FakeModel:
    """Stand-in for the trained model: always returns the same five probabilities."""

    def __init__(self):
        self.received = None

    def predict(self, image_array, verbose=0):
        """Remember the input and return fixed probabilities, highest for class 3."""
        self.received = image_array
        return np.array([[0.05, 0.05, 0.1, 0.7, 0.1]], dtype=np.float32)


@pytest.fixture
def fake_model():
    """Return a model that needs no training, file or GPU."""
    return FakeModel()
