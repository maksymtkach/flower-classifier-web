import numpy as np
import pytest
import tensorflow as tf

from src.flower_model import build_model, flatten_dict


def test_flatten_dict():
    nested = {
        "seed": 123,
        "model": {
            "dropout": 0.5,
            "optimizer": {
                "_target_": "tensorflow.keras.optimizers.Adam",
                "learning_rate": 0.001,
            },
        },
        "unused": None,
    }

    assert flatten_dict(nested) == {
        "seed": 123,
        "model.dropout": 0.5,
        "model.optimizer": "Adam",
        "model.optimizer.learning_rate": 0.001,
    }


@pytest.fixture
def model(monkeypatch, config):
    """Build the real model, but with random weights so nothing is downloaded."""
    original = tf.keras.applications.MobileNetV2
    monkeypatch.setattr(
        tf.keras.applications,
        "MobileNetV2",
        lambda **kwargs: original(**{**kwargs, "weights": None}),
    )
    return build_model(config)


def test_model_has_known_input_shape(model):
    """MLflow can only save the model if its input shape is known (see the Input layer)."""
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 5)


def test_only_own_layers_are_trained(model):
    """MobileNetV2 is frozen, so only the two Dense layers learn (weights and biases)."""
    assert len(model.trainable_weights) == 4


def test_model_returns_probabilities(model):
    result = model.predict(np.zeros((2, 224, 224, 3)), verbose=0)

    assert result.shape == (2, 5)
    assert result.sum(axis=1) == pytest.approx([1, 1], abs=1e-5)
