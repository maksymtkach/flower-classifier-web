import matplotlib.pyplot as plt
import pytest

from src.evaluation import get_confusion_matrix, get_training_curves

HISTORY = {
    "accuracy": [0.788, 0.876, 0.899, 0.916, 0.927],
    "val_accuracy": [0.894, 0.896, 0.898, 0.894, 0.894],
    "loss": [0.686, 0.409, 0.314, 0.263, 0.218],
    "val_loss": [0.362, 0.372, 0.358, 0.409, 0.401],
}


@pytest.fixture(autouse=True)
def close_figures():
    """Close all figures after each test to free their memory."""
    yield
    plt.close("all")


def test_training_curves_use_the_same_epochs():
    """Training and validation must both start at epoch 1."""
    accuracy_chart, loss_chart = get_training_curves(HISTORY).axes

    for chart in (accuracy_chart, loss_chart):
        train_line, val_line = chart.get_lines()[:2]
        assert list(train_line.get_xdata()) == [1, 2, 3, 4, 5]
        assert list(val_line.get_xdata()) == [1, 2, 3, 4, 5]


def test_training_curves_mark_best_epoch():
    """The dashed line marks the lowest validation loss, which is epoch 3."""
    loss_chart = get_training_curves(HISTORY).axes[1]
    best_epoch_line = next(
        line for line in loss_chart.get_lines() if line.get_label() == "Min val loss"
    )

    assert set(best_epoch_line.get_xdata()) == {3}


def test_confusion_matrix_keeps_missing_class(config):
    """All five flowers are shown, even if one is missing from the data."""
    y_true = [0, 1, 2, 2, 4]  # no sunflowers (3)
    y_pred = [0, 1, 2, 4, 4]  # one rose is mistaken for a tulip

    chart = get_confusion_matrix(y_true, y_pred, config.data.class_names).axes[0]

    assert [label.get_text() for label in chart.get_yticklabels()] == list(
        config.data.class_names
    )
    matrix = chart.images[0].get_array()
    assert matrix.shape == (5, 5)
    assert matrix[2, 4] == 1  # row = real flower, column = prediction
    assert matrix[4, 2] == 0
