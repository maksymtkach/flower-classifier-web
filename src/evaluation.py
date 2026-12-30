import matplotlib.pyplot as plt
import numpy
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def get_training_curves(history):
    """Compare training and validation accuracy and loss"""
    figure, (ax1, ax2) = plt.subplots(1, 2, layout="constrained")
    figure.set_size_inches(7, 4)
    x = [index for index in range(1, len(history["accuracy"]) + 1)]
    ax1.set_xticks(x)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Accuracy")
    ax1.plot(x, [a for a in history["accuracy"]], label="Train accuracy")
    ax1.plot(x, [va for va in history["val_accuracy"]], label="Val accuracy")
    ax1.set_ylim(0.5, 1)
    ax1.grid(True)
    ax1.legend()
    ax2.set_xticks(x)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")
    ax2.plot(x, [l for l in history["loss"]], label="Train loss")
    ax2.plot(x, [vl for vl in history["val_loss"]], label="Val loss")
    ax2.set_ylim(0, 1)
    min_loss_index = numpy.argmin(history["val_loss"])
    ax2.scatter(
        x[min_loss_index],
        [vl for vl in history["val_loss"]][min_loss_index],
        color="red",
        zorder=3,
    )
    ax2.annotate(
        round([vl for vl in history["val_loss"]][min_loss_index], 3),
        (x[min_loss_index], [vl for vl in history["val_loss"]][min_loss_index]),
        xytext=(8, 8),
        textcoords="offset points",
    )
    ax2.axvline(
        x=min_loss_index + 1, color="gray", linestyle="dashed", label="Min val loss"
    )
    ax2.grid(True)
    ax2.legend()
    plt.suptitle("Training curves")

    return figure


def get_confusion_matrix(y_true, y_pred, labels):
    """Confusion matrix (true classes vs predicted classes)"""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    display.plot()
    return display.figure_


if __name__ == "__main__":
    test_history: dict = {
        "accuracy": [0.788, 0.876, 0.899, 0.916, 0.927],
        "val_accuracy": [0.894, 0.896, 0.898, 0.894, 0.894],
        "loss": [0.686, 0.409, 0.314, 0.263, 0.218],
        "val_loss": [0.362, 0.372, 0.358, 0.409, 0.401],
    }

    fig = get_training_curves(test_history)
    fig.savefig("eval")
