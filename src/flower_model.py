from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from hydra.utils import instantiate
from keras.src.layers import Rescaling, Dropout, Input
from omegaconf import OmegaConf
from tensorflow import keras
from keras.layers import Dense
import hydra
import mlflow

from src.evaluation import get_confusion_matrix, get_training_curves
from src.prepare_data import load_datasets

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def build_model(config):
    """Build and compile the transfer-learning model based on MobileNetV2 (a much smaller/lighter backbone than ResNet101)."""
    imported_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(config.image.height, config.image.width, 3),
        pooling='avg',
        weights='imagenet')
    for layer in imported_model.layers:
        layer.trainable = False

    imported_model.summary()

    dnn_model = keras.Sequential()
    dnn_model.add(Input(shape=(config.image.height, config.image.width, 3)))
    dnn_model.add(Rescaling(scale=1./127.5, offset=-1))
    dnn_model.add(imported_model)
    # dnn_model.add(Flatten())
    dnn_model.add(Dense(config.model.hidden_units, activation='relu'))
    dnn_model.add(Dropout(config.model.dropout))
    dnn_model.add(Dense(config.model.num_classes, activation='softmax'))

    configured_optimizer = instantiate(config.model.optimizer)
    dnn_model.compile(optimizer=configured_optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return dnn_model


def train_model(config, dnn_model, train_set, validation_set):
    """Train the model with early stopping and return the training history."""
    callback = keras.callbacks.EarlyStopping(
        monitor=config.model.early_stopping.monitor,
        patience=config.model.early_stopping.patience,
        restore_best_weights=True # without this, it stops early but keeps the last weights instead of the best
    )

    history = dnn_model.fit(
        train_set,
        validation_data=validation_set,
        epochs=config.model.epochs,
        shuffle=False,
        callbacks=[callback]
    )
    return history


def predict_image(config, dnn_model, image_path, image_cat):
    """Run inference on a single image (by path) and print the predicted category."""
    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image, (config.image.height, config.image.width))
    image = np.expand_dims(image_resized, axis=0)
    print(image.shape)

    model_pred = dnn_model.predict(image)
    print(model_pred)
    predicted_class = image_cat[np.argmax(model_pred)]
    print("The predicted category is", predicted_class)
    return predicted_class

def flatten_dict(config: dict, prefix: str = "") -> dict:
    result = {}

    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key

        if key == "_target_":
            result[prefix or key] = value.rsplit(".", 1)[-1]

        elif isinstance(value, dict):
            result.update(flatten_dict(value, name))

        elif value is not None:
            result[name] = value

    return result

@hydra.main(version_base="1.3", config_path="../config", config_name='config')
def main(config):
    tf.keras.utils.set_random_seed(config.seed)

    mlflow.set_tracking_uri(uri=config.mlflow.tracking_uri)

    mlflow.set_experiment(config.mlflow.experiment_name)

    train_set, validation_set, image_cat = load_datasets(config)

    if train_set.class_names != config.data.class_names:
        raise ValueError(f"Class mismatch between {train_set.class_names} and {config.data.class_names}")

    mlflow.keras.autolog()

    with mlflow.start_run():
        params = OmegaConf.to_container(config, resolve=True)
        mlflow.log_params(flatten_dict(params))
        mlflow.log_text(
            OmegaConf.to_yaml(config, resolve=True),
            "config.yaml"
        )

        dnn_model = build_model(config)
        history = train_model(config, dnn_model, train_set, validation_set)

        # sample_image = list((PROJECT_ROOT / 'data' / 'split' / 'test' / 'sunflowers').glob('*'))[1]
        # predict_image(config, dnn_model, sample_image, image_cat)

        predict = dnn_model.predict(validation_set)
        all_labels = [labels.numpy() for images, labels in validation_set]
        mlflow.log_figure(get_confusion_matrix(y_true=np.concatenate(all_labels), y_pred=np.argmax(predict, axis=1), labels=image_cat), 'confusion_matrix.png')
        mlflow.log_figure(get_training_curves(history.history), 'training_curves.png')



if __name__ == "__main__":
    main()
