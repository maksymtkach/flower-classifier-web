import cv2
import numpy as np
import tensorflow as tf
from hydra.utils import instantiate
from tensorflow import keras
from keras.layers import Dense
import hydra

from src.constants import HEIGHT, WIDTH, PROJECT_ROOT, AUGMENTED_DIR
from src.prepare_data import load_datasets


def build_model(config):
    """Build and compile the transfer-learning model based on MobileNetV2 (a much smaller/lighter backbone than ResNet101)."""
    imported_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(HEIGHT, WIDTH, 3),
        pooling='avg', classes=5,
        weights='imagenet')
    for layer in imported_model.layers:
        layer.trainable = False

    imported_model.summary()

    dnn_model = keras.Sequential()
    dnn_model.add(imported_model)
    # dnn_model.add(Flatten())
    dnn_model.add(Dense(512, activation='relu'))
    dnn_model.add(Dense(5, activation='softmax'))

    configured_optimizer = instantiate(config.model.optimizer)
    dnn_model.compile(optimizer=configured_optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return dnn_model


def train_model(dnn_model, train_set, validation_set, epochs=10):
    """Train the model and return the training history."""
    history = dnn_model.fit(
        train_set,
        validation_data=validation_set,
        epochs=epochs,
        shuffle=False
    )
    return history


def predict_image(dnn_model, image_path, image_cat):
    """Run inference on a single image and print the predicted category."""
    image = cv2.imread(str(image_path))
    image_resized = cv2.resize(image, (HEIGHT, WIDTH))
    image = np.expand_dims(image_resized, axis=0)
    print(image.shape)

    model_pred = dnn_model.predict(image)
    print(model_pred)
    predicted_class = image_cat[np.argmax(model_pred)]
    print("The predicted category is", predicted_class)
    return predicted_class

@hydra.main(version_base="1.3", config_path=str(PROJECT_ROOT), config_name='config-example')
def main(config):
    train_set, validation_set, image_cat = load_datasets(AUGMENTED_DIR)
    dnn_model = build_model(config)
    train_model(dnn_model, train_set, validation_set)

    sample_image = list((AUGMENTED_DIR / 'sunflowers').glob('*'))[1]
    predict_image(dnn_model, sample_image, image_cat)


if __name__ == "__main__":
    main()
