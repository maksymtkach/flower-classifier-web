import logging
import shutil
from pathlib import Path

import cv2
import hydra
import numpy as np
import tensorflow as tf
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers

log = logging.getLogger(__name__)


def get_initial_augmentation(config):
    """Build the random changes (rotation, crop, flip, ...) from the config."""
    return keras.Sequential(
        [
            layers.RandomRotation(config.augmentation.rotation),
            layers.RandomCrop(config.image.height, config.image.width),
            layers.RandomFlip(config.augmentation.flip),
            layers.RandomZoom(config.augmentation.zoom),
            layers.RandomContrast(config.augmentation.contrast),
            layers.RandomBrightness(config.augmentation.brightness),
        ],
        name="init_data_augmentation",
    )


def augment_and_save_dataset(config, flowers_data, output_dir=None):
    """Create an augmented copy of the training set on disk.

    For every image in `flowers_data`, save the original resized to the model input size,
    plus `config.augmentation.copies_per_image` randomly augmented copies, into `output_dir`.
    The class-subfolder structure is preserved. Returns `output_dir`.
    """
    # Always regenerate from scratch: stale files from a previous run with other
    # parameters must not mix with the new ones. DVC decides whether this stage runs at all.

    if output_dir.exists():
        shutil.rmtree(output_dir)

    augmentation = get_initial_augmentation(config)

    class_dirs = [d for d in flowers_data.iterdir() if d.is_dir()]

    for class_dir in class_dirs:
        out_class_dir = output_dir / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        for image_path in class_dir.glob("*"):
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            image_resized = cv2.resize(
                image, (config.augmentation.load_width, config.augmentation.load_height)
            )
            batch = np.expand_dims(image_resized, axis=0)

            original = cv2.resize(image, (config.image.width, config.image.height))
            cv2.imwrite(str(out_class_dir / image_path.name), original)

            for i in range(config.augmentation.copies_per_image):
                augmented = augmentation(batch, training=True).numpy()[0]
                augmented = np.clip(augmented, 0, 255).astype(np.uint8)
                augmented_path = (
                    out_class_dir / f"{image_path.stem}_aug{i}{image_path.suffix}"
                )
                cv2.imwrite(str(augmented_path), augmented)

    print(f"Expanded dataset saved to {output_dir}")
    return output_dir


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(config: DictConfig) -> None:
    """Augment the training split and save it to the augmented training directory."""
    tf.keras.utils.set_random_seed(config.seed)

    input_dir = Path(to_absolute_path(config.data.split_dir)) / "train"
    output_dir = Path(to_absolute_path(config.data.augmented_train_dir))

    augment_and_save_dataset(config, input_dir, output_dir)
    log.info("Augmented training set saved to %s", output_dir)


if __name__ == "__main__":
    main()
