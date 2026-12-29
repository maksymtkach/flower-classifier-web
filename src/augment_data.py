"""Build the processed dataset: resized photos, plus augmented copies for training only."""

import csv
import shutil
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from src.config import PROCESSED_DIR, RAW_DIR, SPLITS_FILE, load_data_config


def save_image(path: Path, image) -> None:
    pixels = np.clip(np.asarray(image), 0, 255).astype(np.uint8)
    if not cv2.imwrite(str(path), pixels):
        raise OSError(f"Could not write {path}")


def build_processed_dataset(
    raw_dir: Path,
    splits_file: Path,
    output_dir: Path,
    *,
    image_size: int,
    crop_margin: int,
    rotation: float,
    copies_per_image: int,
    seed: int,
) -> None:
    """Write output_dir/<split>/<class>/<image>, replacing any earlier output.

    Every photo gets a center-cropped copy. Training photos also get
    `copies_per_image` randomly rotated and cropped copies.
    """
    if output_dir.exists():
        shutil.rmtree(output_dir)

    load_size = image_size + crop_margin
    center_crop = layers.CenterCrop(image_size, image_size)
    augmentation = keras.Sequential(
        [
            layers.RandomRotation(rotation, seed=seed),
            layers.RandomCrop(image_size, image_size, seed=seed),
        ],
        name="data_augmentation",
    )

    with open(splits_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        source = raw_dir / row["path"]
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Could not read {source}")
        batch = np.expand_dims(cv2.resize(image, (load_size, load_size)), axis=0)

        out_dir = output_dir / row["split"] / source.parent.name
        out_dir.mkdir(parents=True, exist_ok=True)
        save_image(out_dir / source.name, center_crop(batch)[0])

        if row["split"] == "train":
            for i in range(copies_per_image):
                augmented = augmentation(batch, training=True)[0]
                save_image(out_dir / f"{source.stem}_aug{i}{source.suffix}", augmented)

    print(f"Processed dataset saved to {output_dir}")


def main() -> None:
    build_processed_dataset(RAW_DIR, SPLITS_FILE, PROCESSED_DIR, **load_data_config().augment)


if __name__ == "__main__":
    main()
