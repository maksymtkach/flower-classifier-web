from pathlib import Path

from hydra.utils import to_absolute_path

from src.augmentation import augment_and_save_dataset
from src.constants import HEIGHT, WIDTH, TRAINING_BATCH_SIZE, FLOWERS_DATASET_URL, DATA_DIR, AUGMENTED_DIR
from src.utils.download import download_file_from_url

import tensorflow as tf

from src.utils.files import extract_tar, delete_file

# TODO: prepare_data explanation

def load_datasets(config):
    """
    Load the training and validation datasets.

    The training set is read from the augmented training directory
    and shuffled with the configured seed.
    The validation set is read from the untouched validation split and is not shuffled,
    so evaluation is consistent.

    Returns the training dataset, the validation dataset and the list of class names.
    Raises ValueError if the two datasets do not contain the same classes.
    """

    train_set = tf.keras.preprocessing.image_dataset_from_directory(
        to_absolute_path(config.data.augmented_train_dir),
        seed=config.seed,
        shuffle=True,
        image_size=(config.image.height, config.image.width),
        batch_size=config.data.batch_size
    )

    val_set = tf.keras.preprocessing.image_dataset_from_directory(
        Path(to_absolute_path(config.data.split_dir)) / "val",
        seed=config.seed,
        shuffle=False,
        image_size=(config.image.height, config.image.width),
        batch_size=config.data.batch_size
    )

    if train_set.class_names != val_set.class_names:
        raise ValueError(f"Class mismatch between {train_set.class_names} and {val_set.class_names}")

    image_cat = train_set.class_names

    return train_set, val_set, image_cat

def main():
    """
    Download and extract the original flower photos dataset.
    Run once to obtain the raw data; afterwards the raw folder is tracked by DVC.
    """
    file = download_file_from_url(FLOWERS_DATASET_URL, DATA_DIR)
    data = extract_tar(file, DATA_DIR)
    delete_file(file)

if __name__ == "__main__":
    main()