from pathlib import Path

import hydra
import tensorflow as tf
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from src.utils.download import download_file_from_url
from src.utils.files import delete_file, extract_tar

PROJECT_ROOT = Path(__file__).resolve().parent.parent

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

@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(config: DictConfig) -> None:
    """
    Download and extract the original flower photos dataset.
    Run once to obtain the raw data; afterward the raw folder is tracked by DVC.
    """
    file = download_file_from_url(config.data.url, PROJECT_ROOT / 'data')
    extract_tar(file, PROJECT_ROOT / 'data')
    delete_file(file)

if __name__ == "__main__":
    main()