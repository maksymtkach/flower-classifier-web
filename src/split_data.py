import logging
import random
import shutil
from pathlib import Path

import hydra
from hydra.utils import to_absolute_path
from omegaconf import DictConfig

from src.utils.files import copy_files

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUBSET_NAMES = ("train", "val", "test")


def split_files(files, train_ratio, val_ratio, seed):
    """
    Divide files at random into train, val and test, without overlap.
    The same seed always gives the same split. Raises ValueError for invalid ratios.
    """
    if (
        not 0 < train_ratio < 1
        or not 0 <= val_ratio < 1
        or train_ratio + val_ratio >= 1
    ):
        raise ValueError(
            "Ratios must be between 0 and 1 and leave a share for the test set."
        )

    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)

    n_train = int(len(shuffled) * train_ratio)
    n_val = int(len(shuffled) * val_ratio)
    return (
        shuffled[:n_train],
        shuffled[n_train : n_train + n_val],
        shuffled[n_train + n_val :],
    )


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(config: DictConfig) -> None:
    """Split the photos of every class and copy them to the split directory."""
    raw_dir = Path(to_absolute_path(config.data.raw_dir))
    split_dir = Path(to_absolute_path(config.data.split_dir))

    if split_dir.resolve() == raw_dir.resolve():
        raise ValueError("split_dir must differ from raw_dir.")
    if split_dir.exists():
        shutil.rmtree(split_dir)

    class_dirs = sorted(d for d in raw_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No class folders found in {raw_dir}")

    for class_dir in class_dirs:
        images = [
            f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        ]
        subsets = split_files(
            images, config.data.split.train, config.data.split.val, config.seed
        )

        for subset_name, files in zip(SUBSET_NAMES, subsets):
            copy_files(files, split_dir / subset_name / class_dir.name)
            log.info("%s/%s: %d images", subset_name, class_dir.name, len(files))


if __name__ == "__main__":
    main()
