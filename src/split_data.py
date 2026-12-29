"""Assign every original photo to train, val or test, before any augmentation.

Splitting first keeps augmented copies of a photo out of the validation and test sets.
"""

import csv
import hashlib
import random
from collections import Counter
from pathlib import Path

from src.config import RAW_DIR, SPLITS_FILE, load_data_config


def split_dataset(
    raw_dir: Path, val_fraction: float, test_fraction: float, seed: int
) -> list[dict[str, str]]:
    """Split each class separately, so class proportions match across the splits.

    Files with identical content are kept once, so a duplicate cannot cross splits.
    """
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")

    rng = random.Random(seed)
    seen: set[str] = set()
    rows = []
    for class_dir in sorted(d for d in raw_dir.iterdir() if d.is_dir()):
        images = []
        for path in sorted(class_dir.glob("*.jpg")):
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest not in seen:
                seen.add(digest)
                images.append(path)
        rng.shuffle(images)

        n_val = round(len(images) * val_fraction)
        n_test = round(len(images) * test_fraction)
        for i, path in enumerate(images):
            split = "val" if i < n_val else "test" if i < n_val + n_test else "train"
            rows.append({"path": path.relative_to(raw_dir).as_posix(), "split": split})
    return sorted(rows, key=lambda row: row["path"])


def main() -> None:
    rows = split_dataset(RAW_DIR, **load_data_config().split)
    with open(SPLITS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "split"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Split sizes:", dict(Counter(row["split"] for row in rows)))


if __name__ == "__main__":
    main()
