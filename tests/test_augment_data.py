import cv2
import numpy as np

from src.augment_data import build_processed_dataset

SETTINGS = dict(image_size=32, crop_margin=8, rotation=0.2, copies_per_image=2, seed=1)


def test_only_training_photos_are_augmented(tmp_path):
    raw, splits = tmp_path / "raw", tmp_path / "splits.csv"
    (raw / "daisy").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a", "b", "c"):
        cv2.imwrite(str(raw / "daisy" / f"{name}.jpg"), rng.integers(0, 255, (50, 60, 3), np.uint8))
    splits.write_text("path,split\ndaisy/a.jpg,train\ndaisy/b.jpg,val\ndaisy/c.jpg,test\n")

    def build(name):
        # The output folder does not exist yet, as in a fresh clone.
        build_processed_dataset(raw, splits, tmp_path / name, **SETTINGS)
        files = sorted((tmp_path / name).rglob("*.jpg"))
        return {p.relative_to(tmp_path / name).as_posix(): p.read_bytes() for p in files}

    first = build("one")
    assert list(first) == [
        "test/daisy/c.jpg",
        "train/daisy/a.jpg",
        "train/daisy/a_aug0.jpg",
        "train/daisy/a_aug1.jpg",
        "val/daisy/b.jpg",
    ]
    assert first == build("two")
    assert cv2.imread(str(tmp_path / "one/train/daisy/a_aug0.jpg")).shape == (32, 32, 3)
