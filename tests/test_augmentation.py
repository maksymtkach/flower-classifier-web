import cv2

from src.augmentation import augment_and_save_dataset


def test_augmentation_adds_copies(config, make_image_bytes, tmp_path):
    source = tmp_path / "train" / "roses"
    source.mkdir(parents=True)
    (source / "rose.png").write_bytes(make_image_bytes())
    (source / "notes.txt").write_text("not a photo")
    output = tmp_path / "augmented"
    (output / "roses").mkdir(parents=True)
    (output / "roses" / "old.png").touch()  # left over from an earlier run

    augment_and_save_dataset(config, tmp_path / "train", output)

    files = sorted(path.name for path in (output / "roses").iterdir())
    assert files == ["rose.png", "rose_aug0.png", "rose_aug1.png"]
    for name in files:
        assert cv2.imread(str(output / "roses" / name)).shape == (224, 224, 3)
