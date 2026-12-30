import pytest

from src.split_data import main, split_files

NAMES = [f"photo_{i}.jpg" for i in range(100)]


def test_split_files():
    train, val, test = split_files(NAMES, 0.7, 0.15, 1000)

    assert len(train) == 70 and len(val) == 15 and len(test) == 15


def test_data_leakage():
    """Every photo must be in exactly one subset."""
    train, val, test = split_files(NAMES, 0.7, 0.15, 1000)

    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert set(train) | set(val) | set(test) == set(NAMES)


def test_same_seed_gives_same_split():
    """The split is reproducible, even if the files are listed in another order."""
    first = split_files(NAMES, 0.7, 0.15, 123)
    second = split_files(list(reversed(NAMES)), 0.7, 0.15, 123)

    assert first == second


def test_different_seed_gives_different_split():
    assert split_files(NAMES, 0.7, 0.15, 1) != split_files(NAMES, 0.7, 0.15, 2)


@pytest.mark.parametrize(
    ("train_ratio", "val_ratio"),
    [(0.7, 0.3), (0.9, 0.2), (0, 0.15), (1.2, 0.1), (0.7, -0.1)],
)
def test_wrong_ratios_are_rejected(train_ratio, val_ratio):
    with pytest.raises(ValueError):
        split_files(NAMES, train_ratio, val_ratio, 123)


@pytest.fixture
def split_config(config, tmp_path):
    """Return the configuration with its folders pointing to a temporary location."""
    config.data.raw_dir = str(tmp_path / "raw")
    config.data.split_dir = str(tmp_path / "split")
    return config


def test_main_splits_every_class_on_disk(split_config, tmp_path):
    for flower in ("daisy", "roses"):
        folder = tmp_path / "raw" / flower
        folder.mkdir(parents=True)
        for i in range(20):
            (folder / f"{i}.jpg").write_bytes(b"photo")
        (folder / "notes.txt").write_text("not a photo")

    main.__wrapped__(split_config)  # the function itself, without Hydra around it

    for flower in ("daisy", "roses"):
        counts = [
            len(list((tmp_path / "split" / subset / flower).iterdir()))
            for subset in ("train", "val", "test")
        ]
        assert counts == [14, 3, 3]


def test_main_refuses_to_overwrite_raw_data(split_config):
    """The split folder is emptied first, so it must never be the raw folder."""
    split_config.data.split_dir = split_config.data.raw_dir

    with pytest.raises(ValueError):
        main.__wrapped__(split_config)
