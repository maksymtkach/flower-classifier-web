from collections import Counter

import pytest

from src.split_data import split_dataset


@pytest.fixture
def raw_dir(tmp_path):
    for name in ("daisy", "roses"):
        (tmp_path / name).mkdir()
        for i in range(20):
            (tmp_path / name / f"{i}.jpg").write_bytes(f"{name}{i}".encode())
    return tmp_path


def test_split_is_repeatable_and_stratified(raw_dir):
    rows = split_dataset(raw_dir, 0.2, 0.1, seed=1)
    assert rows == split_dataset(raw_dir, 0.2, 0.1, seed=1)
    assert rows != split_dataset(raw_dir, 0.2, 0.1, seed=2)
    counts = Counter((row["path"].split("/")[0], row["split"]) for row in rows)
    for name in ("daisy", "roses"):
        assert [counts[name, s] for s in ("train", "val", "test")] == [14, 4, 2]


def test_duplicate_photos_are_kept_once(raw_dir):
    (raw_dir / "daisy" / "copy.jpg").write_bytes(b"daisy0")
    assert len(split_dataset(raw_dir, 0.2, 0.1, seed=1)) == 40


def test_invalid_fractions_are_rejected(raw_dir):
    with pytest.raises(ValueError):
        split_dataset(raw_dir, 0.6, 0.4, seed=1)
