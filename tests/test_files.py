import tarfile

import pytest

from src.utils import download
from src.utils.files import copy_files, delete_file, extract_tar, folder_not_empty


def test_folder_not_empty(tmp_path):
    assert not folder_not_empty(tmp_path)

    (tmp_path / "photo.jpg").touch()

    assert folder_not_empty(tmp_path)


def test_copy_files_keeps_originals(tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"photo")

    copy_files([photo], tmp_path / "new" / "folder")

    assert (tmp_path / "new" / "folder" / "photo.jpg").read_bytes() == b"photo"
    assert photo.exists()


def test_delete_file(tmp_path):
    photo = tmp_path / "photo.jpg"
    photo.touch()

    delete_file(photo)

    assert not photo.exists()


@pytest.fixture
def archive(tmp_path):
    """Create flowers.tgz, which contains flowers/daisy.jpg."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "daisy.jpg").write_bytes(b"from archive")
    path = tmp_path / "flowers.tgz"
    with tarfile.open(path, "w:gz") as tar:
        tar.add(source, arcname="flowers")
    return path


def test_extract_tar(archive, tmp_path):
    folder = extract_tar(archive, tmp_path)

    assert folder == tmp_path / "flowers"
    assert (folder / "daisy.jpg").read_bytes() == b"from archive"


def test_extract_tar_keeps_existing_data(archive, tmp_path):
    existing = tmp_path / "flowers" / "daisy.jpg"
    existing.parent.mkdir()
    existing.write_bytes(b"already here")

    extract_tar(archive, tmp_path)

    assert existing.read_bytes() == b"already here"


def test_download_skips_existing_file(monkeypatch, tmp_path):
    """An existing file is reused, so nothing is requested from the internet."""

    def fail(*args, **kwargs):
        raise AssertionError("Should not download")

    monkeypatch.setattr(download.requests, "get", fail)
    (tmp_path / "flowers.tgz").touch()

    result = download.download_file_from_url(
        "https://example.com/flowers.tgz", tmp_path
    )

    assert result == tmp_path / "flowers.tgz"
