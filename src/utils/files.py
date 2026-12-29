import tarfile
from pathlib import Path


def folder_not_empty(path: Path) -> bool:
    """Return True if the folder exists and contains something."""
    return path.is_dir() and any(path.iterdir())


def extract_tar(file_path: Path, destination_dir: Path) -> None:
    with tarfile.open(file_path, "r:gz") as tar:
        tar.extractall(path=destination_dir, filter="data")
    print(file_path, "extracted to", destination_dir)
