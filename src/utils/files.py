import os
import shutil
import tarfile
from pathlib import Path


def folder_not_empty(path) -> bool:
    """Return True if the folder contains at least one item."""
    return len(os.listdir(path)) != 0


def extract_tar(file_path, destination_dir):
    """Extract a .tgz archive, unless its folder already has data. Return the folder."""
    file_name, _file_ext = os.path.splitext(Path(file_path).name)
    path = destination_dir / file_name
    if path.exists() and folder_not_empty(path):
        print("There is data in preferred directory", path)
        return path

    with tarfile.open(file_path, "r:gz") as tar:
        tar.extractall(path=destination_dir, filter="data")
        print(file_path, "extracted to", path)
        return path


def delete_file(file_path):
    """Delete a file."""
    os.remove(file_path)
    print(file_path, "removed")


def copy_files(files, target_dir):
    """Copy files into target_dir and create the folder if needed."""
    target_dir.mkdir(parents=True, exist_ok=True)
    for file in files:
        shutil.copy2(file, target_dir / file.name)
