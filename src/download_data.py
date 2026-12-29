"""Fetch the original dataset from its public source.

Normally `dvc pull` provides this data. Use this script to rebuild it without DVC storage.
"""

from src.config import DATA_DIR, RAW_DIR
from src.utils.download import download_file_from_url
from src.utils.files import extract_tar, folder_not_empty

FLOWERS_DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
)


def main() -> None:
    if folder_not_empty(RAW_DIR):
        print("Dataset already present in", RAW_DIR)
        return
    archive = download_file_from_url(FLOWERS_DATASET_URL, DATA_DIR)
    extract_tar(archive, DATA_DIR)
    archive.unlink()


if __name__ == "__main__":
    main()
