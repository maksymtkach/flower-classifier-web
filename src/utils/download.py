from pathlib import Path
from urllib.parse import urlparse

import requests


def download_file_from_url(url: str, directory: Path) -> Path:
    """Download a file into a directory and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    file_path = directory / Path(urlparse(url).path).name

    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(file_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
    print(file_path, "downloaded")
    return file_path
