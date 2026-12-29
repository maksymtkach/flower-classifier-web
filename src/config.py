from pathlib import Path

from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "flower_photos"
SPLITS_FILE = DATA_DIR / "splits.csv"
PROCESSED_DIR = DATA_DIR / "processed"
DATA_CONFIG = PROJECT_ROOT / "conf" / "data" / "flowers.yaml"


def load_data_config() -> DictConfig:
    return OmegaConf.load(DATA_CONFIG)
