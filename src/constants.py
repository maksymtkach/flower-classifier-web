from pathlib import Path
# TODO: get rid of constants -> move to config
HEIGHT, WIDTH = 224, 224
FLOWERS_DATASET_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AUGMENTED_DIR = PROJECT_ROOT / "data/flower_photos_augmented"
TRAINING_BATCH_SIZE = 32

# Images are loaded a bit larger than the target size so RandomCrop has room to crop from.
LOAD_HEIGHT, LOAD_WIDTH = HEIGHT + 20, WIDTH + 20
COPIES_PER_IMAGE = config.augmentation