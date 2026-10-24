from src.augmentation import augment_and_save_dataset
from src.constants import HEIGHT, WIDTH, TRAINING_BATCH_SIZE, FLOWERS_DATASET_URL, DATA_DIR, AUGMENTED_DIR
from src.utils.download import download_file_from_url

import tensorflow as tf

from src.utils.files import extract_tar, delete_file

def load_datasets(flowers_data):
    """Build the training and validation datasets from a (possibly augmented) flower photos directory."""
    train_set, validation_set = tf.keras.preprocessing.image_dataset_from_directory(
        flowers_data,
        validation_split=0.2,
        subset="both",
        seed=123,
        image_size=(HEIGHT, WIDTH),
        batch_size=TRAINING_BATCH_SIZE)

    image_cat = train_set.class_names
    print(image_cat)

    return train_set, validation_set, image_cat

def main():
    file = download_file_from_url(FLOWERS_DATASET_URL, DATA_DIR)
    data = extract_tar(file, DATA_DIR)
    delete_file(file)
    augment_and_save_dataset(data, AUGMENTED_DIR)

if __name__ == "__main__":
    main()