import tensorflow as tf
import os
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
MODEL_PATH = "saved_model/image_classifier.keras"


def main():
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(DATASET_DIR, "validation"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    )

    val_ds = val_ds.map(
        lambda x, y: (preprocess_input(x), y)
    )

    model = tf.keras.models.load_model(MODEL_PATH)

    loss, accuracy = model.evaluate(val_ds)

    print(f"Validation Loss: {loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()