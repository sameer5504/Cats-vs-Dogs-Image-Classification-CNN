import os
import tensorflow as tf

folders = [
    "dataset/train/cats",
    "dataset/train/dogs",
    "dataset/validation/cats",
    "dataset/validation/dogs"
]

for folder in folders:
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        try:
            img_bytes = tf.io.read_file(path)
            img = tf.io.decode_image(img_bytes, channels=3)
        except Exception as e:
            print("BAD IMAGE:", path)
            print("Reason:", e)
            os.remove(path)

print("Finished checking images.")