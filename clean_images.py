import os
from PIL import Image

folders = [
    "dataset/train/cats",
    "dataset/train/dogs",
    "dataset/validation/cats",
    "dataset/validation/dogs"
]

valid_extensions = (".jpg", ".jpeg", ".png")

for folder in folders:
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)

        if not filename.lower().endswith(valid_extensions):
            print("Removing non-image:", path)
            os.remove(path)
            continue

        if os.path.getsize(path) == 0:
            print("Removing empty file:", path)
            os.remove(path)
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                img.convert("RGB")

        except Exception:
            print("Removing corrupted image:", path)
            os.remove(path)

print("Cleaning completed.")