import os
import random
import shutil
from sklearn.model_selection import train_test_split

SOURCE_DIR = r"datasets/processed/all"
OUTPUT_DIR = r"datasets/processed"

classes = ["good", "bad"]
SPLITS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

for cls in classes:
    class_path = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(class_path)
    random.shuffle(images)
    train_imgs, temp_imgs = train_test_split(
        images,
        test_size=0.30,
        random_state=42
    )
    val_imgs, test_imgs = train_test_split(
        temp_imgs,
        test_size=0.50,
        random_state=42
    )
    split_map = {
        "train": train_imgs,
        "val": val_imgs,
        "test": test_imgs
    }
    for split_name, split_images in split_map.items():
        split_class_dir = os.path.join(
            OUTPUT_DIR,
            split_name,
            cls
        )
        os.makedirs(split_class_dir, exist_ok=True)
        for img_name in split_images:
            src = os.path.join(class_path, img_name)
            dst = os.path.join(split_class_dir, img_name)
            shutil.copy(src, dst)
            
print("Split done")