import os
import cv2
from tqdm import tqdm

RAW_DATASET_PATHS = [
    r"datasets/raw/kaggle",
    r"datasets/raw/mendeley"
]
OUTPUT_PATH = r"datasets/processed/all"

IMG_SIZE = 224

classes = ["good", "bad"]

for cls in classes:
    output_class_path = os.path.join(OUTPUT_PATH, cls)
    os.makedirs(output_class_path, exist_ok=True)
    count = 0
    for dataset_path in RAW_DATASET_PATHS:
        class_path = os.path.join(dataset_path, cls)
        if not os.path.exists(class_path):
            continue
        for img_name in tqdm(os.listdir(class_path), desc=f"{cls}"):
            img_path = os.path.join(class_path, img_name)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE)) # Resize
                save_path = os.path.join(
                    output_class_path,
                    f"{count}.jpg"
                )
                cv2.imwrite(save_path, img)
                count += 1
            except Exception as e:
                print(f"Error: {img_path}")
                print(e)

print("Preprocessed dataset saved to:", OUTPUT_PATH)