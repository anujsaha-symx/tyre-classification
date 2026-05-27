import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_PATH = r"models/efficientnet_tyre_classifier.keras"
TEST_DIR = r"datasets/processed/test"
IMG_SIZE = 224
BATCH_SIZE = 32

from tensorflow.keras.applications.efficientnet import preprocess_input
test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)
test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

model = load_model(MODEL_PATH)
pred_probs = model.predict(test_data)
predictions = (pred_probs > 0.5).astype(int).flatten()
true_labels = test_data.classes
class_labels = list(test_data.class_indices.keys())

misclassified = np.where(predictions != true_labels)[0]
print(f"Total Misclassified: {len(misclassified)}")

plt.figure(figsize=(14, 12))
for i, idx in enumerate(misclassified[:9]):
    img_path = test_data.filepaths[idx]
    img = tf.keras.preprocessing.image.load_img(
        img_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    true_class = class_labels[int(true_labels[idx])]
    pred_class = class_labels[int(predictions[idx])]
    plt.subplot(3, 3, i + 1)
    plt.imshow(img_array.astype("uint8"))
    plt.title(
        f"True: {true_class} and Pred: {pred_class}",
        fontsize=10
    )
    plt.axis("off")
plt.subplots_adjust(
    hspace=0.4,
    wspace=0.2
)
plt.suptitle(
    "Misclassified Tyre Images",
    fontsize=16
)
plt.show()