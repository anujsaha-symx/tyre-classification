import time
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

IMG_SIZE = 224
TEST_IMAGE_PATH = r"datasets/processed/test/bad"
NUM_RUNS = 100

import os
sample_image_name = os.listdir(TEST_IMAGE_PATH)[0]
sample_image_path = os.path.join(
    TEST_IMAGE_PATH,
    sample_image_name
)

def measure_inference_time(
    model_path,
    preprocess_function,
    model_name
):
    model = load_model(model_path)
    img = image.load_img(
        sample_image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_function(img_array)
    model.predict(img_array, verbose=0)
    start_time = time.time()
    for _ in range(NUM_RUNS):
        model.predict(img_array, verbose=0)
    end_time = time.time()
    avg_time = (end_time - start_time) / NUM_RUNS
    print(f"\n{model_name}")
    print(f"Average Inference Time: {avg_time:.6f} seconds")
    print(f"Average Inference Time: {avg_time*1000:.2f} ms")

measure_inference_time(
    model_path=r"models/resnet50_tyre_classifier.h5",
    preprocess_function=resnet_preprocess,
    model_name="ResNet50"
)

measure_inference_time(
    model_path=r"models/efficientnet_tyre_classifier.keras",
    preprocess_function=efficientnet_preprocess,
    model_name="EfficientNetB0"
)