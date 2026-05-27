import os
import cv2
import matplotlib.pyplot as plt
import random

path = r"datasets/processed/all/bad"
images = random.sample(os.listdir(path), 9)
plt.figure(figsize=(10,10))
for i, img_name in enumerate(images):
    img = cv2.imread(os.path.join(path, img_name))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.subplot(3,3,i+1)
    plt.imshow(img)
    plt.axis("off")
plt.show()