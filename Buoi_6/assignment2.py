import numpy as np
from skimage.io import imread
from skimage.transform import resize
import cv2 as cv
from matplotlib import pyplot as plt
import os
from pathlib import Path
from assignment1 import PCA

BASE_DIR = Path(__file__).resolve().parent / "YALE" / "YALE" / "centered"
persons = [f"subject{i:02d}" for i in range(1, 16)]


def read_face(image_file):
    image = imread(os.path.join(BASE_DIR, image_file))
    return resize(image, (32, 32), anti_aliasing=True)


data = {}
for person in persons:
    data[person] = []
    image_files = [f for f in os.listdir(BASE_DIR)
                   if f.startswith(person + ".") and f.endswith(".pgm") and f != f"{person}.happy.pgm"]
    for image_file in image_files:
        data[person].append(read_face(image_file))

    data[person] = np.concatenate(data[person], axis=0).reshape(10, -1)

X = [x for x in data.values()]
X = np.concatenate(X, axis=0)

pca = PCA(d=20)
pca.fit(X)

if __name__ == "__main__":
    plt.figure(figsize=(10, 5))
    evectors = pca.U.tolist()
    for ith, evector in enumerate(evectors):
        plt.subplot(4, 5, ith + 1)
        plt.imshow(np.array(evector).reshape(32, 32), cmap="gray")
        plt.title(ith + 1)
        plt.axis('off')

    plt.show()
