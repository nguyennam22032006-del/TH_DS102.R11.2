from pathlib import Path

import numpy as np
import cv2 as cv

from SVM import SVM

BASE_DIR = Path(__file__).resolve().parent / "archive" / "chest_xray"
IMAGE_SIZE = (512, 512)
SVM_PARAMS = {"C": 100.0, "epochs": 8, "learning_rates": 0.001}
LABEL = {
    "NORMAL": 1,
    "PNEUMONIA": -1
}

def get_data(split: str = "train"):
    files = []
    for folder, label in LABEL.items():
        folder_path = BASE_DIR / split / folder
        for path in sorted(folder_path.iterdir()):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                files.append((path, label))

    images = np.empty((len(files), IMAGE_SIZE[0] * IMAGE_SIZE[1]), dtype=np.uint8)
    labels = np.empty(len(files), dtype=np.int8)
    for i, (path, label) in enumerate(files):
        img = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        img = cv.resize(img, IMAGE_SIZE, interpolation=cv.INTER_NEAREST_EXACT)
        images[i] = img.reshape(-1)
        labels[i] = label
    return images, labels

if __name__ == "__main__":
    X_train, y_train = get_data("train")
    model = SVM(**SVM_PARAMS)
    model.fit(X_train, y_train)
    del X_train, y_train

    X_test, y_test = get_data("test")
    metrics = model.evaluate(X_test, y_test, positive_label=LABEL["PNEUMONIA"])
    print(f"P: {metrics['precision']:.4f}")
    print(f"R: {metrics['recall']:.4f}")
    print(f"F: {metrics['f1']:.4f}")
