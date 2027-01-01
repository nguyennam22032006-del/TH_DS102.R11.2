import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
from skimage.io import imread
from skimage.transform import resize
from sklearn.metrics import accuracy_score


def predict(x_test, mean_faces):
    distances = {}
    for person in mean_faces:
        distances[person] = np.linalg.norm(x_test - mean_faces[person])

    return min(distances, key=distances.get)


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent / "YALE" / "YALE" / "centered"
    X_test = []
    y_test = []
    for image_file in sorted(BASE_DIR.glob("subject*.happy.pgm")):
        image = resize(imread(image_file), (32, 32), anti_aliasing=True)
        X_test.append(image.reshape(-1))
        y_test.append(image_file.name.split(".")[0])
    X_test = np.array(X_test)

    from assignment2 import data, pca, persons
    mean_faces = {}
    for person in persons:
        mean_face = np.mean(data[person], axis=0)
        mean_faces[person] = pca.transform(mean_face)

    X_test_pca = pca.transform(X_test)
    y_pred = [predict(x_test, mean_faces) for x_test in X_test_pca]

    accuracy = accuracy_score(y_test, y_pred) * 100

    print(f"{'y_test':<12}y_pred")
    for actual, predicted in zip(y_test, y_pred):
        print(f"{actual:<12}{predicted}")
    print(f"Accuracy: {accuracy:.2f}%")

    
