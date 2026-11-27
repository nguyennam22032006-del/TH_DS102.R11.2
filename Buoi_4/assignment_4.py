import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

from main import LABEL, SVM_PARAMS, get_data
from SVM import SVM


def fit_sklearn(X, y, scale, epochs):
    model = SGDClassifier(
        loss="hinge", alpha=0.01, learning_rate="constant", eta0=0.05, shuffle=False
    )
    classes = list(LABEL.values())
    rng = np.random.default_rng(42)
    batch_size = 64

    for epoch in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            indices = order[start:start + batch_size]
            X_batch = X[indices].astype(np.float32)
            X_batch *= scale
            model.partial_fit(X_batch, y[indices], classes=classes)

    return model


def evaluate_sklearn(model, X, y_true, scale):
    X = X.astype(np.float32)
    X *= scale
    y_predict = model.predict(X)
    positive = LABEL["PNEUMONIA"]

    P = precision_score(y_true, y_predict, pos_label=positive, zero_division=0)
    R = recall_score(y_true, y_predict, pos_label=positive, zero_division=0)
    F = f1_score(y_true, y_predict, pos_label=positive, zero_division=0)
    return P, R, F


if __name__ == "__main__":
    X_train, y_train = get_data("train")
    numpy_model = SVM(**SVM_PARAMS)
    numpy_model.fit(X_train, y_train)
    scale = numpy_model.input_scale
    sklearn_model = fit_sklearn(X_train, y_train, scale, numpy_model.epochs)
   

    X_test, y_test = get_data("test")
    scores = numpy_model.evaluate(X_test, y_test, positive_label=LABEL["PNEUMONIA"])
    P, R, F = evaluate_sklearn(sklearn_model, X_test, y_test, scale)

    print(f"P: NumPy {scores['precision']:.4f} | sklearn {P:.4f}")
    print(f"R: NumPy {scores['recall']:.4f} | sklearn {R:.4f}")
    print(f"F: NumPy {scores['f1']:.4f} | sklearn {F:.4f}")
