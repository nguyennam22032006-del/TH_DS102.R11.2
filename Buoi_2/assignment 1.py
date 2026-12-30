from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from data_preprocessing import load_data
from evaluation import danh_gia


class LogisticRegression:
    def __init__(self, epoch=2000, lr=0.05):
        self.epoch = epoch
        self.lr = lr

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def loss_fn(self, y, p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def predict(self, X):
        return self.sigmoid(X @ self.w + self.b)

    def predict_label(self, X):
        return (self.predict(X) >= 0.5).astype(int).ravel()

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        N, d = X.shape
        y = y.reshape(-1, 1)

        self.w = np.zeros((d, 1))
        self.b = 0
        self.losses = []

        for epoch in range(self.epoch):
            y_pred = self.predict(X)

            dw = X.T @ (y_pred - y) / N
            db = np.mean(y_pred - y)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            loss = self.loss_fn(y, self.predict(X))
            self.losses.append(loss)


def main():
    d = load_data()
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["yb_train"], d["yb_test"]

    model = LogisticRegression()
    model.fit(X_train, y_train)

    danh_gia(y_test, model.predict_label(X_test), ["Duoi 50%", "Tu 50%"])

    epochs = np.arange(1, len(model.losses) + 1)
    plt.plot(epochs, model.losses, label="Train")
    plt.title("Logistic Regression - Hockey")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    plt.savefig(results / "bai_1_loss.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
