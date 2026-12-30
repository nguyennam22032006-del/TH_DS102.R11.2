from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from data_preprocessing import load_data
from evaluation import danh_gia


class SoftmaxRegression:
    def __init__(self, epoch=2000, lr=0.05):
        self.epoch = epoch
        self.lr = lr

    def softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def loss_fn(self, y, p):
        return -(y * np.log(np.clip(p, 1e-15, 1.0))).sum(axis=1).mean()

    def predict(self, X):
        return self.softmax(X @ self.w + self.b)

    def predict_label(self, X):
        return self.predict(X).argmax(axis=1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        K = y.shape[1]

        self.w = np.zeros((d, K))
        self.b = np.zeros(K)
        self.losses = []

        for epoch in range(self.epoch):
            y_pred = self.predict(X)

            dw = X.T @ (y_pred - y) / N
            db = np.mean(y_pred - y, axis=0)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            loss = self.loss_fn(y, self.predict(X))
            self.losses.append(loss)
        
      
def main():
    d = load_data()
    X_train, X_test = d["X_train"], d["X_test"]
    y_train, y_test = d["ym_train"], d["ym_test"]

    K = 3
    Y_train = np.eye(K)[y_train]

    model = SoftmaxRegression()
    model.fit(X_train, Y_train)

    danh_gia(y_test, model.predict_label(X_test), ["Thap", "Trung binh", "Cao"])

    epochs = np.arange(1, len(model.losses) + 1)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, model.losses, label="Train")
    plt.title("Softmax Regression - Hockey")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    results = Path(__file__).resolve().parent / "results"
    results.mkdir(exist_ok=True)
    plt.savefig(results / "bai_2_loss.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
