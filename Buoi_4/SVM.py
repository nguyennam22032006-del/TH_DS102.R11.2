import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

class SVM:
    def __init__(self, C: float = 1.0, epochs: int = 100, learning_rates: float = 0.01):
        self.W = None
        self.b = None

        self.C = C
        self.epochs = epochs
        self.learning_rates = learning_rates

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, d = X.shape
        if N == 0:
            raise ValueError("Training data is empty")
        self.W = np.zeros(d, dtype=np.float32)
        self.b = 0
        # Scale image pixels one row at a time to keep the dataset in uint8.
        self.input_scale = np.float32(4.0 / (255 * np.sqrt(d)) if X.dtype == np.uint8 else 1.0)
        rng = np.random.default_rng(42)
        for epoch in range(self.epochs):
            lr = self.learning_rates / np.sqrt(epoch + 1)
            for i in rng.permutation(N):
                x_i = X[i].astype(np.float32) * self.input_scale
                a_i = y[i]
                y_i = x_i @ self.W + self.b
                self.W *= 1.0 - lr
                if a_i * y_i < 1:
                    self.W += (lr * self.C * a_i) * x_i
                    self.b += lr * self.C * a_i

    def evaluate(self, X: np.ndarray, y_true: np.ndarray, positive_label: int = 1):
        y_predict = self.predict(X)

        P = precision_score(y_true, y_predict, pos_label=positive_label, zero_division=0)
        R = recall_score(y_true, y_predict, pos_label=positive_label, zero_division=0)
        F = f1_score(y_true, y_predict, pos_label=positive_label, zero_division=0)

        return {
            "precision": P,
            "recall": R,
            "f1": F,
        }

    def loss_fn(self, y_true: np.ndarray, y_predict: np.ndarray):
        return 0.5 * (self.W.T @ self.W) + self.C * np.maximum(0, 1 - y_true * y_predict).sum()

    def predict(self, X: np.ndarray):
        '''
        X: (N, d)
        '''
        weights = self.W * self.input_scale
        if X.ndim == 1:
            return np.where(X @ weights + self.b >= 0, 1, -1)
        y = np.empty(len(X), dtype=np.float32)
        for start in range(0, len(X), 32):
            stop = start + 32
            y[start:stop] = X[start:stop] @ weights + self.b
        return np.where(y >= 0, 1, -1)
