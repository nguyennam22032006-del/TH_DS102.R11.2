import numpy as np

class LinearRegression:
    def __init__(self):
        self._W = None
    def fit (self, X: np.ndarray, y: np.ndarray) -> None:
        '''
            X: (N,D)
            y: (N,)
        '''
        # Add the intercept and solve without inverting X.T @ X.
        X_bias = np.column_stack((np.ones(len(X)), X))
        self._W = np.linalg.lstsq(X_bias, y, rcond=None)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        '''
            X: (N,D)
        '''
        if self._W is None:
            raise ValueError("Call fit before predict.")
        X_bias = np.column_stack((np.ones(len(X)), X))
        y_hat = X_bias @ self._W
        return y_hat
    
    def log_invert_transform(self, y: np.ndarray):
        ori_y = np.exp(y) - 1
        return ori_y

    def evaluate(self, y: np.ndarray, y_hat: np.ndarray):
        # Inputs are already in the original units; do not exponentiate them.
        y = np.asarray(y, dtype=float)
        y_hat = np.asarray(y_hat, dtype=float)
        if y.shape != y_hat.shape:
            raise ValueError("y and y_hat must have the same shape.")

        rmse = ((y-y_hat)**2).mean()**0.5

        return rmse
