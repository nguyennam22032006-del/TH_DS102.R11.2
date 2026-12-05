import numpy as np
class KMeans:

    def __init__(self, K: int) -> None:
        self.K = K

    def init_centroids(self, X: np.ndarray):
        N = X.shape[0]
        return X[np.random.choice(N, self.K)]

    def assign_labels(self, X: np.ndarray, centroids: np.ndarray):
        differences = X[:, np.newaxis, :] - centroids
        squared_distances = np.sum(differences ** 2, axis=2)
        return np.argmin(squared_distances, axis=1)




    def has_converged(self, new_centroids: np.ndarray, old_centroids: np.ndarray) -> bool:
        return np.array_equal(new_centroids, old_centroids)

    def update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        centroids = np.zeros((self.K, d))
        for k in range(self.K):
            Xk = X[labels == k, :]
            centroids[k] = np.mean(Xk, axis=0) if len(Xk) else self.centroids[k]
        return centroids

    def fit(self, X: np.ndarray) -> tuple:
        self.centroids = self.init_centroids(X)
        while True:
            labels = self.assign_labels(X, self.centroids)
            new_centroids = self.update_centroids(X, labels)
            if self.has_converged(new_centroids, self.centroids):
                break
            self.centroids = new_centroids
