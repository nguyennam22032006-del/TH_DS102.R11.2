import numpy as np

from kmean import KMeans


covariance = np.eye(2)
X_1 = np.random.multivariate_normal((2, 2), covariance, size=1200)
X_2 = np.random.multivariate_normal((8, 3), covariance, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance, size=1000)
X = np.concatenate((X_1, X_2, X_3), axis=0)

model = KMeans(K=3)
model.fit(X)

print("Centroids:\n", model.centroids)
