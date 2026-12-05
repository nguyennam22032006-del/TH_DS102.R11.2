import numpy as np

from kmean import KMeans


covariance_1 = np.eye(2)
covariance_2 = np.diag([10, 1])
X_1 = np.random.multivariate_normal((2, 2), covariance_1, size=200)
X_2 = np.random.multivariate_normal((8, 3), covariance_1, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance_2, size=200)
X = np.concatenate((X_1, X_2, X_3), axis=0)

model = KMeans(K=3)
model.fit(X)

print("Centroids:\n", model.centroids)
