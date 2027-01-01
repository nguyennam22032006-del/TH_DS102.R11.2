import numpy as np
from skimage.io import imread
from skimage.transform import resize
import cv2 as cv
from matplotlib import pyplot as plt
import os
from pathlib import Path

class PCA:

    def __init__(self, d: int = 1):
        self.d = d

    def fit(self, X: np.ndarray):
        '''
            X (N, D)
        '''
        self.mean = X.mean(axis=0)
        X = X - self.mean
        X = X.astype(np.float32)
        
        N, _ = X.shape
        cov = (X.T @ X) / (N - 1)

        evalues, evectors = np.linalg.eigh(cov)

        epairs = list(zip(evalues, evectors.T))
        epairs.sort(key=lambda pair: pair[0], reverse=True)

        evalues = [value for (value, _) in epairs]
        evectors = [vector for (_, vector) in epairs]

        evectors = evectors[:self.d]

        self.U = np.array(evectors)

    def transform(self, X: np.ndarray):
        X_transformed = (X - self.mean) @ self.U.T

        return X_transformed

