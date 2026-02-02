import numpy as np

class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict_one(self, x):
        dists = np.linalg.norm(self.X_train - x, axis=1)
        idxs = np.argpartition(dists, self.k)[:self.k]
        return np.bincount(self.y_train[idxs]).argmax()

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])
