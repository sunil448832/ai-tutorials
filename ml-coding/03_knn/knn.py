"""K-Nearest Neighbours (classifier + regressor) with fully vectorised distances."""
import numpy as np


def pairwise_sq_euclidean(A, B):
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b  -> shape (len(A), len(B))
    a_sq = np.sum(A ** 2, axis=1)[:, None]
    b_sq = np.sum(B ** 2, axis=1)[None, :]
    d = a_sq + b_sq - 2 * A @ B.T
    return np.maximum(d, 0)  # clip tiny negatives from floating point error


class KNN:
    def __init__(self, k=5, task="classification", weighted=False):
        self.k = k
        self.task = task
        self.weighted = weighted

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        return self

    def _neighbours(self, X):
        D = pairwise_sq_euclidean(X, self.X_train)
        # k smallest per row, unordered -> O(n) instead of a full sort
        idx = np.argpartition(D, self.k - 1, axis=1)[:, : self.k]
        dist = np.sqrt(np.take_along_axis(D, idx, axis=1))
        return idx, dist

    def predict(self, X):
        idx, dist = self._neighbours(X)
        labels = self.y_train[idx]  # (m, k)
        weights = 1 / (dist + 1e-9) if self.weighted else np.ones_like(dist)

        if self.task == "regression":
            return np.sum(labels * weights, axis=1) / np.sum(weights, axis=1)

        classes = np.unique(self.y_train)
        # votes[i, c] = total weight of neighbours of i with label c
        votes = np.stack([np.sum(weights * (labels == c), axis=1) for c in classes], axis=1)
        return classes[np.argmax(votes, axis=1)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-2, 1, (100, 2)), rng.normal(2, 1, (100, 2))])
    y = np.array([0] * 100 + [1] * 100)
    perm = rng.permutation(200)
    X, y = X[perm], y[perm]
    X_tr, y_tr, X_te, y_te = X[:150], y[:150], X[150:], y[150:]

    clf = KNN(k=5).fit(X_tr, y_tr)
    print("classification accuracy:", np.mean(clf.predict(X_te) == y_te))

    Xr = rng.uniform(-3, 3, (200, 1))
    yr = np.sin(Xr[:, 0]) + rng.normal(scale=0.1, size=200)
    reg = KNN(k=7, task="regression", weighted=True).fit(Xr[:150], yr[:150])
    mse = np.mean((reg.predict(Xr[150:]) - yr[150:]) ** 2)
    print("regression MSE:", round(mse, 4))
