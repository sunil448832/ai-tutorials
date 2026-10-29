"""K-Means clustering with K-Means++ initialisation (Lloyd's algorithm)."""
import numpy as np


def sq_dist_to_centroids(X, C):
    # (n, k) squared euclidean distances
    return np.sum(X ** 2, axis=1)[:, None] + np.sum(C ** 2, axis=1)[None, :] - 2 * X @ C.T


class KMeans:
    def __init__(self, k=3, max_iter=300, tol=1e-6, n_init=5, seed=0):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.rng = np.random.default_rng(seed)

    def _init_plus_plus(self, X):
        n = X.shape[0]
        centroids = [X[self.rng.integers(n)]]
        for _ in range(1, self.k):
            d2 = np.min(sq_dist_to_centroids(X, np.array(centroids)), axis=1)
            d2 = np.maximum(d2, 0)
            probs = d2 / d2.sum()
            centroids.append(X[self.rng.choice(n, p=probs)])
        return np.array(centroids)

    def _run_once(self, X):
        C = self._init_plus_plus(X)
        for _ in range(self.max_iter):
            labels = np.argmin(sq_dist_to_centroids(X, C), axis=1)
            new_C = np.empty_like(C)
            for j in range(self.k):
                members = X[labels == j]
                # empty cluster -> re-seed with a random point
                new_C[j] = members.mean(axis=0) if len(members) else X[self.rng.integers(len(X))]
            shift = np.max(np.abs(new_C - C))
            C = new_C
            if shift < self.tol:
                break
        labels = np.argmin(sq_dist_to_centroids(X, C), axis=1)
        inertia = np.sum((X - C[labels]) ** 2)
        return C, labels, inertia

    def fit(self, X):
        best = None
        for _ in range(self.n_init):  # keep the restart with the lowest inertia
            result = self._run_once(X)
            if best is None or result[2] < best[2]:
                best = result
        self.centroids, self.labels_, self.inertia_ = best
        return self

    def predict(self, X):
        return np.argmin(sq_dist_to_centroids(X, self.centroids), axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    centers = np.array([[0, 0], [5, 5], [0, 6]])
    X = np.vstack([rng.normal(c, 0.7, (100, 2)) for c in centers])

    km = KMeans(k=3).fit(X)
    print("centroids:\n", km.centroids.round(2))
    print("inertia:", round(km.inertia_, 2))

    # elbow method
    for k in range(1, 7):
        print(f"k={k} inertia={KMeans(k=k).fit(X).inertia_:.1f}")
