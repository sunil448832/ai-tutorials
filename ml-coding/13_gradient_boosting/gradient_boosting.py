"""Gradient Boosting from scratch: regression (MSE) and binary classification (log loss)."""
import numpy as np


class RegressionTree:
    """Small CART regressor (variance reduction), used as the weak learner."""

    def __init__(self, max_depth=3, min_samples_leaf=5):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, r):
        self.tree = self._build(X, r, 0)
        return self

    def _best_split(self, X, r):
        n, d = X.shape
        best = (None, None, np.sum((r - r.mean()) ** 2))  # (feature, threshold, SSE)
        for j in range(d):
            order = np.argsort(X[:, j])
            xs, rs = X[order, j], r[order]
            # prefix sums give the SSE of every split in O(n): SSE = sum(r^2) - (sum r)^2 / n
            cs, cs2 = np.cumsum(rs), np.cumsum(rs ** 2)
            for i in range(self.min_samples_leaf, n - self.min_samples_leaf + 1):
                if xs[i - 1] == xs[i]:
                    continue
                n_l, n_r = i, n - i
                sse_l = cs2[i - 1] - cs[i - 1] ** 2 / n_l
                sse_r = (cs2[-1] - cs2[i - 1]) - (cs[-1] - cs[i - 1]) ** 2 / n_r
                if sse_l + sse_r < best[2]:
                    best = (j, (xs[i - 1] + xs[i]) / 2, sse_l + sse_r)
        return best[0], best[1]

    def _build(self, X, r, depth):
        if depth == self.max_depth or len(r) < 2 * self.min_samples_leaf:
            return r.mean()
        j, t = self._best_split(X, r)
        if j is None:
            return r.mean()
        mask = X[:, j] <= t
        return (j, t, self._build(X[mask], r[mask], depth + 1), self._build(X[~mask], r[~mask], depth + 1))

    def _predict_one(self, x, node):
        while isinstance(node, tuple):
            j, t, left, right = node
            node = left if x[j] <= t else right
        return node

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class GradientBoosting:
    def __init__(self, loss="mse", n_estimators=100, learning_rate=0.1, max_depth=3):
        self.loss = loss
        self.M = n_estimators
        self.lr = learning_rate
        self.max_depth = max_depth

    def _negative_gradient(self, y, F):
        return y - F if self.loss == "mse" else y - sigmoid(F)

    def fit(self, X, y):
        if self.loss == "mse":
            self.F0 = y.mean()
        else:
            p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            self.F0 = np.log(p / (1 - p))  # log-odds
        F = np.full(len(y), self.F0)
        self.trees = []
        for _ in range(self.M):
            r = self._negative_gradient(y, F)
            tree = RegressionTree(max_depth=self.max_depth).fit(X, r)
            F += self.lr * tree.predict(X)
            self.trees.append(tree)
        return self

    def decision_function(self, X):
        return self.F0 + self.lr * sum(t.predict(X) for t in self.trees)

    def predict(self, X):
        F = self.decision_function(X)
        return F if self.loss == "mse" else (sigmoid(F) >= 0.5).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-3, 3, (300, 2))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.1, 300)
    gbr = GradientBoosting(loss="mse", n_estimators=100, learning_rate=0.1).fit(X[:200], y[:200])
    print("GBM regression test MSE:", round(np.mean((gbr.predict(X[200:]) - y[200:]) ** 2), 4),
          "| baseline (predict mean):", round(np.var(y[200:]), 4))

    yc = (X[:, 0] ** 2 + X[:, 1] ** 2 < 4).astype(int)  # circle: non-linear boundary
    gbc = GradientBoosting(loss="log", n_estimators=100, learning_rate=0.2).fit(X[:200], yc[:200])
    print("GBM classification test acc:", np.mean(gbc.predict(X[200:]) == yc[200:]))
