"""CART Decision Tree classifier (Gini / entropy) and a Random Forest built on it."""
import numpy as np


def gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p ** 2)


def entropy(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return -np.sum(p * np.log2(p))


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # set only for leaves

    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2, criterion="gini", max_features=None, seed=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.impurity = gini if criterion == "gini" else entropy
        self.max_features = max_features  # None = all features; int = random subset (for RF)
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        self.root = self._build(X, y, depth=0)
        return self

    def _majority(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    def _best_split(self, X, y):
        n, d = X.shape
        parent = self.impurity(y)
        best_gain, best_j, best_t = 0.0, None, None
        features = np.arange(d)
        if self.max_features is not None:
            features = self.rng.choice(d, self.max_features, replace=False)

        for j in features:
            values = np.unique(X[:, j])
            thresholds = (values[:-1] + values[1:]) / 2  # midpoints between sorted unique values
            for t in thresholds:
                mask = X[:, j] <= t
                n_l = mask.sum()
                child = (n_l * self.impurity(y[mask]) + (n - n_l) * self.impurity(y[~mask])) / n
                gain = parent - child
                if gain > best_gain:
                    best_gain, best_j, best_t = gain, j, t
        return best_j, best_t

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return Node(value=self._majority(y))

        j, t = self._best_split(X, y)
        if j is None:  # no split improves impurity
            return Node(value=self._majority(y))

        mask = X[:, j] <= t
        left = self._build(X[mask], y[mask], depth + 1)
        right = self._build(X[~mask], y[~mask], depth + 1)
        return Node(feature=j, threshold=t, left=left, right=right)

    def _predict_one(self, x):
        node = self.root
        while not node.is_leaf():
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X):
        return np.array([self._predict_one(x) for x in X])


class RandomForest:
    def __init__(self, n_trees=25, max_depth=10, max_features="sqrt", seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        n, d = X.shape
        m = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else self.max_features
        self.trees = []
        for _ in range(self.n_trees):
            idx = self.rng.integers(0, n, n)  # bootstrap sample (with replacement)
            tree = DecisionTree(max_depth=self.max_depth, max_features=m, seed=self.rng.integers(1e9))
            self.trees.append(tree.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        all_preds = np.array([t.predict(X) for t in self.trees])  # (n_trees, n)
        # majority vote per column
        return np.array([np.bincount(col).argmax() for col in all_preds.T])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # non-linear (XOR-like) data: linear models fail here, trees don't
    X = rng.uniform(-1, 1, (400, 4))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    X_tr, y_tr, X_te, y_te = X[:300], y[:300], X[300:], y[300:]

    tree = DecisionTree(max_depth=6).fit(X_tr, y_tr)
    print("DecisionTree test acc:", np.mean(tree.predict(X_te) == y_te))

    rf = RandomForest(n_trees=30, max_depth=8).fit(X_tr, y_tr)
    print("RandomForest test acc:", np.mean(rf.predict(X_te) == y_te))
