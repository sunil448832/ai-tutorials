"""Binary Logistic Regression from scratch with batch gradient descent and L2."""
import numpy as np


def sigmoid(z):
    # stable: avoids overflow of exp(-z) for large negative z
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out


def binary_cross_entropy(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=1000, l2=0.0):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = None
        self.b = 0.0
        self.losses = []

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for _ in range(self.epochs):
            p = sigmoid(X @ self.w + self.b)
            self.losses.append(binary_cross_entropy(y, p))

            dz = p - y  # dL/dz for BCE + sigmoid
            dw = (X.T @ dz) / n + (self.l2 / n) * self.w
            db = np.mean(dz)
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X0 = rng.normal(loc=-1.5, size=(100, 2))
    X1 = rng.normal(loc=1.5, size=(100, 2))
    X = np.vstack([X0, X1])
    y = np.array([0] * 100 + [1] * 100)

    model = LogisticRegression(lr=0.1, epochs=1000).fit(X, y)
    acc = np.mean(model.predict(X) == y)
    print("w:", model.w.round(3), "b:", round(model.b, 3))
    print("final loss:", round(model.losses[-1], 4), "accuracy:", acc)
