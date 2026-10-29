"""Softmax (multinomial logistic) regression with stable softmax and a gradient check."""
import numpy as np


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)  # stability
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def cross_entropy(P, y, eps=1e-12):
    return -np.mean(np.log(P[np.arange(len(y)), y] + eps))


def one_hot(y, K):
    Y = np.zeros((len(y), K))
    Y[np.arange(len(y)), y] = 1
    return Y


class SoftmaxRegression:
    def __init__(self, lr=0.1, epochs=500, l2=0.0, seed=0):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.rng = np.random.default_rng(seed)

    def loss_and_grads(self, X, y, W, b):
        n = X.shape[0]
        P = softmax(X @ W + b)
        loss = cross_entropy(P, y) + 0.5 * self.l2 * np.sum(W ** 2)
        dZ = (P - one_hot(y, W.shape[1])) / n
        dW = X.T @ dZ + self.l2 * W
        db = dZ.sum(axis=0)
        return loss, dW, db

    def fit(self, X, y):
        d, K = X.shape[1], int(y.max()) + 1
        self.W = self.rng.normal(scale=0.01, size=(d, K))
        self.b = np.zeros(K)
        self.losses = []
        for _ in range(self.epochs):
            loss, dW, db = self.loss_and_grads(X, y, self.W, self.b)
            self.losses.append(loss)
            self.W -= self.lr * dW
            self.b -= self.lr * db
        return self

    def predict_proba(self, X):
        return softmax(X @ self.W + self.b)

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, axis=1)


def gradient_check(model, X, y, h=1e-5):
    W = model.W.copy()
    _, dW, _ = model.loss_and_grads(X, y, W, model.b)
    num = np.zeros_like(W)
    for idx in np.ndindex(W.shape):
        W[idx] += h
        lp = model.loss_and_grads(X, y, W, model.b)[0]
        W[idx] -= 2 * h
        lm = model.loss_and_grads(X, y, W, model.b)[0]
        W[idx] += h
        num[idx] = (lp - lm) / (2 * h)
    return np.max(np.abs(num - dW)) / (np.max(np.abs(num) + np.abs(dW)) + 1e-12)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [4, 0], [2, 4]])
    X = np.vstack([rng.normal(c, 0.8, (100, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 100)

    model = SoftmaxRegression(lr=0.5, epochs=500, l2=1e-3).fit(X, y)
    print("final loss:", round(model.losses[-1], 4), "| accuracy:", np.mean(model.predict(X) == y))
    print("relative gradient error (should be < 1e-6):", gradient_check(model, X[:20], y[:20]))
    print("softmax stable for huge logits:", softmax(np.array([[1000.0, 1001.0, 1002.0]])).round(4))
