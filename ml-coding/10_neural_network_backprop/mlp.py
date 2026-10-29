"""2-layer MLP (ReLU hidden, softmax output) trained with mini-batch SGD and manual backprop."""
import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, d_in, d_hidden, n_classes, lr=0.1, l2=0.0, seed=0):
        rng = np.random.default_rng(seed)
        # He initialisation for ReLU layers
        self.W1 = rng.normal(0, np.sqrt(2 / d_in), (d_in, d_hidden))
        self.b1 = np.zeros(d_hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / d_hidden), (d_hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.lr = lr
        self.l2 = l2
        self.rng = rng

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = relu(Z1)
        Z2 = A1 @ self.W2 + self.b2
        P = softmax(Z2)
        return Z1, A1, P

    def backward(self, X, y, Z1, A1, P):
        n = X.shape[0]
        Y = np.zeros_like(P)
        Y[np.arange(n), y] = 1

        dZ2 = (P - Y) / n
        dW2 = A1.T @ dZ2 + self.l2 * self.W2
        db2 = dZ2.sum(axis=0)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (Z1 > 0)  # ReLU derivative
        dW1 = X.T @ dZ1 + self.l2 * self.W1
        db1 = dZ1.sum(axis=0)
        return dW1, db1, dW2, db2

    def fit(self, X, y, epochs=200, batch_size=32):
        n = X.shape[0]
        self.losses = []
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                Xb, yb = X[idx], y[idx]
                Z1, A1, P = self.forward(Xb)
                dW1, db1, dW2, db2 = self.backward(Xb, yb, Z1, A1, P)
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1
                self.W2 -= self.lr * dW2
                self.b2 -= self.lr * db2
            P = self.forward(X)[2]
            self.losses.append(-np.mean(np.log(P[np.arange(n), y] + 1e-12)))
        return self

    def predict(self, X):
        return np.argmax(self.forward(X)[2], axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # two concentric circles: not linearly separable
    n = 400
    r = np.r_[rng.uniform(0, 1, n // 2), rng.uniform(1.5, 2.5, n // 2)]
    theta = rng.uniform(0, 2 * np.pi, n)
    X = np.c_[r * np.cos(theta), r * np.sin(theta)]
    y = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]

    mlp = MLP(d_in=2, d_hidden=16, n_classes=2, lr=0.1).fit(X, y, epochs=200)
    print("loss first/last epoch:", round(mlp.losses[0], 4), round(mlp.losses[-1], 4))
    print("train accuracy:", np.mean(mlp.predict(X) == y))
