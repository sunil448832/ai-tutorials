"""Linear Regression from scratch: gradient descent and normal equation, with optional L2 (ridge)."""
import numpy as np


class LinearRegressionGD:
    def __init__(self, lr=0.01, epochs=1000, l2=0.0):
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
            y_hat = X @ self.w + self.b
            error = y_hat - y
            # MSE + L2 penalty (bias is not regularised)
            loss = np.mean(error ** 2) + (self.l2 / n) * np.sum(self.w ** 2)
            self.losses.append(loss)

            dw = (2 / n) * (X.T @ error) + (2 * self.l2 / n) * self.w
            db = (2 / n) * np.sum(error)
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    def predict(self, X):
        return X @ self.w + self.b


class LinearRegressionClosedForm:
    def __init__(self, l2=0.0):
        self.l2 = l2
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n, d = X.shape
        X_b = np.hstack([np.ones((n, 1)), X])  # bias column
        reg = self.l2 * np.eye(d + 1)
        reg[0, 0] = 0  # don't regularise the bias
        theta = np.linalg.solve(X_b.T @ X_b + reg, X_b.T @ y)
        self.b, self.w = theta[0], theta[1:]
        return self

    def predict(self, X):
        return X @ self.w + self.b


def r2_score(y, y_hat):
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    true_w, true_b = np.array([2.0, -3.0, 0.5]), 4.0
    y = X @ true_w + true_b + rng.normal(scale=0.1, size=200)

    gd = LinearRegressionGD(lr=0.1, epochs=500).fit(X, y)
    cf = LinearRegressionClosedForm().fit(X, y)

    print("true    w:", true_w, "b:", true_b)
    print("GD      w:", gd.w.round(3), "b:", round(gd.b, 3), "R2:", round(r2_score(y, gd.predict(X)), 4))
    print("Closed  w:", cf.w.round(3), "b:", round(cf.b, 3), "R2:", round(r2_score(y, cf.predict(X)), 4))
