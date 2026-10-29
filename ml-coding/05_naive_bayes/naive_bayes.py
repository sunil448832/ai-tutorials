"""Gaussian Naive Bayes and Multinomial Naive Bayes from scratch (log-space)."""
import numpy as np


class GaussianNB:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.log_prior = np.array([np.log(np.mean(y == c)) for c in self.classes])
        self.mean = np.array([X[y == c].mean(axis=0) for c in self.classes])  # (C, d)
        eps = self.var_smoothing * X.var(axis=0).max()
        self.var = np.array([X[y == c].var(axis=0) + eps for c in self.classes])
        return self

    def _joint_log_likelihood(self, X):
        # (n, C): log P(c) + sum_j log N(x_j | mu_cj, var_cj)
        log_norm = -0.5 * np.sum(np.log(2 * np.pi * self.var), axis=1)  # (C,)
        sq = (X[:, None, :] - self.mean[None, :, :]) ** 2 / self.var[None, :, :]  # (n, C, d)
        return self.log_prior + log_norm - 0.5 * np.sum(sq, axis=2)

    def predict_proba(self, X):
        jll = self._joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)  # log-sum-exp trick
        p = np.exp(jll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes[np.argmax(self._joint_log_likelihood(X), axis=1)]


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.log_prior = np.array([np.log(np.mean(y == c)) for c in self.classes])
        counts = np.array([X[y == c].sum(axis=0) for c in self.classes])  # (C, V)
        smoothed = counts + self.alpha
        self.log_lik = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def predict(self, X):
        return self.classes[np.argmax(X @ self.log_lik.T + self.log_prior, axis=1)]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0], 1, (100, 2)), rng.normal([3, 3], 1, (100, 2))])
    y = np.array([0] * 100 + [1] * 100)
    gnb = GaussianNB().fit(X, y)
    print("GaussianNB accuracy:", np.mean(gnb.predict(X) == y))
    print("proba of first 3:\n", gnb.predict_proba(X[:3]).round(3))

    # toy text: vocab = [free, money, win, meeting, project, report]
    X_txt = np.array([
        [3, 2, 1, 0, 0, 0],  # spam
        [2, 3, 2, 0, 0, 0],  # spam
        [0, 0, 0, 2, 3, 1],  # ham
        [0, 1, 0, 3, 1, 2],  # ham
    ])
    y_txt = np.array(["spam", "spam", "ham", "ham"])
    mnb = MultinomialNB().fit(X_txt, y_txt)
    print("MultinomialNB:", mnb.predict(np.array([[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]])))
