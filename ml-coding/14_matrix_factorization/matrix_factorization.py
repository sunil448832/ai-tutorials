"""Matrix factorization recommender (biased MF) trained with SGD."""
import numpy as np


class MatrixFactorization:
    def __init__(self, n_users, n_items, k=10, lr=0.01, reg=0.05, epochs=50, seed=0):
        self.rng = np.random.default_rng(seed)
        self.P = self.rng.normal(0, 0.1, (n_users, k))
        self.Q = self.rng.normal(0, 0.1, (n_items, k))
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.lr, self.reg, self.epochs = lr, reg, epochs

    def fit(self, ratings):
        """ratings: array of (user, item, rating) rows."""
        users = ratings[:, 0].astype(int)
        items = ratings[:, 1].astype(int)
        r = ratings[:, 2].astype(float)
        self.mu = r.mean()
        self.history = []
        for _ in range(self.epochs):
            for idx in self.rng.permutation(len(r)):
                u, i = users[idx], items[idx]
                e = r[idx] - self._predict_one(u, i)
                self.bu[u] += self.lr * (e - self.reg * self.bu[u])
                self.bi[i] += self.lr * (e - self.reg * self.bi[i])
                pu = self.P[u].copy()  # use the old p_u when updating q_i
                self.P[u] += self.lr * (e * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (e * pu - self.reg * self.Q[i])
            self.history.append(self.rmse(ratings))
        return self

    def _predict_one(self, u, i):
        return self.mu + self.bu[u] + self.bi[i] + self.P[u] @ self.Q[i]

    def predict(self, users, items):
        return self.mu + self.bu[users] + self.bi[items] + np.sum(self.P[users] * self.Q[items], axis=1)

    def rmse(self, ratings):
        pred = self.predict(ratings[:, 0].astype(int), ratings[:, 1].astype(int))
        return np.sqrt(np.mean((ratings[:, 2] - pred) ** 2))

    def recommend(self, u, seen_items, n=5):
        scores = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]
        scores[list(seen_items)] = -np.inf
        return np.argsort(-scores)[:n]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    n_users, n_items, true_k = 100, 80, 3
    true_P = rng.normal(size=(n_users, true_k))
    true_Q = rng.normal(size=(n_items, true_k))
    full = np.clip(3 + true_P @ true_Q.T + rng.normal(0, 0.3, (n_users, n_items)), 1, 5)

    # observe only 20% of the matrix
    mask = rng.random((n_users, n_items)) < 0.2
    u_idx, i_idx = np.nonzero(mask)
    data = np.c_[u_idx, i_idx, full[u_idx, i_idx]]
    data = data[rng.permutation(len(data))]
    split = int(0.8 * len(data))
    train, test = data[:split], data[split:]

    mf = MatrixFactorization(n_users, n_items, k=5, lr=0.02, reg=0.05, epochs=60).fit(train)
    baseline = np.sqrt(np.mean((test[:, 2] - train[:, 2].mean()) ** 2))
    print("train RMSE:", round(mf.history[-1], 4))
    print("test  RMSE:", round(mf.rmse(test), 4), "| global-mean baseline:", round(baseline, 4))
    seen = set(train[train[:, 0] == 0, 1].astype(int))
    print("top-5 recommendations for user 0:", mf.recommend(0, seen))
