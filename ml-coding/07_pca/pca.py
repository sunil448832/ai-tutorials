"""PCA from scratch: eigen-decomposition of the covariance matrix, and the SVD route."""
import numpy as np


class PCA:
    def __init__(self, n_components, method="svd"):
        self.k = n_components
        self.method = method

    def fit(self, X):
        n = X.shape[0]
        self.mean = X.mean(axis=0)
        Xc = X - self.mean

        if self.method == "eig":
            cov = Xc.T @ Xc / (n - 1)
            eigvals, eigvecs = np.linalg.eigh(cov)  # ascending for symmetric matrices
            order = np.argsort(eigvals)[::-1]
            eigvals, eigvecs = eigvals[order], eigvecs[:, order]
            self.components = eigvecs[:, : self.k].T  # (k, d)
            all_var = eigvals
        else:
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            self.components = Vt[: self.k]
            all_var = S ** 2 / (n - 1)

        self.explained_variance = all_var[: self.k]
        self.explained_variance_ratio = self.explained_variance / all_var.sum()
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T

    def inverse_transform(self, Z):
        return Z @ self.components + self.mean


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # 3D data that mostly lives on a 2D plane
    latent = rng.normal(size=(300, 2)) * [3.0, 1.0]
    W = rng.normal(size=(2, 3))
    X = latent @ W + rng.normal(scale=0.05, size=(300, 3))

    for method in ("eig", "svd"):
        pca = PCA(n_components=2, method=method).fit(X)
        Z = pca.transform(X)
        recon_err = np.mean((X - pca.inverse_transform(Z)) ** 2)
        print(f"[{method}] explained variance ratio:", pca.explained_variance_ratio.round(4),
              "| reconstruction MSE:", round(recon_err, 6))
