# 07 · Principal Component Analysis (PCA)

## Definition
PCA is an **unsupervised linear dimensionality-reduction** technique. It finds orthogonal directions (**principal components**) along which the data has **maximum variance**, then projects the data onto the top-k of them.

Equivalently, PCA finds the k-dimensional linear subspace that **minimises reconstruction error**.

## Formulas

| Item | Formula |
|---|---|
| Centre the data | $X_c = X - \bar{x}$ |
| Covariance matrix | $\Sigma = \frac{1}{n-1} X_c^\top X_c$ (shape d × d) |
| Eigen-decomposition | $\Sigma v_i = \lambda_i v_i$, sorted $\lambda_1 \ge \lambda_2 \ge \dots$ |
| Projection | $Z = X_c W_k$, with $W_k = [v_1, \dots, v_k]$ (d × k) |
| Reconstruction | $\hat{X} = Z W_k^\top + \bar{x}$ |
| Explained variance ratio | $\frac{\lambda_i}{\sum_j \lambda_j}$ |
| SVD route | $X_c = U S V^\top$, components = rows of $V^\top$, $\lambda_i = \frac{s_i^2}{n-1}$, $Z = U_k S_k$ |

**Why the eigenvectors?** We want to maximise the projected variance $v^\top \Sigma v$ subject to $\lVert v\rVert = 1$. The Lagrangian gives $\Sigma v = \lambda v$, and the variance along $v$ equals $\lambda$. So the top eigenvector gives the maximum variance.

## Pseudo-algorithm
```
fit(X, k):
    mean = X.mean(axis=0)
    Xc = X - mean
    # Option A: eigen-decomposition
    cov = Xc.T @ Xc / (n - 1)
    eigvals, eigvecs = eigh(cov)                  # symmetric matrix, so use eigh
    order = argsort(eigvals) descending
    components = eigvecs[:, order[:k]].T          # (k, d)
    # Option B (preferred, more stable): U, S, Vt = svd(Xc); components = Vt[:k]

transform(X):          return (X - mean) @ components.T
inverse_transform(Z):  return Z @ components + mean
```

## Complexity
| Route | Time |
|---|---|
| Covariance + eigen-decomposition | $O(n d^2 + d^3)$ |
| Thin SVD | $O(n d \min(n,d))$ |
| Randomized SVD (top-k only) | about $O(n d k)$ |

## Interview follow-ups
- **Standardise first** if features are on different scales, otherwise PCA just picks the largest-scale feature.
- **Choosing k:** keep enough components for 90–95% cumulative explained variance, or use a scree plot.
- **SVD vs eigen:** SVD avoids forming $X^\top X$, which squares the condition number, so it is more numerically stable.
- **Sign ambiguity:** an eigenvector times −1 is still an eigenvector, so signs can differ between libraries.
- **Limits:** linear only (use Kernel PCA, t-SNE or UMAP for non-linear structure), sensitive to outliers, and the components are hard to interpret.
- **Uses:** visualisation, denoising, speeding up downstream models, decorrelating features.
