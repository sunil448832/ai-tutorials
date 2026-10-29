# 03 · K-Nearest Neighbours (KNN)

## Definition
KNN is a **non-parametric, lazy (instance-based)** algorithm. It doesn't learn parameters; it just stores the training data. To predict for a new point it:
1. finds the **k training points closest** to it under a distance metric, then
2. **Classification:** takes a majority vote of their labels.
   **Regression:** averages their target values.

## Formulas

| Item | Formula |
|---|---|
| Euclidean distance | $d(x, z) = \sqrt{\sum_j (x_j - z_j)^2}$ |
| Manhattan distance | $d(x, z) = \sum_j \lvert x_j - z_j\rvert$ |
| Cosine distance | $1 - \frac{x \cdot z}{\lVert x\rVert \lVert z\rVert}$ |
| Vectorised squared Euclidean | $\lVert x - z\rVert^2 = \lVert x\rVert^2 + \lVert z\rVert^2 - 2\,x\cdot z$ |
| Classification | $\hat{y} = \arg\max_c \sum_{i \in N_k(x)} \mathbb{1}[y_i = c]$ |
| Regression | $\hat{y} = \frac{1}{k}\sum_{i \in N_k(x)} y_i$ |
| Distance-weighted vote | weight each neighbour by $w_i = \frac{1}{d(x, x_i) + \epsilon}$ |

The vectorised identity is the main thing interviewers look for. It computes **all pairwise distances with one matrix multiply**, with no Python loops.

## Pseudo-algorithm
```
fit(X_train, y_train):
    store X_train, y_train

predict(X_test):
    D = pairwise_distances(X_test, X_train)        # shape (m, n)
    for each test row i:
        idx = indices of k smallest values in D[i]  # argpartition, O(n)
        labels = y_train[idx]
        pred[i] = most common label in labels       # or mean for regression
    return pred
```

## Complexity
| Phase | Time | Memory |
|---|---|---|
| fit | $O(1)$ | $O(nd)$ |
| predict (brute force) | $O(m \cdot n \cdot d)$ | $O(m n)$ for the distance matrix |

Use `np.argpartition` (average $O(n)$) instead of a full sort ($O(n \log n)$) to get the top-k.

## Interview follow-ups
- **Choosing k:** a small k gives low bias and high variance (noisy). A large k gives a smoother but more biased result. Pick k with cross-validation, and use an odd k for binary problems to avoid ties.
- **Feature scaling is mandatory**, otherwise large-scale features dominate the distance.
- **Curse of dimensionality:** in high dimensions, distances become nearly equal, so KNN degrades. Reduce dimensions with PCA first.
- **Speed-ups:** KD-tree or Ball-tree for low dimensions, and approximate nearest-neighbour search (FAISS, HNSW, ScaNN) at scale. This is exactly how embedding-based **recommendation and retrieval** works.
