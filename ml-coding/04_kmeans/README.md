# 04 · K-Means Clustering

## Definition
K-Means is an **unsupervised** algorithm that splits n points into **k clusters**. Each point belongs to the cluster whose **centroid (mean)** is nearest. It minimises the **within-cluster sum of squares (inertia)**.

It alternates two steps (this is Lloyd's algorithm, a special case of EM):
1. **Assignment:** send each point to its nearest centroid.
2. **Update:** move each centroid to the mean of its assigned points.

## Formulas

| Item | Formula |
|---|---|
| Objective (inertia) | $J = \sum_{i=1}^{n} \lVert x_i - \mu_{c_i}\rVert^2$ |
| Assignment step | $c_i = \arg\min_j \lVert x_i - \mu_j\rVert^2$ |
| Update step | $\mu_j = \frac{1}{\lvert S_j\rvert}\sum_{i \in S_j} x_i$ |
| K-Means++ init | pick the next centroid with probability $P(x) = \frac{D(x)^2}{\sum_x D(x)^2}$, where $D(x)$ is the distance to the nearest chosen centroid |
| Convergence | stop when centroids move less than tol, or assignments stop changing |

**Why it converges:** each step can only **decrease or keep** J. Assignment is optimal given the centroids, and the mean is the optimal centroid given the assignments. J is bounded below and there are finitely many partitions, so it converges. It reaches a **local** minimum, not necessarily the global one.

## Pseudo-algorithm
```
centroids = kmeans_plus_plus_init(X, k)
repeat until converged or max_iter:
    D = squared distances of every point to every centroid    # (n, k)
    labels = argmin over axis 1 of D
    for j in 1..k:
        if cluster j is empty: re-seed it with a random point
        else: new_centroid[j] = mean(X[labels == j])
    if max |new_centroid - centroid| < tol: break
    centroids = new_centroids
return centroids, labels

kmeans_plus_plus_init(X, k):
    c1 = random point
    for j in 2..k:
        D2 = squared distance of each point to its nearest chosen centroid
        pick the next centroid with probability D2 / sum(D2)
```

## Complexity
$O(n \cdot k \cdot d)$ per iteration, and $O(n \cdot k \cdot d \cdot T)$ in total.

## Interview follow-ups
- **Choosing k:** the elbow method (inertia vs k), silhouette score, or business constraints.
- **Why k-means++?** Random init can put two centroids in one true cluster, which gives poor local minima. k-means++ spreads the seeds out and comes with an $O(\log k)$ approximation guarantee. You can also run multiple restarts (`n_init`) and keep the lowest J.
- **Limitations:** it assumes spherical clusters of similar size, is sensitive to outliers (the mean is not robust; K-Medoids is the fix), needs feature scaling, and needs k chosen up front.
- **Alternatives:** DBSCAN (arbitrary shapes, finds noise), GMM (soft assignments, elliptical clusters), Mini-batch K-Means (scales to large data).
