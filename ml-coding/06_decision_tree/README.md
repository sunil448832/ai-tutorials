# 06 · Decision Tree (CART) + Random Forest

## Definition
A **decision tree** splits the feature space recursively with simple rules of the form `x_j <= threshold`. At each node it **greedily** picks the split that most reduces **impurity**. Leaves predict the majority class (classification) or the mean value (regression).

A **random forest** is an ensemble of many deep trees. Each tree is trained on a **bootstrap sample** of the rows and considers only a **random subset of features** at each split. Predictions are averaged or voted, which reduces **variance**.

## Formulas

| Item | Formula |
|---|---|
| Gini impurity | $G = 1 - \sum_{c} p_c^2$ |
| Entropy | $H = -\sum_c p_c \log_2 p_c$ |
| Weighted child impurity | $I_{split} = \frac{n_L}{n} I(L) + \frac{n_R}{n} I(R)$ |
| Information gain | $IG = I(\text{parent}) - I_{split}$ |
| Regression impurity (variance / MSE) | $I = \frac{1}{n}\sum (y_i - \bar{y})^2$ |
| RF features per split | classification: $\sqrt{d}$, regression: $d/3$ |
| Variance of an average of B trees with pairwise correlation ρ | $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ |

Gini and entropy are both 0 for a pure node and largest for a uniform mix. For 2 classes, Gini peaks at 0.5 and entropy at 1.0.

The last formula explains **why random forests de-correlate trees with feature subsampling**. Adding more trees only shrinks the second term, so you need a lower ρ to shrink the first.

## Pseudo-algorithm (decision tree)
```
build(X, y, depth):
    if depth == max_depth or n < min_samples_split or node is pure:
        return Leaf(majority_class(y))

    best = None
    for feature j in candidate_features:          # all, or a random subset for RF
        for threshold t in unique midpoints of X[:, j]:
            left, right = y[X[:, j] <= t], y[X[:, j] > t]
            gain = impurity(y) - weighted_impurity(left, right)
            keep (j, t) with the max gain

    if best gain <= 0: return Leaf(majority_class(y))
    return Node(j, t, build(left), build(right))

predict(x): start at the root, go left if x[j] <= t else right, until a leaf
```

## Pseudo-algorithm (random forest)
```
for b in 1..B:
    idx = sample n rows WITH replacement             # bootstrap
    tree_b = build(X[idx], y[idx]) using a random sqrt(d) features at each split
predict(x) = majority vote of tree_b(x) over all b
```

## Complexity
- Tree training: about $O(d \cdot n \log n)$ per level if each feature is sorted once; the naive version is $O(d \cdot n^2)$.
- Prediction: $O(\text{depth})$.
- Random forest: B times the tree cost, and trivially parallel.

## Interview follow-ups
- **Overfitting:** a deep tree memorises the data. Control it with `max_depth`, `min_samples_leaf` or pruning.
- **Bagging vs boosting:** bagging (RF) trains deep, low-bias trees in parallel and **reduces variance**. Boosting (GBM, XGBoost) trains shallow trees **sequentially on residuals** and **reduces bias**.
- **Out-of-bag (OOB) error:** each bootstrap leaves out about 36.8% of rows ($(1-1/n)^n \to 1/e$). Those rows give a free validation set.
- **Feature importance:** total impurity decrease per feature (biased towards high-cardinality features), or permutation importance.
- **Trees don't need feature scaling** and handle non-linearity and interactions naturally.
