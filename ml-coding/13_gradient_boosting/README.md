# 13 · Gradient Boosting (GBM): the idea behind XGBoost and LightGBM

## Definition
Gradient boosting builds an **additive model of weak learners** (usually shallow trees) **sequentially**. Each new tree is fit to the **negative gradient of the loss** (the "pseudo-residuals") of the current ensemble, so every step is gradient descent **in function space**.

- For **MSE**, the negative gradient is simply the **residual** $y - F(x)$.
- For **log loss**, it is $y - p$.

## Formulas

| Item | Formula |
|---|---|
| Model | $F_M(x) = F_0(x) + \eta\sum_{m=1}^{M} h_m(x)$ |
| Init (MSE) | $F_0 = \bar{y}$ |
| Init (log loss) | $F_0 = \log\frac{\bar{y}}{1-\bar{y}}$ (log-odds) |
| Pseudo-residual | $r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F = F_{m-1}}$ |
| MSE ($L = \frac{1}{2}(y-F)^2$) | $r = y - F$ |
| Log loss | $r = y - \sigma(F)$ |
| Update | $F_m(x) = F_{m-1}(x) + \eta\, h_m(x)$, where $h_m$ is fit to $r_{\cdot m}$ |
| Leaf value (log loss, Newton step) | $\gamma = \frac{\sum r_i}{\sum p_i(1-p_i)}$ |
| XGBoost leaf weight | $w^* = -\frac{\sum g_i}{\sum h_i + \lambda}$ (g, h = 1st and 2nd derivatives) |
| XGBoost split gain | $\frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$ |

## Pseudo-algorithm
```
F = init_constant(y)                         # mean, or log-odds
for m in 1..M:
    r = negative_gradient(y, F)              # residuals for MSE
    h_m = fit a regression tree (depth 1-6) to (X, r)
    (optional) recompute leaf values with a Newton step
    F = F + learning_rate * h_m(X)
predict(x) = F_0 + learning_rate * sum_m h_m(x)
         (classification: sigmoid of that)
```

## Complexity
$M$ times the cost of fitting one tree. Trees are trained sequentially, so the ensemble isn't parallel across trees. XGBoost and LightGBM parallelise the **split finding** inside each tree.

## Interview follow-ups
- **Boosting vs bagging:** boosting reduces **bias** with shallow sequential learners. Bagging/RF reduces **variance** with deep parallel learners.
- **Key hyperparameters:** `n_estimators` and `learning_rate` trade off against each other (a smaller η needs more trees), plus `max_depth`, `subsample` (stochastic GB), `colsample`, `min_child_weight`, and λ/α regularisation.
- **What XGBoost adds:** a second-order (Newton) approximation, L1/L2 penalties on leaf weights, sparsity-aware splits (missing values learn a default direction), histogram/approximate splits, and column blocks for parallelism.
- **What LightGBM adds:** leaf-wise growth, histogram binning, GOSS (Gradient-based One-Side Sampling), EFB (Exclusive Feature Bundling).
- **Overfitting:** use early stopping on a validation set.
