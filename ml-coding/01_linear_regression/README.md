# 01 · Linear Regression

## Definition
Linear regression models a **continuous target** `y` as a linear function of features `x`:

$$\hat{y} = w^\top x + b$$

It finds the weights `w` and bias `b` that minimise the **Mean Squared Error (MSE)** between predictions and true values.

**Assumptions:** linear relationship, independent errors, constant error variance (homoscedasticity), errors roughly normal, and features that are not perfectly collinear.

## Formulas

| Item | Formula |
|---|---|
| Prediction | $\hat{y} = Xw + b$ |
| Loss (MSE) | $L = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i - y_i)^2$ |
| Gradient wrt w | $\frac{\partial L}{\partial w} = \frac{2}{n} X^\top(\hat{y} - y)$ |
| Gradient wrt b | $\frac{\partial L}{\partial b} = \frac{2}{n}\sum(\hat{y}_i - y_i)$ |
| GD update | $w \leftarrow w - \eta \frac{\partial L}{\partial w}$, $b \leftarrow b - \eta \frac{\partial L}{\partial b}$ |
| Closed form (Normal Equation) | $w = (X^\top X)^{-1} X^\top y$ (X has a column of 1s for bias) |
| Ridge (L2) closed form | $w = (X^\top X + \lambda I)^{-1} X^\top y$ |
| Ridge gradient | add $\frac{2\lambda}{n} w$ to $\frac{\partial L}{\partial w}$ |
| R² score | $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ |

**Why the gradient is like that:** $L = \frac{1}{n}\lVert Xw - y\rVert^2$, and differentiating a square gives $2 \cdot (\text{inside}) \cdot (\text{derivative of inside}) = \frac{2}{n}X^\top(Xw - y)$.

## Pseudo-algorithm

### A) Gradient Descent
```
initialise w = zeros(d), b = 0
repeat for epochs:
    y_hat = X @ w + b
    error = y_hat - y
    dw = (2/n) * X.T @ error  (+ (2*lambda/n) * w  if L2)
    db = (2/n) * sum(error)
    w = w - lr * dw
    b = b - lr * db
return w, b
```

### B) Normal Equation
```
X_b = [1, X]                         # add bias column
w   = solve(X_b.T @ X_b, X_b.T @ y)  # don't use explicit inverse in practice
```

## Complexity
| Method | Time | When to use |
|---|---|---|
| Normal equation | $O(nd^2 + d^3)$ | small d (< ~10k features) |
| Batch GD | $O(n d)$ per epoch | large d, or streaming / huge n (use mini-batch) |

## Interview follow-ups
- **Why scale features for GD?** Features with different scales give an elongated loss surface, so GD zig-zags. Standardising makes it converge faster. The closed form doesn't need scaling.
- **Why not invert $X^\top X$?** It can be singular when features are collinear or d > n. Use `np.linalg.solve`, `lstsq` or the pseudo-inverse, or add ridge, which makes it invertible.
- **L1 vs L2:** L1 (Lasso) drives weights to exactly 0, so it does feature selection, but it has no closed form. L2 (Ridge) shrinks weights smoothly and helps with collinearity.
- **MSE is the MLE** under Gaussian noise.
