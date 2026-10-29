# 02 · Logistic Regression

## Definition
Logistic regression is a **binary classifier**. It models the probability that `y = 1` by passing a linear score through the **sigmoid** function:

$$P(y=1 \mid x) = \sigma(w^\top x + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

The decision boundary $w^\top x + b = 0$ is **linear**. Despite the name, it is a classification algorithm.

## Formulas

| Item | Formula |
|---|---|
| Linear score (logit) | $z = Xw + b$ |
| Sigmoid | $p = \sigma(z) = \frac{1}{1+e^{-z}}$ |
| Log-odds view | $\log\frac{p}{1-p} = w^\top x + b$ |
| Loss: Binary Cross-Entropy | $L = -\frac{1}{n}\sum_i \big[y_i \log p_i + (1-y_i)\log(1-p_i)\big]$ |
| Gradient wrt w | $\frac{\partial L}{\partial w} = \frac{1}{n} X^\top (p - y)$ |
| Gradient wrt b | $\frac{\partial L}{\partial b} = \frac{1}{n}\sum (p_i - y_i)$ |
| Sigmoid derivative | $\sigma'(z) = \sigma(z)(1-\sigma(z))$ |
| L2 regularised gradient | add $\frac{\lambda}{n} w$ |

**Key derivation (asked very often):**
$\frac{\partial L}{\partial z} = p - y$. Chain the BCE derivative $-\frac{y}{p} + \frac{1-y}{1-p}$ with $\sigma'(z) = p(1-p)$ and it simplifies to $p - y$. This is why the gradient looks identical to linear regression's.

**Why not MSE?** MSE combined with the sigmoid is **non-convex** in w and gives tiny gradients when the model is confidently wrong. BCE is convex and is the MLE of a Bernoulli model.

## Pseudo-algorithm
```
initialise w = zeros(d), b = 0
repeat for epochs:
    z = X @ w + b
    p = sigmoid(z)                 # numerically stable version
    dw = (1/n) * X.T @ (p - y) + (lambda/n) * w
    db = (1/n) * sum(p - y)
    w = w - lr * dw
    b = b - lr * db

predict_proba(x) = sigmoid(x @ w + b)
predict(x)       = 1 if predict_proba(x) >= threshold else 0
```

## Numerical stability
- `exp(-z)` overflows for large negative z. Use `np.where(z >= 0, 1/(1+exp(-z)), exp(z)/(1+exp(z)))`, or clip z.
- Clip p to `[eps, 1-eps]` before taking `log` in the loss.

## Complexity
Training is $O(n d)$ per epoch, and prediction is $O(d)$ per sample.

## Interview follow-ups
- **Threshold tuning:** 0.5 is not always right. Pick the threshold from the PR curve or ROC curve, or from the business cost of each error type.
- **Class imbalance:** use class weights in the loss, resampling, or a tuned threshold, and evaluate with PR-AUC.
- **Interpretation:** $e^{w_j}$ is the **odds ratio**. A one-unit increase in $x_j$ multiplies the odds by $e^{w_j}$.
- **Multiclass:** one-vs-rest, or softmax regression (see [09_softmax_regression](../09_softmax_regression/)).
- **Perfectly separable data:** without regularisation the weights grow towards infinity, so add L2.
