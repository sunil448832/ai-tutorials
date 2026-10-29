# 09 · Softmax Regression (Multinomial Logistic Regression)

## Definition
Softmax regression extends logistic regression to **K > 2 classes**. It computes one linear score (logit) per class and turns the scores into a probability distribution with the **softmax** function. It is also exactly the **last layer of almost every neural-network classifier**.

## Formulas

| Item | Formula |
|---|---|
| Logits | $Z = XW + b$, with $W \in \mathbb{R}^{d \times K}$ |
| Softmax | $p_{ik} = \frac{e^{z_{ik}}}{\sum_{j=1}^K e^{z_{ij}}}$ |
| Stable softmax | $\text{softmax}(z) = \text{softmax}(z - \max(z))$ |
| One-hot labels | $Y_{ik} = 1$ if $y_i = k$, otherwise 0 |
| Cross-entropy loss | $L = -\frac{1}{n}\sum_i \sum_k Y_{ik}\log p_{ik} = -\frac{1}{n}\sum_i \log p_{i,y_i}$ |
| Gradient wrt logits | $\frac{\partial L}{\partial Z} = \frac{1}{n}(P - Y)$ |
| Gradient wrt W | $\frac{\partial L}{\partial W} = \frac{1}{n} X^\top (P - Y)$ |
| Gradient wrt b | $\frac{1}{n}\sum_i (P_i - Y_i)$ |
| Log-sum-exp | $\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}$, with $m = \max_j z_j$ |

**Softmax Jacobian:** $\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)$. Combined with cross-entropy, it collapses to the simple $P - Y$.

**Why subtract the max?** $e^{1000}$ overflows to inf. Shifting every logit by the same constant doesn't change softmax, and it keeps the largest exponent at $e^0 = 1$.

**K = 2:** softmax reduces to the sigmoid, because $\frac{e^{z_1}}{e^{z_0}+e^{z_1}} = \sigma(z_1 - z_0)$.

## Pseudo-algorithm
```
W = small random (d, K), b = zeros(K)
Y = one_hot(y, K)
repeat for epochs (or over mini-batches):
    Z = X @ W + b
    P = softmax(Z)                  # row-wise, max-subtracted
    loss = -mean(log(P[range(n), y]))
    dZ = (P - Y) / n
    dW = X.T @ dZ + lambda * W
    db = sum(dZ, axis=0)
    W -= lr * dW;  b -= lr * db
predict(X) = argmax(X @ W + b, axis=1)
```

## Complexity
$O(n d K)$ per epoch.

## Interview follow-ups
- **Softmax vs one-vs-rest sigmoids:** use softmax when classes are **mutually exclusive**. Use independent sigmoids for **multi-label** problems, where an item can be both "red" and "dress".
- **Temperature:** $\text{softmax}(z/T)$. T > 1 flattens the distribution (knowledge distillation, sampling diversity), and T < 1 sharpens it.
- **Label smoothing:** replace one-hot Y with $(1-\epsilon)Y + \epsilon/K$. This reduces overconfidence.
- **Gradient check:** compare the analytic gradient with the finite difference $\frac{L(w+h) - L(w-h)}{2h}$. The code below does this.
