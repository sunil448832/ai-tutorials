# 11 · Gradient Descent Optimizers (SGD, Momentum, RMSProp, Adam)

## Definition
An optimizer decides **how to update the parameters θ** using the gradient $g_t = \nabla_\theta L(\theta_t)$. They differ in:
- how much data each step uses (batch, mini-batch, stochastic), and
- how they use **past gradients** to smooth the direction (momentum) or adapt the step size per parameter (RMSProp, Adam).

## Formulas

| Optimizer | Update rule |
|---|---|
| (Batch / mini-batch / stochastic) GD | $\theta \leftarrow \theta - \eta\, g_t$ |
| Momentum | $v_t = \beta v_{t-1} + g_t$; $\theta \leftarrow \theta - \eta v_t$ |
| Nesterov | gradient evaluated at the look-ahead point $\theta - \eta\beta v_{t-1}$ |
| AdaGrad | $G_t = G_{t-1} + g_t^2$; $\theta \leftarrow \theta - \frac{\eta}{\sqrt{G_t}+\epsilon} g_t$ |
| RMSProp | $s_t = \rho s_{t-1} + (1-\rho)g_t^2$; $\theta \leftarrow \theta - \frac{\eta}{\sqrt{s_t}+\epsilon} g_t$ |
| **Adam** | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$ (1st moment) |
| | $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$ (2nd moment) |
| | $\hat{m}_t = \frac{m_t}{1-\beta_1^t}$, $\hat{v}_t = \frac{v_t}{1-\beta_2^t}$ (bias correction) |
| | $\theta \leftarrow \theta - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$ |
| AdamW | Adam plus decoupled weight decay: $\theta \leftarrow \theta - \eta\lambda\theta$ |

Adam's default hyperparameters are $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 10^{-3}$.

**Why bias correction?** m and v start at 0, so early estimates are biased towards 0. For example, $m_1 = 0.1\,g_1$. Dividing by $1-\beta^t$ fixes this.

## Pseudo-algorithm (Adam)
```
m = 0, v = 0, t = 0
repeat:
    t += 1
    g = grad(theta)
    m = b1*m + (1-b1)*g
    v = b2*v + (1-b2)*g*g
    m_hat = m / (1 - b1**t)
    v_hat = v / (1 - b2**t)
    theta -= lr * m_hat / (sqrt(v_hat) + eps)
```

## Comparison
| | Pros | Cons |
|---|---|---|
| Batch GD | stable, exact gradient | slow on large n, needs the full data in memory |
| SGD | cheap steps, noise helps escape saddle points | noisy, needs LR decay |
| Mini-batch (32–512) | GPU-efficient, the standard choice | one more hyperparameter |
| Momentum | damps oscillation, speeds up along consistent directions | |
| Adam | per-parameter LR, little tuning needed | can generalise slightly worse than SGD+momentum; use AdamW for weight decay |

## Interview follow-ups
- **Learning rate too high:** diverges or oscillates. **Too low:** slow, or stuck on a plateau.
- **LR schedules:** step decay, cosine annealing, warm-up (critical for Transformers).
- **Why is L2 in Adam not the same as weight decay?** The L2 gradient gets divided by $\sqrt{\hat{v}}$, so weights with large gradients are decayed less. AdamW decouples the decay from that scaling.
- **Saddle points** are more common than local minima in high dimensions. Momentum and noise help escape them.
