# 2. Linear Regression: Basis Functions, Least Squares, SGD, Overfitting, Regularisation

> Source: Lectures 3.1 – 3.5 (Bishop 1.1, 3.1). One model, three ways to fit it (ML, MAP, Bayesian). This chapter does ML and MAP; chapter 3 does Bayesian.

---

## 2.1 The model: linear in the *parameters*, not in $x$

Regression data: $\mathcal D=\{(x_n,t_n)\}_{n=1}^N$, $x_n\in\mathbb R^D$, $t_n\in\mathbb R$.

Simplest model: $y(x,w)=w_0+w_1x_1+\dots+w_Dx_D$. A plane. Too rigid.

**Linear basis function model:** choose $M-1$ fixed features $\phi_j:\mathbb R^D\to\mathbb R$ and set $\phi_0(x)=1$ (absorbs the bias $w_0$):
$$y(x,w)=\sum_{j=0}^{M-1}w_j\phi_j(x)=w^T\phi(x),\qquad w,\phi(x)\in\mathbb R^M$$

"Linear model" means **linear in $w$**. $y$ can be arbitrarily non-linear in $x$ through $\phi$.

| Basis | $\phi_j(x)$ | Character |
|---|---|---|
| Identity | $x_j$ | plain linear regression |
| Polynomial ($x\in\mathbb R$) | $x^j$ | global: changing one $w_j$ changes the whole curve |
| Gaussian | $\exp\!\big(-\frac{(x-\mu_j)^2}{2s^2}\big)$ (or $\exp(-\frac12(x-\mu_j)^T\Sigma_j^{-1}(x-\mu_j))$) | local bumps at centres $\mu_j$; $\mu_j,s$ are **hyperparameters** |
| Sigmoid | $\sigma\!\big(\frac{x-\mu_j}{s}\big)$, $\sigma(a)=\frac1{1+e^{-a}}$ | smooth steps |

Everything below is independent of which basis you pick.

---

## 2.2 Maximum likelihood ⇒ least squares

Assume Gaussian noise around the model: $t=y(x,w)+\varepsilon$, $\varepsilon\sim\mathcal N(0,\beta^{-1})$, so
$$p(t\mid x,w,\beta)=\mathcal N(t\mid w^T\phi(x),\beta^{-1})$$

Likelihood of the dataset ($X=\{x_n\}$, $\mathbf t=(t_1,\dots,t_N)^T$): $p(\mathbf t\mid X,w,\beta)=\prod_n\mathcal N(t_n\mid w^T\phi(x_n),\beta^{-1})$

$$\log p(\mathbf t\mid X,w,\beta)=\frac N2\log\beta-\frac N2\log2\pi-\beta\,E_D(w),\qquad E_D(w)=\frac12\sum_{n=1}^N\big(t_n-w^T\phi(x_n)\big)^2$$

So **maximising likelihood = minimising sum-of-squares error** $E_D$. The $\frac12$ is there so the derivative is clean. Geometrically $E_D$ is half the sum of squared vertical distances from points to the curve (Bishop Fig 1.3).

For comparing datasets of different size: $E_{RMS}=\sqrt{2E_D(w)/N}$ (same units as $t$).

### Closed-form solution
Set the gradient to zero: $\nabla_w E_D=-\sum_n(t_n-w^T\phi_n)\phi_n^T=0$

Stack features into the **design matrix** $\Phi\in\mathbb R^{N\times M}$, $\Phi_{nj}=\phi_j(x_n)$ (one row per data point, one column per feature). Then
$$\Phi^T\Phi\,w=\Phi^T\mathbf t\quad\Longrightarrow\quad w_{ML}=(\Phi^T\Phi)^{-1}\Phi^T\mathbf t=\Phi^\dagger\mathbf t$$
$\Phi^\dagger$ is the **Moore–Penrose pseudo-inverse**. These are the *normal equations*. Prediction for a new $x'$: $\mathbb E[t'\mid x']=w_{ML}^T\phi(x')$.

Noise precision: $\frac1{\beta_{ML}}=\frac1N\sum_n(t_n-w_{ML}^T\phi(x_n))^2$.

**Intuition for the normal equations:** the residual vector $\mathbf t-\Phi w$ must be orthogonal to every column of $\Phi$; $\Phi w_{ML}$ is the projection of $\mathbf t$ onto the column space of $\Phi$.

---

## 2.3 Stochastic gradient descent (SGD)

**Why:** the closed form needs all data at once and inverts an $M\times M$ matrix: $O(M^3)$. For huge $N$ or $M$ (and for models without a closed form, like neural nets) use gradient steps.

The error is a sum over data points: $E_D(w)=\sum_n E_n(w)$, $E_n=\frac12(t_n-w^T\phi_n)^2$.

**Gradient facts:** $\nabla E$ points in the direction of steepest *ascent* and is perpendicular to contour lines. So step *against* it.

**SGD:** initialise $w^{(0)}$, pick learning rate $\eta$; loop over points (random order):
$$w^{(\tau+1)}=w^{(\tau)}-\eta\,\nabla E_n(w^{(\tau)})=w^{(\tau)}+\eta\,\big(t_n-w^{(\tau)T}\phi_n\big)\phi_n$$

Read it as: *prediction too low → push $w$ toward $\phi_n$; too high → push away*. This is the **LMS / delta rule**.

If $E_D$ is convex in $w$ (it is, for linear models) and $\eta$ is small enough, SGD converges to the minimum.

---

## 2.4 Underfitting and overfitting

Experiment (Bishop 1.4–1.6): data $t=\sin(2\pi x)+\varepsilon$, 10 points, polynomial of order $M$.

| $M$ | Training fit | Test behaviour | Coefficient sizes |
|---|---|---|---|
| 0, 1 | poor | poor | small |
| 3 | good | good | moderate |
| 9 | **exact** (passes through every point) | wild oscillations | $w_j\sim10^5$–$10^6$ with alternating signs |

- **Underfitting:** model too simple to capture the signal (high training *and* test error).
- **Overfitting:** model fits the *noise*; training error → 0, test error ↑. The huge, cancelling coefficients are the fingerprint: the model is finely tuned to the random noise.
- **More data cures it:** the same $M=9$ polynomial with $N=100$ points fits well. Rule of thumb: parameters should be far fewer than data points.

Test error is the only honest measure (chapter 3 covers how to estimate it).

---

## 2.5 Regularised least squares (ridge, lasso)

**Idea:** instead of hand-limiting $M$, keep the flexible model but **penalise large weights**:
$$\tilde E(w)=\underbrace{\frac12\sum_n\big(t_n-w^T\phi(x_n)\big)^2}_{\text{data fit}}+\underbrace{\frac\lambda2\,w^Tw}_{\text{penalty}}$$
Called **ridge regression**, **weight decay**, or **L2 regularisation**. $\lambda$ controls the trade-off: $\lambda=0$ → ML; $\lambda\to\infty$ → $w\to0$.

**Closed form** (still quadratic in $w$): $w=(\lambda I+\Phi^T\Phi)^{-1}\Phi^T\mathbf t$. Adding $\lambda I$ also fixes a singular $\Phi^T\Phi$.

**Equivalent to MAP** with prior $p(w\mid\alpha)=\mathcal N(w\mid0,\alpha^{-1}I)$ and $\lambda=\alpha/\beta$ (see 1.7). *Regulariser = negative log prior.*

Bishop Fig 1.7–1.8 ($M=9$, $N=10$): $\ln\lambda=-18$ gives a smooth good fit; $\ln\lambda=0$ over-smooths (underfits). Pick $\lambda$ by validation.

**Bias term** $w_0$ is usually *not* regularised: it just shifts the output; it adds no "complexity".

### General $q$-norm penalty
$$\tilde E(w)=\frac12\sum_n(t_n-w^T\phi_n)^2+\frac\lambda2\sum_{j}|w_j|^q$$

| $q$ | Name | Effect |
|---|---|---|
| 2 | ridge | shrinks all weights smoothly |
| 1 | **lasso** | drives some weights **exactly to zero** → sparse model / feature selection |

**Why lasso is sparse (Bishop Fig 3.4):** minimising the penalised error is equivalent to minimising the data error subject to $\sum_j|w_j|^q\le\eta$. The constraint region for $q=1$ is a diamond with corners *on the axes*; the elliptical error contours typically first touch a corner, where some $w_j=0$. The $q=2$ disc has no corners, so the touch point is generic (no zeros). The lecture's prostate-cancer example (ESL) shows lasso coefficients hitting zero one by one as $\lambda$ grows, while ridge coefficients only shrink.

---

## 2.6 Code: least squares, ridge, SGD

```python
import numpy as np
rng = np.random.default_rng(0)

# toy data: t = sin(2 pi x) + noise
N = 10
x = rng.uniform(0, 1, N)
t = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, N)

def poly_features(x, M):                 # design matrix Phi: N x (M+1), column j = x^j (phi_0 = 1)
    return np.vander(x, M + 1, increasing=True)

def fit_least_squares(Phi, t):           # w_ML = (Phi^T Phi)^-1 Phi^T t  (use lstsq: numerically safer)
    return np.linalg.lstsq(Phi, t, rcond=None)[0]

def fit_ridge(Phi, t, lam):              # w = (lam I + Phi^T Phi)^-1 Phi^T t
    M = Phi.shape[1]
    return np.linalg.solve(lam * np.eye(M) + Phi.T @ Phi, Phi.T @ t)

def fit_sgd(Phi, t, eta=0.05, epochs=2000):
    w = np.zeros(Phi.shape[1])
    for _ in range(epochs):
        for n in rng.permutation(len(t)):
            w += eta * (t[n] - w @ Phi[n]) * Phi[n]   # w <- w + eta (t_n - w^T phi_n) phi_n
    return w

def rmse(Phi, t, w):
    return np.sqrt(np.mean((Phi @ w - t) ** 2))

x_test = rng.uniform(0, 1, 100); t_test = np.sin(2 * np.pi * x_test) + rng.normal(0, 0.3, 100)
for M in [1, 3, 9]:
    Phi, Phi_te = poly_features(x, M), poly_features(x_test, M)
    w_ml, w_ridge = fit_least_squares(Phi, t), fit_ridge(Phi, t, lam=1e-4)   # lambda chosen by validation in practice
    print(f"M={M}: train {rmse(Phi,t,w_ml):.2f}  test ML {rmse(Phi_te,t_test,w_ml):.2f}"
          f"  test ridge {rmse(Phi_te,t_test,w_ridge):.2f}  max|w_ML| {abs(w_ml).max():.0f}")
```

Expected pattern: $M=9$ has near-zero training error, huge test error (≈0.96) and $|w|\sim10^5$; ridge with $\lambda=10^{-4}$ brings test error to ≈0.39 and $|w|$ to ≈10. Too large a $\lambda$ underfits again (try $\lambda=1$), so $\lambda$ must be tuned on validation data (chapter 3).
