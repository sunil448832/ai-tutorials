# 9. Gaussian Processes: Gaussian Identities, Kernelised Bayesian Regression, GP Definition, Kernels, GP Regression

> Source: Lectures 12.1 – 12.5 (Bishop 2.3.1 – 2.3.2, 6.4). A Gaussian process is Bayesian linear regression (chapter 3) after the kernel trick (chapter 8): instead of a prior over **weights**, put a prior directly over **functions**. Everything reduces to the two Gaussian identities in 9.1.

---

## 9.1 Properties of Gaussian random variables (the whole toolbox)

Jointly Gaussian $x_1,x_2$:
$$p(x_1,x_2)=\mathcal N\!\left(\begin{bmatrix}x_1\\x_2\end{bmatrix}\ \middle|\ \begin{bmatrix}\mu_1\\\mu_2\end{bmatrix},\begin{bmatrix}\Sigma_{11}&\Sigma_{12}\\\Sigma_{21}&\Sigma_{22}\end{bmatrix}\right)$$

| Property | Result | Intuition |
|---|---|---|
| **Marginalisation** | $p(x_1)=\mathcal N(x_1\mid\mu_1,\Sigma_{11})$ | ignore a block: just read off its mean and covariance |
| **Conditioning** | $p(x_1\mid x_2)=\mathcal N(\mu_{1\mid2},\Sigma_{1\mid2})$, $\mu_{1\mid2}=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2)$, $\Sigma_{1\mid2}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$ | mean shifts in proportion to the surprise in $x_2$; variance **shrinks** (never grows) by what $x_2$ explains |
| **Sum of independent Gaussians** | $x\sim\mathcal N(\mu,\Sigma),y\sim\mathcal N(\mu',\Sigma')\Rightarrow x+y\sim\mathcal N(\mu+\mu',\Sigma+\Sigma')$ | means add, covariances add |
| **Linear transform / sampling** | $x\sim\mathcal N(0,I)$, $y=\mu+Ax\Rightarrow y\sim\mathcal N(\mu,AA^T)$ | to sample from $\mathcal N(\mu,\Sigma)$: factor $\Sigma=AA^T$ (**Cholesky**, $A$ lower-triangular, or $A=U\Lambda^{1/2}$ from the eigendecomposition), draw standard normals, transform |

Conditioning is GP regression; marginalisation is GP consistency; the sum rule adds observation noise; the transform rule draws sample functions.

---

## 9.2 Revisiting Bayesian linear regression as a kernel machine

Model $t=\phi(x)^Tw+\varepsilon$, $\varepsilon\sim\mathcal N(0,\beta^{-1})$; in matrix form $\mathbf t=\Phi w+\boldsymbol\varepsilon$, $p(\mathbf t\mid X,w)=\mathcal N(\mathbf t\mid\Phi w,\beta^{-1}I)$. Prior $p(w)=\mathcal N(0,\Sigma_p)$. Posterior $\mathcal N(w\mid m_N,S_N)$ with $S_N^{-1}=\beta\Phi^T\Phi+\Sigma_p^{-1}$, $m_N=\beta S_N\Phi^T\mathbf t$.

Predictive for $x_*$: $\mathcal N(t_*\mid\mu_N(x_*),\sigma_N^2(x_*))$,
$$\mu_N(x_*)=\phi(x_*)^Tm_N=\beta\,\phi(x_*)^TS_N\Phi^T\mathbf t=\sum_n\underbrace{\beta\phi(x_*)^TS_N\phi(x_n)}_{k(x_*,x_n)}t_n,\qquad\sigma_N^2(x_*)=\beta^{-1}+\phi(x_*)^TS_N\phi(x_*)$$
**Mean predictions are linear combinations of kernel evaluations** (the equivalent kernel of chapter 3).

**Limitations of the weight-space view:** expressiveness needs many basis functions ($M$ large) → many parameters → inverting an $M\times M$ matrix $S_N$ → and you must place the basis functions sensibly. The kernel form hints we can skip $\phi$ altogether.

---

## 9.3 Definition of a Gaussian process

**Definition:** a Gaussian process is a collection of random variables, any finite number of which are jointly Gaussian.

**Functional view:** a GP is a **distribution over functions**:
$$f(\cdot)\sim\mathcal{GP}\big(m(\cdot),k(\cdot,\cdot)\big),\qquad\mathbb E[f(x)]=m(x),\quad\mathrm{cov}(f(x),f(x'))=k(x,x')$$
The value $f(x)$ at any input is a random variable; the kernel says how strongly $f(x)$ and $f(x')$ co-vary.

**Why this is consistent:** for any finite inputs $x_1..x_N$,
$$\begin{bmatrix}f(x_1)\\\vdots\\f(x_N)\end{bmatrix}\sim\mathcal N\!\left(\begin{bmatrix}m(x_1)\\\vdots\\m(x_N)\end{bmatrix},\begin{bmatrix}k(x_1,x_1)&\cdots&k(x_1,x_N)\\\vdots&\ddots&\vdots\\k(x_N,x_1)&\cdots&k(x_N,x_N)\end{bmatrix}\right)$$
and by the marginalisation property any *subset* is again Gaussian with the corresponding sub-blocks. Adding or removing evaluation points never contradicts earlier ones.

**Functions as very long vectors.** Think of $f$ as a vector with one entry per input $x$ (infinitely many), drawn from an infinitely-large multivariate Gaussian; the kernel matrix is its covariance. You only ever instantiate the finitely many entries you look at.

**How to sample a function:** pick a grid $x_1..x_N$; build $K_{ij}=k(x_i,x_j)$; factor $K=LL^T$ (Cholesky); draw $z\sim\mathcal N(0,I_N)$; set $\mathbf f=m+Lz$. Plot $\mathbf f$ against the grid.

**Bayesian linear regression *is* a GP.** With $f(x)=\phi(x)^Tw$, $w\sim\mathcal N(0,\Sigma_p)$:
$\mathbb E[f(x)]=\phi(x)^T\mathbb E[w]=0$ and $\mathrm{cov}(f(x),f(x'))=\phi(x)^T\mathbb E[ww^T]\phi(x')=\phi(x)^T\Sigma_p\phi(x')=k(x,x')$. So any finite set of $f(x_n)$ is jointly Gaussian → GP with that kernel. GPs generalise this by allowing **any valid kernel**, including ones with infinite-dimensional $\phi$ (Gaussian kernel).

---

## 9.4 What the kernel does: exponential + linear kernel

Zero-mean GP with
$$k(x_n,x_m)=\theta_0\exp\!\Big(-\frac{\|x_n-x_m\|^2}{2\theta_1}\Big)+\theta_2+\theta_3\,x_n^Tx_m$$
Sample functions on $[-5,5]$ and watch each hyperparameter (lecture figures):

| Parameter | Role | Effect of increasing it |
|---|---|---|
| $\theta_0$ | **amplitude** of the exponential part | functions swing with larger vertical range (variance $\theta_0$) |
| $\theta_1$ | **length scale** | smoother, slowly varying functions; small $\theta_1$ → wiggly; $\theta_1\to0$ → $K\to\theta_0I$, pure white noise, no correlation between neighbours |
| $\theta_2$ | **constant offset** | a shared random vertical shift (correlation independent of position); with $\theta_0=0$ all sample functions are flat lines at random heights |
| $\theta_3$ | **linear term** | adds a random linear trend $ax$ (slope varies between samples) |

The kernel is the whole modelling assumption: smoothness, periodicity, trends, noise are all encoded in $k$.

---

## 9.5 GP regression

Observations $f_i=y(x_i)+\varepsilon_i$, $\varepsilon\sim\mathcal N(0,\beta^{-1})$, where the latent $y(\cdot)\sim\mathcal{GP}(0,k)$. On the training inputs $\mathbf y\sim\mathcal N(0,K(X,X))$; adding independent noise (sum rule):
$$\mathbf f\sim\mathcal N\big(0,\ K(X,X)+\beta^{-1}I\big)$$
Non-parametric: compare with the parametric $\mathcal N(\Phi w,\beta^{-1}I)$ — no $w$ anywhere.

**Prediction = conditioning.** Train outputs $\mathbf f$ at $X$ and test outputs $\mathbf f_*$ at $X_*$ are jointly Gaussian under the GP:
$$\begin{bmatrix}\mathbf f\\\mathbf f_*\end{bmatrix}\sim\mathcal N\!\left(0,\begin{bmatrix}K(X,X)+\beta^{-1}I&K(X,X_*)\\K(X_*,X)&K(X_*,X_*)+\beta^{-1}I\end{bmatrix}\right)$$
Apply the conditioning identity from 9.1:
$$\boxed{\begin{aligned}\mu_*&=K(X_*,X)\big(K(X,X)+\beta^{-1}I\big)^{-1}\mathbf f\\\Sigma_*&=K(X_*,X_*)+\beta^{-1}I-K(X_*,X)\big(K(X,X)+\beta^{-1}I\big)^{-1}K(X,X_*)\end{aligned}}$$
- $\mu_*$ is again $\sum_na_nk(x_*,x_n)$ with $a=(K+\beta^{-1}I)^{-1}\mathbf f$ — **exactly kernel ridge regression** with $\lambda=\beta^{-1}$ (chapter 8), now with error bars.
- $\Sigma_*$ = prior variance **minus** what the data explain. Near data the posterior variance collapses to the noise level; far from data it returns to the prior $k(x_*,x_*)$. Where the error bars are widest is where to measure next (**active learning**).
- Sampling from the posterior: Cholesky of $\Sigma_*$, as in 9.3; the sample functions pass near the data and fan out elsewhere.

**Cost:** inverting an $N\times N$ matrix, $O(N^3)$ (vs $O(M^3)$ for the parametric model). GPs shine for small-to-medium $N$ and when you want calibrated uncertainty.

**Choosing kernel hyperparameters $\theta$:** the training outputs have marginal likelihood
$$p(\mathbf f\mid X,\theta)=\mathcal N(\mathbf f\mid0,C),\quad C=K_\theta(X,X)+\beta^{-1}I,\qquad\ln p=-\tfrac12\ln|C|-\tfrac12\mathbf f^TC^{-1}\mathbf f-\tfrac N2\ln2\pi$$
Maximise over $\theta$ (and $\beta$) numerically (gradient ascent). This is the **evidence approximation / empirical Bayes** of chapter 3 — the $-\frac12\ln|C|$ term penalises overly flexible kernels, the data-fit term rewards explaining $\mathbf f$, so no validation set is needed.

| Bayesian linear regression | Gaussian process |
|---|---|
| prior on weights $w\in\mathbb R^M$ | prior on functions via $k$ |
| must choose basis functions and their locations | must choose a kernel (and fit $\theta$ by marginal likelihood) |
| $O(M^3)$ | $O(N^3)$ |
| finite-dimensional feature space | possibly infinite-dimensional feature space |
| same predictive distribution when $k(x,x')=\phi(x)^T\Sigma_p\phi(x')$ | |

---

## 9.6 Code: sampling from a GP prior, GP regression, marginal-likelihood hyperparameter fit

```python
import numpy as np
rng = np.random.default_rng(0)

def kernel(A, B, th0=1.0, th1=1.0, th2=0.0, th3=0.0):
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return th0 * np.exp(-sq / (2 * th1)) + th2 + th3 * (A @ B.T)

# ---------- sample functions from the prior: f = L z with K = L L^T
xg = np.linspace(-5, 5, 200)[:, None]
K = kernel(xg, xg, th1=1.0) + 1e-8 * np.eye(len(xg))            # jitter for numerical PSD
L = np.linalg.cholesky(K)
prior_samples = L @ rng.normal(size=(len(xg), 3))               # three functions, columns
print("prior sample std ~ sqrt(theta0):", prior_samples.std())

# ---------- GP regression: condition the joint Gaussian on the observed f
def gp_predict(X, f, Xs, beta, **th):
    Kxx = kernel(X, X, **th) + np.eye(len(X)) / beta
    Kxs = kernel(X, Xs, **th)
    Kss = kernel(Xs, Xs, **th) + np.eye(len(Xs)) / beta
    L = np.linalg.cholesky(Kxx)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, f))           # (K + beta^-1 I)^-1 f
    mu = Kxs.T @ alpha                                             # mu_* = K(X*,X)(K+beta^-1 I)^-1 f
    V = np.linalg.solve(L, Kxs)
    Sigma = Kss - V.T @ V                                          # Sigma_* = K** + beta^-1 I - K*x (K+...)^-1 Kx*
    return mu, Sigma

X = rng.uniform(-4, 4, (8, 1)); beta = 1 / 0.1 ** 2
f = np.sin(X[:, 0]) + rng.normal(0, 0.1, 8)
mu, Sigma = gp_predict(X, f, xg, beta, th1=1.0)
sd = np.sqrt(np.diag(Sigma))
near = np.argmin(abs(xg[:, 0] - X[0, 0])); far = np.argmin(abs(xg[:, 0] - 5))
print(f"posterior sd near a data point {sd[near]:.2f} (~noise 0.1), far from data {sd[far]:.2f} (~prior 1)")
posterior_samples = mu[:, None] + np.linalg.cholesky(Sigma + 1e-8 * np.eye(len(xg))) @ rng.normal(size=(len(xg), 3))

# ---------- hyperparameters by maximising the log marginal likelihood (grid search for clarity)
def log_marginal_likelihood(X, f, beta, **th):
    C = kernel(X, X, **th) + np.eye(len(X)) / beta
    L = np.linalg.cholesky(C)
    a = np.linalg.solve(L.T, np.linalg.solve(L, f))
    return -0.5 * f @ a - np.log(np.diag(L)).sum() - 0.5 * len(f) * np.log(2 * np.pi)

best = max(((th1, log_marginal_likelihood(X, f, beta, th1=th1)) for th1 in [0.05, 0.2, 0.5, 1, 2, 5, 20]),
           key=lambda p: p[1])
print("length scale chosen by evidence:", best)
```

Too small a length scale fits the noise (poor $\ln|C|$ penalty); too large underfits (poor data-fit term); the marginal likelihood balances the two automatically.
