# 6. Unsupervised Learning I: Latent Variables, K-means, Lagrange Multipliers, Gaussian Mixtures and EM

> Source: Lectures 9.1 – 9.4 (Bishop 9.0 – 9.2, 2.3.9, Appendix E). The one idea to carry: when a model has **hidden variables**, fit it by **alternating** "guess the hidden variables given the parameters" and "fit the parameters given the hidden variables".

---

## 6.1 Unsupervised learning and latent variable models

| | Supervised | Unsupervised |
|---|---|---|
| Data | $(x_n,t_n)$ | $x_n$ only |
| Goals | classification (discrete $t$), regression (continuous $t$) | **density estimation** $p(x)$, **clustering** (discrete hidden label), **dimensionality reduction** (continuous hidden code) |

**Latent variable model:** introduce an *unobserved* variable $z$ so that a complicated $p(x)$ becomes a mixture/integral of simple pieces:
$$p(x)=\sum_zp(x\mid z)p(z)\quad(\text{discrete }z)\qquad p(x)=\int p(x\mid z)p(z)\,dz\quad(\text{continuous }z)$$
Example: $x$ = height of an animal is a messy multi-bump distribution, but *given the species* $z$ it is a simple Gaussian. $z$ discrete → clustering (this chapter); $z$ continuous → PCA (chapter 7).

---

## 6.2 K-means clustering

**Setting:** points $x_1..x_N\in\mathbb R^D$, choose $K$. Find cluster means $\mu_k$ and **hard** assignments $r_{nk}\in\{0,1\}$ (one-hot per point: $r_{nk}=1$ iff $x_n$ belongs to cluster $k$).

**Objective (distortion):**
$$J=\sum_{n=1}^N\sum_{k=1}^Kr_{nk}\|x_n-\mu_k\|^2$$
Sum of squared distances from each point to its assigned centre. Minimise over both $\{r_{nk}\}$ and $\{\mu_k\}$ jointly: non-convex, but **each is easy with the other fixed**.

**Algorithm (a special case of EM):** initialise $\mu_k$ randomly; repeat until nothing changes:

| Step | Fix | Solve | Result |
|---|---|---|---|
| **E (assign)** | $\mu_k$ | min over $r_{nk}$ | $r_{nk}=1$ for $k=\arg\min_j\|x_n-\mu_j\|^2$ (nearest centre) |
| **M (update)** | $r_{nk}$ | $\partial J/\partial\mu_k=-2\sum_nr_{nk}(x_n-\mu_k)=0$ | $\mu_k=\dfrac{\sum_nr_{nk}x_n}{\sum_nr_{nk}}$ (mean of the assigned points) |

**Convergence:** each step can only decrease $J$ (or leave it), and there are finitely many assignments, so it converges. **But only to a local minimum**: run several random restarts and keep the lowest $J$.

**Variants:** online/SGD update for big data, $\mu_k\leftarrow\mu_k+\eta(x_n-\mu_k)$ for the nearest $k$; other distances (**K-medoids**) when Euclidean is inappropriate (discrete data, outliers).

**Application: image compression.** Each pixel is a point in RGB space; run K-means with $K$ colours; store only the $K$ colours plus one index per pixel.

| Pros | Cons |
|---|---|
| simple, fast | local minima |
| | only **spherical, equal-size** clusters (fails on the "mouse" data: two small ears + big head get sliced evenly) |
| | sensitive to feature scale |
| | $K$ must be chosen in advance |
| | **hard** assignments, no probabilities → fixed by GMM |

---

## 6.3 Intermezzo: Lagrange multipliers

**Problem:** maximise $f(x)$ subject to $g(x)=c$.

**Geometry:** on the constraint surface $\nabla g$ is perpendicular to the surface. At a constrained optimum you cannot improve $f$ by moving *along* the surface, so $\nabla f$ must also be perpendicular to it, hence **parallel to $\nabla g$**:
$$\nabla f(x)+\lambda\nabla g(x)=0$$
$\lambda$ is the **Lagrange multiplier**. Package it as the **Lagrangian** $L(x,\lambda)=f(x)+\lambda\,(g(x)-c)$; the constrained optima are the stationary points: $\partial L/\partial x=0$ (gives the parallel-gradient condition) and $\partial L/\partial\lambda=0$ (gives back the constraint).

**Example:** max $f=1-x_1^2-x_2^2$ s.t. $x_1+x_2=1$.
$L=1-x_1^2-x_2^2+\lambda(x_1+x_2-1)$; $\partial_{x_1}:-2x_1+\lambda=0$, $\partial_{x_2}:-2x_2+\lambda=0$, $\partial_\lambda:x_1+x_2=1$ ⇒ $x_1=x_2=\tfrac12$, $\lambda=1$.

Used in this course for: GMM mixing weights ($\sum\pi_k=1$), PCA ($\|u\|=1$), SVM (inequality version, chapter 8).

---

## 6.4 Gaussian mixture models (GMM)

**Model:** a weighted sum of $K$ Gaussians
$$p(x)=\sum_{k=1}^K\pi_k\,\mathcal N(x\mid\mu_k,\Sigma_k),\qquad\pi_k\ge0,\ \sum_k\pi_k=1$$
$\pi_k$ are **mixing coefficients**. Any smooth density can be approximated this way with enough components.

**Latent-variable form.** $z$ one-hot with $p(z_k=1)=\pi_k$; $p(x\mid z_k=1)=\mathcal N(x\mid\mu_k,\Sigma_k)$. Then $p(x,z)=p(x\mid z)p(z)$ and marginalising $z$ gives the mixture. Generative story: *roll a $K$-sided die with probabilities $\pi$, then sample from that Gaussian*. Each point $x_n$ has its own $z_n$.

**Responsibility** (posterior over the latent, by Bayes):
$$\gamma(z_{nk})\equiv p(z_k=1\mid x_n)=\frac{\pi_k\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_n\mid\mu_j,\Sigma_j)}$$
"How much is component $k$ responsible for explaining $x_n$?" A **soft** assignment in $[0,1]$, summing to 1 over $k$. K-means' $r_{nk}$ is the 0/1 version.

**Log-likelihood:**
$$\ln p(X\mid\pi,\mu,\Sigma)=\sum_{n=1}^N\ln\Big(\sum_{k=1}^K\pi_k\mathcal N(x_n\mid\mu_k,\Sigma_k)\Big)$$
The **sum inside the log** cannot be simplified → no closed form, non-convex.

### Deriving the M-step (why the updates look like they do)
Useful fact: $\frac{\partial}{\partial\mu_k}\mathcal N(x\mid\mu_k,\Sigma_k)=\mathcal N(x\mid\mu_k,\Sigma_k)\,\Sigma_k^{-1}(x-\mu_k)$ (derivative of the exponent).

- **Means:** $\partial/\partial\mu_k$ of the log-likelihood: $\sum_n\underbrace{\frac{\pi_k\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_n\mid\mu_j,\Sigma_j)}}_{\gamma(z_{nk})}\Sigma_k^{-1}(x_n-\mu_k)=0\ \Rightarrow\ \mu_k=\frac{\sum_n\gamma(z_{nk})x_n}{\sum_n\gamma(z_{nk})}$. A **responsibility-weighted mean**.
- **Mixing weights:** maximise with constraint $\sum_k\pi_k=1$ via Lagrangian $\ln p+\lambda(\sum_j\pi_j-1)$: $\sum_n\frac{\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(\cdot)}+\lambda=0$. Multiply by $\pi_k$: $\sum_n\gamma(z_{nk})+\lambda\pi_k=0$; sum over $k$ gives $\lambda=-N$, so $\pi_k=\frac1N\sum_n\gamma(z_{nk})$.
- **Covariances:** analogously, a responsibility-weighted covariance.

Define the **effective number of points in cluster $k$**: $N_k=\sum_n\gamma(z_{nk})$.

### The EM algorithm for GMM
Initialise $\pi_k,\mu_k,\Sigma_k$ (often from K-means). Repeat until the log-likelihood stops increasing:

| Step | Formula | Meaning |
|---|---|---|
| **E-step** | $\gamma(z_{nk})=\dfrac{\pi_k\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_n\mid\mu_j,\Sigma_j)}$ | with parameters fixed, compute soft assignments |
| **M-step** | $N_k=\sum_n\gamma(z_{nk})$ | |
| | $\mu_k=\frac1{N_k}\sum_n\gamma(z_{nk})x_n$ | weighted mean |
| | $\Sigma_k=\frac1{N_k}\sum_n\gamma(z_{nk})(x_n-\mu_k)(x_n-\mu_k)^T$ | weighted covariance |
| | $\pi_k=N_k/N$ | fraction of "soft points" |

The stationary-point equations depend on $\gamma$, and $\gamma$ depends on the parameters: that circularity is exactly why we **alternate**. If every $\gamma$ were 0/1 the M-step would be ordinary per-cluster ML of a Gaussian — i.e. the LDA/QDA fits from chapter 4 but with *unknown* labels. GMM = QDA with hidden labels.

**Clustering with a GMM:** soft clusters from $\gamma(z_{nk})$; hard clusters from $\arg\max_k\gamma(z_{nk})$ if needed.

| K-means | GMM |
|---|---|
| hard assignments | soft (probabilistic) assignments |
| spherical, equal clusters | any covariance per cluster → solves the mouse data |
| fast | slower (covariances, Gaussians); initialise with K-means |
| local minima | local minima too; also singularities (a component collapsing onto one point, $\Sigma_k\to0$) |
| no density | a proper density $p(x)$ → can sample, compute likelihoods |

---

## 6.5 Code: K-means and GMM via EM

```python
import numpy as np
rng = np.random.default_rng(0)

# "mouse" data: one big head, two small ears -> K-means fails, GMM succeeds
X = np.vstack([rng.multivariate_normal([0, 0], np.eye(2) * 1.0, 600),
               rng.multivariate_normal([-2.5, 2.5], np.eye(2) * 0.15, 100),
               rng.multivariate_normal([ 2.5, 2.5], np.eye(2) * 0.15, 100)])

def kmeans(X, K, iters=100):
    mu = X[rng.choice(len(X), K, replace=False)]              # random init from data
    for _ in range(iters):
        d = ((X[:, None, :] - mu[None, :, :]) ** 2).sum(-1)   # N x K squared distances
        r = d.argmin(1)                                       # E-step: nearest centre
        new_mu = np.array([X[r == k].mean(0) if np.any(r == k) else mu[k] for k in range(K)])  # M-step
        if np.allclose(new_mu, mu): break
        mu = new_mu
    J = ((X - mu[r]) ** 2).sum()
    return mu, r, J

def best_of_restarts(X, K, restarts=10):                      # J is non-convex -> keep lowest J
    return min((kmeans(X, K) for _ in range(restarts)), key=lambda res: res[2])

def log_gauss(X, mu, Sigma):                                  # log N(x | mu, Sigma) for all rows of X
    D = X.shape[1]; L = np.linalg.cholesky(Sigma)
    z = np.linalg.solve(L, (X - mu).T)                        # L^-1 (x - mu)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * D * np.log(2 * np.pi)

def gmm_em(X, K, iters=200, tol=1e-6):
    N, D = X.shape
    mu, r, _ = best_of_restarts(X, K)                          # init from K-means
    pi = np.array([np.mean(r == k) for k in range(K)])
    Sigma = np.array([np.cov(X[r == k].T) + 1e-6 * np.eye(D) for k in range(K)])
    ll_old = -np.inf
    for it in range(iters):
        # E-step: responsibilities gamma_nk = pi_k N(x_n|mu_k,Sigma_k) / sum_j ...
        log_p = np.stack([np.log(pi[k]) + log_gauss(X, mu[k], Sigma[k]) for k in range(K)], 1)
        log_norm = np.logaddexp.reduce(log_p, axis=1)          # log sum_j (stable)
        gamma = np.exp(log_p - log_norm[:, None])
        ll = log_norm.sum()                                    # log-likelihood = sum_n log sum_k ...
        if ll - ll_old < tol: break
        ll_old = ll
        # M-step: weighted counts / means / covariances
        Nk = gamma.sum(0)
        mu = (gamma.T @ X) / Nk[:, None]
        Sigma = np.array([((gamma[:, k, None] * (X - mu[k])).T @ (X - mu[k])) / Nk[k] + 1e-6 * np.eye(D)
                          for k in range(K)])
        pi = Nk / N
    return pi, mu, Sigma, gamma, ll

mu_km, r_km, J = best_of_restarts(X, 3)
pi, mu, Sigma, gamma, ll = gmm_em(X, 3)
print("K-means centres:\n", np.round(mu_km, 2))
print("GMM centres:\n", np.round(mu, 2), "\nmixing weights", np.round(pi, 2), "\nlog-lik", round(ll, 1))
hard = gamma.argmax(1)                                          # hard clusters if needed
```

The GMM recovers the head/ear means and weights ≈ (0.75, 0.125, 0.125); K-means with equal-size spherical clusters typically slices the head.
