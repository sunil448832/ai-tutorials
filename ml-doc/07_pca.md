# 7. Unsupervised Learning II: PCA (three views), Probabilistic PCA, Kernel PCA, Autoencoders

> Source: Lectures 10.1 – 10.4 (Bishop 12.1 – 12.4). Continuous latent variables: find a low-dimensional description of high-dimensional data. The whole chapter is one eigenvalue problem seen from three angles.

---

## 7.1 Why a continuous latent space?

Take one $100\times100$ image of a "3" and make copies by translating and rotating it. Pixel space has $D=10\,000$ dimensions, but the data really live on a **3-dimensional manifold** (2 translations + 1 rotation): from 3 numbers you could regenerate all 10 000 pixels. Real images have more degrees of freedom (scale, style, digit identity…) but still far fewer than $D$.

The manifold is non-linear in general. PCA finds the best **linear** subspace; kernel PCA and autoencoders extend to non-linear.

---

## 7.2 PCA view 1: maximise projected variance

Data $x_n\in\mathbb R^D$, target dimension $M<D$ (given).
$$\bar x=\frac1N\sum_nx_n,\qquad S=\frac1N\sum_n(x_n-\bar x)(x_n-\bar x)^T\quad(\text{sample covariance, symmetric PSD})$$

**One direction.** Project onto unit vector $u_1$: scalars $u_1^Tx_n$, mean $u_1^T\bar x$, variance
$$\frac1N\sum_n\big(u_1^Tx_n-u_1^T\bar x\big)^2=u_1^T\Big(\frac1N\sum_n(x_n-\bar x)(x_n-\bar x)^T\Big)u_1=u_1^TSu_1$$
Maximise $u_1^TSu_1$ s.t. $u_1^Tu_1=1$ (without the constraint the maximum is infinite). Lagrangian $L=u_1^TSu_1+\lambda_1(1-u_1^Tu_1)$, $\partial L/\partial u_1=0$:
$$Su_1=\lambda_1u_1$$
**$u_1$ is an eigenvector of $S$**, and the projected variance is $u_1^TSu_1=\lambda_1$. To maximise variance pick the eigenvector with the **largest eigenvalue**: the first **principal component**.

**$M$ directions.** Repeat orthogonally: $U_M=[u_1,\dots,u_M]\in\mathbb R^{D\times M}$, the top-$M$ eigenvectors with $\lambda_1\ge\dots\ge\lambda_M\ge0$. Projection (latent code):
$$z=U_M^T(x-\bar x)\in\mathbb R^M,\qquad\text{total captured variance}=\mathrm{Tr}\,\mathrm{cov}[z]=\sum_{j=1}^M\lambda_j$$

**Eigen-decomposition reminder:** $S=U\Lambda U^T$, $U$ orthonormal (a rotation), $\Lambda=\mathrm{diag}(\lambda_1..\lambda_D)$, all $\lambda_i\ge0$. $\mathrm{Tr}(S)=\mathrm{Tr}(\Lambda)=\sum_i\lambda_i$ = total variance. PCA is **a rotation to the axes along which the data are uncorrelated**, then keeping the $M$ widest axes.

**Practicalities**
- Cost: full eigendecomposition $O(D^3)$; only top $M$: $O(MD^2)$. For $S$ (symmetric PSD) the SVD of the centred data gives the same thing.
- **Choosing $M$:** keep a fraction of variance, e.g. smallest $M$ with $\sum_{j\le M}\lambda_j/\sum_{j\le D}\lambda_j\ge0.9$.
- **Decorrelation:** $\mathrm{cov}[z]=U_M^TSU_M=\Lambda_M$ is diagonal → the new features are uncorrelated.
- **Whitening (sphering):** also scale to unit variance: $z=\Lambda_M^{-1/2}U_M^T(x-\bar x)$, so $\mathrm{cov}[z]=I$. One step beyond standardisation (subtract mean, divide by std per feature).

Applications: dimensionality reduction (fewer parameters → fewer data needed; faster; less storage), 2-D/3-D visualisation (MNIST), decorrelation/whitening as preprocessing. PCA is *feature extraction* (new features = combinations), as opposed to feature *selection*.

---

## 7.3 PCA view 2: minimise reconstruction error

Any orthonormal basis $\{u_i\}_{i=1}^D$ gives $x_n=\sum_{i=1}^D\alpha_{ni}u_i$ with $\alpha_{ni}=x_n^Tu_i$ (multiply both sides by $u_j^T$). Approximate with the first $M$ coefficients per point plus a **shared constant** for the rest:
$$\tilde x_n=\sum_{i=1}^M(x_n^Tu_i)u_i+\sum_{i=M+1}^Db_iu_i$$
Error $x_n-\tilde x_n=\sum_{i>M}\big((x_n^Tu_i)-b_i\big)u_i$ lives entirely in the discarded directions. Minimise $J=\frac1N\sum_n\|x_n-\tilde x_n\|^2$:
- over $b_i$: $b_i=\bar x^Tu_i$ (the shared offset is the mean's coordinate).
- then, using orthonormality ($u_i^Tu_j=0$ for $i\neq j$),
$$J=\sum_{i=M+1}^Du_i^TSu_i=\sum_{i=M+1}^D\lambda_i$$
Minimising $J$ subject to $u_i^Tu_i=1$ → eigenvectors again; **discard the $D-M$ smallest eigenvalues** ⟺ **keep the $M$ largest**. So *minimum reconstruction error = maximum retained variance*: the same solution.

Reconstruction: $\tilde x=U_Mz+\bar x$. Compression demos: MNIST, eigenfaces (mean face + $M$ "eigen-faces" $u_i$; $M=1,10,50,150$ gives increasingly sharp reconstructions).

---

## 7.4 PCA view 3: probabilistic PCA (PPCA)

A generative model whose ML solution is PCA.
$$z\sim\mathcal N(0,I_M),\qquad x=Wz+\mu+\epsilon,\quad\epsilon\sim\mathcal N(0,\sigma^2I_D),\quad W\in\mathbb R^{D\times M}$$
Story: sample a low-dimensional code, map it linearly into data space, add isotropic noise.

- Conditional: $p(x\mid z)=\mathcal N(x\mid Wz+\mu,\sigma^2I)$.
- Marginal is Gaussian (linear-Gaussian model): $p(x)=\mathcal N(x\mid\mu,C)$ with
  - $\mathbb E[x]=W\mathbb E[z]+\mu+\mathbb E[\epsilon]=\mu$,
  - $\mathrm{cov}[x]=\mathbb E[(Wz+\epsilon)(Wz+\epsilon)^T]=W\mathbb E[zz^T]W^T+\mathbb E[\epsilon\epsilon^T]=WW^T+\sigma^2I\equiv C$ (cross terms vanish, $z\perp\epsilon$).

**Log-likelihood** $\ln p(X\mid\mu,W,\sigma^2)=-\frac{ND}2\ln2\pi-\frac N2\ln|C|-\frac12\sum_n(x_n-\mu)^TC^{-1}(x_n-\mu)$.

**Closed-form ML solution** (in terms of the eigenpairs of $S$):

| Parameter | ML estimate | Meaning |
|---|---|---|
| $\mu$ | $\bar x$ | sample mean |
| $\sigma^2$ | $\frac1{D-M}\sum_{j=M+1}^D\lambda_j$ | average **discarded** variance = the noise |
| $W$ | $U_M(\Lambda_M-\sigma^2I)^{1/2}R$ ($R$ any rotation) | principal directions, scaled by *how much variance exceeds the noise floor* |

Why it matters: PPCA is a Gaussian with a **restricted** covariance ($DM+1$ parameters instead of $D(D+1)/2$); it can be **sampled** from; it handles missing data; it is the basis of **Bayesian PCA**, where $M$ is inferred from data; and it can be fitted by EM (though not needed, since the closed form exists).

**PCA summary:** three views (max variance, min reconstruction error, ML in PPCA) → one eigenproblem. Applications: dimensionality reduction, visualisation, compression, whitening, de-noising (drop the small-variance directions, hopefully the noise). **Limitation: linear.**

---

## 7.5 Non-linear PCA: kernel PCA and autoencoders

**Failure case:** a spiral in 2-D. No 1-D linear projection captures it.

### Kernel PCA
Map to features $\phi(x)\in\mathbb R^{M'}$ (to "linearise" the data), do PCA there: $C=\frac1N\sum_n\phi(x_n)\phi(x_n)^T$ ($M'\times M'$, possibly huge or infinite).

**Kernel approach:** with $k(x_i,x_j)=\phi(x_i)^T\phi(x_j)$ and the $N\times N$ Gram matrix $K=\Phi\Phi^T$, one can show the eigenvectors of $C$ are linear combinations of the $\phi(x_n)$, and the projection onto component $i$ is
$$z_i(x)=\phi(x)^Tu_i=\sum_{n=1}^Na_{in}\,k(x,x_n)$$
where $a_i$ is the $i$-th eigenvector of (centred) $K$. **Only kernel evaluations are needed; $\phi$ is never computed** (the kernel trick, chapter 8). With an RBF kernel $k=\exp(-\|x_i-x_j\|^2/2\sigma^2)$ concentric circles become linearly separable in the first two kernel PCs (scikit-learn example).

### Autoencoders (auto-associative nets)
Two neural networks: **encoder** $z=f_w(x)$ (projection, $M$-dim bottleneck) and **decoder** $\tilde x=g_{w'}(z)$ (reconstruction). Train by SGD on the reconstruction error
$$\frac1N\sum_n\|x_n-g_{w'}(f_w(x_n))\|^2$$
Non-linear, no closed form.

**Link to PCA:** the reconstruction-error view of PCA is $f(x)=U_M^T(x-\bar x)$, $g(z)=U_Mz+\bar x$ — a **2-layer autoencoder with linear activations**. Adding nonlinearities gives non-linear PCA.

**Autoencoder as a generator:** sample a random $z^*$, decode $\tilde x=g(z^*)$ → a "fake" image. Caveat: a plain autoencoder has no proper $p(z)$, so sampling is ad hoc; the **Variational Autoencoder** (Kingma & Welling 2014) builds the probabilistic model into training.

---

## 7.6 Code: PCA (eigen and SVD), reconstruction, whitening, PPCA, kernel PCA, linear autoencoder check

```python
import numpy as np
rng = np.random.default_rng(0)

# data: 3-D points that really live near a 2-D plane (+ noise)
N, D, M = 500, 3, 2
Z_true = rng.normal(size=(N, M)); W_true = rng.normal(size=(D, M))
X = Z_true @ W_true.T + np.array([1, 2, 3]) + 0.2 * rng.normal(size=(N, D))

def pca(X, M):
    xbar = X.mean(0)
    S = np.cov((X - xbar).T, bias=True)                        # S = 1/N sum (x - xbar)(x - xbar)^T
    lam, U = np.linalg.eigh(S)                                 # ascending eigenvalues
    order = np.argsort(lam)[::-1]; lam, U = lam[order], U[:, order]
    return xbar, lam, U[:, :M]

xbar, lam, U_M = pca(X, M)
Z = (X - xbar) @ U_M                                           # z = U_M^T (x - xbar)
X_rec = Z @ U_M.T + xbar                                       # x~ = U_M z + xbar
print("variance kept:", lam[:M].sum() / lam.sum())
print("reconstruction error == sum of discarded eigenvalues:",
      np.mean(((X - X_rec) ** 2).sum(1)), lam[M:].sum())
print("cov of z is diagonal:\n", np.round(np.cov(Z.T, bias=True), 3))
Z_white = Z / np.sqrt(lam[:M])                                 # whitening: cov = I

# same thing via SVD of the centred data (preferred numerically)
Uc, s, Vt = np.linalg.svd(X - xbar, full_matrices=False)
print("SVD eigenvalues:", (s ** 2 / N)[:M], " eigh:", lam[:M])

# probabilistic PCA closed form
sigma2 = lam[M:].mean()                                        # average discarded variance
W_ppca = U_M @ np.diag(np.sqrt(lam[:M] - sigma2))              # W = U_M (Lambda_M - sigma^2 I)^1/2
C = W_ppca @ W_ppca.T + sigma2 * np.eye(D)
print("PPCA noise var", sigma2, " (true 0.04)")
samples = rng.normal(size=(5, M)) @ W_ppca.T + xbar + np.sqrt(sigma2) * rng.normal(size=(5, D))  # generate

# kernel PCA with RBF kernel on concentric circles
theta = rng.uniform(0, 2 * np.pi, 200)
Xc = np.vstack([np.c_[np.cos(theta[:100]), np.sin(theta[:100])],
                3 * np.c_[np.cos(theta[100:]), np.sin(theta[100:])]]) + 0.05 * rng.normal(size=(200, 2))
def kernel_pca(X, M, gamma=0.5):
    sq = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    K = np.exp(-gamma * sq)
    n = len(X); one = np.ones((n, n)) / n
    Kc = K - one @ K - K @ one + one @ K @ one                 # centre in feature space
    lam, A = np.linalg.eigh(Kc); order = np.argsort(lam)[::-1]
    lam, A = lam[order][:M], A[:, order][:, :M]
    A = A / np.sqrt(lam)                                       # normalise so that u_i^T u_i = 1
    return Kc @ A                                              # z_i(x_n) = sum_m a_im k(x_n, x_m)
Zk = kernel_pca(Xc, 2)
print("kernel-PC1 separates the circles:", Zk[:100, 0].mean(), Zk[100:, 0].mean())

# linear autoencoder == PCA: fit encoder/decoder by least squares and compare reconstruction error
# (full gradient training is in chapter 5's MLP; here just verify the optimum coincides)
print("linear AE optimum error equals PCA error:", np.mean(((X - X_rec) ** 2).sum(1)) <= lam[M:].sum() + 1e-9)
```
