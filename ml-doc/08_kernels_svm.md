# 8. Kernel Methods: Dual Representation, Kernel Trick, Support Vector Machines

> Source: Lectures 11.1 – 11.6 (Bishop 6.0 – 6.2, 7.1, Appendix E). Big idea: rewrite a linear model so that inputs appear **only through inner products** $\phi(x)^T\phi(x')$, then replace that inner product with a kernel $k(x,x')$. You get non-linear models, infinite-dimensional features, and predictions expressed in terms of training points.

---

## 8.1 Parametric vs non-parametric; what a kernel is

| Parametric | Non-parametric (kernel methods) |
|---|---|
| finite set of weights $w\in\mathbb R^M$ | no explicit weights (implicitly finite or infinite) |
| works in parameter space | works in function space |
| train: get $w$ (ML/MAP) or $p(w\mid\mathcal D)$; **test: discard training data** | **test: keep (a subset of) training data** and compare the new point to them |
| cheap predictions | useful when $M\gg N$ |

**Kernel:** $k(x,x')=\phi(x)^T\phi(x')$ — a **similarity** between $x$ and $x'$ in the feature space defined by $\phi$. Symmetric: $k(x,x')=k(x',x)$.

---

## 8.2 Kernelised ridge regression: primal ↔ dual

Ridge objective $J(w)=\frac12\sum_n(w^T\phi_n-t_n)^2+\frac\lambda2w^Tw$.

**Primal solution** (chapter 2): $\nabla J=0\Rightarrow w=(\Phi^T\Phi+\lambda I_M)^{-1}\Phi^T\mathbf t$ — inverts an $M\times M$ matrix.

**Dual solution.** Apply the matrix-inversion lemma $(P^{-1}+B^TR^{-1}B)^{-1}B^TR^{-1}=PB^T(BPB^T+R)^{-1}$ with $P^{-1}=\lambda I_M$, $B=\Phi$, $R=I_N$:
$$w=\Phi^T\underbrace{(K+\lambda I_N)^{-1}\mathbf t}_{a},\qquad K=\Phi\Phi^T\ (\text{Gram matrix},\ K_{ij}=\phi(x_i)^T\phi(x_j)=k(x_i,x_j))$$
Two facts fall out:
1. **$w$ is a linear combination of training feature vectors:** $w=\Phi^Ta=\sum_na_n\phi(x_n)$ (the *representer* property).
2. The prediction needs only kernels:
$$y(x')=w^T\phi(x')=\sum_{n=1}^Na_n\,k(x_n,x')$$

Equivalently the dual minimises $\frac12a^TKa-a^T\mathbf t+\frac\lambda2\|a\|^2$ (lecture's dual variable view).

| | Primal | Dual |
|---|---|---|
| unknowns | $w\in\mathbb R^M$ | $a\in\mathbb R^N$ |
| training cost | $O(M^3)$ | $O(N^3)$ |
| prediction cost | $O(M)$ | $O(NM)$ (or $N$ kernel evaluations) |
| when better | $M\ll N$ | $M\gg N$, or $\phi$ infinite-dimensional, or you only have a similarity |
| downside | must design $\phi$ | slow prediction (all $N$ points) → want **sparse** solutions (SVM) |

---

## 8.3 The kernel trick and valid kernels

**Kernel trick / kernel substitution:** (1) write the algorithm so $x_n$ appears only in inner products $x_n^Tx_m$ (or $\phi_n^T\phi_m$); (2) replace each with $k(x_n,x_m)$, stored in the Gram matrix $K$. The algorithm now works implicitly in the (possibly infinite-dimensional) feature space of $k$ without ever computing $\phi$.

**Valid kernel ⟺ Gram matrix $K$ is symmetric positive semi-definite for every choice of inputs** ($z^TKz\ge0$). Proof of necessity: $z^TKz=z^T\Phi\Phi^Tz=\|\Phi^Tz\|^2\ge0$. For every PSD kernel there exists some $\phi$ (Mercer), though $\phi$ may be infinite-dimensional and hard to write down.

**Example: polynomial kernel reveals its $\phi$.** For $x,z\in\mathbb R^2$:
$$k(x,z)=(1+x^Tz)^2=1+2x_1z_1+2x_2z_2+x_1^2z_1^2+x_2^2z_2^2+2x_1x_2z_1z_2=\phi(x)^T\phi(z)$$
with $\phi(x)=(1,\sqrt2x_1,\sqrt2x_2,x_1^2,x_2^2,\sqrt2x_1x_2)^T\in\mathbb R^6$. One cheap kernel evaluation = a 6-dimensional inner product (in $D$ dims and degree $p$ the feature space has $\binom{D+p}{p}$ dims).

**Common kernels**

| Kernel | Formula | Feature space |
|---|---|---|
| polynomial | $(c+x^Tx')^p$ | all monomials up to degree $p$ |
| Gaussian / squared exponential / RBF | $\exp\!\big(-\frac{\|x-x'\|^2}{2\sigma^2}\big)$ | **infinite**-dimensional |
| radial basis | $k(\|x-x'\|)$ | depends only on distance |

**Building new kernels from old** (each rule keeps PSD): $ck_1$, $f(x)k_1f(x')$, $q(k_1)$ with $q$ a polynomial with non-negative coefficients, $\exp(k_1)$, $k_1+k_2$, $k_1k_2$, $k_3(\phi(x),\phi(x'))$, $x^TAx'$ ($A$ PSD). E.g. $\exp(x^Tx'/\sigma^2)$ is valid (exp of a valid kernel), and multiplying by $f(x)f(x')$ with $f=\exp(-\|x\|^2/2\sigma^2)$ gives the Gaussian kernel — which shows the Gaussian kernel corresponds to an *infinite* polynomial expansion.

---

## 8.4 Maximum-margin classifier (hard margin)

SVM = a kernel method whose solution is **sparse**: predictions depend on kernel evaluations at a *subset* of training points (the **support vectors**). Convex problem → any local optimum is global. Used for classification, regression, novelty detection. Weakness: no proper probabilistic output.

Setting: $y(x)=w^Tx+b$, $t_n\in\{-1,+1\}$, predict $\mathrm{sign}(y(x))$. Correct ⟺ $t_ny(x_n)>0$. For separable data many hyperplanes work — **which $w$ is best?**

**Answer: the one with maximum margin**, i.e. farthest from the closest points — most stable under perturbation of the inputs.

- Distance of $x_n$ to the boundary (chapter 4): $\dfrac{t_ny(x_n)}{\|w\|}=\dfrac{t_n(w^Tx_n+b)}{\|w\|}$.
- Margin = $\min_n$ of that. It is invariant to rescaling $(w,b)\to(\kappa w,\kappa b)$, so **fix the scale** such that the closest point has $t_n(w^Tx_n+b)=1$. Then all points satisfy $t_n(w^Tx_n+b)\ge1$ and the **margin is $1/\|w\|$**.
- Maximising $1/\|w\|$ ⟺ minimising $\|w\|^2$:
$$\boxed{\min_{w,b}\ \tfrac12\|w\|^2\quad\text{s.t.}\quad t_n(w^Tx_n+b)\ge1,\ n=1..N}$$
A **quadratic programme** (quadratic objective, linear inequality constraints).

---

## 8.5 Intermezzo: inequality constraints, KKT, duality

**Equality** $g(x)=0$: Lagrangian $L=f+\lambda g$, stationary points (chapter 6). $\lambda$ may have any sign.

**Inequality** maximise $f(x)$ s.t. $g(x)\ge0$. Two cases for the optimum:

| Case | Where | Condition | Multiplier |
|---|---|---|---|
| **inactive** | strictly inside $g>0$ | $\nabla f=0$ | $\mu=0$ |
| **active** | on the boundary $g=0$ | $\nabla f=-\mu\nabla g$ (gradients point in **opposite** directions: $f$ wants to leave the region, $g$ pushes back) | $\mu>0$ |

Both cases are summarised by the **Karush–Kuhn–Tucker (KKT) conditions** for $L(x,\mu)=f(x)+\mu g(x)$:
$$\mu\ge0,\qquad g(x)\ge0,\qquad\mu\,g(x)=0\ (\text{complementary slackness})$$
Complementary slackness says: *either the constraint is active ($g=0$) or its multiplier is zero.* This is what will make SVMs sparse.

**Duality.** Primal: $p^*=\max_{x:g\ge0}f(x)$. Define the **dual Lagrangian** by optimising out $x$: $\tilde L(\mu)=\max_xL(x,\mu)$ (use $\nabla_xL=0$ to eliminate $x$ analytically).
- For every feasible $x'$ and $\mu\ge0$: $f(x')\le L(x',\mu)\le\tilde L(\mu)$ ⇒ **weak duality** $p^*\le d^*=\min_{\mu\ge0}\tilde L(\mu)$.
- For (almost all) **convex** problems **strong duality** $p^*=d^*$: solve the dual, you have solved the primal.

**Recipe:** (1) write $L$; (2) eliminate primal variables via stationarity → $\tilde L(\mu)$; (3) solve the dual $\min_{\mu\ge0}\tilde L$ (often simpler: box constraints only); (4) recover $x^*=\arg\max_xL(x,\mu^*)$.

---

## 8.6 Kernel SVM: the dual

Primal Lagrangian (minimisation, so subtract constraints; multipliers $a_n\ge0$):
$$L(w,b,a)=\tfrac12\|w\|^2-\sum_na_n\{t_n(w^Tx_n+b)-1\}$$
KKT: $a_n\ge0$; $t_ny(x_n)-1\ge0$; $a_n\{t_ny(x_n)-1\}=0$.

**Stationarity:**
$$\frac{\partial L}{\partial w}=0\Rightarrow w=\sum_na_nt_nx_n,\qquad\frac{\partial L}{\partial b}=0\Rightarrow\sum_na_nt_n=0$$
Substitute back (the $b$ term vanishes, $\frac12\|w\|^2-\sum a_nt_nw^Tx_n=-\frac12\|w\|^2$):
$$\boxed{\tilde L(a)=\sum_na_n-\tfrac12\sum_n\sum_ma_na_mt_nt_m\,k(x_n,x_m)\quad\text{maximise s.t. }a_n\ge0,\ \sum_na_nt_n=0}$$
The inputs appear only as $x_n^Tx_m$ → **kernel trick** applied: $k(x_n,x_m)$. Now the boundary is linear in feature space but **non-linear in input space**. Still a QP, in $N$ variables.

**Prediction:** $y(x)=\sum_na_nt_nk(x_n,x)+b$.

**Sparsity from KKT:** for every $n$ either $a_n=0$ or $t_ny(x_n)=1$.
- $a_n>0$ ⇒ $t_ny(x_n)=1$: the point lies **exactly on the margin** → a **support vector**.
- $t_ny(x_n)>1$ (comfortably correct) ⇒ $a_n=0$: it **drops out of the prediction entirely**.
So $y(x)=\sum_{m\in\mathcal S}a_mt_mk(x_m,x)+b$ over the support set $\mathcal S$ only. Moving or deleting non-support points does not change the solution.

**Finding $b$:** any support vector satisfies $t_n\big(\sum_{m\in\mathcal S}a_mt_mk(x_m,x_n)+b\big)=1$; multiply by $t_n$ ($t_n^2=1$) to get $b=t_n-\sum_{m\in\mathcal S}a_mt_mk(x_m,x_n)$. Numerically average over all support vectors: $b=\frac1{N_{\mathcal S}}\sum_{n\in\mathcal S}\big(t_n-\sum_{m\in\mathcal S}a_mt_mk(x_m,x_n)\big)$.

Bishop 7.2: with a Gaussian kernel, non-linearly-separable 2-D data are separated perfectly with a curved boundary; the support vectors (circled) sit on the margin curves.

---

## 8.7 Soft-margin SVM

Real class distributions overlap; a hard margin is then infeasible or overfits. Allow points on the wrong side of the margin **but charge for it**.

**Slack variables** $\xi_n\ge0$: $\xi_n=0$ if on/beyond the correct margin, otherwise $\xi_n=|t_n-y(x_n)|$ (distance past the margin, in units where the margin is 1). Constraints relax to
$$t_ny(x_n)\ge1-\xi_n$$
| $\xi_n$ | Meaning |
|---|---|
| $0$ | correct side of the margin |
| $0<\xi_n\le1$ | inside the margin, still correctly classified |
| $\xi_n>1$ | misclassified |

**Objective:** $\min_{w,b,\xi}\ \frac12\|w\|^2+C\sum_n\xi_n$. $C>0$ trades margin width against total violation (an inverse regularisation strength).

Lagrangian with multipliers $a_n\ge0$ (margin constraints) and $\mu_n\ge0$ ($\xi_n\ge0$):
$$L=\tfrac12\|w\|^2+C\sum_n\xi_n-\sum_na_n\{t_ny(x_n)-1+\xi_n\}-\sum_n\mu_n\xi_n$$
KKT ($6N$ conditions): $a_n\ge0,\ t_ny_n-1+\xi_n\ge0,\ a_n(t_ny_n-1+\xi_n)=0,\ \mu_n\ge0,\ \xi_n\ge0,\ \mu_n\xi_n=0$.

Stationarity: $w=\sum a_nt_nx_n$; $\sum a_nt_n=0$; and new: $\partial L/\partial\xi_n=0\Rightarrow a_n=C-\mu_n$. Since $\mu_n\ge0$ this gives the **box constraint** $0\le a_n\le C$.

**Dual is identical to the hard-margin dual** except for the box:
$$\max_a\ \sum_na_n-\tfrac12\sum_{n,m}a_na_mt_nt_mk(x_n,x_m)\quad\text{s.t. }0\le a_n\le C,\ \sum_na_nt_n=0$$
Prediction unchanged: $y(x)=\sum_na_nt_nk(x_n,x)+b$.

**Three kinds of points** (from KKT):

| $a_n$ | $\mu_n=C-a_n$ | $\xi_n$ | Location |
|---|---|---|---|
| $=0$ | $C$ | 0 | beyond the margin; not a support vector |
| $0<a_n<C$ | $>0\Rightarrow\xi_n=0$ | 0 | **on** the margin |
| $=C$ | $0$ | $\ge0$ | inside the margin ($\xi\le1$) or misclassified ($\xi>1$) |

Compute $b$ from the points with $0<a_n<C$ (they have $\xi_n=0$, so $t_ny(x_n)=1$).

**Limits:** $C\to\infty$ → violations infinitely expensive → hard margin. $C\to0$ → violations free → $\|w\|\to0$, the margin grows without bound and essentially every point becomes a support vector.

---

## 8.8 Code: kernel ridge regression and a kernel SVM (dual, projected gradient / simple SMO-style solver)

```python
import numpy as np
rng = np.random.default_rng(0)

def rbf_kernel(A, B, gamma=1.0):                 # k(x,x') = exp(-gamma ||x - x'||^2)
    sq = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * sq)

# ---------- kernel ridge regression: a = (K + lam I)^-1 t ; y(x') = sum_n a_n k(x_n, x')
x = rng.uniform(0, 1, (30, 1)); t = np.sin(2 * np.pi * x[:, 0]) + rng.normal(0, 0.2, 30)
K = rbf_kernel(x, x, gamma=20); lam = 0.1
a = np.linalg.solve(K + lam * np.eye(len(x)), t)
xg = np.linspace(0, 1, 5)[:, None]
print("kernel ridge preds", np.round(rbf_kernel(xg, x, 20) @ a, 2), "vs truth", np.round(np.sin(2 * np.pi * xg[:, 0]), 2))

# ---------- soft-margin kernel SVM solved in the dual with a minimal SMO (pairwise coordinate ascent)
def svm_dual_smo(K, t, C=1.0, iters=2000, tol=1e-5):
    """maximise sum a - 1/2 sum a a t t K  s.t. 0<=a<=C, sum a t = 0.
    Updating two multipliers at a time keeps sum a_n t_n = 0 exactly."""
    N = len(t); a = np.zeros(N); b = 0.0
    def f(i): return (a * t) @ K[:, i] + b
    for _ in range(iters):
        changed = 0
        for i in range(N):
            Ei = f(i) - t[i]
            if (t[i] * Ei < -tol and a[i] < C) or (t[i] * Ei > tol and a[i] > 0):   # KKT violated
                j = rng.choice([m for m in range(N) if m != i]); Ej = f(j) - t[j]
                ai, aj = a[i], a[j]
                L, H = (max(0, aj - ai), min(C, C + aj - ai)) if t[i] != t[j] else (max(0, ai + aj - C), min(C, ai + aj))
                if L == H: continue
                eta = 2 * K[i, j] - K[i, i] - K[j, j]
                if eta >= 0: continue
                a[j] = np.clip(aj - t[j] * (Ei - Ej) / eta, L, H)
                if abs(a[j] - aj) < 1e-7: continue
                a[i] = ai + t[i] * t[j] * (aj - a[j])
                b1 = b - Ei - t[i] * (a[i] - ai) * K[i, i] - t[j] * (a[j] - aj) * K[i, j]
                b2 = b - Ej - t[i] * (a[i] - ai) * K[i, j] - t[j] * (a[j] - aj) * K[j, j]
                b = b1 if 0 < a[i] < C else b2 if 0 < a[j] < C else (b1 + b2) / 2
                changed += 1
        if changed == 0: break
    return a, b

# non-linearly separable 2-D data (ring inside ring)
r = np.r_[rng.uniform(0, 1, 60), rng.uniform(1.5, 2.5, 60)]; th = rng.uniform(0, 2 * np.pi, 120)
X = np.c_[r * np.cos(th), r * np.sin(th)]; tpm = np.r_[-np.ones(60), np.ones(60)]
K = rbf_kernel(X, X, gamma=1.0)
a, b = svm_dual_smo(K, tpm, C=10.0)
S = a > 1e-6                                                      # support vectors
y = (a * tpm) @ K + b                                             # y(x) = sum_n a_n t_n k(x_n, x) + b
print(f"train acc {np.mean(np.sign(y) == tpm):.2f}, support vectors {S.sum()} of {len(X)}",
      "(sparse: only these matter for prediction)")
on_margin = (a > 1e-6) & (a < 10.0 - 1e-6)
print("points with 0<a<C sit on the margin: t*y =", np.round((tpm * y)[on_margin][:5], 2))
```

In practice use `sklearn.svm.SVC` or LIBSVM; the solver above exists to make the dual, the box constraint and the sparsity visible.
