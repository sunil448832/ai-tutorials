# 4. Classification: Decision Theory, Generative Models (LDA, Naive Bayes), Discriminants, Perceptron, Logistic Regression

> Source: Lectures 5.4 – 7.4 (Bishop 1.5, 4.0 – 4.3.3). Three strategies, one goal: decide which class $C_k$ an input $x$ belongs to. Keep asking of every method: *does it model $p(x\mid C_k)$, $p(C_k\mid x)$, or just a decision rule?*

---

## 4.1 Decision regions and linear classification

- Targets: 2 classes → $t\in\{0,1\}$ (or $\{-1,+1\}$ for perceptron/SVM). $K$ classes → **one-hot** $t=(0,\dots,1,\dots,0)^T$.
- Strategy: divide input space $\mathbb R^D$ into **decision regions** $\mathcal R_k$, one per class. Their borders are **decision boundaries** (surfaces).
- **Linear classifier:** boundaries are $(D-1)$-dimensional hyperplanes. Data that a hyperplane can split perfectly is **linearly separable**.

**$K>2$ with binary classifiers is awkward (Bishop 4.2):**

| Scheme | # classifiers | Problem |
|---|---|---|
| one-vs-rest | $K-1$ | regions claimed by several / no classifier → ambiguous |
| one-vs-one + majority vote | $K(K-1)/2$ | still ambiguous regions |
| **single $K$-class discriminant** $y_k(x)$, pick $\arg\max_k$ | 1 model, $K$ outputs | none; this is what we use |

---

## 4.2 Decision theory

**Confusion matrix:** rows = true class, columns = predicted region. Diagonal = correct, off-diagonal = errors.

**Misclassification rate.** With data from $p(x,t)$:
$$p(\text{mistake})=\sum_{k}\sum_{j\ne k}\int_{\mathcal R_j}p(x,C_k)\,dx$$
To minimise it, give each $x$ to the class with the largest joint $p(x,C_k)=p(C_k\mid x)p(x)$, i.e.
$$\boxed{\text{assign }x\text{ to }\arg\max_k p(C_k\mid x)}$$
Picture (Bishop 1.24): two bumps $p(x,C_1)$, $p(x,C_2)$; the error is the area of the "wrong" bump on each side of the boundary; the boundary at the crossing point $x_0$ minimises that area.

**Two problems with plain misclassification rate:**
1. **Unequal costs.** Cancer screening: "sick → healthy" is far worse than "healthy → sick".
2. **Class imbalance.** If 1 % have cancer, predicting "healthy" for everyone has 1 % error and is useless.

**Expected loss** with a loss matrix $L_{kj}$ = cost of predicting $j$ when truth is $k$:
$$\mathbb E[L]=\sum_{k,j}\int_{\mathcal R_j}L_{kj}\,p(x,C_k)\,dx\quad\Rightarrow\quad\text{assign }x\text{ to }\arg\min_j\sum_k L_{kj}\,p(C_k\mid x)$$
Example $L=\begin{pmatrix}0&1000\\1&0\end{pmatrix}$ (rows: true cancer, true healthy) makes the classifier flag cancer unless it is $>99.9\%$ sure of health.

**Key takeaway:** the posterior $p(C_k\mid x)$ is what you want; given it, any loss matrix is handled by a one-line rule.

### The three classification strategies

| Strategy | Models | Pros | Cons | Examples |
|---|---|---|---|---|
| ① **Discriminant function** | a rule $x\mapsto C_k$ directly | simple | no probabilities, no loss matrices | least squares, perceptron, SVM |
| ② **Probabilistic discriminative** | $p(C_k\mid x)$ directly | fewer params, robust | can't generate data or detect outliers | logistic regression, neural nets |
| ③ **Probabilistic generative** | $p(x\mid C_k)$ and $p(C_k)$, then Bayes | can generate $x$, handle missing data, outlier detection | must model $p(x)$, which is hard; many params | LDA/QDA, naive Bayes, GMM |

---

## 4.3 Probabilistic generative models

### Two classes → the logistic sigmoid
$$p(C_1\mid x)=\frac{p(x\mid C_1)p(C_1)}{p(x\mid C_1)p(C_1)+p(x\mid C_2)p(C_2)}=\frac1{1+e^{-a}}=\sigma(a),\qquad a=\ln\frac{p(x\mid C_1)p(C_1)}{p(x\mid C_2)p(C_2)}$$
$a$ is the **log-odds** (logit). The sigmoid is not an arbitrary choice: it *is* Bayes' rule for two classes. Properties: $\sigma(-a)=1-\sigma(a)$, $\sigma'(a)=\sigma(a)(1-\sigma(a))$.

### $K$ classes → softmax
$$p(C_k\mid x)=\frac{e^{a_k}}{\sum_j e^{a_j}},\qquad a_k=\ln\big(p(x\mid C_k)p(C_k)\big)$$
"Soft max": if $a_k\gg a_j$ then $p(C_k\mid x)\to1$, others $\to0$. With $K=2$ it reduces to the sigmoid of $a_1-a_2$.

### Gaussian class-conditionals, shared covariance → LDA
$p(x\mid C_k)=\mathcal N(x\mid\mu_k,\Sigma)$ (same $\Sigma$ for all $k$). The quadratic terms $x^T\Sigma^{-1}x$ **cancel** in the log-odds, leaving something linear:
$$p(C_1\mid x)=\sigma(w^Tx+w_0),\quad w=\Sigma^{-1}(\mu_1-\mu_2),\quad w_0=-\tfrac12\mu_1^T\Sigma^{-1}\mu_1+\tfrac12\mu_2^T\Sigma^{-1}\mu_2+\ln\frac{p(C_1)}{p(C_2)}$$
Decision boundary $a=0$ is a hyperplane: **Linear Discriminant Analysis**. Prior ratio only shifts the boundary.

General $K$: $a_k(x)=w_k^Tx+w_{k0}$ with $w_k=\Sigma^{-1}\mu_k$, $w_{k0}=-\frac12\mu_k^T\Sigma^{-1}\mu_k+\ln p(C_k)$; boundary between $k,j$ where $a_k=a_j$.

**If covariances differ** ($\Sigma_k\ne\Sigma_j$) the quadratic terms stay → **quadratic** boundaries (QDA, Bishop 4.11: red/green share $\Sigma$ → straight line; others curved).

### Fitting LDA by maximum likelihood ($K=2$)
Let $q=p(C_1)$, $t_n=1$ for $C_1$. Each point contributes its joint:
$$p(\mathbf t,X\mid q,\mu_1,\mu_2,\Sigma)=\prod_n\big[q\,\mathcal N(x_n\mid\mu_1,\Sigma)\big]^{t_n}\big[(1-q)\mathcal N(x_n\mid\mu_2,\Sigma)\big]^{1-t_n}$$
Take logs, differentiate, set to zero. Every answer is a **count or an average** — exactly what you would guess:

| Parameter | ML estimate | Meaning |
|---|---|---|
| $q$ | $N_1/N$ | fraction of class 1 |
| $\mu_1$ | $\frac1{N_1}\sum_n t_nx_n$ | mean of class-1 points |
| $\mu_2$ | $\frac1{N_2}\sum_n(1-t_n)x_n$ | mean of class-2 points |
| $\Sigma$ | $\frac{N_1}{N}S_1+\frac{N_2}{N}S_2$, $S_k$ = within-class covariance | weighted average of the two class covariances |

Predict: $p(C_1\mid x')=\sigma(w_{ML}^Tx'+w_{0,ML})$, class 1 iff $w^Tx'+w_0\ge0$.

Weaknesses: Gaussians are **sensitive to outliers**; linear/handcrafted features; ML overfits.

### Discrete features → naive Bayes
Binary features $x\in\{0,1\}^D$. A full table $p(x\mid C_k)$ needs $2^D-1$ numbers per class. **Naive Bayes assumption:** features are independent *given the class*:
$$p(x\mid C_k)=\prod_{i=1}^D\mu_{ki}^{x_i}(1-\mu_{ki})^{1-x_i}\quad(D\text{ params per class})$$
$$a_k(x)=\sum_i\big[x_i\ln\mu_{ki}+(1-x_i)\ln(1-\mu_{ki})\big]+\ln p(C_k)\ \text{— again linear in }x$$
$\mu_{ki}$ by ML = fraction of class-$k$ points with feature $i$ on. Spam filtering is the classic use.

---

## 4.4 Discriminant functions (strategy ①)

**Generalised linear model:** $y(x,\tilde w)=f(\tilde w^T\phi(x))$ with a fixed nonlinearity $f$ (the *activation*). Boundary: $y=$ const. "Generalised linear" because the boundary is linear in $\phi$-space even though $f$ is not linear.

**Geometry of $y(x)=w^Tx+w_0$ (Bishop 4.1):**
- $w$ is **perpendicular** to the boundary ($y(x_A)=y(x_B)=0\Rightarrow w^T(x_A-x_B)=0$). $w$ sets the **orientation**.
- Distance from origin to the boundary: $-w_0/\|w\|$. $w_0$ sets the **position**.
- Signed distance from any $x$ to the boundary: $r=y(x)/\|w\|$. **$|y(x)|$ is a scaled distance**; its sign is the side.

**$K$ classes:** $y_k(x)=w_k^Tx+w_{k0}$, assign $\arg\max_k y_k$. Boundary between $k$ and $j$: $(w_k-w_j)^Tx+(w_{k0}-w_{j0})=0$. Decision regions are **convex** (if $x_A,x_B\in\mathcal R_k$ then any point between them is too).

### Least squares for classification
One linear model per class: $y(x)=\tilde W^T\tilde x$, targets one-hot matrix $T$ ($N\times K$), minimise $\frac12\mathrm{Tr}\{(\tilde X\tilde W-T)^T(\tilde X\tilde W-T)\}$ → $\tilde W=(\tilde X^T\tilde X)^{-1}\tilde X^TT=\tilde X^\dagger T$. Same pseudo-inverse as regression.

**Why it is a bad classifier (Bishop 4.4–4.5):**
1. **Outliers** far on the correct side are *penalised* (squared error grows), dragging the boundary.
2. **Masking** for $K>2$: some classes get tiny or no region.
3. Outputs are **not probabilities** (they sum to 1 but can be $<0$ or $>1$).
Root cause: squared error assumes Gaussian targets, but $t$ is binary.

### The perceptron
$t\in\{-1,+1\}$, $y(x)=f(w^T\phi(x))$, $f(a)=+1$ if $a\ge0$ else $-1$. Correct classification ⟺ $w^T\phi_n t_n>0$ for all $n$.

**Perceptron criterion** (only misclassified set $\mathcal M$ contributes; zero when all correct):
$$E_P(w)=-\sum_{n\in\mathcal M}w^T\phi_n t_n$$
**SGD update** for each misclassified point: $w\leftarrow w+\eta\,\phi_n t_n$ ("add the feature vector if it should be positive, subtract if negative"). Bishop 4.7 shows the boundary rotating toward the misclassified point each step.

**Perceptron convergence theorem:** if the data are linearly separable, this converges in finitely many steps.

Problems: 2 classes only; **many solutions** (depends on init and order); **never converges** if not separable (and you cannot tell "not separable" from "slow"); fixed basis functions.

---

## 4.5 Probabilistic discriminative models: logistic regression (strategy ②)

### Fixed basis functions for classification
Map to $\phi(x)$ first (e.g. two Gaussian bumps, Bishop 4.12): classes that overlap in $x$-space become linearly separable in $\phi$-space. Pros: closed-form LS, tractable Bayesian treatment, nonlinear in $x$. Cons: $\phi$ is **fixed, not learned**; **curse of dimensionality**: the number of bases needed grows exponentially with $D$. (Neural nets fix this by learning $\phi$.)

### The model
Directly parametrise the posterior with the form that Bayes gave us in 4.3:
$$p(C_1\mid\phi,w)=y(\phi)=\sigma(w^T\phi),\qquad p(C_2\mid\phi,w)=1-y(\phi)$$
**Parameter count:** $M$ (one per feature). The Gaussian generative model needs two means + a shared covariance + prior ≈ $M(M+5)/2+1$: **quadratic** in $M$. Logistic regression is far more economical.

Despite the name, it is a **classifier** ("regression" of the log-odds).

### Likelihood and cross-entropy
$t_n\in\{0,1\}$ is Bernoulli: $p(t_n\mid\phi_n,w)=y_n^{t_n}(1-y_n)^{1-t_n}$ (one factor is 1, the other is the probability of the observed class).
$$p(\mathbf t\mid X,w)=\prod_ny_n^{t_n}(1-y_n)^{1-t_n}\quad\Rightarrow\quad E(w)=-\ln p=-\sum_n\big[t_n\ln y_n+(1-t_n)\ln(1-y_n)\big]$$
This is the **cross-entropy loss**. *Bernoulli likelihood ⇒ cross-entropy*, just as *Gaussian likelihood ⇒ squared error*.

- $E$ is **convex** (proof below) → one global minimum.
- **No closed form** because $y_n=\sigma(w^T\phi_n)$ is nonlinear in $w$ → iterate (SGD or Newton).
- **Outliers:** the per-point penalty $-\ln\sigma(w^T\phi)$ grows only *linearly* in $|w^T\phi|$ on the wrong side (vs quadratically for least squares) and is ≈0 for confidently-correct points. So the LS outlier problem disappears (Bishop 4.4 comparison).

Decision: class $C_1$ iff $\sigma(w^{*T}\phi(x'))>0.5$ iff $w^{*T}\phi(x')>0$.

### Gradient and SGD
Using $\sigma'=\sigma(1-\sigma)$ and $\partial y_n/\partial w=y_n(1-y_n)\phi_n$:
$$\frac{\partial E_n}{\partial w}=\Big(-\frac{t_n}{y_n}+\frac{1-t_n}{1-y_n}\Big)y_n(1-y_n)\phi_n=(y_n-t_n)\,\phi_n$$
$$\boxed{\nabla E(w)=\sum_n(y_n-t_n)\phi_n=\Phi^T(\mathbf y-\mathbf t)}$$
**Identical in form to linear regression** (prediction − target) × feature. The sigmoid's derivative exactly cancels the $1/y$ terms of the log. SGD:
$$w^{(\tau+1)}=w^{(\tau)}-\eta\,(y_n-t_n)\phi_n$$
Loop: init $w$, pick $\eta$; while $\|w^{(\tau+1)}-w^{(\tau)}\|>\epsilon$: pick random $(x_n,t_n)$, update. $\eta$ too large → no convergence; too small → slow.

### Newton–Raphson and IRLS
Second-order method: approximate $E$ by its quadratic Taylor expansion around $w^{(\tau-1)}$ and jump to that quadratic's minimum:
$$E(w+\Delta w)\approx E(w)+\Delta w^T\nabla E+\tfrac12\Delta w^TH\Delta w,\qquad H_{ij}=\frac{\partial^2E}{\partial w_i\partial w_j}$$
$$\Rightarrow\ w^{(\tau)}=w^{(\tau-1)}-H^{-1}\nabla E(w^{(\tau-1)})$$

For logistic regression: $\nabla E=\Phi^T(\mathbf y-\mathbf t)$, and differentiating again
$$H=\sum_ny_n(1-y_n)\phi_n\phi_n^T=\Phi^TR\Phi,\qquad R=\mathrm{diag}\big(y_n(1-y_n)\big)$$

**Convexity:** for any $u\ne0$, $u^THu=(R^{1/2}\Phi u)^T(R^{1/2}\Phi u)=\|R^{1/2}\Phi u\|^2>0$ since $0<y_n<1$. $H$ positive definite ⇒ $E$ convex.

**Iteratively Reweighted Least Squares (IRLS):**
$$w^{(\tau)}=w^{(\tau-1)}-(\Phi^TR\Phi)^{-1}\Phi^T(\mathbf y-\mathbf t)=(\Phi^TR\Phi)^{-1}\Phi^TR\,\mathbf z,\qquad\mathbf z=\Phi w^{(\tau-1)}-R^{-1}(\mathbf y-\mathbf t)$$
Compare with $w_{ML}=(\Phi^T\Phi)^{-1}\Phi^T\mathbf t$: each Newton step is a **weighted least-squares fit** to a modified target $\mathbf z$, with weights $R$ that change every iteration (hence the name).

| | SGD / gradient descent | Newton–Raphson |
|---|---|---|
| Direction | steepest descent, zig-zags | uses curvature, heads straight for the minimum |
| Step size | needs $\eta$ | none |
| Cost per step | $O(M)$ | needs and inverts $H$: $O(M^3)$ |
| Convergence | slow, many steps | few steps (quadratic) |

---

## 4.6 Code: LDA, naive Bayes, perceptron, logistic regression (SGD and IRLS)

```python
import numpy as np
rng = np.random.default_rng(0)
sigmoid = lambda a: 1 / (1 + np.exp(-a))

# toy 2-class data
N = 200
X = np.vstack([rng.multivariate_normal([-1, -1], [[1, .5], [.5, 1]], N // 2),
               rng.multivariate_normal([ 1,  1], [[1, .5], [.5, 1]], N // 2)])
t = np.r_[np.zeros(N // 2), np.ones(N // 2)]

# ---------- LDA (generative, shared covariance): all ML estimates are counts / averages
def lda_fit(X, t):
    X1, X2 = X[t == 1], X[t == 0]
    q, mu1, mu2 = len(X1) / len(X), X1.mean(0), X2.mean(0)
    S1, S2 = np.cov(X1.T, bias=True), np.cov(X2.T, bias=True)
    Sigma = (len(X1) * S1 + len(X2) * S2) / len(X)
    Si = np.linalg.inv(Sigma)
    w = Si @ (mu1 - mu2)
    w0 = -0.5 * mu1 @ Si @ mu1 + 0.5 * mu2 @ Si @ mu2 + np.log(q / (1 - q))
    return w, w0
w, w0 = lda_fit(X, t)
print("LDA acc", np.mean((sigmoid(X @ w + w0) > .5) == t))

# ---------- Naive Bayes for binary features: p(x|C_k) = prod mu_ki^x_i (1-mu_ki)^(1-x_i)
def naive_bayes_fit(Xb, t, eps=1e-3):
    classes = np.unique(t)
    prior = np.array([np.mean(t == c) for c in classes])
    mu = np.array([(Xb[t == c].mean(0) * (1 - 2 * eps) + eps) for c in classes])   # smoothing avoids log 0
    def predict(Xq):
        a = Xq @ np.log(mu).T + (1 - Xq) @ np.log(1 - mu).T + np.log(prior)     # a_k linear in x
        return classes[a.argmax(1)]
    return predict
Xb = (X > 0).astype(float)
print("NB acc", np.mean(naive_bayes_fit(Xb, t)(Xb) == t))

# ---------- Perceptron: w <- w + eta * phi_n * t_n for misclassified points, t in {-1,+1}
def perceptron(Phi, tpm, eta=1.0, epochs=50):
    w = np.zeros(Phi.shape[1])
    for _ in range(epochs):
        for n in rng.permutation(len(tpm)):
            if (Phi[n] @ w) * tpm[n] <= 0:
                w += eta * Phi[n] * tpm[n]
    return w
Phi = np.c_[np.ones(N), X]                           # phi_0 = 1 absorbs the bias
w_p = perceptron(Phi, 2 * t - 1)
print("Perceptron acc", np.mean((Phi @ w_p > 0) == t))

# ---------- Logistic regression via SGD: w <- w - eta (y_n - t_n) phi_n
def logreg_sgd(Phi, t, eta=0.05, epochs=100):
    w = np.zeros(Phi.shape[1])
    for _ in range(epochs):
        for n in rng.permutation(len(t)):
            w -= eta * (sigmoid(Phi[n] @ w) - t[n]) * Phi[n]
    return w

# ---------- Logistic regression via Newton-Raphson / IRLS: w <- w - (Phi^T R Phi)^-1 Phi^T (y - t)
def logreg_irls(Phi, t, iters=10):
    w = np.zeros(Phi.shape[1])
    for _ in range(iters):
        y = sigmoid(Phi @ w)
        R = y * (1 - y)                                   # diagonal of R
        H = Phi.T @ (R[:, None] * Phi)
        w -= np.linalg.solve(H, Phi.T @ (y - t))
    return w

def cross_entropy(Phi, t, w):
    y = np.clip(sigmoid(Phi @ w), 1e-12, 1 - 1e-12)
    return -np.sum(t * np.log(y) + (1 - t) * np.log(1 - y))

w_sgd, w_nr = logreg_sgd(Phi, t), logreg_irls(Phi, t)
print("LogReg SGD  CE", round(cross_entropy(Phi, t, w_sgd), 2), "acc", np.mean((Phi @ w_sgd > 0) == t))
print("LogReg IRLS CE", round(cross_entropy(Phi, t, w_nr), 2), "acc", np.mean((Phi @ w_nr > 0) == t))
```

IRLS reaches a lower cross-entropy in ~10 iterations than SGD does in 100 epochs; on *perfectly separable* data both will keep growing $\|w\|$ (the ML solution is at infinity), which is why one adds a prior / L2 penalty in practice.
