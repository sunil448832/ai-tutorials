# 1. Foundations: What ML Is, Probability, Gaussians, ML / MAP / Bayes

> Source: Lectures 1.2 – 2.6 (Bishop 1.0 – 1.2.6). This chapter gives you the **three tools** that every later chapter reuses: (1) write a probability model, (2) take the log-likelihood, (3) maximize it / add a prior / integrate over parameters.

---

## 1.1 What is machine learning?

**Definition (Mitchell):** A program *learns* from experience **E** with respect to tasks **T** and performance measure **P** if its performance on T, measured by P, improves with E.

| Piece | Meaning | Examples from the lectures |
|---|---|---|
| **E** (experience) | the data | MNIST digit images, gene-expression matrix (6830 genes × 64 tumours), spam emails |
| **T** (task) | what we want to do | classification (spam / not spam), regression (fit $t=\sin 2\pi x+\varepsilon$), clustering (group tumours) |
| **P** (performance) | how we score it | accuracy, mean squared error, within-cluster sum of squares |

**Performance measures**

- Classification: $\text{accuracy} = \frac{1}{N}\sum_i \mathbb{1}[y_i = \hat y_i]$
- Regression: $\text{MSE} = \frac{1}{N}\sum_i (y_i-\hat y_i)^2$
- Clustering: $\sum_i \min_j \|x_i-\mu_j\|^2$

**Key idea – generalisation.** Performance must be measured on **new (test) data**, not the training data. A degree-9 polynomial through 10 points has zero training error but is terrible on new points.

---

## 1.2 Types of learning

| Type | Data | Goal | Lecture examples |
|---|---|---|---|
| **Supervised** | inputs $x$ **with** targets $t$ | find $f$ with $f(x)\approx t$ for seen *and unseen* $(x,t)$ | classification (discrete $t$), regression (continuous $t$) |
| **Unsupervised** | inputs only | find structure | compression (PCA: image $\approx \sum_i \alpha_i \mu_i$), clustering (K-means) |
| **Semi-supervised** | only $k<N$ points labelled | use all data, even unlabelled, to build predictor | |
| **Reinforcement** | agent acts, gets rewards from an environment | maximise total reward by trial and error | games, robotics |

Supervised vs unsupervised is simply **"do I have $t$ or not?"**

---

## 1.3 Probability theory – the rules

**Why:** probability is "a consistent framework for quantifying uncertainty". Uncertainty comes from (a) measurement noise and (b) finite datasets.

Two readings of "probability":
- **Frequentist:** fraction of times an event occurs in repeated trials.
- **Bayesian:** degree of belief / plausibility. (This course uses both; "Bayesian" later means "treat parameters $w$ as random".)

### Counting picture (Bishop Fig 1.10)
$N$ trials, $n_{ij}$ = number of times $X=x_i$ **and** $Y=y_j$, $c_i=\sum_j n_{ij}$.

| Name | Formula | Counting intuition |
|---|---|---|
| Joint | $p(x_i,y_j)=n_{ij}/N$ | fraction of all trials in cell $(i,j)$ |
| Marginal (**sum rule**) | $p(x_i)=\sum_j p(x_i,y_j) = c_i/N$ | add up the column |
| Conditional | $p(y_j\mid x_i)=n_{ij}/c_i$ | restrict attention to column $i$ |
| **Product rule** | $p(x,y)=p(y\mid x)\,p(x)$ | $\frac{n_{ij}}{N}=\frac{n_{ij}}{c_i}\cdot\frac{c_i}{N}$ |

**Everything in probability follows from sum rule + product rule.**

### Continuous variables
- Density $p(x)$: $P(x\in(a,b))=\int_a^b p(x)\,dx$, $p(x)\ge 0$, $\int p(x)dx=1$.
- Cumulative: $P(z)=\int_{-\infty}^z p(x)dx$, so $p = dP/dz$.
- **Change of variables** $x=g(y)$: probability mass is conserved, $p_x(x)\,dx = p_y(y)\,dy$, so $p_y(y)=p_x(g(y))\,|g'(y)|$.

### Bayes' theorem
From the product rule and symmetry $p(x,y)=p(y,x)$:

$$p(y\mid x)=\frac{p(x\mid y)\,p(y)}{p(x)},\qquad p(x)=\sum_y p(x\mid y)p(y)$$

| Term | Name | Reads as |
|---|---|---|
| $p(y)$ | **prior** | belief about $y$ *before* seeing $x$ |
| $p(x\mid y)$ | **likelihood** | how likely the observation is if $y$ were true |
| $p(x)$ | **evidence** | normaliser; just makes the posterior sum to 1 |
| $p(y\mid x)$ | **posterior** | belief about $y$ *after* seeing $x$ |

Mnemonic: **posterior ∝ likelihood × prior**. Bayes' rule is the single formula behind MAP, Bayesian regression, generative classifiers, GMM responsibilities and model comparison.

### Worked example: fruit in boxes (Bishop 1.9)
- Red box: 2 apples, 6 oranges. Blue box: 3 apples, 1 orange.
- Prior: $p(B=r)=4/10,\ p(B=b)=6/10$.
- Likelihoods: $p(F=o\mid r)=3/4$, $p(F=o\mid b)=1/4$, $p(F=a\mid r)=1/4$, $p(F=a\mid b)=3/4$.
- Evidence (sum rule): $p(F=o)=\tfrac34\cdot\tfrac4{10}+\tfrac14\cdot\tfrac6{10}=\tfrac{9}{20}$, $p(F=a)=\tfrac{11}{20}$.
- Posterior: $p(B=r\mid F=o)=\dfrac{\tfrac34\cdot\tfrac4{10}}{\tfrac9{20}}=\tfrac23$.

Seeing an orange **raised** the probability of "red box" from 0.4 to 0.67, because oranges are more common in the red box. That is Bayesian updating.

### Independence
$X \perp Y \iff p(x,y)=p(x)p(y) \iff p(x\mid y)=p(x)$. Knowing one tells you nothing about the other. (In the fruit example $F$ and $B$ are *not* independent.)

---

## 1.4 Expectation, variance, covariance

| Quantity | Definition | What it measures |
|---|---|---|
| Expectation | $\mathbb E[f]=\sum_x f(x)p(x)$ or $\int f(x)p(x)dx$ | average value of $f$ under $p$ |
| Sample estimate | $\mathbb E[f]\approx\frac1N\sum_n f(x_n)$ for $x_n\sim p$ | what we can actually compute from data |
| Conditional expectation | $\mathbb E[f\mid y]=\sum_x f(x)p(x\mid y)$ | average given $y$ |
| Variance | $\mathrm{var}[f]=\mathbb E[(f-\mathbb E f)^2]=\mathbb E[f^2]-\mathbb E[f]^2$ | spread around the mean |
| Covariance | $\mathrm{cov}[x,y]=\mathbb E[(x-\mathbb E x)(y-\mathbb E y)]=\mathbb E[xy]-\mathbb E[x]\mathbb E[y]$ | how $x$ and $y$ vary together |
| Covariance matrix (vectors) | $\mathrm{cov}[\mathbf x,\mathbf y]=\mathbb E[\mathbf x\mathbf y^T]-\mathbb E[\mathbf x]\mathbb E[\mathbf y]^T$ | $D\times D'$ matrix; $\mathrm{cov}[\mathbf x]\equiv\mathrm{cov}[\mathbf x,\mathbf x]$ |

Useful: $\mathbb E$ is linear ($\mathbb E[f+g]=\mathbb E f+\mathbb E g$, $\mathbb E[c]=c$).

**Independent ⇒ cov = 0** (since $\mathbb E[xy]=\mathbb E x\,\mathbb E y$). **The converse is false**: $x\sim U(-1,1)$, $y=x^2$ gives $\mathrm{cov}=\mathbb E[x^3]-0=0$ yet $y$ is a deterministic function of $x$. Covariance only sees *linear* dependence.

---

## 1.5 The Gaussian distribution

**Univariate**
$$\mathcal N(x\mid\mu,\sigma^2)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big),\qquad \mathbb E[x]=\mu,\ \mathrm{var}[x]=\sigma^2$$

Derivation tools used in the lecture: substitute $y=(x-\mu)/\sqrt{2}\sigma$; $\int e^{-y^2}dy=\sqrt\pi$; odd integrands vanish ($\int y e^{-y^2}dy=0$ gives the mean); differentiate $\int e^{-ax^2}dx=\sqrt{\pi/a}$ w.r.t. $a$ to get $\int x^2e^{-ax^2}dx$ (gives the variance).

**Multivariate** ($\mathbf x\in\mathbb R^D$)
$$\mathcal N(\mathbf x\mid\boldsymbol\mu,\Sigma)=\frac{1}{(2\pi)^{D/2}|\Sigma|^{1/2}}\exp\!\Big(-\tfrac12(\mathbf x-\boldsymbol\mu)^T\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\Big),\quad \mathbb E[\mathbf x]=\boldsymbol\mu,\ \mathrm{cov}[\mathbf x]=\Sigma$$

Normaliser comes from $\int e^{-\frac12 \mathbf x^T A\mathbf x}d\mathbf x=(2\pi)^{D/2}/|A|^{1/2}$.

**Why the Gaussian everywhere?** Sum of many small noises → Gaussian (CLT); it is closed under marginalising, conditioning and linear maps (Chapter 9); and its log is a *quadratic*, so maximising it becomes **least squares**.

Precision $\beta = 1/\sigma^2$ is often used instead of variance (so $\mathcal N(t\mid y,\beta^{-1})$).

---

## 1.6 Maximum likelihood (ML)

**Principle:** the best parameters $w$ are those that make the observed data most probable.
$$w_{ML}=\arg\max_w p(\mathcal D\mid w)$$

**i.i.d. assumption** (independent, identically distributed): $p(\mathcal D\mid w)=\prod_{i=1}^N p(x_i\mid w)$.

**Always take the log:** products of tiny numbers under/overflow; $\log$ is monotone so the argmax is unchanged and the product becomes a sum.
$$w_{ML}=\arg\max_w \sum_i \log p(x_i\mid w)\quad\Longleftrightarrow\quad \text{minimise error } E(w)=-\sum_i\log p(x_i\mid w)$$

**Recipe (used in every chapter):** write log-likelihood → differentiate w.r.t. each parameter → set to zero → solve.

### Example: Gaussian data
$\log p(\mathcal D\mid\mu,\sigma^2)=-\frac N2\log(2\pi\sigma^2)-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2$

- $\partial/\partial\mu=0\Rightarrow \sum_i(x_i-\mu)=0\Rightarrow \mu_{ML}=\frac1N\sum_i x_i$ (sample mean)
- $\partial/\partial\sigma^2=0\Rightarrow \sigma^2_{ML}=\frac1N\sum_i(x_i-\mu_{ML})^2$ (sample variance)

### Bias of ML estimators
Imagine drawing many datasets and averaging the estimator:
- $\mathbb E[\mu_{ML}]=\mu$ → **unbiased**.
- $\mathbb E[\sigma^2_{ML}]=\frac{N-1}{N}\sigma^2$ → **biased low**.

**Why** (Bishop Fig 1.15): the variance is measured around $\mu_{ML}$, which was itself fitted to *the same points*, so it sits closer to them than the true $\mu$ does; the spread looks smaller than it is. Fix: $\tilde\sigma^2=\frac{1}{N-1}\sum(x_i-\mu_{ML})^2$. Same mechanism causes **overfitting**: ML fits noise, and the effect shrinks as $N$ grows.

### Example: curve fitting via ML (the bridge to regression)
Model: $t = y(x,w)+\varepsilon$, $\varepsilon\sim\mathcal N(0,\beta^{-1})$, i.e. $p(t\mid x,w,\beta)=\mathcal N(t\mid y(x,w),\beta^{-1})$.

$$\log p(\mathbf t\mid\mathbf x,w,\beta)=\frac N2\log\beta-\frac N2\log 2\pi-\frac\beta2\sum_i\big(t_i-y(x_i,w)\big)^2$$

- Maximising over $w$ ⟺ minimising $\frac12\sum_i(t_i-y(x_i,w))^2$ → **Gaussian noise ⇒ sum-of-squares error**. This is the single most important equivalence in the course.
- $\frac{1}{\beta_{ML}}=\frac1N\sum_i(t_i-y(x_i,w_{ML}))^2$: the noise variance is the mean residual.
- Predictive distribution: $p(t'\mid x',w_{ML},\beta_{ML})=\mathcal N(t'\mid y(x',w_{ML}),\beta_{ML}^{-1})$.

---

## 1.7 Maximum a posteriori (MAP)

**Problem with ML:** it ignores anything we knew before seeing data, so it overfits when $N$ is small.

**MAP:** choose the most probable $w$ *given the data*:
$$w_{MAP}=\arg\max_w p(w\mid\mathcal D)=\arg\max_w p(\mathcal D\mid w)\,p(w)$$
(the denominator $p(\mathcal D)$ does not depend on $w$, so drop it.)

In log form: $w_{MAP}=\arg\min_w\big[-\log p(\mathcal D\mid w)-\log p(w)\big]$ = **ML error + a penalty from the prior**.

### Example: Gaussian prior ⇒ L2 regularisation
Prior $p(w\mid\alpha)=\prod_j\mathcal N(w_j\mid 0,\alpha^{-1})$, so $-\log p(w)=\frac\alpha2 w^Tw+\text{const}$.

$$w_{MAP}=\arg\min_w\ \frac\beta2\sum_i(t_i-y(x_i,w))^2+\frac\alpha2 w^Tw$$

Divide by $\beta$: this is ridge regression with $\lambda=\alpha/\beta$. **Regularisation = a prior that says "weights should be small."** Predictive: $\mathcal N(t'\mid y(x',w_{MAP}),\beta^{-1})$.

---

## 1.8 Bayesian prediction

ML and MAP are **point estimates** (one $w$). The Bayesian approach keeps the *whole posterior*:

$$p(w\mid\mathcal D)=\frac{p(\mathcal D\mid w)p(w)}{p(\mathcal D)},\qquad p(\mathcal D)=\int p(\mathcal D\mid w)p(w)\,dw$$

and predicts by **averaging over all plausible $w$, weighted by how plausible they are**:
$$p(x'\mid\mathcal D)=\int p(x'\mid w)\,p(w\mid\mathcal D)\,dw$$
For curve fitting: $p(t'\mid x',\mathbf x,\mathbf t)=\int p(t'\mid x',w)\,p(w\mid\mathbf x,\mathbf t)\,dw$.

**Subtle point:** even with i.i.d. data, $p(\mathcal D)\ne\prod_i p(x_i)$. Marginalising over the shared $w$ couples the points: seeing $x_1$ tells you about $w$, which tells you about $x_2$.

| | Advantages | Disadvantages |
|---|---|---|
| Bayesian | uses prior knowledge; predictive variance captures **both** target noise *and* uncertainty about $w$ | posterior usually intractable → approximate; priors often chosen for maths convenience, not belief |

### The three learning principles side by side

| Principle | What you compute | Output | Overfits? |
|---|---|---|---|
| **ML** | $\arg\max_w p(\mathcal D\mid w)$ | one $w$ | yes, for small $N$ |
| **MAP** | $\arg\max_w p(\mathcal D\mid w)p(w)$ | one $w$ (regularised) | less |
| **Bayesian** | $p(w\mid\mathcal D)$, then $\int p(\cdot\mid w)p(w\mid\mathcal D)dw$ | a *distribution* over predictions | least; gives error bars |

As $N\to\infty$ all three agree: the likelihood overwhelms the prior and the posterior collapses onto $w_{ML}$.

---

## 1.9 Code: ML estimate, its bias, and MAP for a Gaussian mean

```python
import numpy as np
rng = np.random.default_rng(0)

# --- ML for a Gaussian: closed form from setting d/dmu, d/dsigma2 of log-lik to 0
def gaussian_ml(x):
    mu = x.mean()
    sigma2_ml = ((x - mu) ** 2).mean()          # biased, divides by N
    sigma2_unbiased = ((x - mu) ** 2).sum() / (len(x) - 1)
    return mu, sigma2_ml, sigma2_unbiased

# --- Demonstrate the bias: E[sigma2_ml] = (N-1)/N * sigma2
N, true_sigma2 = 5, 4.0
est = np.array([gaussian_ml(rng.normal(0, np.sqrt(true_sigma2), N))[1] for _ in range(20000)])
print(est.mean(), (N - 1) / N * true_sigma2)   # ~3.2 vs 3.2

# --- MAP for the mean with prior mu ~ N(0, 1/alpha), known noise precision beta
def gaussian_mean_map(x, alpha, beta):
    # minimise beta/2 * sum (x_i - mu)^2 + alpha/2 * mu^2  ->  mu = beta*sum(x) / (beta*N + alpha)
    return beta * x.sum() / (beta * len(x) + alpha)

x = rng.normal(3.0, 1.0, 3)
print(x.mean(), gaussian_mean_map(x, alpha=1.0, beta=1.0))  # MAP is shrunk toward the prior mean 0
```

Read the MAP formula as a **weighted average of data and prior**: with $N$ large the data term wins; with $N$ small the prior pulls the estimate toward 0. That is regularisation.
