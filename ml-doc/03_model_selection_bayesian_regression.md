# 3. Model Selection, Bias–Variance, Bayesian Linear Regression, Model Evidence

> Source: Lectures 4.1 – 5.3 (Bishop 1.3, 1.5.5, 3.2 – 3.5). Two questions: *how do I estimate performance on unseen data?* and *how do I choose hyperparameters like $M$ and $\lambda$?* Answers: by splitting data (frequentist) or by integrating over $w$ (Bayesian).

---

## 3.1 Train / validation / test, cross-validation

**Two questions:** (1) how good will the model be on unknown data? (2) which hyperparameters ($M,\lambda,\alpha,\dots$) are best?

**Split the data in three:**

| Set | Share | Used for | Rule |
|---|---|---|---|
| Training $\mathcal D_{train}$ | ≈80 % | fit $w^*$ by minimising the error | |
| Validation $\mathcal D_{val}$ | ≈10 % | estimate test error for each hyperparameter choice; pick the best | part of model selection |
| Test $\mathcal D_{test}$ | ≈10 % | **final** generalisation estimate | **never** used in any selection step, or the estimate is optimistic |

### K-fold cross-validation (small datasets)
Split $\mathcal D$ into $K$ folds. For $k=1..K$: train on $K-1$ folds, validate on fold $k$ → model $\hat y^{k}$. With indexing function $\kappa(i)$ = fold of point $i$:
$$CV(\hat y)=\frac1N\sum_{i=1}^N E\big(\hat y^{\kappa(i)}(x_i),\,t_i\big)$$
Every point is validated exactly once. $K=N$ is **leave-one-out**.

- Hyperparameter choice: $\alpha^*=\arg\min_\alpha CV(\hat y_\alpha)$. A grid of 2 values of $\alpha$ × 3 values of $\beta$ costs $6K$ training runs. Cost grows multiplicatively.
- After selecting, **retrain on all $K$ folds** with $\alpha^*$, then evaluate on the held-out test set.
- **Nested CV:** an outer CV loop for test-error estimation, an inner CV loop for hyperparameter selection, so selection never sees the outer test fold.

---

## 3.2 Expected loss and the bias–variance decomposition

### What is the best possible regressor?
Squared loss $L=(t-y(x))^2$, expected loss over the true joint $p(x,t)$:
$$\mathbb E[L]=\iint\big(y(x)-t\big)^2p(x,t)\,dx\,dt$$
Adding and subtracting $\mathbb E[t\mid x]$ inside the square and expanding (cross term vanishes):
$$\mathbb E[L]=\underbrace{\int\big(y(x)-\mathbb E[t\mid x]\big)^2p(x)dx}_{\text{how far }y\text{ is from the best answer}}+\underbrace{\int\mathrm{var}[t\mid x]\,p(x)dx}_{\text{noise: irreducible}}$$
The optimal regressor is the **conditional mean** $y^*(x)=\mathbb E[t\mid x]$ (for $t=\sin2\pi x+\varepsilon$ that is $\sin2\pi x$). The second term is the floor nobody can beat.

### Frequentist view of a learning algorithm
We only see one finite dataset $\mathcal D$, giving $y_{\mathcal D}(x)$. Judge the *algorithm* by averaging over datasets: $\mathbb E_{\mathcal D}[(y_{\mathcal D}(x)-\mathbb E[t\mid x])^2]$. Add and subtract $\mathbb E_{\mathcal D}[y_{\mathcal D}(x)]$:

$$\mathbb E_{\mathcal D}\big[(y_{\mathcal D}-h)^2\big]=\underbrace{\big(\mathbb E_{\mathcal D}[y_{\mathcal D}(x)]-h(x)\big)^2}_{\text{bias}^2}+\underbrace{\mathbb E_{\mathcal D}\big[(y_{\mathcal D}(x)-\mathbb E_{\mathcal D}[y_{\mathcal D}(x)])^2\big]}_{\text{variance}}\qquad(h=\mathbb E[t\mid x])$$

$$\boxed{\text{expected loss}=\text{bias}^2+\text{variance}+\text{noise}}$$

| Term | Meaning | Analogy (archery) |
|---|---|---|
| **Bias** | the *average* model (over datasets) is wrong: too rigid | arrows cluster but off-centre |
| **Variance** | the model changes a lot from dataset to dataset: too flexible, fits noise | arrows scattered around the centre |
| **Noise** | randomness in $t$ itself | the target wobbles |

**Example (Bishop 3.5–3.6):** $L=100$ datasets of $N=25$ points, 24 Gaussian basis functions, ridge with $\lambda$.
- large $\lambda$ ($\ln\lambda=2.6$): all fits nearly identical and flat → **low variance, high bias**.
- small $\lambda$ ($\ln\lambda=-2.4$): each fit wiggles differently; their *average* is excellent → **high variance, low bias**.
- Test error is minimised at intermediate $\lambda$, where bias² + variance is smallest. This **is** the over/underfitting trade-off in formulas.

Estimating from $L$ datasets: $\bar y(x)=\frac1L\sum_l y^{(l)}(x)$, bias² $\approx\frac1N\sum_n(\bar y(x_n)-h(x_n))^2$, variance $\approx\frac1N\sum_n\frac1L\sum_l(y^{(l)}(x_n)-\bar y(x_n))^2$.

**Practical catch:** you do not want to split your one dataset into $L$ pieces (less data → more overfitting and a *different* optimal complexity). Keep all the data and go Bayesian instead.

---

## 3.3 Bayesian linear regression: the posterior

Model: likelihood $p(\mathbf t\mid X,w,\beta)=\prod_n\mathcal N(t_n\mid w^T\phi(x_n),\beta^{-1})=\mathcal N(\mathbf t\mid\Phi w,\beta^{-1}I)$.

**Conjugate prior** (Gaussian prior × Gaussian likelihood = Gaussian posterior, so the maths stays closed): $p(w)=\mathcal N(w\mid m_0,S_0)$.

Posterior (complete the square in the exponent; Bishop 2.116):
$$p(w\mid\mathbf t,X)=\mathcal N(w\mid m_N,S_N),\qquad S_N^{-1}=S_0^{-1}+\beta\Phi^T\Phi,\qquad m_N=S_N\big(S_0^{-1}m_0+\beta\Phi^T\mathbf t\big)$$

Read: **precisions add** (prior precision + data precision); the mean is a precision-weighted combination of prior mean and data. $w_{MAP}=m_N$ (mode = mean for a Gaussian).

**Simple zero-mean isotropic prior** $p(w\mid\alpha)=\mathcal N(w\mid0,\alpha^{-1}I)$:
$$S_N^{-1}=\alpha I+\beta\Phi^T\Phi,\qquad m_N=\beta S_N\Phi^T\mathbf t=\big(\tfrac\alpha\beta I+\Phi^T\Phi\big)^{-1}\Phi^T\mathbf t$$
That is exactly ridge regression with $\lambda=\alpha/\beta$.

**Limiting cases (sanity checks you can derive, not memorise):**

| Case | $m_N$ | $S_N$ | Meaning |
|---|---|---|---|
| $\alpha\to0$ (infinitely broad prior) | $(\Phi^T\Phi)^{-1}\Phi^T\mathbf t=w_{ML}$ | | no prior information → ML |
| $\alpha\to\infty$ (infinitely narrow prior) | $0$ | $0$ | prior dominates → $w=0$ with certainty |
| $N\to\infty$ | $w_{ML}$ | $0$ | data dominates; Bayesian = MAP = ML |

---

## 3.4 Sequential Bayesian learning

Because the posterior is again a Gaussian, **today's posterior is tomorrow's prior**:
$$p(w\mid\mathcal D_{1..N})\propto p(t_N\mid x_N,w)\,p(w\mid\mathcal D_{1..N-1})$$

Bishop Fig 3.7 ($y=w_0+w_1x$, true $(a_0,a_1)=(-0.3,0.5)$, noise 0.2, prior $\alpha=2$):

| After | Likelihood of new point (in $w$-space) | Posterior |
|---|---|---|
| 0 points | — | broad circle (prior) |
| 1 point | a diagonal band (all lines through that point) | prior ∩ band: an elongated blob |
| 2 points | another band | intersection shrinks |
| 20 points | | tight peak at the true $(a_0,a_1)$ |

Sampling $w$ from the posterior and plotting $y(x,w)$ gives a fan of lines that narrows as data arrives. Order of data does not matter for the final posterior (i.i.d.).

---

## 3.5 Bayesian predictive distribution

Average the likelihood of a new target over the posterior:
$$p(t'\mid x',X,\mathbf t,\alpha,\beta)=\int p(t'\mid x',w,\beta)\,p(w\mid X,\mathbf t,\alpha,\beta)\,dw=\mathcal N\big(t'\mid m_N^T\phi(x'),\ \sigma_N^2(x')\big)$$
$$\sigma_N^2(x')=\underbrace{\frac1\beta}_{\text{noise in }t}+\underbrace{\phi(x')^TS_N\phi(x')}_{\text{uncertainty about }w}$$

Two properties you can *see* in Bishop Fig 3.8–3.9 (sinusoid, 9 Gaussian bases):
1. **Error bars are small near data points and large away from them** (with local basis functions).
2. **The second term shrinks as $N$ grows**; $\sigma_N^2\to1/\beta$, leaving only the irreducible noise.

ML/MAP would give a *constant* error bar $1/\beta$ everywhere; only the Bayesian treatment says "I am unsure where I have no data."

---

## 3.6 The equivalent kernel (predictions as weighted sums of targets)

Plug $m_N=\beta S_N\Phi^T\mathbf t$ into the predictive mean:
$$y(x',m_N)=\phi(x')^Tm_N=\sum_{n=1}^N\underbrace{\beta\,\phi(x')^TS_N\phi(x_n)}_{k(x',x_n)}\,t_n$$
So the prediction is a **weighted average of training targets**, with weights $k(x',x_n)$ called the **equivalent kernel** (a *smoother*). For Gaussian bases, $k$ is localised: training points near $x'$ contribute most (Bishop 3.10).

Also $\mathrm{cov}[y(x_1),y(x_2)]=\phi(x_1)^TS_N\phi(x_2)=\beta^{-1}k(x_1,x_2)$: predictions at nearby points are correlated.

**Why this matters:** it shows that a model defined by *basis functions and weights* can be rewritten purely in terms of a *kernel on the training points*. That is the seed of kernel methods and Gaussian processes (chapters 8–9).

---

## 3.7 Bayesian model comparison

Models $\mathcal M_1,\dots,\mathcal M_L$ (e.g. polynomial orders) with priors $p(\mathcal M_i)$. Apply Bayes at the *model* level:
$$p(\mathcal M_i\mid\mathcal D)\propto p(\mathcal D\mid\mathcal M_i)\,p(\mathcal M_i)$$

- Full Bayesian prediction is a **mixture over models**: $p(t'\mid x',\mathcal D)=\sum_i p(t'\mid x',\mathcal D,\mathcal M_i)\,p(\mathcal M_i\mid\mathcal D)$.
- Approximation (**model selection**): use only $\mathcal M^*=\arg\max_i p(\mathcal M_i\mid\mathcal D)$.
- Comparing two models: $\frac{p(\mathcal M_1\mid\mathcal D)}{p(\mathcal M_2\mid\mathcal D)}=\frac{p(\mathcal M_1)}{p(\mathcal M_2)}\cdot\underbrace{\frac{p(\mathcal D\mid\mathcal M_1)}{p(\mathcal D\mid\mathcal M_2)}}_{\text{Bayes factor}}$. With equal priors only the Bayes factor matters.

**Model evidence / marginal likelihood:** $p(\mathcal D\mid\mathcal M_i)=\int p(\mathcal D\mid w,\mathcal M_i)\,p(w\mid\mathcal M_i)\,dw$. It is the normaliser of the posterior over $w$, and it is the probability the model assigns to the data *before seeing* $w$.

### Why evidence prefers medium complexity (automatic Occam's razor)
One parameter, flat prior of width $\Delta w_{prior}$, posterior peaked at $w_{MAP}$ with width $\Delta w_{post}$:
$$p(\mathcal D\mid\mathcal M)\approx p(\mathcal D\mid w_{MAP},\mathcal M)\cdot\frac{\Delta w_{post}}{\Delta w_{prior}}\quad\Rightarrow\quad\ln p(\mathcal D\mid\mathcal M)\approx\underbrace{\ln p(\mathcal D\mid w_{MAP})}_{\text{fit}}+\underbrace{M\ln\frac{\Delta w_{post}}{\Delta w_{prior}}}_{<0:\ \text{complexity penalty}}$$
($M$ parameters each pay the penalty.) A complex model fits better (first term ↑) but its posterior is much narrower than its prior (second term more negative). The trade-off peaks at *medium* complexity.

Second intuition (Bishop 3.13): a simple model can only generate a narrow range of datasets, so it puts high probability on each; a complex model spreads its probability over many possible datasets, so it puts *low* probability on any particular one. Since $\int p(\mathcal D\mid\mathcal M)d\mathcal D=1$, the medium model wins on a typical dataset $\mathcal D_0$.

For the polynomial example, the evidence is maximised at $M=3$ (Bishop 3.14), the same order that looks right by eye and by test error, *without using a validation set*.

---

## 3.8 Evidence approximation / empirical Bayes

Full Bayesian treatment would also integrate over $\alpha,\beta$:
$p(\mathbf t\mid X)=\iiint p(\mathbf t\mid X,w,\beta)p(w\mid\alpha)p(\alpha,\beta)\,dw\,d\alpha\,d\beta$ — intractable.

**Empirical Bayes (type-II ML):** assume the posterior over $(\alpha,\beta)$ is sharply peaked, so
$$p(\mathbf t\mid X)\approx p(\mathbf t\mid X,\hat\alpha,\hat\beta),\qquad(\hat\alpha,\hat\beta)=\arg\max_{\alpha,\beta}p(\mathbf t\mid X,\alpha,\beta)$$
i.e. **set hyperparameters by maximising the marginal likelihood** (with $w$ integrated out). Predictions then use $p(t'\mid x',\mathbf t,X,\hat\alpha,\hat\beta)$. This is how regularisation strength can be learned from the training data alone. Gaussian processes (chapter 9) use the same trick for kernel parameters.

---

## 3.9 Code: K-fold CV, Bayesian linear regression, evidence

```python
import numpy as np
rng = np.random.default_rng(1)

def gaussian_features(x, centres, s=0.1):      # phi_0 = 1, phi_j = exp(-(x-mu_j)^2 / 2s^2)
    Phi = np.exp(-(x[:, None] - centres[None, :]) ** 2 / (2 * s ** 2))
    return np.hstack([np.ones((len(x), 1)), Phi])

def kfold_cv_error(x, t, fit, predict, K=5):
    idx = rng.permutation(len(x)); folds = np.array_split(idx, K); err = 0.0
    for k in range(K):
        val = folds[k]; tr = np.concatenate([folds[j] for j in range(K) if j != k])
        w = fit(x[tr], t[tr])
        err += np.sum((predict(x[val], w) - t[val]) ** 2)
    return err / len(x)

class BayesianLinearRegression:
    def __init__(self, alpha, beta, centres):
        self.alpha, self.beta, self.c = alpha, beta, centres
    def fit(self, x, t):
        Phi = gaussian_features(x, self.c); M = Phi.shape[1]
        self.S_N = np.linalg.inv(self.alpha * np.eye(M) + self.beta * Phi.T @ Phi)   # S_N^-1 = alpha I + beta Phi^T Phi
        self.m_N = self.beta * self.S_N @ Phi.T @ t                                   # m_N = beta S_N Phi^T t
        self.Phi, self.t = Phi, t
        return self
    def predict(self, x):                                   # predictive mean and variance
        Phi = gaussian_features(x, self.c)
        mean = Phi @ self.m_N
        var = 1 / self.beta + np.einsum('nm,mk,nk->n', Phi, self.S_N, Phi)           # 1/beta + phi^T S_N phi
        return mean, var
    def log_evidence(self):                                 # ln p(t | X, alpha, beta), Bishop 3.86
        Phi, t, m, N, M = self.Phi, self.t, self.m_N, len(self.t), self.m_N.size
        A = self.alpha * np.eye(M) + self.beta * Phi.T @ Phi
        E = self.beta / 2 * np.sum((t - Phi @ m) ** 2) + self.alpha / 2 * m @ m
        return M / 2 * np.log(self.alpha) + N / 2 * np.log(self.beta) - E \
               - 0.5 * np.linalg.slogdet(A)[1] - N / 2 * np.log(2 * np.pi)

x = rng.uniform(0, 1, 25); t = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 25)
centres = np.linspace(0, 1, 9)

# (a) choose alpha by cross-validation
for alpha in [1e-3, 1e-1, 1, 10]:
    cv = kfold_cv_error(x, t,
        fit=lambda xs, ts: BayesianLinearRegression(alpha, 25, centres).fit(xs, ts),
        predict=lambda xs, m: m.predict(xs)[0])
    print(f"alpha={alpha:<6} CV mse={cv:.3f}  log-evidence={BayesianLinearRegression(alpha,25,centres).fit(x,t).log_evidence():.1f}")

# (b) predictive error bars: small near data, large far away
model = BayesianLinearRegression(1e-1, 25, centres).fit(x, t)
mean, var = model.predict(np.array([0.5, 1.5]))
print("std at x=0.5 (inside data):", np.sqrt(var[0]), " at x=1.5 (outside):", np.sqrt(var[1]))
```

Both CV error and log-evidence should point to a similar $\alpha$; the evidence does it without ever holding out data.
