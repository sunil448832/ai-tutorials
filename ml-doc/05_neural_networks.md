# 5. Neural Networks: Adaptive Basis Functions, Universal Approximation, Losses, SGD, Backpropagation

> Source: Lectures 8.1 – 8.5 (Bishop 5.1 – 5.3). A neural network is the linear model of chapters 2 and 4 with one change: **the basis functions $\phi_j(x)$ are learned**. Everything about losses carries over unchanged.

---

## 5.1 From fixed to adaptive basis functions

Before: $y(x,w)=w^T\phi(x)$ (regression) or $f(w^T\phi(x))$ (classification), with $\phi$ fixed by hand. Problem: choosing $\phi$ is hard and suffers the curse of dimensionality.

**Neural network idea:** make each basis function itself a linear model followed by a nonlinearity, and learn its weights:
$$\phi_m(x)=h\big(w_m^{(1)T}x\big)=h\Big(\sum_{d=0}^Dw_{md}^{(1)}x_d\Big)\qquad(x_0=1)$$

**Two-layer network / MLP** (two layers of adaptive weights):
$$y_k(x,W^{(1)},W^{(2)})=h^{(2)}\Big(\underbrace{\sum_{m=0}^Mw_{km}^{(2)}\underbrace{h^{(1)}\Big(\underbrace{\sum_{d=0}^Dw_{md}^{(1)}x_d}_{a_m\ \text{activation}}\Big)}_{z_m\ \text{hidden unit}}}_{a_k}\Big)$$

Vocabulary: inputs $x_d$ → **activations** $a_m=\sum_dw_{md}x_d$ → **hidden units** $z_m=h(a_m)$ → output activations $a_k$ → outputs $y_k=h^{(2)}(a_k)$. "Number of layers" = number of layers of adaptive weights.

**Activation functions $h$** (Bishop Fig / lecture slide):

| $h(a)$ | Formula | Range | Note |
|---|---|---|---|
| logistic sigmoid | $\sigma(a)=\frac1{1+e^{-a}}$ | (0,1) | $\sigma'=\sigma(1-\sigma)$ |
| tanh | $\frac{e^a-e^{-a}}{e^a+e^{-a}}$ | (−1,1) | $\tanh'=1-\tanh^2$; zero-centred |
| ReLU | $\max(0,a)$ | $[0,\infty)$ | cheap; gives piecewise-linear nets |

**Why we need a nonlinearity:** without $h$, a composition of linear maps is linear: $W^{(2)}W^{(1)}x$ is just one matrix. The network would collapse to a linear model.

**Special cases as one-layer nets:** linear regression = one layer, identity output; $K$-class linear classification = one layer, softmax output.

### Architectures
- **Deep feed-forward:** $y=h^{(L)}\circ a^{(L)}\circ\dots\circ h^{(1)}\circ a^{(1)}(x)$.
- **Skip connections:** an edge jumping over layers (input → output directly).
- **Sparse connections + weight sharing** = convolution. A 1-D convolution is a matrix multiply with a *banded* weight matrix whose rows are shifted copies of the same $(w_1,w_2,w_3)$: this is a CNN (LeCun 1989).
- **General feed-forward:** each unit computes $z_m=h(\sum_jw_{mj}z_j)$ over *any* earlier units; the only rule is **no directed cycles**.

---

## 5.2 Universal approximation and why depth

**Theorem (universal approximators).** Let $f$ be any continuous function on a compact subset of $\mathbb R^D$, and $h$ any fixed non-polynomial analytic activation (sigmoid, tanh, …). For any $\epsilon>0$ there exist $M$, $W^{(1)}\in\mathbb R^{M\times D}$, $w^{(2)}\in\mathbb R^M$ with
$$|f(x)-y(x,W^{(1)},w^{(2)})|<\epsilon\quad\text{for all }x.$$
One hidden layer suffices *in principle*. **Caution:** smaller $\epsilon$ usually needs much larger $M$.

Bishop 5.3: a 2-layer net with 3 tanh units fits $x^2$, $\sin x$, $|x|$, step$(x)$ from 50 points; the dashed hidden-unit outputs show how three smooth bumps/steps add up.

**ReLU networks** compute **piecewise-linear** functions; more hidden units → more linear pieces (lecture: $M=3$ vs $M=20$).

**Why deep rather than wide:**
- Approximating an $L$-layer net with a shallower $L'<L$ net to accuracy $\epsilon$ typically needs a number of units that grows **exponentially** as $\epsilon\to0$.
- Expressive power of a ReLU net ≈ number of linear regions ≈ $\text{width}^{\,\text{depth}\cdot D}$: polynomial in width, **exponential in depth**.
- Parameter count ≈ $\text{width}^2\cdot\text{depth}$. For a fixed budget, depth buys far more regions than width.

Classification example (Bishop 5.4): 2 inputs, 2 tanh hidden units, sigmoid output already gives a curved boundary close to the Bayes-optimal one.

---

## 5.3 Choosing outputs and losses: let the likelihood decide

Rule: **pick the target distribution → it fixes the output activation and the loss** (negative log-likelihood). Nothing new to memorise; it is chapters 2 and 4 again.

| Task | Target distribution | Network predicts | Output activation | Loss $E(w)=-\ln p(\mathbf t\mid X,w)$ |
|---|---|---|---|---|
| Regression, $t\in\mathbb R$ | $\mathcal N(t\mid y(x,w),\beta^{-1})$ | the mean | identity $y=a^{out}$ | $\frac12\sum_n(y(x_n,w)-t_n)^2$ (sum of squares) |
| Binary classification, $t\in\{0,1\}$ | Bernoulli $y^t(1-y)^{1-t}$ | $p(t=1\mid x)$ | sigmoid $y=\sigma(a^{out})$ | $-\sum_n[t_n\ln y_n+(1-t_n)\ln(1-y_n)]$ (cross-entropy) |
| $K$-class, one-hot $t$ | categorical $\prod_ky_k^{t_k}$ | $p(C_k\mid x)$ for all $k$ | softmax $y_k=\frac{e^{a_k}}{\sum_je^{a_j}}$ | $-\sum_n\sum_kt_{nk}\ln y_k(x_n,w)$ (multi-class cross-entropy) |

For $K$ independent binary outputs use $K$ sigmoids and sum the binary cross-entropies.

---

## 5.4 Training: gradient descent vs stochastic gradient descent

$w^*=\arg\min E(w)$. **$E$ is not convex** in $w$ (Bishop 5.5): many local minima, saddle points, and symmetric equivalent minima (permuting hidden units, flipping signs with tanh → $2^MM!$ copies). We settle for a good local minimum.

**Gradient descent:** $w^{(\tau+1)}=w^{(\tau)}-\eta\nabla E(w^{(\tau)})$ using the full dataset. Gets stuck wherever $\nabla E=0$.

**SGD** with $E=\sum_nE_n$: $w^{(\tau+1)}=w^{(\tau)}-\eta\nabla E_n(w^{(\tau)})$ for a random $n$ (or a **minibatch** sum $\sum_{i\in\mathcal B}\nabla E_i$).

Why SGD wins for neural nets:
1. **Cheap:** one gradient per step instead of $N$.
2. **Redundancy:** early in training all $\nabla E_n$ point roughly the same way; computing all $N$ is wasted work.
3. **Escapes local minima:** $\nabla E(w)=0$ does **not** imply $\nabla E_n(w)=0$, so the noise kicks you out of shallow minima.
4. Converges to a *neighbourhood* of a minimum (it jitters); shrink $\eta$ over time (**learning-rate schedule**).

Learning rate: too small → slow; too large → oscillates/diverges.

**Random restarts** (Bishop 5.10): train from many random $w^{(0)}$; test error varies between runs, so report the spread, not one number. The plot of test error vs #hidden units shows both the uncertainty from local minima and the size trade-off.

---

## 5.5 Error backpropagation

Goal: compute $\partial E_n/\partial w_{ji}$ for *every* weight efficiently. Tool: the **multi-dimensional chain rule**: if $f$ depends on $x$ only through $g_1(x),\dots,g_D(x)$ then $\frac{\partial f}{\partial x}=\sum_d\frac{\partial f}{\partial g_d}\frac{\partial g_d}{\partial x}$.

Notation for a general feed-forward net (drop layer indices; $i\to j\to k$ are successive units):
$$a_j=\sum_iw_{ji}z_i,\qquad z_j=h(a_j)$$

**Step 1 – a weight only affects $E_n$ through its activation:**
$$\frac{\partial E_n}{\partial w_{ji}}=\frac{\partial E_n}{\partial a_j}\frac{\partial a_j}{\partial w_{ji}}=\delta_j\,z_i,\qquad\delta_j\equiv\frac{\partial E_n}{\partial a_j}\ \text{("node error")}$$
So **gradient = (error at the output end of the edge) × (signal at the input end)**. Same structure as $(y_n-t_n)\phi_n$ in chapters 2 and 4.

**Step 2 – output units.** For the matched loss/activation pairs of 5.3 the error is simply
$$\delta_k=y_k-t_k$$
(regression with identity output; *and* softmax with cross-entropy; *and* sigmoid with binary cross-entropy. The cancellation seen in logistic regression happens every time.)

**Step 3 – hidden units** (chain rule through all units $k$ that $j$ feeds into):
$$\delta_j=\frac{\partial E_n}{\partial a_j}=\sum_k\frac{\partial E_n}{\partial a_k}\frac{\partial a_k}{\partial a_j}=\sum_k\delta_k\,w_{kj}\,h'(a_j)\quad\Rightarrow\quad\boxed{\delta_j=h'(a_j)\sum_kw_{kj}\delta_k}$$
(because $a_k=\sum_jw_{kj}h(a_j)$). Errors flow **backwards** along the same weights that carried signals forwards. With skip connections, $k$ ranges over *all* units downstream of $j$.

**Algorithm for one data point:**
1. **Forward pass:** compute all $a_j,z_j$ (and the outputs $y_k$).
2. $\delta_k=y_k-t_k$ for outputs.
3. **Backward pass:** $\delta_j=h'(a_j)\sum_kw_{kj}\delta_k$, layer by layer toward the input.
4. Gradients: $\partial E_n/\partial w_{ji}=\delta_jz_i$. Update $w_{ji}\leftarrow w_{ji}-\eta\,\delta_jz_i$.
Cost: $O(\text{number of weights})$, same as a forward pass; naive finite differences would cost $O((\text{number of weights})^2)$.

**Example: 2-layer regression net with tanh hidden units** (Bishop 5.3.2):
$h'(a)=1-\tanh^2(a)=1-z_j^2$, so
$$\delta_k=y_k-t_k,\qquad\delta_j=(1-z_j^2)\sum_{k=1}^Kw_{kj}^{(2)}\delta_k,\qquad\frac{\partial E_n}{\partial w_{ji}^{(1)}}=\delta_jx_i,\quad\frac{\partial E_n}{\partial w_{kj}^{(2)}}=\delta_kz_j$$

---

## 5.6 Code: a two-layer MLP with backprop and minibatch SGD (NumPy)

```python
import numpy as np
rng = np.random.default_rng(0)

class MLP:
    """One hidden layer (tanh), output = identity (regression) or softmax (classification)."""
    def __init__(self, D, M, K, task="regression"):
        self.W1 = rng.normal(0, 1 / np.sqrt(D), (M, D + 1))   # includes bias column (x_0 = 1)
        self.W2 = rng.normal(0, 1 / np.sqrt(M), (K, M + 1))   # includes bias column (z_0 = 1)
        self.task = task

    def forward(self, X):
        Xb = np.c_[np.ones(len(X)), X]                        # N x (D+1)
        a1 = Xb @ self.W1.T                                   # activations of hidden units
        z = np.tanh(a1)                                       # hidden units
        zb = np.c_[np.ones(len(X)), z]
        a2 = zb @ self.W2.T                                   # output activations
        if self.task == "regression":
            y = a2                                            # identity output
        else:
            a2 = a2 - a2.max(1, keepdims=True)                # softmax (stabilised)
            y = np.exp(a2) / np.exp(a2).sum(1, keepdims=True)
        return Xb, zb, y

    def backward(self, Xb, zb, y, T):
        N = len(T)
        delta_k = (y - T) / N                                 # output error: y - t  (both losses!)
        gW2 = delta_k.T @ zb                                  # dE/dw_kj = delta_k z_j
        delta_j = (1 - zb[:, 1:] ** 2) * (delta_k @ self.W2[:, 1:])   # h'(a_j) * sum_k w_kj delta_k
        gW1 = delta_j.T @ Xb                                  # dE/dw_ji = delta_j x_i
        return gW1, gW2

    def loss(self, y, T):
        if self.task == "regression":
            return 0.5 * np.sum((y - T) ** 2) / len(T)
        return -np.sum(T * np.log(y + 1e-12)) / len(T)

    def fit(self, X, T, eta=0.05, epochs=500, batch=16):
        for ep in range(epochs):
            for idx in np.array_split(rng.permutation(len(X)), max(1, len(X) // batch)):
                Xb, zb, y = self.forward(X[idx])
                gW1, gW2 = self.backward(Xb, zb, y, T[idx])
                self.W1 -= eta * gW1; self.W2 -= eta * gW2    # SGD step
        return self

# gradient check: backprop vs finite differences (always do this once when you implement backprop)
net = MLP(D=2, M=5, K=1); X = rng.normal(size=(7, 2)); T = rng.normal(size=(7, 1))
Xb, zb, y = net.forward(X); gW1, _ = net.backward(Xb, zb, y, T)
eps = 1e-6; i, j = 2, 1; W = net.W1.copy()
net.W1[i, j] = W[i, j] + eps; lp = net.loss(net.forward(X)[2], T)
net.W1[i, j] = W[i, j] - eps; lm = net.loss(net.forward(X)[2], T); net.W1 = W
print("backprop", gW1[i, j], " finite diff", (lp - lm) / (2 * eps))

# regression demo: learn sin(2 pi x)
x = rng.uniform(0, 1, (200, 1)); t = np.sin(2 * np.pi * x) + rng.normal(0, 0.1, (200, 1))
net = MLP(D=1, M=10, K=1).fit(x, t, eta=0.1, epochs=2000)
print("train MSE", net.loss(net.forward(x)[2], t))

# classification demo: XOR-like data with softmax output
Xc = rng.uniform(-1, 1, (400, 2)); tc = ((Xc[:, 0] * Xc[:, 1]) > 0).astype(int)
Tc = np.eye(2)[tc]
clf = MLP(D=2, M=8, K=2, task="classification").fit(Xc, Tc, eta=0.1, epochs=1000)
print("XOR accuracy", np.mean(clf.forward(Xc)[2].argmax(1) == tc))
```

The gradient check should agree to ~6 decimal places. XOR is the classic problem a perceptron cannot solve and a 2-layer net can.
