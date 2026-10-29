# ML 1 Cheat Sheet

## Probability
- Sum rule $p(x)=\sum_yp(x,y)$; product rule $p(x,y)=p(y\mid x)p(x)$; Bayes $p(y\mid x)=\frac{p(x\mid y)p(y)}{p(x)}$ (posterior ∝ likelihood × prior).
- $\mathbb E[f]=\sum f(x)p(x)$; $\mathrm{var}[f]=\mathbb E[f^2]-\mathbb E[f]^2$; $\mathrm{cov}[x,y]=\mathbb E[xy]-\mathbb E x\mathbb E y$; independent ⇒ cov 0 (not conversely).
- $\mathcal N(x\mid\mu,\sigma^2)=\frac1{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/2\sigma^2}$; $\mathcal N(\mathbf x\mid\mu,\Sigma)=\frac{1}{(2\pi)^{D/2}|\Sigma|^{1/2}}e^{-\frac12(\mathbf x-\mu)^T\Sigma^{-1}(\mathbf x-\mu)}$; precision $\beta=1/\sigma^2$.
- Gaussian ML: $\mu_{ML}=\bar x$, $\sigma^2_{ML}=\frac1N\sum(x_i-\bar x)^2$, $\mathbb E[\sigma^2_{ML}]=\frac{N-1}N\sigma^2$ (biased).
- Joint Gaussian blocks: marginal $\mathcal N(\mu_1,\Sigma_{11})$; conditional $\mu_{1|2}=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2)$, $\Sigma_{1|2}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$; $x+y\sim\mathcal N(\mu+\mu',\Sigma+\Sigma')$; sample via $y=\mu+Lz$, $\Sigma=LL^T$.

## Three learning principles
| | Objective | Result |
|---|---|---|
| ML | $\max_w p(\mathcal D\mid w)$ | point estimate; overfits small $N$ |
| MAP | $\max_w p(\mathcal D\mid w)p(w)$ | ML + regulariser ($-\ln$ prior); Gaussian prior ⇒ $\frac\lambda2w^Tw$, $\lambda=\alpha/\beta$ |
| Bayesian | $p(w\mid\mathcal D)$, predict $\int p(t'\mid x',w)p(w\mid\mathcal D)dw$ | distribution; error bars; evidence for model selection |

## Likelihood ⇒ loss ⇒ output activation
| Target | Distribution | Loss | Output | Output error $\delta$ |
|---|---|---|---|---|
| real | Gaussian | $\frac12\sum(y-t)^2$ | identity | $y-t$ |
| binary | Bernoulli | $-\sum[t\ln y+(1-t)\ln(1-y)]$ | sigmoid $\sigma(a)=\frac1{1+e^{-a}}$ | $y-t$ |
| $K$-class one-hot | categorical | $-\sum_n\sum_kt_{nk}\ln y_k$ | softmax $\frac{e^{a_k}}{\sum_je^{a_j}}$ | $y_k-t_k$ |

Gradient of all of them w.r.t. linear weights: $\sum_n(y_n-t_n)\phi_n$. $\sigma'=\sigma(1-\sigma)$, $\tanh'=1-\tanh^2$.

## Linear regression
- $y=w^T\phi(x)$, $\Phi_{nj}=\phi_j(x_n)$. $w_{ML}=(\Phi^T\Phi)^{-1}\Phi^Tt$; $1/\beta_{ML}=\frac1N\sum(t_n-w^T\phi_n)^2$.
- Ridge: $w=(\lambda I+\Phi^T\Phi)^{-1}\Phi^Tt$. Lasso ($q=1$) ⇒ sparse. SGD: $w\leftarrow w+\eta(t_n-w^T\phi_n)\phi_n$.
- Bayesian: prior $\mathcal N(0,\alpha^{-1}I)$ ⇒ $S_N^{-1}=\alpha I+\beta\Phi^T\Phi$, $m_N=\beta S_N\Phi^Tt$; predictive $\mathcal N(m_N^T\phi(x'),\ \beta^{-1}+\phi(x')^TS_N\phi(x'))$.
- Equivalent kernel $y(x')=\sum_nk(x',x_n)t_n$, $k=\beta\phi(x')^TS_N\phi(x_n)$.
- Expected loss $=\text{bias}^2+\text{variance}+\text{noise}$; optimal regressor $\mathbb E[t\mid x]$.
- Evidence $p(\mathcal D\mid\mathcal M)=\int p(\mathcal D\mid w)p(w)dw\approx p(\mathcal D\mid w_{MAP})\big(\frac{\Delta w_{post}}{\Delta w_{prior}}\big)^M$ → prefers medium complexity. Empirical Bayes: $\hat\alpha,\hat\beta=\arg\max p(t\mid X,\alpha,\beta)$.
- CV: $CV=\frac1N\sum_iE(\hat y^{\kappa(i)}(x_i),t_i)$; test set never used for selection; nested CV.

## Classification
- Minimise misclassification: pick $\arg\max_kp(C_k\mid x)$. With loss matrix: $\arg\min_j\sum_kL_{kj}p(C_k\mid x)$.
- Generative 2-class: $p(C_1\mid x)=\sigma(a)$, $a=\ln\frac{p(x\mid C_1)p(C_1)}{p(x\mid C_2)p(C_2)}$; $K$-class: softmax of $a_k=\ln p(x\mid C_k)p(C_k)$.
- LDA (shared $\Sigma$): $w=\Sigma^{-1}(\mu_1-\mu_2)$, $w_0=-\frac12\mu_1^T\Sigma^{-1}\mu_1+\frac12\mu_2^T\Sigma^{-1}\mu_2+\ln\frac{p(C_1)}{p(C_2)}$; ML: $q=N_1/N$, class means, $\Sigma=\frac{N_1}NS_1+\frac{N_2}NS_2$. Different $\Sigma_k$ ⇒ quadratic (QDA).
- Naive Bayes: $p(x\mid C_k)=\prod_i\mu_{ki}^{x_i}(1-\mu_{ki})^{1-x_i}$.
- Hyperplane $y=w^Tx+w_0$: $w\perp$ boundary; distance of $x$ = $y(x)/\|w\|$; origin distance $-w_0/\|w\|$.
- Least-squares classification: outliers, masking, non-probabilities. Perceptron: $E_P=-\sum_{n\in\mathcal M}w^T\phi_nt_n$, $w\leftarrow w+\eta\phi_nt_n$; converges iff separable.
- Logistic regression: $y=\sigma(w^T\phi)$, convex cross-entropy, $\nabla E=\Phi^T(y-t)$, $H=\Phi^TR\Phi$, $R=\mathrm{diag}(y_n(1-y_n))$; Newton: $w\leftarrow w-H^{-1}\nabla E$ = IRLS $(\Phi^TR\Phi)^{-1}\Phi^TRz$, $z=\Phi w-R^{-1}(y-t)$.

## Neural networks
- $y_k=h^{(2)}(\sum_mw_{km}^{(2)}h^{(1)}(\sum_dw_{md}^{(1)}x_d))$; no nonlinearity ⇒ linear model. Universal approximator with one hidden layer; depth gives exponentially more linear regions ($\approx\text{width}^{\text{depth}\cdot D}$).
- Backprop: $a_j=\sum_iw_{ji}z_i$, $z_j=h(a_j)$, $\delta_j=\partial E_n/\partial a_j$; $\partial E_n/\partial w_{ji}=\delta_jz_i$; output $\delta_k=y_k-t_k$; hidden $\delta_j=h'(a_j)\sum_kw_{kj}\delta_k$.
- SGD escapes local minima ($\nabla E=0\not\Rightarrow\nabla E_n=0$); minibatches; decay $\eta$; random restarts.

## Clustering
- K-means: $J=\sum_n\sum_kr_{nk}\|x_n-\mu_k\|^2$; E: nearest centre; M: $\mu_k=\frac{\sum r_{nk}x_n}{\sum r_{nk}}$. Local minima → restarts. Spherical equal clusters only.
- Lagrange: $\max f$ s.t. $g=c$ ⇒ $\nabla f+\lambda\nabla g=0$, $L=f+\lambda(g-c)$.
- GMM: $p(x)=\sum_k\pi_k\mathcal N(x\mid\mu_k,\Sigma_k)$. E: $\gamma_{nk}=\frac{\pi_k\mathcal N(x_n\mid\mu_k,\Sigma_k)}{\sum_j\pi_j\mathcal N(x_n\mid\mu_j,\Sigma_j)}$. M: $N_k=\sum_n\gamma_{nk}$, $\mu_k=\frac1{N_k}\sum\gamma_{nk}x_n$, $\Sigma_k=\frac1{N_k}\sum\gamma_{nk}(x_n-\mu_k)(x_n-\mu_k)^T$, $\pi_k=N_k/N$.

## PCA
- $S=\frac1N\sum(x_n-\bar x)(x_n-\bar x)^T$; $Su_i=\lambda_iu_i$; keep top-$M$: $z=U_M^T(x-\bar x)$, $\tilde x=U_Mz+\bar x$.
- Captured variance $\sum_{j\le M}\lambda_j$; reconstruction error $\sum_{j>M}\lambda_j$; $\mathrm{cov}[z]=\Lambda_M$; whitening $z=\Lambda_M^{-1/2}U_M^T(x-\bar x)$.
- PPCA: $x=Wz+\mu+\epsilon$, $z\sim\mathcal N(0,I)$, $\epsilon\sim\mathcal N(0,\sigma^2I)$ ⇒ $p(x)=\mathcal N(\mu,WW^T+\sigma^2I)$; $\sigma^2_{ML}=\frac1{D-M}\sum_{j>M}\lambda_j$, $W_{ML}=U_M(\Lambda_M-\sigma^2I)^{1/2}R$.
- Kernel PCA: $z_i(x)=\sum_na_{in}k(x,x_n)$, $a_i$ eigenvectors of centred $K$. Linear 2-layer autoencoder = PCA.

## Kernels, SVM
- $k(x,x')=\phi(x)^T\phi(x')$; valid ⟺ Gram matrix PSD for all inputs. Polynomial $(c+x^Tx')^p$; Gaussian $e^{-\|x-x'\|^2/2\sigma^2}$ (infinite-dim). Closed under $+$, $\times$, $\exp$, scaling, $f(x)kf(x')$.
- Kernel ridge: $a=(K+\lambda I)^{-1}t$, $y(x')=\sum_na_nk(x_n,x')$; primal $O(M^3)$ vs dual $O(N^3)$.
- KKT for $\max f$ s.t. $g\ge0$: $\mu\ge0$, $g\ge0$, $\mu g=0$. Dual $\tilde L(\mu)=\max_xL$; strong duality for convex problems.
- SVM: $\min\frac12\|w\|^2$ s.t. $t_n(w^Tx_n+b)\ge1$; margin $1/\|w\|$. Dual: $\max\sum a_n-\frac12\sum a_na_mt_nt_mk(x_n,x_m)$, $a_n\ge0$, $\sum a_nt_n=0$; $w=\sum a_nt_nx_n$; $y(x)=\sum_{n\in\mathcal S}a_nt_nk(x_n,x)+b$; support vectors have $a_n>0$, $t_ny=1$.
- Soft margin: $+C\sum\xi_n$, $t_ny\ge1-\xi_n$ ⇒ box $0\le a_n\le C$. $a_n=C$: inside margin/misclassified. $C\to\infty$ hard margin.

## Gaussian processes
- $f\sim\mathcal{GP}(m,k)$: any finite set jointly Gaussian with $K_{ij}=k(x_i,x_j)$. BLR is a GP with $k=\phi^T\Sigma_p\phi$.
- Kernel $\theta_0e^{-\|x-x'\|^2/2\theta_1}+\theta_2+\theta_3x^Tx'$: amplitude, length scale, offset, linear trend.
- Regression ($\mathbf f=\mathbf y+\varepsilon$, $C=K+\beta^{-1}I$): $\mu_*=K_{*X}C^{-1}\mathbf f$, $\Sigma_*=K_{**}+\beta^{-1}I-K_{*X}C^{-1}K_{X*}$. Hyperparameters: maximise $\ln p(\mathbf f\mid X,\theta)=-\frac12\ln|C|-\frac12\mathbf f^TC^{-1}\mathbf f-\frac N2\ln2\pi$.

## Ensembles
- BMA: one model for the whole dataset, $p(X)=\sum_hp(X\mid h)p(h)$. Combination: a latent per point.
- Bagging: bootstrap $B$ datasets, average; uncorrelated errors ⇒ $E_{COM}=E_{AV}/B$; always $E_{COM}\le E_{AV}$. Reduces variance. Random subspaces: random feature subsets.
- AdaBoost: $w_n=1/N$; fit $y_m$ to weighted error; $\epsilon_m$; $\alpha_m=\ln\frac{1-\epsilon_m}{\epsilon_m}$; $w_n\leftarrow w_ne^{\alpha_m\mathbb 1[y_m\ne t_n]}$; predict $\mathrm{sign}\sum\alpha_my_m$. = greedy minimisation of $\sum e^{-t_nf(x_n)}$. Reduces bias; outlier-sensitive.
- Trees: greedy splits minimising SSE / Gini $\sum p(1-p)$ / entropy $-\sum p\ln p$; prune with $\sum Q_j+\alpha|T|$. Random forest: bagging + $m\approx\sqrt p$ features per split (decorrelates trees).
