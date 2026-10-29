# Machine Learning 1 — Study Notes

Condensed from Erik Bekkers' *Machine Learning 1* lecture slides (63 lectures, following Bishop, *Pattern Recognition and Machine Learning*). Source PDFs: `../ml_erikk_bekker/`.

Each chapter file gives, per topic: **what** it is, **why** it exists, the **formula**, the **intuition/analogy**, a worked **example**, and a short **NumPy implementation** of the key algorithm. Bishop section numbers are given so you can go deeper.

| # | File | Lectures | Covers |
|---|---|---|---|
| 1 | [01_foundations_probability.md](01_foundations_probability.md) | 1.2 – 2.6 | what ML is; types of learning; sum/product rules, Bayes; expectation, variance, covariance; Gaussian; **maximum likelihood, MAP, Bayesian prediction** |
| 2 | [02_linear_regression.md](02_linear_regression.md) | 3.1 – 3.5 | basis functions; ML ⇒ least squares; normal equations; SGD; over/underfitting; ridge & lasso (= MAP) |
| 3 | [03_model_selection_bayesian_regression.md](03_model_selection_bayesian_regression.md) | 4.1 – 5.3 | train/val/test, cross-validation; **bias–variance**; Bayesian linear regression (posterior, sequential, predictive); equivalent kernel; model evidence & Occam; empirical Bayes |
| 4 | [04_classification.md](04_classification.md) | 5.4 – 7.4 | decision theory & loss matrices; generative models (sigmoid/softmax from Bayes, **LDA/QDA**, naive Bayes); discriminants, least squares, **perceptron**; **logistic regression**, SGD, Newton/IRLS |
| 5 | [05_neural_networks.md](05_neural_networks.md) | 8.1 – 8.5 | MLP as learned basis functions; activations; universal approximation & depth; losses from likelihoods; SGD; **backpropagation** |
| 6 | [06_clustering_kmeans_gmm_em.md](06_clustering_kmeans_gmm_em.md) | 9.1 – 9.4 | latent variable models; **K-means**; Lagrange multipliers; **Gaussian mixtures & EM** |
| 7 | [07_pca.md](07_pca.md) | 10.1 – 10.4 | **PCA** as max variance / min reconstruction / probabilistic PCA; whitening; kernel PCA; autoencoders |
| 8 | [08_kernels_svm.md](08_kernels_svm.md) | 11.1 – 11.6 | primal vs dual, kernel ridge; **kernel trick**, valid kernels; KKT & duality; **SVM** hard and soft margin |
| 9 | [09_gaussian_processes.md](09_gaussian_processes.md) | 12.1 – 12.5 | Gaussian conditioning/marginalisation; **Gaussian processes**; kernel hyperparameters; GP regression |
| 10 | [10_combining_models_ensembles.md](10_combining_models_ensembles.md) | 13.1 – 13.4 | BMA vs combination; **bagging**, random subspaces; **AdaBoost**; **decision trees**, pruning; **random forests** |
| — | [cheatsheet.md](cheatsheet.md) | all | one-page formula sheet and comparison tables |

## The five threads that tie the course together

If you understand these, most formulas in the course can be *re-derived* instead of memorised.

1. **Model → likelihood → log → optimise.** Every supervised method starts by assuming $p(t\mid x,w)$. Gaussian targets give **squared error**; Bernoulli targets give **cross-entropy**; categorical targets give **softmax cross-entropy**. The gradient is always `(prediction − target) × feature` (chapters 2, 4, 5).
2. **ML → MAP → Bayesian** is one dial. A prior adds a penalty (**regularisation = prior**); integrating over $w$ instead of maximising gives **predictive distributions with error bars** and **automatic Occam's razor** via the model evidence (chapters 1, 3, 9).
3. **Bias–variance.** Flexible models have low bias / high variance; rigid ones the reverse. Regularisation, Bayesian averaging, and bagging all trade variance down; boosting trades bias down (chapters 3, 10).
4. **Primal ↔ dual, features ↔ kernels.** Any linear model where inputs enter only via inner products can be rewritten in terms of a kernel $k(x,x')=\phi(x)^T\phi(x')$ on training points. Equivalent kernel → kernel ridge → SVM → Gaussian process are the same idea with increasing sophistication (chapters 3, 8, 9).
5. **Latent variables → alternate.** When the model has hidden variables (cluster labels, codes), fit it by alternating "infer the hidden variables" (E) and "fit the parameters" (M): K-means, GMM/EM, (and PPCA) (chapters 6, 7).

## Suggested order
Read 1 → 2 → 3 first; they contain the machinery. Then 4 and 5 (supervised), 6 and 7 (unsupervised), 8 and 9 (kernels), 10 (ensembles). Run each chapter's code cell; the printed numbers are chosen to confirm the claim in the text (e.g. ML variance bias = $(N-1)/N$, reconstruction error = discarded eigenvalues, posterior variance collapses near data).

Code needs only `numpy` (Python 3.9+). NumPy is not installed in the base Python on this machine; run `python3 -m venv .venv && .venv/bin/pip install numpy` (or `pip install numpy` in your conda env) first.
