# ML Coding: Interview Prep (from scratch, NumPy only)

The ML coding problems most often asked in Data Scientist interviews, especially in the
**90-min "DSA Coding + Math + Statistics" round** (Meesho DS-1/2/3 and similar companies).
Data structures and algorithms live in a separate repo.

Every folder has:
- **`README.md`**: definition, formulas (with key derivations), pseudo-algorithm, complexity, interview follow-ups
- **`*.py`**: a clean NumPy implementation plus a runnable demo under `if __name__ == "__main__"`

## Problems

| # | Topic | Key things to be able to write / derive | Priority |
|---|---|---|---|
| 01 | [Linear Regression](01_linear_regression/) | GD vs normal equation, MSE gradient, Ridge | ⭐⭐⭐ |
| 02 | [Logistic Regression](02_logistic_regression/) | sigmoid, BCE, `dL/dz = p − y`, stable sigmoid | ⭐⭐⭐ |
| 03 | [K-Nearest Neighbours](03_knn/) | vectorised distance matrix, argpartition, voting | ⭐⭐⭐ |
| 04 | [K-Means](04_kmeans/) | Lloyd's algorithm, k-means++, convergence proof | ⭐⭐⭐ |
| 05 | [Naive Bayes](05_naive_bayes/) | Bayes rule, log-space, Laplace smoothing | ⭐⭐ |
| 06 | [Decision Tree + Random Forest](06_decision_tree/) | Gini / entropy, best split, bagging | ⭐⭐⭐ |
| 07 | [PCA](07_pca/) | covariance → eigenvectors, SVD route | ⭐⭐ |
| 08 | [Evaluation Metrics](08_evaluation_metrics/) | P/R/F1 (macro/micro), ROC-AUC, AP, NDCG, MRR | ⭐⭐⭐ |
| 09 | [Softmax Regression](09_softmax_regression/) | stable softmax, CE gradient `P − Y`, gradient check | ⭐⭐ |
| 10 | [Neural Network + Backprop](10_neural_network_backprop/) | forward/backward pass by hand, He init | ⭐⭐⭐ |
| 11 | [Optimizers](11_optimizers/) | Momentum, RMSProp, Adam with bias correction | ⭐⭐ |
| 12 | [Self-Attention](12_self_attention/) | scaled dot-product, causal mask, multi-head | ⭐⭐ |
| 13 | [Gradient Boosting](13_gradient_boosting/) | fit trees to residuals, XGBoost gain formula | ⭐⭐ |
| 14 | [Matrix Factorization (RecSys)](14_matrix_factorization/) | biased MF with SGD, ALS, implicit feedback | ⭐⭐ (e-commerce) |
| 15 | [A/B Testing & Stats](15_ab_testing/) | z-test, sample size, bootstrap, CUPED | ⭐⭐⭐ (stats part) |

⭐⭐⭐ = must be able to code from memory in about 15 minutes.

## How to run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd 02_logistic_regression && python logistic_regression.py
```
The solutions use only NumPy and the Python standard library.

## Suggested practice loop
1. Read the README and close it.
2. Write the **pseudo-algorithm** on paper, then the **formulas/gradients**.
3. Code it in a blank file with a timer (target: 15–20 min), **vectorised**, no loops over samples where avoidable.
4. Run it and compare with the reference `.py` file.
5. Answer the "Interview follow-ups" out loud, since interviewers probe these right after the code.

## What interviewers look for in ML coding
- **Vectorisation:** NumPy matrix ops instead of Python loops.
- **Numerical stability:** max-subtraction in softmax, clipping before `log`, stable sigmoid, `solve` instead of `inv`.
- **Shapes:** say the shape of every matrix out loud.
- **Edge cases:** empty clusters, zero division in precision, ties in AUC, singular matrices.
- **Complexity:** time and memory, and how to scale it (mini-batches, ANN search, sampling).
- **Sanity checks:** a gradient check, comparison with a closed form or sklearn, and the loss going down.
