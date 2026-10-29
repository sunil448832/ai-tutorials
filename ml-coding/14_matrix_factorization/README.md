# 14 · Matrix Factorization for Recommendations (Collaborative Filtering)

## Definition
Given a sparse **user × item rating (or interaction) matrix R**, matrix factorization learns a low-dimensional **latent vector** for every user ($p_u$) and every item ($q_i$). Their dot product approximates the observed ratings and predicts the missing ones.

This is the classic recommender-system model (from the Netflix Prize), and it underpins the embeddings used in two-tower retrieval models in e-commerce.

## Formulas

| Item | Formula |
|---|---|
| Prediction | $\hat{r}_{ui} = \mu + b_u + b_i + p_u^\top q_i$ |
| Loss (observed entries only, set K) | $L = \sum_{(u,i)\in K} (r_{ui} - \hat{r}_{ui})^2 + \lambda\big(\lVert p_u\rVert^2 + \lVert q_i\rVert^2 + b_u^2 + b_i^2\big)$ |
| Error | $e_{ui} = r_{ui} - \hat{r}_{ui}$ |
| SGD: user bias | $b_u \leftarrow b_u + \eta(e_{ui} - \lambda b_u)$ |
| SGD: item bias | $b_i \leftarrow b_i + \eta(e_{ui} - \lambda b_i)$ |
| SGD: user vector | $p_u \leftarrow p_u + \eta(e_{ui}\, q_i - \lambda p_u)$ |
| SGD: item vector | $q_i \leftarrow q_i + \eta(e_{ui}\, p_u - \lambda q_i)$ |
| ALS (fix Q, solve P) | $p_u = (Q_u^\top Q_u + \lambda I)^{-1} Q_u^\top r_u$ |

Here μ is the global mean, $b_u$ captures that some users rate high in general, and $b_i$ that some items are popular in general.

The constant factor 2 from the squared error is folded into the learning rate η.

## Pseudo-algorithm (SGD)
```
mu = mean of observed ratings
init P (n_users × k), Q (n_items × k) ~ N(0, 0.1); b_u = b_i = 0
for epoch in 1..E:
    shuffle the observed (u, i, r) triples
    for each (u, i, r):
        pred = mu + b_u[u] + b_i[i] + P[u] @ Q[i]
        e = r - pred
        b_u[u] += lr * (e - lam * b_u[u])
        b_i[i] += lr * (e - lam * b_i[i])
        P[u], Q[i] = P[u] + lr*(e*Q[i] - lam*P[u]),  Q[i] + lr*(e*P[u] - lam*Q[i])   # simultaneous update
recommend(u) = top-N items by score, excluding items already seen
```

## Complexity
- SGD: $O(\lvert K\rvert \cdot k)$ per epoch, where |K| is the number of observed ratings.
- ALS: $O(\lvert K\rvert k^2 + (U+I)k^3)$ per sweep, and parallel across users and items.

## Interview follow-ups
- **Explicit vs implicit feedback:** ratings vs clicks and purchases. Implicit data has no negatives, so use **weighted ALS** (confidence $c_{ui} = 1 + \alpha\, r_{ui}$), or **BPR loss** with sampled negatives: $-\log\sigma(\hat{r}_{ui} - \hat{r}_{uj})$.
- **Cold start:** new users or items have no interactions. Fall back on content and side features (hybrid models or two-tower), popularity, or onboarding.
- **Evaluation:** RMSE for ratings; for top-N ranking, Recall@k, NDCG@k and MAP (see [08_evaluation_metrics](../08_evaluation_metrics/)). Use a time-based split to avoid leakage.
- **Serving at scale:** precompute item vectors and use ANN search (FAISS, ScaNN) to find the top items for a user vector.
- **SGD vs ALS:** SGD is simple and flexible. ALS parallelises well and handles implicit data well.
