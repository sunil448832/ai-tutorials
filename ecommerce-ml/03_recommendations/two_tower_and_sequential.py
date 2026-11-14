"""Modern candidate generation on synthetic e-commerce clicks, NumPy only.

Models (all evaluated on the same temporal holdout, next new item after the cutoff):
  baselines : Popularity, item-item cosine CF
  modern    : Two-tower retrieval (mean-pooled history -> user tower, ID + category
              item tower) trained with in-batch sampled softmax + logQ correction
              SASRec-lite: one causal self-attention layer over the ordered history,
              same item tower, same loss

Metrics: Recall@10 (= HitRate@10 with one target per user), NDCG@10, coverage.
Explicit-rating MF (SGD / ALS) lives in ml-coding/14_matrix_factorization.
Gradients are derived by hand; run with --gradcheck to verify them numerically.
"""
import os
import sys
import time

# Small matrices: multi-threaded BLAS spends more time syncing threads than computing.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

K_EVAL, SEQ_LEN, DIM = 10, 20, 32


# --------------------------------------------------------------------------
# 1. Synthetic click streams with long-term taste AND short-term sequential intent
# --------------------------------------------------------------------------
def make_clicks(n_users=3000, n_items=1500, n_cats=30, n_days=60, seed=0):
    """Each next click is drawn by one of three mechanisms:
         30%  long-term taste   : a category from the user's 2-3 favourites
         40%  'similar item'    : same category as the last click, similar style
         30%  'complement'      : the complement category of the last click
                                  (phone -> phone cover, kurti -> leggings)
    Items have long-tail popularity; 8% of items launch in the last 15% of the window.
    Returns events (user, item, day) sorted by (user, time) and item_cat.
    """
    rng = np.random.default_rng(seed)
    item_cat = rng.integers(0, n_cats, n_items)
    log_pop = -0.8 * np.log(rng.permutation(n_items) + 1.0)
    style = rng.normal(size=(n_items, 4)) / 2
    launch = np.where(rng.random(n_items) < 0.08,
                      rng.uniform(0.85 * n_days, n_days, n_items), 0.0)
    comp = (np.arange(n_cats) + rng.integers(1, n_cats, n_cats)) % n_cats
    cat_items = [np.where(item_cat == c)[0] for c in range(n_cats)]

    events = []
    for u in range(n_users):
        fav = rng.choice(n_cats, size=rng.integers(2, 4), replace=False)
        fav_w = rng.dirichlet(np.ones(len(fav)))
        u_style = rng.normal(size=4)
        n = int(np.clip(rng.lognormal(2.8, 0.7), 5, 150))
        last = -1
        for d in np.sort(rng.uniform(0, n_days, n)):
            r = rng.random()
            if last < 0 or r < 0.3:
                c, anchor = rng.choice(fav, p=fav_w), None
            elif r < 0.7:
                c, anchor = item_cat[last], last
            else:
                c, anchor = comp[item_cat[last]], None
            cand = cat_items[c][launch[cat_items[c]] <= d]
            logit = 0.7 * log_pop[cand] + 0.5 * style[cand] @ u_style
            if anchor is not None:
                logit = logit + 2.0 * style[cand] @ style[anchor]
            p = np.exp(logit - logit.max())
            last = int(rng.choice(cand, p=p / p.sum()))
            events.append((u, last, int(d)))
    return np.array(events, dtype=np.int64), item_cat, launch


def temporal_split(events, n_users, cutoff):
    """Train = clicks before cutoff. Test = each warm user's first post-cutoff click on
    an item they have not clicked before (a 'next new item' target)."""
    train_seqs = [[] for _ in range(n_users)]
    target = {}
    for u, i, d in events:                     # events are in (user, time) order
        if d < cutoff:
            train_seqs[u].append(int(i))
        elif u not in target and train_seqs[u] and i not in train_seqs[u]:
            target[int(u)] = int(i)
    return train_seqs, target


def padded_history(seq, L=SEQ_LEN):
    """Right-aligned last-L items; returns (ids, mask). Pads are id 0 with mask 0."""
    ids, mask = np.zeros(L, np.int64), np.zeros(L)
    s = seq[-L:]
    if s:
        ids[-len(s):], mask[-len(s):] = s, 1.0
    return ids, mask


def training_examples(train_seqs, L=SEQ_LEN):
    """Every (prefix, next item) pair inside the training window."""
    H, M, Y = [], [], []
    for seq in train_seqs:
        for t in range(1, len(seq)):
            h, m = padded_history(seq[:t], L)
            H.append(h), M.append(m), Y.append(seq[t])
    return np.array(H), np.array(M), np.array(Y)


# --------------------------------------------------------------------------
# 2. Baselines
# --------------------------------------------------------------------------
class Popularity:
    def fit(self, X):
        self.counts = X.sum(0)
        return self

    def score(self, users, hist, mask):
        return np.tile(self.counts, (len(users), 1))


class ItemItemCosine:
    """s(i,j) = |U_i ∩ U_j| / sqrt(|U_i||U_j|), shrunk for rare pairs, top-k pruned;
    score(u, j) = sum over the user's clicked items i of s(i, j)."""
    def __init__(self, n_neighbors=100, shrink=10.0):
        self.n_neighbors, self.shrink = n_neighbors, shrink

    def fit(self, X):
        co = X.T @ X
        nrm = np.sqrt(np.diag(co))
        S = co / (np.outer(nrm, nrm) + 1e-9) * co / (co + self.shrink + 1e-9)
        np.fill_diagonal(S, 0.0)
        thresh = -np.partition(-S, self.n_neighbors, axis=0)[self.n_neighbors]
        S[S < thresh] = 0.0
        self.S, self.X = S, X
        return self

    def score(self, users, hist, mask):
        return self.X[users] @ self.S


# --------------------------------------------------------------------------
# 3. Shared pieces for the neural retrievers
# --------------------------------------------------------------------------
def scatter_add(table, ids, rows):
    """table[ids] += rows with repeated ids summed (fast replacement for np.add.at)."""
    for k in range(table.shape[1]):
        table[:, k] += np.bincount(ids, weights=rows[:, k], minlength=len(table))


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.p, self.lr, self.b1, self.b2, self.eps, self.t = params, lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def in_batch_softmax(U, V, targets, log_q):
    """Sampled softmax with the other in-batch targets as negatives.

    logits[b, j] = u_b . v_j - log q_j     (logQ correction, Yi et al. 2019)
    Duplicate targets in the batch are masked so an item is never its own negative.
    Returns loss, dL/dU, dL/dV.
    """
    B = len(targets)
    logits = U @ V.T - log_q[targets][None, :]
    dup = (targets[:, None] == targets[None, :]) & ~np.eye(B, dtype=bool)
    logits[dup] = -1e9
    logits -= logits.max(1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(B), np.arange(B)] + 1e-12))
    G = P.copy()
    G[np.arange(B), np.arange(B)] -= 1.0
    G /= B
    return loss, G @ V, G.T @ U


class NeuralRetriever:
    """Item tower: v_i = E[i] + C[cat_i]  (ID embedding + category embedding, so an
    item with no clicks still gets a content-based vector). Subclasses define the
    user tower via user_forward / user_backward."""
    def __init__(self, n_items, item_cat, d=DIM, lr=4e-3, epochs=6, batch=512, seed=0,
                 logq=True):
        self.logq = logq
        self.rng = np.random.default_rng(seed)
        self.item_cat, self.d, self.lr, self.epochs, self.batch = item_cat, d, lr, epochs, batch
        n_cats = item_cat.max() + 1
        self.params = {"E": self.rng.normal(0, 0.05, (n_items, d)),
                       "C": self.rng.normal(0, 0.05, (n_cats, d))}
        self.init_user_tower()

    def item_vecs(self, ids=None):
        p = self.params
        if ids is None:
            return p["E"] + p["C"][self.item_cat]
        return p["E"][ids] + p["C"][self.item_cat[ids]]

    def scatter_item_grad(self, grads, ids, g):
        """Accumulate dL/d(item vector) into E and C. ids and g broadcast together."""
        flat_ids, flat_g = ids.reshape(-1), g.reshape(-1, self.d)
        scatter_add(grads["E"], flat_ids, flat_g)
        scatter_add(grads["C"], self.item_cat[flat_ids], flat_g)

    def loss_and_grads(self, H, M, Y, log_q):
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        U, cache = self.user_forward(H, M)
        V = self.item_vecs(Y)
        loss, dU, dV = in_batch_softmax(U, V, Y, log_q)
        self.scatter_item_grad(grads, Y, dV)
        self.user_backward(dU, cache, grads)
        return loss, grads

    def fit(self, H, M, Y, n_items):
        q = np.bincount(Y, minlength=n_items) / len(Y)
        log_q = np.log(q + 1e-12) if self.logq else np.zeros(n_items)
        opt = Adam(self.params, lr=self.lr)
        self.loss_history = []
        for _ in range(self.epochs):
            order, tot = self.rng.permutation(len(Y)), 0.0
            for s in range(0, len(Y), self.batch):
                b = order[s:s + self.batch]
                loss, grads = self.loss_and_grads(H[b], M[b], Y[b], log_q)
                opt.step(grads)
                tot += loss * len(b)
            self.loss_history.append(tot / len(Y))
        return self

    def score(self, users, hist, mask):
        U, _ = self.user_forward(hist, mask)
        return U @ self.item_vecs().T          # no logQ at serving time


class TwoTower(NeuralRetriever):
    """User tower: u = W^T mean(v_h over history). Order-blind (bag of items), like the
    averaged-watch-history input in Covington et al. 2016."""
    def init_user_tower(self):
        self.params["W"] = np.eye(self.d) + self.rng.normal(0, 0.01, (self.d, self.d))

    def user_forward(self, H, M):
        Vh = self.item_vecs(H) * M[..., None]                   # (B, L, d)
        cnt = M.sum(1, keepdims=True)
        mean = Vh.sum(1) / cnt                                  # (B, d)
        return mean @ self.params["W"], (H, M, cnt, mean)

    def user_backward(self, dU, cache, grads):
        H, M, cnt, mean = cache
        grads["W"] += mean.T @ dU
        dmean = dU @ self.params["W"].T
        dVh = (dmean / cnt)[:, None, :] * M[..., None]
        self.scatter_item_grad(grads, H, dVh)


class SASRecLite(NeuralRetriever):
    """One causal self-attention layer, read out at the most recent position.

    x_t = v_{h_t} + P_t                  (item vector + learned position embedding)
    q = x_last Wq, K = X Wk, Vv = X Wv
    a = softmax(K q / sqrt(d))  over non-pad positions (all are <= last, so causal)
    u = x_last + a^T Vv                   (residual)
    Simplifications vs SASRec (Kang & McAuley 2018): one head, one block, no layer norm /
    FFN / dropout, loss only at the last position of each prefix.
    """
    def init_user_tower(self):
        s = 1.0 / np.sqrt(self.d)
        self.params["P"] = self.rng.normal(0, 0.02, (SEQ_LEN, self.d))
        for k in ("Wq", "Wk", "Wv"):
            self.params[k] = self.rng.normal(0, s, (self.d, self.d))

    def user_forward(self, H, M):
        p = self.params
        X = (self.item_vecs(H) + p["P"][None]) * M[..., None]   # (B, L, d)
        xl = X[:, -1]                                           # most recent click
        q, K, Vv = xl @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
        s = np.einsum("bld,bd->bl", K, q) / np.sqrt(self.d)
        s = np.where(M > 0, s, -1e9)
        a = np.exp(s - s.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        c = np.einsum("bl,bld->bd", a, Vv)
        return xl + c, (H, M, X, xl, q, K, Vv, a)

    def user_backward(self, dU, cache, grads):
        p = self.params
        H, M, X, xl, q, K, Vv, a = cache
        sd = np.sqrt(self.d)
        dc = dU
        dVv = a[..., None] * dc[:, None, :]
        da = np.einsum("bld,bd->bl", Vv, dc)
        ds = a * (da - (a * da).sum(1, keepdims=True))
        dq = np.einsum("bl,bld->bd", ds, K) / sd
        dK = ds[..., None] * q[:, None, :] / sd
        grads["Wv"] += np.einsum("bld,ble->de", X, dVv)
        grads["Wk"] += np.einsum("bld,ble->de", X, dK)
        grads["Wq"] += xl.T @ dq
        dX = dVv @ p["Wv"].T + dK @ p["Wk"].T
        dX[:, -1] += dU + dq @ p["Wq"].T
        dX *= M[..., None]
        grads["P"] += dX.sum(0)
        self.scatter_item_grad(grads, H, dX)


# --------------------------------------------------------------------------
# 4. Evaluation
# --------------------------------------------------------------------------
def evaluate(model, X, users, hist, mask, targets, k=K_EVAL, chunk=500):
    hits, ndcg, shown = [], [], set()
    for s in range(0, len(users), chunk):
        sl = slice(s, s + chunk)
        sc = model.score(users[sl], hist[sl], mask[sl]).astype(np.float64)
        sc[X[users[sl]] > 0] = -np.inf                 # never re-recommend clicked items
        tgt = targets[sl]
        rank = (sc > sc[np.arange(len(tgt)), tgt][:, None]).sum(1)   # 0-based rank
        hits.append(rank < k)
        ndcg.append(np.where(rank < k, 1.0 / np.log2(rank + 2), 0.0))
        top = np.argpartition(-sc, k, axis=1)[:, :k]
        shown.update(top.ravel().tolist())
    return np.concatenate(hits).mean(), np.concatenate(ndcg).mean(), len(shown) / X.shape[1]


def median_pop_rank(model, X, users, hist, mask, pop_rank, k=K_EVAL):
    """Median popularity rank of recommended items: low = popularity-biased lists."""
    sc = model.score(users, hist, mask).astype(np.float64)
    sc[X[users] > 0] = -np.inf
    top = np.argpartition(-sc, k, axis=1)[:, :k]
    return np.median(pop_rank[top])


def gradcheck():
    rng = np.random.default_rng(1)
    n_items, cat = 40, rng.integers(0, 5, 40)
    H = rng.integers(0, n_items, (6, SEQ_LEN))
    M = (rng.random((6, SEQ_LEN)) < 0.7).astype(float)
    M[:, -1] = 1.0
    Y = rng.permutation(n_items)[:6]
    log_q = np.log(rng.dirichlet(np.ones(n_items)))
    for cls in (TwoTower, SASRecLite):
        m = cls(n_items, cat, d=8, seed=2)
        _, g = m.loss_and_grads(H, M, Y, log_q)
        worst = 0.0
        for name, P in m.params.items():
            for idx in [tuple(rng.integers(0, s) for s in P.shape) for _ in range(5)]:
                old = P[idx]
                P[idx] = old + 1e-5
                lp, _ = m.loss_and_grads(H, M, Y, log_q)
                P[idx] = old - 1e-5
                lm, _ = m.loss_and_grads(H, M, Y, log_q)
                P[idx] = old
                num = (lp - lm) / 2e-5
                worst = max(worst, abs(num - g[name][idx]) / (abs(num) + abs(g[name][idx]) + 1e-8))
        print(f"gradcheck {cls.__name__}: max relative error {worst:.2e}")


if __name__ == "__main__":
    if "--gradcheck" in sys.argv:
        gradcheck()
        sys.exit()
    t0 = time.time()
    n_users, n_items, n_days, cutoff = 3000, 1500, 60, 50
    events, item_cat, launch = make_clicks(n_users, n_items, n_days=n_days, seed=0)
    train_seqs, target = temporal_split(events, n_users, cutoff)
    X = np.zeros((n_users, n_items), np.float32)
    for u, seq in enumerate(train_seqs):
        X[u, seq] = 1.0
    H, M, Y = training_examples(train_seqs)
    users = np.array(sorted(target))
    hist_m = [padded_history(train_seqs[u]) for u in users]
    hist, mask = np.array([h for h, _ in hist_m]), np.array([m for _, m in hist_m])
    tgts = np.array([target[u] for u in users])
    cold = launch[tgts] >= cutoff
    print(f"clicks {len(events):,} | users {n_users} | items {n_items} | "
          f"train density {X.mean():.4f}")
    print(f"temporal split at day {cutoff}/{n_days}: {len(Y):,} (prefix -> next item) "
          f"training pairs | {len(users)} test users | {cold.mean():.1%} of test targets "
          f"are items launched after the cutoff\n")

    models = [("Popularity", Popularity()),
              ("Item-item cosine CF", ItemItemCosine()),
              ("Two-tower, no logQ", TwoTower(n_items, item_cat, logq=False)),
              ("Two-tower + logQ", TwoTower(n_items, item_cat)),
              ("SASRec-lite", SASRecLite(n_items, item_cat))]
    print(f"{'model':<22}{'Recall@10':>10}{'NDCG@10':>10}{'Coverage':>10}"
          f"{'pop. rank':>11}{'fit s':>7}")
    pop_rank = np.argsort(np.argsort(-X.sum(0)))      # 0 = most clicked item
    for name, m in models:
        t = time.time()
        if isinstance(m, NeuralRetriever):
            m.fit(H, M, Y, n_items)
        else:
            m.fit(X)
        fit_s = time.time() - t
        r, n, cov = evaluate(m, X, users, hist, mask, tgts)
        med = median_pop_rank(m, X, users, hist, mask, pop_rank)
        print(f"{name:<22}{r:>10.4f}{n:>10.4f}{cov:>10.1%}{med:>11.0f}{fit_s:>7.1f}")
        if isinstance(m, NeuralRetriever):
            print(f"  train loss by epoch: {m.loss_history[0]:.3f} -> {m.loss_history[-1]:.3f}")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")
