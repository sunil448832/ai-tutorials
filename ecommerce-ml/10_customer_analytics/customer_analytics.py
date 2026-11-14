"""Customer analytics on a synthetic e-commerce customer base (NumPy + stdlib only).

Part A  Baseline segmentation: RFM features + k-means (k-means++), profiled by churn and
        by true coupon uplift, to show that segments are not targeting decisions.
Part B  Churn: recency rule and logistic regression on RFM (baselines) vs a from-scratch
        histogram GBDT on RFM + behavioural-sequence features (ROC-AUC, top-decile lift).
        Also a 90-day CLV regressor (GBDT) vs the naive "past spend" baseline.
Part C  Coupon uplift on a randomized campaign: S-, T-, X-, DR-learners (GBDT base
        learners) and a small honest causal forest, vs random, response-model,
        churn-risk and RFM-segment targeting. Qini coefficient, uplift@top-20%,
        and incremental profit under a coupon budget.
"""
import time

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic customers: BG/NBD-like "buy while alive" process + engagement sequence
# ---------------------------------------------------------------------------
OBS_DAYS, FUT_DAYS, WEEKS = 365, 90, 12


def simulate_customers(n, rng):
    lam = rng.gamma(shape=1.5, scale=1 / 30, size=n)          # purchases / day while alive
    start = rng.uniform(0, OBS_DAYS - 30, n)                  # signup day
    death = start + rng.exponential(420, n)                    # day the customer "dies"
    tier = rng.choice(3, n, p=[0.35, 0.40, 0.25])              # 0 metro, 1 tier-2, 2 tier-3
    disc_aff = rng.beta(2, 3, n)                               # latent coupon affinity
    aov_mu = np.log(rng.choice([250, 450, 900], n, p=[0.45, 0.4, 0.15])) + rng.normal(0, 0.3, n)

    rec, freq, mon, tenure, n_future, fut_spend, disc_share, cod, ret = (np.zeros(n) for _ in range(9))
    for i in range(n):
        alive_end = min(death[i], OBS_DAYS)
        k = rng.poisson(lam[i] * max(alive_end - start[i], 0)) + 1      # >=1 order (signup order)
        t = np.sort(np.r_[start[i], rng.uniform(start[i], max(alive_end, start[i] + 1), k - 1)])
        vals = np.exp(aov_mu[i] + rng.normal(0, 0.4, k))
        rec[i] = OBS_DAYS - t[-1]
        freq[i] = k
        mon[i] = vals.mean()
        tenure[i] = OBS_DAYS - start[i]
        disc_share[i] = rng.binomial(k, disc_aff[i]) / k
        cod[i] = rng.binomial(k, [0.4, 0.6, 0.75][tier[i]]) / k
        ret[i] = rng.binomial(k, 0.08) / k
        fut_alive = np.clip(death[i] - OBS_DAYS, 0, FUT_DAYS)
        n_future[i] = rng.poisson(lam[i] * fut_alive)
        fut_spend[i] = np.exp(aov_mu[i] + rng.normal(0, 0.4, int(n_future[i]))).sum()

    # weekly app sessions for the last 12 weeks; engagement fades ~8 weeks before death
    week_end = OBS_DAYS - 7 * np.arange(WEEKS)[::-1]           # oldest ... newest
    base = 1 + 60 * lam
    fade = np.clip((death[:, None] - week_end[None, :]) / 56.0, 0, 1)
    sessions = rng.poisson(base[:, None] * fade * (week_end[None, :] > start[:, None]))

    churn = (n_future == 0).astype(float)
    feats = {
        "recency": rec, "frequency": freq, "monetary": mon, "tenure": tenure,
        "disc_share": disc_share, "cod_share": cod, "return_rate": ret, "tier": tier.astype(float),
        "sess_last4": sessions[:, -4:].sum(1), "sess_prev8": sessions[:, :-4].sum(1),
        "sess_trend": np.polyfit(np.arange(WEEKS), sessions.T, 1)[0],
        "weeks_since_session": np.array([WEEKS - 1 - np.flatnonzero(s).max() if s.any() else WEEKS
                                         for s in sessions], dtype=float),
        "ipt_ratio": rec / (tenure / freq + 1),                 # recency vs usual gap
    }
    latent = dict(lam=lam, death=death, disc_aff=disc_aff, tier=tier)
    return feats, churn, fut_spend, latent


def coupon_campaign(latent, rng):
    """Randomized coupon (T ~ Bern 0.5). Outcome: order within 30 days. Returns T, Y, true tau, true p0."""
    lam, death, aff, tier = latent["lam"], latent["death"], latent["disc_aff"], latent["tier"]
    alive30 = np.clip(death - OBS_DAYS, 0, 30)
    p0 = 1 - np.exp(-lam * alive30) + 0.01                     # small reactivation chance
    alive = (death > OBS_DAYS).astype(float)
    # persuadables: coupon-affine, alive, price-sensitive tier-2/3, not already buying
    tau = alive * (0.30 * aff * (1 + 0.5 * (tier > 0)) * (1 - p0))
    tau += (1 - alive) * 0.03 * aff                            # a few lapsed users revive
    tau -= 0.06 * (aff < 0.2) * (lam > 0.04)                   # sleeping dogs: full-price loyalists
    p0 = np.clip(p0, 0, 1)
    p1 = np.clip(p0 + tau, 0, 1)
    T = (rng.random(len(p0)) < 0.5).astype(float)
    Y = (rng.random(len(p0)) < np.where(T == 1, p1, p0)).astype(float)
    return T, Y, p1 - p0, p0


# ---------------------------------------------------------------------------
# Models: k-means++, logistic regression, histogram GBDT, honest causal forest
# ---------------------------------------------------------------------------
def kmeans(X, k, rng, iters=50):
    C = X[[rng.integers(len(X))]]
    for _ in range(k - 1):                                     # k-means++ seeding
        d2 = ((X[:, None] - C[None]) ** 2).sum(-1).min(1)
        C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    inertia = ((X - C[lab]) ** 2).sum()
    return lab, C, inertia


def logreg(X, y, lr=0.5, epochs=500, reg=1e-3):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + reg * w)
        b -= lr * np.mean(p - y)
    return w, b


class GBDT:
    """Histogram gradient boosting (XGBoost-style second-order gain), depth-limited trees."""

    def __init__(self, loss="logistic", n_trees=150, lr=0.08, depth=3, lam=1.0,
                 min_hess=5.0, n_bins=32, subsample=0.8, seed=0):
        self.loss, self.n_trees, self.lr, self.depth = loss, n_trees, lr, depth
        self.lam, self.min_hess, self.B, self.subsample = lam, min_hess, n_bins, subsample
        self.rng = np.random.default_rng(seed)

    def _bin(self, X):
        return np.stack([np.searchsorted(e, X[:, j], side="right")
                         for j, e in enumerate(self.edges)], 1).astype(np.int64)

    def fit(self, X, y):
        qs = np.linspace(0, 1, self.B + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = self._bin(X)
        self.offsets = np.arange(X.shape[1]) * self.B
        if self.loss == "logistic":
            pbar = np.clip(y.mean(), 1e-4, 1 - 1e-4)
            self.f0 = np.log(pbar / (1 - pbar))
        else:
            self.f0 = y.mean()
        F = np.full(len(y), self.f0)
        self.trees = []
        for _ in range(self.n_trees):
            if self.loss == "logistic":
                p = 1 / (1 + np.exp(-F))
                g, h = p - y, np.maximum(p * (1 - p), 1e-6)
            else:
                g, h = F - y, np.ones_like(y)
            rows = np.flatnonzero(self.rng.random(len(y)) < self.subsample)
            tree = []
            self._grow(Xb, g, h, rows, 0, tree)
            self.trees.append(tree)
            F += self.lr * self._predict_tree(tree, Xb)
        return self

    def _grow(self, Xb, g, h, rows, d, tree):
        node = len(tree)
        tree.append(None)
        G, H = g[rows].sum(), h[rows].sum()
        leaf = (-G / (H + self.lam),)
        if d == self.depth or len(rows) < 20:
            tree[node] = leaf
            return node
        codes = (Xb[rows] + self.offsets).ravel()
        p = Xb.shape[1]
        size = p * self.B
        Gh = np.bincount(codes, np.repeat(g[rows], p), size).reshape(p, self.B).cumsum(1)
        Hh = np.bincount(codes, np.repeat(h[rows], p), size).reshape(p, self.B).cumsum(1)
        GR, HR = G - Gh, H - Hh
        gain = Gh ** 2 / (Hh + self.lam) + GR ** 2 / (HR + self.lam) - G ** 2 / (H + self.lam)
        gain[(Hh < self.min_hess) | (HR < self.min_hess)] = -np.inf
        j, b = np.unravel_index(np.argmax(gain), gain.shape)
        if not np.isfinite(gain[j, b]) or gain[j, b] <= 0:
            tree[node] = leaf
            return node
        go_left = Xb[rows, j] <= b
        left = self._grow(Xb, g, h, rows[go_left], d + 1, tree)
        right = self._grow(Xb, g, h, rows[~go_left], d + 1, tree)
        tree[node] = (j, b, left, right)
        return node

    @staticmethod
    def _predict_tree(tree, Xb):
        out = np.empty(len(Xb))
        stack = [(0, np.arange(len(Xb)))]
        while stack:
            node, idx = stack.pop()
            t = tree[node]
            if len(t) == 1:
                out[idx] = t[0]
            else:
                m = Xb[idx, t[0]] <= t[1]
                stack += [(t[2], idx[m]), (t[3], idx[~m])]
        return out

    def predict(self, X):
        Xb = self._bin(X)
        F = self.f0 + self.lr * sum(self._predict_tree(t, Xb) for t in self.trees)
        return 1 / (1 + np.exp(-F)) if self.loss == "logistic" else F


class CausalForest:
    """Honest causal forest (Athey & Wager style, simplified): each tree splits on half of a
    subsample to maximise heterogeneity  n_L*tau_L^2 + n_R*tau_R^2 , then re-estimates leaf
    effects tau = ybar_T - ybar_C on the other half. RCT setting, propensity 0.5."""

    def __init__(self, n_trees=100, depth=5, min_arm=40, n_bins=16, mtry=0.6, seed=0):
        self.n_trees, self.depth, self.min_arm, self.B, self.mtry = n_trees, depth, min_arm, n_bins, mtry
        self.rng = np.random.default_rng(seed)

    def fit(self, X, T, Y):
        qs = np.linspace(0, 1, self.B + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb = GBDT._bin(self, X)
        self.trees = []
        n = len(Y)
        for _ in range(self.n_trees):
            sub = self.rng.permutation(n)[: n // 2]
            split_rows, est_rows = sub[: len(sub) // 2], sub[len(sub) // 2:]
            feats = self.rng.permutation(X.shape[1])[: max(1, int(self.mtry * X.shape[1]))]
            tree = []
            self._grow(Xb, T, Y, split_rows, 0, tree, feats)
            # honesty: leaf effects come from rows never used to choose the splits
            leaf_of = self._leaf_index(tree, Xb[est_rows])
            for leaf in set(leaf_of.tolist()):
                r = est_rows[leaf_of == leaf]
                t, c = r[T[r] == 1], r[T[r] == 0]
                tau = Y[t].mean() - Y[c].mean() if len(t) > 5 and len(c) > 5 else 0.0
                tree[leaf] = (tau,)
            self.trees.append(tree)
        return self

    def _grow(self, Xb, T, Y, rows, d, tree, feats):
        node = len(tree)
        tree.append((0.0,))
        if d == self.depth:
            return node
        B, best = self.B, (0.0, None, None)
        t_r, c_r = T[rows] == 1, T[rows] == 0
        nT, nC = t_r.sum(), c_r.sum()
        sT, sC = Y[rows][t_r].sum(), Y[rows][c_r].sum()
        tau_parent = sT / max(nT, 1) - sC / max(nC, 1)
        base = (nT + nC) * tau_parent ** 2
        for j in feats:
            x = Xb[rows, j]
            cT = np.bincount(x[t_r], minlength=B).cumsum()
            cC = np.bincount(x[c_r], minlength=B).cumsum()
            yT = np.bincount(x[t_r], Y[rows][t_r], minlength=B).cumsum()
            yC = np.bincount(x[c_r], Y[rows][c_r], minlength=B).cumsum()
            ok = (cT >= self.min_arm) & (cC >= self.min_arm) & \
                 (nT - cT >= self.min_arm) & (nC - cC >= self.min_arm)
            if not ok.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                tl = yT / cT - yC / cC
                tr = (sT - yT) / (nT - cT) - (sC - yC) / (nC - cC)
                crit = (cT + cC) * tl ** 2 + (nT - cT + nC - cC) * tr ** 2 - base
            crit[~ok] = -np.inf
            b = int(np.argmax(crit))
            if crit[b] > best[0]:
                best = (crit[b], j, b)
        if best[1] is None:
            return node
        _, j, b = best
        m = Xb[rows, j] <= b
        left = self._grow(Xb, T, Y, rows[m], d + 1, tree, feats)
        right = self._grow(Xb, T, Y, rows[~m], d + 1, tree, feats)
        tree[node] = (j, b, left, right)
        return node

    @staticmethod
    def _leaf_index(tree, Xb):
        out = np.empty(len(Xb), dtype=int)
        stack = [(0, np.arange(len(Xb)))]
        while stack:
            node, idx = stack.pop()
            t = tree[node]
            if len(t) == 1:
                out[idx] = node
            else:
                m = Xb[idx, t[0]] <= t[1]
                stack += [(t[2], idx[m]), (t[3], idx[~m])]
        return out

    def predict(self, X):
        Xb = GBDT._bin(self, X)
        preds = [np.array([t[i][0] for i in self._leaf_index(t, Xb)]) for t in self.trees]
        return np.mean(preds, 0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def auc(y, s):
    """ROC-AUC via the Mann-Whitney rank statistic (average ranks for ties)."""
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, ranks) / cnt)[inv]
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def top_decile_lift(y, s):
    top = np.argsort(-s)[: len(s) // 10]
    return y[top].mean() / y.mean()


def qini_curve(score, T, Y):
    o = np.argsort(-score)
    t, y = T[o], Y[o]
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    return yt - yc * nt / np.maximum(nc, 1)                    # incremental conversions so far


def qini_coef(score, T, Y):
    q = qini_curve(score, T, Y)
    random_line = np.linspace(0, q[-1], len(q))
    return (q - random_line).mean()                            # area between curve and random


def uplift_at(score, T, Y, frac=0.2):
    top = np.argsort(-score)[: int(frac * len(score))]
    return Y[top][T[top] == 1].mean() - Y[top][T[top] == 0].mean()


def standardize(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-9
    return (tr - mu) / sd, (te - mu) / sd


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t_start = time.time()
    rng = np.random.default_rng(7)
    N = 40000
    feats, churn, fut_spend, latent = simulate_customers(N, rng)
    T, Y, tau_true, p0_true = coupon_campaign(latent, rng)
    names = list(feats)
    X = np.column_stack([feats[k] for k in names])
    rfm_cols = [names.index(c) for c in ("recency", "frequency", "monetary")]
    idx = rng.permutation(N)
    tr, te = idx[: N // 2], idx[N // 2:]
    print(f"customers={N}  churn rate (no order in next {FUT_DAYS}d)={churn.mean():.3f}  "
          f"coupon: treated={T.mean():.2f}  conv T={Y[T == 1].mean():.3f} C={Y[T == 0].mean():.3f}  "
          f"true ATE={tau_true.mean():+.4f}")

    # ---------------- Part A: RFM + k-means (baseline segmentation) ----------------
    print("\n" + "=" * 76 + "\nPART A  RFM + k-means segmentation (baseline)\n" + "=" * 76)
    rfm = np.log1p(X[:, rfm_cols])
    rfm = (rfm - rfm.mean(0)) / rfm.std(0)
    sub = rng.choice(N, 4000, replace=False)
    print("inertia by k: " + "  ".join(f"k={k}:{kmeans(rfm[sub], k, rng)[2]:.0f}" for k in range(2, 8)))
    lab, C, _ = kmeans(rfm, 4, rng)
    order = np.argsort(-C[:, 1])                               # sort segments by frequency
    print(f"{'seg':<4}{'size':>6}{'recency':>9}{'freq':>6}{'AOV':>6}{'churn':>7}{'true uplift':>12}")
    for s, j in enumerate(order):
        m = lab == j
        print(f"{s:<4}{m.sum():>6}{np.median(X[m, rfm_cols[0]]):>9.0f}{np.median(X[m, rfm_cols[1]]):>6.0f}"
              f"{np.median(X[m, rfm_cols[2]]):>6.0f}{churn[m].mean():>7.2f}{tau_true[m].mean():>+12.3f}")
    within_sd = np.mean([tau_true[lab == j].std() for j in range(4)])
    print(f"mean within-segment SD of true uplift = {within_sd:.3f} "
          f"(vs overall SD {tau_true.std():.3f}): segments hide most of the heterogeneity")

    # ---------------- Part B: churn + CLV ----------------
    print("\n" + "=" * 76 + "\nPART B  churn prediction and 90-day CLV\n" + "=" * 76)
    ytr, yte = churn[tr], churn[te]
    res = {"recency rule (score = recency)": X[te, rfm_cols[0]]}
    Rtr, Rte = standardize(np.log1p(X[tr][:, rfm_cols]), np.log1p(X[te][:, rfm_cols]))
    w, b = logreg(Rtr, ytr)
    res["logistic regression on RFM"] = Rte @ w + b
    Atr, Ate = standardize(X[tr], X[te])
    w, b = logreg(Atr, ytr)
    res["LR, all features (raw)"] = Ate @ w + b
    slog = lambda Z: np.log1p(np.abs(Z)) * np.sign(Z)
    Atr, Ate = standardize(slog(X[tr]), slog(X[te]))
    w, b = logreg(Atr, ytr)
    res["LR, all features (log-transformed)"] = Ate @ w + b
    t0 = time.time()
    g_rfm = GBDT(n_trees=200).fit(X[tr][:, rfm_cols], ytr)
    res["GBDT on RFM only"] = g_rfm.predict(X[te][:, rfm_cols])
    g_all = GBDT(n_trees=200).fit(X[tr], ytr)
    res["GBDT, RFM + sequence features"] = g_all.predict(X[te])
    t_gb = time.time() - t0
    print(f"{'churn model':<38}{'ROC-AUC':>8}{'top-10% lift':>14}")
    for k, s in res.items():
        print(f"{k:<38}{auc(yte, s):>8.3f}{top_decile_lift(yte, s):>14.2f}")
    print(f"(two GBDT fits: {t_gb:.1f}s)")
    # which features does the GBDT split on (count of splits)
    used = np.zeros(len(names))
    for tree in g_all.trees:
        for nd in tree:
            if len(nd) == 4:
                used[nd[0]] += 1
    print("most-used GBDT split features: " + ", ".join(
        f"{names[j]}({int(used[j])})" for j in np.argsort(-used)[:5]))

    # CLV: predict next-90-day spend
    naive = X[te, names.index("frequency")] * X[te, names.index("monetary")] * FUT_DAYS / \
        np.maximum(X[te, names.index("tenure")], 30)
    g_clv = GBDT(loss="squared", n_trees=200).fit(X[tr], np.log1p(fut_spend[tr]))
    clv_hat = np.expm1(g_clv.predict(X[te]))

    def spend_capture(pred, frac=0.2):
        top = np.argsort(-pred)[: int(frac * len(pred))]
        return fut_spend[te][top].sum() / fut_spend[te].sum()
    print(f"\n90-day CLV   {'MAE (Rs)':>10}{'spend captured by top 20%':>28}")
    print(f"naive run-rate {np.mean(np.abs(naive - fut_spend[te])):>8.0f}{spend_capture(naive):>28.3f}")
    print(f"GBDT (log1p)   {np.mean(np.abs(clv_hat - fut_spend[te])):>8.0f}{spend_capture(clv_hat):>28.3f}")
    print(f"oracle         {0:>8.0f}{spend_capture(fut_spend[te]):>28.3f}")

    # ---------------- Part C: uplift ----------------
    print("\n" + "=" * 76 + "\nPART C  coupon uplift (randomized campaign, 50/50)\n" + "=" * 76)
    Xtr, Xte, Ttr, Tte, Ytr, Yte = X[tr], X[te], T[tr], T[te], Y[tr], Y[te]
    kw = dict(n_trees=120, lr=0.08, depth=3)
    scores = {}
    t0 = time.time()
    scores["random"] = rng.random(len(te))
    # response model: P(buy | coupon), trained on treated only -> targets "sure things"
    m1 = GBDT(**kw).fit(Xtr[Ttr == 1], Ytr[Ttr == 1])
    m0 = GBDT(**kw, seed=1).fit(Xtr[Ttr == 0], Ytr[Ttr == 0])
    mu1_te, mu0_te = m1.predict(Xte), m0.predict(Xte)
    scores["response model P(Y|T=1)"] = mu1_te
    scores["churn-risk targeting"] = g_all.predict(Xte)
    # RFM-segment targeting: segment-level ATE estimated on train
    lab_tr, lab_te = lab[tr], lab[te]
    seg_ate = {j: Ytr[(lab_tr == j) & (Ttr == 1)].mean() - Ytr[(lab_tr == j) & (Ttr == 0)].mean()
               for j in range(4)}
    scores["RFM segment ATE"] = np.array([seg_ate[j] for j in lab_te]) + 1e-6 * rng.random(len(te))
    # S-learner: one model with T as a feature
    s_model = GBDT(**kw, seed=2).fit(np.c_[Xtr, Ttr], Ytr)
    scores["S-learner"] = s_model.predict(np.c_[Xte, np.ones(len(te))]) - \
        s_model.predict(np.c_[Xte, np.zeros(len(te))])
    # T-learner
    scores["T-learner"] = mu1_te - mu0_te
    # X-learner (Kunzel et al. 2019): impute individual effects, regress them, blend by propensity
    D1 = Ytr[Ttr == 1] - m0.predict(Xtr[Ttr == 1])
    D0 = m1.predict(Xtr[Ttr == 0]) - Ytr[Ttr == 0]
    kw_tau = dict(loss="squared", n_trees=100, lr=0.05, depth=3, min_hess=80)
    tau1 = GBDT(**kw_tau, seed=3).fit(Xtr[Ttr == 1], D1).predict(Xte)
    tau0 = GBDT(**kw_tau, seed=4).fit(Xtr[Ttr == 0], D0).predict(Xte)
    e = 0.5
    scores["X-learner"] = e * tau0 + (1 - e) * tau1
    # DR-learner with 2-fold cross-fitting: AIPW pseudo-outcome, then regress it on X
    folds = rng.permutation(len(tr)) % 2
    pseudo = np.zeros(len(tr))
    for f in (0, 1):
        a, bm = folds != f, folds == f
        mu1 = GBDT(**kw, seed=5).fit(Xtr[a & (Ttr == 1)], Ytr[a & (Ttr == 1)]).predict(Xtr[bm])
        mu0 = GBDT(**kw, seed=6).fit(Xtr[a & (Ttr == 0)], Ytr[a & (Ttr == 0)]).predict(Xtr[bm])
        t_, y_ = Ttr[bm], Ytr[bm]
        pseudo[bm] = mu1 - mu0 + t_ * (y_ - mu1) / e - (1 - t_) * (y_ - mu0) / (1 - e)
    scores["DR-learner"] = GBDT(**kw_tau, seed=7).fit(Xtr, pseudo).predict(Xte)
    t_meta = time.time() - t0
    t0 = time.time()
    scores["causal forest (honest)"] = CausalForest(n_trees=100).fit(Xtr, Ttr, Ytr).predict(Xte)
    t_cf = time.time() - t0
    scores["oracle (true tau)"] = tau_true[te]

    # budget: 20% of customers get a coupon. Coupon cost Rs 30, paid only when an order is
    # placed with it; margin per incremental order Rs 250 (both illustrative)
    MARGIN, COST = 250.0, 30.0
    k = int(0.2 * len(te))
    print(f"(meta-learners {t_meta:.1f}s, causal forest {t_cf:.1f}s)\n")
    print(f"{'targeting policy':<26}{'Qini coef':>10}{'uplift@20%':>11}{'true@20%':>9}"
          f"{'corr(tau)':>10}{'profit@20% (Rs)':>17}")
    for name, s in scores.items():
        top = np.argsort(-s)[:k]
        true_top = tau_true[te][top]
        # expected profit of coupons sent to the top 20%: incremental orders earn margin,
        # every order placed with a coupon (incremental or not) costs the coupon
        p0_top = p0_true[te][top]
        profit = MARGIN * true_top.sum() - COST * (p0_top + true_top).sum()
        corr = np.corrcoef(s, tau_true[te])[0, 1] if name != "random" else 0.0
        print(f"{name:<26}{qini_coef(s, Tte, Yte):>10.2f}{uplift_at(s, Tte, Yte):>11.3f}"
              f"{true_top.mean():>9.3f}{corr:>10.2f}{profit:>17,.0f}")
    print("Qini coef = mean gap between the Qini curve and the random line (incremental\n"
          "conversions, observed outcomes on the test half). true@20% uses the simulator's tau.")
    print(f"\ntotal runtime {time.time() - t_start:.1f}s")
