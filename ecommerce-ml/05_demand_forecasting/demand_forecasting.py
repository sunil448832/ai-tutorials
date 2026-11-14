"""Global SKU-level demand forecasting from scratch (NumPy only).

A catalog of 60 SKUs (fast movers, mid movers and intermittent long-tail items) with
trend, category-level weekly seasonality, planned discounts and festive sale events
(pre-sale dip, spike, post-sale hangover). Rolling 7-day-ahead forecasts over the last
14 weeks, compared on WAPE:

  baselines   seasonal naive, per-SKU Holt-Winters (ETS), Croston/SBA for the long tail
  modern      ONE global gradient-boosted tree model (Poisson objective, histogram
              splits, log-scale offset: a mini LightGBM) on lag / calendar / promo features
              ONE global MLP that maps a scaled 28-day window + the known future promo
              plan to all 7 horizons at once (a stripped-down N-BEATS / MQ-style
              multi-horizon network)
  uncertainty split-conformal P90 on top of the GBDT, scored with pinball loss.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # tiny matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

H = 7            # forecast horizon (days) and the gap between rolling origins
N_DAYS = 728     # two years, day 0 is a Monday
N_TEST = 14 * 7  # last 14 weeks are the test period
N_CAL = 8 * 7    # 8 weeks before test are the conformal calibration window
EVENTS = [(100, 3, 1.4), (280, 5, 2.2), (465, 3, 1.4), (645, 5, 2.2)]  # start, len, traffic boost


# ===================================================================== data
def make_catalog(n_sku=60, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(N_DAYS)
    dow = t % 7
    cat_weekly = np.array([[0.90, 0.85, 0.90, 0.95, 1.05, 1.20, 1.25],   # fashion: weekend heavy
                           [1.05, 1.00, 1.00, 1.00, 1.00, 0.95, 1.00],   # grocery-like: flat
                           [0.95, 0.95, 0.95, 1.00, 1.05, 1.05, 1.10],   # home
                           [1.10, 1.05, 1.00, 0.95, 0.95, 0.95, 1.00]])  # electronics accessories
    sale = np.zeros(N_DAYS)                       # event tier: 0 none, 1 small sale, 2 festive sale
    pre = np.zeros(N_DAYS, bool)
    post = np.zeros(N_DAYS, bool)
    boost = np.ones(N_DAYS)
    for s, ln, b in EVENTS:
        sale[s:s + ln] = 2 if b > 2 else 1
        boost[s:s + ln] = b
        if b > 2:                                 # big festive sale shifts demand in time
            pre[s - 3:s], boost[s - 3:s] = True, 0.8
            post[s + ln:s + ln + 3], boost[s + ln:s + ln + 3] = True, 0.85

    segment = np.array([0] * 20 + [1] * 25 + [2] * 15)       # fast / mid / intermittent
    level = np.where(segment == 0, rng.uniform(30, 120, n_sku),
                     np.where(segment == 1, rng.uniform(5, 20, n_sku), rng.uniform(0.2, 1.0, n_sku)))
    cat = rng.integers(0, 4, n_sku)
    elast = rng.uniform(-3.0, -1.2, n_sku)                    # SKU-level discount response
    Y = np.zeros((n_sku, N_DAYS))
    D = np.zeros((n_sku, N_DAYS))                             # planned discount fraction
    for i in range(n_sku):
        disc = np.zeros(N_DAYS)
        for s, ln, _ in EVENTS:                               # every SKU joins every sale
            disc[s:s + ln] = rng.choice([0.1, 0.2, 0.3, 0.4])
        for _ in range(4):                                    # seller-run promos outside sales
            s = rng.integers(30, N_DAYS - 10)
            if not sale[s:s + 7].any():
                disc[s:s + 7] = rng.choice([0.1, 0.15, 0.2])
        trend = 1 + rng.uniform(-0.3, 0.6) * t / 365
        yearly = 1 + 0.1 * np.sin(2 * np.pi * (t + rng.integers(365)) / 365)
        lam = level[i] * trend * yearly * cat_weekly[cat[i], dow] * boost * (1 - disc) ** elast[i]
        k = 8.0                                               # gamma-Poisson = negative binomial
        Y[i] = rng.poisson(lam * rng.gamma(k, 1 / k, N_DAYS))
        D[i] = disc
    return Y, D, dow, sale, pre, post, segment, cat


# ===================================================================== metrics
def wape(y, f):
    return np.abs(y - f).sum() / max(y.sum(), 1e-9)


def pinball(y, q, tau):
    d = y - q
    return np.mean(np.maximum(tau * d, (tau - 1) * d))


# ===================================================================== baselines
def seasonal_naive(Y, start):
    F = np.zeros((Y.shape[0], N_DAYS - start))
    for o in range(start, N_DAYS, H):
        for h in range(H):
            if o + h < N_DAYS:
                F[:, o + h - start] = Y[:, o - 7 + h]
    return F


def holt_winters(y, a, b, g, m=7):
    """Additive Holt-Winters filter. Returns level, trend, season (season[t] = index for t)."""
    n = len(y)
    lev, tr, sea = np.empty(n), np.empty(n), np.empty(n + m)
    l, bb = y[:m].mean(), (y[m:2 * m].mean() - y[:m].mean()) / m
    sea[:m] = y[:m] - l
    sse = 0.0
    for t in range(n):
        s = sea[t]
        if t >= 2 * m:
            sse += (y[t] - l - bb - s) ** 2
        ln = a * (y[t] - s) + (1 - a) * (l + bb)
        bb = b * (ln - l) + (1 - b) * bb
        sea[t + m] = g * (y[t] - ln) + (1 - g) * s
        l = ln
        lev[t], tr[t] = l, bb
    return lev, tr, sea, sse


def holt_winters_forecast(Y, fit_end, start):
    F = np.zeros((Y.shape[0], N_DAYS - start))
    for i, y in enumerate(Y):
        best = min(((holt_winters(y[:fit_end], a, b, g)[3], a, b, g)
                    for a in (0.05, 0.15, 0.3) for b in (0.0, 0.02) for g in (0.05, 0.2, 0.4)))
        lev, tr, sea, _ = holt_winters(y, *best[1:])
        for o in range(start, N_DAYS, H):
            for h in range(1, H + 1):
                t = o + h - 1
                if t < N_DAYS:
                    F[i, t - start] = lev[o - 1] + h * tr[o - 1] + sea[t]
    return np.maximum(F, 0)


def sba_forecast(Y, start, alpha=0.2):
    """Croston with the Syntetos-Boylan bias correction; flat forecast from each origin."""
    F = np.zeros((Y.shape[0], N_DAYS - start))
    for i, y in enumerate(Y):
        nz = np.flatnonzero(y)
        z, p, q = (y[nz[0]], nz[0] + 1.0, 1) if len(nz) else (0.0, 1.0, 1)
        path = np.empty(N_DAYS)
        for t in range(N_DAYS):
            path[t] = (1 - alpha / 2) * z / p
            if y[t] > 0:
                z, p, q = alpha * y[t] + (1 - alpha) * z, alpha * q + (1 - alpha) * p, 1
            else:
                q += 1
        for o in range(start, N_DAYS, H):
            F[i, o - start:o - start + H] = path[o]   # forecast made with data up to o-1
    return F


# ===================================================================== global GBDT
FEATURES = ["lag7/s", "lag14/s", "lag21/s", "lag28/s", "mean7/s", "dow_mean4/s", "log_scale",
            "discount", "disc_lag7", "sale_tier", "pre_sale", "post_sale", "dow", "category"]


def build_rows(Y, D, dow, sale, pre, post, cat, t_from, t_to):
    """One row per (SKU, day t). Every y-derived feature uses data up to t-7 only, so a
    single model serves every horizon 1..7 from a weekly origin (direct strategy).
    discount/sale flags for day t come from the promo calendar, known in advance.
    Returns X, y, offset = log(scale): the model predicts a multiplicative deviation."""
    rows, ys, offs = [], [], []
    for i in range(Y.shape[0]):
        y = Y[i]
        clean = ~((sale > 0) | pre | post) & (D[i] == 0)
        for t in range(t_from, t_to):
            w = slice(t - 34, t - 6)                          # 28 days ending at t-7
            cw = y[w][clean[w]]
            s = (cw.mean() if len(cw) >= 7 else y[w].mean()) + 0.1
            rows.append([y[t - 7] / s, y[t - 14] / s, y[t - 21] / s, y[t - 28] / s,
                         y[t - 13:t - 6].mean() / s, y[[t - 7, t - 14, t - 21, t - 28]].mean() / s,
                         np.log(s), D[i, t], D[i, t - 7], sale[t], pre[t], post[t],
                         dow[t], cat[i]])
            ys.append(y[t])
            offs.append(np.log(s))
    return np.array(rows, float), np.array(ys), np.array(offs)


class HistGBDT:
    """Second-order (Newton) gradient boosting with histogram splits, level-wise trees.
    Poisson objective with log link: F = offset + sum of trees, mu = exp(F),
    g = mu - y, h = mu. Split gain and leaf weights are the XGBoost formulas."""

    def __init__(self, n_trees=150, depth=5, lr=0.1, lam=1.0, min_hess=5.0, n_bins=32,
                 max_leaf=1.0):
        self.n_trees, self.depth, self.lr, self.lam = n_trees, depth, lr, lam
        self.min_hess, self.n_bins, self.max_leaf = min_hess, n_bins, max_leaf

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j], side="right")
                         for j in range(X.shape[1])], 1).astype(np.int64)

    def fit(self, X, y, offset):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) <= self.n_bins:                   # low cardinality: split between values
                self.edges.append((u[:-1] + u[1:]) / 2)
            else:                                       # quantile bins; rare values keep a bin
                self.edges.append(np.unique(np.quantile(X[:, j], qs)))
        B = self._bin(X)
        n, nf = B.shape
        nb = self.n_bins
        rows = np.arange(n)
        self.base = np.log(y.sum() / np.exp(offset).sum())
        F = offset + self.base
        self.trees = []
        for _ in range(self.n_trees):
            mu = np.exp(F)
            g, h = mu - y, mu
            node = np.zeros(n, np.int64)
            tree = []                                   # per level: (feature, bin) per node
            for d in range(self.depth):
                nn = 2 ** d
                G = np.zeros((nn, nf, nb))
                Hs = np.zeros((nn, nf, nb))
                for j in range(nf):
                    key = node * nb + B[:, j]
                    G[:, j] = np.bincount(key, g, nn * nb).reshape(nn, nb)
                    Hs[:, j] = np.bincount(key, h, nn * nb).reshape(nn, nb)
                GL, HL = G.cumsum(2), Hs.cumsum(2)
                Gt, Ht = GL[:, :, -1:], HL[:, :, -1:]
                GR, HR = Gt - GL, Ht - HL
                gain = (GL ** 2 / (HL + self.lam) + GR ** 2 / (HR + self.lam)
                        - Gt ** 2 / (Ht + self.lam))
                gain[(HL < self.min_hess) | (HR < self.min_hess)] = -np.inf
                flat = gain.reshape(nn, -1).argmax(1)
                fj, fb = flat // nb, flat % nb
                ok = gain.reshape(nn, -1)[np.arange(nn), flat] > 1e-9
                fb = np.where(ok, fb, nb)               # no useful split: all rows go left
                tree.append((fj, fb))
                node = 2 * node + (B[rows, fj[node]] > fb[node])
            Gl = np.bincount(node, g, 2 ** self.depth)
            Hl = np.bincount(node, h, 2 ** self.depth)
            leaf = np.clip(-Gl / (Hl + self.lam), -self.max_leaf, self.max_leaf) * self.lr
            self.trees.append((tree, leaf))
            F = F + leaf[node]
        return self

    def predict(self, X, offset):
        B = self._bin(X)
        rows = np.arange(len(B))
        F = offset + self.base
        for tree, leaf in self.trees:
            node = np.zeros(len(B), np.int64)
            for fj, fb in tree:
                node = 2 * node + (B[rows, fj[node]] > fb[node])
            F = F + leaf[node]
        return np.exp(F)

    def split_share(self):
        c = np.zeros(len(self.edges))
        for tree, _ in self.trees:
            for fj, fb in tree:
                np.add.at(c, fj[fb < self.n_bins], 1)
        return c / c.sum()


# ===================================================================== global MLP
def mlp_windows(Y, D, sale, pre, post, dow, origins):
    """Sample = (SKU, origin o). Input: last 28 days / scale, log scale, next-7-day
    discount + event flags (known future covariates), origin day-of-week one-hot.
    Target: next 7 days / scale. Scale = mean of the last 28 days + 0.1."""
    Xs, Ts, Ss = [], [], []
    ev = np.stack([sale, pre, post], 1).astype(float)
    n = len(Y)
    for o in origins:
        win = Y[:, o - 28:o]
        s = win.mean(1, keepdims=True) + 0.1
        fut = np.minimum(np.arange(o, o + H), N_DAYS - 1)
        x = np.c_[win / s, np.log(s), D[:, fut], D[:, o - 7:o],
                  np.repeat(ev[fut].reshape(1, -1), n, 0),
                  np.repeat(np.eye(7)[dow[o]][None], n, 0)]
        Xs.append(x)
        Ts.append(Y[:, fut] / s)
        Ss.append(s[:, 0])
    return np.concatenate(Xs), np.concatenate(Ts), np.concatenate(Ss)


def train_mlp(X, T, hidden=64, epochs=30, lr=2e-3, batch=256, seed=0):
    """2-hidden-layer ReLU MLP, 7 outputs (one per horizon), L1 loss, Adam."""
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    params = [rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], hidden)), np.zeros(hidden),
              rng.normal(0, np.sqrt(2 / hidden), (hidden, hidden)), np.zeros(hidden),
              rng.normal(0, np.sqrt(1 / hidden), (hidden, T.shape[1])), np.zeros(T.shape[1])]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = perm[s:s + batch]
            x, t = Xn[idx], T[idx]
            W1, b1, W2, b2, W3, b3 = params
            z1 = x @ W1 + b1
            a1 = np.maximum(z1, 0)
            z2 = a1 @ W2 + b2
            a2 = np.maximum(z2, 0)
            out = a2 @ W3 + b3
            dout = np.sign(out - t) / len(idx)          # L1: robust to spikes, targets the median
            da2 = dout @ W3.T * (z2 > 0)
            da1 = da2 @ W2.T * (z1 > 0)
            grads = [x.T @ da1, da1.sum(0), a1.T @ da2, da2.sum(0), a2.T @ dout, dout.sum(0)]
            step += 1
            for k, gk in enumerate(grads):
                m[k] = 0.9 * m[k] + 0.1 * gk
                v[k] = 0.999 * v[k] + 0.001 * gk ** 2
                params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)

    def predict(Xq):
        W1, b1, W2, b2, W3, b3 = params
        a1 = np.maximum(((Xq - mu) / sd) @ W1 + b1, 0)
        a2 = np.maximum(a1 @ W2 + b2, 0)
        return np.maximum(a2 @ W3 + b3, 0)
    return predict


# ===================================================================== main
def main():
    Y, D, dow, sale, pre, post, segment, cat = make_catalog()
    n_sku = len(Y)
    test0 = N_DAYS - N_TEST
    cal0 = test0 - N_CAL
    seg_names = ["fast", "mid", "intermittent"]
    print(f"Catalog: {n_sku} SKUs x {N_DAYS} days; train days 35..{cal0 - 1}, "
          f"calibration {cal0}..{test0 - 1}, test {test0}..{N_DAYS - 1}")
    for s in range(3):
        ys = Y[segment == s]
        print(f"  {seg_names[s]:<13} {np.sum(segment == s):>2} SKUs, mean {ys.mean():6.2f} units/day, "
              f"zero days {np.mean(ys == 0):.0%}")
    print("  test window contains a 5-day festive sale (days 645-649) and seller promos")

    Yt = Y[:, test0:]
    event = ((sale > 0) | pre | post)[test0:][None].repeat(n_sku, 0)
    promo = (D[:, test0:] > 0) | event
    fc = {}

    fc["seasonal naive"] = seasonal_naive(Y, test0)
    fc["Holt-Winters per SKU"] = holt_winters_forecast(Y, test0, test0)
    hw_sba = fc["Holt-Winters per SKU"].copy()
    hw_sba[segment == 2] = sba_forecast(Y[segment == 2], test0)
    fc["HW + SBA for long tail"] = hw_sba

    # ---- global GBDT: fit on train, calibrate on cal, evaluate on test
    Xtr, ytr, otr = build_rows(Y, D, dow, sale, pre, post, cat, 35, cal0)
    Xca, yca, oca = build_rows(Y, D, dow, sale, pre, post, cat, cal0, test0)
    Xte, _, ote = build_rows(Y, D, dow, sale, pre, post, cat, test0, N_DAYS)
    gb = HistGBDT().fit(Xtr, ytr, otr)
    fc["global GBDT (Poisson)"] = gb.predict(Xte, ote).reshape(n_sku, N_TEST)

    # ---- global MLP, multi-horizon output, trained on every daily origin in train
    Xm, Tm, _ = mlp_windows(Y, D, sale, pre, post, dow, np.arange(35, cal0 - H + 1))
    mlp = train_mlp(Xm, Tm)
    te_orig = np.arange(test0, N_DAYS, H)
    Xq, _, Sq = mlp_windows(Y, D, sale, pre, post, dow, te_orig)
    P = (mlp(Xq) * Sq[:, None]).reshape(len(te_orig), n_sku, H).transpose(1, 0, 2)
    fc["global MLP (multi-horizon)"] = P.reshape(n_sku, -1)[:, :N_TEST]
    fc["ensemble GBDT + MLP"] = 0.5 * (fc["global GBDT (Poisson)"] + fc["global MLP (multi-horizon)"])

    print(f"\nTrain rows for the global GBDT: {len(ytr)} (all SKUs pooled), MLP windows: {len(Xm)}")
    print("Rolling 7-day-ahead forecasts, WAPE on the 14-week test period")
    print(f"  {'model':<28}{'all':>7}{'fast':>7}{'mid':>7}{'interm.':>9}{'normal':>8}{'promo/event':>13}")
    for k, F in fc.items():
        seg_w = [wape(Yt[segment == s], F[segment == s]) for s in range(3)]
        print(f"  {k:<28}{wape(Yt, F):>7.3f}{seg_w[0]:>7.3f}{seg_w[1]:>7.3f}{seg_w[2]:>9.3f}"
              f"{wape(Yt[~promo], F[~promo]):>8.3f}{wape(Yt[promo], F[promo]):>13.3f}")

    print("\n  Festive-sale days, total units over all SKUs (actual vs forecast):")
    for d in np.flatnonzero(sale[test0:]):
        print(f"    day {test0 + d}: actual {Yt[:, d].sum():5.0f} | snaive {fc['seasonal naive'][:, d].sum():5.0f}"
              f" | HW {fc['Holt-Winters per SKU'][:, d].sum():5.0f}"
              f" | GBDT {fc['global GBDT (Poisson)'][:, d].sum():5.0f}"
              f" | MLP {fc['global MLP (multi-horizon)'][:, d].sum():5.0f}")

    imp = gb.split_share()
    top = np.argsort(-imp)[:6]
    print("\n  GBDT split share by feature: " + ", ".join(f"{FEATURES[j]} {imp[j]:.0%}" for j in top))

    # ---- split-conformal P90 on the GBDT: score = (y - yhat) / sqrt(yhat + 1)
    yhat_ca = gb.predict(Xca, oca)
    score = (yca - yhat_ca) / np.sqrt(yhat_ca + 1)
    level = min(1.0, np.ceil((len(score) + 1) * 0.9) / len(score))
    qhat = np.quantile(score, level)
    yhat_te = fc["global GBDT (Poisson)"].ravel()
    p90 = yhat_te + qhat * np.sqrt(yhat_te + 1)
    y_flat = Yt.ravel()
    sn_p90 = fc["seasonal naive"].ravel() * 1.3        # common heuristic: point forecast + 30%
    print(f"\n  P90 forecasts (split conformal on the 8 calibration weeks, qhat = {qhat:.2f}):")
    print(f"    {'method':<30}{'coverage':>9}{'pinball@0.9':>13}")
    for name, q in [("GBDT mean, used as P90", yhat_te), ("seasonal naive x 1.3", sn_p90),
                    ("GBDT + conformal P90", p90)]:
        print(f"    {name:<30}{np.mean(y_flat <= q):>9.2f}{pinball(y_flat, q, 0.9):>13.3f}")
    cov = [np.mean(y_flat[np.repeat(segment == s, N_TEST)] <= p90[np.repeat(segment == s, N_TEST)])
           for s in range(3)]
    print("    conformal P90 coverage by segment: "
          + ", ".join(f"{seg_names[s]} {cov[s]:.2f}" for s in range(3)))


if __name__ == "__main__":
    main()
