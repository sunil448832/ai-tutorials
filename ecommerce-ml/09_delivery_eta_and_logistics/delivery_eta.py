"""Delivery promise (ETA) prediction with calibrated P90 promises.

Baselines : static zone SLA table, linear regression (OLS) + a global safety buffer.
Current   : quantile GBDT (histogram trees, pinball loss), and a DeepETA-style network
            (embeddings for every feature, MLP, residual over the routing-engine ETA,
            non-crossing P50/P90 heads trained with pinball loss).
Promise   : split-conformal calibration of the P90, globally and per segment (Mondrian).

The P90 is the promise shown on the product page ("Delivery by Thu"). We report MAE of the
P50, pinball loss of the P90, and how often the promise is kept, overall and by segment.

NumPy + standard library only. Run: python3 delivery_eta.py   (about 20 s)
"""
import numpy as np

ZONES = ["intra_city", "intra_state", "metro_metro", "rest_of_india", "special"]  # special = NE, J&K, islands
TAU = 0.9


# --------------------------------------------------------------------------- data
def make_shipments(n=60_000, n_sellers=600, n_pins=1500, seed=3):
    rng = np.random.default_rng(seed)
    zone = rng.choice(5, n, p=[0.18, 0.27, 0.2, 0.3, 0.05])
    lo = np.array([5, 50, 800, 300, 1500])
    hi = np.array([40, 400, 2000, 2500, 3500])
    dist = lo[zone] + rng.random(n) * (hi - lo)[zone]                  # km
    courier = rng.choice(3, n, p=[0.5, 0.3, 0.2])
    seller = rng.integers(0, n_sellers, n)
    pin = rng.integers(0, n_pins, n)
    pin_tier3 = rng.random(n_pins) < 0.4
    tier3 = pin_tier3[pin]
    sale = rng.random(n) < 0.1                                         # sale-event week
    weekend = rng.random(n) < 2 / 7
    after_cutoff = rng.random(n) < 0.35
    monsoon = rng.random(n) < 0.25
    weight = np.exp(rng.normal(-0.5, 0.7, n))                          # kg

    seller_handling = rng.gamma(2.0, 0.4, n_sellers)                   # true mean pickup delay
    pin_lastmile = rng.gamma(1.5, 0.25, n_pins) + 0.6 * pin_tier3      # true last-mile delay
    # what history tables show (noisy estimates); the network gets the raw ids instead
    seller_hist = (seller_handling + rng.normal(0, 0.1, n_sellers))[seller]
    pin_hist = (pin_lastmile + rng.normal(0, 0.2, n_pins))[pin]

    route_eta = 0.5 + dist / 600                                       # routing engine: road km / speed
    air = zone == 2                                                    # metro-metro moves by air
    linehaul = np.where(air, 1.0 + dist / 2500, 0.5 + dist / 450) + 1.2 * (zone == 4)
    linehaul += np.select([courier == 1, courier == 2], [np.where(zone >= 3, 0.6, -0.3), 0.1], 0.0)
    linehaul *= 1 + 0.45 * sale * (zone >= 1)                          # hub congestion in sale weeks
    pickup = seller_handling[seller] + 0.6 * after_cutoff + 0.5 * weekend + 0.5 * sale
    lastmile = pin_lastmile[pin] + 0.7 * monsoon * tier3
    scale = 0.1 + 0.1 * zone + 0.5 * sale + 0.25 * tier3 + 0.25 * monsoon * tier3
    y = pickup + linehaul + lastmile + 0.15 * np.log1p(weight) + rng.gamma(2.0, scale)

    num = np.column_stack([zone, courier, dist, route_eta, tier3, sale, weekend, after_cutoff,
                           monsoon, np.log1p(weight), seller_hist, pin_hist]).astype(float)
    names = ["zone", "courier", "distance_km", "route_eta", "tier3", "sale_week", "weekend",
             "after_cutoff", "monsoon", "log1p_kg", "seller_handling_hist", "pincode_lastmile_hist"]
    ids = dict(seller=seller, pin=pin)
    return num, ids, y, names


# --------------------------------------------------------------------------- baselines
def add_bias(X):
    return np.column_stack([np.ones(len(X)), X])


def onehot_design(num):
    """Linear-model design: one-hot zone and courier, everything else as is."""
    zone, courier = num[:, 0].astype(int), num[:, 1].astype(int)
    oz = (zone[:, None] == np.arange(1, 5)).astype(float)
    oc = (courier[:, None] == np.arange(1, 3)).astype(float)
    return np.column_stack([oz, oc, num[:, 2:]])


def pinball(y, q, tau):
    r = y - q
    return float(np.mean(np.maximum(tau * r, (tau - 1) * r)))


# --------------------------------------------------------------------------- quantile GBDT
class QuantileGBDT:
    """Histogram GBDT for the pinball loss (what LightGBM's objective='quantile' does).

    Gradient of rho_tau(y - F) w.r.t. F is g = 1[y < F] - tau, with unit hessian. Trees are grown
    on (g, h) with the usual gain G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam); then each leaf
    is re-fit to the tau-quantile of the residuals that land in it (Friedman's quantile TreeBoost).
    """

    def __init__(self, tau, n_trees=500, depth=5, lr=0.1, lam=1.0, min_rows=40, n_bins=32, patience=30):
        self.tau, self.n_trees, self.depth, self.lr, self.lam = tau, n_trees, depth, lr, lam
        self.min_rows, self.n_bins, self.patience = min_rows, n_bins, patience

    def _bin(self, X):
        return np.stack([np.searchsorted(e, X[:, j], side="right") for j, e in enumerate(self.edges)],
                        1).astype(np.int64)

    def _route(self, tree, Xb):
        feats, thrs, _ = tree
        node = np.zeros(len(Xb), dtype=np.int64)
        for f, t in zip(feats, thrs):
            node = 2 * node + (Xb[np.arange(len(Xb)), f[node]] > t[node])
        return node

    def fit(self, X, y, Xv, yv):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb, Xvb = self._bin(X), self._bin(Xv)
        n, d, nb = len(y), X.shape[1], self.n_bins
        self.base = np.quantile(y, self.tau)
        F, Fv = np.full(n, self.base), np.full(len(yv), self.base)
        self.trees, best, best_k, wait = [], np.inf, 0, 0
        for k in range(self.n_trees):
            g, h = (y < F) - self.tau, np.ones(n)
            node, feats, thrs = np.zeros(n, dtype=np.int64), [], []
            for lvl in range(self.depth):
                nn = 2 ** lvl
                G, H = np.bincount(node, g, nn), np.bincount(node, h, nn)
                idx = (np.arange(d) * nn * nb + node[:, None] * nb + Xb).ravel()
                GL = np.cumsum(np.bincount(idx, np.repeat(g, d), d * nn * nb).reshape(d, nn, nb), 2)
                HL = np.cumsum(np.bincount(idx, np.repeat(h, d), d * nn * nb).reshape(d, nn, nb), 2)
                GR, HR = G[None, :, None] - GL, H[None, :, None] - HL
                gain = GL ** 2 / (HL + self.lam) + GR ** 2 / (HR + self.lam) - (G ** 2 / (H + self.lam))[None, :, None]
                gain[(HL < self.min_rows) | (HR < self.min_rows)] = -np.inf
                flat = gain.transpose(1, 0, 2).reshape(nn, d * nb)
                kb = flat.argmax(1)
                ok = flat[np.arange(nn), kb] > 0
                bf = np.where(ok, kb // nb, 0)
                bt = np.where(ok, kb % nb, nb)                         # nb = "no split", all go left
                feats.append(bf)
                thrs.append(bt)
                node = 2 * node + (Xb[np.arange(n), bf[node]] > bt[node])
            r = y - F
            leaf = np.zeros(2 ** self.depth)
            order = np.lexsort((r, node))                              # residuals sorted within leaf
            starts = np.searchsorted(node[order], np.arange(2 ** self.depth))
            ends = np.searchsorted(node[order], np.arange(2 ** self.depth), side="right")
            for l in np.flatnonzero(ends > starts):
                leaf[l] = np.quantile(r[order[starts[l]:ends[l]]], self.tau)
            tree = (feats, thrs, self.lr * leaf)
            self.trees.append(tree)
            F += tree[2][node]
            Fv += tree[2][self._route(tree, Xvb)]
            loss = pinball(yv, Fv, self.tau)
            if loss < best - 1e-6:
                best, best_k, wait = loss, k + 1, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.trees = self.trees[:best_k]
        return self

    def predict(self, X):
        Xb = self._bin(X)
        F = np.full(len(X), self.base)
        for tree in self.trees:
            F += tree[2][self._route(tree, Xb)]
        return F


# --------------------------------------------------------------------------- DeepETA-style network
class DeepETALite:
    """Every feature becomes an embedding (continuous ones are quantile-bucketised first),
    the embeddings are concatenated and fed to a 2-layer MLP, and the net predicts the
    residual over the routing-engine ETA. Two heads: q50 and q90 = q50 + softplus(.)
    so the quantiles never cross. Loss: pinball(0.5) + pinball(0.9). Adam, mini-batches.
    (Uber's DeepETA puts a linear transformer over the feature embeddings; here an MLP.)
    """

    def __init__(self, dim=8, hidden=64, epochs=12, batch=256, lr=3e-3, l2=1e-5, n_buckets=16, use_ids=True, seed=0):
        self.use_ids = use_ids
        self.dim, self.hidden, self.epochs, self.batch = dim, hidden, epochs, batch
        self.lr, self.l2, self.n_buckets, self.rng = lr, l2, n_buckets, np.random.default_rng(seed)

    def _tokens(self, num, ids):
        cols = []
        for j in range(num.shape[1]):
            v = num[:, j]
            cols.append(np.searchsorted(self.cuts[j], v, side="right") if self.cuts[j] is not None
                        else v.astype(np.int64))
        if self.use_ids:
            cols += [ids["seller"], ids["pin"]]
        return np.column_stack(cols) + self.offsets                    # one shared table, offset per field

    def fit(self, num, ids, y):
        self.cuts = []
        for j in range(num.shape[1]):
            u = np.unique(num[:, j])
            self.cuts.append(None if len(u) <= 5 else
                             np.unique(np.quantile(num[:, j], np.linspace(0, 1, self.n_buckets + 1)[1:-1])))
        card = [int(num[:, j].max()) + 1 if c is None else len(c) + 1 for j, c in enumerate(self.cuts)]
        if self.use_ids:
            card += [int(ids["seller"].max()) + 1, int(ids["pin"].max()) + 1]
        self.offsets = np.concatenate([[0], np.cumsum(card)[:-1]])
        self.n_fields = len(card)
        T = self._tokens(num, ids)
        base = num[:, 3]                                               # route_eta
        r = y - base
        self.mu, self.sd = r.mean(), r.std()
        t = (r - self.mu) / self.sd
        D, Hd = self.n_fields * self.dim, self.hidden
        g = self.rng.normal
        self.p = dict(E=g(0, 0.05, (sum(card), self.dim)),
                      W1=g(0, np.sqrt(2 / D), (D, Hd)), b1=np.zeros(Hd),
                      W2=g(0, np.sqrt(2 / Hd), (Hd, Hd)), b2=np.zeros(Hd),
                      W3=g(0, 0.01, (Hd, 2)), b3=np.array([0.0, 0.5]))
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        step = 0
        for _ in range(self.epochs):
            for bi in np.array_split(self.rng.permutation(len(t)), len(t) // self.batch):
                step += 1
                grads = self._backward(T[bi], t[bi])
                for k in self.p:                                      # Adam with bias correction
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * grads[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** step), v2[k] / (1 - 0.999 ** step)
                    self.p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        return self

    def _forward(self, T):
        p = self.p
        e = p["E"][T].reshape(len(T), -1)
        a1 = e @ p["W1"] + p["b1"]
        h1 = np.maximum(a1, 0)
        a2 = h1 @ p["W2"] + p["b2"]
        h2 = np.maximum(a2, 0)
        o = h2 @ p["W3"] + p["b3"]
        sp = np.logaddexp(0, o[:, 1])                                  # softplus gap
        return e, a1, h1, a2, h2, o, o[:, 0], o[:, 0] + sp

    def _backward(self, T, t):
        p, B = self.p, len(T)
        e, a1, h1, a2, h2, o, q50, q90 = self._forward(T)
        d50 = ((t < q50) - 0.5) / B                                    # d pinball / d q
        d90 = ((t < q90) - TAU) / B
        do = np.column_stack([d50 + d90, d90 / (1 + np.exp(-o[:, 1]))])
        gr = {"W3": h2.T @ do, "b3": do.sum(0)}
        dh2 = (do @ p["W3"].T) * (a2 > 0)
        gr["W2"], gr["b2"] = h1.T @ dh2, dh2.sum(0)
        dh1 = (dh2 @ p["W2"].T) * (a1 > 0)
        gr["W1"], gr["b1"] = e.T @ dh1, dh1.sum(0)
        de = (dh1 @ p["W1"].T).reshape(B, self.n_fields, self.dim)
        gE = np.zeros_like(p["E"])
        np.add.at(gE, T.ravel(), de.reshape(-1, self.dim))
        gr["E"] = gE
        for k in ["W1", "W2", "W3", "E"]:
            gr[k] += self.l2 * p[k]
        return gr

    def predict(self, num, ids):
        *_, q50, q90 = self._forward(self._tokens(num, ids))
        base = num[:, 3]
        return base + self.mu + self.sd * q50, base + self.mu + self.sd * q90


# --------------------------------------------------------------------------- conformal
def conformal_shift(y_cal, q_cal, alpha=1 - TAU):
    """One-sided split conformal (CQR): add the finite-sample (1-alpha) quantile of y - q."""
    s = np.sort(y_cal - q_cal)
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return s[min(k, len(s) - 1)]


def mondrian_shift(y_cal, q_cal, g_cal, g_test):
    """Group-conditional conformal: one shift per group, so each group gets ~90% coverage."""
    shifts = {g: conformal_shift(y_cal[g_cal == g], q_cal[g_cal == g]) for g in np.unique(g_cal)}
    return np.array([shifts[g] for g in g_test]), shifts


# --------------------------------------------------------------------------- demo
def main():
    num, ids, y, names = make_shipments()
    n = len(y)
    a, b = int(0.6 * n), int(0.8 * n)
    tr, ca, te = np.arange(a), np.arange(a, b), np.arange(b, n)
    sub = lambda d, idx: {k: v[idx] for k, v in d.items()}
    zone = num[:, 0].astype(int)
    group = (zone >= 3) * 2 + num[:, 5].astype(int)                    # far? x sale week? -> 4 groups
    print(f"shipments: {n}  delivery days: mean {y.mean():.2f}  median {np.median(y):.2f}"
          f"  P90 {np.quantile(y, 0.9):.2f}  max {y.max():.1f}")
    print(f"routing-engine ETA alone: MAE {np.mean(np.abs(y - num[:, 3])):.2f} days"
          f"  (it ignores pickup, hubs and last mile)")

    yt, zt = y[te], zone[te]
    sale_t, tier3_t = num[te, 5] == 1, num[te, 4] == 1
    segs = {"metro": zt <= 2, "far": zt >= 3, "tier3": tier3_t, "sale": sale_t, "far+sale": (zt >= 3) & sale_t}
    rows = []

    # baseline 1: static SLA table per zone
    z_med = np.array([np.median(y[tr][zone[tr] == k]) for k in range(5)])
    z_p90 = np.array([np.quantile(y[tr][zone[tr] == k], TAU) for k in range(5)])
    rows.append(("zone SLA table (median/P90)", z_med[zt], z_p90[zt]))

    # baseline 2: OLS for the mean, plus one global buffer from the calibration slice
    Xl = onehot_design(num)
    beta = np.linalg.lstsq(add_bias(Xl[tr]), y[tr], rcond=None)[0]
    ols = lambda idx: add_bias(Xl[idx]) @ beta
    rows.append(("OLS mean + global buffer", ols(te), ols(te) + conformal_shift(y[ca], ols(ca))))

    # current: quantile GBDT for P50 and P90 (early-stopped on the calibration slice's first half)
    es, cal2 = ca[: len(ca) // 2], ca[len(ca) // 2:]
    g50 = QuantileGBDT(0.5).fit(num[tr], y[tr], num[es], y[es])
    g90 = QuantileGBDT(TAU).fit(num[tr], y[tr], num[es], y[es])
    q50_g, q90_g = g50.predict(num[te]), g90.predict(num[te])
    q90_g_cal = g90.predict(num[cal2])
    rows.append((f"GBDT quantile ({len(g50.trees)}/{len(g90.trees)} trees)", q50_g, q90_g))
    rows.append(("GBDT + conformal (global)", q50_g, q90_g + conformal_shift(y[cal2], q90_g_cal)))
    sh_g, shifts_g = mondrian_shift(y[cal2], q90_g_cal, group[cal2], group[te])
    rows.append(("GBDT + conformal (per segment)", q50_g, q90_g + sh_g))

    # current: DeepETA-style network, with and without raw seller/pincode id embeddings
    net_id = DeepETALite(use_ids=True).fit(num[tr], sub(ids, tr), y[tr])
    q50_i, q90_i = net_id.predict(num[te], sub(ids, te))
    rows.append(("DeepETA-lite + id embeddings", q50_i, q90_i))
    net = DeepETALite(use_ids=False).fit(num[tr], sub(ids, tr), y[tr])
    q50_n, q90_n = net.predict(num[te], sub(ids, te))
    _, q90_n_cal = net.predict(num[cal2], sub(ids, cal2))
    rows.append(("DeepETA-lite (history feats)", q50_n, q90_n))
    sh_n, shifts_n = mondrian_shift(y[cal2], q90_n_cal, group[cal2], group[te])
    rows.append(("DeepETA-lite + conformal (seg)", q50_n, q90_n + sh_n))
    ens50, ens90 = (q50_g + q50_n) / 2, (q90_g + q90_n) / 2
    sh_e, _ = mondrian_shift(y[cal2], (q90_g_cal + q90_n_cal) / 2, group[cal2], group[te])
    rows.append(("GBDT+net average + conformal", ens50, ens90 + sh_e))

    print("\npromise = P90 (days); cover = share delivered on or before the promise (target 90%)")
    print(f"{'model (P50 / P90)':32s} {'MAE':>5s} {'pinb90':>6s} {'cover':>6s}"
          + "".join(f" {k:>8s}" for k in segs) + f" {'days':>5s}")
    for name, point, p90 in rows:
        line = f"{name:32s} {np.mean(np.abs(yt - point)):5.2f} {pinball(yt, p90, TAU):6.3f}"
        line += f" {np.mean(yt <= p90):6.1%}" + "".join(f" {np.mean(yt[m] <= p90[m]):8.1%}" for m in segs.values())
        print(line + f" {p90.mean():5.2f}")

    lbl = {0: "near, normal", 1: "near, sale", 2: "far, normal", 3: "far, sale"}
    print("\nper-segment conformal shifts added to the P90 (days):")
    for gk in sorted(shifts_g):
        print(f"  {lbl[gk]:13s} GBDT {shifts_g[gk]:+.2f}   DeepETA-lite {shifts_n[gk]:+.2f}")


if __name__ == "__main__":
    main()
