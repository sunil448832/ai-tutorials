"""COD return-to-origin (RTO) prediction: GBDT + identity-graph features + cost-based decisions.

Part 1: synthetic COD order stream with abuse/reseller rings that share devices.
        Point-in-time history features with a label-maturity lag, union-find identity
        components (with a hub-degree cap), and component-level RTO rates.
Part 2: logistic regression baseline vs a from-scratch histogram GBDT (Newton boosting,
        logloss, early stopping), with and without graph features. PR-AUC, calibration.
Part 3: decision layer. Per-order expected-cost thresholds for "hide COD", and the
        class-weight (scale_pos_weight) trap.
Part 4: a small isolation forest that ranks return-abuse accounts for investigation.

NumPy + standard library only. Run: python3 rto_prediction.py   (about 15 s)
"""
import numpy as np

# Illustrative unit economics (rupees); not any company's real numbers.
PREPAID_CONVERT = 0.35   # share of customers who switch to prepaid when COD is hidden
ORDERS_PER_DAY = 1_000   # the synthetic stream is cut into days
MATURITY_DAYS = 12       # an RTO label is known about 12 days after the order
HUB_DEGREE_CAP = 50      # devices shared by more accounts than this are ignored when linking


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def rto_cost(order_value, far):
    """Forward + reverse shipping + handling of a refused parcel."""
    return 110 + 0.03 * order_value + 50 * far


def block_cost(order_value):
    """Margin lost when a good customer is denied COD (some convert to prepaid)."""
    return 0.18 * order_value * (1 - PREPAID_CONVERT)


# --------------------------------------------------------------------------- identity graph
def union_find_components(n_nodes, edges):
    parent = np.arange(n_nodes)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:              # path compression
            parent[x], x = root, parent[x]
        return root

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n_nodes)])
    _, comp = np.unique(roots, return_inverse=True)
    return comp


def make_accounts(rng, n_acc=25_000, n_rings=250):
    latent = rng.normal(0, 1, n_acc)
    device = np.arange(n_acc)                  # by default every account has its own device
    next_dev = n_acc
    pool = rng.permutation(n_acc)
    ptr, ring_of = 0, np.full(n_acc, -1)
    for r in range(n_rings):                   # reseller / abuse rings share 2 devices
        size = min(3 + rng.geometric(0.12), 40)
        members = pool[ptr:ptr + size]
        ptr += size
        ring_of[members] = r
        latent[members] += rng.normal(2.2, 0.4)
        sharers = members[rng.random(size) > 0.05]   # a few members evade linking
        device[sharers] = next_dev + rng.integers(0, 2, len(sharers))
        if len(sharers):
            device[sharers[0]] = next_dev           # make sure both devices are tied together
            device[sharers[-1]] = next_dev + 1
        next_dev += 2
    fam = pool[ptr:ptr + 4000].reshape(-1, 2)       # benign families: 2 accounts, 1 phone
    ptr += 4000
    device[fam[:, 1]] = device[fam[:, 0]]
    cafe = pool[ptr:ptr + 300]                      # benign hub: a cyber-cafe / shop device
    ptr += 300
    device[cafe] = next_dev
    # a ring member also visits the cafe once: without the cap, the ring absorbs 300 strangers
    ring_members = np.flatnonzero(ring_of >= 0)
    second_dev = {int(ring_members[0]): next_dev}

    by_dev = {}
    for acc, d in enumerate(device):
        by_dev.setdefault(int(d), []).append(acc)
    for acc, d in second_dev.items():
        by_dev[d].append(acc)

    def components(cap):
        edges = [(accs[0], x) for accs in by_dev.values() if 1 < len(accs) <= cap for x in accs[1:]]
        comp = union_find_components(n_acc, edges)
        return comp, np.bincount(comp)[comp]

    comp, comp_size = components(HUB_DEGREE_CAP)
    _, size_uncapped = components(10 ** 9)
    ring_sizes = np.bincount(ring_of[ring_of >= 0])
    print(f"identity graph: {n_acc} accounts, {len(ring_sizes)} rings (size {ring_sizes.min()}-{ring_sizes.max()}),"
          f" largest component {comp_size.max()} with hub cap vs {size_uncapped.max()} without")
    return latent, comp, comp_size, ring_of


# --------------------------------------------------------------------------- order stream
def make_cod_orders(n_burn=40_000, n=60_000, n_pincodes=800, seed=7):
    rng = np.random.default_rng(seed)
    latent, comp, comp_size, ring_of = make_accounts(rng)
    n_acc = len(latent)
    pin_tier = rng.choice([1, 2, 3], n_pincodes, p=[0.3, 0.35, 0.35])
    pin_latent = rng.normal(0, 0.6, n_pincodes) + 0.35 * (pin_tier - 2)
    acc_pin = rng.integers(0, n_pincodes, n_acc)
    acc_addr = rng.beta(5, 2, n_acc)
    acc_phone_ok = rng.random(n_acc) < 0.6
    activity = np.exp(rng.normal(0, 0.8, n_acc))

    N = n_burn + n
    acc = rng.choice(n_acc, N, p=activity / activity.sum())
    value = np.exp(rng.normal(6.1, 0.65, N))
    discount = rng.uniform(0, 0.6, N)
    fashion = rng.random(N) < 0.4
    multi_size = fashion & (rng.random(N) < 0.15)     # same SKU in several sizes
    addr = np.clip(acc_addr[acc] + rng.normal(0, 0.08, N), 0, 1)
    phone_ok = acc_phone_ok[acc]
    night = rng.random(N) < 0.12
    n_items = rng.poisson(0.6, N) + 1 + multi_size
    pin = acc_pin[acc]
    far = pin_tier[pin] == 3

    # true RTO probability (hidden from the model). "new" = no order on an earlier day.
    day = np.arange(N) // ORDERS_PER_DAY
    first_day = np.full(n_acc, 10 ** 9)
    np.minimum.at(first_day, acc, day)
    new = day == first_day[acc]
    logit = (-4.1 + 0.9 * latent[acc] + 1.0 * pin_latent[pin]
             + 2.0 * new * (discount > 0.4) + 1.2 * new * night + 1.4 * new * (value > 1500)
             + 1.0 * (value < 200) + 1.5 * multi_size + 0.9 * fashion * far
             + 2.5 * (addr < 0.4) - 1.0 * phone_ok * (~new))
    y = (rng.random(N) < sigmoid(logit)).astype(float)

    # point-in-time history features, refreshed once a day; a label counts only after it matures
    n_comp = comp.max() + 1
    cnt = {k: np.zeros(m) for k, m in [("acc_n", n_acc), ("acc_m", n_acc), ("acc_r", n_acc),
                                       ("comp_m", n_comp), ("comp_r", n_comp),
                                       ("pin_m", n_pincodes), ("pin_r", n_pincodes)]}
    f_prior, f_rate, f_comp_rate, f_pin_rate = (np.zeros(N) for _ in range(4))
    for d in range(day[-1] + 1):
        today = slice(d * ORDERS_PER_DAY, (d + 1) * ORDERS_PER_DAY)
        a, c, p = acc[today], comp[acc[today]], pin[today]
        f_prior[today] = cnt["acc_n"][a]
        f_rate[today] = (cnt["acc_r"][a] + 0.2) / (cnt["acc_m"][a] + 2)
        f_comp_rate[today] = (cnt["comp_r"][c] + 0.5) / (cnt["comp_m"][c] + 5)
        f_pin_rate[today] = (cnt["pin_r"][p] + 2) / (cnt["pin_m"][p] + 20)
        np.add.at(cnt["acc_n"], a, 1)                    # order counts are known immediately
        m = d - MATURITY_DAYS + 1                        # labels of day m mature tonight
        if m >= 0:
            mat = slice(m * ORDERS_PER_DAY, (m + 1) * ORDERS_PER_DAY)
            am, ym = acc[mat], y[mat]
            for key, idx in [("acc", am), ("comp", comp[am]), ("pin", pin[mat])]:
                np.add.at(cnt[key + "_m"], idx, 1)
                np.add.at(cnt[key + "_r"], idx, ym)
    X = np.column_stack([f_prior == 0, np.log1p(f_prior), f_rate, f_pin_rate, far,
                         np.log(value), discount, fashion, multi_size, addr, phone_ok, night,
                         n_items, np.log(comp_size[acc]), f_comp_rate]).astype(float)
    names = ["new_customer", "log_prior_orders", "prior_rto_rate", "pincode_rto_rate",
             "tier3_pincode", "log_order_value", "discount_pct", "fashion", "multi_size_cart",
             "address_score", "phone_verified", "night_order", "n_items",
             "log_component_size", "component_rto_rate"]
    s = slice(n_burn, N)
    return X[s], y[s], names, value[s], far[s], sigmoid(logit)[s]


# --------------------------------------------------------------------------- models
class LogReg:
    """Baseline: L2 logistic regression, full-batch gradient descent on standardised features."""

    def __init__(self, lr=0.5, epochs=600, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        for _ in range(self.epochs):
            g = sigmoid(Z @ self.w + self.b) - y
            self.w -= self.lr * (Z.T @ g / len(y) + self.l2 * self.w)
            self.b -= self.lr * g.mean()
        return self

    def predict_proba(self, X):
        return sigmoid(((X - self.mu) / self.sd) @ self.w + self.b)


class HistGBDT:
    """Histogram gradient-boosted trees for binary logloss (the LightGBM/XGBoost recipe, small).

    - features pre-binned into quantile bins; split search = cumulative sums of grad/hess histograms
    - level-wise trees of fixed depth; split gain G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)
    - Newton leaf value -G/(H+lam), shrunk by the learning rate
    - pos_weight plays the role of scale_pos_weight
    - early stopping on a validation set
    """

    def __init__(self, n_trees=400, depth=4, lr=0.05, lam=1.0, min_hess=5.0, n_bins=32,
                 pos_weight=1.0, patience=40):
        self.n_trees, self.depth, self.lr, self.lam = n_trees, depth, lr, lam
        self.min_hess, self.n_bins, self.pos_weight, self.patience = min_hess, n_bins, pos_weight, patience

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j], side="right")
                         for j in range(X.shape[1])], 1).astype(np.int32)

    def _tree_predict(self, tree, Xb):
        feats, thrs, leaf = tree
        node = np.zeros(len(Xb), dtype=np.int64)
        for d in range(self.depth):
            f, t = feats[d][node], thrs[d][node]
            node = 2 * node + (Xb[np.arange(len(Xb)), f] > t)
        return leaf[node]

    def fit(self, X, y, Xval, yval):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]
        Xb, Xvb = self._bin(X), self._bin(Xval)
        n, d = Xb.shape
        nb = self.n_bins
        s = np.where(y == 1, self.pos_weight, 1.0)
        p0 = np.average(y, weights=s)
        self.base = np.log(p0 / (1 - p0))
        F, Fv = np.full(n, self.base), np.full(len(yval), self.base)
        self.trees, self.gain = [], np.zeros(d)
        best, best_k, wait = np.inf, 0, 0
        for k in range(self.n_trees):
            p = sigmoid(F)
            g, h = s * (p - y), s * p * (1 - p)
            node = np.zeros(n, dtype=np.int64)
            feats, thrs = [], []
            for lvl in range(self.depth):
                nn = 2 ** lvl
                best_gain = np.full(nn, 0.0)
                bf, bt = np.zeros(nn, dtype=np.int64), np.full(nn, nb)   # default: no split
                G = np.bincount(node, g, nn)
                H = np.bincount(node, h, nn)
                parent = G ** 2 / (H + self.lam)
                # one histogram for every (feature, node, bin) at once: shape (d, nn, nb)
                idx = (np.arange(d) * nn * nb + node[:, None] * nb + Xb).ravel()
                GL = np.cumsum(np.bincount(idx, np.repeat(g, d), d * nn * nb).reshape(d, nn, nb), 2)
                HL = np.cumsum(np.bincount(idx, np.repeat(h, d), d * nn * nb).reshape(d, nn, nb), 2)
                GR, HR = G[None, :, None] - GL, H[None, :, None] - HL
                gain = GL ** 2 / (HL + self.lam) + GR ** 2 / (HR + self.lam) - parent[None, :, None]
                gain[(HL < self.min_hess) | (HR < self.min_hess)] = -np.inf
                flat = gain.transpose(1, 0, 2).reshape(nn, d * nb)
                k_best = flat.argmax(1)
                gj = flat[np.arange(nn), k_best]
                ok = gj > 0
                best_gain[ok], bf[ok], bt[ok] = gj[ok], k_best[ok] // nb, k_best[ok] % nb
                self.gain += np.bincount(bf, np.maximum(best_gain, 0), d)
                feats.append(bf)
                thrs.append(bt)
                node = 2 * node + (Xb[np.arange(n), bf[node]] > bt[node])
            L = 2 ** self.depth
            leaf = -self.lr * np.bincount(node, g, L) / (np.bincount(node, h, L) + self.lam)
            tree = (feats, thrs, leaf)
            self.trees.append(tree)
            F += leaf[node]
            Fv += self._tree_predict(tree, Xvb)
            pv = np.clip(sigmoid(Fv), 1e-7, 1 - 1e-7)
            sv = np.where(yval == 1, self.pos_weight, 1.0)
            loss = -np.average(yval * np.log(pv) + (1 - yval) * np.log(1 - pv), weights=sv)
            if loss < best - 1e-6:
                best, best_k, wait = loss, k + 1, 0
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.trees = self.trees[:best_k]
        return self

    def predict_proba(self, X):
        Xb = self._bin(X)
        F = np.full(len(X), self.base)
        for tree in self.trees:
            F += self._tree_predict(tree, Xb)
        return sigmoid(F)


def undo_class_weight(p, w):
    """Weighting positives by w multiplies the odds by w; divide it back out."""
    odds = p / (1 - p) / w
    return odds / (1 + odds)


# --------------------------------------------------------------------------- metrics
def average_precision(y, s):
    order = np.argsort(-s, kind="stable")
    y = y[order]
    prec_at_k = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec_at_k * y).sum() / y.sum())


def roc_auc(y, s):
    ranks = np.empty(len(s))
    ranks[np.argsort(s, kind="stable")] = np.arange(1, len(s) + 1)
    n_pos = y.sum()
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos)))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def policy_cost(y, block, c_rto, c_block):
    return float((y * ~block * c_rto).sum() + ((1 - y) * block * c_block).sum())


# --------------------------------------------------------------------------- isolation forest
def _c(n):
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(n)
    big = n > 2
    out[big] = 2 * (np.log(n[big] - 1) + 0.5772156649) - 2 * (n[big] - 1) / n[big]
    out[n == 2] = 1.0
    return out


def _build(X, depth, max_depth, rng):
    if depth >= max_depth or len(X) <= 1:
        return ("leaf", len(X))
    f = rng.integers(X.shape[1])
    lo, hi = X[:, f].min(), X[:, f].max()
    if lo == hi:
        return ("leaf", len(X))
    t = rng.uniform(lo, hi)
    m = X[:, f] < t
    return ("node", f, t, _build(X[m], depth + 1, max_depth, rng), _build(X[~m], depth + 1, max_depth, rng))


def _path(tree, X, depth=0):
    if tree[0] == "leaf":
        return depth + _c(np.full(len(X), tree[1]))
    _, f, t, left, right = tree
    out = np.empty(len(X))
    m = X[:, f] < t
    if m.any():
        out[m] = _path(left, X[m], depth + 1)
    if (~m).any():
        out[~m] = _path(right, X[~m], depth + 1)
    return out


def isolation_forest_score(X, n_trees=100, sample=256, seed=0):
    """s(x) = 2^(-E[h(x)] / c(psi)); near 1 = anomalous."""
    rng = np.random.default_rng(seed)
    psi = min(sample, len(X))
    max_depth = int(np.ceil(np.log2(psi)))
    h = np.zeros(len(X))
    for _ in range(n_trees):
        h += _path(_build(X[rng.choice(len(X), psi, replace=False)], 0, max_depth, rng), X)
    return 2 ** (-(h / n_trees) / _c(np.array([psi]))[0])


def make_return_accounts(n=3000, n_abusers=60, seed=11):
    rng = np.random.default_rng(seed)
    orders = rng.poisson(8, n) + 1
    return_rate = rng.beta(2, 12, n)
    inr_claims = rng.poisson(0.2, n) / orders            # "empty box / item not received" share
    addr_per_order = rng.beta(2, 8, n)
    accounts_per_device = rng.poisson(0.3, n) + 1
    ab = rng.choice(n, n_abusers, replace=False)
    return_rate[ab] = rng.beta(5, 6, n_abusers)          # mildly odd on each feature,
    inr_claims[ab] = rng.beta(3, 8, n_abusers)           # odd on several at once
    addr_per_order[ab] = rng.beta(4, 5, n_abusers)
    accounts_per_device[ab] = rng.poisson(2, n_abusers) + 2
    X = np.column_stack([np.log(orders), return_rate, inr_claims, addr_per_order,
                         np.log(accounts_per_device)])
    y = np.zeros(n)
    y[ab] = 1
    return X, y


# --------------------------------------------------------------------------- demo
def main():
    X, y, names, value, far, p_true = make_cod_orders()
    n = len(y)
    a, b = int(0.6 * n), int(0.8 * n)
    tr, va, te = slice(0, a), slice(a, b), slice(b, n)
    gcols = [names.index("log_component_size"), names.index("component_rto_rate")]
    nog = [j for j in range(X.shape[1]) if j not in gcols]
    print(f"COD orders: {n} (after a 40k-order burn-in for history)   RTO rate: "
          f"train {y[tr].mean():.3f}  val {y[va].mean():.3f}  test {y[te].mean():.3f}")
    print(f"label maturity: {MATURITY_DAYS} days of {ORDERS_PER_DAY} orders   hub-degree cap for device links: {HUB_DEGREE_CAP}")

    yt = y[te]
    w_pos = (1 - y[tr].mean()) / y[tr].mean()
    lr = LogReg().fit(X[tr], y[tr])
    gb_nog = HistGBDT().fit(X[tr][:, nog], y[tr], X[va][:, nog], y[va])
    gb = HistGBDT().fit(X[tr], y[tr], X[va], y[va])
    gb_w = HistGBDT(pos_weight=w_pos).fit(X[tr], y[tr], X[va], y[va])
    scores = {
        "pincode RTO rate only": X[te][:, names.index("pincode_rto_rate")],
        "LR baseline (all features)": lr.predict_proba(X[te]),
        f"GBDT, no graph ({len(gb_nog.trees)} trees)": gb_nog.predict_proba(X[te][:, nog]),
        f"GBDT + graph ({len(gb.trees)} trees)": gb.predict_proba(X[te]),
        f"GBDT + graph, w+={w_pos:.1f} ({len(gb_w.trees)} trees)": gb_w.predict_proba(X[te]),
    }
    print("\n-- test ranking and calibration (random scorer: PR-AUC = base rate) --")
    print(f"{'model':36s} {'PR-AUC':>7s} {'ROC-AUC':>8s} {'logloss':>8s} {'mean p':>7s}")
    for k, s in scores.items():
        ll = logloss(yt, s) if "pincode" not in k else float("nan")
        print(f"{k:36s} {average_precision(yt, s):7.3f} {roc_auc(yt, s):8.3f} {ll:8.3f} {s.mean():7.3f}")
    pt = p_true[te]
    print(f"{'oracle (true p, unreachable)':36s} {average_precision(yt, pt):7.3f} {roc_auc(yt, pt):8.3f}"
          f" {logloss(yt, pt):8.3f} {pt.mean():7.3f}")
    print(f"{'random':36s} {yt.mean():7.3f} {0.5:8.3f}")

    print("\n-- GBDT + graph: share of total split gain --")
    imp = gb.gain / gb.gain.sum()
    for j in np.argsort(-imp)[:7]:
        print(f"  {names[j]:20s} {imp[j]:.3f}")

    # ---- decision layer, per-order costs
    c_rto, c_blk = rto_cost(value[te], far[te]), block_cost(value[te])
    t_i = c_blk / (c_blk + c_rto)                        # per-order Bayes threshold
    t_glob = c_blk.mean() / (c_blk.mean() + c_rto.mean())
    p_lr, p_gb = scores["LR baseline (all features)"], scores[list(scores)[3]]
    p_w = scores[list(scores)[4]]
    pin_va = X[va][:, names.index("pincode_rto_rate")]
    grid = np.linspace(0.05, 0.6, 111)
    c_rto_va, c_blk_va = rto_cost(value[va], far[va]), block_cost(value[va])
    t_pin = grid[np.argmin([policy_cost(y[va], pin_va >= t, c_rto_va, c_blk_va) for t in grid])]
    pin_te = scores["pincode RTO rate only"]
    policies = [
        ("allow COD for everyone", np.zeros(len(yt), bool)),
        (f"pincode blocklist (val-tuned {t_pin:.2f})", pin_te >= t_pin),
        ("LR baseline, per-order t_i", p_lr >= t_i),
        ("GBDT no graph, per-order t_i", scores[list(scores)[2]] >= t_i),
        (f"GBDT + graph, global t={t_glob:.2f}", p_gb >= t_glob),
        ("GBDT + graph, per-order t_i", p_gb >= t_i),
        ("GBDT weighted, raw p, per-order t_i", p_w >= t_i),
        ("GBDT weighted, de-weighted, t_i", undo_class_weight(p_w, w_pos) >= t_i),
    ]
    base = policy_cost(yt, policies[0][1], c_rto, c_blk)
    print(f"\n-- hide-COD policies on test: {len(yt)} orders, {int(yt.sum())} would-be RTOs --")
    print(f"   per-order costs: RTO mean Rs {c_rto.mean():.0f}, blocked good order mean Rs {c_blk.mean():.0f};"
          f" t_i ranges {t_i.min():.2f}-{t_i.max():.2f}")
    print(f"{'policy':38s} {'blocked':>8s} {'RTO caught':>10s} {'good lost':>9s} {'Rs/1k ord':>10s} {'saving':>7s}")
    for name, blk in policies:
        cost = policy_cost(yt, blk, c_rto, c_blk)
        print(f"{name:38s} {blk.mean():8.1%} {int((yt * blk).sum()):10d} {int(((1 - yt) * blk).sum()):9d}"
              f" {1000 * cost / len(yt):10.0f} {1 - cost / base:7.1%}")

    print("\n-- reliability on test: mean predicted vs observed, by decile of GBDT + graph score --")
    dec = np.argsort(np.argsort(p_gb)) * 10 // len(p_gb)
    print(f"{'decile':>6s} {'LR':>7s} {'GBDT':>7s} {'GBDT w raw':>11s} {'observed':>9s}")
    for d in [0, 4, 8, 9]:
        m = dec == d
        print(f"{d + 1:6d} {p_lr[m].mean():7.3f} {p_gb[m].mean():7.3f} {p_w[m].mean():11.3f} {yt[m].mean():9.3f}")

    # ---- return-abuse triage
    Xa, ya = make_return_accounts()
    k = int(ya.sum())
    zmax = np.abs((Xa - Xa.mean(0)) / Xa.std(0)).max(1)
    print(f"\n-- return-abuse triage: {len(ya)} accounts, {k} injected abusers, top-{k} queue --")
    for name, s in [("return rate only", Xa[:, 1]), ("max |z-score|", zmax),
                    ("isolation forest", isolation_forest_score(Xa))]:
        print(f"{name:18s} precision@{k} = {ya[np.argsort(-s)[:k]].mean():.2f}"
              f"   PR-AUC = {average_precision(ya, s):.3f}")


if __name__ == "__main__":
    main()
