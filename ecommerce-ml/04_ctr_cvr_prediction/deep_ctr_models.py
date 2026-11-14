"""CTR / CVR prediction on synthetic e-commerce impression logs, NumPy only.

Part A (CTR, trained on negative-downsampled logs, evaluated on the full test days):
  baselines : logistic regression with feature hashing, factorization machine (FM)
  modern    : DCN-v2 (cross network + deep MLP, mean-pooled behaviour sequence)
              DIN-style target attention over the behaviour sequence (on the DCN-v2 body)
  + calibration before / after the negative-downsampling correction
Part B (CVR): naive CVR model trained on clicked impressions only vs ESMM
  (shared embeddings, pCTCVR = pCTR * pCVR trained over all impressions).

A ~150-line reverse-mode autograd is included so the model code reads like PyTorch.
Run with --gradcheck to check it numerically.
"""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matmuls: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402


# ==========================================================================
# 0. Tiny autograd (just the ops these models need)
# ==========================================================================
class T:
    def __init__(self, data, parents=(), bw=None):
        self.data, self.parents, self.bw, self.grad = data, parents, bw, None

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, o):
        return add(self, o)

    def __mul__(self, o):
        return mul(self, o)

    def __matmul__(self, o):
        return matmul(self, o)


def const(x):
    return x if isinstance(x, T) else T(np.asarray(x, dtype=np.float64))


def _acc(t, g):
    t.grad = g if t.grad is None else t.grad + g


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for ax, s in enumerate(shape):
        if s == 1 and g.shape[ax] != 1:
            g = g.sum(ax, keepdims=True)
    return g


def add(a, b):
    a, b = const(a), const(b)
    out = T(a.data + b.data, (a, b))
    out.bw = lambda g: (_acc(a, _unbroadcast(g, a.shape)), _acc(b, _unbroadcast(g, b.shape)))
    return out


def mul(a, b):
    a, b = const(a), const(b)
    out = T(a.data * b.data, (a, b))
    out.bw = lambda g: (_acc(a, _unbroadcast(g * b.data, a.shape)),
                        _acc(b, _unbroadcast(g * a.data, b.shape)))
    return out


def matmul(a, w):
    """a: (..., k) @ w: (k, m)."""
    out = T(a.data @ w.data, (a, w))

    def bw(g):
        _acc(a, g @ w.data.T)
        _acc(w, a.data.reshape(-1, a.shape[-1]).T @ g.reshape(-1, g.shape[-1]))
    out.bw = bw
    return out


def relu(a):
    out = T(np.maximum(a.data, 0), (a,))
    out.bw = lambda g: _acc(a, g * (a.data > 0))
    return out


def tsum(a, axis):
    out = T(a.data.sum(axis), (a,))
    out.bw = lambda g: _acc(a, np.broadcast_to(np.expand_dims(g, axis), a.shape).copy())
    return out


def reshape(a, shape):
    out = T(a.data.reshape(shape), (a,))
    out.bw = lambda g: _acc(a, g.reshape(a.shape))
    return out


def concat(ts, axis=-1):
    out = T(np.concatenate([t.data for t in ts], axis), tuple(ts))
    sizes = np.cumsum([t.shape[axis] for t in ts])[:-1]

    def bw(g):
        for t, gi in zip(ts, np.split(g, sizes, axis)):
            _acc(t, gi)
    out.bw = bw
    return out


def take(a, start, stop):
    """a[:, start:stop] along axis 1."""
    out = T(a.data[:, start:stop], (a,))

    def bw(g):
        full = np.zeros(a.shape)
        full[:, start:stop] = g
        _acc(a, full)
    out.bw = bw
    return out


def gather(table, idx):
    """Embedding lookup table[idx]; backward scatters (with repeats) into the table."""
    out = T(table.data[idx], (table,))

    def bw(g):
        d = table.shape[1]
        rows, ids = g.reshape(-1, d), idx.reshape(-1)
        full = np.empty(table.shape)
        for k in range(d):
            full[:, k] = np.bincount(ids, weights=rows[:, k], minlength=table.shape[0])
        _acc(table, full)
    out.bw = bw
    return out


def masked_softmax(s, mask):
    z = np.where(mask > 0, s.data, -1e9)
    z = np.exp(z - z.max(-1, keepdims=True))
    y = z / z.sum(-1, keepdims=True)
    out = T(y, (s,))
    out.bw = lambda g: _acc(s, y * (g - (g * y).sum(-1, keepdims=True)))
    return out


def sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))          # numerically stable


def bce_with_logits(z, y):
    zd = z.data
    loss = np.mean(np.logaddexp(0, zd) - y * zd)
    out = T(np.array(loss), (z,))
    out.bw = lambda g: _acc(z, g * (sigmoid(zd) - y) / len(y))
    return out


def esmm_loss(z_ctr, z_cvr, click, buy):
    """L = BCE(click, pCTR) + BCE(buy, pCTR*pCVR), both over ALL impressions."""
    p1, p2 = sigmoid(z_ctr.data), sigmoid(z_cvr.data)
    p = np.clip(p1 * p2, 1e-7, 1 - 1e-7)
    n = len(click)
    loss = (np.mean(np.logaddexp(0, z_ctr.data) - click * z_ctr.data)
            - np.mean(buy * np.log(p) + (1 - buy) * np.log(1 - p)))
    out = T(np.array(loss), (z_ctr, z_cvr))

    def bw(g):
        r = (p - buy) / (1 - p)
        _acc(z_ctr, g * ((p1 - click) + r * (1 - p1)) / n)
        _acc(z_cvr, g * r * (1 - p2) / n)
    out.bw = bw
    return out


def backward(loss):
    order, seen, stack = [], set(), [(loss, False)]
    while stack:                                  # iterative topological sort
        node, done = stack.pop()
        if done:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((p, False) for p in node.parents)
    loss.grad = np.ones_like(loss.data)
    for node in reversed(order):
        if node.bw is not None and node.grad is not None:
            node.bw(node.grad)


class Adam:
    def __init__(self, params, lr=2e-3, wd=0.0):
        self.params, self.lr, self.wd, self.t = params, lr, wd, 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad + self.wd * p.data
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p.data -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
            p.grad = None


# ==========================================================================
# 1. Synthetic impression logs
# ==========================================================================
FIELDS = ["user", "item", "cat", "price", "tier", "device", "pos", "hour"]
HIST_LEN = 10


def make_logs(n_imp=1_000_000, n_users=5000, n_items=2000, n_cats=40, n_days=7, seed=0):
    """Ground-truth click logit (illustrative effect sizes):
         -3.6                                   base (overall CTR ends up ~5%)
         + 2.5 * max_j sim+(target, hist_j)     interest match: only the MOST similar
                                                past click matters -> needs attention
         - 0.30 * (price - 3.5) * (tier - 1)    Tier-3 prefers cheap, metro prefers premium
         - 0.12 * position                      position bias
         + 0.4  * [android and evening]         device x hour cross
         + 0.5 * quality + 0.9 * clickbait + user bias
       Purchase | click logit:
         -1.6 + 1.0*quality - 1.8*clickbait - 0.35*(price-3.5)*tier/2 + 0.8*match
       'buy_if_click' is drawn for EVERY impression (only knowable in a simulation) so CVR
       can be evaluated over the entire impression space, not just the clicked ones.
    """
    rng = np.random.default_rng(seed)
    item_cat = rng.integers(0, n_cats, n_items)
    item_price = np.clip((item_cat % 8) + rng.integers(-1, 2, n_items), 0, 7)
    item_style = rng.normal(size=(n_items, 6))
    item_style /= np.linalg.norm(item_style, axis=1, keepdims=True)
    quality = rng.normal(0, 1, n_items)
    clickbait = (rng.random(n_items) < 0.1).astype(float)
    cat_items = [np.where(item_cat == c)[0] for c in range(n_cats)]

    tier = rng.choice(3, n_users, p=[0.3, 0.35, 0.35])       # 0 metro, 1 tier-2, 2 tier-3
    u_bias = rng.normal(0, 0.4, n_users)
    hist = np.zeros((n_users, HIST_LEN), np.int64)
    fav = np.zeros((n_users, 4), np.int64)
    for u in range(n_users):                                 # behaviour sequence (static)
        fav[u] = rng.choice(n_cats, 4, replace=False)
        cats = rng.choice(fav[u], HIST_LEN, p=[0.4, 0.3, 0.2, 0.1])
        hist[u] = [rng.choice(cat_items[c]) for c in cats]

    act = rng.lognormal(0, 1, n_users)
    users = rng.choice(n_users, n_imp, p=act / act.sum())
    from_interest = rng.random(n_imp) < 0.5                  # retrieval: half personalised
    c_int = fav[users, rng.integers(0, 4, n_imp)]
    items = rng.integers(0, n_items, n_imp)
    for c in range(n_cats):                                   # vectorised per category
        sel = from_interest & (c_int == c)
        items[sel] = rng.choice(cat_items[c], sel.sum())
    pos = rng.integers(0, 10, n_imp)
    device = rng.choice(3, n_imp, p=[0.85, 0.1, 0.05])         # android, ios, web
    hour = rng.integers(0, 6, n_imp)
    day = np.sort(rng.integers(0, n_days, n_imp))

    h = hist[users]                                           # (n, L)
    same = item_cat[h] == item_cat[items][:, None]
    sim = np.einsum("nld,nd->nl", item_style[h], item_style[items])
    match = np.max(same * np.maximum(sim, 0), axis=1)           # in [0, 1]
    price, tr = item_price[items], tier[users]
    z_ctr = (-3.6 + 2.5 * match - 0.30 * (price - 3.5) * (tr - 1) - 0.12 * pos
             + 0.4 * ((device == 0) & (hour >= 4)) + 0.5 * quality[items]
             + 0.9 * clickbait[items] + u_bias[users])
    z_cvr = (-1.6 + 1.0 * quality[items] - 1.8 * clickbait[items]
             - 0.35 * (price - 3.5) * tr / 2 + 0.8 * match)
    click = (rng.random(n_imp) < sigmoid(z_ctr)).astype(float)
    buy_if_click = (rng.random(n_imp) < sigmoid(z_cvr)).astype(float)
    cols = dict(user=users, item=items, cat=item_cat[items], price=price, tier=tr,
                device=device, pos=pos, hour=hour)
    return dict(X=np.stack([cols[f] for f in FIELDS], 1), hist=h, hist_cat=item_cat[h],
                day=day, click=click, buy=click * buy_if_click, buy_if_click=buy_if_click,
                p_ctr=sigmoid(z_ctr), p_cvr=sigmoid(z_cvr))


def hash_ids(field, values, n_buckets):
    """Field-aware feature hashing (splitmix64 finaliser): (field, value) -> bucket."""
    x = values.astype(np.uint64) + np.uint64(((field + 1) * 0x9E3779B97F4A7C15) % 2 ** 64)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_buckets)).astype(np.int64)


def hashed_inputs(d, n_buckets):
    """Returns field ids (n, F), hist item ids (n, L), hist cat ids (n, L), all hashed
    into ONE shared table. Hist items/cats use the same field id as the target item/cat,
    so a past click and a candidate share an embedding (required for target attention)."""
    F = np.stack([hash_ids(f, d["X"][:, f], n_buckets) for f in range(len(FIELDS))], 1)
    Hi = hash_ids(FIELDS.index("item"), d["hist"], n_buckets)
    Hc = hash_ids(FIELDS.index("cat"), d["hist_cat"], n_buckets)
    return F, Hi, Hc


# ==========================================================================
# 2. Models. forward(batch) -> logits T of shape (B,)
# ==========================================================================
def init(rng, *shape, scale=None):
    scale = scale if scale is not None else np.sqrt(2.0 / shape[0])
    return T(rng.normal(0, scale, shape))


class LogisticHashing:
    """logit = b + sum_f w[h(f, x_f)] + sum_j w[h('cat', hist_cat_j)] / L."""
    def __init__(self, rng, n_buckets):
        self.w, self.b = T(np.zeros((n_buckets, 1))), T(np.zeros(1))
        self.params = [self.w, self.b]

    def forward(self, F, Hi, Hc):
        lin = tsum(reshape(gather(self.w, F), (len(F), -1)), 1)
        seq = tsum(reshape(gather(self.w, Hc), (len(F), -1)), 1) * (1.0 / HIST_LEN)
        return lin + seq + self.b


class FM:
    """Rendle 2010: logit = b + sum w_f + sum_{f<g} <v_f, v_g>, with the O(F k) identity
    sum_{f<g} <v_f,v_g> = 1/2 * sum_k [(sum_f v_fk)^2 - sum_f v_fk^2].
    The mean-pooled behaviour sequence enters as one extra 'field'."""
    def __init__(self, rng, n_buckets, k=8):
        self.w, self.b = T(np.zeros((n_buckets, 1))), T(np.zeros(1))
        self.V = init(rng, n_buckets, k, scale=0.01)
        self.params = [self.w, self.b, self.V]

    def forward(self, F, Hi, Hc):
        B = len(F)
        lin = tsum(reshape(gather(self.w, F), (B, -1)), 1)
        seq = tsum(reshape(gather(self.V, Hi), (B, HIST_LEN, -1)), 1) * (1.0 / HIST_LEN)
        V = concat([gather(self.V, F), reshape(seq, (B, 1, -1))], 1)    # (B, F+1, k)
        s = tsum(V, 1)
        pair = tsum(s * s + tsum(V * V, 1) * (-1.0), 1) * 0.5
        return lin + pair + self.b


class DCNv2:
    """Wang et al. 2021, parallel structure.
       x0 = [e_1; ...; e_F; e_seq]                    (concatenated embeddings)
       cross: x_{l+1} = x0 * (W_l x_l + b_l) + x_l     (explicit bounded-degree crosses)
       deep : h = MLP(x0)
       logit = w^T [x_L; h] + b
    e_seq is the behaviour sequence pooled by `pool` (mean here; DIN overrides it)."""
    def __init__(self, rng, n_buckets, k=8, n_cross=2, hidden=(64, 32)):
        self.rng, self.k = rng, k
        self.E = init(rng, n_buckets, k, scale=0.05)
        D = (len(FIELDS) + 1) * k
        self.cross = [(init(rng, D, D, scale=0.01), T(np.zeros(D))) for _ in range(n_cross)]
        self.mlp, prev = [], D
        for h in hidden:
            self.mlp.append((init(rng, prev, h), T(np.zeros(h))))
            prev = h
        self.out_w, self.out_b = init(rng, D + prev, 1, scale=0.01), T(np.full(1, -1.0))
        self.params = ([self.E, self.out_w, self.out_b] + [p for l in self.cross for p in l]
                       + [p for l in self.mlp for p in l])
        self.init_pool()

    def init_pool(self):
        pass

    def pool(self, H, target):
        return tsum(H, 1) * (1.0 / HIST_LEN)                         # order/target blind

    def body(self, F, Hi, Hc):
        B, nf, L = len(F), F.shape[1], HIST_LEN
        allE = gather(self.E, np.concatenate([F, Hi, Hc], 1))         # one lookup (B, F+2L, k)
        fe = take(allE, 0, nf)                                         # field embeddings
        target = reshape(take(allE, 1, 2) + take(allE, 2, 3), (B, -1))  # item + cat of candidate
        H = take(allE, nf, nf + L) + take(allE, nf + L, nf + 2 * L)    # (B, L, k) past clicks
        x0 = concat([reshape(fe, (B, -1)), self.pool(H, target)], 1)   # (B, D)
        x = x0
        for W, b in self.cross:
            x = x0 * (x @ W + b) + x
        h = x0
        for W, b in self.mlp:
            h = relu(h @ W + b)
        return concat([x, h], 1)

    def forward(self, F, Hi, Hc):
        return reshape(self.body(F, Hi, Hc) @ self.out_w + self.out_b, (len(F),))


class DIN(DCNv2):
    """Zhou et al. 2018 target attention, used as the sequence pooler of the DCN-v2 body:
       a_j = MLP([h_j; t; h_j * t]),  e_seq = sum_j softmax(a)_j h_j
    (original DIN skips the softmax normalisation; softmax keeps this demo stable)."""
    def init_pool(self):
        k = self.k
        self.att_W1 = init(self.rng, 3 * k, 16)
        self.att_b1 = T(np.zeros(16))
        self.att_w2 = init(self.rng, 16, 1, scale=0.1)
        self.params += [self.att_W1, self.att_b1, self.att_w2]

    def pool(self, H, target):
        B, L, k = H.shape
        t = reshape(target, (B, 1, k))
        a_in = concat([H, add(H * 0.0, t), H * t], 2)                  # (B, L, 3k)
        s = reshape(relu(a_in @ self.att_W1 + self.att_b1) @ self.att_w2, (B, L))
        a = masked_softmax(s, np.ones((B, L)))
        return tsum(H * reshape(a, (B, L, 1)), 1)


class ESMM(DIN):
    """Ma et al. 2018. Shared embeddings + body; two heads.
       pCTR = sigmoid(z_ctr), pCVR = sigmoid(z_cvr), pCTCVR = pCTR * pCVR
       Loss over ALL impressions: BCE(click, pCTR) + BCE(buy, pCTCVR).
       pCVR is never fitted on clicked-only rows, so it is defined on the entire space."""
    def init_pool(self):
        super().init_pool()
        D = self.out_w.shape[0]
        self.cvr_w, self.cvr_b = init(self.rng, D, 1, scale=0.01), T(np.full(1, -1.0))
        self.params += [self.cvr_w, self.cvr_b]

    def forward_both(self, F, Hi, Hc):
        z = self.body(F, Hi, Hc)
        B = len(F)
        return (reshape(z @ self.out_w + self.out_b, (B,)),
                reshape(z @ self.cvr_w + self.cvr_b, (B,)))


# ==========================================================================
# 3. Training, metrics
# ==========================================================================
def train(model, F, Hi, Hc, y, epochs, rng, batch=1024, lr=2e-3, wd=1e-6, y2=None):
    opt = Adam(model.params, lr=lr, wd=wd)
    for _ in range(epochs):
        order = rng.permutation(len(F))
        for s in range(0, len(F), batch):
            b = order[s:s + batch]
            if y2 is None:
                loss = bce_with_logits(model.forward(F[b], Hi[b], Hc[b]), y[b])
            else:
                zc, zv = model.forward_both(F[b], Hi[b], Hc[b])
                loss = esmm_loss(zc, zv, y[b], y2[b])
            backward(loss)
            opt.step()
    return model


def predict_logit(fn, F, Hi, Hc, batch=8192):
    return np.concatenate([fn(F[s:s + batch], Hi[s:s + batch], Hc[s:s + batch]).data
                           for s in range(0, len(F), batch)])


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # average ties
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def logloss(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def downsample_correct(p, r):
    """Undo negative downsampling at rate r: q = p / (p + (1 - p) / r)."""
    return p / (p + (1 - p) / r)


def calibration_table(y, p, n_bins=5):
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    return [(p[b == i].mean(), y[b == i].mean(), (b == i).sum()) for i in range(n_bins)]


def ece(y, p, n_bins=10):
    return sum(n / len(y) * abs(mp - my) for mp, my, n in calibration_table(y, p, n_bins))


def gradcheck():
    rng = np.random.default_rng(3)
    n = 6
    F = rng.integers(0, 50, (n, len(FIELDS)))
    Hi, Hc = rng.integers(0, 50, (n, HIST_LEN)), rng.integers(0, 50, (n, HIST_LEN))
    y, y2 = rng.integers(0, 2, n).astype(float), np.zeros(n)
    y2[y == 1] = rng.integers(0, 2, int(y.sum()))
    for cls in (FM, DCNv2, DIN, ESMM):
        m = cls(np.random.default_rng(0), 50)
        if cls is FM:
            m.V.data *= 30                                         # make pair terms non-trivial

        def loss_fn():
            if cls is ESMM:
                return esmm_loss(*m.forward_both(F, Hi, Hc), y, y2)
            return bce_with_logits(m.forward(F, Hi, Hc), y)
        backward(loss_fn())
        worst = 0.0
        for p in m.params:
            g = p.grad.copy()
            for _ in range(4):
                idx = tuple(rng.integers(0, s) for s in p.shape)
                old = p.data[idx]
                p.data[idx] = old + 1e-5
                lp = loss_fn().data
                p.data[idx] = old - 1e-5
                lm = loss_fn().data
                p.data[idx] = old
                num = (lp - lm) / 2e-5
                # floor the denominator: tiny gradients make relative error meaningless
                worst = max(worst, abs(num - g[idx]) / max(abs(num) + abs(g[idx]), 1e-6))
            p.grad = None
        print(f"gradcheck {cls.__name__:<7} max relative error {worst:.1e}")


if __name__ == "__main__":
    if "--gradcheck" in sys.argv:
        gradcheck()
        sys.exit()
    t0 = time.time()
    rng = np.random.default_rng(0)
    d = make_logs()
    tr, te = d["day"] < 5, d["day"] >= 5
    yc = d["click"]
    print(f"impressions {len(yc):,} | CTR {yc.mean():.2%} | CVR|click "
          f"{d['buy'].sum() / yc.sum():.2%} | train days 0-4: {tr.sum():,}, "
          f"test days 5-6: {te.sum():,}")

    # ---------------- Part A: CTR with negative downsampling ----------------
    R = 0.2                                                    # keep 20% of negatives
    keep = tr & ((yc == 1) | (rng.random(len(yc)) < R))
    print(f"negative downsampling r={R}: train rows {keep.sum():,}, "
          f"train CTR {yc[keep].mean():.2%}\n")
    n_buckets = 2 ** 15
    Fh, Hih, Hch = hashed_inputs(d, n_buckets)
    Fl, Hil, Hcl = hashed_inputs(d, 2 ** 18)                   # LR can afford a bigger table
    specs = [("LR + hashing", LogisticHashing(rng, 2 ** 18), (Fl, Hil, Hcl), 2, 1e-2),
             ("FM (k=8)", FM(rng, n_buckets), (Fh, Hih, Hch), 1, 5e-3),
             ("DCN-v2 (mean-pool seq)", DCNv2(rng, n_buckets), (Fh, Hih, Hch), 1, 5e-3),
             ("DIN attn + DCN-v2", DIN(rng, n_buckets), (Fh, Hih, Hch), 1, 5e-3)]
    print(f"{'CTR model':<24}{'AUC':>7}{'logloss raw':>13}{'logloss corr':>14}"
          f"{'ECE corr':>10}{'fit s':>7}")
    preds = {}
    for name, m, (F, Hi, Hc), ep, lr in specs:
        t = time.time()
        train(m, F[keep], Hi[keep], Hc[keep], yc[keep], ep, rng, batch=512, lr=lr)
        p_raw = sigmoid(predict_logit(m.forward, F[te], Hi[te], Hc[te]))
        p_cor = downsample_correct(p_raw, R)
        preds[name] = (p_raw, p_cor)
        print(f"{name:<24}{auc(yc[te], p_raw):>7.4f}{logloss(yc[te], p_raw):>13.4f}"
              f"{logloss(yc[te], p_cor):>14.4f}{ece(yc[te], p_cor):>10.4f}"
              f"{time.time() - t:>7.1f}")
    base = np.full(te.sum(), yc[tr].mean())
    print(f"{'constant train CTR':<24}{0.5:>7.4f}{'':>13}{logloss(yc[te], base):>14.4f}")
    po = d["p_ctr"][te]
    print(f"{'oracle (true pCTR)':<24}{auc(yc[te], po):>7.4f}{'':>13}"
          f"{logloss(yc[te], po):>14.4f}{ece(yc[te], po):>10.4f}")

    p_raw, p_cor = preds["DIN attn + DCN-v2"]
    print(f"\nCalibration of DIN on test, 5 equal-count bins (actual CTR {yc[te].mean():.2%}; "
          f"mean pCTR raw {p_raw.mean():.2%}, corrected {p_cor.mean():.2%})")
    print(f"{'bin':>4}{'mean raw p':>12}{'mean corr p':>13}{'observed':>10}")
    for i, ((mr, ob, _), (mc, _, _)) in enumerate(zip(calibration_table(yc[te], p_raw),
                                                      calibration_table(yc[te], p_cor))):
        print(f"{i:>4}{mr:>12.4f}{mc:>13.4f}{ob:>10.4f}")

    # ---------------- Part B: CVR, naive vs ESMM ----------------
    # Both use the same downsampled rows: every click (hence every purchase) is kept, so
    # P(buy | x, kept) = pCTR'(x) * pCVR(x) with pCTR' the downsampled CTR. Only the CTR
    # head needs the correction; pCVR is unaffected.
    rngb = np.random.default_rng(1)
    clicked = keep & (yc == 1)
    naive = train(DIN(rngb, n_buckets), Fh[clicked], Hih[clicked], Hch[clicked],
                  d["buy"][clicked], 2, rngb, batch=512, lr=5e-3)
    esmm = train(ESMM(rngb, n_buckets), Fh[keep], Hih[keep], Hch[keep], yc[keep], 2, rngb,
                 batch=512, lr=5e-3, y2=d["buy"][keep])
    p_naive = sigmoid(predict_logit(naive.forward, Fh[te], Hih[te], Hch[te]))
    zc = predict_logit(lambda *a: esmm.forward_both(*a)[0], Fh[te], Hih[te], Hch[te])
    zv = predict_logit(lambda *a: esmm.forward_both(*a)[1], Fh[te], Hih[te], Hch[te])
    p_ctr_e, p_cvr_e = downsample_correct(sigmoid(zc), R), sigmoid(zv)
    clk_te = yc[te] == 1
    bic, buy_te = d["buy_if_click"][te], d["buy"][te]
    print(f"\nCVR: naive model sees {clicked.sum():,} clicked rows; ESMM sees all "
          f"{keep.sum():,} rows")
    print(f"{'model':<18}{'AUC clicked':>12}{'AUC all imp.*':>15}{'mean pCVR all':>15}"
          f"{'CTCVR AUC':>11}")
    p_ctr_din = preds["DIN attn + DCN-v2"][1]
    for name, pcvr, pctr in [("naive CVR (DIN)", p_naive, p_ctr_din),
                             ("ESMM (DIN body)", p_cvr_e, p_ctr_e)]:
        print(f"{name:<18}{auc(buy_te[clk_te], pcvr[clk_te]):>12.4f}{auc(bic, pcvr):>15.4f}"
              f"{pcvr.mean():>15.4f}{auc(buy_te, pctr * pcvr):>11.4f}")
    print(f"{'oracle':<18}{auc(buy_te[clk_te], d['p_cvr'][te][clk_te]):>12.4f}"
          f"{auc(bic, d['p_cvr'][te]):>15.4f}{d['p_cvr'][te].mean():>15.4f}"
          f"{auc(buy_te, po * d['p_cvr'][te]):>11.4f}")
    print("* vs simulated buy-if-clicked labels on EVERY test impression (only possible in "
          "simulation)")
    print(f"\ntotal runtime {time.time() - t0:.1f}s")
