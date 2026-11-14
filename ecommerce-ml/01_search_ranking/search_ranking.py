"""Product search, the 2024-2026 way, in NumPy: hybrid retrieval + LambdaMART + unbiased LTR.

Pipeline on a synthetic catalog where users type a mix of English and Hinglish
("lal chappal" for red sandals) but sellers write English titles:

  Stage 0  BM25 over an inverted index                         (lexical baseline)
  Stage 1  dense bi-encoder (two-tower, in-batch softmax + logQ) trained on a click log,
           exact top-k by cosine (stands in for an HNSW index), fused with BM25 by
           reciprocal rank fusion (RRF)                          -> hybrid top-100
  Stage 2  LambdaMART: gradient-boosted trees fitted to LambdaRank gradients
           over hybrid candidates                                -> top-10 shown
  Bonus    learning from position-biased clicks: estimate the examination propensity
           with a swap experiment, then train LambdaMART on naive vs IPS-corrected clicks.

NumPy + standard library only. Runs in well under a minute on a laptop CPU.
"""
import math
import time
from collections import Counter, defaultdict

import numpy as np

SEED = 7
K_RETRIEVE = 100
N_CODES = 300

# --------------------------------------------------------------------------- catalog vocabulary
# category -> (English title words, Hinglish / synonym words users type, brands)
CATEGORIES = {
    "kurti":       (["kurti"],                ["kurta", "kurtis"],            ["libas", "anouk", "rangmanch", "sangria"]),
    "saree":       (["saree"],                ["sari", "sadi"],               ["mimosa", "satrani", "kashvi", "anand"]),
    "jeans":       (["jeans", "denim"],       ["jeens", "pant"],              ["levis", "wrangler", "roadster", "spykar"]),
    "tshirt":      (["tshirt"],               ["tees", "tshirts"],            ["hrx", "bewakoof", "puma", "allensolly"]),
    "sneakers":    (["sneakers", "shoes"],    ["joote", "jute"],              ["campus", "sparx", "redtape", "bata"]),
    "sandals":     (["sandals", "slippers"],  ["chappal", "chappals"],        ["paragon", "relaxo", "metro", "bata"]),
    "mobilecover": (["mobile", "cover"],      ["phone", "backcover"],         ["spigen", "kapaver", "generic", "tbz"]),
    "earphones":   (["earphones", "wireless"], ["earbuds", "headphone"],      ["boat", "noise", "jbl", "boult"]),
    "smartwatch":  (["smartwatch"],           ["ghadi", "watch"],             ["fireboltt", "amazfit", "noise", "boat"]),
    "bedsheet":    (["bedsheet", "double"],   ["chadar", "chaddar"],          ["bombaydyeing", "spaces", "jaipuri", "raymond"]),
    "lipstick":    (["lipstick", "matte"],    ["lipstik", "lali"],            ["lakme", "maybelline", "sugar", "swiss"]),
    "cooker":      (["pressure", "cooker"],   ["kukar", "cookar"],            ["prestige", "hawkins", "pigeon", "butterfly"]),
}
COLORS = {"red": "lal", "blue": "neela", "black": "kala", "white": "safed", "green": "hara",
          "pink": "gulabi", "yellow": "peela", "maroon": "maroon", "grey": "grey", "navy": "navy"}
MATERIALS = {"cotton": "suti", "silk": "resham", "rayon": "rayon", "polyester": "polyester",
             "leather": "chamda", "steel": "steel", "plastic": "plastic", "georgette": "georgette"}
FILLER = ["women", "men", "girls", "combo", "pack", "of", "2", "new", "latest", "stylish",
          "printed", "solid", "trendy", "premium", "pure", "soft", "comfortable"]
CATS = list(CATEGORIES)
COLOR_LIST, MAT_LIST = list(COLORS), list(MATERIALS)


def make_catalog(rng, n=4000):
    P = dict(cat=rng.integers(len(CATS), size=n), color=rng.integers(len(COLOR_LIST), size=n),
             material=rng.integers(len(MAT_LIST), size=n), brand=rng.integers(4, size=n))
    q = rng.beta(2, 2, size=n)
    P["spam"] = rng.random(n) < 0.12                  # keyword-stuffed, low-quality listings
    q[P["spam"]] *= 0.3
    P["quality"] = q                                  # hidden; only noisy proxies are observed
    P["n_reviews"] = rng.lognormal(2.0 + 3.0 * q, 1.0).astype(int)
    # a rating is only trustworthy with enough reviews: 3-review listings are often 4.8 stars
    few = P["n_reviews"] < 15
    P["rating"] = np.clip(np.where(few, rng.uniform(3.8, 5.0, n),
                                   2.6 + 2.2 * q + rng.normal(0, 0.3, n)), 1, 5)
    # ~15% of listings carry a model code (e.g. "x217"): rare tokens users type verbatim
    P["code"] = np.where(rng.random(n) < 0.15, rng.integers(N_CODES, size=n), -1)
    P["hist_ctr"] = np.clip(0.02 + 0.08 * q + rng.normal(0, 0.015, n), 0.001, 0.5)
    P["price"] = rng.lognormal(6.0, 0.7, n)
    titles = []
    for i in range(n):
        en, _, brands = CATEGORIES[CATS[P["cat"][i]]]
        t = [brands[P["brand"][i]], COLOR_LIST[P["color"][i]], MAT_LIST[P["material"][i]], *en]
        t += list(rng.choice(FILLER, rng.integers(2, 6)))
        if P["code"][i] >= 0:
            t.append(f"x{P['code'][i]}")
        if P["spam"][i]:
            t += en * 3 + list(rng.choice(COLOR_LIST, 4)) + list(rng.choice(MAT_LIST, 2))
        rng.shuffle(t)
        titles.append(t)
    P["title"] = titles
    return P


def make_intent(rng, P):
    if rng.random() < 0.1:                            # navigational: "boat x217"
        d = int(rng.choice(np.nonzero(P["code"] >= 0)[0]))
        return dict(cat=int(P["cat"][d]), color=None, brand=int(P["brand"][d]), material=None,
                    code=int(P["code"][d]), budget=False)
    return dict(cat=int(rng.integers(len(CATS))),
                color=int(rng.integers(len(COLOR_LIST))) if rng.random() < 0.6 else None,
                brand=int(rng.integers(4)) if rng.random() < 0.25 else None,
                material=int(rng.integers(len(MAT_LIST))) if rng.random() < 0.3 else None,
                code=None, budget=bool(rng.random() < 0.2))


def surface_form(it, rng, p_hinglish):
    """Render an intent as the string a user types. Hinglish users pick vernacular words."""
    en, hi, brands = CATEGORIES[CATS[it["cat"]]]
    hing = rng.random() < p_hinglish
    toks = [hi[rng.integers(len(hi))] if hing else en[rng.integers(len(en))]]
    if it["material"] is not None:
        m = MAT_LIST[it["material"]]
        toks.insert(0, MATERIALS[m] if hing else m)
    if it["color"] is not None:
        c = COLOR_LIST[it["color"]]
        toks.insert(0, COLORS[c] if hing else c)
    if it["brand"] is not None:
        toks.insert(0, brands[it["brand"]])
    if it["code"] is not None:
        toks.append(f"x{it['code']}")
    if it["budget"]:                                  # price intent: "sasta", "cheap", "under 500"
        toks.append(["sasta", "cheap", "under500"][rng.integers(3)] if hing else
                    ["cheap", "under500"][rng.integers(2)])
    if hing and rng.random() < 0.3:
        toks.append("ladies")
    return toks, hing


def relevance(it, P, rng):
    """Graded 0..3 label for every product. The rules are deliberately non-additive (gates and
    interactions), like real relevance guidelines:
      wrong category -> 0;  any typed attribute contradicted ("red" query, blue kurti) -> at most 1;
      budget query and price > Rs 500 -> at most 1;  otherwise quality decides 1 vs 2 vs 3."""
    n = len(P["cat"])
    m = np.ones(n)
    contradicted = np.zeros(n, bool)
    for a in ("color", "brand", "material"):
        if it[a] is not None:
            m += np.where(P[a] == it[a], 0.5, 0.0)
            contradicted |= P[a] != it[a]
    if it["code"] is not None:
        m += np.where(P["code"] == it["code"], 2.0, 0.0)
    s = m + 1.8 * P["quality"] + rng.normal(0, 0.25, n)
    rel = np.clip(np.floor(s), 0, 3).astype(int)
    cap = contradicted | (it["budget"] & (P["price"] > 500))
    rel[cap] = np.minimum(rel[cap], 1)
    rel[P["cat"] != it["cat"]] = 0
    return rel


# --------------------------------------------------------------------------- stage 0: BM25
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b, self.N = k1, b, len(docs)
        self.dl = np.array([len(d) for d in docs], float)
        self.avgdl = self.dl.mean()
        self.index = defaultdict(list)                # term -> posting list [(doc, tf)]
        for d, toks in enumerate(docs):
            for t, tf in Counter(toks).items():
                self.index[t].append((d, tf))
        self.postings = {t: (np.array([d for d, _ in pl]), np.array([f for _, f in pl], float))
                         for t, pl in self.index.items()}
        self.idf = {t: math.log(1 + (self.N - len(pl) + 0.5) / (len(pl) + 0.5))
                    for t, pl in self.index.items()}

    def score(self, q_toks):
        s = np.zeros(self.N)
        for t in set(q_toks):                         # term-at-a-time over posting lists
            if t in self.postings:
                ids, tf = self.postings[t]
                norm = self.k1 * (1 - self.b + self.b * self.dl[ids] / self.avgdl)
                s[ids] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return s


# --------------------------------------------------------------------------- stage 1: two-tower
class TwoTower:
    """Bag-of-tokens towers: e(x) = normalize(mean of token embeddings). Separate tables for
    queries and products (asymmetric towers), trained with in-batch sampled softmax."""

    def __init__(self, vocab, dim=32, tau=0.07, seed=SEED):
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.V, self.tau = len(vocab), tau
        r = np.random.default_rng(seed)
        self.Eq = r.normal(0, 0.1, (self.V + 1, dim))   # last row = padding
        self.Ep = r.normal(0, 0.1, (self.V + 1, dim))
        self.Eq[-1] = self.Ep[-1] = 0
        self.opt = {k: [np.zeros_like(self.Eq), np.zeros_like(self.Eq)] for k in ("q", "p")}
        self.t = 0

    def ids(self, token_lists, L=16):
        M = np.full((len(token_lists), L), self.V)
        for i, toks in enumerate(token_lists):
            ii = [self.vocab[t] for t in toks if t in self.vocab][:L]
            M[i, :len(ii)] = ii
        return M

    def counts(self, M):
        """(B, V+1) bag-of-tokens count matrix; pooling becomes a matmul (fast, no add.at)."""
        C = np.bincount((np.arange(len(M))[:, None] * (self.V + 1) + M).ravel(),
                        minlength=len(M) * (self.V + 1)).reshape(len(M), self.V + 1).astype(float)
        C[:, -1] = 0                                  # padding does not count
        return C / np.maximum(C.sum(1, keepdims=True), 1)

    def encode(self, E, M):
        C = self.counts(M)
        v = C @ E                                     # mean pooling (B, d)
        norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        return v / norm, (C, v, norm)

    @staticmethod
    def back_encode(du, cache):
        C, v, norm = cache
        u = v / norm
        dv = (du - u * np.sum(u * du, 1, keepdims=True)) / norm   # through L2 normalisation
        return C.T @ dv                                           # through mean pooling

    def step(self, Mq, Mp, pid, log_q, lr=0.01):
        """One in-batch softmax step. Row i's positive is product i; the other products in the
        batch are negatives. logQ correction subtracts log(sampling prob) of each in-batch item
        so popular items are not over-penalised as negatives (Yi et al., RecSys 2019)."""
        u, cq = self.encode(self.Eq, Mq)
        w, cp = self.encode(self.Ep, Mp)
        S = u @ w.T / self.tau - log_q[None, :]
        same = (pid[:, None] == pid[None, :]) & ~np.eye(len(pid), dtype=bool)
        S[same] = -1e9                                # accidental duplicates are not negatives
        S -= S.max(1, keepdims=True)
        A = np.exp(S)
        A /= A.sum(1, keepdims=True)
        loss = -np.mean(np.log(np.diag(A) + 1e-12))
        dS = (A - np.eye(len(pid))) / len(pid) / self.tau
        grads = {"q": self.back_encode(dS @ w, cq), "p": self.back_encode(dS.T @ u, cp)}
        self.t += 1
        for k, E in (("q", self.Eq), ("p", self.Ep)):              # Adam
            m, s = self.opt[k]
            m[:] = 0.9 * m + 0.1 * grads[k]
            s[:] = 0.999 * s + 0.001 * grads[k] ** 2
            E -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(s / (1 - 0.999 ** self.t)) + 1e-8)
        return loss


def rrf(rank_lists, k=60):
    """Reciprocal rank fusion: score(d) = sum_r 1 / (k + rank_r(d)), ranks starting at 1."""
    s = defaultdict(float)
    for ranks in rank_lists:
        for r, d in enumerate(ranks):
            s[d] += 1.0 / (k + r + 1)
    return s


# --------------------------------------------------------------------------- metrics
def dcg(rels, k):
    rels = np.asarray(rels, float)[:k]
    return np.sum((2 ** rels - 1) / np.log2(np.arange(2, rels.size + 2)))


def ndcg(rels_ranked, all_rels, k=10):
    ideal = dcg(np.sort(all_rels)[::-1], k)
    return dcg(rels_ranked, k) / ideal if ideal > 0 else 0.0


# --------------------------------------------------------------------------- stage 2: LambdaMART
def lambdas(S, Y, valid, k=10, sigma=1.0):
    """LambdaRank gradients g = dC/ds and Hessians h for a padded batch of queries.
    S, Y, valid: (Q, n). Pair (i, j) counts when y_i > y_j; its RankNet gradient is scaled by
    |delta NDCG@k| from swapping i and j in the current ranking (Burges 2010)."""
    Sm = np.where(valid, S, -np.inf)
    rank = np.empty_like(Y, dtype=int)
    np.put_along_axis(rank, np.argsort(-Sm, axis=1, kind="stable"), np.arange(Y.shape[1])[None, :], 1)
    disc = np.where((rank < k) & valid, 1.0 / np.log2(rank + 2.0), 0.0)
    gain = np.where(valid, 2.0 ** np.maximum(Y, 0) - 1, 0.0)
    top = -np.sort(-gain, axis=1)[:, :k]
    idcg = np.maximum((top / np.log2(np.arange(2, top.shape[1] + 2))).sum(1), 1e-9)
    Pm = (Y[:, :, None] > Y[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    dN = np.abs((gain[:, :, None] - gain[:, None, :]) * (disc[:, :, None] - disc[:, None, :])) / idcg[:, None, None]
    Sd = np.clip(np.where(valid, S, 0)[:, :, None] - np.where(valid, S, 0)[:, None, :], -30, 30)
    rho = 1.0 / (1.0 + np.exp(sigma * Sd))
    lam = np.where(Pm, -sigma * rho * dN, 0.0)        # pair (i above j): push i up, j down
    hess = np.where(Pm, sigma ** 2 * rho * (1 - rho) * dN, 0.0)
    return lam.sum(2) - lam.sum(1), hess.sum(2) + hess.sum(1)


class HistTree:
    """Depth-limited regression tree on pre-binned features, Newton leaf values
    (the XGBoost / LightGBM recipe: gain = GL^2/(HL+l) + GR^2/(HR+l) - G^2/(H+l))."""

    def __init__(self, depth=4, lam=1.0, min_hess=1e-3, min_rows=20):
        self.depth, self.lam, self.min_hess, self.min_rows = depth, lam, min_hess, min_rows

    def fit(self, Xb, g, h, n_bins):
        F = Xb.shape[1]
        self.nodes = {}                               # node id -> (feature, bin threshold) or leaf
        frontier = [(0, np.arange(len(g)))]
        for d in range(self.depth + 1):
            nxt = []
            for nid, idx in frontier:
                G, H = g[idx].sum(), h[idx].sum()
                if d == self.depth or len(idx) < 2 * self.min_rows:
                    self.nodes[nid] = ("leaf", -G / (H + self.lam))
                    continue
                flat = (Xb[idx] + np.arange(F) * n_bins).ravel()
                Gb = np.bincount(flat, np.repeat(g[idx], F), F * n_bins).reshape(F, n_bins)
                Hb = np.bincount(flat, np.repeat(h[idx], F), F * n_bins).reshape(F, n_bins)
                Cb = np.bincount(flat, minlength=F * n_bins).reshape(F, n_bins)
                GL, HL, CL = Gb.cumsum(1), Hb.cumsum(1), Cb.cumsum(1)
                GR, HR, CR = G - GL, H - HL, len(idx) - CL
                gain = GL ** 2 / (HL + self.lam) + GR ** 2 / (HR + self.lam) - G ** 2 / (H + self.lam)
                gain[(CL < self.min_rows) | (CR < self.min_rows) | (HL < self.min_hess) | (HR < self.min_hess)] = -np.inf
                f, t = np.unravel_index(np.argmax(gain), gain.shape)
                if not np.isfinite(gain[f, t]) or gain[f, t] <= 0:
                    self.nodes[nid] = ("leaf", -G / (H + self.lam))
                    continue
                self.nodes[nid] = ("split", f, t)
                left = Xb[idx, f] <= t
                nxt += [(2 * nid + 1, idx[left]), (2 * nid + 2, idx[~left])]
            frontier = nxt
        return self

    def predict(self, Xb):
        n_nodes = 2 ** (self.depth + 1) - 1
        feat, thr = np.zeros(n_nodes, int), np.zeros(n_nodes, int)
        is_leaf, val = np.ones(n_nodes, bool), np.zeros(n_nodes)
        for nid, node in self.nodes.items():
            if node[0] == "leaf":
                val[nid] = node[1]
            else:
                is_leaf[nid], feat[nid], thr[nid] = False, node[1], node[2]
        nid = np.zeros(len(Xb), int)
        for _ in range(self.depth):                   # walk all rows down one level at a time
            go = ~is_leaf[nid]
            left = Xb[np.arange(len(Xb)), feat[nid]] <= thr[nid]
            nid = np.where(go, np.where(left, 2 * nid + 1, 2 * nid + 2), nid)
        return val[nid]


class LambdaMART:
    def __init__(self, n_trees=30, lr=0.25, depth=4, n_bins=32):
        self.n_trees, self.lr, self.depth, self.n_bins = n_trees, lr, depth, n_bins

    def bin(self, X):
        return np.stack([np.searchsorted(self.edges[f], X[:, f]) for f in range(X.shape[1])], 1)

    def fit(self, groups, chunk=32):
        """groups: list of (X, y) per query; y is the (possibly fractional) graded label."""
        X = np.vstack([g[0] for g in groups])
        lens = np.array([len(g[1]) for g in groups])
        n_max = lens.max()
        valid = np.arange(n_max)[None, :] < lens[:, None]      # padded (Q, n_max) layout
        Y = np.full(valid.shape, -1.0)
        Y[valid] = np.concatenate([g[1] for g in groups])
        self.edges = [np.unique(np.quantile(X[:, f], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
                      for f in range(X.shape[1])]
        Xb, s, self.trees = self.bin(X), np.zeros(len(X)), []
        for _ in range(self.n_trees):
            S = np.zeros(valid.shape)
            S[valid] = s
            G, H = np.zeros(valid.shape), np.zeros(valid.shape)
            for a in range(0, len(groups), chunk):
                G[a:a + chunk], H[a:a + chunk] = lambdas(S[a:a + chunk], Y[a:a + chunk], valid[a:a + chunk])
            tree = HistTree(self.depth).fit(Xb, G[valid], H[valid], self.n_bins)
            s += self.lr * tree.predict(Xb)
            self.trees.append(tree)
        return self

    def predict(self, X):
        Xb = self.bin(X)
        return self.lr * sum(t.predict(Xb) for t in self.trees)


# --------------------------------------------------------------------------- features
FEATURES = ["bm25", "dense_cos", "rrf", "in_bm25_top", "in_dense_top", "frac_q_in_title",
            "pred_cat_match", "n_attrs", "budget_query",
            "color_match", "brand_match", "material_match", "title_len", "rating",
            "log_reviews", "hist_ctr", "log_price"]


def feature_matrix(it, toks, cand, P, bm25_s, cos_s, rrf_s, pred_cat, top_b, top_d):
    """Attribute matches compare the *normalised* query attributes (what query
    understanding, topic 02, extracts: lal -> red) to structured catalog fields."""
    tset = set(toks)
    sb, sd = set(top_b.tolist()), set(top_d.tolist())
    rows = []
    for d in cand:
        rows.append([
            bm25_s[d], cos_s[d], rrf_s.get(d, 0.0), float(d in sb), float(d in sd),
            sum(t in tset for t in set(P["title"][d])) / max(len(tset), 1),
            float(P["cat"][d] == pred_cat),
            sum(it[a] is not None for a in ("color", "brand", "material")),
            float(bool(tset & {"sasta", "cheap", "under500"})),
            float(it["color"] is not None and P["color"][d] == it["color"]),
            float(it["brand"] is not None and P["brand"][d] == it["brand"]),
            float(it["material"] is not None and P["material"][d] == it["material"]),
            len(P["title"][d]), P["rating"][d], math.log1p(P["n_reviews"][d]),
            P["hist_ctr"][d], math.log(P["price"][d])])
    return np.array(rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    P = make_catalog(rng)
    N = len(P["cat"])
    bm25 = BM25(P["title"])
    pop = np.log1p(P["n_reviews"]).astype(float)
    print(f"catalog: {N} products, {len(bm25.index)} title terms, avg title {bm25.avgdl:.1f} tokens, "
          f"{P['spam'].mean():.0%} keyword-stuffed")

    # ---------------- click log for the bi-encoder: (query string, clicked product)
    n_clicks = 20000
    q_toks, pos = [], []
    for _ in range(n_clicks):
        it = make_intent(rng, P)
        toks, _ = surface_form(it, rng, p_hinglish=0.4)
        rel = relevance(it, P, rng)
        cand = np.nonzero(rel >= 2)[0]
        if cand.size == 0:
            continue
        w = np.exp(0.5 * pop[cand])                   # users click popular relevant items more
        q_toks.append(toks)
        pos.append(int(rng.choice(cand, p=w / w.sum())))
    pos = np.array(pos)
    vocab = sorted(set(bm25.index) | {t for q in q_toks for t in q})
    tt = TwoTower(vocab)
    Mq_all, Mp_all = tt.ids(q_toks), tt.ids(P["title"])
    freq = np.bincount(pos, minlength=N) + 1.0
    log_q = np.log(freq / freq.sum())                 # sampling probability of each product
    B, steps = 256, 600
    for st in range(steps):
        b = rng.integers(len(pos), size=B)
        loss = tt.step(Mq_all[b], Mp_all[pos[b]], pos[b], log_q[pos[b]])
        if st in (0, steps // 2, steps - 1):
            print(f"two-tower step {st:4d}  in-batch softmax loss {loss:.3f}")
    item_vecs, _ = tt.encode(tt.Ep, Mp_all)          # offline: embed the whole catalog
    seen_strings = {" ".join(q) for q in q_toks}

    # ---------------- evaluation queries (train for the ranker, test for everything)
    def make_queries(n):
        out = []
        for _ in range(n):
            it = make_intent(rng, P)
            toks, hing = surface_form(it, rng, p_hinglish=0.4)
            out.append((it, toks, hing, relevance(it, P, rng)))
        return out
    train_q, test_q = make_queries(300), make_queries(150)
    unseen = np.mean([" ".join(q[1]) not in seen_strings for q in test_q])
    print(f"ranker queries: {len(train_q)} train / {len(test_q)} test "
          f"({unseen:.0%} of test query strings never appear in the click log)")

    # category centroids in query-embedding space = a tiny embedding-based query classifier
    cat_vec = np.zeros((len(CATS), item_vecs.shape[1]))
    np.add.at(cat_vec, P["cat"], item_vecs)
    cat_vec /= np.linalg.norm(cat_vec, axis=1, keepdims=True)

    def retrieve(it, toks):
        b = bm25.score(toks)
        u, _ = tt.encode(tt.Eq, tt.ids([toks]))
        c = item_vecs @ u[0]                          # exact MIPS; production uses HNSW / IVF-PQ
        top_b = np.argsort(-b, kind="stable")[:K_RETRIEVE]
        top_b = top_b[b[top_b] > 0]                   # BM25 returns nothing on zero term overlap
        top_d = np.argsort(-c, kind="stable")[:K_RETRIEVE]
        fused = rrf([top_b, top_d])
        top_h = np.array(sorted(fused, key=lambda d: -fused[d]))   # union, RRF-ordered (<=200)
        pred_cat = int(np.argmax(cat_vec @ u[0]))
        return b, c, fused, top_b, top_d, top_h, pred_cat

    # ---------------- stage 1: retrieval recall
    print(f"\n--- stage 1 retrieval, test queries: recall of products with rel>=2 ---")
    print(f"{'retriever':<30}{'all':>7}{'English':>9}{'Hinglish':>10}{'model-code':>12}")
    RETRIEVERS = lambda r: (("BM25 top-100", r[3]), ("dense two-tower top-100", r[4]),
                            ("hybrid RRF top-100", r[5][:K_RETRIEVE]),
                            ("hybrid union (<=200)", r[5]))
    rec = defaultdict(list)
    cache = {}
    for qi, (it, toks, hing, rel) in enumerate(test_q):
        r = retrieve(it, toks)
        cache[qi] = r
        good = set(np.nonzero(rel >= 2)[0])
        exact = set(np.nonzero(P["code"] == it["code"])[0]) if it["code"] is not None else None
        for name, top in RETRIEVERS(r):
            got = set(top.tolist())
            rec[(name, hing)].append(len(good & got) / max(len(good), 1))
            if exact:
                rec[(name, "code")].append(len(exact & got) / len(exact))
    for name, _ in RETRIEVERS(cache[0]):
        e, h, c = rec[(name, False)], rec[(name, True)], rec[(name, "code")]
        print(f"{name:<30}{np.mean(e + h):>7.3f}{np.mean(e):>9.3f}{np.mean(h):>10.3f}{np.mean(c):>12.3f}")
    print(f"(model-code column: recall of the exact SKU on {len(rec[('BM25 top-100', 'code')])} navigational queries)")

    # ---------------- stage 2: features over hybrid candidates
    def build(queries, cached=None):
        groups, meta = [], []
        for qi, (it, toks, hing, rel) in enumerate(queries):
            b, c, fused, tb, td, top_h, pc = cached[qi] if cached else retrieve(it, toks)
            X = feature_matrix(it, toks, top_h, P, b, c, fused, pc, tb, td)
            groups.append((X, rel[top_h].astype(float)))
            meta.append((top_h, rel, hing))
        return groups, meta
    train_g, _ = build(train_q)
    test_g, test_meta = build(test_q, cache)
    Xtr = np.vstack([g[0] for g in train_g])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    train_g = [((X - mu) / sd, y) for X, y in train_g]
    test_g = [((X - mu) / sd, y) for X, y in test_g]
    fi = {n: i for i, n in enumerate(FEATURES)}

    def report(name, score_fn):
        # NDCG@10 against the ideal over the WHOLE catalog, so retrieval misses are penalised
        nd = {False: [], True: []}
        spam = []
        for (X, y), (cand, rel, hing) in zip(test_g, test_meta):
            order = np.argsort(-score_fn(X), kind="stable")
            nd[hing].append(ndcg(rel[cand[order]], rel, 10))
            spam.append(P["spam"][cand[order[:10]]].mean())
        a = nd[False] + nd[True]
        print(f"{name:<40}{np.mean(a):>8.3f}{np.mean(nd[False]):>9.3f}{np.mean(nd[True]):>10.3f}"
              f"{np.mean(spam):>8.1%}")

    print("\n--- stage 2 ranking of the hybrid union, test queries: NDCG@10 (ideal = full catalog) ---")
    print(f"{'ranker':<40}{'all':>8}{'English':>9}{'Hinglish':>10}{'spam@10':>8}")
    # BM25-only = the pre-2020 stack: BM25 retrieval and BM25 order
    nd_b = {False: [], True: []}
    sp_b = []
    for qi, (it, toks, hing, rel) in enumerate(test_q):
        top_b = cache[qi][3]
        nd_b[hing].append(ndcg(rel[top_b], rel, 10))
        sp_b.append(P["spam"][top_b[:10]].mean() if len(top_b) else 0.0)
    print(f"{'BM25 retrieval + BM25 order (baseline)':<40}{np.mean(nd_b[False] + nd_b[True]):>8.3f}"
          f"{np.mean(nd_b[False]):>9.3f}{np.mean(nd_b[True]):>10.3f}{np.mean(sp_b):>8.1%}")
    report("hybrid + RRF order", lambda X: X[:, fi["rrf"]])
    w_lin = np.linalg.lstsq(np.c_[np.vstack([g[0] for g in train_g]), np.ones(len(Xtr))],
                            np.concatenate([g[1] for g in train_g]), rcond=None)[0]
    report("hybrid + linear regression on labels", lambda X: X @ w_lin[:-1])
    t1 = time.time()
    lm = LambdaMART().fit(train_g)
    report("hybrid + LambdaMART (30 trees, depth 4)", lm.predict)
    print(f"(LambdaMART trained in {time.time() - t1:.1f}s)")

    # ---------------- bonus: unbiased LTR from position-biased clicks
    print("\n--- learning from position-biased clicks (logged under the RRF order, top-10 shown) ---")
    n_sess, shown, eta = 30, 10, 1.0
    true_prop = (1.0 / np.arange(1, shown + 1)) ** eta
    p_click = lambda y: 0.05 + 0.9 * (2.0 ** y - 1) / 7.0
    # 1) swap experiment on a slice of traffic: swap result 1 with result k, compare clicks at
    #    rank 1 vs rank k for the SAME documents -> p_k / p_1 without knowing relevance.
    c1, ck = np.zeros(shown), np.zeros(shown)
    for X, y in train_g:
        order = np.argsort(-X[:, fi["rrf"]], kind="stable")[:shown]
        for k in range(1, shown):
            # doc at original rank 1 shown at rank k+1 and vice versa, n_sess sessions each way
            d1, dk = y[order[0]], y[order[k]]
            ck[k] += rng.binomial(n_sess, true_prop[k] * p_click(d1)) + rng.binomial(n_sess, true_prop[k] * p_click(dk))
            c1[k] += rng.binomial(n_sess, true_prop[0] * p_click(dk)) + rng.binomial(n_sess, true_prop[0] * p_click(d1))
    est_prop = np.r_[1.0, ck[1:] / c1[1:]]
    print("propensity p(rank)/p(1): true " + " ".join(f"{p:.2f}" for p in true_prop[:6])
          + "\n                         est. " + " ".join(f"{p:.2f}" for p in est_prop[:6]))
    # 2) log clicks under the production order, train LambdaMART on naive vs IPS labels
    naive_g, ips_g = [], []
    for X, y in train_g:
        order = np.argsort(-X[:, fi["rrf"]], kind="stable")[:shown]
        clicks = rng.binomial(n_sess, true_prop * p_click(y[order]))
        ctr = clicks / n_sess
        naive_g.append((X[order], 3 * ctr / max(ctr.max(), 1e-9)))
        ips = np.clip(ctr / est_prop, 0, 1)           # E[click/p] = P(click | examined)
        ips_g.append((X[order], 3 * ips / max(ips.max(), 1e-9)))
    report("LambdaMART on naive clicks", LambdaMART().fit(naive_g).predict)
    report("LambdaMART on IPS-corrected clicks", LambdaMART().fit(ips_g).predict)
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
