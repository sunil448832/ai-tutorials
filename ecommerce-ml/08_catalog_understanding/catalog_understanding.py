"""Catalog understanding on a synthetic multimodal catalog (NumPy + stdlib only).

Each listing has a title (text) and an "image" (a feature vector standing in for the output
of a frozen vision backbone). Some titles are keyword-stuffed or generic, sellers write the
same product with different spellings (saree / sari / saadi), resellers re-upload the same
product, and colour/size variants look alike but are different SKUs.

Part A  Pretrain a CLIP-style two-tower model (text tower + image tower, symmetric InfoNCE
        with in-batch negatives) on unlabeled (title, image) pairs.
Part B  Categorization over a 2-level taxonomy:
        baselines  = majority class, TF-IDF + multinomial NB, TF-IDF + softmax LR
        modern     = zero-shot (prompt embedding vs image embedding) and a linear head on
                     the fused multimodal embedding, at a small and a full label budget.
Part C  Near-duplicate detection:
        baseline   = MinHash + LSH banding on title shingles
        modern     = embedding similarity with an IVF approximate-nearest-neighbour index
                     (k-means coarse quantizer, nprobe lists), text / image / fused.
"""
import os

# small matrices: multi-threaded BLAS spends more time synchronising than computing
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402

import numpy as np  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic multimodal catalog
# ---------------------------------------------------------------------------
# leaf -> (L1 parent, concepts); each concept has several surface forms that sellers use
TAXONOMY = {
    "saree": ("fashion", [["saree", "sari", "saadi"], ["silk", "resham"], ["banarasi"],
                          ["georgette"], ["blouse piece", "blouse"], ["zari"], ["printed"]]),
    "kurti": ("fashion", [["kurti", "kurthi", "kurta"], ["anarkali"], ["rayon"], ["a-line"],
                          ["dupatta", "chunni"], ["cotton", "coton"], ["printed"]]),
    "men_tshirt": ("fashion", [["t-shirt", "tshirt", "tee"], ["round neck"], ["polo"],
                               ["regular fit"], ["cotton", "coton"], ["half sleeve"], ["printed"]]),
    "phone_cover": ("electronics", [["back cover", "mobile cover", "case"], ["silicone"],
                                    ["transparent"], ["shockproof"], ["redmi", "samsung", "vivo"]]),
    "earphones": ("electronics", [["earphones", "earbuds", "headphones"], ["bluetooth", "blutooth"],
                                  ["wireless"], ["neckband"], ["bass"], ["mic"]]),
    "kitchen_storage": ("home", [["container", "dabba", "jar"], ["airtight"], ["kitchen"],
                                 ["steel"], ["masala box"], ["organiser", "organizer"]]),
    "bedsheet": ("home", [["bedsheet", "chadar", "bed sheet"], ["double bed"], ["king size"],
                          ["pillow covers"], ["jaipuri"], ["cotton", "coton"], ["printed"]]),
    "toys": ("kids", [["toy", "khilona"], ["kids", "bachon"], ["remote control"], ["doll"],
                      ["puzzle"], ["building blocks"], ["soft toy", "teddy"]]),
}
LEAVES = list(TAXONOMY)
L1 = sorted({p for p, _ in TAXONOMY.values()})
LEAF_TO_L1 = np.array([L1.index(TAXONOMY[c][0]) for c in LEAVES])
COMMON = ["combo", "pack of 2", "new", "latest", "trendy", "stylish", "best", "offer", "sale",
          "free delivery", "cod", "sasta", "premium", "for women", "for men", "big size", "gift"]
COLOURS = ["red", "blue", "black", "pink", "green", "yellow", "white", "maroon"]
BRANDS = ["shree", "ganesh", "fashion hub", "trendz", "nova", "kraft", "royal", "maa", "sai"]
D_LATENT, D_IMG = 16, 48


def attribute_code(rng):
    if rng.random() < 0.5:
        return f"{chr(97 + rng.integers(26))}{rng.integers(10, 100)}"            # model code
    return f"{rng.integers(1, 20) * 50}{rng.choice(['ml', 'gm', 'cm'])}"         # size


def render_title(prod, rng):
    """One seller's rendering of a product: random surface forms, order, noise words."""
    concepts = TAXONOMY[LEAVES[prod["cat"]]][1]
    words = [str(rng.choice(concepts[k])) for k in prod["concepts"]]
    words += [prod["colour"]] + prod["codes"][: rng.integers(1, 3)]
    words += list(rng.choice(COMMON, size=rng.integers(1, 4), replace=False))
    if rng.random() < 0.6:
        words.append(str(rng.choice(BRANDS)))
    rng.shuffle(words)
    return " ".join(words)


def make_catalog(n_products, rng):
    mu = rng.normal(0, 0.9, (len(LEAVES), D_LATENT))            # category centroids
    G = rng.normal(0, 1 / np.sqrt(D_LATENT), (D_LATENT, D_IMG))  # "vision backbone"
    prior = np.array([0.22, 0.20, 0.14, 0.12, 0.10, 0.09, 0.08, 0.05])
    products = []
    for p in range(n_products):
        if products and rng.random() < 0.15:                    # colour/size variant of a sibling
            par = products[rng.integers(len(products))]
            prod = dict(par, z=par["z"] + rng.normal(0, 0.15, D_LATENT),
                        colour=str(rng.choice([c for c in COLOURS if c != par["colour"]])),
                        codes=[attribute_code(rng), attribute_code(rng)], parent=par["id"])
        else:
            c = rng.choice(len(LEAVES), p=prior)
            n_conc = len(TAXONOMY[LEAVES[c]][1])
            generic = rng.random() < 0.3                        # keyword-stuffed / vague title
            k = rng.integers(0, 2) if generic else rng.integers(2, 4)
            # head concept (index 0) is the most likely to be mentioned
            w = 1 / np.arange(1, n_conc + 1) ** 0.7
            conc = list(rng.choice(n_conc, size=k, replace=False, p=w / w.sum()))
            prod = dict(cat=c, concepts=conc, z=mu[c] + rng.normal(0, 0.9, D_LATENT),
                        colour=str(rng.choice(COLOURS)),
                        codes=[attribute_code(rng), attribute_code(rng)], parent=None)
        prod["id"] = p
        products.append(prod)

    titles, imgs, cat, group = [], [], [], []
    for prod in products:
        n_listings = 1 + rng.choice([0, 1, 2, 3], p=[0.55, 0.25, 0.12, 0.08])
        for _ in range(n_listings):
            # same photo re-uploaded (tiny noise) or a re-shoot (bigger noise)
            noise = 0.05 if rng.random() < 0.5 else 0.3
            titles.append(render_title(prod, rng))
            imgs.append(prod["z"] @ G + noise * rng.normal(0, 1, D_IMG))
            cat.append(prod["cat"])
            group.append(prod["id"])
    cat = np.array(cat)
    flip = rng.random(len(cat)) < 0.03                          # wrong leaf chosen by seller
    cat_noisy = cat.copy()
    cat_noisy[flip] = rng.integers(0, len(LEAVES), flip.sum())
    parents = [prod["parent"] for prod in products]
    return titles, np.array(imgs), cat_noisy, cat, np.array(group), parents


# ---------------------------------------------------------------------------
# Text features
# ---------------------------------------------------------------------------
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokens(title, bigrams=True):
    t = TOKEN_RE.findall(title.lower())
    return t + ([a + "_" + b for a, b in zip(t, t[1:])] if bigrams else [])


class Vectorizer:
    """Count / TF-IDF vectorizer with a fixed vocabulary learned on the training titles."""

    def __init__(self, min_df=2, bigrams=True):
        self.min_df, self.bigrams = min_df, bigrams

    def fit(self, docs):
        df = Counter(t for d in docs for t in set(tokens(d, self.bigrams)))
        terms = sorted(t for t, c in df.items() if c >= self.min_df)
        self.vocab = {t: i for i, t in enumerate(terms)}
        self.idf = np.array([np.log((1 + len(docs)) / (1 + df[t])) + 1 for t in terms])
        return self

    def counts(self, docs):
        X = np.zeros((len(docs), len(self.vocab)))
        for r, d in enumerate(docs):
            for t in tokens(d, self.bigrams):
                j = self.vocab.get(t)
                if j is not None:
                    X[r, j] += 1
        return X

    def tfidf(self, docs):
        X = self.counts(docs) * self.idf
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def l2n(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


class Adam:
    def __init__(self, params, lr=1e-2, b1=0.9, b2=0.999):
        self.p, self.lr, self.b1, self.b2, self.t = params, lr, b1, b2, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads):
        self.t += 1
        for x, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            x -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + 1e-8)


class TwoTowerCLIP:
    """Linear text tower + linear image tower into a shared d-dim unit sphere.
    Loss: symmetric InfoNCE over a batch of B aligned pairs,
        L = 1/2 [ CE(softmax_row(S), I) + CE(softmax_col(S), I) ],  S = T I^T / temp."""

    def __init__(self, d_text, d_img, d=32, temp=0.1, seed=0):
        rng = np.random.default_rng(seed)
        self.Wt = rng.normal(0, 0.1, (d_text, d))
        self.Wi = rng.normal(0, 0.1, (d_img, d))
        self.temp = temp

    def fit(self, Xt, Xi, epochs=40, batch=256, lr=5e-3, seed=0):
        rng = np.random.default_rng(seed)
        opt = Adam([self.Wt, self.Wi], lr=lr)
        self.losses = []
        for _ in range(epochs):
            perm, ep = rng.permutation(len(Xt)), []
            for s in range(0, len(Xt) - batch + 1, batch):
                b = perm[s:s + batch]
                loss, grads = self._loss_grad(Xt[b], Xi[b])
                opt.step(grads)
                ep.append(loss)
            self.losses.append(np.mean(ep))
        return self

    def _loss_grad(self, xt, xi):
        A, Bm = xt @ self.Wt, xi @ self.Wi
        na, nb = np.linalg.norm(A, axis=1, keepdims=True), np.linalg.norm(Bm, axis=1, keepdims=True)
        T, I = A / na, Bm / nb
        S = T @ I.T / self.temp
        Pr = np.exp(S - S.max(1, keepdims=True))
        Pr /= Pr.sum(1, keepdims=True)
        Pc = np.exp(S - S.max(0, keepdims=True))
        Pc /= Pc.sum(0, keepdims=True)
        n = len(S)
        loss = -0.5 * (np.log(np.diag(Pr)).mean() + np.log(np.diag(Pc)).mean())
        dS = 0.5 * ((Pr - np.eye(n)) + (Pc - np.eye(n))) / n
        dT, dI = dS @ I / self.temp, dS.T @ T / self.temp
        dA = (dT - T * np.sum(dT * T, 1, keepdims=True)) / na    # through the L2 normalisation
        dB = (dI - I * np.sum(dI * I, 1, keepdims=True)) / nb
        return loss, [xt.T @ dA, xi.T @ dB]

    def embed_text(self, Xt):
        return l2n(Xt @ self.Wt)

    def embed_image(self, Xi):
        return l2n(Xi @ self.Wi)


class MultinomialNB:
    def fit(self, X, y, C, alpha=0.5):
        self.log_prior = np.log(np.bincount(y, minlength=C) / len(y) + 1e-12)
        cnt = np.stack([X[y == c].sum(0) for c in range(C)]) + alpha
        self.log_lik = np.log(cnt / cnt.sum(1, keepdims=True))
        return self

    def predict(self, X):
        return np.argmax(X @ self.log_lik.T + self.log_prior, 1)


class SoftmaxLR:
    def fit(self, X, y, C, lr=2.0, reg=1e-4, epochs=200):
        self.W, self.b = np.zeros((X.shape[1], C)), np.zeros(C)
        Y = np.eye(C)[y]
        for _ in range(epochs):
            Z = X @ self.W + self.b
            P = np.exp(Z - Z.max(1, keepdims=True))
            P /= P.sum(1, keepdims=True)
            G = (P - Y) / len(y)
            self.W -= lr * (X.T @ G + reg * self.W)
            self.b -= lr * G.sum(0)
        return self

    def predict(self, X):
        return np.argmax(X @ self.W + self.b, 1)


def macro_f1(y, yhat, C):
    f = []
    for c in range(C):
        tp = np.sum((yhat == c) & (y == c))
        p = tp / max(np.sum(yhat == c), 1)
        r = tp / max(np.sum(y == c), 1)
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f))


# ---------------------------------------------------------------------------
# Dedup: MinHash/LSH baseline and IVF ANN index
# ---------------------------------------------------------------------------
STOP = {"for", "with", "new", "latest", "best", "offer", "sale", "of"}
MERSENNE = (1 << 61) - 1


def shingles(title, k=3):
    out = set()
    for t in TOKEN_RE.findall(title.lower()):
        if t not in STOP:
            t = f"^{t}$"
            out.update(t[i:i + k] for i in range(max(1, len(t) - k + 1)))
    return out


def minhash(sets, n_hash, rng):
    """h_i(x) = (a_i x + b_i) mod p over shingle ids; signature = per-hash minimum."""
    universe = {s: i for i, s in enumerate(sorted(set().union(*sets)))}
    ids = np.arange(len(universe), dtype=object)
    a = rng.integers(1, MERSENNE, n_hash, dtype=np.uint64).astype(object)
    b = rng.integers(0, MERSENNE, n_hash, dtype=np.uint64).astype(object)
    H = np.array([(ai * ids + bi) % MERSENNE for ai, bi in zip(a, b)], dtype=np.float64).T
    return np.stack([H[[universe[x] for x in s]].min(0) for s in sets])


def lsh_pairs(sig, bands, rows):
    cand = set()
    for bnd in range(bands):
        buckets = defaultdict(list)
        for i, row in enumerate(sig[:, bnd * rows:(bnd + 1) * rows]):
            buckets[row.tobytes()].append(i)
        for ids in buckets.values():
            cand.update((ids[x], ids[y]) for x in range(len(ids)) for y in range(x + 1, len(ids)))
    return cand


class IVFIndex:
    """Inverted-file ANN index (the FAISS IVF-Flat idea): k-means coarse centroids, each
    vector stored in the list of its nearest centroid; a query scans only nprobe lists."""

    def __init__(self, nlist, seed=0):
        self.nlist, self.rng = nlist, np.random.default_rng(seed)

    def fit(self, E, iters=15):
        C = E[self.rng.choice(len(E), self.nlist, replace=False)]
        for _ in range(iters):                                  # spherical k-means
            lab = np.argmax(E @ C.T, 1)
            C = l2n(np.stack([E[lab == j].mean(0) if np.any(lab == j) else C[j]
                              for j in range(self.nlist)]))
        self.C, self.E = C, E
        lab = np.argmax(E @ C.T, 1)
        self.lists = [np.flatnonzero(lab == j) for j in range(self.nlist)]
        return self

    def search(self, Q, k, nprobe):
        probe = np.argsort(-(Q @ self.C.T), 1)[:, :nprobe]
        out_i, out_s, scanned = [], [], 0
        for q, pl in zip(Q, probe):
            cand = np.concatenate([self.lists[j] for j in pl])
            scanned += len(cand)
            s = self.E[cand] @ q
            top = np.argsort(-s)[:k]
            out_i.append(cand[top])
            out_s.append(s[top])
        return out_i, out_s, scanned / (len(Q) * len(self.E))


def prf(pred, truth):
    tp = len(pred & truth)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(truth) if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    t_start = time.time()
    rng = np.random.default_rng(42)
    titles, IMG, y, y_clean, group, PARENT = make_catalog(3200, rng)
    N, C = len(titles), len(LEAVES)
    # split by PRODUCT, not by listing: duplicates of a test product must not be in train
    prods = rng.permutation(group.max() + 1)
    test_prod = set(prods[: len(prods) // 4].tolist())
    te = np.array([g in test_prod for g in group])
    tr = ~te
    t_tr = [t for t, m in zip(titles, tr) if m]
    t_te = [t for t, m in zip(titles, te) if m]
    print(f"listings={N}  products={group.max() + 1}  train listings={tr.sum()}  test={te.sum()}")
    for i in np.flatnonzero(group == np.flatnonzero(np.bincount(group) >= 3)[0])[:3]:
        print(f"  [{LEAVES[y_clean[i]]}] {titles[i]}")

    # ---------------- Part A: contrastive pretraining ----------------
    print("\n" + "=" * 78 + "\nPART A  CLIP-style contrastive pretraining on (title, image) pairs\n" + "=" * 78)
    uni = Vectorizer(min_df=2, bigrams=False).fit(t_tr)
    Xt_tr, Xt_te = l2n(uni.counts(t_tr)), l2n(uni.counts(t_te))
    mu_i, sd_i = IMG[tr].mean(0), IMG[tr].std(0)
    Xi_tr, Xi_te = (IMG[tr] - mu_i) / sd_i, (IMG[te] - mu_i) / sd_i
    t0 = time.time()
    clip = TwoTowerCLIP(Xt_tr.shape[1], D_IMG, d=32).fit(Xt_tr, Xi_tr)
    print(f"text vocab={Xt_tr.shape[1]}  image dim={D_IMG}  emb dim=32  "
          f"InfoNCE loss {clip.losses[0]:.2f} -> {clip.losses[-1]:.2f}  ({time.time() - t0:.1f}s)")
    Tte, Ite = clip.embed_text(Xt_te), clip.embed_image(Xi_te)
    sub = rng.choice(len(Tte), 500, replace=False)
    r1 = np.mean(np.argmax(Tte[sub] @ Ite[sub].T, 1) == np.arange(500))
    print(f"held-out text->image retrieval recall@1 among 500 = {r1:.3f} (chance 0.002)")
    vocab_inv = {i: w for w, i in uni.vocab.items()}
    W = l2n(clip.Wt)
    for w in ("saree", "dabba", "khilona"):
        if w in uni.vocab:
            sims = W @ W[uni.vocab[w]]
            near = [vocab_inv[j] for j in np.argsort(-sims)[1:4]]
            print(f"  nearest words to '{w}': {', '.join(near)}")

    # ---------------- Part B: categorization ----------------
    print("\n" + "=" * 78 + "\nPART B  categorization (8 leaves under 4 L1 nodes)\n" + "=" * 78)
    ytr, yte = y[tr], y_clean[te]                      # train on noisy labels, test on clean
    vec = Vectorizer(min_df=2).fit(t_tr)
    Ctr, Cte = vec.counts(t_tr), vec.counts(t_te)
    Ftr, Fte = vec.tfidf(t_tr), vec.tfidf(t_te)
    Ztr = np.hstack([clip.embed_text(Xt_tr), clip.embed_image(Xi_tr)])
    Zte = np.hstack([Tte, Ite])
    small = rng.choice(tr.sum(), 300, replace=False)
    rows = [("majority class", "-", np.full(len(yte), np.bincount(ytr).argmax()))]
    # zero-shot: embed each category's surface forms as a text "prompt", match image embeddings
    prompts = [" ".join(f for conc in TAXONOMY[c][1][:2] for f in conc) for c in LEAVES]
    P = clip.embed_text(l2n(uni.counts(prompts)))
    rows.append(("zero-shot image vs prompt", "0", np.argmax(Ite @ P.T, 1)))
    for name, idx in (("300", small), ("all", np.arange(tr.sum()))):
        rows.append(("TF-IDF + naive Bayes", name, MultinomialNB().fit(Ctr[idx], ytr[idx], C).predict(Cte)))
        rows.append(("TF-IDF + softmax LR", name,
                     SoftmaxLR().fit(Ftr[idx], ytr[idx], C, lr=8.0, epochs=300).predict(Fte)))
        rows.append(("CLIP text emb + linear", name,
                     SoftmaxLR().fit(Ztr[idx, :32], ytr[idx], C, lr=5.0).predict(Zte[:, :32])))
        rows.append(("CLIP image emb + linear", name,
                     SoftmaxLR().fit(Ztr[idx, 32:], ytr[idx], C, lr=5.0).predict(Zte[:, 32:])))
        rows.append(("CLIP fused emb + linear", name,
                     SoftmaxLR().fit(Ztr[idx], ytr[idx], C, lr=5.0).predict(Zte)))
    print(f"{'model':<28}{'labels':>7}{'leaf acc':>10}{'leaf macro-F1':>15}{'L1 acc':>8}")
    for name, lab, pred in rows:
        print(f"{name:<28}{lab:>7}{np.mean(pred == yte):>10.3f}{macro_f1(yte, pred, C):>15.3f}"
              f"{np.mean(LEAF_TO_L1[pred] == LEAF_TO_L1[yte]):>8.3f}")

    # ---------------- Part C: near-duplicate detection ----------------
    print("\n" + "=" * 78 + "\nPART C  near-duplicate listings (same product, different listing)\n" + "=" * 78)
    Xt_all = l2n(uni.counts(titles))
    Xi_all = (IMG - mu_i) / sd_i
    E_text, E_img = clip.embed_text(Xt_all), clip.embed_image(Xi_all)
    E_fused = l2n(np.hstack([E_text, E_img]))
    sig = minhash([shingles(t) for t in titles], 128, rng)
    tok_sets = [set(TOKEN_RE.findall(t.lower())) for t in titles]
    colour_of = [next((c for c in COLOURS if c in ts), "") for ts in tok_sets]
    codes_of = [{w for w in ts if any(ch.isdigit() for ch in w)} for ts in tok_sets]
    K, NPROBE = 10, 4

    def pair_features(pairs):
        i, j = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        code_j = [len(codes_of[a] & codes_of[b]) / max(len(codes_of[a] | codes_of[b]), 1)
                  for a, b in pairs]
        return np.column_stack([
            np.sum(E_text[i] * E_text[j], 1), np.sum(E_img[i] * E_img[j], 1),
            np.mean(sig[i] == sig[j], 1), code_j,
            [colour_of[a] == colour_of[b] for a, b in pairs]]).astype(float)

    def run_split(mask):
        ids = np.flatnonzero(mask)
        by_group = defaultdict(list)
        for i in ids:
            by_group[group[i]].append(i)
        truth = {(a, b) for v in by_group.values() for x, a in enumerate(v) for b in v[x + 1:]}
        index = IVFIndex(nlist=48).fit(E_fused[ids])
        nbr, _, frac = index.search(E_fused[ids], K + 1, NPROBE)
        cand = sorted({(min(ids[a], ids[b]), max(ids[a], ids[b]))
                       for a in range(len(ids)) for b in nbr[a] if a != b})
        return ids, truth, cand, frac

    tr_ids, tr_truth, tr_cand, _ = run_split(tr)
    te_ids, te_truth, te_cand, frac = run_split(te)
    n_pairs = len(te_ids) * (len(te_ids) - 1) // 2
    n_var = sum(1 for a, b in te_cand if group[a] != group[b] and
                (PARENT[group[a]] == group[b] or PARENT[group[b]] == group[a] or
                 (PARENT[group[a]] is not None and PARENT[group[a]] == PARENT[group[b]])))
    print(f"evaluated on test products: listings={len(te_ids)}  pairs={n_pairs:,}  "
          f"true duplicate pairs={len(te_truth)}")
    print(f"IVF candidates (fused emb, top-{K}, nprobe={NPROBE}): {len(te_cand):,} pairs, "
          f"candidate recall={prf(set(te_cand), te_truth)[1]:.3f}, colour/size-variant pairs among them={n_var}")

    # unsupervised scores: threshold chosen to maximise F1 on the TRAIN products, then frozen
    def lsh_cand(ids):
        return {(ids[a], ids[b]) for a, b in lsh_pairs(sig[ids], 32, 4)}

    def tuned(score_fn, cand_tr, cand_te, grid):
        s_tr, s_te = score_fn(cand_tr), score_fn(cand_te)
        f1s = [prf({pq for pq, s in zip(cand_tr, s_tr) if s >= g}, tr_truth)[2] for g in grid]
        g = grid[int(np.argmax(f1s))]
        return g, prf({pq for pq, s in zip(cand_te, s_te) if s >= g}, te_truth)

    print(f"\n{'method (threshold tuned on train)':<44}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>7}")
    grid = np.round(np.arange(0.3, 0.99, 0.02), 2)
    lsh_tr, lsh_te = sorted(lsh_cand(tr_ids)), sorted(lsh_cand(te_ids))
    jhat = lambda c: np.mean(sig[[p[0] for p in c]] == sig[[p[1] for p in c]], 1)
    g, (p, r, f) = tuned(jhat, lsh_tr, lsh_te, grid)
    print(f"{'MinHash+LSH 32x4 on title shingles':<44}{g:>6.2f}{p:>10.3f}{r:>8.3f}{f:>7.3f}")
    for name, fn in (("text emb", lambda c: pair_features(c)[:, 0]),
                     ("image emb", lambda c: pair_features(c)[:, 1]),
                     ("fused emb", lambda c: pair_features(c)[:, :2].mean(1))):
        g, (p, r, f) = tuned(fn, tr_cand, te_cand, grid)
        print(f"{f'IVF ANN + {name} cosine':<44}{g:>6.2f}{p:>10.3f}{r:>8.3f}{f:>7.3f}")
    Fc = pair_features(te_cand)
    # learned pair verifier: logistic regression on pair features, trained on TRAIN products
    Ftr_p = pair_features(tr_cand)
    ytr_p = np.array([pq in tr_truth for pq in tr_cand], dtype=float)
    mu_p, sd_p = Ftr_p.mean(0), Ftr_p.std(0) + 1e-9
    Xp = (Ftr_p - mu_p) / sd_p
    w, b = np.zeros(Xp.shape[1]), 0.0
    for _ in range(500):
        pr_ = 1 / (1 + np.exp(-(Xp @ w + b)))
        w -= 0.5 * Xp.T @ (pr_ - ytr_p) / len(ytr_p)
        b -= 0.5 * np.mean(pr_ - ytr_p)
    score = 1 / (1 + np.exp(-(((Fc - mu_p) / sd_p) @ w + b)))
    dup = {pq for pq, s in zip(te_cand, score) if s >= 0.5}
    p, r, f = prf(dup, te_truth)
    print(f"{'IVF ANN + learned pair verifier (LR)':<44}{0.5:>6.2f}{p:>10.3f}{r:>8.3f}{f:>7.3f}")
    print("verifier weights (standardised): " + ", ".join(
        f"{n}={v:+.2f}" for n, v in zip(["cos_text", "cos_img", "minhash_J", "code_overlap",
                                         "same_colour"], w)))

    # ANN quality: recall@10 of IVF vs exact brute-force kNN on the fused embedding
    Ete = E_fused[te_ids]
    exact = np.argsort(-(Ete @ Ete.T), 1)[:, :K]
    index = IVFIndex(nlist=48).fit(Ete)
    print("\nIVF recall@10 vs exact kNN (fused, nlist=48):")
    for npb in (1, 4, 16):
        found, _, frac = index.search(Ete, K, npb)
        rec = np.mean([len(set(a) & set(b)) / K for a, b in zip(found, exact)])
        print(f"  nprobe={npb:<3} recall@10={rec:.3f}  vectors scanned per query={frac:.1%}")
    print(f"\ntotal runtime {time.time() - t_start:.1f}s")
