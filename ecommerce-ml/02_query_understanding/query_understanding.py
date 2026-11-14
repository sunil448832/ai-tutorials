"""Query understanding for Hinglish e-commerce search, in NumPy.

Three parts, each a classical baseline vs a simplified version of what production runs now:

  1. Spell correction + transliteration normalisation ("kurtee", "chapal", "jhumkaa")
       baseline : noisy channel, uniform-cost Damerau-Levenshtein + unigram prior (Norvig-style)
       modern   : char-n-gram encoder trained contrastively on reformulation pairs
                  (typed -> re-typed query), nearest-neighbour candidates, then a learned
                  candidate ranker (embedding cosine + edit distance + prior)
  2. Query -> category classification
       baseline : multinomial naive Bayes on word tokens
       modern   : fastText-style classifier (word + hashed char n-gram embeddings, softmax),
                  the shallow stand-in for a fine-tuned multilingual encoder (MuRIL / XLM-R)
  3. Autocomplete
       baseline : prefix trie, most-popular-completion (MPC) by all-time count
       modern   : trie + fuzzy (edit-distance-1) prefix candidates, re-ranked by a learned
                  model using recency/trend and the user's category affinity

NumPy + standard library only. Runs in well under a minute.
"""
import time
import zlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

SEED = 11

# --------------------------------------------------------------------------- vocabulary
# category -> product words users type (Hinglish and English mixed)
CAT_WORDS = {
    "kurti":       ["kurti", "kurta", "anarkali", "kurtis"],
    "saree":       ["saree", "sari", "banarasi", "kanjeevaram", "chiffon"],
    "lehenga":     ["lehenga", "choli", "ghagra", "dupatta"],
    "jewellery":   ["jhumka", "jhumki", "mangalsutra", "payal", "kangan", "bangles", "nath"],
    "footwear":    ["chappal", "juttis", "mojari", "sandal", "sneakers", "joote", "slipper"],
    "menswear":    ["shirt", "tshirt", "jeans", "pajama", "lungi", "dhoti", "kurta"],
    "kids":        ["frock", "baba", "suit", "nappy", "diaper", "romper"],
    "electronics": ["earphones", "earbuds", "charger", "powerbank", "smartwatch", "speaker"],
    "mobile_acc":  ["cover", "backcover", "tempered", "glass", "case", "holder"],
    "home":        ["bedsheet", "chadar", "pillow", "curtain", "parda", "doormat", "takiya"],
    "kitchen":     ["cooker", "kadai", "tawa", "bartan", "lunchbox", "bottle", "steel"],
    "beauty":      ["lipstick", "kajal", "bindi", "sindoor", "mehndi", "facewash", "cream"],
}
SHARED = ["lal", "red", "kala", "black", "neela", "blue", "hara", "green", "peela", "pink",
          "safed", "white", "ladies", "gents", "bacchon", "ke", "liye", "wala", "sasta",
          "combo", "cotton", "silk", "set", "new", "design", "latest", "party", "wear", "daily"]
CATS = list(CAT_WORDS)
VOCAB = sorted({w for ws in CAT_WORDS.values() for w in ws} | set(SHARED))

# Hinglish transliteration / typing variation rules: (from, to)
PHONETIC = [("ee", "i"), ("i", "ee"), ("oo", "u"), ("u", "oo"), ("aa", "a"), ("a", "aa"),
            ("ph", "f"), ("f", "ph"), ("v", "w"), ("w", "v"), ("z", "j"), ("j", "z"),
            ("sh", "s"), ("s", "sh"), ("kh", "k"), ("ch", "chh"), ("e", "a"), ("y", "i"),
            ("ck", "k"), ("q", "k"), ("x", "ks"), ("tt", "t"), ("pp", "p"), ("ll", "l"),
            ("t", "tt"), ("p", "pp"), ("l", "ll"), ("d", "dd"), ("n", "nn"), ("an", "un")]
KEYBOARD = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
            ["wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "o", "qsz", "awdx",
             "sefc", "drgv", "fthb", "gyjn", "hukm", "jil", "kp", "asx", "zsdc", "xdfv", "cfgb",
             "vghn", "bhjm", "njk"])}


def corrupt(word, rng, p_phon=0.75):
    """Generate a realistic Hinglish variant: mostly phonetic respellings, some keyboard slips,
    vowel drops and transpositions. Users rarely produce a uniform random edit."""
    w = word
    for _ in range(1 + (rng.random() < 0.35)):
        r = rng.random()
        if r < p_phon:
            rules = [(a, b) for a, b in PHONETIC if a in w[1:] or (a in w and len(a) > 1)]
            if rules:
                a, b = rules[rng.integers(len(rules))]
                pos = [i for i in range(1, len(w)) if w.startswith(a, i)] or [w.index(a)]
                i = pos[rng.integers(len(pos))]
                w = w[:i] + b + w[i + len(a):]
                continue
        i = int(rng.integers(1, max(len(w), 2)))
        if r < 0.85 and len(w) > 3:                   # drop a vowel ("chppl" style)
            vows = [j for j in range(1, len(w)) if w[j] in "aeiou"]
            if vows:
                j = vows[rng.integers(len(vows))]
                w = w[:j] + w[j + 1:]
                continue
        if r < 0.93 and i < len(w) and w[i] in KEYBOARD:   # fat-finger substitution
            nb = KEYBOARD[w[i]]
            w = w[:i] + nb[rng.integers(len(nb))] + w[i + 1:]
        elif i < len(w) - 1:                          # transposition
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
    return w


@lru_cache(maxsize=None)
def damerau(a, b):
    """Optimal-string-alignment Damerau-Levenshtein distance, O(|a||b|)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


# --------------------------------------------------------------------------- shared encoder
@lru_cache(maxsize=None)
def word_ngram_ids(w, buckets, n_min=2, n_max=4):
    """fastText-style features for one word: a word id plus hashed char n-grams of '<word>'.
    crc32 rather than hash() so ids are stable across runs."""
    s = f"<{w}>"
    ids = [zlib.crc32(("w:" + w).encode()) % buckets]
    for n in range(n_min, n_max + 1):
        ids += [zlib.crc32(s[i:i + n].encode()) % buckets for i in range(len(s) - n + 1)]
    return ids


def ngram_ids(text, buckets):
    return [i for w in text.split() for i in word_ngram_ids(w, buckets)]


def pack(texts, buckets):
    """Ragged feature ids -> flat arrays for mean pooling with np.add.reduceat."""
    feats = [ngram_ids(t, buckets) for t in texts]
    lens = np.array([len(f) for f in feats])
    return np.concatenate(feats), np.r_[0, np.cumsum(lens)[:-1]], lens


class NgramEncoder:
    """e(text) = mean of embeddings of its word + char n-gram features. Sparse Adagrad updates.
    With a softmax head it is fastText; with an in-batch contrastive loss it is a tiny
    bi-encoder for typo / transliteration variants."""

    def __init__(self, dim=48, buckets=2 ** 15, seed=SEED):
        r = np.random.default_rng(seed)
        self.E = r.normal(0, 0.1, (buckets, dim))
        self.G2 = np.full(buckets, 1e-6)              # Adagrad accumulator per row
        self.buckets = buckets

    def forward(self, texts):
        ids, starts, lens = pack(texts, self.buckets)
        v = np.add.reduceat(self.E[ids], starts, axis=0) / lens[:, None]
        return v, (ids, lens)

    def backward(self, dv, cache, lr):
        ids, lens = cache
        rows = np.repeat(dv / lens[:, None], lens, axis=0)
        uniq, inv = np.unique(ids, return_inverse=True)
        g = np.zeros((len(uniq), dv.shape[1]))
        order = np.argsort(inv, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(inv))[:-1]]
        g[:] = np.add.reduceat(rows[order], bounds, axis=0)
        self.G2[uniq] += (g ** 2).mean(1)
        self.E[uniq] -= lr * g / np.sqrt(self.G2[uniq])[:, None]


def l2n(v):
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return v / n, n


# --------------------------------------------------------------------------- part 1: spelling
def part1_spelling(rng, word_pop):
    print("=" * 78 + "\nPART 1  spell correction / transliteration normalisation (single words)\n" + "=" * 78)
    vocab, prior = list(word_pop), np.array(list(word_pop.values()), float)
    log_prior = np.log(prior / prior.sum())
    vset = set(vocab)
    p = prior / prior.sum()

    def sample_pairs(n):
        pairs = []
        while len(pairs) < n:
            c = vocab[rng.choice(len(vocab), p=p)]
            if rng.random() < 0.25:                   # already-correct input must be left alone
                pairs.append((c, c))
                continue
            v = corrupt(c, rng)
            if v != c and v not in vset:
                pairs.append((v, c))
        return pairs

    train = sample_pairs(20000)
    seen = {v for v, c in train if v != c}
    # test only on misspellings never seen in training: a lookup table would solve seen ones
    test = [(v, c) for v, c in sample_pairs(12000) if v == c or v not in seen][:2000]
    print(f"reformulation pairs: {len(train)} train ({len(seen)} distinct misspellings), "
          f"{len(test)} test ({sum(v != c for v, c in test)} misspelt, all unseen in train)")

    # ---- baseline: noisy channel  argmax_c  log P(c) - lambda * DL(w, c),  DL <= 2
    def noisy_channel(w, lam=3.0):
        if w in vset:
            return w
        best, best_s = w, -np.inf
        for i, c in enumerate(vocab):
            if abs(len(c) - len(w)) > 2:
                continue
            d = damerau(w, c)
            if d <= 2 and log_prior[i] - lam * d > best_s:
                best, best_s = c, log_prior[i] - lam * d
        return best

    # ---- modern-lite: contrastive char-n-gram bi-encoder trained on reformulation pairs
    enc = NgramEncoder()
    tau, B = 0.1, 256
    pairs = [(v, c) for v, c in train if v != c]
    for step in range(700):
        b = rng.integers(len(pairs), size=B)
        qv, qc = enc.forward([pairs[i][0] for i in b])
        tv, tc = enc.forward([pairs[i][1] for i in b])
        u, nu = l2n(qv)
        t, nt = l2n(tv)
        tgt = np.array([pairs[i][1] for i in b])
        S = u @ t.T / tau
        S[(tgt[:, None] == tgt[None, :]) & ~np.eye(B, dtype=bool)] = -1e9   # same word twice
        S -= S.max(1, keepdims=True)
        A = np.exp(S)
        A /= A.sum(1, keepdims=True)
        dS = (A - np.eye(B)) / B / tau
        du, dt = dS @ t, dS.T @ u
        enc.backward((du - u * (u * du).sum(1, keepdims=True)) / nu, qc, lr=0.5)
        enc.backward((dt - t * (t * dt).sum(1, keepdims=True)) / nt, tc, lr=0.5)
        if step in (0, 699):
            print(f"  contrastive step {step:3d}  loss {-np.mean(np.log(np.diag(A) + 1e-12)):.3f}")
    V, _ = l2n(enc.forward(vocab)[0])

    def candidates(w, k=8):
        u, _ = l2n(enc.forward([w])[0])
        cos = V @ u[0]
        top = np.argsort(-cos)[:k]
        return top, cos

    def cand_features(w, top, cos):
        return np.array([[cos[i], damerau(w, vocab[i]), log_prior[i], abs(len(vocab[i]) - len(w)),
                          float(vocab[i][0] == w[0]), float(vocab[i] == w)] for i in top])

    # learned candidate ranker: softmax over the k candidates, linear scorer, plain GD
    feats, golds = [], []
    for v, c in train[:4000]:
        top, cos = candidates(v)
        if vocab.index(c) in top:
            feats.append(cand_features(v, top, cos))
            golds.append(int(np.nonzero(top == vocab.index(c))[0][0]))
    F = np.stack(feats)
    mu, sd = F.reshape(-1, F.shape[2]).mean(0), F.reshape(-1, F.shape[2]).std(0) + 1e-9
    F = (F - mu) / sd
    w_r = np.zeros(F.shape[2])
    for _ in range(300):
        s = F @ w_r
        s -= s.max(1, keepdims=True)
        A = np.exp(s)
        A /= A.sum(1, keepdims=True)
        A[np.arange(len(golds)), golds] -= 1
        w_r -= 0.5 * np.einsum("nk,nkf->f", A, F) / len(golds)

    def embed_nn(w):
        top, cos = candidates(w, 1)
        return vocab[top[0]]

    def embed_rank(w):
        top, cos = candidates(w)
        s = ((cand_features(w, top, cos) - mu) / sd) @ w_r
        return vocab[top[np.argmax(s)]]

    print(f"\n{'method':<46}{'fix rate':>9}{'keep valid':>11}{'overall':>9}")
    for name, fn in [("no correction", lambda w: w),
                     ("noisy channel (uniform DL<=2 + prior)", noisy_channel),
                     ("char-n-gram bi-encoder, nearest neighbour", embed_nn),
                     ("bi-encoder candidates + learned ranker", embed_rank)]:
        out = [(fn(v), c, v == c) for v, c in test]
        fix = np.mean([o == c for o, c, valid in out if not valid])
        keep = np.mean([o == c for o, c, valid in out if valid])
        print(f"{name:<46}{fix:>9.3f}{keep:>11.3f}{np.mean([o == c for o, c, _ in out]):>9.3f}")
    print("learned ranker weights [cos, edit_dist, log_prior, len_diff, first_char, identity]:")
    print("  " + " ".join(f"{x:+.2f}" for x in w_r))
    examples = ["kurtee", "chapal", "jhumkaa", "lehnga", "mangalsootra", "bedshet", "earfones", "duppata"]
    print("examples: " + ", ".join(f"{e}->{embed_rank(e)}" for e in examples))
    return embed_rank


# --------------------------------------------------------------------------- part 2: classifier
def inflect(w):
    """Hindi-style plural / oblique forms typed in Latin script: kurti->kurtiyan, jhumka->jhumke."""
    if w.endswith("i"):
        return w + "yan"
    if w.endswith("a"):
        return w[:-1] + "e"
    if w.endswith("e") or w.endswith("s"):
        return w + "on"
    return w + "en"


def make_query(rng, cat, noisy=0.0, inflected=False):
    words = CAT_WORDS[cat]
    toks = [words[rng.integers(len(words))]]
    if inflected:
        toks = [inflect(toks[0])]
    if rng.random() < 0.5:
        toks.insert(0, SHARED[rng.integers(12)])      # a colour
    for _ in range(rng.integers(0, 3)):
        toks.append(SHARED[12 + rng.integers(len(SHARED) - 12)])
    if rng.random() < 0.15:                           # a second product word from the same cat
        toks.append(words[rng.integers(len(words))])
    return " ".join(corrupt(t, rng) if rng.random() < noisy else t for t in toks)


class MultinomialNB:
    def fit(self, docs, y, n_classes, alpha=1.0):
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d.split()}))}
        C = np.zeros((n_classes, len(self.vocab)))
        for d, c in zip(docs, y):
            for w in d.split():
                C[c, self.vocab[w]] += 1
        self.log_prior = np.log(np.bincount(y, minlength=n_classes) / len(y))
        self.log_lik = np.log((C + alpha) / (C.sum(1, keepdims=True) + alpha * len(self.vocab)))
        return self

    def predict_proba(self, docs):
        S = np.tile(self.log_prior, (len(docs), 1))
        for i, d in enumerate(docs):
            for w in d.split():
                if w in self.vocab:                   # OOV words are silently ignored
                    S[i] += self.log_lik[:, self.vocab[w]]
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        return P / P.sum(1, keepdims=True)


class FastTextClassifier:
    def __init__(self, n_classes, dim=48, seed=SEED):
        self.enc = NgramEncoder(dim, seed=seed)
        self.W = np.zeros((dim, n_classes))
        self.b = np.zeros(n_classes)

    def fit(self, docs, y, rng, epochs=10, B=128, lr=0.3):
        n = len(docs)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, B):
                idx = perm[s:s + B]
                v, cache = self.enc.forward([docs[i] for i in idx])
                Z = v @ self.W + self.b
                Z -= Z.max(1, keepdims=True)
                P = np.exp(Z)
                P /= P.sum(1, keepdims=True)
                P[np.arange(len(idx)), y[idx]] -= 1
                G = P / len(idx)
                dv = G @ self.W.T
                self.W -= lr * v.T @ G
                self.b -= lr * G.sum(0)
                self.enc.backward(dv, cache, lr)
        return self

    def predict_proba(self, docs):
        Z = self.enc.forward(docs)[0] @ self.W + self.b
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        return P / P.sum(1, keepdims=True)


def ece(P, y, bins=10):
    conf, pred = P.max(1), P.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def macro_f1(pred, y, k):
    f = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c))
        p, r = tp / max(np.sum(pred == c), 1), tp / max(np.sum(y == c), 1)
        f.append(2 * p * r / max(p + r, 1e-9))
    return np.mean(f)


def part2_classifier(rng, speller):
    print("\n" + "=" * 78 + "\nPART 2  query -> category classification (12 categories)\n" + "=" * 78)
    cat_p = rng.dirichlet(np.ones(len(CATS)) * 2)     # head categories get more traffic
    def data(n, noisy, inflected=False):
        y = rng.choice(len(CATS), size=n, p=cat_p)
        return [make_query(rng, CATS[c], noisy, inflected) for c in y], y
    Xtr, ytr = data(12000, noisy=0.1)                 # logs: query -> category of clicked item
    tests = {"clean": data(2000, 0.0), "noisy (40% of words misspelt)": data(2000, 0.4),
             "unseen inflections (kurtiyan)": data(2000, 0.0, inflected=True)}
    print(f"train {len(Xtr)} queries (labels = category of the clicked product); e.g. "
          + "; ".join(f"'{q}'" for q in Xtr[:3]))
    nb = MultinomialNB().fit(Xtr, ytr, len(CATS))
    t0 = time.time()
    ft = FastTextClassifier(len(CATS)).fit(Xtr, ytr, rng=rng)
    print(f"fastText-style classifier trained in {time.time() - t0:.1f}s")
    norm = lambda docs: [" ".join(speller(w) for w in d.split()) for d in docs]
    print(f"\n{'model':<40}{'test set':<31}{'acc':>6}{'top3':>6}{'mF1':>6}{'ECE':>7}")
    for tname, (Xte, yte) in tests.items():
        for mname, P in [("naive Bayes (words)", nb.predict_proba(Xte)),
                         ("bi-encoder speller -> naive Bayes", nb.predict_proba(norm(Xte))),
                         ("fastText-style (words + char n-grams)", ft.predict_proba(Xte))]:
            acc = (P.argmax(1) == yte).mean()
            top3 = np.mean([yte[i] in np.argsort(-P[i])[:3] for i in range(len(yte))])
            print(f"{mname:<40}{tname:<31}{acc:>6.3f}{top3:>6.3f}"
                  f"{macro_f1(P.argmax(1), yte, len(CATS)):>6.3f}{ece(P, yte):>7.3f}")
    P = ft.predict_proba(tests["noisy (40% of words misspelt)"][0])
    yte = tests["noisy (40% of words misspelt)"][1]
    for th in (0.5, 0.8):
        m = P.max(1) >= th
        print(f"fastText, noisy set, act only if confidence >= {th}: coverage {m.mean():.1%}, "
              f"accuracy on covered {(P.argmax(1)[m] == yte[m]).mean():.3f}")


# --------------------------------------------------------------------------- part 3: autocomplete
class Trie:
    """Prefix trie; every node caches its top-K completions by a fixed score (MPC), so a lookup
    is O(len(prefix)) and needs no subtree scan at serving time."""

    def __init__(self, counts, K=30):
        self.root = {}
        for q in counts:
            node = self.root
            for ch in q:
                node = node.setdefault(ch, {})
            node["$"] = q
        self.K = K
        self._cache(self.root, counts)

    def _cache(self, node, counts):
        best = [(counts[node["$"]], node["$"])] if "$" in node else []
        for ch, child in node.items():
            if ch not in ("$", "#"):
                best += self._cache(child, counts)
        best = sorted(best, reverse=True)[:self.K]
        node["#"] = best
        return best

    def exact(self, prefix):
        node = self.root
        for ch in prefix:
            if ch not in node:
                return []
            node = node[ch]
        return [q for _, q in node["#"]]

    def fuzzy(self, prefix, max_d=1):
        """All completions under trie nodes whose path is within max_d edits of the prefix
        (Levenshtein DP row carried down the trie, pruned when the row minimum > max_d)."""
        out = {}
        first = list(range(len(prefix) + 1))

        def walk(node, ch, prev):
            row = [prev[0] + 1]
            for i in range(1, len(prefix) + 1):
                row.append(min(row[i - 1] + 1, prev[i] + 1, prev[i - 1] + (prefix[i - 1] != ch)))
            if row[-1] <= max_d:
                for _, q in node["#"]:
                    out[q] = min(out.get(q, 9), row[-1])
            if min(row) <= max_d:
                for c, child in node.items():
                    if c not in ("$", "#"):
                        walk(child, c, row)
        for c, child in self.root.items():
            if c not in ("$", "#"):
                walk(child, c, first)
        return out


def part3_autocomplete(rng):
    print("\n" + "=" * 78 + "\nPART 3  autocomplete: MPC trie vs fuzzy candidates + learned re-ranker\n" + "=" * 78)
    # query universe with a Zipf popularity, a category each, and 8% "trending" (festival / sale)
    qset = {}
    while len(qset) < 1500:
        c = int(rng.integers(len(CATS)))
        toks = [CAT_WORDS[CATS[c]][rng.integers(len(CAT_WORDS[CATS[c]]))]]
        if rng.random() < 0.6:
            toks.insert(0, SHARED[rng.integers(12)])
        if rng.random() < 0.5:
            toks.append(SHARED[12 + rng.integers(len(SHARED) - 12)])
        qset.setdefault(" ".join(toks), c)
    queries = list(qset)
    qcat = np.array([qset[q] for q in queries])
    base = 1.0 / np.arange(1, len(queries) + 1) ** 0.9 * 400
    base = base[rng.permutation(len(queries))]
    trend = rng.random(len(queries)) < 0.08
    days = 60
    daily = np.tile(base, (days, 1))
    daily[-10:, trend] *= np.linspace(3, 12, 10)[:, None]   # ramps up in the last 10 days
    daily[:-10, trend] *= 0.3
    counts = rng.poisson(daily)                       # (days, queries) logged searches
    hist = counts[:days - 1]                          # everything before "today"
    all_time = hist.sum(0) + 1
    last7 = hist[-7:].sum(0) + 1
    qid = {q: i for i, q in enumerate(queries)}

    users = 3000
    aff = rng.dirichlet(np.ones(len(CATS)) * 0.3, size=users)   # peaky category taste
    user_hist = np.array([rng.multinomial(20, a) for a in aff])  # past searches per category
    today = counts[-1].astype(float) + 1

    def sessions(n):
        out = []
        for _ in range(n):
            u = int(rng.integers(users))
            w = today * (0.3 + 3 * aff[u][qcat])
            q = queries[rng.choice(len(queries), p=w / w.sum())]
            L = int(rng.integers(1, min(7, len(q)) + 1))
            prefix = q[:L]
            typo = L >= 3 and rng.random() < 0.2
            if typo:
                prefix = corrupt(prefix, rng)[:L + 1]
            out.append((u, q, prefix, typo))
        return out

    trie_mpc = Trie({q: int(all_time[i]) for i, q in enumerate(queries)})

    def cand_feats(u, prefix):
        exact = trie_mpc.exact(prefix)
        cands = {q: 0 for q in exact}
        if len(prefix) >= 3 and len(exact) < 30:
            for q, d in trie_mpc.fuzzy(prefix).items():
                cands.setdefault(q, d)
        qs = list(cands)
        if not qs:
            return [], None
        ii = np.array([qid[q] for q in qs])
        uh = (user_hist[u] + 0.5) / (user_hist[u].sum() + 6)
        F = np.c_[np.log(all_time[ii]), np.log(last7[ii]), np.log(last7[ii] * 8 / all_time[ii]),
                  np.log(uh[qcat[ii]]), np.array([cands[q] for q in qs], float),
                  np.array([len(q) for q in qs], float)]
        return qs, F

    # train a linear softmax re-ranker on yesterday-like sessions
    train_s, test_s = sessions(6000), sessions(4000)
    Fs, golds = [], []
    for u, q, prefix, _ in train_s:
        qs, F = cand_feats(u, prefix)
        if q in qs:
            Fs.append(F)
            golds.append(qs.index(q))
    allF = np.vstack(Fs)
    mu, sd = allF.mean(0), allF.std(0) + 1e-9
    kmax = max(len(F) for F in Fs)                    # pad to (sessions, kmax, features)
    Fp = np.zeros((len(Fs), kmax, allF.shape[1]))
    mask = np.zeros((len(Fs), kmax), bool)
    for i, F in enumerate(Fs):
        Fp[i, :len(F)], mask[i, :len(F)] = (F - mu) / sd, True
    golds = np.array(golds)
    w = np.zeros(allF.shape[1])
    for _ in range(300):                              # listwise softmax loss, full-batch GD
        s = np.where(mask, Fp @ w, -np.inf)
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(len(golds)), golds] -= 1
        w -= 0.5 * np.einsum("nk,nkf->f", p, Fp) / len(golds)

    def mpc(u, prefix):
        return trie_mpc.exact(prefix)[:5]

    def mpc_recent(u, prefix):
        c = trie_mpc.exact(prefix)
        return sorted(c, key=lambda q: -last7[qid[q]])[:5]

    def learned(u, prefix):
        qs, F = cand_feats(u, prefix)
        if not qs:
            return []
        s = ((F - mu) / sd) @ w
        return [qs[i] for i in np.argsort(-s)[:5]]

    def evaluate(fn):
        rr = defaultdict(list)
        for u, q, prefix, typo in test_s:
            sug = fn(u, prefix)
            r = 1.0 / (sug.index(q) + 1) if q in sug else 0.0
            rr["all"].append(r)
            rr["typo prefix" if typo else "clean prefix"].append(r)
            if trend[qid[q]]:
                rr["trending query"].append(r)
            rr["prefix len<=2" if len(prefix) <= 2 else "prefix len>=3"].append(r)
        return rr
    print(f"{len(queries)} distinct queries, {hist.sum():,} logged searches over {days - 1} days, "
          f"{trend.sum()} trending; {len(test_s)} test sessions (20% of prefixes >=3 chars have a typo)")
    cols = ["all", "clean prefix", "typo prefix", "trending query", "prefix len<=2", "prefix len>=3"]
    print(f"\nMRR@5 {'':<32}" + "".join(f"{c:>15}" for c in cols))
    for name, fn in [("MPC trie (all-time counts)", mpc), ("MPC trie (last-7-day counts)", mpc_recent),
                     ("fuzzy trie + learned re-ranker", learned)]:
        rr = evaluate(fn)
        print(f"{name:<38}" + "".join(f"{np.mean(rr[c]):>15.3f}" for c in cols))
    print("re-ranker weights [log_all_time, log_last7, log_trend, log_user_cat_affinity, edit_dist, length]:")
    print("  " + " ".join(f"{x:+.2f}" for x in w))
    t0 = time.perf_counter()
    for _ in range(1000):
        trie_mpc.exact("lal ")
    print(f"exact trie lookup with cached top-K: {(time.perf_counter() - t0) * 1e3:.1f} us per call")


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    # word popularity in the search log (Zipf-like): drives the spelling prior
    pops = 1.0 / np.arange(1, len(VOCAB) + 1) ** 0.8
    word_pop = dict(zip(VOCAB, rng.permutation(pops) * 1e5))
    speller = part1_spelling(rng, word_pop)
    part2_classifier(rng, speller)
    part3_autocomplete(rng)
    print(f"\ntotal runtime {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
