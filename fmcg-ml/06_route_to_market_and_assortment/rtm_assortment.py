"""Route-to-market and assortment for general trade (NumPy, pandas, SciPy only).

Part 1  Outlet segmentation. 3,000 kirana-type outlets drawn from 5 true outlet types
        (urban grocery, paan / convenience, rural kirana, chemist-cosmetics, wholesaler).
          baseline: A / B / C value tiers (terciles of monthly purchase value)
          k-means++ from scratch on standardised outlet features, k chosen by elbow
          and silhouette. Agreement with the true types by adjusted Rand index (ARI).
Part 2  Must-sell / next-best-SKU recommendations. The same outlets order 60 SKUs
        monthly from a known propensity model (segment taste + local taste factors).
        Fit on 6 months of orders, recommend 5 SKUs the outlet has never ordered, score
        on the next 3 months (did the outlet order a recommended new line?).
          top sellers for everyone   (the baseline)
          segment must-sell list     (top sellers within the k-means segment)
          similar-outlet CF          (user-kNN, cosine on log order counts)
          item-item CF               (cosine between SKU columns)
          oracle                     (true propensities: the ceiling)
Part 3  Distribution whitespace. A territory of 4,000 outlets in 12 towns, about 57%
        already served. Learn potential from served outlets (OLS on census-type features),
        predict it for unserved ones, subtract cost to serve, add the best 300.
          nearest unserved outlets / biggest shops   (the baselines)
          model: predicted contribution - cost to serve
Part 4  Beat planning. 210 outlets for one salesman, 6 beats (Mon-Sat) of 35.
          legacy beats (DMS code order) + nearest-neighbour route   (the baseline)
          plain k-means beats + NN + 2-opt (short but unbalanced days)
          sweep (angle) beats + NN + 2-opt
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

pd.set_option("display.width", 120)
SEG_NAMES = ["urban grocery", "paan/convenience", "rural kirana", "chemist/cosmetics", "wholesaler"]
SEG_SHARE = np.array([0.30, 0.25, 0.28, 0.10, 0.07])
FEATS = ["log_value", "n_lines", "sachet_share", "pc_share", "food_share", "orders_pm", "log_km_town"]


# ===================================================================== Part 1 data and k-means
def make_outlets(n=3000, seed=11):
    """Outlet features from 5 true types. Means per type (illustrative):
    log monthly purchase value (Rs), active SKU lines, sachet share of value,
    personal-care share, foods share, orders per month, km to the nearest town."""
    rng = np.random.default_rng(seed)
    seg = rng.choice(5, n, p=SEG_SHARE)
    mu = np.array([
            # log_val lines sachet  pc    food  orders km
        [10.3, 32, 0.25, 0.30, 0.45, 5.5, 1.5],    # urban grocery
        [8.7, 12, 0.65, 0.35, 0.35, 8.0, 1.0],     # paan / convenience
        [9.2, 16, 0.55, 0.30, 0.45, 2.8, 14.0],    # rural kirana
        [9.8, 22, 0.25, 0.70, 0.10, 4.0, 2.5],     # chemist / cosmetics
        [11.6, 26, 0.35, 0.30, 0.40, 2.2, 4.0],    # wholesaler
    ])
    sd = np.array([0.35, 5.0, 0.10, 0.08, 0.08, 1.4, 1.5])
    X = mu[seg] + rng.normal(0, 1, (n, 7)) * sd
    X[:, 1] = np.maximum(X[:, 1].round(), 3)
    X[:, 2:5] = np.clip(X[:, 2:5], 0.02, 0.95)
    X[:, 5] = np.maximum(X[:, 5], 0.5)
    X[:, 6] = np.log1p(np.abs(X[:, 6]))              # log km: a village 15 vs 20 km out is the same type
    return pd.DataFrame(X, columns=FEATS), seg


def kmeans(X, k, seed=0, n_init=10, iters=100):
    """Lloyd's algorithm with k-means++ seeding; best of n_init runs by inertia."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = X[rng.integers(len(X))][None]
        for _ in range(1, k):                               # k-means++: sample far points
            d2 = cdist(X, C, "sqeuclidean").min(1)
            C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
        for _ in range(iters):
            lab = cdist(X, C, "sqeuclidean").argmin(1)
            newC = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = cdist(X, C, "sqeuclidean").min(1).sum()
        if best is None or inertia < best[2]:
            best = (lab, C, inertia)
    return best


def silhouette(X, lab, m=1500, seed=0):
    """Mean silhouette on a random subsample (the full O(n^2) matrix is not needed)."""
    idx = np.random.default_rng(seed).choice(len(X), min(m, len(X)), replace=False)
    D, lb = cdist(X[idx], X[idx]), lab[idx]
    s = []
    for i in range(len(idx)):
        own = lb == lb[i]
        if own.sum() < 2:
            s.append(0.0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, lb == c].mean() for c in np.unique(lb) if c != lb[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def ari(a, b):
    """Adjusted Rand index from the contingency table (1 = identical, 0 = chance)."""
    ct = pd.crosstab(a, b).to_numpy()
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    s_ij, s_a, s_b, n = comb(ct).sum(), comb(ct.sum(1)).sum(), comb(ct.sum(0)).sum(), comb(ct.sum())
    exp = s_a * s_b / n
    return (s_ij - exp) / ((s_a + s_b) / 2 - exp)


def part1():
    df, seg = make_outlets()
    print(f"Part 1: outlet segmentation, {len(df)} outlets, 5 true outlet types "
          + ", ".join(f"{SEG_NAMES[s]} {np.mean(seg == s):.0%}" for s in range(5)))
    Z = ((df - df.mean()) / df.std()).to_numpy()
    print(f"  {'k':>4}{'inertia':>10}{'silhouette':>12}{'ARI vs truth':>14}")
    fits = {}
    for k in range(2, 9):
        lab, C, inertia = kmeans(Z, k)
        fits[k] = lab
        print(f"  {k:>4}{inertia:>10.0f}{silhouette(Z, lab):>12.3f}{ari(seg, lab):>14.3f}")
    ct4 = pd.crosstab(fits[4], seg, normalize="columns")
    merged = [" + ".join(SEG_NAMES[s] for s in np.where(ct4.loc[c] > 0.5)[0]) for c in ct4.index]
    print("  k=4 clusters (true types with >50% of their outlets in it): " + " | ".join(merged))
    lab = fits[5]
    abc = pd.qcut(df["log_value"], 3, labels=False).to_numpy()
    print(f"  baseline A/B/C value tiers: ARI {ari(seg, abc):.3f}   |   k-means k=5: ARI {ari(seg, lab):.3f}")
    prof = df.assign(cluster=lab).groupby("cluster").mean()
    prof.insert(0, "share", pd.Series(lab).value_counts(normalize=True).sort_index())
    prof["value_Rs_k"] = np.exp(prof.pop("log_value")) / 1e3
    prof["majority true type"] = [SEG_NAMES[np.bincount(seg[lab == c]).argmax()] for c in prof.index]
    print("  k=5 cluster profiles (means; value = monthly purchase, Rs thousand):")
    print("  " + prof.round(2).to_string().replace("\n", "\n  "))
    return df, seg, lab


# ===================================================================== Part 2 recommendations
N_SKU, HIST, FUT = 60, 6, 3


def make_orders(seg, df, seed=5):
    """Monthly order indicator for every outlet x SKU x month from a known propensity:
    logit p = a_outlet + b_sku + taste[segment, category x pack] + u_outlet . v_sku.
    u . v is local taste (region, community, nearby competition) that the segment misses."""
    rng = np.random.default_rng(seed)
    n = len(seg)
    cat = np.repeat([0, 1, 2], 20)                        # personal care, home care, foods
    pack = np.tile([0, 0, 0, 1, 1, 1, 1, 2, 2, 2], 6)     # sachet / small / large pack
    taste = np.zeros((5, 3, 3))
    taste[0] = [[0.0, 0.3, 0.6], [0.0, 0.4, 0.6], [0.2, 0.6, 0.8]]       # urban grocery
    taste[1] = [[0.9, 0.0, -1.5], [0.6, -0.3, -1.8], [0.8, 0.0, -1.5]]   # paan: sachets, impulse
    taste[2] = [[1.0, 0.0, -1.0], [0.9, 0.0, -0.8], [0.6, 0.3, -0.6]]    # rural: sachets
    taste[3] = [[0.6, 1.0, 0.6], [-1.5, -1.5, -2.0], [-2.0, -2.0, -2.5]]  # chemist: personal care
    taste[4] = [[-0.5, 0.3, 1.0], [-0.5, 0.3, 1.0], [-0.3, 0.4, 1.2]]    # wholesaler: big packs
    a = 0.5 * (df["n_lines"].to_numpy() - 20) / 10 + rng.normal(0, 0.3, n)
    b = rng.normal(0, 0.7, N_SKU)
    u, v = rng.normal(0, 1, (n, 3)), rng.normal(0, 0.8, (N_SKU, 3))
    logit = -3.2 + a[:, None] + b[None] + taste[seg][:, cat, pack] + 1.2 * (u @ v.T)
    p = 1 / (1 + np.exp(-logit))
    orders = rng.random((HIST + FUT, n, N_SKU)) < p[None]
    return orders, p


def recommend(score, bought, k=5):
    s = np.where(bought, -np.inf, score)
    return np.argsort(-s, 1)[:, :k]


def cosine_rows(M):
    nrm = np.linalg.norm(M, axis=1, keepdims=True)
    M = M / np.maximum(nrm, 1e-9)
    return M @ M.T


def part2(df, seg, clus):
    orders, p = make_orders(seg, df)
    hist, fut = orders[:HIST].sum(0), orders[HIST:].any(0)
    bought = hist > 0
    new = fut & ~bought                                   # first-ever order of a line in the future
    has_new = new.any(1)
    print(f"\nPart 2: next-best-SKU, {len(seg)} outlets x {N_SKU} SKUs; fit on {HIST} months, "
          f"score on the next {FUT}")
    print(f"  lines ordered per outlet in history: mean {bought.sum(1).mean():.1f}; "
          f"outlets that add >= 1 new line in the next {FUT} months: {has_new.mean():.0%} "
          f"(mean {new.sum(1)[has_new].mean():.1f} new lines)")
    L = np.log1p(hist)
    scores = {}
    scores["top sellers for everyone"] = np.broadcast_to(bought.mean(0), bought.shape)
    seg_pop = np.stack([bought[clus == c].mean(0) for c in range(clus.max() + 1)])
    scores["segment must-sell list"] = seg_pop[clus]
    S = cosine_rows(L)                                    # outlet x outlet similarity
    np.fill_diagonal(S, 0)
    K = 50
    thr = -np.partition(-S, K, axis=1)[:, K][:, None]     # keep the 50 most similar outlets
    W = np.where(S >= thr, S, 0)
    scores["similar-outlet CF (kNN 50)"] = W @ bought / np.maximum(W.sum(1, keepdims=True), 1e-9)
    Si = cosine_rows(L.T)                                  # SKU x SKU similarity
    np.fill_diagonal(Si, 0)
    scores["item-item CF"] = L @ Si
    scores["oracle (true propensity)"] = p
    print(f"  {'method':<30}{'hit@5':>7}{'precision@5':>13}{'recall@5':>10}")
    out = {}
    for name, sc in scores.items():
        rec = recommend(np.asarray(sc), bought)
        hits = np.take_along_axis(new, rec, 1)
        hit = hits.any(1)[has_new].mean()
        prec = hits.mean()
        rec_ = (hits.sum(1)[has_new] / new.sum(1)[has_new]).mean()
        out[name] = hit
        print(f"  {name:<30}{hit:>7.3f}{prec:>13.3f}{rec_:>10.3f}")
    print("  hit@5 by true outlet type:")
    print(f"    {'type':<20}" + "".join(f"{n:>14}" for n in ["top sellers", "segment list", "outlet kNN", "item-item"]))
    for s in range(5):
        m = has_new & (seg == s)
        row = []
        for sc in list(scores.values())[:4]:
            rec = recommend(np.asarray(sc)[m], bought[m])
            row.append(np.take_along_axis(new[m], rec, 1).any(1).mean())
        print(f"    {SEG_NAMES[s]:<20}" + "".join(f"{r:>14.3f}" for r in row))
    return out


# ===================================================================== Part 3 whitespace
MARGIN, VISITS, RS_PER_VISIT, RS_PER_KM = 0.22, 4, 150.0, 12.0   # illustrative


def make_universe(n=4000, seed=21):
    rng = np.random.default_rng(seed)
    town_xy = rng.uniform(-40, 40, (12, 2))
    town_cls = rng.choice(3, 12, p=[0.25, 0.4, 0.35])    # 0 = class-1 town, 1 = small town, 2 = large village
    town = rng.integers(0, 12, n)
    xy = town_xy[town] + rng.normal(0, 1.5, (n, 2)) * (1 + town_cls[town])[:, None]
    otype = rng.choice(4, n, p=[0.45, 0.25, 0.2, 0.1])  # grocery, paan, general store, chemist
    size = np.exp(rng.normal(np.log(180), 0.45, n) - 0.25 * town_cls[town])  # sq ft
    main_road = (rng.random(n) < 0.35).astype(float)
    afflu = rng.normal(0, 1, n) - 0.4 * town_cls[town]   # pincode affluence index
    logpot = (9.0 + 0.9 * np.log(size / 180) + 0.35 * main_road + 0.30 * afflu
              + np.array([0.0, -0.5, -0.1, 0.3])[otype] + np.array([0.15, 0.0, -0.2])[town_cls[town]]
              + 0.25 * afflu * main_road + rng.normal(0, 0.35, n))
    pot = np.exp(logpot)                                  # true monthly purchase value, Rs
    dist0 = np.linalg.norm(xy, axis=1)                    # km from the distributor
    # who is already served: the old beats favoured big shops close to the distributor
    lp = 1.8 + 1.6 * np.log(size / 180) - 0.035 * dist0 + 0.4 * main_road
    served = rng.random(n) < 1 / (1 + np.exp(-lp))
    sales = np.where(served, pot * np.exp(rng.normal(0, 0.15, n)), 0.0)   # observed only if served
    df = pd.DataFrame(dict(town=town, town_cls=town_cls[town], otype=otype, size=size,
                           main_road=main_road, afflu=afflu, x=xy[:, 0], y=xy[:, 1],
                           served=served, sales=sales, pot=pot))
    return df


def design(df):
    return np.column_stack([np.ones(len(df)), np.log(df["size"] / 180), df["main_road"], df["afflu"],
                            df["afflu"] * df["main_road"],
                            *(df["otype"].to_numpy()[:, None] == np.arange(1, 4)).T,
                            *(df["town_cls"].to_numpy()[:, None] == np.arange(1, 3)).T]).astype(float)


def part3():
    df = make_universe()
    sv, un = df[df.served], df[~df.served]
    # cost to serve a new outlet: per-visit cost + detour km to the nearest served outlet (both ways)
    detour = cdist(un[["x", "y"]], sv[["x", "y"]]).min(1)
    cost = VISITS * (RS_PER_VISIT + 2 * detour * RS_PER_KM)
    Xs, Xu = design(sv), design(un)
    beta, *_ = np.linalg.lstsq(Xs, np.log(sv["sales"]), rcond=None)
    resid = np.log(sv["sales"]) - Xs @ beta
    pred = np.exp(Xu @ beta + resid.var() / 2)            # log-normal mean correction
    true_net = MARGIN * un["pot"].to_numpy() - cost
    r2 = 1 - np.var(np.log(un["pot"]) - Xu @ beta) / np.var(np.log(un["pot"]))
    print(f"\nPart 3: whitespace, {len(df)} outlets in 12 towns, served {df.served.mean():.0%} "
          f"(numeric distribution); served outlets buy Rs {sv.sales.sum() / 1e5:.1f} lakh/month")
    print(f"  served shops are bigger: median size {sv['size'].median():.0f} vs {un['size'].median():.0f} "
          f"sq ft unserved; potential model R^2 on unserved (log scale): {r2:.2f}")
    print(f"  net value of a new outlet = {MARGIN:.0%} contribution x monthly potential - "
          f"{VISITS} visits x (Rs {RS_PER_VISIT:.0f} + 2 x detour km x Rs {RS_PER_KM:.0f})")
    N = 300
    plans = {"nearest unserved (min detour)": np.argsort(detour)[:N],
             "biggest shops first": np.argsort(-un["size"].to_numpy())[:N],
             "model: pred. contribution - cost": np.argsort(-(MARGIN * pred - cost))[:N],
             "oracle (true net value)": np.argsort(-true_net)[:N]}
    print(f"  add {N} outlets; true outcomes (Rs per month):")
    print(f"  {'plan':<36}{'potential, lakh':>16}{'cost, lakh':>12}{'net, lakh':>11}{'loss-making adds':>18}")
    for name, idx in plans.items():
        print(f"  {name:<36}{un['pot'].to_numpy()[idx].sum() / 1e5:>16.2f}{cost[idx].sum() / 1e5:>12.2f}"
              f"{true_net[idx].sum() / 1e5:>11.2f}{np.mean(true_net[idx] < 0):>18.0%}")
    un = un.assign(pred_net=MARGIN * pred - cost)
    tw = df.assign(town=[f"T{t:02d}" for t in df.town]).groupby("town").agg(outlets=("served", "size"), numeric_dist=("served", "mean"),
                                town_cls=("town_cls", "first"))
    tw["whitespace_net_k"] = un[un.pred_net > 0].assign(town=lambda d: [f"T{t:02d}" for t in d.town]).groupby("town")["pred_net"].sum() / 1e3
    tw["whitespace_net_k"] = tw["whitespace_net_k"].fillna(0)
    tw["town_cls"] = tw["town_cls"].map({0: "class-1 town", 1: "small town", 2: "large village"})
    print("  town view, modelled net whitespace (Rs thousand / month, profitable unserved outlets only):")
    print("  " + tw.sort_values("whitespace_net_k", ascending=False).head(6).round(2)
          .to_string().replace("\n", "\n  "))


# ===================================================================== Part 4 beat planning
def route_len(pts, order):
    path = np.vstack([[0, 0], pts[order], [0, 0]])      # start and end at the distributor
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def nearest_neighbour(pts):
    left, cur, order = list(range(len(pts))), np.zeros(2), []
    while left:
        j = left[int(np.argmin(np.linalg.norm(pts[left] - cur, axis=1)))]
        order.append(j)
        left.remove(j)
        cur = pts[j]
    return np.array(order)


def two_opt(pts, order):
    """Reverse a stretch of the route whenever that shortens the closed tour (depot = node 0)."""
    P = np.vstack([[0, 0], pts[order]])
    D = cdist(P, P)
    t = np.arange(len(P))
    improved = True
    while improved:
        improved = False
        for i in range(1, len(t) - 1):
            j = np.arange(i + 1, len(t))                 # reverse t[i..j]
            nxt = t[(j + 1) % len(t)]
            delta = D[t[i - 1], t[j]] + D[t[i], nxt] - D[t[i - 1], t[i]] - D[t[j], nxt]
            k = int(np.argmin(delta))
            if delta[k] < -1e-9:
                t[i:j[k] + 1] = t[i:j[k] + 1][::-1].copy()
                improved = True
    return np.asarray(order)[t[1:] - 1]


def plan(pts, beats, refine):
    km, n_out = [], []
    for b in range(beats.max() + 1):
        q = pts[beats == b]
        o = nearest_neighbour(q)
        if refine:
            o = two_opt(q, o)
        km.append(route_len(q, o) * 1.3)                # 1.3 = road distance / straight line
        n_out.append(len(q))
    return np.array(km), np.array(n_out)


def part4():
    rng = np.random.default_rng(8)
    centres = np.array([[0.5, 0.5], [4.0, 1.0], [-3.0, 3.5], [1.0, -4.5], [-4.5, -2.0]])
    pts = np.vstack([c + rng.normal(0, s, (m, 2)) for c, s, m in
                     zip(centres, [1.0, 0.6, 0.7, 0.8, 0.6], [90, 35, 30, 30, 25])])
    n, days = len(pts), 6
    per = n // days
    print(f"\nPart 4: beat planning, {n} outlets for one salesman (town + 4 villages), "
          f"{days} beats Mon-Sat, target {per} outlets/day")
    legacy = np.repeat(np.arange(days), per)[rng.permutation(n)]        # outlet-code order
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    sweep = np.empty(n, int)
    sweep[np.argsort(ang)] = np.repeat(np.arange(days), per)
    km_lab = kmeans(pts, days, seed=1)[0]
    rows = [("legacy beats + NN route", legacy, False),
            ("legacy beats + NN + 2-opt", legacy, True),
            ("k-means beats + NN + 2-opt", km_lab, True),
            ("sweep beats + NN + 2-opt", sweep, True)]
    print(f"  {'plan':<30}{'km/week':>9}{'max km/day':>12}{'outlets/day min-max':>21}")
    res = {}
    for name, beats, ref in rows:
        km, cnt = plan(pts, beats, ref)
        res[name] = km.sum()
        print(f"  {name:<30}{km.sum():>9.0f}{km.max():>12.1f}{f'{cnt.min()}-{cnt.max()}':>21}")
    save = 1 - res["sweep beats + NN + 2-opt"] / res["legacy beats + NN route"]
    print(f"  sweep + 2-opt cuts travel by {save:.0%} vs legacy beats; at ~25 km/h that frees "
          f"{(res['legacy beats + NN route'] - res['sweep beats + NN + 2-opt']) / 25:.1f} salesman-hours a week")


def main():
    t0 = time.time()
    df, seg, clus = part1()
    part2(df, seg, clus)
    part3()
    part4()
    print(f"\nTotal runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
