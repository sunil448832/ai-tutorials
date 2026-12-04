"""FMCG demand forecasting and S&OP on a SKU x depot x week hierarchy (NumPy only).

Synthetic data: 16 SKUs in 4 categories (soap, shampoo, talc, biscuits) x 6 depots
(3 urban, 3 rural) x 208 weeks. True demand has category seasonality (talc peaks in
summer), a Diwali week that moves every year, trade promos with a post-promo dip, list
price increases, a monsoon dip in rural depots, depot-level and series-level drifts and
negative binomial noise. Depots stock out more often in peak weeks, so observed sales
are censored demand. Because the data are synthetic, every true parameter is known.

Part 1  Lag-4 forecasts (made 4 weeks ahead, the S&OP freeze) for the last 39 weeks:
          seasonal naive (same week last year)       (the baseline)
          12-week moving average                     (the ERP default)
          global Poisson GLM, trained on raw sales   (stock-out weeks treated as demand)
          global Poisson GLM, stock-out weeks masked (the modern recipe)
        The GLM is one model over all 96 series with a log-scale offset and lag, promo,
        price, Diwali, seasonality and monsoon features, fit by Newton / IRLS. Scored on WAPE and bias against
        TRUE demand, plus the coefficients it recovers vs the true ones.
Part 2  Hierarchical reconciliation over total / category / depot / SKU / SKU x depot
        (123 series): base forecasts per level vs bottom-up vs MinT-shrink, once with a
        weak ERP bottom forecast (12-week moving average) and once with the global GLM.
Part 3  S&OP consensus: sales and marketing overrides on top of the statistical forecast,
        measured with forecast value add (FVA) per step and per override type.
Part 4  Intermittent SKU x depot series (premium SKUs in rural depots), some of them being
        phased out: SES vs Croston vs SBA vs TSB against the true demand rate.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

N_WEEKS, TEST_START, LAG = 208, 169, 4           # 4 years; test = last 39 weeks; lag-4 forecasts
WIN = 12                                         # scale window: weeks t-15 .. t-4
CATS = ["soap", "shampoo", "talc", "biscuits"]
SKU_NAMES = ["GlowSoap 100g", "GlowSoap 4x75g", "NeemSoap 125g", "GlowSoap Rs10",
             "Brand A shampoo 180ml", "Brand A sachet strip", "Brand B shampoo 340ml", "Brand B sachet",
             "CoolTalc 100g", "CoolTalc 300g", "Brand C talc 50g", "Brand C talc 200g",
             "CrunchBix Rs10", "CrunchBix family", "CrunchBix gift tin", "Brand D cream biscuit"]
SKU_CAT = np.repeat(np.arange(4), 4)
RURAL = np.array([0, 1, 0, 1, 0, 1])
DIWALI_WEEK = [44, 42, 45, 43]                   # week of year in years 0..3: it moves every year
MONSOON = (26, 37)                               # weeks of year with the rural monsoon dip

# ---- true parameters (log scale), by category: soap, shampoo, talc, biscuits
SEAS_AMP = np.array([0.06, 0.10, 0.40, 0.12])
SEAS_PEAK = np.array([20, 30, 18, 48])           # talc peaks in summer, biscuits in winter
PROMO_BETA = np.array([2.5, 3.0, 2.0, 3.5])      # log uplift per unit of promo depth
POST_PROMO = -1.0                                # dip the week after, per unit of last week's depth
ELAST = np.array([-0.8, -1.1, -0.7, -1.4])       # list-price elasticity
DIWALI_UP = np.array([0.25, 0.15, 0.10, 0.90])   # Diwali week; the week before gets half
DIWALI_POST = np.array([-0.10, -0.10, -0.05, -0.30])
MONSOON_RURAL = -0.12
CAMPAIGN_SKUS, CAMPAIGN_WEEKS, CAMPAIGN_UP = [4, 13], range(184, 190), np.log(1.3)
NB_K = 50.0                                      # negative binomial dispersion


# ===================================================================== data
def calendar():
    t = np.arange(N_WEEKS)
    woy, year = t % 52, t // 52
    dw = np.array([DIWALI_WEEK[y] for y in year])
    pre, diw, post = (woy == dw - 1) * 1.0, (woy == dw) * 1.0, (woy == dw + 1) * 1.0
    mon = ((woy >= MONSOON[0]) & (woy <= MONSOON[1])) * 1.0
    return woy, pre, diw, post, mon


def make_data(seed=2):
    rng = np.random.default_rng(seed)
    woy, pre, diw, post, mon = calendar()
    nS, nD, T = 16, 6, N_WEEKS
    # trade promos are national per SKU; more of them in the 3 weeks before Diwali
    near_diw = np.convolve(diw, [0, 1, 1, 1], mode="full")[1:T + 1] > 0
    p_promo = np.where(near_diw, 0.35, 0.10)
    promo = (rng.random((nS, T)) < p_promo) * rng.choice([0.10, 0.15, 0.20, 0.25], (nS, T))
    promo[:, TEST_START + 30:] *= rng.random((nS, T - TEST_START - 30)) < 0.5   # quieter after the festive season
    prev_promo = np.c_[np.zeros(nS), promo[:, :-1]]
    # list price: one increase of 4-9% per SKU (commodity inflation), plus one in the test year
    logp = np.zeros((nS, T))
    for i in range(nS):
        for wk in rng.choice(np.arange(30, TEST_START - 8), 4, replace=False):
            logp[i, wk:] += np.log1p(rng.uniform(-0.04, 0.09))
        if rng.random() < 0.5:
            logp[i, rng.integers(TEST_START + 4, T - 8):] += np.log1p(rng.uniform(0.03, 0.06))
    base = rng.uniform(np.log(300), np.log(3000), nS)
    trend = rng.uniform(-0.05, 0.10, nS)
    depot_size = np.log(np.array([1.4, 0.7, 1.2, 0.6, 1.0, 0.5]))

    def ar1(shape, phi, sd):
        x = np.zeros(shape)
        x[..., 0] = rng.normal(0, sd / np.sqrt(1 - phi ** 2), shape[:-1])
        for t in range(1, shape[-1]):
            x[..., t] = phi * x[..., t - 1] + rng.normal(0, sd, shape[:-1])
        return x
    depot_lat = ar1((nD, T), 0.92, 0.05)         # distributor / region drift shared by all SKUs
    ser_lat = ar1((nS, nD, T), 0.6, 0.07)        # SKU x depot drift
    c = SKU_CAT
    seas = SEAS_AMP[c, None] * np.cos(2 * np.pi * (woy[None] - SEAS_PEAK[c, None]) / 52)
    fest = (DIWALI_UP[c, None] * (diw + 0.5 * pre)[None] + DIWALI_POST[c, None] * post[None])
    sku_part = (base[:, None] + trend[:, None] * np.arange(T) / 52 + seas + fest
                + PROMO_BETA[c, None] * promo + POST_PROMO * prev_promo + ELAST[c, None] * logp)
    camp = np.zeros((nS, T))
    for i in CAMPAIGN_SKUS:
        camp[i, list(CAMPAIGN_WEEKS)] = CAMPAIGN_UP    # TV campaign the model cannot see
    logmu = (sku_part[:, None] + camp[:, None] + depot_size[None, :, None]
             + MONSOON_RURAL * RURAL[None, :, None] * mon[None, None] + depot_lat[None] + ser_lat)
    mu = np.exp(logmu)
    demand = rng.poisson(rng.gamma(NB_K, mu / NB_K)).astype(float)
    # stock-outs at the depot: more likely in Diwali and promo weeks
    peak = ((pre + diw)[None, None] > 0) | (promo[:, None] > 0)
    p_oos = np.where(peak, 0.35, 0.05)
    oos_draw = rng.random(demand.shape) < p_oos
    avail = mu * rng.uniform(0.4, 0.8, demand.shape)
    oos = oos_draw & (demand > avail)
    sales = np.where(oos, np.floor(avail), demand)
    return dict(demand=demand, sales=sales, oos=oos, promo=promo, prev_promo=prev_promo,
                logp=logp, woy=woy, pre=pre, diw=diw, post=post, mon=mon, mu=mu, camp=camp)


# ===================================================================== features
N_FEAT = 42
FEAT_NAMES = (["const"] + [f"fourier{k}_{c}" for c in CATS for k in range(4)]
              + [f"promo_{c}" for c in CATS] + ["post_promo"] + [f"price_{c}" for c in CATS]
              + [f"pre_diwali_{c}" for c in CATS] + [f"diwali_{c}" for c in CATS]
              + [f"post_diwali_{c}" for c in CATS]
              + ["rural_monsoon", "trend", "lag4_ratio", "depot_pulse"])


def bottom_features(d, mask_oos):
    """One row per (SKU, depot, target week t). Only data up to t-LAG is used for demand
    features; promo, price and calendar at t are known in advance (plan)."""
    S, nS, nD, T = d["sales"], 16, 6, N_WEEKS
    woy, pre, diw, post, mon = d["woy"], d["pre"], d["diw"], d["post"], d["mon"]
    promo, pp, logp = d["promo"], d["prev_promo"], d["logp"]
    # a clean week: no promo, no post-promo dip, no Diwali window (and no stock-out if masked)
    clean = ((promo == 0) & (pp == 0))[:, None, :] & ((pre + diw + post) == 0)[None, None, :]
    clean = np.broadcast_to(clean, S.shape).copy()
    if mask_oos:
        clean &= ~d["oos"]
    four = np.stack([np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52),
                     np.sin(4 * np.pi * woy / 52), np.cos(4 * np.pi * woy / 52)], 1)   # T x 4
    tt = np.arange(52 + LAG, T)                  # rows start once 52+ weeks of history exist
    rows = []
    for t in tt:
        w = np.arange(t - LAG - WIN + 1, t - LAG + 1)
        cw = clean[:, :, w].astype(float)                       # nS x nD x WIN
        ncl = cw.sum(2)
        cw = np.where(ncl[..., None] >= 3, cw, 1.0)             # fallback: all weeks
        ncl = cw.sum(2)
        scale = (S[:, :, w] * cw).sum(2) / ncl
        f_mean = np.einsum("sdw,wk->sdk", cw, four[w]) / ncl[..., None]
        fdiff = four[t][None, None] - f_mean                    # nS x nD x 4
        mon_d = mon[t] - (cw * mon[w]).sum(2) / ncl
        tr_d = (t - (cw * w).sum(2) / ncl) / 52
        lp_d = logp[:, t][:, None] - (cw * logp[:, None, w]).sum(2) / ncl
        lag_ok = clean[:, :, t - LAG]
        lagr = np.where(lag_ok, np.log((S[:, :, t - LAG] + 1) / (scale + 1)), 0.0)
        # depot pulse: lag-4 ratio pooled over the depot's clean SKUs (borrows strength)
        num = (S[:, :, t - LAG] * lag_ok).sum(0)
        den = (scale * lag_ok).sum(0)
        dep = np.log((num + 1) / (den + 1))[None].repeat(nS, 0)
        for i in range(nS):
            c = SKU_CAT[i]
            for j in range(nD):
                x = np.zeros(N_FEAT)
                x[0] = 1.0
                x[1 + 4 * c:5 + 4 * c] = fdiff[i, j]
                x[17 + c] = promo[i, t]
                x[21] = pp[i, t]
                x[22 + c] = lp_d[i, j]
                x[26 + c] = pre[t]
                x[30 + c] = diw[t]
                x[34 + c] = post[t]
                x[38] = RURAL[j] * mon_d[i, j]
                x[39] = tr_d[i, j]
                x[40] = lagr[i, j]
                x[41] = dep[i, j]
                rows.append((i, j, t, scale[i, j], x))
    idx = np.array([(r[0], r[1], r[2]) for r in rows])
    sc = np.array([r[3] for r in rows])
    X = np.array([r[4] for r in rows])
    return idx, sc, X, clean


def fit_poisson_glm(X, y, offset, lam=1.0, iters=30):
    """Poisson regression with log link and offset, ridge on all but the intercept, by
    Newton / IRLS: beta <- beta + (X'WX + L)^-1 (X'(y - mu) - L beta), W = diag(mu)."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.sum() / np.exp(offset).sum())
    L = lam * np.eye(X.shape[1])
    L[0, 0] = 0
    for _ in range(iters):
        mu = np.exp(offset + X @ b)
        step = np.linalg.solve(X.T @ (X * mu[:, None]) + L, X.T @ (y - mu) - L @ b)
        b += step
        if np.max(np.abs(step)) < 1e-7:
            break
    return b


def wape(y, f):
    return np.abs(y - f).sum() / y.sum()


def bias(y, f):
    return (f.sum() - y.sum()) / y.sum()


# ===================================================================== Part 1
def part1(d):
    S, D = d["sales"], d["demand"]
    print(f"Data: 16 SKUs x 6 depots x {N_WEEKS} weeks = 96 bottom series; "
          f"test = weeks {TEST_START}..{N_WEEKS - 1} (39 weeks), forecasts made {LAG} weeks ahead")
    for c in range(4):
        m = SKU_CAT == c
        print(f"  {CATS[c]:<9} mean demand {D[m].mean():7.0f} units/depot/week")
    print(f"  stock-out weeks: {d['oos'].mean():.1%} overall, "
          f"{d['oos'][:, :, (d['pre'] + d['diw']) > 0].mean():.1%} in Diwali weeks; "
          f"units lost to stock-outs: {1 - S.sum() / D.sum():.1%} of demand")
    print(f"  test-year Diwali in week-of-year {DIWALI_WEEK[3]}; last year it was week {DIWALI_WEEK[2]}")

    out = {}
    for name, mask in [("raw", False), ("masked", True)]:
        idx, sc, X, clean = bottom_features(d, mask)
        y = S[idx[:, 0], idx[:, 1], idx[:, 2]]
        tr = idx[:, 2] < TEST_START
        if mask:
            tr &= ~d["oos"][idx[:, 0], idx[:, 1], idx[:, 2]]
        off = np.log(sc + 0.5)
        b = fit_poisson_glm(X[tr], y[tr], off[tr])
        out[name] = (idx, sc, X, b, np.exp(off + X @ b), clean)
    idx = out["masked"][0]
    te = idx[:, 2] >= TEST_START
    i, j, t = idx[te].T
    yt, ys = D[i, j, t], S[i, j, t]
    fc = {"seasonal naive (last year)": S[i, j, t - 52],
          "12-week moving average": np.array([S[a, b_, c - LAG - WIN + 1:c - LAG + 1].mean()
                                              for a, b_, c in zip(i, j, t)]),
          "global GLM, raw sales": out["raw"][4][te],
          "global GLM, stock-outs masked": out["masked"][4][te]}
    pr = d["promo"][i, t] > 0
    dw = (d["pre"] + d["diw"] + d["post"])[t] > 0
    norm = ~pr & ~dw
    print(f"\nPart 1: lag-{LAG} forecasts, SKU x depot x week, scored against TRUE demand")
    print(f"  {'method':<32}{'WAPE':>7}{'normal':>8}{'promo':>8}{'Diwali':>8}{'bias':>8}"
          f"{'promo bias':>12}{'bias vs sales':>15}")
    for k, f in fc.items():
        print(f"  {k:<32}{wape(yt, f):7.3f}{wape(yt[norm], f[norm]):8.3f}{wape(yt[pr], f[pr]):8.3f}"
              f"{wape(yt[dw], f[dw]):8.3f}{bias(yt, f):+8.1%}{bias(yt[pr], f[pr]):+12.1%}{bias(ys, f):+15.1%}")
    print("  (normal / promo / Diwali = WAPE on those weeks; 'bias vs sales' is what you would see in real life,\n"
          "   where censored sales are the only actuals)")

    print("\n  Diwali window, total units over all 96 series (true demand vs lag-4 forecast):")
    print(f"    {'week':<16}{'demand':>9}{'s.naive':>9}{'12wk MA':>9}{'GLM raw':>9}{'GLM mask':>9}")
    for w in range(TEST_START, N_WEEKS):
        if (d["pre"] + d["diw"] + d["post"])[w] == 0:
            continue
        m = t == w
        tag = "pre-Diwali" if d["pre"][w] else ("Diwali" if d["diw"][w] else "post-Diwali")
        print(f"    {w} {tag:<12}{yt[m].sum():9.0f}" + "".join(f"{f[m].sum():9.0f}" for f in fc.values()))
    print("\n  Coefficients recovered by the global GLM (true value in the data generator):")
    print(f"  {'parameter':<22}{'true':>7}{'masked':>8}{'raw':>8}")
    bm, br = out["masked"][3], out["raw"][3]
    rows = ([(f"promo beta {c}", PROMO_BETA[k], f"promo_{c}") for k, c in enumerate(CATS)]
            + [("post-promo dip", POST_PROMO, "post_promo")]
            + [(f"price elast. {c}", ELAST[k], f"price_{c}") for k, c in enumerate(CATS)]
            + [(f"Diwali week {c}", DIWALI_UP[k], f"diwali_{c}") for k, c in enumerate(CATS)]
            + [(f"pre-Diwali {c}", DIWALI_UP[k] / 2, f"pre_diwali_{c}") for k, c in enumerate(CATS)]
            + [("rural monsoon dip", MONSOON_RURAL, "rural_monsoon")])
    for name, tv, feat in rows:
        k = FEAT_NAMES.index(feat)
        print(f"  {name:<22}{tv:7.2f}{bm[k]:8.2f}{br[k]:8.2f}")
    return out, fc["seasonal naive (last year)"], (i, j, t)


# ===================================================================== Part 2
def summing_matrix():
    """Rows: total, 4 categories, 6 depots, 16 SKUs, 96 SKU x depot (bottom, i*6+j)."""
    nb = 96
    sku = np.repeat(np.arange(16), 6)
    dep = np.tile(np.arange(6), 16)
    rows = [np.ones(nb)]
    rows += [(SKU_CAT[sku] == c) * 1.0 for c in range(4)]
    rows += [(dep == j) * 1.0 for j in range(6)]
    rows += [(sku == i) * 1.0 for i in range(16)]
    Smat = np.vstack(rows + [np.eye(nb)])
    levels = [("total", 0, 1), ("category", 1, 5), ("depot", 5, 11), ("SKU", 11, 27), ("SKU x depot", 27, 123)]
    return Smat, levels


def shrink_cov(E):
    """Schafer-Strimmer shrinkage of the residual correlation towards the identity
    (covariance towards its diagonal), as used in MinT-shrink."""
    n = E.shape[0]
    E = E - E.mean(0)
    sd = E.std(0, ddof=1)
    Z = E / sd
    R = Z.T @ Z / (n - 1)
    W = np.einsum("ki,kj->kij", Z, Z)
    var_r = n / (n - 1) ** 3 * ((W - W.mean(0)) ** 2).sum(0)
    off = ~np.eye(len(sd), dtype=bool)
    lam = np.clip(var_r[off].sum() / (R[off] ** 2).sum(), 0, 1)
    Rs = (1 - lam) * R
    np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd), lam


def part2(d, out, w_split=140):
    """Base forecasts for all 123 series, then bottom-up and MinT-shrink. The MinT error
    covariance comes from out-of-sample errors on weeks w_split..TEST_START-1 of models
    fit on weeks < w_split (in-sample errors of a 42-feature model are too optimistic)."""
    idx, sc, X, _, _, clean = out["masked"]
    S, D, OOS = d["sales"], d["demand"], d["oos"]
    Smat, levels = summing_matrix()
    weeks = np.unique(idx[:, 2])
    nW = len(weeks)
    bot = idx[:, 0] * 6 + idx[:, 1]
    widx = np.searchsorted(weeks, idx[:, 2])
    Xb = np.zeros((nW, 96, N_FEAT))
    Xb[widx, bot] = X
    SCb = np.zeros((nW, 96))
    SCb[widx, bot] = sc
    Yb = S.reshape(96, N_WEEKS)[:, weeks].T              # observed sales, week x series
    Db = D.reshape(96, N_WEEKS)[:, weeks].T              # true demand
    okb = ~OOS.reshape(96, N_WEEKS)[:, weeks].T
    CLb = clean.reshape(96, N_WEEKS)[:, weeks].T
    # aggregate features: scale-weighted average of the bottom features, offset = summed
    # scale, and the aggregate's own lag-4 pulse over its clean members (far less noisy)
    A = Smat[:27]
    sc_a = SCb @ A.T                                         # week x 27
    Xa = np.einsum("wb,kb,wbf->wkf", SCb, A, Xb) / sc_a[..., None]
    lag_ok = np.vstack([np.zeros((LAG, 96)), CLb[:-LAG]])
    lag_y = np.vstack([np.zeros((LAG, 96)), Yb[:-LAG]])
    Xa[..., FEAT_NAMES.index("lag4_ratio")] = np.log(((lag_y * lag_ok) @ A.T + 1) / ((SCb * lag_ok) @ A.T + 1))
    off_a, off_b = np.log(sc_a + 0.5), np.log(SCb + 0.5)
    # aggregates almost always contain a stocked-out member, so train them on
    # "unconstrained demand": sales, with each stock-out cell lifted to the bottom model's fit
    fit_b = np.exp(off_b + Xb @ out["masked"][3])
    ya = np.where(okb, Yb, np.maximum(Yb, fit_b)) @ A.T
    # the ERP-style bottom forecast: 12-week moving average of sales, made 4 weeks ahead
    MAb = np.zeros((nW, 96))
    MAb[widx, bot] = [S[a_, b_, c - LAG - WIN + 1:c - LAG + 1].mean() for a_, b_, c in idx]

    def base_forecasts(train_end, bottom):
        if bottom == "glm":
            tb = (weeks < train_end)[:, None] & okb
            bb = fit_poisson_glm(Xb[tb], Yb[tb], off_b[tb])
            fb = np.exp(off_b + Xb @ bb)
        else:
            fb = MAb
        fa = np.zeros_like(ya)
        for _, a, z in levels[:-1]:                          # one pooled GLM per level
            ta = weeks < train_end
            ba = fit_poisson_glm(Xa[ta, a:z].reshape(-1, N_FEAT), ya[ta, a:z].ravel(),
                                 off_a[ta, a:z].ravel(), lam=3.0 * (27 - a) / (z - a))  # more ridge, fewer series
            fa[:, a:z] = np.exp(off_a[:, a:z] + Xa[:, a:z] @ ba)
        return np.c_[fa, fb]

    cal = (weeks >= w_split) & (weeks < TEST_START)
    te = weeks >= TEST_START
    Dall = Db @ Smat.T
    print(f"\nPart 2: hierarchical reconciliation, 123 series in 5 levels (MinT covariance from "
          f"out-of-sample errors on {cal.sum()} weeks before the test)")
    print("  WAPE on the test weeks vs true demand; upper levels always use a pooled GLM per level")
    print(f"  {'bottom model':<16}{'method':<18}" + "".join(f"{n:>12}" for n, _, _ in levels)
          + f"{'coherent':>10}")
    for bottom, label in [("ma", "12-wk MA (ERP)"), ("glm", "global GLM")]:
        E = (base_forecasts(w_split, bottom) - Yb @ Smat.T)[cal]
        W, lam = shrink_cov(E)
        Winv = np.linalg.inv(W)
        P = np.linalg.solve(Smat.T @ Winv @ Smat, Smat.T @ Winv)   # 96 x 123
        base = base_forecasts(TEST_START, bottom)
        recon = {"base": base, "bottom-up": base[:, 27:] @ Smat.T,
                 f"MinT (lam={lam:.2f})": base @ P.T @ Smat.T}
        for k, F in recon.items():
            coh = np.allclose(F[:, :27], F[:, 27:] @ A.T)
            print(f"  {label:<16}{k:<18}" + "".join(f"{wape(Dall[te, a:z], F[te, a:z]):12.3f}"
                                                  for _, a, z in levels) + f"{'yes' if coh else 'no':>10}")
        gap = np.abs(base[te, 0] - base[te, 27:].sum(1)) / base[te, 27:].sum(1)
        print(f"  {'':<16}base total vs sum of its SKU x depot forecasts: mean gap {gap.mean():.1%} a week")


# ===================================================================== Part 3
def part3(d, out, snaive, ijt):
    i, j, t = ijt
    D = d["demand"]
    f_stat = out["masked"][4][out["masked"][0][:, 2] >= TEST_START]
    # S&OP works on SKU x week (national); sum the depots
    key = i * 1000 + t
    uk, inv = np.unique(key, return_inverse=True)
    agg = lambda v: np.bincount(inv, v)  # noqa: E731
    y = agg(D[i, j, t])
    naive = agg(snaive)
    stat = agg(f_stat)
    sku, wk = uk // 1000, uk % 1000
    promo = d["promo"][sku, wk] > 0
    peak = (d["pre"] + d["diw"])[wk] > 0
    camp = d["camp"][sku, wk] > 0
    # consensus meeting: overrides on top of the statistical forecast
    cons = stat.copy()
    sales_promo = promo & ~camp
    cons[sales_promo] *= 1.20          # sales: "the scheme will do more than the model says"
    sales_peak = peak & ~promo & ~camp
    cons[sales_peak] *= 1.15           # sales: "keep extra for Diwali, we cannot stock out"
    cons[camp] *= 1.30                 # marketing: TV campaign the model does not know about
    print("\nPart 3: S&OP consensus and forecast value add (SKU x week, national, test weeks)")
    print(f"  marketing knows of a TV campaign for {' and '.join(SKU_NAMES[k] for k in CAMPAIGN_SKUS)} "
          f"in weeks {CAMPAIGN_WEEKS.start}-{CAMPAIGN_WEEKS.stop - 1} (true lift +30%, not in the model)")
    print(f"  {'step':<44}{'WAPE':>7}{'bias':>8}{'FVA vs prev':>13}")
    prev = None
    for k, f in [("seasonal naive", naive), ("statistical (global GLM, masked)", stat),
                 ("consensus (sales + marketing overrides)", cons)]:
        w = wape(y, f)
        print(f"  {k:<44}{w:7.3f}{bias(y, f):+8.1%}" + (f"{prev - w:+13.3f}" if prev is not None else f"{'':>13}"))
        prev = w
    print("  by override type (only the cells each override touched):")
    print(f"  {'override':<44}{'cells':>6}{'WAPE stat':>11}{'WAPE cons':>11}{'FVA':>8}")
    for k, m in [("marketing: TV campaign +30%", camp), ("sales: promo push +20%", sales_promo),
                 ("sales: Diwali safety +15%", sales_peak)]:
        print(f"  {k:<44}{m.sum():6d}{wape(y[m], stat[m]):11.3f}{wape(y[m], cons[m]):11.3f}"
              f"{wape(y[m], stat[m]) - wape(y[m], cons[m]):+8.3f}")
    keep = stat.copy()
    keep[camp] *= 1.30
    print(f"  consensus keeping only overrides with new information (campaign): WAPE {wape(y, keep):.3f}, "
          f"bias {bias(y, keep):+.1%}")


# ===================================================================== Part 4
def ses(y, a):
    f = y[0]
    for v in y[1:]:
        f = a * v + (1 - a) * f
    return f


def croston(y, a, sba=False):
    nz = np.flatnonzero(y)
    if len(nz) == 0:
        return 0.0
    z, p = y[nz[0]], nz[0] + 1.0
    last = nz[0]
    for k in nz[1:]:
        z = a * y[k] + (1 - a) * z
        p = a * (k - last) + (1 - a) * p
        last = k
    return z / p * ((1 - a / 2) if sba else 1.0)


def tsb(y, a, b):
    """Teunter-Syntetos-Babai: smooth the demand probability every week (so it decays
    when nothing sells) and the size only on demand weeks; forecast = prob * size."""
    nz = np.flatnonzero(y)
    if len(nz) == 0:
        return 0.0
    pr, z = (y[:12] > 0).mean(), y[nz[0]]
    for v in y:
        if v > 0:
            z = a * v + (1 - a) * z
        pr = b * (v > 0) + (1 - b) * pr
    return pr * z


def part4(seed=11):
    rng = np.random.default_rng(seed)
    n, hist, H = 200, 104, 26
    p = rng.uniform(0.10, 0.40, n)                      # chance of any demand in a week
    lam = rng.uniform(0.5, 3.0, n)                      # size = 1 + Poisson(lam)
    obsolete = np.arange(n) < n // 2                     # half are being replaced by a new pack
    pt = np.tile(p[:, None], (1, hist + H))
    for s in np.flatnonzero(obsolete):                   # demand probability decays from week 70-90
        k = np.arange(hist + H) - rng.integers(70, 90)
        pt[s] = np.where(k < 0, p[s], p[s] * np.exp(-k / 10.0))
    true_rate = pt * (1 + lam[:, None])
    y = (rng.random(pt.shape) < pt) * (1 + rng.poisson(lam[:, None], pt.shape))
    yh, yt = y[:, :hist], y[:, hist:]
    tr = true_rate[:, hist:].mean(1)                     # true mean weekly demand over the test
    a = 0.1
    fc = {"SES": np.array([ses(v, a) for v in yh]),
          "Croston": np.array([croston(v, a) for v in yh]),
          "SBA (Croston x (1-a/2))": np.array([croston(v, a, True) for v in yh]),
          "TSB (beta 0.1)": np.array([tsb(v, a, 0.1) for v in yh]),
          "TSB (beta 0.3)": np.array([tsb(v, a, 0.3) for v in yh]),
          "always zero": np.zeros(n)}
    print(f"\nPart 4: intermittent SKU x depot series ({n}, premium SKUs in rural depots), "
          f"{(yh == 0).mean():.0%} zero weeks in history;")
    print(f"  {n // 2} are being phased out (new pack launched; demand probability decays). "
          f"alpha = 0.1; one flat forecast for the next {H} weeks")
    print(f"  true mean weekly demand over the test: stable {tr[~obsolete].mean():.3f}, "
          f"phase-out {tr[obsolete].mean():.3f}")
    print(f"  {'method':<26}{'stable: fc':>11}{'bias':>8}{'phase-out: fc':>15}{'fc/true':>9}"
          f"{'RMSE vs rate':>14}{'MAE vs sales':>14}{'excess units':>14}")
    for k, f in fc.items():
        b_st = f[~obsolete].sum() / tr[~obsolete].sum() - 1
        b_ob = f[obsolete].sum() / tr[obsolete].sum()
        rmse = np.sqrt(np.mean((f - tr) ** 2))
        mae = np.abs(yt - f[:, None]).mean()
        excess = np.maximum(f * H - yt.sum(1), 0).sum()
        print(f"  {k:<26}{f[~obsolete].mean():11.3f}{b_st:+8.0%}{f[obsolete].mean():15.3f}{b_ob:8.1f}x"
              f"{rmse:14.3f}{mae:14.3f}{excess:14.0f}")
    print(f"  (excess units = stock built to the forecast that did not sell in the {H} weeks; "
          f"MAE is minimised by the median, which is 0)")


def main():
    d = make_data()
    out, snaive, ijt = part1(d)
    part2(d, out)
    part3(d, out, snaive, ijt)
    part4()


if __name__ == "__main__":
    main()
