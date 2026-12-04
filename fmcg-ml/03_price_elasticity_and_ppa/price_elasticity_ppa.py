"""Price elasticity and price-pack architecture (PPA) for an FMCG soap portfolio
(NumPy, pandas, SciPy).

Part 1  Region x week retail-audit sales for 4 SKUs: three of ours (GlowSoap 100g bar,
        GlowSoap 4x100g value pack, PureSoap 100g economy bar) and RivalSoap 100g.
        Demand is multiplicative with a known 4x4 own/cross elasticity matrix, plus
        promo display lift, weighted distribution, summer and Diwali seasonality.
        Price cuts mostly happen inside promos (with display) and in festive weeks;
        list prices rise over time while distribution also grows.
          naive log-log            log q ~ log own price + region FE   (the baseline)
          + promo and season       still misses distribution and cross prices
          full model               own + cross log prices, promo, log distribution,
                                   seasonality, region FE (OLS per demand equation)
          Bayesian MAP with priors the same model on a short history (1 year, 3 regions),
                                   with category priors on own and cross elasticities
Part 2  Unit costs rise 10%. Constrained price optimisation (scipy SLSQP, then snapping
        to allowed MRP points) maximising our gross profit with a tonnage guardrail, a
        share guardrail, price-ladder (Rs per gram) rules and max price changes, using
        each estimator's elasticities. Every plan is scored on the TRUE demand.
Part 3  Rs 10 low-unit-price (LUP) pack under cost inflation: raise to Rs 12 or cut grams?
        Grammage and price-point effects estimated from a staggered historical downsizing
        and a 2-region Rs 12 pilot (two-way fixed effects), vs the naive "Rs per gram is
        all that matters" rule. Then the full Rs-per-gram ladder.
Part 4  Brand switching and cannibalisation from the cross elasticities: where does the
        volume go after a GlowSoap price rise, and how much of a PureSoap price cut is
        really incremental.

All brand names and business numbers are illustrative.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import itertools  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

pd.set_option("display.width", 140)

SKUS = ["GlowSoap 100g", "GlowSoap 4x100g", "PureSoap 100g", "RivalSoap 100g"]
SHORT = ["Glow", "Glow4", "Pure", "Rival"]
OURS = [0, 1, 2]
GRAMS = np.array([100.0, 400.0, 100.0, 100.0])
MRP0 = np.array([38.0, 139.0, 26.0, 36.0])          # current MRPs, Rs
UNIT_COST = np.array([14.5, 58.0, 11.0, np.nan])    # our cost to make and ship, Rs per pack
NR_SHARE = 0.70          # net realisation = MRP x 0.70 after GST and trade margins (illustrative)
# TRUE elasticity matrix: row i = demand of SKU i, column j = price of SKU j
E_TRUE = np.array([[-1.80, 0.25, 0.35, 0.55],
                   [0.60, -2.40, 0.10, 0.25],
                   [0.35, 0.05, -1.30, 0.30],
                   [0.50, 0.15, 0.25, -2.00]])
PROMO_LIFT = 0.45        # log lift from display / feature that comes with a TPR
DIST_COEF = 1.0          # sales roughly proportional to weighted distribution
BASE_UNITS = np.array([20000.0, 2500.0, 15000.0, 18000.0])   # per region-week at base
N_REG, N_WEEK = 10, 156


# ===================================================================== Part 1 data
def festive_flag(week):
    woy = week % 52
    return ((woy >= 41) & (woy <= 44)).astype(float)       # Diwali run-up (approx. Oct-Nov)


def season(week):
    woy = week % 52
    return 0.08 * np.sin(2 * np.pi * (woy - 6) / 52) + 0.20 * festive_flag(week)


def make_panel(seed=7):
    """Long data frame: one row per (sku, region, week) with price, promo, distribution, units."""
    rng = np.random.default_rng(seed)
    weeks = np.arange(N_WEEK)
    reg_level = np.exp(rng.normal(0, 0.35, N_REG))         # region size
    reg_price = rng.normal(0, 0.03, (4, N_REG))             # regional price differences
    # list-price increases (commodity inflation), rolled out region by region
    logp_list = np.tile(np.log(MRP0)[:, None, None], (1, N_REG, N_WEEK)) + reg_price[:, :, None]
    for j in range(4):
        for r in range(N_REG):
            for start, size in [(40, 0.07), (95, 0.06)]:
                w0 = start + (5 if j == 3 else 0) + rng.integers(0, 24)
                logp_list[j, r, w0:] += size + rng.normal(0, 0.01)
    # weighted distribution grows over time (sales force expansion) -> correlated with price rises
    dist = np.empty((4, N_REG, N_WEEK))
    for j in range(4):
        for r in range(N_REG):
            walk = np.cumsum(rng.normal(0, 0.008, N_WEEK))
            dist[j, r] = np.clip(0.62 + 0.15 * weeks / (N_WEEK - 1) + rng.normal(0, 0.04) + walk, 0.3, 0.97)
    # promotions: temporary price reduction + display; far more likely in festive weeks
    fest = festive_flag(weeks)
    p_promo = np.where(fest > 0, 0.45, 0.07)[None, None, :] * np.array([1.0, 1.4, 1.0, 1.0])[:, None, None]
    promo = (rng.random((4, N_REG, N_WEEK)) < p_promo).astype(float)
    depth = rng.uniform(0.10, 0.20, (4, N_REG, N_WEEK)) * promo
    logp = logp_list + np.log(1 - depth)                     # average selling price
    # demand
    seas = season(weeks)
    rows = []
    for i in range(4):
        lq = (np.log(BASE_UNITS[i] * reg_level)[:, None]
              + np.einsum("j,jrw->rw", E_TRUE[i], logp - np.log(MRP0)[:, None, None])
              + PROMO_LIFT * promo[i] + DIST_COEF * np.log(dist[i] / 0.85) + seas[None, :]
              + rng.normal(0, 0.08, (N_REG, N_WEEK)))
        units = rng.poisson(np.exp(lq))
        for r in range(N_REG):
            rows.append(pd.DataFrame({
                "sku": i, "region": r, "week": weeks, "units": units[r],
                "promo": promo[i, r], "festive": fest, "dist": dist[i, r],
                **{f"logp_{SHORT[j]}": logp[j, r] for j in range(4)}}))
    return pd.concat(rows, ignore_index=True)


def design(d, i, kind):
    """Regressors for the demand equation of SKU i."""
    n = len(d)
    cols = {"own": d[f"logp_{SHORT[i]}"].to_numpy(), "const": np.ones(n)}
    reg = d["region"].to_numpy()
    for r in np.unique(reg)[1:]:
        cols[f"reg{r}"] = (reg == r).astype(float)
    if kind in ("promo", "dist", "full"):
        cols["promo"] = d["promo"].to_numpy()
        woy = d["week"].to_numpy() % 52
        for k in (1, 2):
            cols[f"sin{k}"] = np.sin(2 * np.pi * k * woy / 52)
            cols[f"cos{k}"] = np.cos(2 * np.pi * k * woy / 52)
        cols["festive"] = d["festive"].to_numpy()
    if kind in ("dist", "full"):
        cols["logdist"] = np.log(d["dist"].to_numpy())
    if kind == "full":
        for j in range(4):
            if j != i:
                cols[f"x_{SHORT[j]}"] = d[f"logp_{SHORT[j]}"].to_numpy()
    return pd.DataFrame(cols)


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    s2 = r @ r / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return b, se, s2


def elasticity_row(names, b, i):
    row = np.zeros(4)
    row[i] = b[names.index("own")]
    for j in range(4):
        if j != i and f"x_{SHORT[j]}" in names:
            row[j] = b[names.index(f"x_{SHORT[j]}")]
    return row


def map_fit(X, y, names, i, s2, own_prior=(-2.0, 0.6), cross_prior=(0.2, 0.2)):
    """Bayesian linear regression, Gaussian priors on the elasticities, flat on the rest.
    Posterior mode = (X'X/s2 + P)^-1 (X'y/s2 + P mu)."""
    k = X.shape[1]
    P, mu = np.zeros(k), np.zeros(k)
    for c, nm in enumerate(names):
        if nm == "own":
            mu[c], P[c] = own_prior[0], 1 / own_prior[1] ** 2
        elif nm.startswith("x_"):
            mu[c], P[c] = cross_prior[0], 1 / cross_prior[1] ** 2
    A = X.T @ X / s2 + np.diag(P)
    b = np.linalg.solve(A, X.T @ y / s2 + P * mu)
    return b


def part1():
    df = make_panel()
    print(f"Part 1: own and cross price elasticity, {len(SKUS)} SKUs x {N_REG} regions x {N_WEEK} weeks "
          f"({len(df)} rows)")
    corr = df.groupby("sku").apply(
        lambda d: np.corrcoef(d[f"logp_{SHORT[int(d.name)]}"], d["promo"])[0, 1], include_groups=False)
    corr_d = df.groupby("sku").apply(
        lambda d: np.corrcoef(d[f"logp_{SHORT[int(d.name)]}"], np.log(d["dist"]))[0, 1], include_groups=False)
    print(f"  corr(log own price, promo flag) = {corr.mean():+.2f};  "
          f"corr(log own price, log distribution) = {corr_d.mean():+.2f}  (averaged over SKUs)")
    E = {k: np.zeros((4, 4)) for k in ("naive", "promo", "dist", "full")}
    se_full = np.zeros(4)
    for i in range(4):
        d = df[df.sku == i]
        y = np.log(d["units"].to_numpy())
        for kind in E:
            X = design(d, i, kind)
            b, se, _ = ols(X.to_numpy(), y)
            E[kind][i] = elasticity_row(list(X.columns), b, i) if kind == "full" else np.eye(4)[i] * b[0]
            if kind == "full":
                se_full[i] = se[0]
    tab = pd.DataFrame({
        "true": np.diag(E_TRUE), "naive log-log": np.diag(E["naive"]),
        "+promo+season": np.diag(E["promo"]),
        "+distribution": np.diag(E["dist"]), "full (+cross)": np.diag(E["full"]), "s.e.": se_full},
        index=SKUS).round(2)
    print("  Own-price elasticity by estimator:")
    print("  " + tab.to_string().replace("\n", "\n  "))
    print("  Full-model elasticity matrix (row = demand of, column = price of); truth in brackets:")
    hdr = "".join(f"{s:>16}" for s in SHORT)
    print(f"  {'':<16}{hdr}")
    for i in range(4):
        print(f"  {SKUS[i]:<16}" + "".join(f"{E['full'][i, j]:>+8.2f} ({E_TRUE[i, j]:+.2f})" for j in range(4)))

    # short history: 1 year, 3 regions. OLS vs MAP with category priors
    short = df[(df.week >= 104) & (df.region < 3)]
    E_ols_s, E_map_s = np.zeros((4, 4)), np.zeros((4, 4))
    for i in range(4):
        d = short[short.sku == i]
        y = np.log(d["units"].to_numpy())
        X = design(d, i, "full")
        names = list(X.columns)
        b, _, s2 = ols(X.to_numpy(), y)
        E_ols_s[i] = elasticity_row(names, b, i)
        E_map_s[i] = elasticity_row(names, map_fit(X.to_numpy(), y, names, i, s2), i)
    off = ~np.eye(4, dtype=bool)
    print(f"  Short history (52 weeks x 3 regions = {len(short) // 4} rows per SKU). Priors: own N(-2.0, 0.6^2), "
          f"cross N(+0.2, 0.2^2)")
    print(f"  {'estimator':<34}{'RMSE all 16':>12}{'RMSE own (4)':>14}{'RMSE cross (12)':>17}{'max abs error':>15}")
    for nm, M in [("OLS, full model", E_ols_s), ("Bayesian MAP, category priors", E_map_s),
                  ("[ref] OLS, 3 years x 10 regions", E["full"])]:
        err = M - E_TRUE
        print(f"  {nm:<34}{np.sqrt(np.mean(err ** 2)):>12.3f}{np.sqrt(np.mean(np.diag(err) ** 2)):>14.3f}"
              f"{np.sqrt(np.mean(err[off] ** 2)):>17.3f}{np.abs(err).max():>15.2f}")
    return E


# ===================================================================== Part 2 optimisation
def baseline_units():
    """National annual units at current prices, no promo, current distribution (the forecast)."""
    return BASE_UNITS * N_REG * 52 * 1.07    # ~ mean region size and season factor


Q0 = baseline_units()


def demand(p, E):
    return Q0 * np.exp(E @ (np.log(p) - np.log(MRP0)))


def metrics(p_ours, E):
    p = np.r_[p_ours, MRP0[3]]
    q = demand(p, E)
    gp = np.sum((NR_SHARE * p[OURS] - COST_INFL * UNIT_COST[OURS]) * q[OURS])
    tonnes = GRAMS * q / 1e6
    return gp, tonnes[OURS].sum(), tonnes[OURS].sum() / tonnes.sum()


COST_INFL = 1.10       # palm oil and packaging: unit costs up 10% (illustrative)
VOL_FLOOR, SHARE_DROP = 0.97, 0.02
GP0, VOL0, SHARE0 = metrics(MRP0[OURS], E_TRUE)
MAX_UP, MAX_DOWN = 0.16, 0.08
LADDER_PACK = 0.93     # 4-pack Rs/g at most 93% of the single bar
LADDER_ECON = 0.75     # economy bar Rs/g at most 75% of GlowSoap


def constraints_ok(p, E, tol=1e-9):
    gp, vol, sh = metrics(p, E)
    return {"volume": vol >= VOL_FLOOR * VOL0 - tol, "share": sh >= SHARE0 - SHARE_DROP - tol,
            "ladder": (p[1] / 400 <= LADDER_PACK * p[0] / 100 + tol) and (p[2] <= LADDER_ECON * p[0] + tol)}


def price_points(lo, hi, pack):
    """Allowed MRPs: single bars end in 0, 2, 5 or 8; the 4-pack ends in 5 or 9."""
    ends = (5, 9) if pack else (0, 2, 5, 8)
    return [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1) if v % 10 in ends]


def optimise(E, snap=True):
    """Max gross profit s.t. tonnes >= 97% of today, volume share drop <= 1 pt, ladder, price bounds.
    Then snap to allowed MRP points by enumerating the nearby combinations (a tiny MIP)."""
    lo, hi = MRP0[OURS] * (1 - MAX_DOWN), MRP0[OURS] * (1 + MAX_UP)
    vol_base, share_base = metrics(MRP0[OURS], E)[1:]   # the model's own view of today
    cons = [
        {"type": "ineq", "fun": lambda p: metrics(p, E)[1] / vol_base - VOL_FLOOR},
        {"type": "ineq", "fun": lambda p: metrics(p, E)[2] - (share_base - SHARE_DROP)},
        {"type": "ineq", "fun": lambda p: LADDER_PACK * p[0] / 100 - p[1] / 400},
        {"type": "ineq", "fun": lambda p: LADDER_ECON * p[0] - p[2]}]
    res = minimize(lambda p: -metrics(p, E)[0] / 1e7, MRP0[OURS], method="SLSQP",
                   bounds=list(zip(lo, hi)), constraints=cons)
    if not snap:
        return res.x
    best, best_gp = MRP0[OURS].copy(), -np.inf
    grids = [price_points(max(lo[k], res.x[k] * 0.9), min(hi[k], res.x[k] * 1.1), k == 1) for k in range(3)]
    for p in itertools.product(*grids):
        p = np.array(p, float)
        gp, vol, sh = metrics(p, E)
        ok = (vol >= VOL_FLOOR * vol_base and sh >= share_base - SHARE_DROP
              and p[1] / 400 <= LADDER_PACK * p[0] / 100 and p[2] <= LADDER_ECON * p[0])
        if ok and gp > best_gp:
            best, best_gp = p, gp
    return best


def part2(E):
    print(f"\nPart 2: constrained price optimisation for our 3 SKUs (RivalSoap held at Rs {MRP0[3]:.0f})")
    print(f"  unit costs up {COST_INFL - 1:.0%}. Objective: gross profit = (0.70 x MRP - unit cost) x units, per year")
    print(f"  guardrails: our tonnes >= {VOL_FLOOR:.0%} of today, volume share drop <= {SHARE_DROP * 100:.0f} pt, "
          f"4-pack Rs/g <= {LADDER_PACK:.0%} of the bar,\n  PureSoap <= {LADDER_ECON:.0%} of GlowSoap, "
          f"price change -{MAX_DOWN:.0%}..+{MAX_UP:.0%}, MRPs on allowed price points (bars end in 0/2/5/8, 4-pack in 5/9)")
    E_own = np.diag(np.diag(E["full"]))
    E_own[3] = E["full"][3]      # rival reacts to our prices in all plans; only our cross terms dropped
    plans = {"current prices": MRP0[OURS],
             "naive own elasticities": optimise(np.diag(np.diag(E["naive"]))),
             "+promo+season own elasticities": optimise(np.diag(np.diag(E["promo"]))),
             "controlled, own only": optimise(E_own),
             "full matrix, SLSQP (unsnapped)": optimise(E["full"], snap=False),
             "full matrix + price points": optimise(E["full"]),
             "oracle (true matrix)": optimise(E_TRUE)}
    print(f"  {'plan':<32}{'Glow':>6}{'Glow4':>7}{'Pure':>6}{'true GP Rs cr':>15}{'vs today':>10}"
          f"{'tonnes':>9}{'vol share':>11}  guardrails met (truth)")
    for name, p in plans.items():
        gp, vol, sh = metrics(p, E_TRUE)
        ok = constraints_ok(p, E_TRUE)
        bad = [k for k, v in ok.items() if not v]
        print(f"  {name:<32}{p[0]:>6.1f}{p[1]:>7.1f}{p[2]:>6.1f}{gp / 1e7:>15.1f}{gp / GP0 - 1:>+10.1%}"
              f"{vol / VOL0 - 1:>+9.1%}{(sh - SHARE0) * 100:>+9.2f}pt  "
              + ("yes" if not bad else "NO: " + ", ".join(bad)))
    return plans["full matrix + price points"]


# ===================================================================== Part 3 LUP pack
LUP_TRUE = {"gram_elast": 0.35, "price_elast": -1.4, "break_point": 0.18}
LUP_COST_PER_G_OLD, LUP_COST_PER_G_NEW, LUP_PACKAGING = 0.150, 0.190, 0.70
LUP_MAX_PREMIUM = 0.20   # PPA rule: Rs/g of the mini <= 1.2 x the bar


def lup_units_true(price, grams, base=1.0):
    off_point = price not in (5, 10, 15, 20)
    return base * np.exp(LUP_TRUE["gram_elast"] * np.log(grams / 25) + LUP_TRUE["price_elast"] * np.log(price / 10)
                         - LUP_TRUE["break_point"] * off_point)


def make_lup_history(seed=11):
    """GlowSoap mini, Rs 10. Historical downsizing 28g -> 25g rolled out region by region,
    and a Rs 12 pilot in 2 regions for 12 weeks."""
    rng = np.random.default_rng(seed)
    W = 104
    rows = []
    for r in range(N_REG):
        cut = 20 + rng.integers(0, 60)
        grams = np.where(np.arange(W) >= cut, 25.0, 28.0)
        price = np.full(W, 10.0)
        if r in (3, 7):
            price[80:92] = 12.0
        lvl = np.log(150000 * np.exp(rng.normal(0, 0.3)))
        wk = np.arange(W)
        lq = (lvl + season(wk) + 0.002 * wk + np.array([np.log(lup_units_true(p, g)) for p, g in zip(price, grams)])
              + rng.normal(0, 0.06, W))
        rows.append(pd.DataFrame({"region": r, "week": wk, "grams": grams, "price": price,
                                  "units": rng.poisson(np.exp(lq))}))
    return pd.concat(rows, ignore_index=True)


def part3(bar_price):
    h = make_lup_history()
    y = np.log(h["units"].to_numpy())
    X = np.c_[np.log(h["grams"]), (h["price"] == 12).astype(float),
              pd.get_dummies(h["region"], drop_first=True, dtype=float).to_numpy(),
              pd.get_dummies(h["week"], dtype=float).to_numpy()]
    b, se, _ = ols(X, y)
    gam, pil = b[0], b[1]
    true_pil = LUP_TRUE["price_elast"] * np.log(1.2) - LUP_TRUE["break_point"]
    naive_e = -1.80        # the 100g bar's own elasticity, applied to Rs per gram
    print(f"\nPart 3: GlowSoap mini, Rs 10 / 25g. Soap-noodle cost per gram +{LUP_COST_PER_G_NEW / LUP_COST_PER_G_OLD - 1:.0%}."
          f" Raise the price or cut grams?")
    print(f"  two-way FE on {len(h)} region-weeks (staggered 28g->25g downsizing, Rs 12 pilot in 2 regions):")
    print(f"    grammage elasticity of units  est {gam:+.2f} (se {se[0]:.2f})   true {LUP_TRUE['gram_elast']:+.2f}")
    print(f"    Rs 10 -> Rs 12 effect on log units  est {pil:+.2f} (se {se[1]:.2f})   true {true_pil:+.2f}"
          f"   (a 'smooth' elasticity of -1.4 alone would give {LUP_TRUE['price_elast'] * np.log(1.2):+.2f})")
    print(f"    naive rule: units respond only to Rs/g, with the bar's elasticity {naive_e}")
    base_units = 150000 * N_REG * 52 * 1.07
    bar_rs_g = bar_price / 100

    def unit_mult(price, grams, how):
        if how == "true":
            return lup_units_true(price, grams)
        if how == "est":
            return np.exp(gam * np.log(grams / 25) + (pil if price == 12 else 0.0))
        return ((price / grams) / (10 / 25)) ** naive_e

    print(f"  {'option':<22}{'Rs/g':>6}{'vs bar':>8}{'units':>8}{'tonnes':>8}"
          f"{'GP naive':>10}{'GP est':>9}{'GP true':>9}{'ladder':>8}")
    opts = [("absorb: Rs 10 / 25g", 10, 25), ("raise: Rs 12 / 25g", 12, 25),
            ("shrink: Rs 10 / 22g", 10, 22), ("shrink: Rs 10 / 20g", 10, 20)]

    def gp(price, grams, how):
        cost = LUP_COST_PER_G_NEW * grams + LUP_PACKAGING
        return (NR_SHARE * price - cost) * base_units * unit_mult(price, grams, how)

    ref = {how: gp(10, 25, how) for how in ("naive", "est", "true")}
    ref_t = 25 * unit_mult(10, 25, "true")
    for name, p, g in opts:
        u = unit_mult(p, g, "true")
        prem = (p / g) / bar_rs_g - 1
        print(f"  {name:<22}{p / g:>6.3f}{prem:>+8.0%}{u - 1:>+8.0%}{g * u / ref_t - 1:>+8.0%}"
              + "".join(f"{gp(p, g, how) / ref[how]:>{w}.2f}x" for how, w in (("naive", 9), ("est", 8), ("true", 8)))
              + f"{'ok' if prem <= LUP_MAX_PREMIUM else 'breaks':>8}")
    print(f"  units and tonnes are true changes; GP columns = gross profit relative to 'absorb', as predicted by the naive"
          f"\n  Rs/g rule, by the estimated model, and in truth. Ladder rule: the mini may cost at most "
          f"{LUP_MAX_PREMIUM:.0%} more per gram\n  than the 100g bar (Rs {bar_price:.0f} after Part 2 -> Rs {bar_rs_g:.3f}/g)")
    return gam, pil


# ===================================================================== Part 4 switching
def part4(E):
    print("\nPart 4: brand switching and cannibalisation implied by the elasticity matrix")
    p = MRP0.copy()
    for label, M in [("true", E_TRUE), ("full model", E["full"]), ("own-only model", np.diag(np.diag(E["full"])))]:
        p1 = p.copy()
        p1[0] *= 1.10
        dt = GRAMS * (demand(p1, M) - demand(p, M)) / 1e6
        lost = -dt[0]
        print(f"  GlowSoap +10%, {label:<15}: GlowSoap loses {lost:,.0f} t; of that "
              f"{(dt[1] + dt[2]) / lost + 0.0:>4.0%} stays with us (4-pack, PureSoap), {dt[3] / lost + 0.0:>4.0%} goes to RivalSoap, "
              f"{1 - (dt[1] + dt[2] + dt[3]) / lost:>4.0%} leaves (other brands / loose / less use)")
    print()
    for label, M in [("true", E_TRUE), ("full model", E["full"]), ("own-only model", np.diag(np.diag(E["full"])))]:
        p1 = p.copy()
        p1[2] *= 0.90
        q0, q1 = demand(p, M), demand(p1, M)
        dt = GRAMS * (q1 - q0) / 1e6
        gp0 = np.sum((NR_SHARE * p[OURS] - COST_INFL * UNIT_COST[OURS]) * q0[OURS])
        gp1 = np.sum((NR_SHARE * p1[OURS] - COST_INFL * UNIT_COST[OURS]) * q1[OURS])
        # evaluate the GP change on truth too
        q0t, q1t = demand(p, E_TRUE), demand(p1, E_TRUE)
        gpt = np.sum((NR_SHARE * p1[OURS] - COST_INFL * UNIT_COST[OURS]) * q1t[OURS]) - np.sum(
            (NR_SHARE * p[OURS] - COST_INFL * UNIT_COST[OURS]) * q0t[OURS])
        print(f"  PureSoap -10%, {label:<15}: PureSoap +{dt[2]:,.0f} t, cannibalised from GlowSoap + 4-pack "
              f"{-(dt[0] + dt[1]) / dt[2] + 0.0:>4.0%}, net portfolio +{dt[0] + dt[1] + dt[2]:,.0f} t; "
              f"predicted GP change Rs {(gp1 - gp0) / 1e7:+.1f} cr (true Rs {gpt / 1e7:+.1f} cr)")


def main():
    E = part1()
    p_opt = part2(E)
    part3(p_opt[0])
    part4(E)


if __name__ == "__main__":
    main()
