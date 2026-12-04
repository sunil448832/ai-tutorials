"""Trade promotion optimisation: baseline and incremental volume, post-promo dip,
cannibalisation and halo, forward buying, promo ROI, and a promo calendar chosen by
integer programming (NumPy, pandas, SciPy).

Setting  One FMCG company sells three SKUs to four modern-trade accounts (retail chains),
         156 weeks of history. The SKUs are GlowShine shampoo 180 ml (S1), GlowShine
         shampoo 340 ml (S2, the bigger pack of the same brand) and GlowShine conditioner
         180 ml (S3). All numbers are illustrative.
         TRUE sell-out (consumer offtake) is log-linear (SCAN*PRO style):
           log units = account level + trend + season + Diwali + competitor promo
                       + b_depth*depth + b_disp*display          (promo lift)
                       + g1*depth[t-1] + g2*depth[t-2]           (post-promo dip, pantry loading)
                       + c*depth of the sibling SKU               (cannibalisation / halo)
         Shipments (primary sales to the retailer) add FORWARD BUYING: in a promo week the
         retailer buys extra stock at the deal price and orders less in the next 2 weeks.
         Historical promos were run mostly in high-season weeks (Diwali, summer).

Part 1  Baseline + promo model: OLS on log sell-out with seasonality, Diwali, competitor
        and lagged / cross-SKU promo terms. Shows it recovers the true lift, dip,
        cannibalisation and halo coefficients, and the forward-buy rate from shipments.
Part 2  Post-event evaluation of every historical promo: naive pre-vs-post on shipments
        (promo week vs the 4 weeks before) against the model's decomposition and the
        truth. ROI = incremental gross margin / trade spend; break-even is 1.0.
        Plus a rupee waterfall for one typical event.
Part 3  Next year's promo calendar: 4 accounts x 3 SKUs x 52 weeks x 6 promo options,
        chosen with scipy.optimize.milp under a trade budget, max promos per SKU,
        a 3-week gap, no two shampoo packs on promo in the same week, and one display
        slot per account-week. Plans built from naive lifts, from the model and from the
        true parameters (plus "repeat last year's calendar") are all scored under the TRUE
        demand. Then a profit-volume trade-off: add lam x incremental units to the objective
        (a Lagrangian volume target) and watch profit and ROI fall as volume rises.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import contextlib  # noqa: E402
import ctypes  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import Bounds, LinearConstraint, milp  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402

pd.set_option("display.width", 140)

SKUS = ["S1 shampoo 180ml", "S2 shampoo 340ml", "S3 conditioner"]
ACCOUNTS = ["Chain North", "Chain West", "Chain South", "e-grocery"]
NIP = np.array([150.0, 270.0, 160.0])      # net invoice price to the retailer, Rs per unit
COGS = np.array([72.0, 130.0, 76.0])       # cost of goods, Rs per unit
MARGIN = NIP - COGS                        # gross margin at list price, Rs per unit
BASE = np.array([[3000, 1500, 800],        # baseline weekly sell-out, account x SKU (units)
                 [2600, 1400, 700],
                 [2200, 1000, 600],
                 [1200, 900, 500]], float)
DISPLAY_FEE = 30000.0                      # Rs per display slot per account-week (illustrative)
N_HIST, N_PLAN = 156, 52
DIWALI = [44, 52 + 45, 104 + 43, 156 + 44]  # Diwali week moves every year (week index)

# ---- TRUE parameters (log-scale coefficients) ------------------------------------------
TRUE = {
    "depth": np.array([4.0, 3.6, 3.0]),     # lift per unit of discount depth
    "disp": np.array([0.35, 0.30, 0.25]),   # display / feature
    "lag1": np.array([-1.3, -1.5, -0.8]),   # post-promo dip, week t+1 (x depth[t-1])
    "lag2": np.array([-0.6, -0.7, -0.3]),   # post-promo dip, week t+2
    "comp": np.array([-0.15, -0.12, -0.05]),  # competitor brand on promo
}
# cross effects: CROSS[i, j] = effect on SKU i of depth of SKU j's promo (same week)
TRUE_CROSS = np.array([[0.0, -0.9, 0.0],     # S2 promo cannibalises S1
                       [-1.4, 0.0, 0.0],     # S1 promo cannibalises S2 (switch to small pack)
                       [0.7, 0.6, 0.0]])     # shampoo promos give the conditioner a halo
TRUE_FB = 2.0          # forward buy: extra units = FB * depth * baseline week, drawn down over 2 weeks
OPTIONS = [(d, disp) for disp in (0, 1) for d in (0.10, 0.20, 0.30)]
OPT_NAMES = [f"{int(d * 100)}%{' +display' if s else ''}" for d, s in OPTIONS]


def season(t):
    """Shared seasonal shape (log scale): summer/monsoon peak, Diwali bump, 4%/yr trend."""
    t = np.asarray(t, float)
    w = 2 * np.pi * t / 52.18
    s = 0.12 * np.sin(w - 1.2) + 0.05 * np.cos(2 * w) + 0.04 * t / 52.18
    for dw in DIWALI:
        s = s + 0.25 * (t == dw) + 0.12 * (t == dw - 1)
    return s


def log_sellout(P, acc_lvl, t, comp, depth, disp):
    """Expected log sell-out for all accounts x SKUs x weeks under parameters P.
    depth, disp: arrays (A, S, T). Returns (A, S, T)."""
    seas = season(t)[None, None, :]
    lag1 = np.concatenate([np.zeros_like(depth[..., :1]), depth[..., :-1]], -1)
    lag2 = np.concatenate([np.zeros_like(depth[..., :2]), depth[..., :-2]], -1)
    cross = np.einsum("ij,ajt->ait", P["cross"], depth)
    return (acc_lvl[:, :, None] + P.get("seas_scale", 1.0) * seas
            + P["comp"][None, :, None] * comp[:, None, :]
            + P["depth"][None, :, None] * depth + P["disp"][None, :, None] * disp
            + P["lag1"][None, :, None] * lag1 + P["lag2"][None, :, None] * lag2 + cross)


def shipments(sellout, base, depth, fb):
    """Primary sales: sell-out plus forward buy at the deal price, drawn down over 2 weeks."""
    fwd = fb * depth * base
    draw = np.zeros_like(fwd)
    draw[..., 1:] += fwd[..., :-1] / 2
    draw[..., 2:] += fwd[..., :-2] / 2
    return sellout + fwd - draw, fwd


# ===================================================================== data
def schedule_history(rng):
    """Historical promos: ~7 a year for each shampoo, ~4 for conditioner, placed mostly in
    high-season weeks, at least 3 weeks apart. Depth 10/20/30%, display half the time."""
    A, S, T = len(ACCOUNTS), len(SKUS), N_HIST
    depth, disp = np.zeros((A, S, T)), np.zeros((A, S, T))
    seas = season(np.arange(T))
    rate = np.array([0.13, 0.13, 0.08])
    for a in range(A):
        for s in range(S):
            last = -10
            for t in range(T):
                p = rate[s] * np.exp(6 * (seas[t] - seas.mean()))
                if t - last >= 3 and rng.random() < min(p, 0.9):
                    depth[a, s, t] = rng.choice([0.1, 0.2, 0.3], p=[0.3, 0.35, 0.35])
                    disp[a, s, t] = float(rng.random() < 0.5)
                    last = t
    comp = (rng.random((A, T)) < 0.15 + 0.25 * (seas > np.quantile(seas, 0.7))).astype(float)
    return depth, disp, comp


def make_history(seed=11):
    rng = np.random.default_rng(seed)
    depth, disp, comp = schedule_history(rng)
    t = np.arange(N_HIST)
    P = dict(TRUE, cross=TRUE_CROSS)
    acc_lvl = np.log(BASE)
    mu = log_sellout(P, acc_lvl, t, comp, depth, disp)
    sell = np.exp(mu + rng.normal(0, 0.10, mu.shape))
    base_true = np.exp(log_sellout(P, acc_lvl, t, comp, 0 * depth, 0 * disp))
    ship, _ = shipments(sell, base_true, depth, TRUE_FB)
    ship = ship * np.exp(rng.normal(0, 0.08, ship.shape))   # order timing noise
    return dict(t=t, depth=depth, disp=disp, comp=comp, sell=sell, ship=ship, P=P, acc_lvl=acc_lvl)


# ===================================================================== Part 1: model
def design(H, s):
    """Regressors for SKU s, stacked over accounts. Fourier terms + Diwali dummies stand in
    for the (unknown to the analyst) season; the promo terms mirror the true structure."""
    A, T = len(ACCOUNTS), N_HIST
    t = H["t"].astype(float)
    w = 2 * np.pi * t / 52.18
    dw = np.isin(t, DIWALI).astype(float)
    dw1 = np.isin(t + 1, DIWALI).astype(float)
    rows, ys = [], []
    for a in range(A):
        d = H["depth"][a]
        lag1 = np.r_[0, d[s, :-1]]
        lag2 = np.r_[0, 0, d[s, :-2]]
        others = [j for j in range(3) if j != s and (s < 2 and j < 2 or s == 2 and j < 2)]
        cols = [np.eye(A)[a][:, None].repeat(T, 1).T,
                np.c_[t / 52.18, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w), dw, dw1,
                      H["comp"][a], d[s], H["disp"][a, s], lag1, lag2],
                np.stack([d[j] for j in others], 1)]
        rows.append(np.hstack(cols))
        ys.append(np.log(H["sell"][a, s]))
    names = [f"acc{a}" for a in range(A)] + ["trend", "sin1", "cos1", "sin2", "cos2", "diwali",
                                             "pre_diwali", "comp", "depth", "disp", "lag1", "lag2"]
    names += [f"cross{j}" for j in others]
    return np.vstack(rows), np.concatenate(ys), names, others


def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    se = np.sqrt(np.diag(r @ r / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return b, se


def fit_model(H):
    """Fit one log-linear model per SKU; collect the estimated parameter set."""
    est = {k: np.zeros(3) for k in ("depth", "disp", "lag1", "lag2", "comp")}
    se = {k: np.zeros(3) for k in est}
    cross, cross_se = np.zeros((3, 3)), np.zeros((3, 3))
    fitted = {}
    for s in range(3):
        X, y, names, others = design(H, s)
        b, e = ols(X, y)
        for k in est:
            est[k][s], se[k][s] = b[names.index(k)], e[names.index(k)]
        for j in others:
            cross[s, j], cross_se[s, j] = b[names.index(f"cross{j}")], e[names.index(f"cross{j}")]
        fitted[s] = (b, names)
    est["cross"] = cross
    return est, se, cross_se, fitted


def model_base_log(fitted, s, a, t):
    """Model baseline (no promo, no competitor) log sell-out for SKU s, account a, weeks t."""
    b, names = fitted[s]
    t = np.asarray(t, float)
    w = 2 * np.pi * t / 52.18
    x = dict(trend=t / 52.18, sin1=np.sin(w), cos1=np.cos(w), sin2=np.sin(2 * w), cos2=np.cos(2 * w),
             diwali=np.isin(t, DIWALI).astype(float), pre_diwali=np.isin(t + 1, DIWALI).astype(float))
    out = b[names.index(f"acc{a}")] + sum(b[names.index(k)] * v for k, v in x.items())
    return out


def part1(H):
    A = len(ACCOUNTS)
    n_promo = int((H["depth"] > 0).sum())
    print(f"Part 1: {A} accounts x {len(SKUS)} SKUs x {N_HIST} weeks = {A * 3 * N_HIST} rows, "
          f"{n_promo} historical promo events")
    seas = season(H["t"])
    hi = seas > np.median(seas)
    share_hi = (H["depth"] > 0)[:, :, hi].sum() / n_promo
    print(f"  share of promos run in above-median-season weeks: {share_hi:.0%} (promos chase the season)")
    est, se, cse, fitted = fit_model(H)
    print(f"  {'coefficient (log scale)':<40}" + "".join(f"{n[:2]:>14}{'':>10}" for n in SKUS))
    print(f"  {'':<40}" + "".join(f"{'true':>8}{'est':>8}{'se':>6}" + "  " for _ in SKUS))
    labels = [("depth", "promo lift per unit depth"), ("disp", "display / feature (0/1)"),
              ("lag1", "dip week t+1"), ("lag2", "dip week t+2"), ("comp", "competitor promo (0/1)")]
    for k, lab in labels:
        print(f"  {lab:<40}" + "".join(f"{TRUE[k][s]:>8.2f}{est[k][s]:>8.2f}{se[k][s]:>6.2f}  "
                                       for s in range(3)))
    cross_lab = [(0, 1, "S1 <- S2 promo (cannibalisation)"), (1, 0, "S2 <- S1 promo (cannibalisation)"),
                 (2, 0, "S3 <- S1 promo (halo)"), (2, 1, "S3 <- S2 promo (halo)")]
    for i, j, lab in cross_lab:
        print(f"  {lab:<40}true {TRUE_CROSS[i, j]:>6.2f}   est {est['cross'][i, j]:>6.2f}  (se {cse[i, j]:.2f})")

    # forward buy rate from shipments vs sell-out in promo weeks
    num, den = 0.0, 0.0
    for a in range(A):
        for s in range(3):
            pw = H["depth"][a, s] > 0
            base_hat = np.exp(model_base_log(fitted, s, a, H["t"]))
            num += (H["ship"][a, s, pw] - H["sell"][a, s, pw]).sum()
            den += (H["depth"][a, s, pw] * base_hat[pw]).sum()
    fb_hat = num / den
    print(f"  forward-buy rate (extra shipped units per unit depth per baseline week): "
          f"true {TRUE_FB:.2f}, est {fb_hat:.2f}")
    print("  -> at 30% depth the retailer ships ~0.6 extra baseline weeks at the deal price "
          "and sells them later at full price")
    est["fb"] = fb_hat
    return est, fitted


# ===================================================================== Part 2: event evaluation
def event_effects(P, acc_lvl_or_base, H, a, s, t0, fb, use_model_base=None):
    """Effect of removing ONE event (account a, SKU s, week t0) on sell-out of all SKUs over
    weeks t0..t0+2. Returns dict of unit effects and trade spend components."""
    T = N_HIST
    depth, disp, comp = H["depth"][a:a + 1], H["disp"][a:a + 1], H["comp"][a:a + 1]
    d0, s0 = depth.copy(), disp.copy()
    d0[0, s, t0], s0[0, s, t0] = 0.0, 0.0
    if use_model_base is None:
        lvl = acc_lvl_or_base[a:a + 1]
        mu1 = log_sellout(P, lvl, H["t"], comp, depth, disp)
        mu0 = log_sellout(P, lvl, H["t"], comp, d0, s0)
        base_s = np.exp(log_sellout(P, lvl, H["t"], comp, 0 * depth, 0 * disp))[0, s, t0]
    else:   # model: baseline from the fitted per-SKU regressions
        bl = np.stack([use_model_base(j, a, H["t"]) for j in range(3)])[None]
        Pm = dict(P, seas_scale=0.0)
        mu1 = bl + log_sellout(Pm, np.zeros((1, 3)), H["t"], comp, depth, disp)
        mu0 = bl + log_sellout(Pm, np.zeros((1, 3)), H["t"], comp, d0, s0)
        base_s = np.exp(bl[0, s, t0] + P["comp"][s] * comp[0, t0])
    y1, y0 = np.exp(mu1[0]), np.exp(mu0[0])
    win = slice(t0, min(t0 + 3, T))
    diff = (y1 - y0)[:, win]
    d = depth[0, s, t0]
    out = dict(lift=diff[s, 0], dip=diff[s, 1:].sum(), cannib=0.0, halo=0.0,
               promo_units=y1[s, t0], base_units=y0[s, t0], fwd=fb * d * base_s, depth=d,
               disp=disp[0, s, t0])
    for j in range(3):
        if j == s:
            continue
        v = diff[j].sum()
        if j < 2 and s < 2:
            out["cannib"] += v
        else:
            out["halo"] += v
    out["inc_margin"] = MARGIN[s] * (out["lift"] + out["dip"]) + sum(
        MARGIN[j] * diff[j].sum() for j in range(3) if j != s)
    out["spend"] = d * NIP[s] * (out["promo_units"] + out["fwd"]) + DISPLAY_FEE * out["disp"]
    return out


def part2(H, est, fitted):
    A, T = len(ACCOUNTS), N_HIST
    Ptrue = H["P"]
    rows = []
    for a in range(A):
        for s in range(3):
            for t0 in np.flatnonzero(H["depth"][a, s] > 0):
                if t0 < 4 or t0 > T - 3:
                    continue
                d, dp = H["depth"][a, s, t0], H["disp"][a, s, t0]
                tr = event_effects(Ptrue, H["acc_lvl"], H, a, s, t0, TRUE_FB)
                mo = event_effects(est, None, H, a, s, t0, est["fb"],
                                   use_model_base=lambda j, aa, tt: model_base_log(fitted, j, aa, tt))
                # naive: shipments in promo week vs average of the 4 weeks before
                pre = H["ship"][a, s, t0 - 4:t0].mean()
                naive_inc = H["ship"][a, s, t0] - pre
                actual_spend = d * NIP[s] * H["ship"][a, s, t0] + DISPLAY_FEE * dp
                rows.append(dict(acc=a, sku=s, t=t0, opt=OPT_NAMES[OPTIONS.index((round(d, 2), int(dp)))],
                                 depth=d, disp=dp, spend=actual_spend,
                                 naive_lift=naive_inc / pre, naive_margin=MARGIN[s] * naive_inc,
                                 true_lift=tr["lift"] / tr["base_units"],
                                 true_lift_u=tr["lift"], true_net_u=tr["lift"] + tr["dip"] + tr["cannib"] + tr["halo"],
                                 true_margin=tr["inc_margin"],
                                 model_lift=mo["lift"] / mo["base_units"],
                                 model_lift_u=mo["lift"], model_net_u=mo["lift"] + mo["dip"] + mo["cannib"] + mo["halo"],
                                 model_margin=mo["inc_margin"], tr=tr))
    E = pd.DataFrame(rows)
    print(f"\nPart 2: post-event evaluation of {len(E)} historical promos (shampoo + conditioner)")
    print("  lift = promo-week units / baseline - 1 (mean over events); kept = share of the promo-week lift left")
    print("  after the dip, cannibalisation and halo (net incremental units / promo-week incremental units)")
    print("  ROI = incremental gross margin / trade spend (discount on all units shipped + display fee); break-even 1.0")
    g = E.groupby("opt", sort=False)
    tab = pd.DataFrame({
        "events": g.size(),
        "naive lift": g.naive_lift.mean(),
        "true lift": g.true_lift.mean(),
        "model lift": g.model_lift.mean(),
        "kept true": g.true_net_u.sum() / g.true_lift_u.sum(),
        "kept model": g.model_net_u.sum() / g.model_lift_u.sum(),
        "ROI naive": g.naive_margin.sum() / g.spend.sum(),
        "ROI true": g.true_margin.sum() / g.spend.sum(),
        "ROI model": g.model_margin.sum() / g.spend.sum(),
    }).reindex(OPT_NAMES)
    print(tab.to_string(float_format=lambda v: f"{v:.2f}").replace("\n", "\n  ").join(["  ", ""]))
    tot = E.spend.sum()
    print(f"  all events: trade spend Rs {tot / 1e7:.2f} cr | ROI naive {E.naive_margin.sum() / tot:.2f}, "
          f"true {E.true_margin.sum() / tot:.2f}, model {E.model_margin.sum() / tot:.2f}")
    print(f"  events that truly paid back (ROI>1): {(E.true_margin > E.spend).mean():.0%}; "
          f"naive says {(E.naive_margin > E.spend).mean():.0%}, model says {(E.model_margin > E.spend).mean():.0%}")
    c_n = np.corrcoef(E.naive_margin / E.spend, E.true_margin / E.spend)[0, 1]
    c_m = np.corrcoef(E.model_margin / E.spend, E.true_margin / E.spend)[0, 1]
    print(f"  event-level correlation of ROI with the truth: naive {c_n:.2f}, model {c_m:.2f}")

    # waterfall for an average S1 20% + display event at Chain North
    sel = E[(E.sku == 0) & (E.opt == "20% +display")]
    tr = pd.DataFrame(list(sel.tr)).mean()
    d = 0.2
    print(f"\n  Waterfall, average true S1 '20% +display' event ({len(sel)} events), units then Rs:")
    print(f"    baseline S1 units in promo week          {tr.base_units:>10,.0f}")
    print(f"    + promo-week lift (S1)                   {tr.lift:>+10,.0f}")
    print(f"    + post-promo dip, weeks t+1..t+2 (S1)    {tr.dip:>+10,.0f}")
    print(f"    + cannibalisation of S2 (340 ml)         {tr.cannib:>+10,.0f}")
    print(f"    + halo on S3 (conditioner)               {tr.halo:>+10,.0f}")
    net_u = tr.lift + tr.dip + tr.cannib + tr.halo
    print(f"    = net incremental consumer units         {net_u:>+10,.0f}   "
          f"({net_u / tr.lift:.0%} of the promo-week lift)")
    print(f"    forward-bought units (shipped at deal)   {tr.fwd:>10,.0f}")
    sp_base = d * NIP[0] * tr.base_units
    sp_inc = d * NIP[0] * tr.lift
    sp_fwd = d * NIP[0] * tr.fwd
    print(f"    incremental gross margin, all SKUs       Rs {tr.inc_margin:>10,.0f}")
    print(f"    - discount on baseline units             Rs {-sp_base:>10,.0f}")
    print(f"    - discount on incremental units          Rs {-sp_inc:>10,.0f}")
    print(f"    - discount on forward-bought units       Rs {-sp_fwd:>10,.0f}")
    print(f"    - display fee                            Rs {-DISPLAY_FEE:>10,.0f}")
    print(f"    = net profit of the event                Rs {tr.inc_margin - tr.spend:>10,.0f}   "
          f"(ROI {tr.inc_margin / tr.spend:.2f})")
    return E


# ===================================================================== Part 3: calendar MILP
def option_values(P, base, fb, a, s, t, d, dp):
    """Planner's value of ONE event (additive approximation): incremental margin over
    t..t+2 for all SKUs, and trade spend. base: (A, S, Tplan) baseline sell-out."""
    Tp = base.shape[2]
    lift = base[a, s, t] * (np.exp(P["depth"][s] * d + P["disp"][s] * dp) - 1)
    m, vol = MARGIN[s] * lift, lift
    for k, g in ((1, P["lag1"][s]), (2, P["lag2"][s])):
        if t + k < Tp:
            u = base[a, s, t + k] * (np.exp(g * d) - 1)
            m, vol = m + MARGIN[s] * u, vol + u
    for j in range(3):
        if j != s and P["cross"][j, s] != 0:
            u = base[a, j, t] * (np.exp(P["cross"][j, s] * d) - 1)
            m, vol = m + MARGIN[j] * u, vol + u
    spend = d * NIP[s] * (base[a, s, t] + lift + fb * d * base[a, s, t]) + DISPLAY_FEE * dp
    return m, spend, vol


@contextlib.contextmanager
def quiet_stdout():
    """Some HiGHS builds print a debug line from C++ during MIP solves; silence fd 1."""
    sys.stdout.flush()
    saved, devnull = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    try:
        yield
    finally:
        try:
            ctypes.CDLL(None).fflush(None)   # flush C-level buffers while fd 1 still points to devnull
        except (OSError, AttributeError):
            pass
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


def solve_calendar(vals, spend, budget, max_per_sku, time_limit=10.0):
    """vals, spend: (A, S, T, O). Binary x[a,s,t,o]. Maximise sum (vals - spend) x subject to
    the budget, frequency, gap, sibling and display-slot constraints."""
    A, S, T, O = vals.shape
    n = vals.size
    idx = np.arange(n).reshape(A, S, T, O)
    c = -(vals - spend).ravel()
    rows, cols, data, lo, hi = [], [], [], [], []
    r = 0

    def add(var_ids, ub, coef=None):
        nonlocal r
        var_ids = np.asarray(var_ids).ravel()
        rows.extend([r] * len(var_ids))
        cols.extend(var_ids.tolist())
        data.extend(np.ones(len(var_ids)).tolist() if coef is None else np.asarray(coef).ravel().tolist())
        lo.append(-np.inf)
        hi.append(ub)
        r += 1

    for a in range(A):
        for s in range(S):
            add(idx[a, s], max_per_sku[s])                   # frequency cap per SKU-account
            for t in range(T):
                add(idx[a, s, t:t + 3], 1)                    # 3-week gap (also one option/week)
        for t in range(T):
            add(idx[a, 0:2, t], 1)                           # shampoo packs not on promo together
            add(idx[a, :, t, 3:], 1)                         # one display slot per account-week
    add(idx, budget, spend.ravel())                          # trade budget
    Amat = coo_matrix((data, (rows, cols)), shape=(r, n)).tocsr()
    with quiet_stdout():
        res = milp(c, constraints=LinearConstraint(Amat, lo, hi), integrality=np.ones(n),
                   bounds=Bounds(0, 1), options=dict(time_limit=time_limit, mip_rel_gap=2e-3))
    x = np.round(res.x).reshape(A, S, T, O)
    return x, -res.fun, res


def plan_to_arrays(x):
    d = np.array([o[0] for o in OPTIONS])
    dp = np.array([o[1] for o in OPTIONS], float)
    return (x * d).sum(-1), (x * dp).sum(-1)


def score_true(depth, disp, H):
    """Score a plan for the plan year under the TRUE model (expected values, competitor
    promos assumed absent). Returns incremental profit, spend, inc margin, inc units."""
    t = np.arange(N_HIST, N_HIST + N_PLAN)
    A = len(ACCOUNTS)
    comp = np.zeros((A, N_PLAN))
    P = H["P"]
    y1 = np.exp(log_sellout(P, H["acc_lvl"], t, comp, depth, disp))
    y0 = np.exp(log_sellout(P, H["acc_lvl"], t, comp, 0 * depth, 0 * disp))
    _, fwd = shipments(y1, y0, depth, TRUE_FB)
    inc_m = ((y1 - y0) * MARGIN[None, :, None]).sum()
    spend = (depth * NIP[None, :, None] * (y1 + fwd)).sum() + DISPLAY_FEE * disp.sum()
    return inc_m - spend, spend, inc_m, (y1 - y0).sum(), y0


def part3(H, est, fitted, E):
    A, S, T, O = len(ACCOUNTS), 3, N_PLAN, len(OPTIONS)
    t = np.arange(N_HIST, N_HIST + T)
    _, _, _, _, base_true = score_true(np.zeros((A, S, T)), np.zeros((A, S, T)), H)
    base_model = np.exp(np.stack([np.stack([model_base_log(fitted, s, a, t) for s in range(S)])
                                  for a in range(A)]))
    budget = 0.8e7          # Rs 80 lakh of trade spend for the year across the 4 accounts
    max_per = [8, 8, 6]
    print(f"\nPart 3: next year's promo calendar, {A} accounts x {S} SKUs x {T} weeks x {O} options "
          f"= {A * S * T * O} binary variables")
    print(f"  maximise incremental profit s.t. trade budget Rs {budget / 1e5:.0f} lakh,")
    print(f"  max {max_per} promos per SKU-account (S1, S2, S3), 3-week gap, "
          "no S1+S2 same week, 1 display slot per account-week")
    print(f"  baseline forecast error (model vs true, plan year): "
          f"{np.abs(base_model - base_true).sum() / base_true.sum():.1%} WAPE")

    # naive planner: lift by option from pre-vs-post on shipments, no dip / cannibalisation / forward buy
    nl = E.groupby("opt").naive_lift.mean().reindex(OPT_NAMES).values
    plans, timings = {}, {}
    for name in ["naive pre-vs-post lifts", "model (this tutorial)", "oracle (true parameters)"]:
        vals, spend, vol = np.zeros((A, S, T, O)), np.zeros((A, S, T, O)), np.zeros((A, S, T, O))
        for a in range(A):
            for s in range(S):
                for tt in range(T):
                    for o, (d, dp) in enumerate(OPTIONS):
                        if name.startswith("naive"):
                            b = base_model[a, s, tt]
                            vals[a, s, tt, o] = MARGIN[s] * b * nl[o]
                            vol[a, s, tt, o] = b * nl[o]
                            spend[a, s, tt, o] = d * NIP[s] * b * (1 + nl[o]) + DISPLAY_FEE * dp
                        elif name.startswith("model"):
                            vals[a, s, tt, o], spend[a, s, tt, o], vol[a, s, tt, o] = option_values(
                                est, base_model, est["fb"], a, s, tt, d, dp)
                        else:
                            vals[a, s, tt, o], spend[a, s, tt, o], vol[a, s, tt, o] = option_values(
                                H["P"], base_true, TRUE_FB, a, s, tt, d, dp)
        t0 = time.time()
        x, _, _ = solve_calendar(vals, spend, budget, max_per)
        timings[name] = time.time() - t0
        plans[name] = (x, ((vals - spend) * x).sum(), (x * spend).sum(), (x * vol).sum())
        if name.startswith("model"):
            model_inputs = (vals, spend, vol)

    # "last year again": repeat last year's historical calendar
    ly_d = H["depth"][:, :, N_HIST - 52:N_HIST]
    ly_s = H["disp"][:, :, N_HIST - 52:N_HIST]

    print("  money in Rs lakh, volume in '000 units; 'plan' = what the planner's own estimates promised,")
    print("  'true' = the same calendar scored on true demand (expected values, vs a no-promo year)")
    print(f"  {'':<27}{'':>7}{'avg':>6}{'':>6}{'spend':>14}{'net inc. units':>16}{'profit':>14}{'true':>6}")
    print(f"  {'plan':<27}{'events':>7}{'depth':>6}{'displ':>6}{'plan':>7}{'true':>7}"
          f"{'plan':>8}{'true':>8}{'plan':>7}{'true':>7}{'ROI':>6}")
    allp = [("last year's calendar again", ly_d, ly_s, None)]
    order = ["naive pre-vs-post lifts", "model (this tutorial)", "oracle (true parameters)"]
    for name in order:
        d, dp = plan_to_arrays(plans[name][0])
        allp.append((name, d, dp, plans[name][1:]))
    summary = {}
    for name, d, dp, pl in allp:
        prof, sp, inc_m, inc_u, _ = score_true(d, dp, H)
        summary[name] = prof
        pp, ps, pv = (np.nan,) * 3 if pl is None else pl
        f = (lambda v, k, w: f"{'-':>{w}}" if np.isnan(v) else f"{v / k:>{w}.1f}")
        print(f"  {name:<27}{int((d > 0).sum()):>7}{d[d > 0].mean():>6.0%}{int(dp.sum()):>6}"
              f"{f(ps, 1e5, 7)}{sp / 1e5:>7.1f}{f(pv, 1e3, 8)}{inc_u / 1e3:>8.1f}"
              f"{f(pp, 1e5, 7)}{prof / 1e5:>7.1f}{inc_m / sp:>6.2f}")
    xm = plans["model (this tutorial)"][0]
    mix = xm.sum((0, 1, 2))
    print("  model plan, events by option: " + ", ".join(f"{n} {int(m)}" for n, m in zip(OPT_NAMES, mix)))
    by_sku = xm.sum((0, 2, 3))
    print("  model plan, events by SKU: " + ", ".join(f"{SKUS[s][:2]} {int(by_sku[s])}" for s in range(S)))
    dw = DIWALI[3] - N_HIST
    on_dw = xm[:, :, dw - 1:dw + 1].sum()
    print(f"  model plan puts {int(on_dw)} of its {int(xm.sum())} events in Diwali week or the week before "
          f"(plan-year week {dw})")
    print(f"  model plan captures {summary['model (this tutorial)'] / summary['oracle (true parameters)']:.0%} "
          f"of the oracle's true profit; MILP solve times: "
          + ", ".join(f"{k.split()[0]} {v:.1f}s" for k, v in timings.items()))

    # profit-volume frontier: how much profit each extra lakh of volume costs

    # profit-volume trade-off: sales also wants volume (share). Give each net incremental unit a
    # value lam in the objective (a Lagrangian volume target) and re-solve.
    big = 1.5e7
    print(f"\n  Profit-volume trade-off: objective = profit + lam x net incremental units "
          f"(model MILP, budget raised to Rs {big / 1e5:.0f} lakh, scored on true demand)")
    print(f"  {'value per extra unit (Rs)':<28}{'true inc. units':>16}{'true spend':>12}{'true profit':>13}"
          f"{'true ROI':>9}")
    vals, spend, vol = model_inputs
    for lam in (0.0, 10.0, 15.0, 30.0):
        x, _, _ = solve_calendar(vals + lam * vol, spend, big, max_per)
        d, dp = plan_to_arrays(x)
        prof, sp, inc_m, inc_u, _ = score_true(d, dp, H)
        print(f"  {lam:<28.0f}{inc_u / 1e3:>15.1f}k{sp / 1e5:>12.1f}{prof / 1e5:>13.1f}{inc_m / sp:>9.2f}")


def main():
    t0 = time.time()
    H = make_history()
    est, fitted = part1(H)
    E = part2(H, est, fitted)
    part3(H, est, fitted, E)
    print(f"\nTotal runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
