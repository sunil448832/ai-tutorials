"""FMCG business review on synthetic data: why topline growth % misleads (NumPy, pandas).

The question a sales head asks every quarter: "Q3 FY26 (Oct-Dec 2025) primary sales are
up double digits. Are we winning?" We build an invoice-level dataset for one company with
two brands (GlowWash shampoo, GlowSoap soap; 42 SKUs) selling through distributors to 6,000
outlets, and answer the question by decomposition instead of a single growth %.

The simulation injects KNOWN causes, so each step can be checked against the truth:
  - list price +6% on shampoo bottles, +8% on soap 100 g / 4-pack (from Apr 2025)
  - grammage cut on the price-point packs at the same rupee price: Rs 2 sachet 6.0 -> 5.5 ml,
    Rs 10 soap 45 -> 41 g (from Apr 2025)
  - urban shoppers trading up to large packs; modern trade growing faster
  - a distributor change in East-zone rural: 40% of its outlets unbilled Sep-Nov 2025
  - quarter-end pipeline loading of distributors, extra hard in Dec 2025 (annual target)
  - outlets won by a Diwali-2024 trade scheme churn far faster than normal outlets
  - competitors grow faster than us, so market share falls

Part 1  Headline vs reality: primary vs secondary vs consumer offtake, distributor stock days
Part 2  Value growth bridge: volume, price (list price vs grammage), mix (in kg and in packs)
Part 3  KPI tree: outlets billed x bills per outlet x lines per bill x value per line, by segment
Part 4  Retail audit: numeric vs weighted distribution, market share (sample vs census truth)
Part 5  ABC / Pareto of SKUs
Part 6  Outlet cohort retention (Diwali-scheme cohort vs the rest), monthly churn vs truth
Part 7  Root cause: where did the tonnes go? and the answer for the business review
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small arrays: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

pd.set_option("display.width", 120)

# ===================================================================== known truth (illustrative)
MONTHS = pd.period_range("2024-01", "2025-12", freq="M")       # t = 0..23
T = len(MONTHS)
Q_LY = [9, 10, 11]           # Oct-Dec 2024 = Q3 FY25
Q_TY = [21, 22, 23]          # Oct-Dec 2025 = Q3 FY26
T_PRICE = 15                 # Apr 2025: price increase and grammage cut
LIST_PRICE_UP = {"bottle": 0.06, "bar": 0.08}
ELASTICITY = -0.5            # unit response of bottles / bars to their list price increase
GRAMMAGE = {"sachet": (6.0, 5.5), "bar10": (45.0, 41.0)}
EAST_OUT = {20: 0.40, 21: 0.40, 22: 0.40, 23: 0.15}           # share of East-rural outlets unbilled
STOCK_DAYS_NORMAL, STOCK_DAYS_QEND, STOCK_DAYS_DEC25 = 20.0, 25.0, 33.0
HAZARD = {"pre-2024": 0.006, "normal": 0.025, "scheme": 0.09}  # monthly churn (scheme: first 6 m)
OUR_VOL_TREND, COMP_VALUE_TREND = 0.0, 0.14                   # per year

SEGMENTS = ["rural GT", "urban GT", "urban MT"]
ZONES = ["North", "South", "East", "West"]

# SKUs: (brand, pack, ml or g, base price Rs, price group)
PACKS = {
    "shampoo": [("sachet Rs2", 6.0, 2.0, "sachet"), ("80 ml", 80.0, 60.0, "bottle"),
                ("180 ml", 180.0, 130.0, "bottle"), ("340 ml", 340.0, 230.0, "bottle"),
                ("650 ml", 650.0, 420.0, "bottle")],
    "soap": [("Rs10 bar", 45.0, 10.0, "bar10"), ("100 g", 100.0, 38.0, "bar"),
             ("4x100 g", 400.0, 140.0, "bar")],
}
VARIANTS = {"shampoo": ["Anti-dandruff", "Smooth", "Herbal", "Strong Roots", "Onion", "Kids"],
            "soap": ["Classic", "Lime", "Sandal", "Neem"]}
# value preference by segment for each pack (rows follow PACKS order: 5 shampoo, 3 soap)
PACK_PREF = {
    "rural GT": [0.40, 0.12, 0.04, 0.01, 0.003, 0.25, 0.15, 0.03],
    "urban GT": [0.14, 0.15, 0.17, 0.08, 0.03, 0.12, 0.21, 0.10],
    "urban MT": [0.01, 0.05, 0.16, 0.20, 0.16, 0.02, 0.15, 0.25],
}
LARGE = {"340 ml", "650 ml", "4x100 g"}


def make_skus():
    rows = []
    for brand, packs in PACKS.items():
        pop = 1.0 / np.arange(1, len(VARIANTS[brand]) + 1) ** 1.3       # Zipf-like variants
        pop /= pop.sum()
        for v, var in enumerate(VARIANTS[brand]):
            for k, (pack, size, price, grp) in enumerate(packs):
                rows.append(dict(brand="GlowWash" if brand == "shampoo" else "GlowSoap",
                                 sku=f"{'GW' if brand == 'shampoo' else 'GS'} {var} {pack}",
                                 pack=pack, size0=size, price0=price, grp=grp, var_pop=pop[v],
                                 pack_idx=k + (0 if brand == "shampoo" else 5)))
    return pd.DataFrame(rows)


def sku_price_size(skus):
    """Per SKU x month list price (Rs/pack) and pack size (ml or g)."""
    price = np.repeat(skus.price0.values[:, None], T, 1).astype(float)
    size = np.repeat(skus.size0.values[:, None], T, 1).astype(float)
    for grp, up in LIST_PRICE_UP.items():
        price[(skus.grp == grp).values, T_PRICE:] *= 1 + up
    for grp, (old, new) in GRAMMAGE.items():
        size[(skus.grp == grp).values, T_PRICE:] = new
    return price, size


# ===================================================================== data generation
def make_data(seed=11):
    rng = np.random.default_rng(seed)
    skus = make_skus()
    price, size = sku_price_size(skus)
    K = len(skus)

    # --- outlet universe
    N = 10000
    zone = rng.choice(4, N, p=[0.28, 0.24, 0.22, 0.26])
    urban = rng.random(N) < 0.40
    seg = np.where(urban, np.where(rng.random(N) < 0.08, 2, 1), 0)
    cat_size = np.array([5000.0, 11000.0, 70000.0])[seg] * rng.lognormal(0, 0.6, N)  # Rs/month
    our_share = np.clip(rng.beta(6, 12, N), 0.05, 0.7)          # our share where we are billed

    # --- acquisition month and churn (cohorts)
    acq = np.full(N, 99)                                         # 99 = never acquired
    pre = rng.random(N) < np.array([0.50, 0.70, 0.95])[seg]
    acq[pre] = -1
    pool = np.flatnonzero(~pre)
    rng.shuffle(pool)
    pos = 0
    for t in range(T):
        n_new = int(N * (0.040 if t in (9, 10) else 0.012))     # Diwali-2024 scheme: Oct, Nov 2024
        acq[pool[pos:pos + n_new]] = t
        pos += n_new
    cohort = np.where(acq == -1, "pre-2024", np.where(np.isin(acq, [9, 10]), "scheme", "normal"))
    churn = np.full(N, 999)
    for i in np.flatnonzero((acq < 99) & (seg != 2)):               # MT stores do not churn here
        start = max(acq[i], 0)
        for t in range(start + (acq[i] >= 0), T):                # can churn from the month after
            h = HAZARD[cohort[i]] if not (cohort[i] == "scheme" and t - acq[i] > 6) else HAZARD["normal"]
            if rng.random() < h:
                churn[i] = t
                break
    tt = np.arange(T)
    alive = (acq[:, None] <= tt[None, :]) & (tt[None, :] < churn[:, None])
    # East-rural distributor change: outlets unbilled for a while
    east_rural = (zone == 2) & (seg == 0)
    u_out = rng.random(N)
    billed = alive.copy()
    for t, frac in EAST_OUT.items():
        billed[east_rural & (u_out < frac), t] = False

    # --- seasonality: Diwali in Nov 2024, Oct 2025 (shift between months, not quarters)
    season = np.ones(T)
    season[[9, 10]] = [1.05, 1.18]
    season[[20, 21]] = [1.05, 1.18]
    season[[5, 6, 17, 18]] = 0.95                                   # monsoon dip
    our_trend = (1 + OUR_VOL_TREND) ** (tt / 12)
    mt_extra = np.where(seg == 2, 1.08, 1.0)[:, None] ** (tt[None, :] / 12)

    # pack preference by segment and month: urban trades up to large packs over time
    pref = np.zeros((3, T, K))
    for s, name in enumerate(SEGMENTS):
        w = np.array(PACK_PREF[name])[skus.pack_idx.values] * skus.var_pop.values
        for t in range(T):
            up = 1 + (0.40 if s > 0 else 0.0) * t / 12
            pref[s, t] = w * np.where(skus.pack.isin(LARGE).values, up, 1.0)
    pref /= pref.sum(2, keepdims=True)
    cum = pref.cumsum(2)

    # unit response to list-price increase (grammage cut: same rupee price, same packs bought)
    resp = (price / skus.price0.values[:, None]) ** ELASTICITY

    # --- outlet-month demand at base prices (Rs), then bills and lines
    o_idx, t_idx = np.nonzero(billed)
    W = (cat_size[o_idx] * our_share[o_idx] * season[t_idx] * our_trend[t_idx]
         * mt_extra[o_idx, t_idx] * rng.lognormal(0, 0.15, len(o_idx)))
    s_om = seg[o_idx]
    bills = 1 + rng.poisson(np.array([1.0, 2.0, 3.0])[s_om])
    b_om = np.repeat(np.arange(len(o_idx)), bills)
    lines = 1 + rng.poisson(np.array([1.6, 3.0, 8.0])[s_om[b_om]])
    l_om = np.repeat(b_om, lines)
    l_bill = np.repeat(np.arange(len(b_om)), lines)
    u = rng.random(len(l_om))
    k_line = (u[:, None] > cum[s_om[l_om], t_idx[l_om], :]).sum(1)
    k_line = np.minimum(k_line, K - 1)
    # split each outlet-month's demand across its lines (weights ~ typical line size)
    wgt = rng.gamma(2.0, 1.0, len(l_om))
    tot = np.bincount(l_om, wgt, len(o_idx))
    val_base = W[l_om] * wgt / tot[l_om]
    units = np.maximum(1, rng.poisson(val_base / skus.price0.values[k_line]
                                      * resp[k_line, t_idx[l_om]]))
    p_line = price[k_line, t_idx[l_om]]
    inv = pd.DataFrame({
        "outlet": o_idx[l_om], "t": t_idx[l_om], "bill": l_bill, "sku": k_line,
        "units": units, "value": units * p_line,
        "kg": units * size[k_line, t_idx[l_om]] / 1000.0,            # ml ~ g for volume in tonnes
    })
    outlets = pd.DataFrame({"zone": np.array(ZONES)[zone], "seg": np.array(SEGMENTS)[seg],
                            "cat_size": cat_size, "acq": acq, "cohort": cohort})

    # --- competitor sales in every universe outlet (for the retail audit)
    comp = (cat_size[:, None] * 0.75 * season[None, :] * (1 + COMP_VALUE_TREND) ** (tt[None, :] / 12)
            * rng.lognormal(0, 0.15, (N, T)))
    return skus, outlets, inv, comp, billed


# ===================================================================== helpers
def q(df, ts):
    return df[df.t.isin(ts)]


def gr(a, b):
    return b / a - 1


def pct(x):
    return f"{x:+.1%}"


def cr(x):
    return x / 1e7      # rupees -> crore


# ===================================================================== Part 1
def part1(inv, outlets):
    sec = inv.groupby("t").value.sum().values                          # secondary (DMS)
    # distributors hold stock = days of cover x next month's secondary (they know the plan)
    days = np.full(T, STOCK_DAYS_NORMAL)
    days[[2, 5, 8, 11, 14, 17, 20]] = STOCK_DAYS_QEND                    # quarter-end months
    days[23] = STOCK_DAYS_DEC25
    nxt = np.r_[sec[1:], sec[-1] * 1.0]
    stock = days / 30 * nxt
    stock0 = STOCK_DAYS_NORMAL / 30 * sec[0]
    prim = sec + np.diff(np.r_[stock0, stock])
    est_days = stock / nxt * 30                                         # from DMS stock / plan

    print("Part 1: headline vs reality, Q3 FY26 (Oct-Dec 2025) vs Q3 FY25, value in Rs crore")
    print(f"  {'sales measure':<36}{'Q3 FY25':>9}{'Q3 FY26':>9}{'growth':>9}")
    for name, s in [("primary (company -> distributor)", prim), ("secondary (distributor -> outlet)", sec)]:
        a, b = s[Q_LY].sum(), s[Q_TY].sum()
        print(f"  {name:<36}{cr(a):>9.2f}{cr(b):>9.2f}{pct(gr(a, b)):>9}")
    print("  distributor stock, days of cover at month end (from DMS closing stock):")
    print("    " + "  ".join(f"{MONTHS[t].strftime('%b%y')} {est_days[t]:.0f}" for t in [8, 9, 10, 11, 20, 21, 22, 23]))
    extra = (STOCK_DAYS_DEC25 - STOCK_DAYS_QEND) / 30 * nxt[23]      # stock above a normal quarter end
    print(f"  pipeline fill in Dec 2025 vs a normal Dec: Rs {cr(extra):.2f} cr of primary that consumers "
          f"have not bought (true days {STOCK_DAYS_DEC25:.0f} vs normal quarter-end {STOCK_DAYS_QEND:.0f})")
    m_yoy = {MONTHS[t + 12].strftime('%b'): gr(sec[t], sec[t + 12]) for t in Q_LY}
    print("  monthly secondary YoY (Diwali moved from Nov 2024 to Oct 2025): "
          + ", ".join(f"{k} {pct(v)}" for k, v in m_yoy.items()))
    return dict(prim=gr(prim[Q_LY].sum(), prim[Q_TY].sum()), sec=gr(sec[Q_LY].sum(), sec[Q_TY].sum()))


# ===================================================================== Part 2
def pvm(df_ly, df_ty, key, vol_col):
    """Volume / price / mix bridge between two periods at grain `key`. Exact: sum = value change."""
    a = df_ly.groupby(key)[["value", vol_col]].sum()
    b = df_ty.groupby(key)[["value", vol_col]].sum()
    g = a.merge(b, how="outer", left_index=True, right_index=True, suffixes=("0", "1")).fillna(0.0)
    p0 = (g.value0 / g[vol_col + "0"]).fillna(0)
    p1 = (g.value1 / g[vol_col + "1"]).fillna(0)
    Q0, Q1, V0, V1 = g[vol_col + "0"].sum(), g[vol_col + "1"].sum(), g.value0.sum(), g.value1.sum()
    vol = (Q1 - Q0) * V0 / Q0
    mix = (g[vol_col + "1"] * p0).sum() - Q1 * V0 / Q0
    price = (g[vol_col + "1"] * (p1 - p0)).sum()
    return dict(V0=V0, V1=V1, Q0=Q0, Q1=Q1, vol=vol, mix=mix, price=price, g=g, p0=p0, p1=p1)


def part2(inv, skus, outlets):
    price, size = sku_price_size(skus)
    ly, ty = q(inv, Q_LY), q(inv, Q_TY)
    print("\nPart 2: value growth bridge, Q3 FY26 vs Q3 FY25 (SKU grain)")
    r = pvm(ly, ty, "sku", "kg")
    V0 = r["V0"]
    # split the price effect into list price (Rs per pack) and grammage (pack size) using logs
    g = r["g"]
    k = g.index.values
    dl_pack = np.log(price[k, Q_TY[0]] / price[k, Q_LY[0]])
    dl_size = -np.log(size[k, Q_TY[0]] / size[k, Q_LY[0]])
    both = dl_pack + dl_size                    # log change in Rs/kg from the two levers
    share_pack = np.divide(dl_pack, both, out=np.zeros_like(both), where=np.abs(both) > 1e-12)
    eff = g.kg1 * (r["p1"] - r["p0"])           # per-SKU price effect, split in log proportion
    p_list, p_gram = (eff * share_pack).sum(), (eff * (1 - share_pack)).sum()
    rp = pvm(ly, ty, "sku", "units")
    print(f"  value Rs {cr(r['V0']):.2f} cr -> Rs {cr(r['V1']):.2f} cr = {pct(gr(r['V0'], r['V1']))}")
    print(f"  {'component':<34}{'tonnes basis':>14}{'packs basis':>14}")
    print(f"  {'volume':<34}{pct(r['vol'] / V0):>14}{pct(rp['vol'] / V0):>14}")
    print(f"  {'price, all':<34}{pct(r['price'] / V0):>14}{pct(rp['price'] / V0):>14}")
    print(f"  {'  of which list price (Rs/pack)':<34}{pct(p_list / V0):>14}")
    print(f"  {'  of which grammage (g per pack)':<34}{pct(p_gram / V0):>14}")
    print(f"  {'mix (SKU)':<34}{pct(r['mix'] / V0):>14}{pct(rp['mix'] / V0):>14}")
    print(f"  {'total':<34}{pct((r['vol'] + r['price'] + r['mix']) / V0):>14}"
          f"{pct((rp['vol'] + rp['price'] + rp['mix']) / V0):>14}")
    print(f"  volume growth: tonnes {pct(gr(r['Q0'], r['Q1']))}, packs {pct(gr(rp['Q0'], rp['Q1']))}")
    # truth: with prices fixed within a quarter, each SKU's Rs/kg change is known exactly
    v1 = ty.groupby("sku").value.sum()
    grp = skus.grp.values[v1.index]
    t_list = sum(v1[grp == g].sum() * (1 - 1 / (1 + up)) for g, up in LIST_PRICE_UP.items()) / V0
    t_gram = sum(v1[grp == g].sum() * (1 - new / old) for g, (old, new) in GRAMMAGE.items()) / V0
    lyv = ly.groupby("sku").value.sum()
    lgrp = skus.grp.values[lyv.index]
    print(f"  injected: list price +6% bottles, +8% bars ({lyv[np.isin(lgrp, ['bottle', 'bar'])].sum() / lyv.sum():.0%} of LY value);"
          f" grammage -8.3% Rs2 sachet, -8.9% Rs10 bar ({lyv[np.isin(lgrp, ['sachet', 'bar10'])].sum() / lyv.sum():.0%})")
    print(f"  expected from the injected levers: list price {pct(t_list)}, grammage {pct(t_gram)} (check)")
    # pack-group mix table
    pg = lambda d: d.assign(pg=skus.pack.values[d.sku]).groupby("pg").kg.sum()  # noqa: E731
    a, b = pg(ly), pg(ty)
    print("  tonnes share by pack (LY -> TY): " + ", ".join(
        f"{p} {a[p] / a.sum():.1%}->{b[p] / b.sum():.1%}" for p in a.sort_values(ascending=False).index[:6]))
    return dict(vol=r["vol"] / V0, price=r["price"] / V0, p_list=p_list / V0, p_gram=p_gram / V0,
                mix=r["mix"] / V0, tonnes=gr(r["Q0"], r["Q1"]), packs=gr(rp["Q0"], rp["Q1"]))


# ===================================================================== Part 3
def kpi_tree(df):
    return pd.Series({"outlets billed": df.groupby("t").outlet.nunique().mean(),
                      "bills / outlet / month": df.groupby("t").bill.nunique().mean()
                      / df.groupby("t").outlet.nunique().mean(),
                      "lines / bill": len(df) / df.bill.nunique(),
                      "Rs / line": df.value.sum() / len(df)})


def part3(inv, outlets):
    print("\nPart 3: KPI tree, secondary value = outlets billed x bills/outlet x lines/bill x Rs/line")
    print("  (monthly averages; contribution = share of the value growth from each driver, log split)")
    inv = inv.assign(zone=outlets.zone.values[inv.outlet], seg=outlets.seg.values[inv.outlet])
    rows = []
    groups = [("TOTAL", inv)] + [(s, inv[inv.seg == s]) for s in SEGMENTS] + \
             [(f"{z} rural GT", inv[(inv.zone == z) & (inv.seg == "rural GT")]) for z in ZONES]
    tot0 = q(inv, Q_LY).value.sum()
    hdr = f"  {'slice':<16}{'value gr':>9}{'pts of total':>13}" + "".join(
        f"{c:>16}" for c in ["outlets billed", "bills/outlet", "lines/bill", "Rs/line"])
    print(hdr)
    for name, d in groups:
        a, b = kpi_tree(q(d, Q_LY)), kpi_tree(q(d, Q_TY))
        v0, v1 = q(d, Q_LY).value.sum(), q(d, Q_TY).value.sum()
        g = gr(v0, v1)
        dl = np.log(b.values / a.values)
        contrib = dl / dl.sum() * g
        pts = (v1 - v0) / tot0
        print(f"  {name:<16}{pct(g):>9}{pct(pts):>13}" + "".join(f"{pct(c):>16}" for c in contrib))
        rows.append((name, g, pts, *contrib))
    a, b = kpi_tree(q(inv, Q_LY)), kpi_tree(q(inv, Q_TY))
    print("  levels, total:  " + ", ".join(f"{k} {a[k]:,.1f} -> {b[k]:,.1f}" for k in a.index))
    return pd.DataFrame(rows, columns=["slice", "growth", "pts", "outlets", "bills", "lines", "rs_line"])


# ===================================================================== Part 4
def part4(inv, outlets, comp, skus, seed=5):
    rng = np.random.default_rng(seed)
    N = len(outlets)
    print("\nPart 4: retail audit view (category = our brands + competitors, all universe outlets)")
    ours = np.zeros((N, T))
    np.add.at(ours, (inv.outlet.values, inv.t.values), inv.value.values)
    cat = comp + ours
    # stratified audit sample: 12% of outlets per zone x segment, projected to the universe
    strata = outlets.zone + "|" + outlets.seg
    samp = np.zeros(N, bool)
    wgt = np.zeros(N)
    for s, idx in outlets.groupby(strata).groups.items():
        idx = np.asarray(idx)
        n = max(3, int(round(0.12 * len(idx))))
        pick = rng.choice(idx, n, replace=False)
        samp[pick] = True
        wgt[pick] = len(idx) / n

    def share(mask_w, ts):
        return (mask_w[:, None] * ours[:, ts]).sum() / (mask_w[:, None] * cat[:, ts]).sum()

    def boot_change(B=400):
        out = []
        s_idx = {s: np.flatnonzero(samp & (strata.values == s)) for s in strata.unique()}
        for _ in range(B):
            w = np.zeros(N)
            for s, idx in s_idx.items():
                pick = rng.choice(idx, len(idx), replace=True)
                np.add.at(w, pick, wgt[idx[0]])
            g_our = (w[:, None] * ours[:, Q_TY]).sum() / (w[:, None] * ours[:, Q_LY]).sum() - 1
            out.append((share(w, Q_TY) - share(w, Q_LY), g_our))
        return np.std(np.array(out), 0)

    ones = np.ones(N)
    true_ly, true_ty = share(ones, Q_LY), share(ones, Q_TY)
    est_ly, est_ty = share(wgt, Q_LY), share(wgt, Q_TY)
    se, se_g = boot_change()
    cat_g_true = gr(cat[:, Q_LY].sum(), cat[:, Q_TY].sum())
    cat_g_est = gr((wgt[:, None] * cat[:, Q_LY]).sum(), (wgt[:, None] * cat[:, Q_TY]).sum())
    our_g_est = gr((wgt[:, None] * ours[:, Q_LY]).sum(), (wgt[:, None] * ours[:, Q_TY]).sum())
    print(f"  audit sample {samp.sum()} of {N} outlets, stratified by zone x segment")
    print(f"  {'value measure':<28}{'audit estimate':>16}{'census truth':>14}")
    print(f"  {'category growth':<28}{pct(cat_g_est):>16}{pct(cat_g_true):>14}")
    print(f"  {'our offtake growth':<28}{pct(our_g_est) + f' ± {se_g:.1%}':>16}{pct(gr(ours[:, Q_LY].sum(), ours[:, Q_TY].sum())):>14}")
    print(f"  {'market share Q3 FY25':<28}{est_ly:>16.1%}{true_ly:>14.1%}")
    print(f"  {'market share Q3 FY26':<28}{est_ty:>16.1%}{true_ty:>14.1%}")
    print(f"  {'share change (pts)':<28}{(est_ty - est_ly) * 100:>+13.2f} ± {se * 100:.2f}"
          f"{(true_ty - true_ly) * 100:>+11.2f}")

    # numeric vs weighted distribution, Q3 FY26, per pack, from the audit sample (handled in quarter)
    ty_inv = q(inv, Q_TY)
    cat_q = cat[:, Q_TY].sum(1)
    print("  distribution in Q3 FY26 (outlet handled the pack in the quarter), audit estimate [truth]:")
    print(f"  {'pack':<14}{'numeric':>16}{'weighted':>18}{'weighted / numeric':>20}")
    for pack in ["sachet Rs2", "80 ml", "180 ml", "650 ml", "Rs10 bar", "4x100 g"]:
        h = np.zeros(N, bool)
        h[ty_inv[skus.pack.values[ty_inv.sku] == pack].outlet.unique()] = True
        nd_e = (wgt * h).sum() / wgt.sum()
        wd_e = (wgt * h * cat_q).sum() / (wgt * cat_q).sum()
        nd, wd = h.mean(), (h * cat_q).sum() / cat_q.sum()
        print(f"  {pack:<14}{nd_e:>9.0%} [{nd:.0%}]{wd_e:>11.0%} [{wd:.0%}]{wd_e / nd_e:>20.2f}")
    # East rural numeric vs weighted distribution of the brand, LY vs TY
    er = ((outlets.zone == "East") & (outlets.seg == "rural GT")).values
    for name, ts in [("Q3 FY25", Q_LY), ("Q3 FY26", Q_TY)]:
        h = np.zeros(N, bool)
        h[q(inv, ts).outlet.unique()] = True
        c = cat[:, ts].sum(1)
        print(f"  East rural GT, any of our SKUs, {name}: numeric {h[er].mean():.0%}, "
              f"weighted {(h[er] * c[er]).sum() / c[er].sum():.0%} (census)")
    return dict(cat_true=cat_g_true, share_ly=true_ly, share_ty=true_ty, est_ly=est_ly, est_ty=est_ty, se=se)


# ===================================================================== Part 5
def part5(inv, skus):
    print("\nPart 5: ABC / Pareto of the 42 SKUs, Q3 FY26 value")
    v = q(inv, Q_TY).groupby("sku").value.sum().reindex(range(len(skus)), fill_value=0).sort_values(ascending=False)
    cs = v.cumsum() / v.sum()
    cls = np.where(cs.shift(fill_value=0) < 0.80, "A", np.where(cs.shift(fill_value=0) < 0.95, "B", "C"))
    tab = pd.DataFrame({"value": v, "cls": cls})
    for c in "ABC":
        s = tab[tab.cls == c]
        print(f"  class {c}: {len(s):>2} SKUs ({len(s) / len(tab):.0%} of SKUs) -> {s.value.sum() / v.sum():.0%} of value")
    print("  top 5 SKUs: " + ", ".join(f"{skus.sku[k]} {v[k] / v.sum():.1%}" for k in v.index[:5]))
    print("  bottom 5 SKUs: " + ", ".join(f"{skus.sku[k]} {v[k] / v.sum():.2%}" for k in v.index[-5:]))
    # tail SKUs and where they sell
    tail = tab[tab.cls == "C"].index
    tail_lines = q(inv, Q_TY)[q(inv, Q_TY).sku.isin(tail)]
    print(f"  C SKUs are {len(tail_lines) / len(q(inv, Q_TY)):.0%} of invoice lines but "
          f"{tail_lines.value.sum() / v.sum():.1%} of value")


# ===================================================================== Part 6
def part6(inv, outlets):
    print("\nPart 6: outlet cohort retention (share of a cohort billed k months after its first bill)")
    first = inv.groupby("outlet").t.min()
    billed = inv.groupby(["outlet", "t"]).size().reset_index()[["outlet", "t"]]
    billed["first"] = first.reindex(billed.outlet).values
    billed["k"] = billed.t - billed["first"]
    coh = outlets.cohort.values
    print(f"  {'cohort (first bill)':<30}{'outlets':>8}" + "".join(f"{f'm+{k}':>8}" for k in [1, 3, 6, 9, 12])
          + f"{'monthly churn est (true)':>26}")
    defs = [("Apr-Sep 2024, normal", (first >= 3) & (first <= 8), "normal"),
            ("Oct-Nov 2024, Diwali scheme", (first >= 9) & (first <= 10), "scheme"),
            ("Dec 2024-Mar 2025, normal", (first >= 11) & (first <= 14), "normal")]
    for name, m, truth in defs:
        ids = first.index[m.values]
        b = billed[billed.outlet.isin(ids)]
        ret = {}
        for k in [1, 3, 6, 9, 12]:
            obs = ids[first[ids].values + k <= T - 1]          # right-censoring: month k must exist
            ret[k] = b[(b.k == k) & b.outlet.isin(obs)].outlet.nunique() / len(obs) if len(obs) else np.nan
        h6 = 1 - ret[6] ** (1 / 6)
        print(f"  {name:<30}{len(ids):>8}" + "".join(f"{ret[k]:>8.0%}" if ret[k] == ret[k] else f"{'-':>8}" for k in ret)
              + f"{h6:>17.1%} ({HAZARD[truth]:.1%})")
    print("  churn estimate = 1 - (m+6 retention)^(1/6); '-' = not yet observable (data ends Dec 2025)")


# ===================================================================== Part 7
def part7(inv, outlets, skus):
    print("\nPart 7: root cause, where did the tonnes go? (Q3 FY26 vs Q3 FY25, secondary)")
    d = inv.assign(zone=outlets.zone.values[inv.outlet], seg=outlets.seg.values[inv.outlet],
                   pack=skus.pack.values[inv.sku], grp=skus.grp.values[inv.sku])
    ly, ty = q(d, Q_LY), q(d, Q_TY)
    tot0 = ly.kg.sum()
    print(f"  total tonnes {ly.kg.sum() / 1e3:,.1f} -> {ty.kg.sum() / 1e3:,.1f} ({pct(gr(ly.kg.sum(), ty.kg.sum()))})")
    by = (ty.groupby(["zone", "seg"]).kg.sum() - ly.groupby(["zone", "seg"]).kg.sum()) / tot0
    print("  change in tonnes by zone x segment, as % of LY total (largest drags first):")
    for (z, s), v in by.sort_values().items():
        print(f"    {z:<6} {s:<9}{pct(v):>8}")
    # the same change split by lever: grammage first, then East rural, then the rest by pack type
    old_kg = lambda d: (d.units * skus.size0.values[d.sku] / 1000).sum()  # noqa: E731  kg at 2024 pack sizes
    is_er = lambda d: (d.zone == "East") & (d.seg == "rural GT")          # noqa: E731
    levers = [("grammage cut on Rs 2 / Rs 10 packs (same packs, fewer grams)", (ty.kg.sum() - old_kg(ty)) / tot0,
               "6.0->5.5 ml, 45->41 g"),
              ("East rural GT, at 2024 grammage", (old_kg(ty[is_er(ty)]) - ly[is_er(ly)].kg.sum()) / tot0,
               "distributor change, 32% outlet-months lost")]
    for name, grp, truth in [("rest, bottles and bars (price up, trade-up)", ["bottle", "bar"], "elasticity -0.5; trade-up, MT +8%/yr"),
                             ("rest, Rs 2 sachet and Rs 10 bar", ["sachet", "bar10"], "flat demand, outlet churn")]:
        a, b = ly[~is_er(ly) & ly.grp.isin(grp)], ty[~is_er(ty) & ty.grp.isin(grp)]
        levers.append((name, (old_kg(b) - a.kg.sum()) / tot0, truth))
    print("  same change by lever (sums to the total):")
    print(f"    {'lever':<62}{'pts':>7}  injected cause")
    for name, v, truth in levers:
        print(f"    {name:<62}{pct(v):>7}  {truth}")
    return levers


def main():
    t0 = time.time()
    skus, outlets, inv, comp, billed = make_data()
    print(f"Data: {len(outlets)} outlets, {len(skus)} SKUs, {T} months (Jan 2024-Dec 2025), "
          f"{len(inv):,} invoice lines, {inv.bill.nunique():,} bills\n")
    p1 = part1(inv, outlets)
    p2 = part2(inv, skus, outlets)
    part3(inv, outlets)
    p4 = part4(inv, outlets, comp, skus)
    part5(inv, skus)
    part6(inv, outlets)
    lv = part7(inv, outlets, skus)
    print("\nAnswer for the business review")
    print(f"  baseline read (topline only): primary {pct(p1['prim'])} YoY -> 'best quarter, keep pushing'")
    print(f"  decomposed read:")
    print(f"    {(p1['prim'] - p1['sec']) * 100:+.1f} pts of primary growth is distributor stock (pipeline fill), "
          f"not consumer demand; secondary is {pct(p1['sec'])}")
    print(f"    secondary {pct(p1['sec'])} = price {pct(p2['price'])} (list {pct(p2['p_list'])}, grammage "
          f"{pct(p2['p_gram'])}) + mix {pct(p2['mix'])} + volume {pct(p2['vol'])}")
    print(f"    tonnes {pct(p2['tonnes'])} (packs {pct(p2['packs'])}): grammage {pct(lv[0][1])}, "
          f"East rural distributor {pct(lv[1][1])}, rest of India {pct(lv[2][1] + lv[3][1])}")
    print(f"    category grew {pct(p4['cat_true'])}; share {p4['share_ly']:.1%} -> {p4['share_ty']:.1%} "
          f"(audit {p4['est_ly']:.1%} -> {p4['est_ty']:.1%}, change s.e. {p4['se'] * 100:.2f} pts)")
    print(f"\n(runtime {time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
