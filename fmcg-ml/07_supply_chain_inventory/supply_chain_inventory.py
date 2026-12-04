"""Supply chain and inventory for an FMCG company (NumPy, pandas, SciPy only).

Part 1  Safety stock for one SKU at a depot. Daily demand follows a seasonal forecast
        (summer + Diwali) with known error; replenishment lead time from the factory varies
        (truck delays, monsoon). Target cycle service level (CSL) 95%. Compare:
          fixed 7 days of cover                      (the rule of thumb)
          z * sd(daily sales) * sqrt(L)              (uses sales spread, not forecast error)
          z * sd(forecast error) * sqrt(L)           (ignores lead-time variance)
          z * sqrt(L sd_e^2 + f^2 sd_L^2)            (forecast error + lead-time variance)
          Monte Carlo from empirical errors and lead times (distribution-free)
        scored on 20,000 fresh replenishment cycles: achieved CSL, fill rate, stock held.
Part 2  Newsvendor for a one-shot Diwali gift pack. Order once, sell for 5 weeks, then
        liquidate. Critical ratio Cu / (Cu + Co) sets the quantile of the demand forecast.
          order = forecast mean / mean + 20% buffer   (the baselines)
          newsvendor quantile, true and estimated from 12 past festive launches
Part 3  Inventory policy for 30 SKUs at a depot (fast sachets to slow premium packs),
        weekly review, 2-week lead time, lost sales. Simulate 4 years per policy:
          fixed weeks-of-cover buffer for every SKU  (the baseline)
          order-up-to with safety stock from each SKU's own demand variability
          (s, S) with an ordering cost (fewer, larger orders)
        Service level vs working capital, and total cost.
Part 4  Production planning LP (scipy.optimize.linprog, HiGHS). 2 plants, 4 lines,
        3 product families, 3 depots, 10 weeks with a Diwali peak above capacity.
          chase plan, nearest plant only           (the baseline)
          chase plan, any plant
          full LP: pre-build + flexible sourcing + overtime
        Cost breakdown and shadow prices of line hours.
Part 5  Multi-echelon chain: 20 distributors -> 1 depot -> factory. Bullwhip ratio
        (variance of orders / variance of consumer demand) at each echelon for:
          moving-average order-up-to (classic bullwhip)
          + quarter-end primary loading
          secondary-sales-based replenishment with smoothed orders (no loading)
        Plus risk pooling: safety stock at 20 distributors vs at one depot.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from scipy.stats import norm  # noqa: E402

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
LAKH = 1e5


# ===================================================================== Part 1 safety stock
def daily_forecast(days):
    """Seasonal daily forecast (cases/day) for Brand A shampoo 180 ml at one depot."""
    d = days % 365
    summer = 1 + 0.20 * np.cos(2 * np.pi * (d - 120) / 365)
    diwali = 1 + 0.6 * np.exp(-0.5 * ((d - 300) / 10) ** 2)
    return 400.0 * summer * diwali


TRUE_CV_ERR = 0.30           # daily forecast error / forecast
TRUE_LT_MEAN, TRUE_LT_SD = 10.0, 3.0   # days


def draw_lead_times(rng, n):
    k = (TRUE_LT_MEAN / TRUE_LT_SD) ** 2
    return np.maximum(3, np.round(rng.gamma(k, TRUE_LT_MEAN / k, n))).astype(int)


def part1():
    rng = np.random.default_rng(1)
    z = norm.ppf(0.95)
    unit_cost = 900.0          # Rs per case (illustrative)
    # ---- history the planner sees: 2 years of daily forecast and sales, 104 past lead times
    days = np.arange(730)
    f_hist = daily_forecast(days)
    s_hist = np.maximum(0, f_hist * (1 + TRUE_CV_ERR * rng.standard_normal(730)))
    lt_hist = draw_lead_times(rng, 104)
    sd_sales = s_hist.std()
    cv_err = (s_hist / f_hist - 1).std()            # error relative to forecast
    lt_mean, lt_sd = lt_hist.mean(), lt_hist.std(ddof=1)
    print("Part 1: safety stock for Brand A shampoo at one depot, target cycle service level 95%")
    print(f"  history: sd of daily sales {sd_sales:.0f} cases (includes seasonality), "
          f"sd of forecast error {cv_err * f_hist.mean():.0f} cases (CV {cv_err:.2f}, true {TRUE_CV_ERR})")
    print(f"  lead time from 104 past orders: mean {lt_mean:.1f} days, sd {lt_sd:.1f} "
          f"(true {TRUE_LT_MEAN:.0f}, {TRUE_LT_SD:.0f})")

    # Monte Carlo SS factor: simulate lead-time demand / expected lead-time demand from the
    # empirical lead times and empirical relative errors, take the 95th percentile.
    rel_err = s_hist / f_hist - 1
    sim = np.array([1 + rel_err[rng.integers(0, 730, L)].sum() / lt_mean + (L - lt_mean) / lt_mean
                    for L in lt_hist[rng.integers(0, len(lt_hist), 20000)]])
    mc_factor = np.quantile(sim, 0.95) - 1           # SS as a fraction of f * E[L]

    # ---- 20,000 fresh replenishment cycles at random dates
    n = 20000
    start = rng.integers(0, 365, n)
    L = draw_lead_times(rng, n)
    maxL = L.max()
    ff = daily_forecast(start[:, None] + np.arange(maxL)[None, :])
    f = ff[:, :int(round(lt_mean))].mean(1)          # forecast rate over the coming lead time
    dem = np.maximum(0, ff * (1 + TRUE_CV_ERR * rng.standard_normal((n, maxL))))
    ltd = np.where(np.arange(maxL)[None, :] < L[:, None], dem, 0).sum(1)
    expected = f * lt_mean                           # forecast demand over E[L] days
    ss = {
        "fixed 7 days of cover": 7 * f,
        "z * sd(sales) * sqrt(L)": np.full(n, z * sd_sales * np.sqrt(lt_mean)),
        "z * sd(error) * sqrt(L), no LT var": z * cv_err * f * np.sqrt(lt_mean),
        "z * sqrt(L sd_e^2 + f^2 sd_L^2)": z * np.sqrt(lt_mean * (cv_err * f) ** 2 + f ** 2 * lt_sd ** 2),
        "Monte Carlo (empirical)": mc_factor * expected,
    }
    order_qty = 14 * f                               # fortnightly orders
    rows = []
    for name, s in ss.items():
        rop = expected + s
        short = np.maximum(0, ltd - rop)
        rows.append({"method": name, "SS days of cover": (s / f).mean(),
                     "SS Rs lakh (avg)": (s * unit_cost).mean() / LAKH,
                     "achieved CSL": (short == 0).mean(),
                     "fill rate": 1 - short.sum() / order_qty.sum()})
    df = pd.DataFrame(rows).set_index("method")
    print(df.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.0001 else f"{v:.1f}"))
    # share of SS that comes from lead-time variance
    a, b = lt_mean * (cv_err * 400) ** 2, 400 ** 2 * lt_sd ** 2
    print(f"  at the average rate, lead-time variance is {b / (a + b):.0%} of lead-time demand variance")
    return df


# ===================================================================== Part 2 newsvendor
def part2():
    rng = np.random.default_rng(2)
    price, cost = 380.0, 210.0          # Rs per gift pack: net realisation to company, landed cost
    cases = {"gift pack, liquidated at Rs 150": 150.0, "perishable sweets pack, Rs 40 salvage": 40.0}
    median, sig = 100_000.0, 0.35        # true demand: lognormal around the forecast
    past = np.exp(rng.normal(0, sig, 12))   # actual / forecast ratio for 12 past festive launches
    sig_hat = np.log(past).std(ddof=1)
    mu_ratio = np.exp(np.log(past).mean())
    D = median * np.exp(rng.normal(0, sig, 400_000))
    mean_fc = median * np.exp(sig ** 2 / 2)
    print("\nPart 2: newsvendor for a Diwali gift pack (one order, 5-week season)")
    print(f"  demand ~ lognormal, median {median / 1e3:.0f}k packs, sigma_log {sig}; "
          f"estimated from 12 past launches: sigma_log {sig_hat:.2f}, bias ratio {mu_ratio:.2f}")
    rows = []
    for name, salv in cases.items():
        cu, co = price - cost, cost - salv
        cr = cu / (cu + co)
        q_true = median * np.exp(sig * norm.ppf(cr))
        q_est = median * mu_ratio * np.exp(sig_hat * norm.ppf(cr))
        for pol, q in [("order = forecast mean", mean_fc), ("mean + 20% buffer", 1.2 * mean_fc),
                       ("newsvendor (est. from 12 launches)", q_est),
                       ("newsvendor (true distribution)", q_true)]:
            sold = np.minimum(D, q)
            left = q - sold
            profit = price * sold + salv * left - cost * q
            rows.append({"case": name, "CR": cr, "policy": pol, "order k": q / 1e3,
                         "exp profit Rs lakh": profit.mean() / LAKH,
                         "P(stock-out)": (D > q).mean(), "leftover k": left.mean() / 1e3})
    df = pd.DataFrame(rows)
    for name, g in df.groupby("case", sort=False):
        print(f"  {name}: Cu = {price - cost:.0f}, Co = {cost - cases[name]:.0f}, "
              f"critical ratio {g['CR'].iloc[0]:.2f}")
        print(g.drop(columns=["case", "CR"]).set_index("policy").to_string(
            float_format=lambda v: f"{v:.2f}" if v < 1 else f"{v:.1f}"))
    return df


# ===================================================================== Part 3 policies
def make_portfolio(rng, n=30):
    mu = np.exp(rng.uniform(np.log(8), np.log(2500), n))          # cases / week
    cv = np.clip(1.05 - 0.11 * np.log(mu) + rng.normal(0, 0.08, n), 0.12, 1.0)
    cost = np.exp(rng.uniform(np.log(300), np.log(3000), n))       # Rs per case
    return mu, cv, cost


def simulate_policy(mu, cv, s_lvl, S_lvl, D, L=2):
    """Periodic review (R = 1 week), lead time L weeks, lost sales.
    Order S - IP whenever IP <= s (order-up-to when s = S)."""
    T, n = D.shape
    on = S_lvl - L * mu                      # start near the steady state
    pipe = np.tile(mu, (L + 1, 1)).astype(float)   # an order placed at the end of week t
                                                   # arrives at the start of week t + L + 1
    sold = np.zeros(n)
    inv_sum = np.zeros(n)
    n_orders = np.zeros(n)
    warm = 52
    tot_d = np.zeros(n)
    so_weeks = np.zeros(n)
    for t in range(T):
        on = on + pipe[0]
        pipe = np.roll(pipe, -1, 0)
        pipe[-1] = 0
        s = np.minimum(on, D[t])
        if t >= warm:
            sold += s
            tot_d += D[t]
            inv_sum += on - s / 2                # average on-hand through the week
            so_weeks += s < D[t] - 1e-9
        on = on - s
        ip = on + pipe.sum(0)
        q = np.where(ip <= s_lvl, S_lvl - ip, 0.0)
        pipe[-1] = q
        if t >= warm:
            n_orders += q > 0
    weeks = T - warm
    return sold, tot_d, inv_sum / weeks, n_orders / weeks * 52, so_weeks / weeks


def part3():
    rng = np.random.default_rng(3)
    mu, cv, cost = make_portfolio(rng)
    L, R = 2, 1
    T = 52 * 5
    k = 1 / cv ** 2
    D = rng.gamma(k, mu * cv ** 2, (T, len(mu)))
    sigma = cv * mu
    h_rate, K, margin = 0.24, 3000.0, 0.30      # holding /yr, Rs per order line, margin on cost
    print(f"\nPart 3: inventory policy for {len(mu)} SKUs at a depot, weekly review, "
          f"lead time {L} weeks, lost sales, 4 simulated years")
    print(f"  weekly demand {mu.min():.0f}-{mu.max():.0f} cases/SKU, CV {cv.min():.2f}-{cv.max():.2f} "
          f"(fast movers steady, slow movers lumpy); holding {h_rate:.0%}/yr, order cost Rs {K:.0f}")

    def evaluate(name, s_lvl, S_lvl, order_cost=K):
        sold, dem, inv, orders, so = simulate_policy(mu, cv, s_lvl, S_lvl, D, L)
        fill_sku = sold / dem
        inv_val = (inv * cost).sum()
        lost_val = ((dem - sold) * cost * margin).sum() / ((T - 52) / 52)
        hold = h_rate * inv_val
        ordc = order_cost * orders.sum()
        return {"policy": name, "stock-out weeks": so.mean(),
                "worst SKU": so.max(),
                "fill rate": sold.sum() / dem.sum(),
                "SKUs < 98% fill": int((fill_sku < 0.98).sum()),
                "stock Rs lakh": inv_val / LAKH,
                "weeks of cover": inv_val / (mu * cost).sum(),
                "orders/SKU/yr": orders.mean(),
                "total cost Rs lakh/yr": (hold + ordc + lost_val) / LAKH}

    rows = []
    for B in [0.25, 0.5, 1.0, 1.5, 2.0]:
        S = (L + R + B) * mu
        rows.append(evaluate(f"weeks-of-cover buffer {B:.2f} wk", S, S))
    for csl in [0.80, 0.90, 0.95, 0.98, 0.99]:
        S = (L + R) * mu + norm.ppf(csl) * sigma * np.sqrt(L + R)
        rows.append(evaluate(f"order-up-to, CSL {csl:.1%}", S, S))
    # (s, S): reorder level as the 95% order-up-to level, order quantity from EOQ
    s95 = (L + R) * mu + norm.ppf(0.95) * sigma * np.sqrt(L + R)
    eoq = np.sqrt(2 * K * mu * 52 / (h_rate * cost))
    rows.append(evaluate("(s, S), s = CSL 95%, S = s + EOQ", s95, s95 + eoq))
    df = pd.DataFrame(rows).set_index("policy")
    print(df.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.0001 else f"{v:.1f}"))

    # working capital needed for the same fill rate
    woc = df.iloc[:5]
    have = df.loc["order-up-to, CSL 95.0%"]
    for col, lbl, fmt in [("stock-out weeks", "SKU-weeks with a stock-out", ".1%"),
                          ("fill rate", "volume fill rate", ".3f")]:
        o = np.argsort(woc[col].values)
        need = np.interp(have[col], woc[col].values[o], woc["stock Rs lakh"].values[o])
        print(f"  same {lbl} as order-up-to 95% ({have[col]:{fmt}}): weeks-of-cover needs about "
              f"Rs {need:.0f} lakh of stock vs Rs {have['stock Rs lakh']:.0f} lakh "
              f"({1 - have['stock Rs lakh'] / need:.0%} less working capital)")
    return df


# ===================================================================== Part 4 production LP
PRODUCTS = ["GlowSoap 100g", "Shampoo sachets", "CleanWash 1kg"]
DEPOTS = ["North", "West", "East"]
PLANTS = ["P1 (north)", "P2 (west)"]
# line: (plant, {product: cases per hour}, conversion cost Rs/case per product)
LINES = {
    "L1 soap":        (0, {0: 400}, {0: 55}),
    "L2 liquids/det": (0, {1: 300, 2: 260}, {1: 70, 2: 50}),
    "L3 soap/det":    (1, {0: 450, 2: 300}, {0: 45, 2: 42}),
    "L4 liquids":     (1, {1: 350}, {1: 60}),
}
FREIGHT = np.array([[15, 40, 35], [40, 12, 45]], float)       # Rs/case plant -> depot
BASE_DEMAND = np.array([[22, 14, 12], [18, 15, 13], [14, 11, 9]], float) * 1080  # depot x product
SEASON = np.array([0.95, 0.95, 1.0, 1.05, 1.15, 1.30, 1.45, 1.20, 0.95, 0.9])  # Diwali in week 7
REG_H, OT_H, OT_COST, CHANGEOVER_H = 120.0, 24.0, 6000.0, 10.0
HOLD = np.array([7.0, 5.0, 6.0])        # Rs per case per week at the depot
LOST = np.array([400.0, 300.0, 350.0])  # Rs margin lost per case short
NEAREST = np.array([0, 1, 0])           # depot -> nearest plant (North P1, West P2, East P1)


def build_and_solve(prebuild=True, flexible=True):
    T, nP, nD, nK = len(SEASON), 2, 3, 3
    D = BASE_DEMAND[None, :, :] * SEASON[:, None, None]       # t x depot x product
    SS = 0.5 * BASE_DEMAND                                    # half a week of cover, floor
    idx, cost, names = {}, [], []

    def add(key, c):
        idx[key] = len(cost)
        cost.append(c)

    for t in range(T):
        for ln, (pl, rates, conv) in LINES.items():
            for k in rates:
                add(("x", ln, k, t), conv[k])
            add(("o", ln, t), OT_COST)
        for p in range(nP):
            for d in range(nD):
                for k in range(nK):
                    add(("y", p, d, k, t), FREIGHT[p, d])
        for d in range(nD):
            for k in range(nK):
                add(("I", d, k, t), HOLD[k])
                add(("u", d, k, t), LOST[k])
    n = len(cost)
    A_ub, b_ub, cap_rows = [], [], {}
    A_eq, b_eq = [], []
    bounds = [(0, None)] * n
    for t in range(T):
        for ln, (pl, rates, conv) in LINES.items():
            row = np.zeros(n)
            for k, r in rates.items():
                row[idx[("x", ln, k, t)]] = 1.0 / r
            row[idx[("o", ln, t)]] = -1.0
            cap_rows[(ln, t)] = len(A_ub)
            A_ub.append(row)
            b_ub.append(REG_H - CHANGEOVER_H * (len(rates) - 1))   # simplified changeover loss
            bounds[idx[("o", ln, t)]] = (0, OT_H)
        for p in range(nP):                                     # plant output = shipments
            for k in range(nK):
                row = np.zeros(n)
                for ln, (pl, rates, conv) in LINES.items():
                    if pl == p and k in rates:
                        row[idx[("x", ln, k, t)]] = 1
                for d in range(nD):
                    row[idx[("y", p, d, k, t)]] = -1
                A_eq.append(row)
                b_eq.append(0)
        for d in range(nD):
            for k in range(nK):
                row = np.zeros(n)                              # I_{t-1} + ship + u - I_t = D_t
                for p in range(nP):
                    row[idx[("y", p, d, k, t)]] = 1
                    if not flexible and p != NEAREST[d]:
                        bounds[idx[("y", p, d, k, t)]] = (0, 0)
                row[idx[("u", d, k, t)]] = 1
                row[idx[("I", d, k, t)]] = -1
                rhs = D[t, d, k]
                if t > 0:
                    row[idx[("I", d, k, t - 1)]] = 1
                else:
                    rhs -= SS[d, k]                           # start at the safety floor
                A_eq.append(row)
                b_eq.append(rhs)
                hi = None if prebuild else SS[d, k]
                bounds[idx[("I", d, k, t)]] = (SS[d, k], hi)
    res = linprog(np.array(cost), A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq,
                  bounds=bounds, method="highs")
    assert res.status == 0, res.message
    v = res.x
    get = lambda pre: sum(v[i] * cost[i] for key, i in idx.items() if key[0] == pre)  # noqa: E731
    prod = np.array([sum(v[i] for key, i in idx.items() if key[0] == "x" and key[3] == t) for t in range(T)])
    inv = np.array([sum(v[i] for key, i in idx.items() if key[0] == "I" and key[3] == t) for t in range(T)])
    ot = np.array([sum(v[i] for key, i in idx.items() if key[0] == "o" and key[2] == t) for t in range(T)])
    lost = np.array([sum(v[i] for key, i in idx.items() if key[0] == "u" and key[3] == t) for t in range(T)])
    shadow = {k: -res.ineqlin.marginals[r] for k, r in cap_rows.items()}
    summary = {"production": get("x"), "overtime": get("o"), "freight": get("y"),
               "holding": get("I"), "lost margin": get("u")}
    summary = {k: s / LAKH for k, s in summary.items()}
    summary["total"] = sum(summary.values())
    summary["service"] = 1 - lost.sum() / D.sum()
    return summary, dict(prod=prod, inv=inv, ot=ot, lost=lost, demand=D.sum((1, 2)), shadow=shadow)


def part4():
    t0 = time.time()
    D = BASE_DEMAND.sum() * SEASON
    cap = sum((REG_H - CHANGEOVER_H * (len(r) - 1)) * np.mean(list(r.values())) for _, r, _ in LINES.values())
    print(f"\nPart 4: production plan, 2 plants x 4 lines x 3 products x 3 depots x {len(SEASON)} weeks "
          f"(scipy linprog / HiGHS)")
    print(f"  weekly demand {D.min() / 1e3:.0f}k-{D.max() / 1e3:.0f}k cases (Diwali peak week 7); "
          f"regular capacity about {cap / 1e3:.0f}k cases/week before overtime")
    plans = {"chase, nearest plant (baseline)": (False, False),
             "chase, any plant": (False, True),
             "LP: pre-build + any plant": (True, True)}
    rows, details = [], {}
    for name, (pb, fl) in plans.items():
        s, det = build_and_solve(pb, fl)
        rows.append({"plan": name, **s})
        details[name] = det
    df = pd.DataFrame(rows).set_index("plan")
    print("  cost in Rs lakh over 10 weeks (illustrative):")
    print(df.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.0001 else f"{v:.1f}"))
    det = details["LP: pre-build + any plant"]
    base = details["chase, nearest plant (baseline)"]
    wk = pd.DataFrame({"demand k": det["demand"] / 1e3, "LP production k": det["prod"] / 1e3,
                       "LP depot stock k": det["inv"] / 1e3, "LP overtime h": det["ot"],
                       "baseline lost k": base["lost"] / 1e3},
                      index=pd.Index(range(1, len(SEASON) + 1), name="week"))
    print("  week by week (thousand cases):")
    print(wk.T.to_string(float_format=lambda v: f"{v:.0f}"))
    sh = pd.Series(det["shadow"])
    top = sh.sort_values(ascending=False).head(4)
    print("  shadow price of one more regular line-hour in the LP plan (Rs), top 4:")
    for (ln, t), v in top.items():
        print(f"    {ln:<16} week {t + 1:>2}: Rs {v:,.0f}")
    print(f"  LP solve time for 3 plans: {time.time() - t0:.2f} s")
    return df


# ===================================================================== Part 5 bullwhip
def simulate_chain(policy, rng_seed=5, N=20, T=260, warm=52):
    rng = np.random.default_rng(rng_seed)
    mu, sd_i, sd_c = 500.0, 100.0, 40.0
    D = mu + sd_i * rng.standard_normal((T, N)) + sd_c * rng.standard_normal((T, 1))
    D = np.maximum(D, 0)
    sd_d = np.sqrt(sd_i ** 2 + sd_c ** 2)
    L1, L2 = 1, 2                                     # depot->distributor, factory->depot
    z = norm.ppf(0.95)
    ss1 = z * sd_d * np.sqrt(L1 + 1)
    sd_agg = np.sqrt(N * sd_i ** 2 + N ** 2 * sd_c ** 2)
    ss2 = z * sd_agg * np.sqrt(L2 + 1)
    on1 = np.full(N, mu + ss1)
    pipe1 = np.full((L1 + 1, N), mu)                  # order at end of t arrives start of t+L+1
    on2 = N * mu + ss2
    pipe2 = np.full(L2 + 1, N * mu)
    f1 = np.full(N, mu)
    f2 = N * mu
    hist1 = [np.full(N, mu)] * 4
    hist2 = [N * mu] * 4
    alpha, beta = 0.3, 0.2
    q_all, p_all, on1_all, served, on2_all, so1, so2 = [], [], [], [], [], [], []
    for t in range(T):
        on1 = on1 + pipe1[0]
        pipe1 = np.roll(pipe1, -1, 0)
        pipe1[-1] = 0
        on2 = on2 + pipe2[0]
        pipe2 = np.roll(pipe2, -1)
        pipe2[-1] = 0
        d = D[t]
        served.append(np.minimum(d, np.maximum(on1, 0)))
        on1 = on1 - d                                   # backorders allowed
        so1.append(np.mean(on1 < 0))
        ip1 = on1 + pipe1.sum(0)
        if policy == "smooth":
            f1 = (1 - beta) * f1 + beta * d
            y1 = L1 * f1 + ss1                          # target before this week's order
            q = np.maximum(0, f1 + alpha * (y1 - ip1))  # replace sales, close a share of the gap
        else:
            hist1 = hist1[1:] + [d]
            y1 = (L1 + 1) * np.mean(hist1, 0) + ss1
            q = np.maximum(0, y1 - ip1)
            if policy == "loading" and t % 13 in (11, 12):
                q = q + 0.75 * mu                       # quarter-end push of 1.5 weeks
        pipe1[-1] = q
        Q = q.sum()                                     # primary sales
        on2 = on2 - Q
        so2.append(on2 < 0)
        ip2 = on2 + pipe2.sum()
        if policy == "smooth":                          # depot plans on secondary sales
            f2 = (1 - beta) * f2 + beta * d.sum()
            y2 = L2 * f2 + ss2
            P = max(0.0, f2 + alpha * (y2 - ip2))
        else:                                           # depot plans on distributor orders
            hist2 = hist2[1:] + [Q]
            y2 = (L2 + 1) * np.mean(hist2) + ss2
            P = max(0.0, y2 - ip2)
        pipe2[-1] = P
        q_all.append(Q)
        p_all.append(P)
        on1_all.append(np.maximum(on1, 0).sum())
        on2_all.append(max(on2, 0))
    s = slice(warm, T)
    Dsum = D.sum(1)[s]
    q_all, p_all = np.array(q_all)[s], np.array(p_all)[s]
    return {"var ratio primary": q_all.var() / Dsum.var(),
            "var ratio factory": p_all.var() / Dsum.var(),
            "peak/mean production": p_all.max() / p_all.mean(),
            "distributor stock wks": np.mean(on1_all[warm:]) / (N * mu),
            "depot stock wks": np.mean(on2_all[warm:]) / (N * mu),
            "distributor fill": np.sum(served[warm:]) / D[s].sum(),
            "distributor stock-out wks": np.mean(so1[warm:]),
            "depot stock-out wks": np.mean(so2[warm:])}, (sd_i, sd_c, N, z)


def part5():
    print("\nPart 5: multi-echelon chain, 20 distributors -> depot -> factory, 4 simulated years")
    print("  secondary demand 500 cases/week per distributor (sd 100 own + 40 common shock); "
          "lead times 1 week (depot->distributor), 2 weeks (factory->depot)")
    rows = []
    names = {"ma": "MA(4) order-up-to", "loading": "MA(4) + quarter-end loading",
             "smooth": "secondary-based, smoothed (a=0.3)"}
    for p, label in names.items():
        r, (sd_i, sd_c, N, z) = simulate_chain(p)
        rows.append({"policy": label, **r})
    df = pd.DataFrame(rows).set_index("policy")
    print(df.to_string(float_format=lambda v: f"{v:.3f}" if v < 1.0001 else f"{v:.2f}"))
    Lp, p = 2, 4
    print(f"  theory for one MA(4) order-up-to stage with lead time + review {Lp} weeks "
          f"(Chen et al. 2000): ratio = 1 + 2L/p + 2L^2/p^2 = {1 + 2 * Lp / p + 2 * Lp ** 2 / p ** 2:.2f}")
    # risk pooling
    T = 2
    rows = []
    for rho_lbl, sc in [("independent (no common shock)", 0.0), ("with common shock (as simulated)", sd_c)]:
        sd_each = np.sqrt(sd_i ** 2 + sc ** 2)
        dec = N * z * sd_each * np.sqrt(T)
        pooled = z * np.sqrt(N * sd_i ** 2 + N ** 2 * sc ** 2) * np.sqrt(T)
        rows.append({"demand correlation": rho_lbl, "SS at 20 distributors": dec,
                     "SS pooled at depot": pooled, "saving": 1 - pooled / dec})
    print(f"  risk pooling: safety stock (cases) for a {T}-week exposure at 95% CSL")
    print(pd.DataFrame(rows).set_index("demand correlation").to_string(
        float_format=lambda v: f"{v:.2f}" if v < 1 else f"{v:,.0f}"))
    return df


def main():
    t0 = time.time()
    part1()
    part2()
    part3()
    part4()
    part5()
    print(f"\nTotal runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
