"""Decision science and experimentation for an FMCG rollout (NumPy, pandas, SciPy only).

The story: trade marketing ran "Shelf Champion", a kirana visibility programme for
GlowSoap (a shelf strip, a hanger of sachets and a monthly display fee to the shop),
and wants to roll it out nationally. Every number below is synthetic and illustrative.

Part 1  Reading last year's pilot. 150 towns x 104 weeks of secondary sales (log scale),
        driven by town-specific growth, national seasonality (summer, Diwali), a rural
        post-harvest cycle and an urban competitor launch. The sales head picked 15
        "towns with momentum" (urban, fast-growing) for the pilot. True lift = +5%.
          before / after (26 weeks each, pilot towns only)        (the baseline)
          pilot vs other towns, post period only
          difference-in-differences (DiD, all other towns as control)
          matched markets + DiD (3 nearest towns on the pre-period trajectory)
          synthetic control (non-negative weights summing to 1, SciPy SLSQP)
        plus an in-time placebo (fake launch inside the pre-period), a placebo-in-space
        p-value for synthetic control, and a 100-replication Monte Carlo of bias and RMSE.
Part 2  Designing a proper test. Towns are randomised, outlets are measured, so outcomes
        are clustered. Variance components and the ICC are estimated from history, then
          sample size: outlets-as-iid formula vs design effect vs town level vs CUPED
          A/A tests: false-positive rate of an outlet-level t-test that ignores clusters
          power by number of towns per arm: town-level t-test vs CUPED (simulated + formula)
Part 3  The decision. Prior on the lift from past programmes, a breakeven lift from the
        programme cost, expected value of rolling out now, EVPI, expected value of sample
        information (EVSI) for each test size net of test cost and delay, the chosen test,
        its CUPED read-out, the posterior, and a decision memo.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # small matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.optimize import minimize, nnls  # noqa: E402

pd.set_option("display.width", 120)
TRUE_LIFT = 0.05                       # the programme's true effect on sales (+5%)
TAU = np.log1p(TRUE_LIFT)              # the same on the log scale
N_TOWNS, N_WEEKS, T0, N_PILOT = 150, 104, 78, 15   # launch in week 78, 26 post weeks


def pct(x):
    """Log-scale effect -> % lift."""
    return 100 * np.expm1(x)


# ===================================================================== Part 1: the pilot
def make_panel(rng):
    """Log weekly secondary sales y[town, week] from a factor model with known parameters."""
    t = np.arange(N_WEEKS)
    w = t % 52
    national = 0.05 * np.sin(2 * np.pi * (w - 26) / 52) + 0.12 * np.exp(-0.5 * ((w - 44) / 1.5) ** 2)
    rural_cycle = 0.08 * np.exp(-0.5 * ((w - 47) / 3) ** 2) - 0.05 * np.exp(-0.5 * ((w - 31) / 4) ** 2)
    competitor = (t >= 84) * np.minimum(1, (t - 83) / 6)          # urban competitor launch, ramps in
    a = rng.normal(np.log(8.0), 0.6, N_TOWNS)                       # level: Rs lakh / week
    g = rng.normal(0.06, 0.05, N_TOWNS)                             # log growth per year
    r = rng.beta(2, 2, N_TOWNS)                                     # rural share of the town's outlets
    n_load = rng.normal(1.0, 0.2, N_TOWNS)                          # festive sensitivity
    y = (a[:, None] + g[:, None] * t / 52 + n_load[:, None] * national
         + 2.0 * r[:, None] * rural_cycle - 0.06 * (1 - r)[:, None] * competitor
         + rng.normal(0, 0.03, (N_TOWNS, N_WEEKS)))
    # the sales head picks fast-growing urban towns ("towns with momentum")
    score = 1.6 * (g - g.mean()) / g.std() - 1.0 * (r - r.mean()) / r.std()
    p = np.exp(score)
    treated = rng.choice(N_TOWNS, N_PILOT, replace=False, p=p / p.sum())
    D = np.zeros(N_TOWNS, bool)
    D[treated] = True
    y[D, T0:] += TAU
    return y, D, g, r


def synth_weights_slsqp(target, donors):
    """min ||target - donors.T w||^2  s.t. w >= 0, sum w = 1 (series already de-meaned).
    Written as the textbook constrained QP and solved with SLSQP."""
    J = donors.shape[0]
    G = donors @ donors.T
    b = donors @ target

    def f(w):
        return w @ G @ w - 2 * b @ w

    def jac(w):
        return 2 * (G @ w - b)

    res = minimize(f, np.full(J, 1 / J), jac=jac, method="SLSQP", bounds=[(0, 1)] * J,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones(J)}],
                   options={"maxiter": 300, "ftol": 1e-12})
    return res.x


def synth_weights(target, donors, big=1e3):
    """Same QP, fast: non-negative least squares with the sum-to-one constraint appended as a
    heavily weighted extra row (exact in the limit; ~500x faster than SLSQP here)."""
    A = np.vstack([donors.T, big * np.ones(donors.shape[0])])
    return nnls(A, np.r_[target, big])[0]


def estimators(y, D, t0, t_end=None, with_weights=False):
    """All five estimates of the log lift for launch week t0 (post = t0 .. t_end-1)."""
    t_end = y.shape[1] if t_end is None else t_end
    pre, post = slice(0, t0), slice(t0, t_end)
    yt, yc = y[D], y[~D]
    out = {}
    w26 = slice(max(0, t0 - 26), t0)
    out["before / after (26 wk each)"] = yt[:, post].mean() - yt[:, w26].mean()
    out["pilot vs other towns, post only"] = yt[:, post].mean() - yc[:, post].mean()
    dt = yt[:, post].mean(1) - yt[:, pre].mean(1)
    dc = yc[:, post].mean(1) - yc[:, pre].mean(1)
    out["difference-in-differences"] = dt.mean() - dc.mean()
    # matched markets: 3 nearest control towns on the de-meaned pre-period trajectory
    zt = yt[:, pre] - yt[:, pre].mean(1, keepdims=True)
    zc = yc[:, pre] - yc[:, pre].mean(1, keepdims=True)
    dist = ((zt[:, None, :] - zc[None, :, :]) ** 2).sum(2)
    nn = np.argsort(dist, 1)[:, :3]
    out["matched markets (3 NN) + DiD"] = (dt - dc[nn].mean(1)).mean()
    # synthetic control on the pilot-town average, de-meaned (intercept free)
    target = yt[:, :t_end].mean(0)
    target = target - target[pre].mean()
    donors = yc[:, :t_end] - yc[:, pre].mean(1, keepdims=True)
    w = synth_weights(target[pre], donors[:, pre])
    gap = target - w @ donors
    out["synthetic control"] = gap[post].mean()
    if with_weights:
        return out, w, gap
    return out


def part1():
    rng = np.random.default_rng(42)
    y, D, g, r = make_panel(rng)
    print(f"Part 1: reading last year's pilot. {N_TOWNS} towns x {N_WEEKS} weeks of secondary sales; "
          f"{N_PILOT} pilot towns from week {T0}; true lift +{100 * TRUE_LIFT:.0f}%")
    print(f"  pilot towns were picked, not randomised: growth {100 * g[D].mean():.1f}%/yr vs "
          f"{100 * g[~D].mean():.1f}%/yr elsewhere, rural share {r[D].mean():.2f} vs {r[~D].mean():.2f}")
    est, w, gap = estimators(y, D, T0, with_weights=True)
    plc = estimators(y, D, 52, t_end=T0)          # in-time placebo: fake launch at week 52, true effect 0
    # placebo in space for the synthetic control: fake pilots drawn from non-pilot towns
    ctrl = np.flatnonzero(~D)
    prng = np.random.default_rng(7)
    fake = []
    for _ in range(200):
        Df = np.zeros(N_TOWNS, bool)
        Df[prng.choice(ctrl, N_PILOT, replace=False)] = True
        keep = ~D                                  # real pilot towns never act as donors
        fake.append(estimators(y[keep], Df[keep], T0)["synthetic control"])
    fake = np.array(fake)
    p_sc = (np.abs(fake) >= abs(est["synthetic control"])).mean()

    tab = pd.DataFrame({"lift est.": [f"{pct(v):+.1f}%" for v in est.values()],
                        "error vs truth (pt)": [f"{pct(v) - 100 * TRUE_LIFT:+.1f}" for v in est.values()],
                        "in-time placebo (truth 0)": [f"{pct(v):+.1f}%" for v in plc.values()]},
                       index=list(est.keys()))
    print(tab.to_string())
    top = np.argsort(w)[::-1][:5]
    t_pre = y[D, :T0].mean(0) - y[D, :T0].mean()
    d_pre = y[~D, :T0] - y[~D, :T0].mean(1, keepdims=True)
    w_sq = synth_weights_slsqp(t_pre, d_pre)
    print(f"  synthetic control weights: SLSQP and NNLS-with-sum-row agree to {np.abs(w_sq - w).max():.1e}")
    print(f"  synthetic control: {np.sum(w > 0.01)} donor towns with weight > 1%, top-5 weights "
          + ", ".join(f"{w[i]:.2f}" for i in top)
          + f"; pre-period RMSE {np.sqrt((gap[:T0] ** 2).mean()):.3f} log points")
    print(f"  placebo in space (200 fake 15-town pilots): sd {100 * fake.std():.1f} pt, "
          f"p-value {p_sc:.3f} for the +{pct(est['synthetic control']):.1f}% estimate")

    # Monte Carlo: same design, 100 fresh worlds
    mc = {k: [] for k in est}
    for s in range(100):
        yy, DD, _, _ = make_panel(np.random.default_rng(1000 + s))
        for k, v in estimators(yy, DD, T0).items():
            mc[k].append(pct(v))
    m = pd.DataFrame(mc)
    summ = pd.DataFrame({"mean est. %": m.mean(), "bias pt": m.mean() - 100 * TRUE_LIFT,
                         "sd pt": m.std(), "RMSE pt": np.sqrt(((m - 100 * TRUE_LIFT) ** 2).mean())})
    print("  Monte Carlo, 100 simulated pilots (true lift +5.0%):")
    print(summ.round(2).to_string())
    ba = m["before / after (26 wk each)"] / 100
    return ba.mean() - TRUE_LIFT, ba.std()


# ===================================================================== Part 2: test design
VC = dict(sd_town=0.20, sd_town_period=0.04, sd_outlet=0.60, sd_outlet_period=0.20)
M_OUTLETS = 50                         # panel outlets measured per town


def simulate_test(rng, n_sims, K, m=M_OUTLETS, tau=0.0):
    """Log 12-week outlet sales, pre and post, for n_sims tests with K towns per arm.
    Returns pre and post arrays of shape (n_sims, 2K, m); the first K towns are treated."""
    u = rng.normal(0, VC["sd_town"], (n_sims, 2 * K, 1))
    v = rng.normal(0, VC["sd_outlet"], (n_sims, 2 * K, m))
    pre = (u + rng.normal(0, VC["sd_town_period"], (n_sims, 2 * K, 1)) + v
           + rng.normal(0, VC["sd_outlet_period"], (n_sims, 2 * K, m)))
    post = (u + rng.normal(0, VC["sd_town_period"], (n_sims, 2 * K, 1)) + v
            + rng.normal(0, VC["sd_outlet_period"], (n_sims, 2 * K, m)))
    post[:, :K] += tau
    return pre, post


def town_level_tests(pre, post, K):
    """Return (estimate, se) per simulation for town-level t-test and town-level CUPED."""
    y, x = post.mean(2), pre.mean(2)                   # town means of log outlet sales
    a = np.r_[np.ones(K, bool), np.zeros(K, bool)]
    est = y[:, a].mean(1) - y[:, ~a].mean(1)
    se = np.sqrt(y[:, a].var(1, ddof=1) / K + y[:, ~a].var(1, ddof=1) / K)
    xc = x - x.mean(1, keepdims=True)
    theta = (xc * (y - y.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1)
    yc = y - theta[:, None] * xc                       # CUPED-adjusted town outcome
    est_c = yc[:, a].mean(1) - yc[:, ~a].mean(1)
    se_c = np.sqrt(yc[:, a].var(1, ddof=1) / K + yc[:, ~a].var(1, ddof=1) / K)
    return (est, se), (est_c, se_c)


def design_inputs():
    """Estimate variance components from one historical period of DMS data (200 towns)."""
    rng = np.random.default_rng(11)
    pre, post = simulate_test(rng, 1, 100)
    pre, post = pre[0], post[0]
    k, m = pre.shape
    # one-way ANOVA estimator of the ICC on one period
    tm = pre.mean(1)
    msb = m * tm.var(ddof=1)
    msw = ((pre - tm[:, None]) ** 2).sum() / (k * (m - 1))
    s2_between = max((msb - msw) / m, 0)
    icc = s2_between / (s2_between + msw)
    s2_outlet = s2_between + msw
    yb, xb = post.mean(1), pre.mean(1)
    s2_town = yb.var(ddof=1)
    rho = np.corrcoef(yb, xb)[0, 1]
    return dict(icc=icc, s2_outlet=s2_outlet, s2_town=s2_town, rho=rho, k=k, m=m)


def part2():
    d = design_inputs()
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    mde = np.log1p(0.05)
    m = d["m"]
    deff = 1 + (m - 1) * d["icc"]
    print(f"\nPart 2: designing a town-randomised test (outlet panel of {m} outlets per town, 12-week read)")
    print(f"  from history ({d['k']} towns): ICC {d['icc']:.3f}, outlet log-sales variance "
          f"{d['s2_outlet']:.3f}, town-mean variance {d['s2_town']:.4f}, "
          f"corr(town pre, town post) {d['rho']:.3f}")
    print(f"  design effect = 1 + (m - 1) x ICC = 1 + {m - 1} x {d['icc']:.3f} = {deff:.2f}")
    n_iid = 2 * z ** 2 * d["s2_outlet"] / mde ** 2
    k_town = 2 * z ** 2 * d["s2_town"] / mde ** 2
    k_cuped = 2 * z ** 2 * d["s2_town"] * (1 - d["rho"] ** 2) / mde ** 2
    rows = [("outlets treated as iid (wrong)", n_iid, n_iid / m),
            ("iid x design effect", n_iid * deff, n_iid * deff / m),
            ("town-level analysis", k_town * m, k_town),
            ("town-level + CUPED (pre-period)", k_cuped * m, k_cuped)]
    print(f"  sample size per arm for MDE +5%, alpha 5% two-sided, power 80%:")
    print(f"  {'method':<36}{'outlets':>10}{'towns':>8}")
    for name, n, k in rows:
        print(f"  {name:<36}{np.ceil(n):>10.0f}{np.ceil(k):>8.0f}")

    # A/A tests: is the false-positive rate really 5%?
    K, S = 30, 1000
    rng = np.random.default_rng(21)
    pre, post = simulate_test(rng, S, K, tau=0.0)
    a = np.r_[np.ones(K, bool), np.zeros(K, bool)]
    yt, yc = post[:, a].reshape(S, -1), post[:, ~a].reshape(S, -1)
    t_naive = (yt.mean(1) - yc.mean(1)) / np.sqrt(yt.var(1, ddof=1) / yt.shape[1] + yc.var(1, ddof=1) / yc.shape[1])
    (e1, s1), (e2, s2) = town_level_tests(pre, post, K)
    crit_o = stats.norm.ppf(0.975)
    crit_t = stats.t.ppf(0.975, 2 * K - 2)
    print(f"  A/A tests ({S} sims, {K} towns per arm, no true effect): false-positive rate at alpha 5%")
    print(f"    outlet-level t-test, ignores clustering   {np.mean(np.abs(t_naive) > crit_o):6.1%}")
    print(f"    town-level t-test                          {np.mean(np.abs(e1 / s1) > crit_t):6.1%}")
    print(f"    town-level CUPED                           {np.mean(np.abs(e2 / s2) > crit_t):6.1%}")

    print("  power for a true +5% lift, by towns per arm (simulated, 1000 sims; formula in brackets):")
    print(f"  {'towns/arm':>10}{'town t-test':>18}{'CUPED':>18}{'CUPED s.e.':>12}")
    for K in [10, 20, 30, 40, 60]:
        pre, post = simulate_test(np.random.default_rng(100 + K), 1000, K, tau=mde)
        (e1, s1), (e2, s2) = town_level_tests(pre, post, K)
        ct = stats.t.ppf(0.975, 2 * K - 2)
        f1 = stats.norm.cdf(mde / np.sqrt(2 * d["s2_town"] / K) - stats.norm.ppf(0.975))
        f2 = stats.norm.cdf(mde / np.sqrt(2 * d["s2_town"] * (1 - d["rho"] ** 2) / K) - stats.norm.ppf(0.975))
        print(f"  {K:>10}{np.mean(e1 / s1 > ct):>11.0%} ({f1:>3.0%}){np.mean(e2 / s2 > ct):>11.0%} ({f2:>3.0%})"
              f"{100 * s2.mean():>10.2f}pt")
    return d


# ===================================================================== Part 3: the decision
ADDR_SALES_CR = 900.0                  # GlowSoap sales in the outlets the rollout covers, Rs crore / yr
MARGIN = 0.40                          # contribution margin on incremental sales
OUTLETS = 300_000                      # outlets in the national rollout
FEE_PER_OUTLET_YR = 480.0              # display fee + material, Rs per outlet per year
HORIZON_MONTHS = 24                    # value the decision over two years
PRIOR_MEAN, PRIOR_SD = 0.03, 0.025     # lift prior from 6 past visibility programmes
TEST_MONTHS = 4                        # 12-week test + read-out and sign-off
TOWN_TEST_COST_CR = 0.015              # Rs 1.5 lakh per treated town (fees, merchandisers, audit)
FIXED_TEST_COST_CR = 0.25              # Rs 25 lakh fixed (design, outlet panel, analysis)


def e_pos(mu, sd):
    """E[max(0, X)] for X ~ N(mu, sd^2)."""
    if sd <= 0:
        return max(mu, 0.0)
    zz = mu / sd
    return mu * stats.norm.cdf(zz) + sd * stats.norm.pdf(zz)


def part3(d, ba_bias, ba_sd):
    yrs = HORIZON_MONTHS / 12
    cost = OUTLETS * FEE_PER_OUTLET_YR / 1e7 * yrs            # Rs crore over the horizon
    value_per_lift = ADDR_SALES_CR * MARGIN * yrs              # Rs crore per 1.0 of lift
    breakeven = cost / value_per_lift
    print(f"\nPart 3: go / no-go for the national rollout (illustrative economics, {HORIZON_MONTHS}-month horizon)")
    print(f"  cost Rs {cost:.1f} cr ({OUTLETS / 1e5:.0f} lakh outlets x Rs {FEE_PER_OUTLET_YR:.0f}/yr); "
          f"value Rs {value_per_lift / 100:.1f} cr per 1% lift (Rs {ADDR_SALES_CR:.0f} cr sales x "
          f"{MARGIN:.0%} margin) -> breakeven lift {100 * breakeven:.2f}%")

    def profit(lift):
        return lift * value_per_lift - cost

    mu0, sd0 = profit(PRIOR_MEAN), PRIOR_SD * value_per_lift
    ev_now = max(mu0, 0.0)
    evpi = e_pos(mu0, sd0) - ev_now
    print(f"  prior lift N({100 * PRIOR_MEAN:.1f}%, {100 * PRIOR_SD:.1f}%^2): P(lift > breakeven) "
          f"{1 - stats.norm.cdf(breakeven, PRIOR_MEAN, PRIOR_SD):.0%}; expected profit of rolling out now "
          f"Rs {mu0:+.1f} cr -> best action without a test: {'ROLL OUT' if mu0 > 0 else 'do nothing'} "
          f"(EV Rs {ev_now:.1f} cr)")
    print(f"  EVPI (value of knowing the lift exactly) = Rs {evpi:.1f} cr: no test is worth more than this")

    s2c = d["s2_town"] * (1 - d["rho"] ** 2)
    delay = 1 - TEST_MONTHS / HORIZON_MONTHS                   # share of the horizon left after the test
    rows = []
    for K in [10, 20, 30, 40, 60, 80, 120]:
        se = np.sqrt(2 * s2c / K)                              # CUPED s.e. of the log lift
        # preposterior: the posterior mean is normal with sd = prior_sd^2 / sqrt(prior_sd^2 + se^2)
        sd_pm = PRIOR_SD ** 2 / np.sqrt(PRIOR_SD ** 2 + se ** 2)
        ev_test = e_pos(mu0, sd_pm * value_per_lift) * delay
        tcost = FIXED_TEST_COST_CR + K * TOWN_TEST_COST_CR
        rows.append((K, 100 * se, ev_test - ev_now, tcost, ev_test - ev_now - tcost))
    t = pd.DataFrame(rows, columns=["towns/arm", "s.e. pt", "EVSI cr", "test cost cr", "net value cr"])
    print("  value of a test (CUPED design from Part 2; EVSI already net of the 4-month delay):")
    print(t.round(2).to_string(index=False))
    best = t.loc[t["net value cr"].idxmax()]
    K = int(best["towns/arm"])
    print(f"  -> best test: {K} towns per arm (net value Rs {best['net value cr']:.1f} cr vs EVPI Rs {evpi:.1f} cr)")

    # how good is each decision rule? 200k worlds with the true lift drawn from the prior
    rng = np.random.default_rng(5)
    L = rng.normal(PRIOR_MEAN, PRIOR_SD, 200_000)
    se_k = float(t.loc[t["towns/arm"] == K, "s.e. pt"].iloc[0]) / 100
    tcost = FIXED_TEST_COST_CR + K * TOWN_TEST_COST_CR
    l_hat = L + rng.normal(0, se_k, L.size)
    l_ba = L + ba_bias + rng.normal(0, ba_sd, L.size)
    w_post = PRIOR_SD ** 2 / (PRIOR_SD ** 2 + se_k ** 2)
    pm_all = PRIOR_MEAN + w_post * (l_hat - PRIOR_MEAN)
    good = L > breakeven
    pol = [("never roll out", np.zeros(L.size, bool), 1.0, 0.0),
           ("roll out now, no test", np.ones(L.size, bool), 1.0, 0.0),
           ("pilot before/after > breakeven", l_ba > breakeven, 1.0, 0.0),
           ("test, go if p < 0.05 and lift > 0", l_hat / se_k > stats.norm.ppf(0.975), delay, tcost),
           ("test, go if expected profit > 0", pm_all > breakeven, delay, tcost),
           ("perfect information (EVPI ceiling)", good, 1.0, 0.0)]
    print(f"  decision rules over 200k simulated worlds (true lift ~ prior; test = {K} towns/arm, CUPED):")
    print(f"  {'rule':<38}{'P(go)':>7}{'wrong calls':>13}{'E[profit] cr':>14}")
    for name, go_, sc, c in pol:
        prof = np.where(go_, profit(L) * sc, 0.0) - c
        print(f"  {name:<38}{go_.mean():>7.0%}{np.mean(go_ != good):>13.0%}{prof.mean():>14.2f}")

    # run that test (true lift +5%) and read it
    pre, post = simulate_test(np.random.default_rng(6), 1, K, tau=TAU)
    (e1, s1), (e2, s2) = town_level_tests(pre, post, K)
    est, se = e2[0], s2[0]
    df = 2 * K - 2
    pval = 2 * stats.t.sf(abs(est / se), df)
    lo, hi = est - stats.t.ppf(0.975, df) * se, est + stats.t.ppf(0.975, df) * se
    lift = np.expm1(est)
    post_prec = 1 / PRIOR_SD ** 2 + 1 / se ** 2
    pm = (PRIOR_MEAN / PRIOR_SD ** 2 + lift / se ** 2) / post_prec
    psd = np.sqrt(1 / post_prec)
    p_be = 1 - stats.norm.cdf(breakeven, pm, psd)
    exp_profit = profit(pm) * delay
    sd_profit = psd * value_per_lift * delay
    loss_go = e_pos(-exp_profit, sd_profit)        # expected loss of GO (profit < 0 part)
    p10, p90 = exp_profit + stats.norm.ppf([0.1, 0.9]) * sd_profit
    print(f"  the test we ran ({K} towns per arm; true lift +5.0%):")
    print(f"    town t-test, no CUPED  lift {pct(e1[0]):+.1f}% (s.e. {100 * s1[0]:.1f} pt)")
    print(f"    CUPED                  lift {pct(est):+.1f}% (s.e. {100 * se:.1f} pt), 95% CI "
          f"[{pct(lo):+.1f}%, {pct(hi):+.1f}%], p = {pval:.4f}")
    print(f"    posterior (with prior) lift {100 * pm:.1f}% +/- {100 * psd:.1f} pt; "
          f"P(lift > breakeven {100 * breakeven:.1f}%) = {p_be:.0%}")
    print(f"    rollout profit over the remaining {HORIZON_MONTHS - TEST_MONTHS} months: "
          f"expected Rs {exp_profit:+.1f} cr, P10 Rs {p10:+.1f} cr, P90 Rs {p90:+.1f} cr; expected loss of GO Rs {loss_go:.1f} cr")
    go = exp_profit > 0
    print("\n  DECISION MEMO (one screen for leadership)")
    print(f"    Ask      : roll Shelf Champion out to {OUTLETS / 1e5:.0f} lakh outlets, Rs {cost / yrs:.1f} cr/yr.")
    print(f"    Evidence : randomised test in {2 * K} towns, 12 weeks: sales {pct(est):+.1f}% "
          f"(95% CI {pct(lo):+.1f}% to {pct(hi):+.1f}%).")
    print(f"               Last year's pilot read by before/after overstated the lift; do not use it.")
    print(f"    Economics: breakeven lift {100 * breakeven:.1f}%. Chance we clear it {p_be:.0%}. "
          f"Expected profit Rs {exp_profit:+.1f} cr (P10 {p10:+.1f}, P90 {p90:+.1f}).")
    if go:
        print("    Decision : GO, in two waves, with 10% of towns held back as a control; stop wave 2 if the")
        print("               wave-1 read against the holdout is below breakeven.")
    else:
        print("    Decision : NO-GO at this cost. Re-test a cheaper version (lower fee or fewer outlets) if the")
        print("               category team wants another try.")


def main():
    t0 = time.time()
    ba_bias, ba_sd = part1()
    d = part2()
    part3(d, ba_bias, ba_sd)
    print(f"\nTotal runtime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
