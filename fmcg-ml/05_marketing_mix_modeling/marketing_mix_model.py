"""Bayesian marketing mix model (MMM) with adstock, Hill saturation, ROI priors and
lift-test calibration, then budget reallocation (NumPy + SciPy only).

Part 1  Three years of weekly national data for "Brand A shampoo" (synthetic, ₹ crore).
        Sales = base + trend + season + Diwali + price + four media channels (TV, digital,
        print, in-store), each passed through geometric adstock and a Hill curve with
        KNOWN true parameters. TV and digital are both pushed before Diwali, so they are
        highly correlated. Baselines for channel ROI:
          spend share        (every channel gets the same ROI)
          last-touch digital (platform-reported ROAS; TV / print / in-store get nothing)
          OLS on raw spend   (no carry-over, no saturation)
Part 2  The same structural MMM fitted three ways:
          max likelihood, flat priors  (collinear channels -> unstable split)
          Bayesian, weak ROI priors    (MAP -> Laplace -> random-walk Metropolis)
          Bayesian + a geo lift test on digital used as an informative ROI prior
        Recovery of ROI and adstock decay against the truth, posterior correlation of
        the TV and digital ROI, and convergence (R-hat over two chains).
Part 3  ROI vs marginal ROI and response curves from the calibrated posterior.
Part 4  Budget reallocation for next year with scipy.optimize (SLSQP, fixed total budget,
        per-channel bounds). Each plan is scored under the TRUE response curves.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # tiny matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

CH = ["TV", "Digital", "Print", "In-store"]
C = len(CH)
N = 156                                   # weeks: Apr 2022 - Mar 2025 (three Indian FYs)
# true media parameters (illustrative, not any real brand)
TRUE_DECAY = np.array([0.60, 0.25, 0.30, 0.10])     # geometric adstock carry-over per week
TRUE_K = np.array([1.8, 2.0, 1.0, 2.5])              # half-saturation, ₹ crore adstocked / week
TRUE_S = np.array([2.0, 1.0, 1.0, 1.0])              # Hill shape (TV is S-shaped)
TRUE_BETA = np.array([6.0, 5.0, 0.6, 6.0])           # max weekly contribution, ₹ crore
LIFT_SEED = 1
GROSS_MARGIN = 0.50                                  # contribution margin on extra sales

pd.set_option("display.width", 120)


# ===================================================================== building blocks
def adstock(x, decay):
    """Normalised geometric adstock a_t = (1-d) x_t + d a_{t-1}; x is (..., T)."""
    return lfilter([1.0 - decay], [1.0, -decay], x, axis=-1)


def adstock_rows(X, dec):
    """Same recursion for all channels at once, each with its own decay (C, T):
    a_t = (1-d) d^t * sum_{k<=t} d^-k x_k. Decay is kept in [0.02, 0.98] so d^-t stays finite."""
    t = np.arange(X.shape[1])
    logd = np.log(dec)[:, None]
    return (1 - dec)[:, None] * np.exp(logd * t) * np.cumsum(X * np.exp(-logd * t), axis=1)


def hill(a, K, S):
    r = np.exp(S * (np.log(np.maximum(K, 1e-12)) - np.log(np.maximum(a, 1e-12))))   # (K/a)^S
    return 1.0 / (1.0 + r)


def media_contrib(X, decay, K, S, beta):
    """X: (C, T) spend. Returns (C, T) contribution in ₹ crore."""
    A = np.stack([adstock(X[c], decay[c]) for c in range(len(decay))])
    return beta[:, None] * hill(A, K[:, None], S[:, None])


# ===================================================================== Part 1: data
def make_data(seed=11):
    rng = np.random.default_rng(seed)
    t = np.arange(N)
    woy = t % 52                                     # week of FY, week 0 = first week of April
    diwali = np.zeros(N)
    for y in range(3):                               # Diwali ~ week 29-31 of the FY
        diwali[52 * y + 29: 52 * y + 31] = 1.0
        diwali[52 * y + 28] = diwali[52 * y + 31] = 0.5
    pre_fest = np.zeros(N)                           # media build-up window before Diwali
    for y in range(3):
        pre_fest[52 * y + 23: 52 * y + 31] = 1.0

    # TV: 4-on / 3-off bursts, heavy before Diwali and in summer (IPL)
    tv = np.where((t % 7) < 4, 3.2, 0.3) + 4.5 * pre_fest
    tv += np.where((woy >= 0) & (woy < 8), 1.5, 0.0)
    tv *= rng.lognormal(0, 0.15, N)
    # Digital: always-on, follows TV bursts and the festive push (the collinearity)
    dig = 0.9 + 0.22 * tv + 1.0 * pre_fest + rng.lognormal(-1.5, 0.6, N)
    # Print: a few festival and launch insertions
    prt = 0.15 + 1.2 * pre_fest * (rng.random(N) < 0.6) + 0.8 * (rng.random(N) < 0.08)
    # In-store (paid visibility, POSM) in quarterly drives, independent of the TV calendar
    ins = 0.3 + 1.3 * (((t // 4) % 3) == 0) * rng.lognormal(0, 0.25, N)
    X = np.stack([tv, dig, prt, ins])

    price = 1.0 + 0.04 * (t >= 40) + 0.05 * (t >= 95) + 0.03 * (t >= 130)   # price increases
    price = price * (1 - 0.03 * diwali)                                       # festive offers
    season = 2.5 * np.sin(2 * np.pi * woy / 52) + 1.2 * np.cos(2 * np.pi * woy / 52) \
        + 0.8 * np.sin(4 * np.pi * woy / 52)
    base = 38.0 + 0.04 * t + season + 5.0 * diwali - 25.0 * (price - 1.0)
    contrib = media_contrib(X, TRUE_DECAY, TRUE_K, TRUE_S, TRUE_BETA)
    sales = base + contrib.sum(0) + rng.normal(0, 1.2, N)

    # last-touch: online orders preceded by an ad click. Platforms credit a share of the true
    # digital effect plus organic online buyers who happened to click (more clicks, more credit).
    online_base = 0.10 * base
    last_touch = 0.6 * contrib[1] + 0.35 * online_base * dig / dig.mean()

    df = pd.DataFrame({"t": t, "sales": sales, "price": price, "diwali": diwali,
                       **{CH[c]: X[c] for c in range(C)}})
    return df, X, contrib, last_touch


def controls(df):
    t = df["t"].to_numpy()
    w = 2 * np.pi * (t % 52) / 52
    return np.column_stack([np.ones(N), t / 52, np.sin(w), np.cos(w), np.sin(2 * w),
                            np.cos(2 * w), df["diwali"], df["price"] - 1.0])


def part1(df, X, contrib, last_touch):
    spend = X.sum(1)
    true_roi = contrib.sum(1) / spend
    corr = np.corrcoef(X)
    print(f"Part 1: {N} weeks of Brand A shampoo, national, ₹ crore (synthetic, illustrative)")
    print(f"  mean weekly sales ₹{df.sales.mean():.1f} cr; media = "
          f"{contrib.sum() / df.sales.sum():.0%} of sales; total media spend ₹{spend.sum():.0f} cr")
    print("  spend correlation: TV-Digital {:.2f}, TV-Print {:.2f}, TV-In-store {:.2f}, "
          "Digital-In-store {:.2f}".format(corr[0, 1], corr[0, 2], corr[0, 3], corr[1, 3]))

    share_roi = np.full(C, contrib.sum() / spend.sum())       # generous: true total, split by spend
    lt_roi = np.array([0.0, last_touch.sum() / spend[1], 0.0, 0.0])
    Z = np.column_stack([controls(df), X.T])
    coef, *_ = np.linalg.lstsq(Z, df.sales.to_numpy(), rcond=None)
    ols_roi = coef[-C:]
    res = pd.DataFrame({"spend ₹cr": spend, "true ROI": true_roi, "spend share": share_roi,
                        "last-touch": lt_roi, "OLS raw spend": ols_roi}, index=CH)
    print("  ROI = incremental sales ₹ / ₹ spent, over the 3 years")
    print(res.round(2).to_string().replace("\n", "\n    ").join(["    ", ""]))
    return true_roi, res


# ===================================================================== Part 2: Bayesian MMM
# parameter vector: 8 linear controls | per channel log ROI, logit decay, log K, log S | log sigma
NL = 8
IDX_ROI = slice(NL, NL + C)
IDX_DEC = slice(NL + C, NL + 2 * C)
IDX_K = slice(NL + 2 * C, NL + 3 * C)
IDX_S = slice(NL + 3 * C, NL + 4 * C)
D = NL + 4 * C + 1


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class MMM:
    """Additive MMM. Media coefficients are parameterised by ROI (as in Meridian), so a
    prior or a lift-test result on ROI goes straight in."""

    def __init__(self, df, X, prior_roi_mu, prior_roi_sd, flat=False):
        self.y = df.sales.to_numpy()
        self.Z = controls(df)
        self.X = X
        self.spend = X.sum(1)
        self.mean_spend = X.mean(1)
        self.flat = flat
        self.roi_mu, self.roi_sd = np.log(prior_roi_mu), np.asarray(prior_roi_sd)
        # Hill shape prior: TV needs reach before it works (S-shaped), others concave
        self.shape_mu = np.log(np.array([1.6, 1.0, 1.0, 1.0]))
        # priors on carry-over by channel type: TV long, digital and in-store short
        self.dec_mu = np.log(np.array([0.5, 0.3, 0.3, 0.2]) / (1 - np.array([0.5, 0.3, 0.3, 0.2])))

    def unpack(self, th):
        roi = np.exp(th[IDX_ROI])
        dec = np.clip(sigmoid(th[IDX_DEC]), 0.02, 0.98)
        K = np.exp(th[IDX_K]) * self.mean_spend
        S = np.exp(th[IDX_S])
        return roi, dec, K, S

    def curves(self, th):
        roi, dec, K, S = self.unpack(th)
        H = hill(adstock_rows(self.X, dec), K[:, None], S[:, None])
        beta = roi * self.spend / np.maximum(H.sum(1), 1e-9)
        return beta, dec, K, S, beta[:, None] * H

    def log_post(self, th):
        if np.any(np.abs(th[NL:]) > 8):
            return -np.inf
        beta, dec, K, S, M = self.curves(th)
        mu = self.Z @ th[:NL] + M.sum(0)
        sig = np.exp(th[-1])
        ll = -N * th[-1] - 0.5 * np.sum((self.y - mu) ** 2) / sig ** 2
        if self.flat:                       # flat priors, but keep shape and K in a sane box
            return ll if np.all(np.abs(th[IDX_K]) < 3) and np.all(np.abs(th[IDX_S]) < 1.5) else -np.inf
        lp = -0.5 * np.sum((th[:NL] / 50.0) ** 2)
        lp += -0.5 * np.sum(((th[IDX_ROI] - self.roi_mu) / self.roi_sd) ** 2)
        lp += -0.5 * np.sum(((th[IDX_DEC] - self.dec_mu) / 0.8) ** 2)
        lp += -0.5 * np.sum((th[IDX_K] / 0.8) ** 2)                    # K near mean spend
        lp += -0.5 * np.sum(((th[IDX_S] - self.shape_mu) / 0.4) ** 2)
        lp += -0.5 * ((th[-1] - np.log(1.5)) / 1.0) ** 2
        return ll + lp

    def start(self):
        th = np.zeros(D)
        th[IDX_DEC] = self.dec_mu
        th[IDX_S] = self.shape_mu
        th[-1] = np.log(1.5)
        coef, *_ = np.linalg.lstsq(self.Z, self.y - 1.0 * self.X.sum(0), rcond=None)
        th[:NL] = coef
        return th

    def fill_linear(self, nl):
        """Given the media and noise parameters, the 8 control coefficients have a closed-form
        conditional mode (ridge with the Normal(0, 50^2) prior), so the optimiser only searches
        the 17 nonlinear parameters."""
        th = np.concatenate([np.zeros(NL), nl])
        M = self.curves(th)[4].sum(0)
        lam = 0.0 if self.flat else np.exp(2 * nl[-1]) / 50.0 ** 2
        th[:NL] = np.linalg.solve(self.Z.T @ self.Z + lam * np.eye(NL), self.Z.T @ (self.y - M))
        return th

    def map(self, n_starts=4, rng=None):
        best, best_f = None, np.inf
        for s in range(n_starts):
            nl0 = self.start()[NL:]
            if s:
                nl0[:-1] += rng.normal(0, 0.5, len(nl0) - 1)
            f = lambda nl: min(-self.log_post(self.fill_linear(nl)), 1e12)   # noqa: E731
            if not np.isfinite(f(nl0)):
                continue
            r = minimize(f, nl0, method="L-BFGS-B", options={"maxiter": 2000})
            if r.fun < best_f:
                best, best_f = self.fill_linear(r.x), r.fun
        return best


def laplace_cov(f, th, eps=1e-3):
    """Inverse of the numerical Hessian of -log posterior at the mode (made positive definite)."""
    d = len(th)
    Hm = np.zeros((d, d))
    f0 = f(th)
    E = np.eye(d) * eps
    fp = np.array([f(th + E[i]) for i in range(d)])
    fm = np.array([f(th - E[i]) for i in range(d)])
    for i in range(d):
        Hm[i, i] = (fp[i] - 2 * f0 + fm[i]) / eps ** 2
        for j in range(i):
            Hm[i, j] = Hm[j, i] = (f(th + E[i] + E[j]) - fp[i] - fp[j] + f0) / eps ** 2
    w, V = np.linalg.eigh(Hm)
    w = np.maximum(w, 1e-2)
    return (V / w) @ V.T


def metropolis(model, th0, cov, n_iter, rng):
    """Random-walk Metropolis. Burn-in (first 40%) starts from a Laplace-shaped proposal,
    tunes the step size toward ~25% acceptance and, half-way, re-shapes the proposal with
    the covariance of the draws so far (adaptive Metropolis). Then a fixed kernel."""
    Lc = np.linalg.cholesky(cov)
    scale = 2.38 / np.sqrt(D)
    th, lp = th0.copy(), model.log_post(th0)
    out, hist, acc, burn = [], [], 0, int(0.4 * n_iter)
    for i in range(n_iter):
        prop = th + scale * (Lc @ rng.standard_normal(D))
        lpp = model.log_post(prop)
        if np.log(rng.random()) < lpp - lp:
            th, lp = prop, lpp
            acc += 1
        if i < burn:
            if i % 200 == 199:                       # aim for ~25% acceptance
                scale *= np.exp(acc / 200 - 0.25)
                acc = 0
            if i >= burn // 4 and i % 5 == 0:
                hist.append(th.copy())
            if i == burn // 2:                       # re-shape the proposal from burn-in draws
                Lc = np.linalg.cholesky(np.cov(np.array(hist).T) + 1e-6 * np.eye(D))
                scale = 2.38 / np.sqrt(D)
        elif i % 10 == 0:
            out.append(th.copy())
    return np.array(out), acc / (n_iter - burn)


def rhat(chains):
    """Gelman-Rubin R-hat for a scalar; chains is (m, n)."""
    n = chains.shape[1]
    B = n * chains.mean(1).var(ddof=1)
    W = chains.var(1, ddof=1).mean()
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def fit_bayes(model, rng, n_iter=30_000):
    th_map = model.map(n_starts=4, rng=rng)
    cov = laplace_cov(lambda z: -model.log_post(z), th_map)
    chains, accs = [], []
    for _ in range(2):
        start = th_map + 0.5 * np.linalg.cholesky(cov) @ rng.standard_normal(D)
        while not np.isfinite(model.log_post(start)):
            start = th_map + 0.1 * np.linalg.cholesky(cov) @ rng.standard_normal(D)
        s, a = metropolis(model, start, cov, n_iter, rng)
        chains.append(s)
        accs.append(a)
    return th_map, np.array(chains), np.mean(accs)


def part2(df, X, true_roi):
    rng = np.random.default_rng(3)
    # A 6-week geo lift test on digital (some states dark, others on). The readout is the true
    # digital ROI plus measurement noise. In practice: GeoLift / matched markets, module 08.
    lift_se = 0.25
    lift_est = true_roi[1] + np.random.default_rng(LIFT_SEED).normal(0, lift_se)
    print(f"\nPart 2: structural MMM (adstock + Hill), {D} parameters")
    print(f"  geo lift test on digital: ROI {lift_est:.2f} (s.e. {lift_se:.2f})")

    weak_mu, weak_sd = np.ones(C), np.full(C, 0.7)
    cal_mu, cal_sd = weak_mu.copy(), weak_sd.copy()
    cal_mu[1], cal_sd[1] = lift_est, lift_se / lift_est          # log-normal with that s.e.

    flat = MMM(df, X, weak_mu, weak_sd, flat=True)
    th_mle = flat.map(n_starts=6, rng=rng)
    # how stable is the flat fit? refit on 8 bootstrap-residual replicates of the sales series
    mu_hat = flat.Z @ th_mle[:NL] + flat.curves(th_mle)[4].sum(0)
    resid = flat.y - mu_hat
    boot_th = []
    for b in range(8):
        dfb = df.copy()
        dfb["sales"] = mu_hat + rng.choice(resid, N)
        mb = MMM(dfb, X, weak_mu, weak_sd, flat=True)
        boot_th.append(mb.map(n_starts=2, rng=rng))
    boot_th = np.array(boot_th)
    boot = np.exp(boot_th[:, IDX_ROI])

    fits = {}
    for name, (mu, sd) in {"weak prior": (weak_mu, weak_sd),
                           "prior + lift test": (cal_mu, cal_sd)}.items():
        m = MMM(df, X, mu, sd)
        th_map, chains, acc = fit_bayes(m, rng)
        fits[name] = (m, chains.reshape(-1, D), chains, acc)

    rows = []
    for c in range(C):
        r = {"true": true_roi[c], "flat MLE": np.exp(th_mle[NL + c]),
             "refit range": f"{boot[:, c].min():.2f}-{boot[:, c].max():.2f}"}
        for name, (m, S, ch, acc) in fits.items():
            roi = np.exp(S[:, NL + c])
            lo, hi = np.percentile(roi, [5, 95])
            r[name] = f"{np.median(roi):.2f} [{lo:.2f}, {hi:.2f}]"
        rows.append(r)
    t1 = pd.DataFrame(rows, index=CH)
    t1["true"] = t1["true"].round(2)
    t1["flat MLE"] = t1["flat MLE"].round(2)
    print("  channel ROI (Bayesian columns: posterior median [90% interval])")
    print(t1.to_string().replace("\n", "\n    ").join(["    ", ""]))

    print("  adstock decay (carry-over per week): true vs posterior mean, calibrated model")
    S_cal = fits["prior + lift test"][1]
    dec = sigmoid(S_cal[:, IDX_DEC]).mean(0)
    print("    " + ", ".join(f"{CH[c]} {TRUE_DECAY[c]:.2f} vs {dec[c]:.2f}" for c in range(C)))
    for name, (m, S, ch, acc) in fits.items():
        rh = max(rhat(ch[:, :, NL + c]) for c in range(C))
        tot = np.exp(S[:, IDX_ROI]) * m.spend
        print(f"  {name:<18} total media effect ₹{np.median(tot.sum(1)):.0f} cr "
              f"(true {(true_roi * m.spend).sum():.0f}); max R-hat {rh:.3f}; acceptance {acc:.0%}")
    return th_mle, flat, boot_th, fits


# ===================================================================== Part 3 and 4
def plan_contrib(mult, A, beta, K, S):
    """Total contribution next year when spend pattern c is scaled by mult[c].
    A: (draws, C, T) adstock of last year's pattern (adstock is linear, so it scales)."""
    return (beta[..., None] * hill(mult[None, :, None] * A, K[..., None], S[..., None])).sum((1, 2))


def draws_for_plan(model, samples, pattern, n_draws=300, rng=None):
    idx = rng.choice(len(samples), n_draws, replace=False) if len(samples) > n_draws \
        else np.arange(len(samples))
    out = []
    for th in samples[idx]:
        beta, dec, K, S, _ = model.curves(th)
        A = np.stack([adstock(pattern[c], dec[c]) for c in range(C)])
        out.append((A, beta, K, S))
    A, beta, K, S = (np.array(z) for z in zip(*out))
    return A, beta, K, S


def true_curves(pattern):
    A = np.stack([adstock(pattern[c], TRUE_DECAY[c]) for c in range(C)])[None]
    return A, TRUE_BETA[None], TRUE_K[None], TRUE_S[None]


def part3(model, samples, pattern, rng):
    P = draws_for_plan(model, samples, pattern, rng=rng)
    T = true_curves(pattern)
    spend = pattern.sum(1)
    print("\nPart 3: next-year response from the calibrated posterior (last year's flighting, scaled)")
    rows = []
    for c in range(C):
        e = np.eye(C)[c]
        for lab, Q in (("est", P), ("true", T)):
            base = plan_contrib(np.ones(C), *Q)
            up = plan_contrib(np.ones(C) + 0.1 * e, *Q)
            contrib_c = (Q[1][:, c, None] * hill(Q[0][:, c], Q[2][:, c, None], Q[3][:, c, None])).sum(1)
            if lab == "est":
                roi_e, mroi_e = np.median(contrib_c) / spend[c], np.median((up - base) / (0.1 * spend[c]))
                mroi_lo, mroi_hi = np.percentile((up - base) / (0.1 * spend[c]), [5, 95])
            else:
                roi_t, mroi_t = contrib_c[0] / spend[c], (up - base)[0] / (0.1 * spend[c])
        rows.append({"spend ₹cr": spend[c], "ROI est": roi_e, "ROI true": roi_t,
                     "mROI est": mroi_e, "mROI 90%": f"{mroi_lo:.2f}-{mroi_hi:.2f}",
                     "mROI true": mroi_t})
    t = pd.DataFrame(rows, index=CH)
    print("  ROI = sales per ₹ at current spend; mROI = extra sales per extra ₹ (next 10% of budget);"
          " est = posterior median")
    print(t.round(2).to_string().replace("\n", "\n    ").join(["    ", ""]))

    levels = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
    print("  response curves: yearly contribution ₹ cr, posterior mean (true),"
          " at a multiple of current spend")
    print("    " + f"{'channel':<10}" + "".join(f"{f'{m:g}x':>15}" for m in levels))
    for c in range(C):
        cells = []
        for m in levels:
            mult = np.ones(C)
            mult[c] = m
            f = lambda Q: (Q[1][:, c, None] * hill(m * Q[0][:, c], Q[2][:, c, None],  # noqa: E731
                                                   Q[3][:, c, None])).sum(1)
            cells.append(f"{f(P).mean():.0f} ({f(T)[0]:.0f})")
        print("    " + f"{CH[c]:<10}" + "".join(f"{s:>15}" for s in cells))
    return P, T


def optimise(Q, spend, lo=0.3, hi=3.0):
    B = spend.sum()
    obj = lambda m: -plan_contrib(m, *Q).mean() / 100.0                        # noqa: E731
    cons = {"type": "eq", "fun": lambda m: (m @ spend - B) / B}
    best = None
    for m0 in (np.ones(C), np.full(C, 1.0) + np.array([-0.3, 0.6, 0.0, 0.3])):
        m0 = m0 * B / (m0 @ spend)
        r = minimize(obj, m0, method="SLSQP", bounds=[(lo, hi)] * C, constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def part4(flat, th_mle, boot_th, fits, pattern, P_cal, T, rng):
    spend = pattern.sum(1)
    B = spend.sum()
    print(f"\nPart 4: reallocate next year's ₹{B:.0f} cr (same total), each channel 0.3x-3x of last year")
    plans = {"current split": np.ones(C)}
    lt = np.ones(C)                                  # last-touch rule: 30% of the rest -> digital
    moved = 0.3 * (spend.sum() - spend[1])
    lt[[0, 2, 3]] = 0.7
    lt[1] = 1 + moved / spend[1]
    plans["last-touch: 30% to digital"] = lt
    plans["MMM flat MLE"] = optimise(draws_for_plan(flat, th_mle[None], pattern, rng=rng), spend)
    refit_plans = [optimise(draws_for_plan(flat, th[None], pattern, rng=rng), spend) for th in boot_th]
    m_w, S_w = fits["weak prior"][0], fits["weak prior"][1]
    plans["Bayes MMM, weak prior"] = optimise(draws_for_plan(m_w, S_w, pattern, rng=rng), spend)
    plans["Bayes MMM + lift test"] = optimise(P_cal, spend)
    plans["oracle (true curves)"] = optimise(T, spend)
    base = plan_contrib(np.ones(C), *T)[0]
    print(f"    {'plan':<28}" + "".join(f"{c:>9}" for c in CH)
          + f"{'true media sales':>18}{'vs current':>12}{'extra margin':>14}")
    for name, m in plans.items():
        v = plan_contrib(m, *T)[0]
        print(f"    {name:<28}" + "".join(f"{x:>9.1f}" for x in m * spend)
              + f"{v:>18.0f}{(v - base) / base:>+12.1%}{GROSS_MARGIN * (v - base):>+14.0f}")
    v = np.array([plan_contrib(m, *T)[0] for m in refit_plans])
    print(f"    flat-MLE plans from the 8 refits: true media sales {v.min():.0f} to {v.max():.0f} "
          f"({(v.min() - base) / base:+.1%} to {(v.max() - base) / base:+.1%}); "
          f"digital budget {min(m[1] for m in refit_plans) * spend[1]:.0f} to "
          f"{max(m[1] for m in refit_plans) * spend[1]:.0f} cr")
    print("    (channel columns: ₹ cr per year; 'true media sales' = incremental sales ₹ cr under the"
          " true curves; extra margin at 50% gross margin)")


def main():
    t0 = time.time()
    df, X, contrib, last_touch = make_data()
    true_roi, _ = part1(df, X, contrib, last_touch)
    th_mle, flat, boot_th, fits = part2(df, X, true_roi)
    rng = np.random.default_rng(5)
    pattern = X[:, -52:]                             # plan next year on last year's flighting
    m_cal, S_cal = fits["prior + lift test"][0], fits["prior + lift test"][1]
    P_cal, T = part3(m_cal, S_cal, pattern, rng)
    part4(flat, th_mle, boot_th, fits, pattern, P_cal, T, rng)
    print(f"\nruntime {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
