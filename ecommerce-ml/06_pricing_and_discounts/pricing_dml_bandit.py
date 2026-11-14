"""Causal price elasticity with Double ML, budget-constrained discount allocation and a
contextual Thompson-sampling discount bandit (NumPy only).

Part 1  City-tier x category x day sales. The pricing engine sets price from demand
        signals (festive days, traffic, competitor gap, stock), nonlinearly, so price is
        confounded with demand. True elasticity differs by city tier.
          naive log-log OLS              (the biased baseline)
          OLS + linear controls          (still biased: confounding is nonlinear)
          DML, cross-fitted GBDT nuisances, residual-on-residual   (Chernozhukov et al. 2018)
          DML with a tier-interacted final stage -> heterogeneous elasticity
Part 2  Use the elasticities: margin-optimal price per tier, then a festive discount
        budget split across 12 segments by Lagrangian relaxation vs a flat discount.
Part 3  Contextual bandit choosing a coupon level per visitor: linear Thompson sampling
        vs Beta-Bernoulli Thompson (no context) vs uniform random, on regret.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # tiny matrices: threads only add overhead
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

TIER_NAMES = ["metro", "tier-2", "tier-3"]
TRUE_ELAST = np.array([-1.2, -1.8, -2.6])          # by city tier
COST = 260.0                                       # unit cost in rupees (illustrative)
BASE_PRICE = 499.0


# ===================================================================== small GBDT (squared loss)
class GBDTRegressor:
    """Histogram gradient boosting, squared loss, level-wise depth-limited trees."""

    def __init__(self, n_trees=200, depth=4, lr=0.1, lam=1.0, min_rows=100, n_bins=128):
        self.n_trees, self.depth, self.lr, self.lam = n_trees, depth, lr, lam
        self.min_rows, self.n_bins = min_rows, n_bins

    def _bin(self, X):
        return np.stack([np.searchsorted(e, X[:, j], side="right")
                         for j, e in enumerate(self.edges)], 1)

    def fit(self, X, y):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges = []
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            self.edges.append((u[:-1] + u[1:]) / 2 if len(u) <= self.n_bins
                              else np.unique(np.quantile(X[:, j], qs)))
        B = self._bin(X)
        n, nf, nb = len(y), X.shape[1], self.n_bins
        rows = np.arange(n)
        self.base = y.mean()
        F = np.full(n, self.base)
        self.trees = []
        for _ in range(self.n_trees):
            g = F - y
            node = np.zeros(n, np.int64)
            tree = []
            for d in range(self.depth):
                nn = 2 ** d
                G = np.stack([np.bincount(node * nb + B[:, j], g, nn * nb).reshape(nn, nb)
                              for j in range(nf)], 1)
                C = np.stack([np.bincount(node * nb + B[:, j], None, nn * nb).reshape(nn, nb)
                              for j in range(nf)], 1).astype(float)
                GL, CL = G.cumsum(2), C.cumsum(2)
                Gt, Ct = GL[:, :, -1:], CL[:, :, -1:]
                gain = GL ** 2 / (CL + self.lam) + (Gt - GL) ** 2 / (Ct - CL + self.lam) - Gt ** 2 / (Ct + self.lam)
                gain[(CL < self.min_rows) | (Ct - CL < self.min_rows)] = -np.inf
                flat = gain.reshape(nn, -1).argmax(1)
                fj, fb = flat // nb, flat % nb
                fb = np.where(gain.reshape(nn, -1)[np.arange(nn), flat] > 1e-12, fb, nb)
                tree.append((fj, fb))
                node = 2 * node + (B[rows, fj[node]] > fb[node])
            leaf = -np.bincount(node, g, 2 ** self.depth) / (np.bincount(node, None, 2 ** self.depth) + self.lam)
            self.trees.append((tree, self.lr * leaf))
            F = F + self.lr * leaf[node]
        return self

    def predict(self, X):
        B = self._bin(X)
        rows = np.arange(len(B))
        F = np.full(len(B), self.base)
        for tree, leaf in self.trees:
            node = np.zeros(len(B), np.int64)
            for fj, fb in tree:
                node = 2 * node + (B[rows, fj[node]] > fb[node])
            F = F + leaf[node]
        return F


# ===================================================================== Part 1 data
def make_sales(n=20000, seed=3):
    """Rows = (city tier, category, day). y = log units, logp = log price.
    Observed confounders X drive BOTH price and demand, through nonlinear functions."""
    rng = np.random.default_rng(seed)
    tier = rng.choice(3, n, p=[0.4, 0.35, 0.25])
    cat = rng.integers(0, 4, n)
    festive = (rng.random(n) < 0.12).astype(float)
    traffic = rng.normal(0, 1, n)
    comp_gap = rng.normal(0, 1, n)            # our price vs competitors, standardized
    stock = rng.uniform(0, 1, n)              # days of cover, scaled
    rating = rng.normal(0, 1, n)
    X = np.c_[tier, cat, festive, traffic, comp_gap, stock, rating]

    cat_price = np.log(np.array([299.0, 499.0, 799.0, 1299.0]))[cat]
    # pricing engine: raise price into demand, cut it when stock piles up or competitors are cheaper
    m_p = (0.12 * festive + 0.10 * np.tanh(traffic) - 0.08 * comp_gap ** 2
           + 0.12 * (stock < 0.2) - 0.06 * tier)
    logp_dev = m_p + rng.normal(0, 0.15, n)  # exogenous part: seller-led changes + price tests
    logp = cat_price + logp_dev
    theta = TRUE_ELAST[tier]
    g_y = (2.0 + 0.9 * festive + 0.5 * np.tanh(traffic) + 0.25 * traffic
           - 0.3 * comp_gap ** 2 + 0.3 * (stock < 0.2) + 0.15 * rating
           + np.array([0.3, 0.0, -0.2, -0.5])[cat] + np.array([0.4, 0.1, 0.0])[tier])
    y = g_y + theta * logp_dev + rng.normal(0, 0.25, n)
    return X, y, logp, tier, cat


def ols(Xd, y):
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    r = y - Xd @ b
    se = np.sqrt(np.diag(r @ r / (len(y) - Xd.shape[1]) * np.linalg.inv(Xd.T @ Xd)))
    return b, se


def one_hot(v, k):
    return np.eye(k)[v][:, 1:]


def dml_residuals(X, y, d, k=5, seed=0):
    """Cross-fitting: nuisance models are fit on K-1 folds and predict the held-out fold,
    so no row is residualised by a model that saw it."""
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, k, len(y))
    ry, rd = np.empty_like(y), np.empty_like(d)
    for f in range(k):
        tr, te = fold != f, fold == f
        ry[te] = y[te] - GBDTRegressor().fit(X[tr], y[tr]).predict(X[te])
        rd[te] = d[te] - GBDTRegressor().fit(X[tr], d[tr]).predict(X[te])
    return ry, rd


def dml_theta(ry, rd):
    """Partially linear model y = theta*d + g(X) + e. Orthogonal score
    psi = (ry - theta*rd)*rd  ->  theta = sum(ry*rd)/sum(rd^2), sandwich SE."""
    theta = (ry @ rd) / (rd @ rd)
    psi = (ry - theta * rd) * rd
    se = np.sqrt(np.mean(psi ** 2) / np.mean(rd ** 2) ** 2 / len(ry))
    return theta, se


def part1():
    X, y, logp, tier, cat = make_sales()
    n = len(y)
    print(f"Part 1: {n} tier x category x day rows; true elasticity "
          + ", ".join(f"{TIER_NAMES[t]} {TRUE_ELAST[t]}" for t in range(3))
          + f"; traffic-weighted mean {np.mean(TRUE_ELAST[tier]):.2f}")
    # all estimators include category dummies: price levels differ by category by design
    cat_d = one_hot(cat, 4)
    one = np.ones(n)
    res = {}
    b, se = ols(np.c_[logp, one, cat_d], y)
    res["naive log-log OLS (+ category FE)"] = (b[0], se[0])
    lin = np.c_[one, cat_d, one_hot(tier, 3), X[:, 2:]]
    b, se = ols(np.c_[logp, lin], y)
    res["OLS + linear controls"] = (b[0], se[0])
    ry, rd = dml_residuals(X, y, logp)
    res["DML, cross-fitted GBDT"] = dml_theta(ry, rd)
    print(f"  {'estimator':<36}{'elasticity':>11}{'s.e.':>8}")
    for k_, (e, s) in res.items():
        print(f"  {k_:<36}{e:>11.3f}{s:>8.3f}")
    r2 = 1 - np.var(rd) / np.var(logp - logp.mean())
    print(f"  share of log-price variance explained by X (nuisance R^2): {r2:.2f} "
          f"-> DML learns only from the remaining {1 - r2:.0%}")

    # heterogeneous: final stage ry ~ rd * [tier one-hot]  (a linear CATE, R-learner style)
    T = np.eye(3)[tier]
    Z = rd[:, None] * T
    b, se = ols(Z, ry)
    print("  DML with tier-interacted final stage (heterogeneous elasticity):")
    for t in range(3):
        naive_t = ols(np.c_[logp[tier == t], np.ones(np.sum(tier == t)), cat_d[tier == t]], y[tier == t])[0][0]
        print(f"    {TIER_NAMES[t]:<8} true {TRUE_ELAST[t]:+.2f}   DML {b[t]:+.3f} (se {se[t]:.3f})"
              f"   naive per-tier OLS {naive_t:+.3f}")
    return res, b


# ===================================================================== Part 2
def lerner_price(e, c=COST, lo=299.0, hi=799.0):
    """Constant-elasticity demand q = A p^e: profit max at p* = c*e/(1+e) if e < -1,
    otherwise profit keeps rising with price -> the upper bound binds."""
    return float(np.clip(c * e / (1 + e), lo, hi)) if e < -1 else hi


def profit_true(p, tier):
    return (p - COST) * (p / BASE_PRICE) ** TRUE_ELAST[tier]


def part2(res, het):
    print(f"\nPart 2a: margin-optimal price per tier (unit cost Rs {COST:.0f}, allowed Rs 299-799)")
    plans = {"naive pooled e": [res["naive log-log OLS (+ category FE)"][0]] * 3,
             "DML pooled e": [res["DML, cross-fitted GBDT"][0]] * 3,
             "DML per-tier e": list(het),
             "true e (oracle)": list(TRUE_ELAST)}
    w = np.array([0.4, 0.35, 0.25])
    best = sum(w[t] * profit_true(lerner_price(TRUE_ELAST[t]), t) for t in range(3))
    print(f"  {'elasticity used':<18}" + "".join(f"{n:>10}" for n in TIER_NAMES) + f"{'profit vs oracle':>19}")
    for name, es in plans.items():
        ps = [lerner_price(e) for e in es]
        prof = sum(w[t] * profit_true(ps[t], t) for t in range(3))
        print(f"  {name:<18}" + "".join(f"{p:>10.0f}" for p in ps) + f"{prof / best:>18.1%}")

    # 2b: festive discount budget over 12 segments (tier x category), demand from DML elasticities
    rng = np.random.default_rng(1)
    seg_tier = np.repeat(np.arange(3), 4)
    base_orders = rng.uniform(2000, 12000, 12)               # orders per day at no discount
    price = np.tile([299.0, 499.0, 799.0, 1299.0], 3)
    levels = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])
    e_hat = np.asarray(het)[seg_tier]
    e_true = TRUE_ELAST[seg_tier]

    def outcome(e):  # orders and discount spend for every (segment, level)
        q = base_orders[:, None] * (1 - levels[None]) ** e[:, None]
        return q, q * price[:, None] * levels[None]

    q_hat, spend_hat = outcome(e_hat)
    q_true, spend_true = outcome(e_true)
    inc_hat = q_hat - q_hat[:, :1]
    budget = 4.0e6                                            # rupees per day (illustrative)

    def choose(lmbda):
        return np.argmax(inc_hat - lmbda * spend_hat, axis=1)

    lo_l, hi_l = 0.0, 1.0
    for _ in range(60):                                       # bisection on the shadow price
        mid = (lo_l + hi_l) / 2
        ch = choose(mid)
        if spend_hat[np.arange(12), ch].sum() > budget:
            lo_l = mid
        else:
            hi_l = mid
    ch = choose(hi_l)
    # flat plan: the same discount everywhere, the largest level that fits the budget
    flat_ok = [j for j in range(len(levels)) if spend_hat[:, j].sum() <= budget]
    jf = max(flat_ok)
    idx = np.arange(12)
    print(f"\nPart 2b: discount budget Rs {budget / 1e6:.1f}M/day across 12 tier x category segments")
    print(f"  {'plan':<26}{'planned spend':>14}{'true spend':>12}{'true extra orders':>19}{'orders per Rs 1k':>18}")
    for name, sel in [(f"flat {levels[jf]:.0%} everywhere", np.full(12, jf)), ("Lagrangian allocation", ch)]:
        sp_h, sp_t = spend_hat[idx, sel].sum(), spend_true[idx, sel].sum()
        inc = (q_true[idx, sel] - q_true[:, 0]).sum()
        print(f"  {name:<26}{sp_h / 1e6:>13.2f}M{sp_t / 1e6:>11.2f}M{inc:>19.0f}{inc / sp_t * 1e3:>18.2f}")
    print("  Lagrangian discount by segment (rows = tier, cols = category Rs 299/499/799/1299):")
    for t in range(3):
        print(f"    {TIER_NAMES[t]:<8}" + "".join(f"{levels[ch[4 * t + c]]:>7.0%}" for c in range(4)))
    print(f"  shadow price lambda = {hi_l * 1e3:.2f} extra orders per Rs 1k at the margin "
          f"(the last rupee buys less than the average rupee)")


# ===================================================================== Part 3
DISCOUNTS = np.array([0.0, 0.05, 0.10, 0.15, 0.20])


def visitor_contexts(m, rng):
    tier = rng.choice(3, m, p=[0.4, 0.35, 0.25])
    sens = rng.normal(0, 1, m)                     # e.g. share of past orders that used a coupon
    x = np.c_[np.ones(m), tier == 1, tier == 2, sens].astype(float)
    return x, tier, sens


def conv_true(tier, sens):
    """Conversion for every visitor x discount: base * (1-d)^theta(x)."""
    theta = TRUE_ELAST[tier] * 1.6 - 1.2 * sens                     # coupon response is steeper than list-price
    base = 0.06 * np.exp(0.2 * (tier == 0))
    return np.clip(base[:, None] * (1 - DISCOUNTS[None]) ** theta[:, None], 0, 1)


def run_policy(policy, n_vis, batch, rng):
    K, dim = len(DISCOUNTS), 4
    margin = BASE_PRICE * (1 - DISCOUNTS) - COST
    a, b = np.ones(K), np.ones(K)                                   # Beta-Bernoulli, no context
    A = np.stack([np.eye(dim) * 1.0 for _ in range(K)])            # LinTS precision per arm
    bv = np.zeros((K, dim))
    v2 = 0.05                                                       # posterior scale (exploration)
    regret, picks_sens = 0.0, []
    for start in range(0, n_vis, batch):
        m = min(batch, n_vis - start)
        x, tier, sens = visitor_contexts(m, rng)
        p = conv_true(tier, sens)
        exp_rev = p * margin[None]
        if policy == "uniform random":
            arm = rng.integers(0, K, m)
        elif policy == "Thompson, no context":
            arm = np.argmax(margin * rng.beta(a, b, size=(m, K)), 1)
        else:  # linear Thompson sampling: theta_k ~ N(A_k^-1 b_k, v2 A_k^-1), one draw per visitor
            score = np.empty((m, K))
            for k in range(K):
                cov = v2 * np.linalg.inv(A[k])
                mu = np.linalg.solve(A[k], bv[k])
                th = mu + rng.standard_normal((m, dim)) @ np.linalg.cholesky(cov).T
                score[:, k] = margin[k] * np.sum(x * th, 1)
            arm = np.argmax(score, 1)
        buy = (rng.random(m) < p[np.arange(m), arm]).astype(float)
        regret += np.sum(exp_rev.max(1) - exp_rev[np.arange(m), arm])
        np.add.at(a, arm, buy)
        np.add.at(b, arm, 1 - buy)
        for k in range(K):                                          # batched posterior update
            s = arm == k
            A[k] += x[s].T @ x[s]
            bv[k] += x[s].T @ buy[s]
        if start >= n_vis - 5 * batch:
            picks_sens.append(np.c_[tier, arm])
    return regret, np.concatenate(picks_sens)


def part3():
    n_vis, batch, runs = 40_000, 500, 10
    rng = np.random.default_rng(7)
    x, tier, sens = visitor_contexts(200_000, rng)
    p = conv_true(tier, sens)
    margin = BASE_PRICE * (1 - DISCOUNTS) - COST
    best_arm = np.argmax(p * margin, 1)
    best_fixed = (p * margin).mean(0)
    print(f"\nPart 3: coupon bandit, arms = discount {', '.join(f'{d:.0%}' for d in DISCOUNTS)} "
          f"on Rs {BASE_PRICE:.0f} (cost Rs {COST:.0f})")
    print("  best arm differs by visitor: share of visitors whose optimal discount is "
          + ", ".join(f"{d:.0%}: {np.mean(best_arm == k):.0%}" for k, d in enumerate(DISCOUNTS)))
    oracle = (p * margin).max(1).mean()
    print(f"  expected margin/visitor: best single discount Rs {best_fixed.max():.2f} "
          f"({DISCOUNTS[best_fixed.argmax()]:.0%}), per-visitor oracle Rs {oracle:.2f} "
          f"-> a perfect non-contextual policy still has regret {oracle - best_fixed.max():.2f}/visitor")
    print(f"  {n_vis} visitors per run, update every {batch}, {runs} runs; regret vs per-visitor oracle")
    print(f"  {'policy':<24}{'regret/visitor (Rs)':>20}  mean discount given, last 2.5k visitors, by tier")
    for pol in ["uniform random", "Thompson, no context", "linear Thompson (LinTS)"]:
        rng = np.random.default_rng(0)
        out = [run_policy(pol, n_vis, batch, rng) for _ in range(runs)]
        reg = np.mean([o[0] for o in out]) / n_vis
        picks = np.concatenate([o[1] for o in out])
        md = [DISCOUNTS[picks[picks[:, 0] == t, 1]].mean() for t in range(3)]
        print(f"  {pol:<24}{reg:>20.3f}  " + ", ".join(f"{TIER_NAMES[t]} {md[t]:.1%}" for t in range(3)))


def main():
    res, het = part1()
    part2(res, het)
    part3()


if __name__ == "__main__":
    main()
