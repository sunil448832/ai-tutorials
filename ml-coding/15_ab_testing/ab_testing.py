"""A/B testing utilities: z-test, Welch t-test, sample size, bootstrap, permutation test, CUPED."""
from statistics import NormalDist

import numpy as np

N = NormalDist()  # standard normal: N.cdf, N.inv_cdf


def two_proportion_ztest(x_a, n_a, x_b, n_b, alpha=0.05):
    p_a, p_b = x_a / n_a, x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pooled = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se_pooled
    p_value = 2 * (1 - N.cdf(abs(z)))

    se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)  # CI uses unpooled SE
    z_crit = N.inv_cdf(1 - alpha / 2)
    diff = p_b - p_a
    ci = (float(diff - z_crit * se_unpooled), float(diff + z_crit * se_unpooled))
    return {"z": float(z), "p_value": p_value, "diff": diff, "ci": ci}


def welch_ttest(a, b):
    """Large-sample approximation: uses the normal distribution instead of t (fine for n > ~30)."""
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    t = (b.mean() - a.mean()) / se
    return {"t": float(t), "p_value": 2 * (1 - N.cdf(abs(t)))}


def sample_size_proportions(p1, mde_abs, alpha=0.05, power=0.8):
    p2 = p1 + mde_abs
    z_a, z_b = N.inv_cdf(1 - alpha / 2), N.inv_cdf(power)
    n = (z_a + z_b) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / mde_abs ** 2
    return int(np.ceil(n))


def sample_size_means(sigma, delta, alpha=0.05, power=0.8):
    z_a, z_b = N.inv_cdf(1 - alpha / 2), N.inv_cdf(power)
    return int(np.ceil(2 * sigma ** 2 * (z_a + z_b) ** 2 / delta ** 2))


def bootstrap_diff_ci(a, b, n_boot=5000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    diffs = np.array([
        rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(n_boot)
    ])
    return np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def permutation_test(a, b, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    observed = b.mean() - a.mean()
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        diff = pooled[len(a):].mean() - pooled[: len(a)].mean()
        count += abs(diff) >= abs(observed)
    return observed, (count + 1) / (n_perm + 1)


def cuped(y, x_pre):
    theta = np.cov(x_pre, y)[0, 1] / np.var(x_pre, ddof=1)
    return y - theta * (x_pre - x_pre.mean())


if __name__ == "__main__":
    print("z-test:", {k: np.round(v, 4).tolist() for k, v in two_proportion_ztest(500, 10000, 570, 10000).items()})
    print("sample size per group (base 5%, +0.5pp MDE):", sample_size_proportions(0.05, 0.005))
    print("sample size per group (sigma=100, delta=5):", sample_size_means(100, 5))

    rng = np.random.default_rng(0)
    pre = rng.gamma(2, 100, 4000)  # pre-experiment spend
    y = pre * 0.8 + rng.normal(0, 30, 4000)
    group = rng.integers(0, 2, 4000)
    y = y + 5 * group  # true lift = 5
    a, b = y[group == 0], y[group == 1]
    print("Welch:", {k: round(v, 4) for k, v in welch_ttest(a, b).items()})
    print("bootstrap 95% CI:", bootstrap_diff_ci(a, b, n_boot=2000).round(2))
    print("permutation (diff, p):", np.round(permutation_test(a, b, n_perm=2000), 4))

    y_adj = cuped(y, pre)
    print("CUPED variance reduction:", f"{1 - y_adj.var() / y.var():.1%}",
          "| Welch after CUPED:", {k: round(v, 4) for k, v in welch_ttest(y_adj[group == 0], y_adj[group == 1]).items()})
