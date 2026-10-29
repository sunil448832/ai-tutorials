# 15 · A/B Testing & Hypothesis Testing

The 90-minute Meesho DS round also includes **statistics**. These are the pieces you might be asked to code or derive.

## Definitions
- **Null hypothesis $H_0$:** no difference between control (A) and treatment (B).
- **Alternative $H_1$:** there is a difference (two-sided), or B > A (one-sided).
- **p-value:** the probability of seeing data at least this extreme, **assuming $H_0$ is true**. It is **not** P(H₀ is true).
- **α (significance level, Type I error rate):** P(rejecting H₀ | H₀ is true), i.e. a false positive. Usually 0.05.
- **β (Type II error rate):** P(failing to reject H₀ | H₁ is true), i.e. a false negative.
- **Power = 1 − β:** the probability of detecting a real effect. Usually 0.8.
- **MDE (Minimum Detectable Effect):** the smallest lift worth detecting. It drives the sample size.
- **Confidence interval:** in 95% of repeated experiments, the 95% CI would contain the true effect.

## Formulas

| Test | Formula |
|---|---|
| Two-proportion z-test (conversion rate) | $z = \frac{\hat{p}_B - \hat{p}_A}{\sqrt{\hat{p}(1-\hat{p})\left(\frac{1}{n_A}+\frac{1}{n_B}\right)}}$, pooled $\hat{p} = \frac{x_A+x_B}{n_A+n_B}$ |
| CI for the difference in proportions | $(\hat{p}_B-\hat{p}_A) \pm z_{1-\alpha/2}\sqrt{\frac{\hat{p}_A(1-\hat{p}_A)}{n_A}+\frac{\hat{p}_B(1-\hat{p}_B)}{n_B}}$ |
| Welch's t-test (means, e.g. order value) | $t = \frac{\bar{x}_B - \bar{x}_A}{\sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}}$ |
| Two-sided p-value | $p = 2\,(1 - \Phi(\lvert z\rvert))$ |
| Sample size per group (proportions) | $n = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2\,[p_1(1-p_1) + p_2(1-p_2)]}{(p_2 - p_1)^2}$ |
| Sample size per group (means) | $n = \frac{2\sigma^2 (z_{1-\alpha/2} + z_{1-\beta})^2}{\delta^2}$ |
| Rule of thumb (α = 0.05, power = 0.8) | $n \approx \frac{16\sigma^2}{\delta^2}$ |
| Bootstrap CI | resample with replacement B times, compute the statistic, take the 2.5% and 97.5% percentiles |
| Permutation test | shuffle the group labels, recompute the difference; p = fraction with \|diff\| ≥ \|observed\| |

## Pseudo-algorithm: running an A/B test
```
1. Define the metric (primary + guardrails), MDE, alpha, power
2. Compute the sample size -> experiment duration (cover full weekly cycles)
3. Randomise at the right unit (user, not session); check Sample Ratio Mismatch (chi-square)
4. Run without peeking (or use sequential testing)
5. Compute the test statistic, p-value and CI
6. Decide: significant AND practically meaningful? Check guardrails and segments
```

## Pseudo-algorithm: bootstrap CI for the difference in means
```
for b in 1..B:
    a* = sample(A, len(A), with replacement)
    b* = sample(B, len(B), with replacement)
    diffs[b] = mean(b*) - mean(a*)
CI = percentile(diffs, [2.5, 97.5])
```

## Interview follow-ups
- **Peeking problem:** checking the p-value every day and stopping when p < 0.05 inflates false positives. Use a fixed horizon, sequential tests (SPRT, alpha spending) or Bayesian methods.
- **Multiple testing:** with many metrics or variants, use a Bonferroni correction ($\alpha/m$) or Benjamini–Hochberg (controls FDR).
- **SRM (sample ratio mismatch):** a 50/50 split that comes out as 50.8/49.2 with huge n points to broken randomisation. Test it with chi-square.
- **Network effects / marketplace interference** (very relevant to Meesho, with buyers and sellers): use cluster randomisation, geo experiments or switchback tests.
- **Variance reduction: CUPED.** $Y_{cuped} = Y - \theta(X - \bar{X})$, with $\theta = \frac{\text{cov}(X,Y)}{\text{var}(X)}$, where X is the same metric before the experiment.
- **Novelty and primacy effects:** run long enough, and look at the effect over time.
- **Ratio metrics** (e.g. CTR = clicks/views at the user level): use the delta method or bootstrap for the variance.
