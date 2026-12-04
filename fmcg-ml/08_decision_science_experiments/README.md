# 08 · Decision Science and Experimentation

Every module in this series ends with the same question from leadership: *"should we roll this out nationally?"* A new display programme, a price increase, a pack launch, a distributor scheme or a media burst is usually tried in a few towns first, and somebody has to say whether it worked and whether it pays. This tutorial covers how FMCG analytics teams answer that today: **town- and store-level randomised tests with stratified assignment, matched markets, difference-in-differences, synthetic control (with placebo inference), CUPED / regression adjustment for variance reduction, power analysis for clustered designs (ICC and design effect), and Bayesian decision analysis (expected value, value of perfect and sample information) that turns a test read into a go / no-go memo.** The simple before-vs-after comparison appears only as the biased baseline.

Related notes: the KPI tree and the volume–price–mix decomposition that a test reads are in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/). Price pilots by region are in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/), promo incrementality in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/), and calibrating a marketing mix model with geo lift tests in [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/). Outlet segments used for stratification come from [../06_route_to_market_and_assortment/](../06_route_to_market_and_assortment/). User-level A/B testing, the z-test and sample size formulas are in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/), uplift and per-customer targeting in [../../ecommerce-ml/10_customer_analytics/](../../ecommerce-ml/10_customer_analytics/), and bandits for discount tests in [../../ecommerce-ml/06_pricing_and_discounts/](../../ecommerce-ml/06_pricing_and_discounts/). Normal–normal Bayesian updating is in [../../ml-doc/03_model_selection_bayesian_regression.md](../../ml-doc/03_model_selection_bayesian_regression.md).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [decision_experiments.py](decision_experiments.py): the story of "Shelf Champion", a kirana visibility programme for GlowSoap with a true lift of +5%. Part 1 reads last year's non-random 15-town pilot from 150 towns × 104 weeks of synthetic secondary sales with **before/after, pilot-vs-rest, DiD, matched markets and synthetic control (SciPy SLSQP and NNLS)**, with in-time and in-space placebos and a 100-run Monte Carlo of bias. Part 2 designs a proper town-randomised test: **ICC, design effect, A/A false-positive rates, and power with and without CUPED**. Part 3 makes the decision: **breakeven lift, EV, EVPI, EVSI by test size, a comparison of decision rules over 200k simulated worlds, and a decision memo**. NumPy, pandas and SciPy, about 2 s on a laptop.

---

## 1. The business problem

### Where it shows up
- **Trade and shopper programmes.** Visibility kits, shelf strips, sachet hangers, display fees and retailer loyalty schemes for kiranas. They cost a fixed amount per outlet per month, so the question is whether the lift pays the fee.
- **Price and pack moves.** Take a price increase or launch a new ₹10 pack in a few states first, then extend it (see [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/)).
- **Media.** Regional TV or digital bursts in some markets and not others (geo experiments), often to calibrate the MMM (see [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/)).
- **Route to market.** A new distributor margin scheme, an extra salesman visit per week, an eB2B ordering app for shops, rural van coverage.
- **Supply chain and operations.** A new replenishment rule at some depots, a new forecasting model for some regions.

### Why it matters in India
- **The test unit is a town, a distributor territory or a beat, not a person.** A display programme is set up by the distributor's salesmen, so it is switched on for whole towns. There are a few hundred usable towns, not millions of users, so power is the binding constraint.
- **Huge heterogeneity.** Metro and rural towns, north and south, wholesale-heavy and kirana-heavy markets differ more than any treatment effect. A pilot in "good" towns tells you about good towns.
- **Seasonality and shocks everywhere.** Diwali, summer, monsoon and the rural harvest cycle move sales by 10–20%. A GST rate change, a commodity-led price round, a competitor launch or a flood can hit during the test. A before/after comparison mixes all of this into the "lift".
- **Spillover.** Wholesalers in one town supply kiranas in the next; distributors serve several towns; a salesman covers test and control outlets on the same beat. Control units get partly treated.
- **Data is late and aggregated.** DMS secondary sales are available by outlet within days but include channel loading. Retail audit data comes monthly or bi-monthly for a sample of shops. Tests need at least 8–12 weeks to read.
- **Sales teams behave differently in pilot towns.** Everyone knows which towns are in the pilot, and they get extra attention. That is part of the effect only if the national rollout will get it too.

### The money metric
The test is never the goal. The **rollout decision** is. The money metrics are:

| Metric | What it measures |
|---|---|
| Incremental volume and value (₹) | sales the programme caused, versus a counterfactual |
| Incremental gross margin minus programme cost | the profit of rolling out; the sign is the decision |
| Breakeven lift | the lift at which the programme just pays for itself (cost ÷ margin on addressable sales) |
| Expected profit and downside (P10) | what leadership signs off: the average and the bad case |
| Cost of the test | fees in test towns, audit and analysis, plus the profit delayed while you wait |
| Value of information | how much the test is worth before you run it; caps how much to spend on it |

---

## 2. Problem formulation

**Potential outcomes.** For town $i$ and week $t$, $y_{it}(1)$ is (log) sales with the programme and $y_{it}(0)$ without it. The quantity we want for a rollout is the average effect on the treated, $\tau = E[y_{it}(1) - y_{it}(0) \mid D_i = 1]$, in post-launch weeks. We see only one of the two outcomes, so every method is a way to build $y_{it}(0)$ for the treated towns.

**Before/after** compares treated towns with themselves:

$$\hat\tau_{BA} = \bar y_{1,\text{post}} - \bar y_{1,\text{pre}} = \tau + \underbrace{\big(\bar y_{1,\text{post}}(0) - \bar y_{1,\text{pre}}(0)\big)}_{\text{trend + season + shocks}}$$

The second term is everything else that changed. In FMCG it is rarely smaller than the effect.

**Difference-in-differences** subtracts the change in control towns:

$$\hat\tau_{DiD} = \big(\bar y_{1,\text{post}} - \bar y_{1,\text{pre}}\big) - \big(\bar y_{0,\text{post}} - \bar y_{0,\text{pre}}\big)$$

It is unbiased under **parallel trends**: without treatment, treated and control towns would have changed by the same amount. Write untreated sales as a factor model,

$$y_{it}(0) = \alpha_i + \delta_t + \lambda_i^\top f_t + \varepsilon_{it}$$

with town levels $\alpha_i$, common shocks $\delta_t$, and town-specific loadings $\lambda_i$ on factors $f_t$ (growth, rural harvest cycle, urban competitor exposure). DiD removes $\alpha_i$ and $\delta_t$ but leaves the bias $(\bar\lambda_1 - \bar\lambda_0)^\top(\bar f_{\text{post}} - \bar f_{\text{pre}})$. If the pilot towns were picked for growth, $\bar\lambda_1 \ne \bar\lambda_0$ and DiD is biased.

**Synthetic control** (Abadie, Diamond and Hainmueller, 2010) builds the counterfactual as a weighted average of control ("donor") towns that tracks the treated series before launch. On de-meaned series $\tilde y$ (each town minus its pre-period mean, so levels need not match):

$$\hat w = \arg\min_{w} \sum_{t < T_0} \Big(\tilde y_{1t} - \sum_{j} w_j \tilde y_{jt}\Big)^2 \quad \text{s.t. } w_j \ge 0,\ \sum_j w_j = 1, \qquad \hat\tau_{SC} = \frac{1}{T - T_0}\sum_{t \ge T_0}\Big(\tilde y_{1t} - \sum_j \hat w_j \tilde y_{jt}\Big)$$

If the weights match the pre-period path well over many weeks, they also match the loadings $\lambda$, so the factor bias goes away. DiD is the special case with equal weights on all donors.

**Randomised test.** If towns are randomised, $\lambda$ is balanced in expectation and a simple difference in post-period means is unbiased. The problem becomes variance.

**CUPED / regression adjustment** (Deng et al., 2013). With $X$ the pre-period outcome of the same unit:

$$Y^{cv} = Y - \theta (X - \bar X), \qquad \theta = \frac{\operatorname{Cov}(Y, X)}{\operatorname{Var}(X)}, \qquad \operatorname{Var}(Y^{cv}) = \operatorname{Var}(Y)(1 - \rho^2)$$

The estimate stays unbiased because $X$ is measured before assignment. With $\rho = 0.93$, the variance falls by 87%. DiD on logs is the special case $\theta = 1$; CUPED picks the $\theta$ that minimises variance.

**Clustered power.** Outlets $j$ in towns $k$: $y_{jk} = \mu + u_k + e_{jk}$, with between-town variance $\sigma_b^2$ and within-town variance $\sigma_w^2$. The intra-cluster correlation is $\rho_{ICC} = \sigma_b^2 / (\sigma_b^2 + \sigma_w^2)$. With $m$ outlets per town, the variance of a town mean is $\sigma_c^2 = \sigma_b^2 + \sigma_w^2/m$ and the **design effect** is

$$\text{DEFF} = 1 + (m - 1)\,\rho_{ICC}$$

so an outlet-level sample size must be multiplied by DEFF. Towns per arm for a minimum detectable effect $\delta$:

$$K = \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma_c^2\,(1 - \rho^2)}{\delta^2}$$

where $(1-\rho^2)$ is the CUPED factor (use 1 without it).

**The decision.** Rolling out over the horizon earns $\Pi(L) = V L - C$, where $L$ is the true lift, $V$ the margin on addressable sales and $C$ the programme cost. The **breakeven lift** is $L^\* = C / V$. With a prior $L \sim \mathcal N(\mu_0, \sigma_0^2)$:

$$\text{EV(act now)} = \max\big(0,\ E[\Pi]\big), \qquad \text{EVPI} = E\big[\max(0, \Pi)\big] - \max\big(0, E[\Pi]\big)$$

and for $X \sim \mathcal N(\mu, s^2)$, $E[\max(0, X)] = \mu\,\Phi(\mu/s) + s\,\varphi(\mu/s)$. A test with standard error $s$ gives a posterior mean that, before you see the data, is distributed $\mathcal N\big(\mu_0,\ \sigma_0^4 / (\sigma_0^2 + s^2)\big)$. So the **expected value of sample information** is

$$\text{EVSI}(s) = E\Big[\max\big(0,\ E[\Pi \mid \text{test}]\big)\Big] - \max\big(0, E[\Pi]\big)$$

and the best test size maximises EVSI minus the test cost and the cost of delay (Raiffa and Schlaifer, 1961).

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `dms_secondary` | outlet_id, distributor_id, town_id, week, sku, units, value (₹), scheme discount |
| `town_master` | town_id, state, population class, rural share, outlets served, distributor, wholesaler links |
| `test_registry` | test_id, hypothesis, primary metric, MDE, unit, start/end, analysis plan, decision rule (written before launch) |
| `assignment` | test_id, town_id, arm, stratum, randomisation seed |
| `execution_log` | outlet_id, week, display installed (photo audit), fee paid, salesman visits (compliance) |
| `retail_audit` / `panel` | town class or region × month: offtake, share, distribution (slower, sampled) |
| `shock_calendar` | festivals, GST and price changes, competitor launches, floods, strikes |
| `programme_economics` | fee per outlet, material cost, margin by SKU, rollout outlet count |

### Covariates and their roles
| Family | Examples | Role |
|---|---|---|
| Pre-period outcome | town sales in the 12 weeks before, same weeks last year | CUPED / regression adjustment, stratification, synthetic control fit |
| Town type | rural share, population class, state, wholesale share | stratification, heterogeneity by segment |
| Trend and season | 52-week growth, Diwali and harvest sensitivity | matching markets, checking parallel trends |
| Distribution | numeric and weighted distribution, outlets served | balance check, guardrail (programme should not lose outlets) |
| Execution | share of outlets with display installed, visit compliance | intention-to-treat vs effect of actual installation |
| Shocks | competitor launch, flood, price round dates by town | exclude or stratify; never adjust for anything caused by the treatment |

**Write the analysis plan first.** Primary metric (secondary value per outlet, 12 weeks), unit (town), estimator (CUPED on town means), MDE and decision rule go into `test_registry` before launch. A team that chooses the metric after seeing the data finds a winner every time.

---

## 4. Models

### 4.1 Baseline
**Before vs after** in the pilot towns: "sales in the 26 weeks after launch were up 18% on the 26 weeks before". The close second is **pilot vs the rest**: "pilot towns grew faster than the national average". Both are what a sales review shows by default. Before/after absorbs trend, festive season and every shock in the window. Pilot-vs-rest absorbs whatever made the sales head pick those towns. Neither has a standard error worth the name.

### 4.2 Current industry approach

#### 4.2.1 Randomised town tests
The gold standard when you can choose where the programme goes:
- **Unit.** The smallest unit the programme can be switched on for without leaking: town, distributor territory, or beat. Outlet-level randomisation works only for things done outlet by outlet (an eB2B app offer, a salesman script), and even then salesmen talk.
- **Stratify or pair.** Sort towns by pre-period sales (and rural share, region), form pairs or blocks, and randomise within each. With 40–80 towns per arm, a bad draw can put all the big towns in one arm; stratification prevents it and lowers the variance.
- **Buffers.** Leave a ring of unassigned towns between test and control when wholesalers cross town boundaries.
- **Intention to treat.** Analyse by assigned arm, not by "displays actually installed". Installation is a choice by the salesman and the shop and is correlated with outlet quality. Report compliance separately; the ITT effect is what the national rollout will deliver.
- **A/A checks.** Run the analysis on the pre-period with the real assignment. It should show nothing.

#### 4.2.2 Difference-in-differences and event studies
When the treated towns are fixed (a state-level price change, a pilot already run), use DiD with town and week fixed effects:

$$y_{it} = \alpha_i + \delta_t + \tau D_{it} + \varepsilon_{it}$$

- **Event-study plot.** Replace $\tau D_{it}$ with leads and lags $\sum_k \tau_k \mathbb 1[t - T_0 = k]$. Flat leads (before launch) support parallel trends; a slope in the leads means the comparison is wrong.
- **Staggered rollouts.** When towns start at different dates, two-way fixed effects uses early-treated towns as controls for late ones and can give the wrong sign (Goodman-Bacon, 2021). Use group-time estimators (Callaway and Sant'Anna, 2021) or compare only with not-yet-treated towns.
- **Standard errors.** Cluster by town. Weekly sales are serially correlated, and unclustered DiD standard errors are far too small (Bertrand, Duflo and Mullainathan, 2004).

#### 4.2.3 Matched markets
Pick, for each test town, the control towns whose pre-period sales path (level removed) is closest: same growth, same festive and harvest pattern. Then run DiD on the matched set. It is easy to explain to a sales head ("Nashik was compared with Aurangabad and Jalgaon") and it removes most of the selection bias. It is also how many commercial test-and-learn tools pick controls. Matching on noisy weekly series leaves some bias, which shrinks as you match on more weeks.

#### 4.2.4 Synthetic control
Build the counterfactual as a convex combination of donor towns fitted on the pre-period (Section 2). Practical points:
- **Solve it as a small QP.** The demo uses SciPy SLSQP with the bounds and the sum-to-one constraint, and also non-negative least squares with the constraint appended as a heavily weighted extra row, which gives the same weights about 500× faster. The fast version matters for placebo loops.
- **De-mean, or add an intercept.** Matching levels exactly forces weight onto towns of similar size. De-meaning lets the weights match the shape.
- **Inference by placebo.** Re-run the method with fake treated units drawn from the donors (placebo in space) and with a fake launch date inside the pre-period (placebo in time). The real estimate should stand out from the placebo distribution.
- **Check the fit.** A poor pre-period fit (high RMSE relative to the effect) means the treated unit is outside the donors' range. If the pilot towns grow faster than every donor, no convex combination matches them.
- **Extensions.** Augmented synthetic control adds an outcome model to correct poor fit (Ben-Michael, Feller and Rothstein, 2021). Synthetic difference-in-differences combines unit weights with time weights (Arkhangelsky et al., 2021). Bayesian structural time series (CausalImpact; Brodersen et al., 2015) and Meta's open-source GeoLift are the common packaged tools for geo tests.

#### 4.2.5 CUPED and regression adjustment
For a randomised test, adjust the town outcome by its pre-period value (Section 2). Town sales are very stable from quarter to quarter, so $\rho$ is often above 0.9, and CUPED cuts the number of towns needed by 5–10×. More covariates (same quarter last year, rural share) can be added through a regression $Y = \alpha + \tau D + \beta^\top X$ with $X$ measured before assignment (Lin, 2013).

#### 4.2.6 Power for clustered tests
Compute power at the unit you randomise. Estimate the ICC and the pre/post correlation from last year's DMS data, plug them into the formula in Section 2, and check with a simulation that also reproduces your analysis (CUPED, stratification, clustered errors). Two things change the answer most: more outlets per town barely helps once $\sigma_w^2/m$ is small next to $\sigma_b^2$, and the pre-period adjustment helps far more than either.

#### 4.2.7 Decision analysis and the memo
A p-value answers "is the lift different from zero?". Leadership asks "does it pay?". The breakeven lift, not zero, is the line that matters:
- Put a **prior** on the lift from past programmes (a meta-analysis of your own tests).
- Compute **EV of acting now** and **EVPI**. If EVPI is smaller than the cheapest useful test, decide now.
- Choose the test size by **EVSI minus test cost and delay**. It is usually smaller than the size that gives 80% power at a small MDE.
- After the test, update to a **posterior**, report $P(L > L^\*)$, expected profit, and a downside (P10). Decide on expected profit, and manage the downside with staged rollout and a holdout.

The memo for leadership fits on one screen: the ask (what, where, cost), the evidence (randomised test, effect with interval, what is not evidence), the economics (breakeven, probability of clearing it, expected profit and downside), and the decision with its guardrails (waves, holdout, stop rule).

#### Why this stack won
Randomisation removes selection bias, which no model can do reliably with 15 hand-picked towns. CUPED and stratification make randomised town tests affordable with tens of towns instead of hundreds. When randomisation is impossible, synthetic control and matched markets give a transparent counterfactual with placebo checks that a sales head can follow. Decision analysis connects the statistics to the money: it sizes the test by what the answer is worth and replaces "significant or not" with "profitable or not".

### 4.3 Where it's heading (2025–2026)
- **Experimentation platforms for physical markets.** Test registries, automated stratified assignment, and standard read-outs (CUPED, synthetic control, placebo checks) as a shared service, so every pilot produces a credible read. Commercial test-and-learn tools have done this for retailers for years; FMCG analytics teams increasingly build their own on DMS data.
- **eB2B apps make outlet-level tests possible.** When shops order through the company's app, offers, recommendations and schemes can be randomised by outlet, with the same clustering caveats (salesmen and distributors are shared).
- **Geo tests as MMM calibration.** Open-source MMMs (Meridian, Robyn, PyMC-Marketing) take lift-test results as priors or calibration targets; regional media tests become a routine input rather than a one-off.
- **Bayesian and sequential reads.** Posterior probability of clearing breakeven and always-valid confidence sequences let teams stop early without inflating false positives.
- **Synthetic DiD and augmented SC by default** for non-randomised pilots, with conformal or permutation inference.
- **LLM assistants** draft the memo, the test registry entry and the analysis code from a template. The numbers still come from the pipeline, and the decision rule is written down before the test.

---

## 5. Worked example

Run `python3 decision_experiments.py`. Part 1 has 150 towns × 104 weeks of log secondary sales built from a factor model: town growth (mean 6% a year, sd 5%), a national summer-to-festive cycle with a Diwali spike, a rural post-harvest bump and monsoon dip loaded on each town's rural share, an urban competitor launch in week 84, and noise. The sales head picks 15 pilot towns with a probability that rises with growth and falls with rural share. The programme starts in week 78 with a true lift of +5%. Parts 2 and 3 use outlet-level variance components (town sd 0.20, town × period 0.04, outlet 0.60, outlet × period 0.20 on log sales). All money is illustrative. Actual output:

```
Part 1: reading last year's pilot. 150 towns x 104 weeks of secondary sales; 15 pilot towns from week 78; true lift +5%
  pilot towns were picked, not randomised: growth 11.7%/yr vs 5.2%/yr elsewhere, rural share 0.35 vs 0.51
                                lift est. error vs truth (pt) in-time placebo (truth 0)
before / after (26 wk each)        +18.4%               +13.4                     -2.7%
pilot vs other towns, post only     +7.2%                +2.2                     -0.6%
difference-in-differences          +11.3%                +6.3                     +4.9%
matched markets (3 NN) + DiD        +6.5%                +1.5                     +3.1%
synthetic control                   +5.7%                +0.7                     +1.8%
  synthetic control weights: SLSQP and NNLS-with-sum-row agree to 2.6e-06
  synthetic control: 20 donor towns with weight > 1%, top-5 weights 0.14, 0.10, 0.09, 0.08, 0.07; pre-period RMSE 0.008 log points
  placebo in space (200 fake 15-town pilots): sd 0.4 pt, p-value 0.000 for the +5.7% estimate
  Monte Carlo, 100 simulated pilots (true lift +5.0%):
                                 mean est. %  bias pt  sd pt  RMSE pt
before / after (26 wk each)            17.96    12.96   0.86    12.99
pilot vs other towns, post only        15.54    10.54  19.99    22.51
difference-in-differences              10.89     5.89   1.32     6.03
matched markets (3 NN) + DiD            6.23     1.23   0.66     1.39
synthetic control                       5.53     0.53   0.44     0.69

Part 2: designing a town-randomised test (outlet panel of 50 outlets per town, 12-week read)
  from history (200 towns): ICC 0.085, outlet log-sales variance 0.441, town-mean variance 0.0449, corr(town pre, town post) 0.934
  design effect = 1 + (m - 1) x ICC = 1 + 49 x 0.085 = 5.17
  sample size per arm for MDE +5%, alpha 5% two-sided, power 80%:
  method                                 outlets   towns
  outlets treated as iid (wrong)            2908      59
  iid x design effect                      15031     301
  town-level analysis                      14799     296
  town-level + CUPED (pre-period)           1890      38
  A/A tests (1000 sims, 30 towns per arm, no true effect): false-positive rate at alpha 5%
    outlet-level t-test, ignores clustering    40.3%
    town-level t-test                            5.3%
    town-level CUPED                             4.5%
  power for a true +5% lift, by towns per arm (simulated, 1000 sims; formula in brackets):
   towns/arm       town t-test             CUPED  CUPED s.e.
          10         7% ( 7%)        31% (30%)      2.93pt
          20        10% (11%)        59% (53%)      2.13pt
          30        14% (14%)        74% (70%)      1.75pt
          40        17% (18%)        87% (82%)      1.52pt
          60        23% (24%)        96% (94%)      1.25pt

Part 3: go / no-go for the national rollout (illustrative economics, 24-month horizon)
  cost Rs 28.8 cr (3 lakh outlets x Rs 480/yr); value Rs 7.2 cr per 1% lift (Rs 900 cr sales x 40% margin) -> breakeven lift 4.00%
  prior lift N(3.0%, 2.5%^2): P(lift > breakeven) 34%; expected profit of rolling out now Rs -7.2 cr -> best action without a test: do nothing (EV Rs 0.0 cr)
  EVPI (value of knowing the lift exactly) = Rs 4.1 cr: no test is worth more than this
  value of a test (CUPED design from Part 2; EVSI already net of the 4-month delay):
 towns/arm  s.e. pt  EVSI cr  test cost cr  net value cr
        10     3.39     1.33          0.40          0.93
        20     2.39     1.97          0.55          1.42
        30     1.95     2.31          0.70          1.61
        40     1.69     2.52          0.85          1.67
        60     1.38     2.77          1.15          1.62
        80     1.20     2.92          1.45          1.47
       120     0.98     3.08          2.05          1.03
  -> best test: 40 towns per arm (net value Rs 1.7 cr vs EVPI Rs 4.1 cr)
  decision rules over 200k simulated worlds (true lift ~ prior; test = 40 towns/arm, CUPED):
  rule                                    P(go)  wrong calls  E[profit] cr
  never roll out                             0%          34%          0.00
  roll out now, no test                    100%          66%         -7.17
  pilot before/after > breakeven           100%          66%         -7.17
  test, go if p < 0.05 and lift > 0         46%          20%          1.36
  test, go if expected profit > 0           32%          17%          1.70
  perfect information (EVPI ceiling)        34%           0%          4.17
  the test we ran (40 towns per arm; true lift +5.0%):
    town t-test, no CUPED  lift +10.3% (s.e. 4.7 pt)
    CUPED                  lift +5.2% (s.e. 1.7 pt), 95% CI [+1.7%, +8.8%], p = 0.0041
    posterior (with prior) lift 4.5% +/- 1.4 pt; P(lift > breakeven 4.0%) = 63%
    rollout profit over the remaining 20 months: expected Rs +2.8 cr, P10 Rs -8.0 cr, P90 Rs +13.7 cr; expected loss of GO Rs 2.1 cr

  DECISION MEMO (one screen for leadership)
    Ask      : roll Shelf Champion out to 3 lakh outlets, Rs 14.4 cr/yr.
    Evidence : randomised test in 80 towns, 12 weeks: sales +5.2% (95% CI +1.7% to +8.8%).
               Last year's pilot read by before/after overstated the lift; do not use it.
    Economics: breakeven lift 4.0%. Chance we clear it 63%. Expected profit Rs +2.8 cr (P10 -8.0, P90 +13.7).
    Decision : GO, in two waves, with 10% of towns held back as a control; stop wave 2 if the
               wave-1 read against the holdout is below breakeven.

Total runtime 1.6 s
```

### How to read it
- **Before/after says +18%** for a +5% programme. The post window holds the festive season and Diwali, and the hand-picked towns grow 11.7% a year. That is the number that would have gone into last year's review deck. It is stable (sd 0.9 pt over 100 runs), so it looks convincing; it is just wrong.
- **Pilot vs the rest is noise around a bias.** In this draw it is +7%, but across 100 runs its sd is 20 points, because it compares levels of different towns.
- **DiD halves the error but stays at +11%.** Control towns are more rural and grow slower, so parallel trends fails. The **in-time placebo** (fake launch in week 52, true effect 0) shows +4.9% for DiD: the diagnostic that would have warned you before launch.
- **Matched markets (+6.5%) and synthetic control (+5.7%) come close.** Over 100 runs synthetic control has a bias of 0.5 pt and an RMSE of 0.7 pt, against 13 pt for before/after. Its weights spread over about 20 donor towns, the pre-period fit is within 0.8% a week, and SLSQP and NNLS give the same weights. The remaining bias is the part of the growth difference that the donors cannot fully reproduce.
- **The placebo p-value is 0.000.** Fake 15-town pilots built from other towns give estimates with sd 0.4 pt, so +5.7% is far outside them. That says the pilot towns differ from the donors after launch; it does not prove the size is right. Use the Monte Carlo (or a randomised test) for that.
- **Clustering is not a detail.** With ICC 0.085 and 50 outlets per town, the design effect is 5.2. Treating outlets as independent says 59 towns per arm are enough for a 5% MDE; the honest town-level number is about 300. In A/A tests, an outlet-level t-test "finds" an effect **40% of the time** when there is none. Town-level tests hold the 5% false-positive rate.
- **CUPED makes the test affordable.** The pre/post town correlation is 0.93, so CUPED cuts the variance by 87%: 38 towns per arm instead of about 300. At 40 towns per arm, power for +5% goes from 17% (plain t-test) to 87% (CUPED). The formula and the simulation agree within a few points.
- **Without a test, do nothing.** The prior (3% ± 2.5% from past programmes) is below the 4% breakeven, so rolling out now has expected profit −₹7.2 crore. But there is a 34% chance the programme pays, so perfect information is worth ₹4.1 crore.
- **The best test is not the biggest.** Net value peaks at 40 towns per arm (₹1.7 crore). A 120-town test learns more but costs more and still leaves the delay. Notice that the EV-optimal size (40) is close to the CUPED 80%-power size (38) here; that is a coincidence of these numbers, not a rule.
- **Decide on profit, not significance.** Over 200k simulated worlds, "go if p < 0.05" rolls out 46% of the time and earns ₹1.36 crore on average; "go if expected profit > 0" rolls out 32% of the time and earns ₹1.70 crore. The significance rule ships programmes that are real but below breakeven. "Roll out now" and "trust the pilot's before/after" are the same decision (always go) and lose ₹7.2 crore on average.
- **The test we ran** reads +5.2% with CUPED (CI +1.7% to +8.8%, p = 0.004). The same data without CUPED says +10.3% ± 4.7: the same truth, read with almost three times the standard error. Shrinking toward the prior gives 4.5%, a 63% chance of clearing breakeven and an expected profit of +₹2.8 crore with a P10 of −₹8.0 crore. That downside is why the memo says GO **in waves with a holdout**, not GO everywhere at once.
- **One test is one draw.** The seed for the read-out was chosen so that the estimate lands near the truth; seeds 1–12 give CUPED estimates from +1.5% to +6.7% (the s.e. is 1.7 pt), and some would lead to NO-GO. The decision-rule table is what tells you the process is right on average.

---

## 6. Evaluation

### 6.1 Offline (before and while you read the test)
| Check | How |
|---|---|
| Recover a known effect | simulate data with your real towns, seasonality and shocks plus a known lift, and run the full analysis, as in Part 1's Monte Carlo |
| A/A test | run the analysis on two pre-period windows with the real assignment; false-positive rate should be near α |
| Balance | compare arms on pre-period sales, growth, rural share and distribution; standardised differences below 0.1 |
| Placebo in time | fake launch date inside the pre-period; the estimate should be near zero (DiD failing this means parallel trends fails) |
| Placebo in space | apply the method to untreated towns; the real estimate should sit in the tail |
| Pre-period fit | synthetic control RMSE before launch, small next to the expected effect |
| Power by simulation | simulate the exact design and estimator; the formula is a first guess, not the answer |
| Sensitivity | drop one town at a time, change the pre-window, exclude towns hit by a shock |

### 6.2 In market
- **Staged rollout with a holdout.** Roll out to most towns in waves and keep 5–10% of towns (randomly chosen) without the programme for two or more quarters. The holdout read is the real effect at scale.
- **Guardrails.** Distribution (did any outlets drop the brand?), competitor share in the same outlets, scheme cost per outlet, distributor claims, primary vs secondary gap (loading).
- **Compliance.** Share of outlets where the display is actually up (photo audit). If compliance at scale is 60% against 90% in the test, the ITT effect at scale will be lower.

### 6.3 Why the test and the rollout disagree
- **Execution at scale.** The test got the best merchandisers and management attention. The rollout gets the average salesman.
- **Winner's curse.** Programmes are rolled out because their test reads were high, so the reads overstate the average true effect. Shrinking toward a prior corrects part of it.
- **Novelty and decay.** Shoppers notice a new display for a few weeks; the long-run lift is smaller.
- **Spillover and competition.** Control towns may have been partly treated (understating the effect), and competitors respond to a national programme but not to a 40-town test.
- **Different towns.** A test in urban Maharashtra tells you less about rural Bihar. Read heterogeneity by stratum, and roll out first where the test was run.

---

## 7. Production notes
- **Test registry and calendar.** Every test has an entry written before launch: hypothesis, unit, metric, MDE, estimator, decision rule and owner. A calendar stops two teams testing in the same towns at once.
- **Assignment service.** Stratified or paired randomisation with a stored seed, a buffer list, and a check that test towns are not in other live tests.
- **Data pipeline.** DMS secondary sales by outlet and week, cleaned for distributor loading and returns, mapped to towns. Retail audit and panel reads arrive later as a confirmation.
- **Standard read-out.** The same notebook or dashboard for every test: balance table, event-study plot, CUPED estimate with CI, placebo checks, posterior and $P(L > L^\*)$, expected profit. Analysts should not be choosing the method after seeing the data.
- **Programme economics owned by finance.** Fee per outlet, margin and rollout scope come from finance, not the analyst, and are fixed before the read.
- **Decision log.** Record the decision, the posterior and the expected profit. A year later, compare with the holdout read. It is the only way to calibrate your priors and your analysts.
- **Prior library.** Keep a table of past test results by programme type. It is the prior for the next decision and the basis for EVSI.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Before/after on pilot towns | trend, festive season and shocks are counted as lift | control towns; DiD at minimum, randomisation best |
| Sales head picks the pilot towns | selected for momentum, so any comparison is biased | randomise; if not possible, synthetic control with placebo checks |
| Outlet-level analysis of a town-level test | standard errors far too small; 40% false positives in the demo | analyse at the randomised unit, or cluster the errors |
| Power computed as if outlets were independent | test is 5× too small | design effect, ICC from history, simulation |
| No pre-period adjustment | needs 5–10× more towns | CUPED / regression on pre-period sales, stratification |
| Adjusting for post-launch variables | blocks part of the effect (bad controls) | only covariates measured before assignment |
| DiD without checking pre-trends | biased when treated towns grow differently | event-study leads, in-time placebo, synthetic control |
| Staggered rollout with two-way fixed effects | early-treated towns act as controls; can flip the sign | Callaway–Sant'Anna or not-yet-treated comparisons |
| Reading primary sales | distributors load stock into pilot towns at launch | secondary sales or offtake, 8–12 weeks |
| Per-protocol analysis ("outlets that installed the display") | compares better outlets with worse | intention to treat; report compliance separately |
| "Significant, so roll out" | real but below-breakeven programmes get shipped | decide on expected profit versus breakeven |
| Peeking and stopping when significant | false positives inflate | fixed horizon, or sequential methods designed for it |
| No holdout after rollout | the effect at scale is never measured; priors never improve | keep 5–10% of towns out for two quarters |

---

## 9. Interview questions

**1. Last quarter's visibility pilot shows +18% sales versus before. Do you believe it?**
No. Before/after includes trend, season (the post window had Diwali) and any shock in the window, and the pilot towns were probably picked because they were doing well. Ask for control towns: DiD at least, and check pre-trends with an in-time placebo. If the treated towns were hand-picked, use synthetic control or matched markets, and plan a randomised test before a national rollout.

**2. Why randomise at town level and not outlet level?**
The programme is executed by distributors' salesmen for whole beats and towns, wholesalers and salesmen spill over between nearby outlets, and shops in one town talk. Randomising outlets in the same town contaminates control. Randomise at the unit where the treatment can be switched on cleanly, and analyse at that unit.

**3. What is the design effect, and what does it do to sample size?**
$\text{DEFF} = 1 + (m-1)\rho_{ICC}$ for $m$ outlets per cluster. It is the factor by which clustering inflates the variance compared with independent outlets. With ICC 0.085 and 50 outlets per town it is about 5.2, so a test sized as if outlets were independent is five times too small and its false-positive rate is far above 5%.

**4. You can only afford 40 towns per arm. How do you get enough power?**
Use pre-period sales: CUPED or regression adjustment, and stratified or paired randomisation on the same variable. Town sales are very stable, so $1-\rho^2$ can be 0.1–0.2, cutting the towns needed by 5–10×. Also use a longer read window, a less noisy metric (value per outlet, winsorised), and a one-sided test if only a positive effect leads to action.

**5. Explain CUPED. Why is it unbiased?**
Replace $Y$ with $Y - \theta(X - \bar X)$, where $X$ is the same metric before the test and $\theta = \operatorname{Cov}(Y,X)/\operatorname{Var}(X)$. Because $X$ was measured before randomisation, it has the same distribution in both arms, so the adjustment changes the variance but not the expected difference. The variance falls by the factor $1-\rho^2$. DiD on logs is CUPED with $\theta = 1$.

**6. When would you use synthetic control instead of DiD?**
When there are few treated units (one state, a handful of towns), the treatment was not randomised, and you have a long pre-period. DiD assumes treated and control would have moved in parallel; synthetic control finds weights that make that true in the pre-period. Check the pre-period fit and use placebo tests for inference.

**7. How do you get a p-value or interval for synthetic control?**
Placebo tests. Apply the method to each donor town (or random groups of them) as if it were treated, and see where the real estimate falls in that distribution. Use the ratio of post- to pre-period RMSE to account for donors that fit badly. Placebo in time (a fake launch date) checks the method itself.

**8. The test shows +3.5% with p = 0.05. The programme breaks even at +4%. What do you recommend?**
Significance is the wrong question. The point estimate is below breakeven, so expected profit is negative unless the prior is strongly positive. Compute the posterior with a prior from past programmes, $P(L > 4\%)$ and the expected profit. Options: no-go, a cheaper version of the programme (lower fee, only the outlet segments where the lift is higher), or a larger test if EVSI justifies it.

**9. What is the value of information? How does it set the size of a test?**
EVPI is how much better you would do on average if you knew the true effect: $E[\max(0,\Pi)] - \max(0, E[\Pi])$. No test is worth more. EVSI is the same for an imperfect test with standard error $s$. Choose the test size that maximises EVSI minus the test cost and the profit lost by waiting. If EVPI is tiny (the decision is clear either way), skip the test.

**10. How would you write the decision memo?**
One screen. The ask: what, where, how much a year. The evidence: the randomised test, the effect with its interval, and which numbers are not evidence (before/after). The economics: breakeven lift, probability of clearing it, expected profit and a downside case. The decision with guardrails: waves, a holdout, a stop rule and the date of the next read.

**11. Your rollout delivers half the lift the test showed. Why?**
Execution at scale (lower compliance, average salesmen), winner's curse (you rolled out because the read was high), novelty fading, competitors reacting to a national programme, and rollout towns that differ from test towns. A permanent holdout measures the real effect, and shrinking test reads toward a prior reduces the gap next time.

**12. A state-level price increase went live in three states on different dates. How do you measure it?**
A staggered DiD with group-time effects (Callaway–Sant'Anna), comparing each state with not-yet-treated and never-treated states, with an event-study plot of leads and lags. Or a synthetic control per state from the untreated states. Use secondary or offtake data, account for pipeline loading before the increase, and cluster errors by state or region (few clusters: use a wild cluster bootstrap or permutation inference).

---

## 10. References
- Abadie, A. and Gardeazabal, J. "The Economic Costs of Conflict: A Case Study of the Basque Country." *American Economic Review*, 2003.
- Abadie, A., Diamond, A. and Hainmueller, J. "Synthetic Control Methods for Comparative Case Studies." *Journal of the American Statistical Association*, 2010.
- Abadie, A. "Using Synthetic Controls: Feasibility, Data Requirements, and Methodological Aspects." *Journal of Economic Literature*, 2021.
- Arkhangelsky, D., Athey, S., Hirshberg, D. A., Imbens, G. W. and Wager, S. "Synthetic Difference-in-Differences." *American Economic Review*, 2021.
- Ben-Michael, E., Feller, A. and Rothstein, J. "The Augmented Synthetic Control Method." *Journal of the American Statistical Association*, 2021.
- Bertrand, M., Duflo, E. and Mullainathan, S. "How Much Should We Trust Differences-in-Differences Estimates?" *Quarterly Journal of Economics*, 2004.
- Goodman-Bacon, A. "Difference-in-differences with variation in treatment timing." *Journal of Econometrics*, 2021.
- Callaway, B. and Sant'Anna, P. H. C. "Difference-in-Differences with multiple time periods." *Journal of Econometrics*, 2021.
- Deng, A., Xu, Y., Kohavi, R. and Walker, T. "Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data" (CUPED). WSDM 2013.
- Lin, W. "Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique." *Annals of Applied Statistics*, 2013.
- Kohavi, R., Tang, D. and Xu, Y. *Trustworthy Online Controlled Experiments.* Cambridge University Press, 2020.
- Donner, A. and Klar, N. *Design and Analysis of Cluster Randomization Trials in Health Research.* Arnold, 2000.
- Imbens, G. W. and Rubin, D. B. *Causal Inference for Statistics, Social, and Biomedical Sciences.* Cambridge University Press, 2015.
- Angrist, J. D. and Pischke, J.-S. *Mostly Harmless Econometrics.* Princeton University Press, 2009.
- Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N. and Scott, S. L. "Inferring causal impact using Bayesian structural time-series models" (CausalImpact). *Annals of Applied Statistics*, 2015.
- Vaver, J. and Koehler, J. "Measuring Ad Effectiveness Using Geo Experiments." Google Research, 2011.
- GeoLift (Meta, open source): https://github.com/facebookincubator/GeoLift
- Raiffa, H. and Schlaifer, R. *Applied Statistical Decision Theory.* Harvard Business School, 1961.
- Howard, R. A. "Information Value Theory." *IEEE Transactions on Systems Science and Cybernetics*, 1966.
- Virtanen, P. et al. "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." *Nature Methods*, 2020 (SLSQP and NNLS in `scipy.optimize`).
