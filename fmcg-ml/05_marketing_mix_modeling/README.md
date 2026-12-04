# 05 · Marketing Mix Modelling (MMM)

An FMCG brand spends a large share of its revenue on advertising and promotion, and the CFO asks the same question every year: *what did we get for it, and how should we split next year's budget?* The company cannot track a TV viewer to a shampoo sachet bought at a kirana, so the answer has to come from aggregate data: weekly sales, weekly spend per channel, and everything else that moves sales. This tutorial covers the modelling side as marketing-science teams run it today: **Bayesian MMM with geometric adstock (carry-over) and Hill saturation, coefficients parameterised by ROI so that priors and experiment results go straight in, calibration with geo lift tests, geo-level hierarchical models, ROI versus marginal ROI, response curves, and budget reallocation by constrained optimisation.** This is the approach behind Google Meridian, Meta Robyn and PyMC-Marketing. Spend-share attribution, last-touch platform ROAS and OLS on raw spend appear only as baselines.

Related notes: price and promotion are the controls an MMM must include, and they are modelled properly in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/) and [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/). The geo experiments that calibrate an MMM (matched markets, diff-in-diff, synthetic control, power for clustered tests) are in [../08_decision_science_experiments/](../08_decision_science_experiments/). Media plans also feed the forecast in [../02_demand_forecasting/](../02_demand_forecasting/). Bayesian linear regression and priors are in [../../ml-doc/03_model_selection_bayesian_regression.md](../../ml-doc/03_model_selection_bayesian_regression.md), and A/B test maths in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/). The online version of "what did this spend cause?" (double ML for discounts, uplift for coupons) is in [../../ecommerce-ml/06_pricing_and_discounts/](../../ecommerce-ml/06_pricing_and_discounts/) and [../../ecommerce-ml/10_customer_analytics/](../../ecommerce-ml/10_customer_analytics/).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [marketing_mix_model.py](marketing_mix_model.py): three years of weekly synthetic sales for "Brand A shampoo" with four channels (TV, digital, print, in-store) whose **true adstock, Hill and ROI parameters are known**. TV and digital are 0.91 correlated. It compares **spend share, last-touch ROAS and OLS on raw spend** with a structural MMM fitted three ways: **flat-prior maximum likelihood** (with 8 refits on resampled data), **Bayesian with weak ROI priors**, and **Bayesian with a geo lift test on digital as an informative prior**. The posterior comes from MAP → Laplace → adaptive random-walk Metropolis, with two chains and R-hat. It then reports **ROI vs marginal ROI and response curves**, and reallocates next year's budget with **SciPy SLSQP**, scoring each plan on the true curves. NumPy, pandas and SciPy, about 15–25 s on a laptop.

---

## 1. The business problem

### Where it shows up
- **Annual budget setting.** How much to spend on the brand next year, and how to split it across TV, digital video, social, print, outdoor, in-store visibility and influencers.
- **Mid-year reallocation.** "Digital is over-delivering, shall we move ₹20 crore from TV?" A good MMM gives the marginal answer, not the average one.
- **Proving marketing's value.** Finance wants incremental sales per rupee, with an honest range, before approving the budget.
- **Planning around peaks.** How much to put behind Diwali, summer (talc, beverages, ice cream) or the IPL season, and how early to start because of carry-over.
- **Trade vs media.** The same model, with trade promotions as a driver, tells you whether the next crore works harder as consumer media or as retailer visibility (module [04](../04_trade_promotion_optimization/) goes deeper on trade spend).

### Why it matters in India
- **TV is still the biggest reach medium for mass FMCG**, especially in rural India, Hindi-speaking states and regional-language markets. It is also expensive, bought in bursts, and hard to measure directly.
- **Digital is growing fast and is easy to over-credit.** YouTube, Meta, OTT and quick-commerce retail media report their own ROAS, and those numbers include many people who would have bought anyway.
- **In-store is a channel.** Paid visibility, shelf strips, dangler and POSM at kirana and modern-trade stores, and paid placements on eB2B apps, have no "clicks" at all. Click-based attribution gives them nothing.
- **Festive and seasonal clustering.** Every channel is pushed in the four to six weeks before Diwali, which makes channel effects collinear and mixes them with festive demand.
- **Data is aggregated and late.** Weekly secondary sales from distributor systems, monthly or bi-monthly retail audits, weekly BARC TV ratings. User-level paths to purchase mostly do not exist.
- **Regions behave differently.** A Tamil-language TV campaign and a Hindi GEC campaign are different media. Rural and urban respond differently. This pushes teams toward geo-level models.

### The money metric
| Goal | Metric |
|---|---|
| Effectiveness | **ROI** = incremental sales ₹ / media ₹, per channel, with an interval |
| Allocation | **marginal ROI (mROI)** = extra sales from the next rupee; equalise it across channels |
| Profitability | incremental gross margin − spend; the profit break-even mROI is 1 / gross margin |
| Growth | incremental volume and market share; brand KPIs (awareness, penetration from household panels) as long-term guardrails |
| Plan quality | predicted uplift of the recommended split over the current one, and the share of that uplift confirmed by a test |

The model is useful when it changes next year's split and a test confirms the change paid off. A good fit to past sales is not enough.

---

## 2. Problem formulation

**The causal quantity.** For each channel $c$, the extra sales caused by its spend, as a function of how much is spent and when. This is a counterfactual ("sales if TV had been switched off") estimated from observational time series, so it rests on modelling assumptions and, ideally, on experiments.

**Unit.** Brand (or category) × week, national or by region. Usually 2–3 years: long enough to see several seasons, short enough that the market has not changed completely. That is only 104–156 rows for national data, which is why priors and geo-level data matter.

**The structural model** (additive form, as in the demo):

$$y_t = \mu + \tau t + \sum_k \gamma_k z_{k,t} + \sum_{c} \beta_c \, h_c\big(a_{c,t}\big) + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal N(0, \sigma^2)$$

where $z_{k,t}$ are controls (seasonality, festival, price, distribution, competitor activity), $a_{c,t}$ is adstocked spend, and $h_c$ is a saturation curve.

**Adstock (carry-over).** Geometric, normalised so that a steady spend $x$ gives adstock $x$:

$$a_{c,t} = (1 - \lambda_c)\, x_{c,t} + \lambda_c\, a_{c,t-1}, \qquad 0 \le \lambda_c < 1$$

$\lambda_c$ is the share of this week's effect that carries into next week. The half-life is $\log 0.5 / \log \lambda_c$ weeks. TV typically has longer carry-over than search or in-store.

**Saturation (diminishing returns).** The Hill curve:

$$h(a) = \frac{a^{S}}{a^{S} + K^{S}}$$

$K$ is the adstocked spend at which the channel delivers half its maximum effect $\beta_c$. $S \le 1$ gives a concave curve. $S > 1$ gives an S-curve, for media that needs a minimum reach before it works (TV).

**ROI and marginal ROI.** Over a window,

$$\text{ROI}_c = \frac{\sum_t \beta_c\, h_c(a_{c,t})}{\sum_t x_{c,t}}, \qquad \text{mROI}_c = \frac{\partial \sum_t \beta_c\, h_c(a_{c,t})}{\partial\, (\text{spend}_c)}$$

ROI is the average return of every rupee spent. mROI is the return of the next rupee. Budget decisions need mROI.

**ROI parameterisation.** Instead of a prior on $\beta_c$ (whose scale nobody can guess), put the prior on ROI and derive $\beta_c$:

$$\beta_c = \text{ROI}_c \cdot \frac{\sum_t x_{c,t}}{\sum_t h_c(a_{c,t})}$$

Now "ROI is probably between 0.3 and 3" or "the lift test said 1.31 ± 0.25" is a prior you can write down. Meridian uses this parameterisation.

**The decision.** Choose next period's spend per channel to maximise predicted incremental sales (or margin) under a fixed budget and business bounds:

$$\max_{s_1..s_C}\ \sum_c R_c(s_c) \quad \text{s.t.}\quad \sum_c s_c = B, \quad \ell_c \le s_c \le u_c$$

At an interior optimum all channels have the same mROI (the Lagrange multiplier). If the total budget is also a choice, keep spending while $\text{gross margin} \times \text{mROI} > 1$.

**Traps in the data.**
- **Collinearity.** Channels are planned together. In the demo TV and digital spend are 0.91 correlated. The data can tell you their combined effect much better than the split.
- **Endogeneity.** Media is placed when sales are expected to be high (Diwali, summer, launches). Without seasonality and festival controls, media takes the credit for seasonal demand.
- **Baseline vs media.** The intercept, trend and media effects trade off against each other. Small changes in the baseline move total media ROI a lot.
- **Long-term effects.** Brand advertising builds base sales over years. A weekly MMM captures only the short-term part (weeks to months).
- **Aggregation.** National weekly data hides regional variation, which is the variation that would identify effects best.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `sales` | brand / SKU group, region, week, volume, value (secondary sales from DMS; retail audit offtake where available) |
| `media_spend` | channel, sub-channel (Hindi GEC, regional TV, YouTube, Meta, OTT, quick-commerce ads), region, week, spend ₹, GRPs / impressions / reach |
| `in_store` | paid visibility, POSM, eB2B app placements by region × week (spend and outlets covered) |
| `price_promo` | average price, price index vs competitors, trade-promo depth and spend by week |
| `distribution` | numeric and weighted distribution by region × month |
| `competitor` | competitor ad spend or GRPs (AdEx monitoring), competitor price and launches |
| `calendar_macro` | festivals (Diwali date moves each year), IPL weeks, monsoon rainfall, CPI / rural wage growth, GST changes |
| `experiments` | geo lift tests: channel, regions treated / control, dates, estimated lift and s.e. |

### Feature families
| Family | Examples | Role in the model |
|---|---|---|
| Media | spend or exposure (GRPs, impressions) per channel | adstock + saturation, the effects you want |
| Seasonality | Fourier terms, week of year, festival flags with the right date each year | control; without it media absorbs seasonal demand |
| Price and promo | price index, promo depth, trade spend | control (module 03 / 04 are the specialist models) |
| Distribution | weighted distribution | control; a brand cannot sell where it is not stocked |
| Competition | competitor GRPs, price gaps, launches | control |
| Macro | rainfall (rural), inflation, wage growth | control for slow drifts in demand |
| Experiments | lift-test estimates per channel | priors or extra likelihood terms (calibration) |

**Spend or exposure?** Model exposure (GRPs, impressions) when you have it, because cost per GRP changes over the year and differs by region. Convert back to rupees for ROI and the optimiser.

---

## 4. Models

### 4.1 Baseline
Three common baselines, all used in the demo:
- **Spend-share attribution.** Estimate total media-driven sales somehow (often a rule of thumb, "media drives 15% of sales"), then split it by spend share. Every channel gets the same ROI by construction, so the result can never say "move money".
- **Last-touch platform ROAS.** Each digital platform reports sales from users who clicked or viewed an ad before buying online. It counts buyers who would have bought anyway, and TV, print and in-store get zero because they have no clicks.
- **OLS on raw spend.** Regress sales on spend per channel with seasonal controls. It ignores carry-over and saturation, so effects are averaged wrongly, and with collinear channels the coefficients are unstable and can have the wrong sign.

### 4.2 Current industry approach

#### 4.2.1 Adstock and saturation
Geometric adstock and the Hill curve (Section 2) are the default in Meridian, Robyn and PyMC-Marketing. Common alternatives:
- **Delayed / Weibull adstock** when the peak effect comes a few weeks after the spend (TV campaigns building awareness; Robyn offers Weibull CDF and PDF adstock).
- **Logistic or exponential saturation** ($1 - e^{-a/K}$) when an S-curve is not needed.
- **Reach and frequency** instead of spend, so that saturation depends on how many times the same people saw the ad (Meridian supports R&F inputs for some channels).

Order matters: adstock then saturation (the usual choice) means saturation acts on accumulated pressure. The two are not interchangeable.

#### 4.2.2 Bayesian regression with informative priors
With about 150 weekly rows and 20–30 parameters, the likelihood alone leaves many parameters weakly identified. Priors carry what the business already knows:

| Parameter | Prior used in the demo | Where it comes from |
|---|---|---|
| ROI per channel | log-normal, median 1.0, log-s.d. 0.7 (weak) | past models, industry benchmarks |
| ROI for a tested channel | log-normal centred on the lift-test estimate, s.d. from its standard error | geo experiments |
| Adstock decay | logit-normal, centre 0.5 TV, 0.3 digital / print, 0.2 in-store | channel type, past models |
| Half-saturation $K$ | log-normal around the channel's mean weekly spend | where in the curve the brand usually operates |
| Hill shape $S$ | log-normal, centre 1.6 for TV, 1.0 others | TV needs reach to work |
| Controls | wide normal | let the data speak |

Posterior inference in production uses Hamiltonian Monte Carlo (NUTS in PyMC / Stan / NumPyro / TensorFlow Probability). The demo keeps to NumPy and SciPy:

```
theta = [controls | log ROI, logit decay, log K, log S per channel | log sigma]
MAP:      maximise log posterior with L-BFGS-B over the nonlinear params;
          the control coefficients are solved in closed form (ridge) at each step
Laplace:  numerical Hessian at the MAP -> Gaussian approximation -> proposal shape
MCMC:     random-walk Metropolis, 2 chains x 30k steps, step size tuned to ~25%
          acceptance, proposal re-shaped from burn-in draws (adaptive Metropolis)
check:    R-hat < 1.05 for every channel ROI, acceptance ~25%
output:   posterior draws -> ROI, mROI, response curves, each with intervals
```

The output is not one number per channel but a distribution. Report the median and a 90% interval, and flag channels where the posterior equals the prior (the data said nothing).

#### 4.2.3 Collinearity, and calibration with lift tests
When TV and digital rise and fall together, many (TV, digital) splits fit the sales equally well. Without priors the fit lands on one of them almost at random. Refit on slightly different data and the split jumps (the demo's flat-prior refits give TV ROI anywhere from 0.56 to 4.90). Priors keep estimates in a sensible range, but they cannot find the true split either.

**Experiments break the tie.** A geo lift test (switch digital off in a random set of matched states or districts for 4–8 weeks, compare with control regions, see module [08](../08_decision_science_experiments/)) measures one channel's incremental effect directly. Once digital's ROI is pinned, the data assigns the remaining joint effect to TV. Three ways to bring the test in:
1. **As a prior** on that channel's ROI (Meridian's approach; the demo does this).
2. **As an extra likelihood term**: the model's predicted lift for the test regions and weeks should match the measured lift (PyMC-Marketing's `add_lift_test_measurements`).
3. **As a model-selection objective**: among many candidate models, prefer those whose implied lift is close to the test (Robyn's calibration error, alongside fit error and a "decomposition distance" that penalises results far from the spend split).

A test measures ROI at the test's spend level and season. Use it with an honest standard error, and repeat tests over time.

#### 4.2.4 Geo-level hierarchical MMM
Use region × week data (for example 20–30 states or sales regions) instead of national weeks. Each region gets its own baseline and media coefficients, drawn from a national distribution (partial pooling):

$$\beta_{c,g} \sim \text{LogNormal}(\log \bar\beta_c,\ \tau_c), \qquad y_{g,t} = \mu_g + \ldots + \sum_c \beta_{c,g}\, h_c(a_{c,g,t}) + \varepsilon_{g,t}$$

Regional spend differs in level and timing (regional-language TV, state-level digital targeting, regional festivals such as Onam or Pongal), which gives far more independent variation than a single national series. Google's geo-level work and Meridian's default geo model show much tighter posteriors than national models with the same number of weeks. Scale each region's sales and spend (per capita or by population) so large states do not dominate.

#### 4.2.5 Response curves, ROI vs mROI, and budget optimisation
From each posterior draw, compute the yearly contribution of each channel at a grid of spend multipliers (0.25×…3×). Averaging over draws gives the response curve and its band. Then:
- **ROI** is the curve's height divided by spend at the current point.
- **mROI** is its slope at the current point.
- **Optimise** the plan with a constrained solver (SLSQP in the demo). Maximise the *posterior-mean* response rather than the response at the posterior mean, so that uncertain channels are not over-funded. Keep bounds tight (often ±30% per year per channel), because the curves are only trusted near the spend levels seen in the data.

A channel can have a high ROI and a low mROI (it is saturated: the average rupee pays back, the last one does not). Cutting it to zero because its mROI is low is wrong. Trim it until its mROI matches the others.

#### Why this stack won
It answers the finance question with aggregate data that every FMCG company already has, without user-level tracking (which privacy rules and the retail structure prevent anyway). Adstock and saturation make the model match how media works. Priors make the model stable with 150 rows. The ROI parameterisation turns experiments into priors. Posterior draws give every number an interval. The open-source tools (Meridian, Robyn, PyMC-Marketing) made a modelling style that used to belong to agencies something an in-house team can run and audit.

### 4.3 Where it's heading (2025–2026)
- **Open-source Bayesian MMM as the default.** Google's Meridian (generally available from early 2025, successor to LightweightMMM), Meta's Robyn and PyMC-Marketing are the common starting points. Teams spend more time on data, priors and calibration and less on custom code.
- **Always-on experimentation.** A rolling plan of geo tests, so that every major channel gets a fresh lift estimate every 6–12 months, and the MMM is recalibrated each quarter.
- **Reach and frequency, and creative quality**, as model inputs instead of spend alone.
- **Retail media and quick commerce.** Sponsored listings on e-commerce and quick-commerce apps and paid placement on eB2B ordering apps for kiranas are new channels with fast feedback. They sit between media and trade spend, and MMMs are being extended to cover them.
- **Faster refresh and scenario tools.** Monthly refits, planner interfaces for "what if we move ₹10 crore from TV to digital", and LLM assistants that explain the outputs. The estimation itself stays statistical.
- **Linking short and long term.** Models that connect media to brand-health metrics (awareness, consideration, penetration) and then to base sales, to capture the long-term effect a weekly MMM misses.

---

## 5. Worked example

Run `python3 marketing_mix_model.py`. The data is 156 weeks of national weekly sales for a synthetic "Brand A shampoo" in ₹ crore (all numbers illustrative). Sales = base (level, trend, Fourier seasonality, Diwali, three price increases) + four media channels + noise. TV runs in 4-on / 3-off bursts with heavy festive and summer weights. Digital is always-on but also follows TV bursts and the festive push. Print is a few festive insertions. In-store runs in quarterly drives that are unrelated to the TV calendar. True parameters: decay 0.60 / 0.25 / 0.30 / 0.10, half-saturation 1.8 / 2.0 / 1.0 / 2.5 ₹ crore per week, Hill shape 2 for TV and 1 for the others. The geo lift test result is the true digital ROI plus normal noise with s.e. 0.25. Actual output:

```
Part 1: 156 weeks of Brand A shampoo, national, ₹ crore (synthetic, illustrative)
  mean weekly sales ₹47.6 cr; media = 16% of sales; total media spend ₹925 cr
  spend correlation: TV-Digital 0.91, TV-Print 0.40, TV-In-store 0.02, Digital-In-store 0.06
  ROI = incremental sales ₹ / ₹ spent, over the 3 years
              spend ₹cr  true ROI  spend share  last-touch  OLS raw spend
    TV           451.04      1.31         1.27        0.00           0.59
    Digital      305.17      1.22         1.27        1.45          -0.24
    Print         52.20      0.39         1.27        0.00           0.28
    In-store     116.97      1.64         1.27        0.00           1.27

Part 2: structural MMM (adstock + Hill), 25 parameters
  geo lift test on digital: ROI 1.31 (s.e. 0.25)
  channel ROI (Bayesian columns: posterior median [90% interval])
              true  flat MLE refit range         weak prior  prior + lift test
    TV        1.31      1.01   0.56-4.90  1.33 [0.87, 2.21]  1.35 [0.85, 2.47]
    Digital   1.22      1.33   0.81-3.51  0.86 [0.38, 1.82]  1.27 [0.95, 1.69]
    Print     0.39      0.48   0.32-2.22  0.69 [0.27, 1.98]  0.85 [0.31, 2.19]
    In-store  1.64      1.90   1.06-5.24  2.20 [1.21, 4.42]  2.17 [1.14, 4.12]
  adstock decay (carry-over per week): true vs posterior mean, calibrated model
    TV 0.60 vs 0.52, Digital 0.25 vs 0.31, Print 0.30 vs 0.33, In-store 0.10 vs 0.19
  weak prior         total media effect ₹1222 cr (true 1178); max R-hat 1.013; acceptance 25%
  prior + lift test  total media effect ₹1334 cr (true 1178); max R-hat 1.026; acceptance 29%

Part 3: next-year response from the calibrated posterior (last year's flighting, scaled)
  ROI = sales per ₹ at current spend; mROI = extra sales per extra ₹ (next 10% of budget); est = posterior median
              spend ₹cr  ROI est  ROI true  mROI est   mROI 90%  mROI true
    TV           149.58     1.30      1.28      0.62  0.43-0.90       0.73
    Digital      101.56     1.28      1.22      0.43  0.21-0.75       0.59
    Print         18.20     0.90      0.39      0.39  0.12-0.80       0.26
    In-store      36.87     2.24      1.66      1.30  0.90-1.68       1.16
  response curves: yearly contribution ₹ cr, posterior mean (true), at a multiple of current spend
    channel             0.25x           0.5x             1x           1.5x             2x             3x
    TV                81 (45)      143 (108)      215 (191)      254 (234)      277 (258)      304 (283)
    Digital           67 (50)        97 (82)      131 (124)      150 (149)      163 (167)      178 (189)
    Print              10 (2)         14 (4)         19 (7)         22 (9)        24 (11)        27 (14)
    In-store          35 (20)        58 (36)        89 (61)       110 (81)       126 (97)      147 (122)

Part 4: reallocate next year's ₹306 cr (same total), each channel 0.3x-3x of last year
    plan                               TV  Digital    Print In-store  true media sales  vs current  extra margin
    current split                   149.6    101.6     18.2     36.9               383       +0.0%            +0
    last-touch: 30% to digital      104.7    163.0     12.7     25.8               354       -7.6%           -15
    MMM flat MLE                    134.8    100.2      5.5     65.8               394       +3.0%            +6
    Bayes MMM, weak prior           156.9     58.3      9.6     81.5               393       +2.7%            +5
    Bayes MMM + lift test           147.4     71.1     10.2     77.6               395       +3.2%            +6
    oracle (true curves)            148.6     78.0      5.5     74.1               397       +3.7%            +7
    flat-MLE plans from the 8 refits: true media sales 325 to 397 (-15.1% to +3.7%); digital budget 75 to 182 cr
    (channel columns: ₹ cr per year; 'true media sales' = incremental sales ₹ cr under the true curves; extra margin at 50% gross margin)

runtime 23.9 s
```

### How to read it
- **The baselines fail in three different ways.** Spend share gives every channel 1.27, so it overstates print by 3× and understates in-store, the best channel. Last-touch credits digital with 1.45 (above its true 1.22, because organic online buyers who clicked an ad are counted) and gives TV, print and in-store nothing. OLS on raw spend gives digital a **negative** ROI (−0.24): with 0.91 correlation and no carry-over, TV and digital fight over the same variation.
- **Flat-prior maximum likelihood looks fine once and fails on the second try.** The single fit is close to the truth for TV and digital. Refit on 8 resampled versions of the same sales series and TV ROI ranges from 0.56 to 4.90 and in-store from 1.06 to 5.24. One lucky fit is not a model you can defend in a budget meeting.
- **Weak priors make the fit stable but not right on the collinear pair.** Digital comes out at 0.86 against a true 1.22, with a wide interval (0.38–1.82). The data knows the TV + digital total, not the split.
- **The lift test fixes the split.** With digital's ROI prior centred on the test (1.31 ± 0.25), the posterior is 1.27 [0.95, 1.69], and the interval is half as wide. TV stays near its true value.
- **Print is prior-driven.** Its posterior (0.85) is close to its prior median (1.0), not to the truth (0.39): ₹52 crore over three years in a few festive weeks is too little variation to learn from. Report such channels as "not measured" and test them, rather than quoting the number.
- **The baseline vs media split is the weakest part.** Total media effect is overstated by 4% (weak prior) to 13% (calibrated), and in-store ROI is high (2.2 vs 1.64, though inside the interval). Small shifts in the intercept and trend move every channel's ROI together.
- **ROI vs mROI.** TV's ROI is 1.28 but its marginal ROI is 0.73. The average rupee pays back, the next one returns 73 paise of sales. In-store has the highest mROI (true 1.16, estimate 1.30). At a 50% gross margin, the profit break-even mROI is 2.0, and no channel reaches it at the margin. A profit-maximising plan would cut the total budget, while a fixed-budget plan (the usual brief) only shifts it.
- **Response curves are least reliable far from current spend.** At 0.25× spend the model overstates TV (81 vs 45), because it has never seen TV that low and the prior on the S-shape is softer than the truth. Keep optimiser bounds near the observed range.
- **Budget reallocation.** Moving 30% of non-digital budget to digital on last-touch evidence loses 7.6% of media-driven sales (about ₹15 crore of margin a year). The calibrated Bayesian plan gains 3.2% against the oracle's 3.7%, about 85% of the achievable gain, by moving money from print and digital to in-store. The flat-MLE plan happens to do well on this dataset, but the plans from its 8 refits range from −15.1% to +3.7%, with digital budgets from ₹75 to ₹182 crore. The gains look small in percent because the current split is not far from optimal, but they come at zero extra spend, every year.

---

## 6. Evaluation

### 6.1 Offline
There is no ground truth for channel ROI in real data, so offline checks are indirect:

| Check | How |
|---|---|
| Parameter recovery | simulate data with known parameters and the real spend patterns (as in the demo, or Google's AMSS simulator); the model should recover ROI within its intervals |
| Out-of-time fit | hold out the last 8–13 weeks; predict sales from actual spend; MAPE / WAPE against a no-media baseline model |
| Posterior predictive checks | simulated sales from the posterior should look like real sales (level, seasonality, residual autocorrelation) |
| Prior vs posterior | for each channel, how much did the data move the prior? A posterior that equals the prior means "not measured" |
| Stability | refit on rolling windows and on resampled data; ROI and the recommended split should not jump |
| Convergence | R-hat < 1.05 (ideally < 1.01), enough effective samples, no divergences (with NUTS) |
| Agreement with experiments | the model's implied lift for a past test's regions and weeks should fall inside the test's interval, *before* using that test for calibration |
| Sanity | ROI in a plausible range, decay matching channel type, contributions never negative, baseline share believable |

A good in-sample $R^2$ says little: many different media splits fit the same sales equally well.

### 6.2 In market
- **Geo lift tests** per channel: switch off (or double) spend in randomly chosen matched regions for 4–8 weeks. Measure with diff-in-diff or synthetic control (module [08](../08_decision_science_experiments/)).
- **Budget-shift tests**: apply the recommended split in a set of test regions and keep the old split in control regions for a quarter. This tests the decision, not just one coefficient.
- **Track the forecast**: the MMM implies a sales forecast for the new plan. Compare it with what happens, after controlling for price and distribution changes.
- **Brand-health tracking** for long-term effects that a weekly model misses.

### 6.3 Why offline and in-market disagree
- **Unobserved confounders.** Media is placed when the brand expects good sales. Anything that drove both and is not in the model (a competitor's stock-out, a distributor push) is credited to media.
- **Extrapolation.** The new plan moves a channel outside the spend range seen in the data, where the curve is set by the prior.
- **Tests measure something slightly different.** A 6-week digital test in 5 states measures short-run, local, test-season ROI. The MMM's ROI is a 3-year national average.
- **Long-term effects and competitive response** are missing from both, in different ways.
- **The market moves.** Media costs, platform algorithms and consumer habits change, so a two-year-old model describes a different world.

---

## 7. Production notes
- **Cadence.** Refit quarterly (monthly for fast-moving digital-heavy brands) on a rolling 2–3 year window. Re-run the optimiser for each budget cycle.
- **One model per brand or category**, with a geo-level hierarchy where regional data exists. Shared priors across sister brands (one portfolio, many shampoo or soap brands) help small brands.
- **Data pipeline.** Agree on media taxonomy and spend definitions with the agency (gross vs net of discounts, which week a TV spot belongs to). Most MMM errors are data errors.
- **Version priors and lift tests** like code, with a note of where each prior came from. Reviewers should be able to see which numbers came from data and which from beliefs.
- **Guardrails on recommendations.** Cap changes per cycle (±20–30% per channel), keep minimum spend for channels with strategic roles (launch support, rural reach), and require a test before a large shift.
- **Outputs people use.** Contribution waterfall (base, price, promo, each channel), ROI and mROI with intervals, response curves, and a scenario planner. Show intervals in every chart, or people will treat point estimates as facts.
- **Compute.** A national model with NUTS takes minutes. A geo model with 25 regions and 15 channels takes from tens of minutes to hours. Meridian runs on GPU via TensorFlow Probability. Robyn trades full Bayes for many fast ridge fits with evolutionary hyperparameter search (Nevergrad).

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Trusting last-touch / platform ROAS | counts buyers who would have bought anyway; offline channels get zero | MMM plus lift tests; treat platform ROAS as an upper bound |
| Splitting by spend share | equal ROI by construction, so it never recommends a change | estimate per-channel response curves |
| Using ROI to reallocate | a saturated channel with high ROI gets more money | equalise marginal ROI |
| No seasonality / festival controls | media placed before Diwali takes credit for Diwali demand | Fourier terms, festival flags with correct dates each year |
| Ignoring price, promo and distribution | the price cut or distribution gain is credited to media | include them as controls (modules 03, 04) |
| Flat priors with collinear channels | split between channels is arbitrary and unstable across refits | informative priors, geo-level data, experiments |
| Quoting prior-driven channels as results | the number is your assumption, not a finding | compare prior and posterior; test the channel |
| Optimising far outside observed spend | curve there comes from the functional form and the prior | bounds near historical range; test big moves first |
| Optimising the curve at the posterior mean | over-funds channels whose estimates are uncertain | maximise the posterior-mean response, report the plan's interval |
| Wrong adstock / saturation order or units | K and decay lose their meaning; optimiser sees wrong curves | adstock then saturation; use the same spend units for fitting and planning |
| Too short a window or too many channels | more parameters than the data can support | group small channels, use priors, use geo data |
| Ignoring long-term brand effects | MMM undervalues brand-building TV and overvalues short-term activation | brand-health tracking; long-horizon models; keep some spend protected |

---

## 9. Interview questions

**1. What is marketing mix modelling, and why do FMCG companies rely on it?**
A regression of sales on media spend and other drivers (price, promotion, distribution, seasonality), with carry-over and diminishing returns, that estimates each channel's incremental contribution. FMCG companies sell through distributors and kiranas, so they cannot track individuals from ad to purchase. MMM works on aggregate weekly data they already have and covers offline channels like TV and in-store.

**2. Explain adstock and saturation. Why both?**
Adstock models carry-over: part of this week's effect continues next week, $a_t = (1-\lambda)x_t + \lambda a_{t-1}$. Saturation models diminishing returns: the 10th crore buys less than the first, for example the Hill curve $a^S/(a^S + K^S)$. Without adstock you misattribute effects in time. Without saturation you cannot compute marginal returns and the optimiser puts everything in one channel.

**3. TV and digital are 0.9 correlated. What happens and what do you do?**
The data identifies their combined effect, not the split. OLS coefficients become unstable and can flip sign (the demo's digital came out at −0.24). Fixes: informative priors, geo-level data where the two vary independently, planned variation (dark weeks or regions), and lift tests that pin one channel so the other is identified.

**4. How do you use a lift test in an MMM?**
Convert the test result to ROI (incremental sales / spend in the test) with a standard error. Put it in as a prior on that channel's ROI (Meridian), as a likelihood term matching predicted and measured lift (PyMC-Marketing), or as a model-selection criterion (Robyn). Check first that the uncalibrated model's implied lift is not wildly different, since a big gap suggests a misspecified model.

**5. ROI vs marginal ROI?**
ROI is the average return over all spend: total contribution / total spend. mROI is the return on the next rupee: the slope of the response curve at the current spend. A saturated channel can have ROI 1.3 and mROI 0.6. Reallocation follows mROI: move money from low-mROI to high-mROI channels until they are equal.

**6. How would you split ₹100 crore of media spend?**
Fit the MMM with priors and any lift tests. Build response curves from posterior draws. Maximise expected incremental sales (or margin) subject to the total, minimum spends and change caps per channel, using a constrained solver. Report the uplift with an interval, check the plan stays within the spend range the model has seen, and propose a geo test for the largest shift.

**7. Why Bayesian?**
Few rows (100–150 weeks), many parameters, collinear inputs. Priors bring in benchmarks and experiments and keep estimates sensible, and the posterior gives honest intervals for ROI, mROI and the plan. The ROI parameterisation makes priors easy for the business to understand and challenge.

**8. Your MMM says print has ROI 0.85. Do you believe it?**
Compare with its prior. If the prior median was 1.0 and print had little spend variation, the posterior is mostly the prior and the data has not measured print (in the demo the truth is 0.39). Say it is not measured, and test it, for example by going dark in some regions.

**9. How do you validate an MMM without ground truth?**
Parameter recovery on simulated data with real spend patterns, out-of-time prediction, posterior predictive checks, stability across refits and windows, prior-vs-posterior comparisons, agreement with past lift tests not used in fitting, and finally an in-market budget-shift test of the recommendation.

**10. What is a geo-level hierarchical MMM and why use it?**
Model region × week instead of national weeks. Each region has its own baseline and media effects drawn from a shared national distribution (partial pooling). Regional spend varies in level and timing, giving far more independent variation, so effects are identified better, and small regions borrow strength from the national average. Meridian supports this by default.

**11. Media drives 16% of sales and ROI is 1.3. Is the budget too big or too small?**
Compare marginal, not average, returns with the margin. With 50% gross margin the profit break-even mROI is 2.0. If each channel's mROI is below 2, the last crore loses money in short-term profit terms, so the total is above the short-term profit optimum. The answer can still be "keep it" if long-term brand effects or market-share goals justify it, but that should be a stated choice.

**12. Compare Meridian, Robyn and PyMC-Marketing.**
All three use adstock and saturation. Meridian (Google) is fully Bayesian, built on TensorFlow Probability, with ROI priors, geo-level hierarchy and reach-and-frequency inputs. Robyn (Meta) fits many ridge regressions with Nevergrad hyperparameter search and picks models on a Pareto front of fit error, decomposition distance and calibration error. PyMC-Marketing is a flexible Bayesian library in PyMC with lift-test likelihoods, time-varying effects and budget optimisation. The choice depends on the team's stack and how much flexibility versus convention it wants.

---

## 10. References
- Broadbent, S. "One Way TV Advertisements Work." *Journal of the Market Research Society*, 1979 (the adstock idea).
- Jin, Y., Wang, Y., Sun, Y., Chan, D. and Koehler, J. "Bayesian Methods for Media Mix Modeling with Carryover and Shape Effects." Google Inc., 2017.
- Sun, Y., Wang, Y., Jin, Y., Chan, D. and Koehler, J. "Geo-level Bayesian Hierarchical Media Mix Modeling." Google Inc., 2017.
- Chan, D. and Perry, M. "Challenges and Opportunities in Media Mix Modeling." Google Inc., 2017.
- Zhang, S. and Vaver, J. "Introduction to the Aggregate Marketing System Simulator." Google Inc., 2017.
- Vaver, J. and Koehler, J. "Measuring Ad Effectiveness Using Geo Experiments." Google Inc., 2011.
- Kerman, J., Wang, P. and Vaver, J. "Estimating Ad Effectiveness using Geo Experiments in a Time-Based Regression Framework." Google Inc., 2017.
- Hanssens, D. M., Parsons, L. J. and Schultz, R. L. *Market Response Models: Econometric and Time Series Analysis.* 2nd ed., Springer, 2001.
- Binet, L. and Field, P. *The Long and the Short of It: Balancing Short and Long-Term Marketing Strategies.* IPA, 2013.
- Gelman, A., Carlin, J., Stern, H., Dunson, D., Vehtari, A. and Rubin, D. *Bayesian Data Analysis.* 3rd ed., CRC Press, 2013.
- Haario, H., Saksman, E. and Tamminen, J. "An Adaptive Metropolis Algorithm." *Bernoulli*, 2001.
- Hoffman, M. D. and Gelman, A. "The No-U-Turn Sampler." *JMLR*, 2014.
- Google Meridian: https://github.com/google/meridian
- Google LightweightMMM (predecessor of Meridian): https://github.com/google/lightweight_mmm
- Meta Robyn: https://github.com/facebookexperimental/Robyn
- Meta GeoLift: https://github.com/facebookincubator/GeoLift
- PyMC-Marketing: https://github.com/pymc-labs/pymc-marketing
