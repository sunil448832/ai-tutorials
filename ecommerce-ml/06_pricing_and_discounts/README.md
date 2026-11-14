# 06 · Pricing, Discounts and Price Elasticity

Price is the lever that moves orders, GMV and margin fastest, and also the one where the naive analysis is most likely to give the wrong sign. The pricing engine raises prices when demand is high and cuts them when stock piles up, so in historical data high prices sit next to high sales. This tutorial covers the modelling side as teams run it today: **causal ML for elasticity (double/debiased ML with cross-fitting), heterogeneous elasticity by segment, margin-optimal pricing under constraints, budget-constrained discount allocation, and contextual bandits for discount and coupon testing.** Naive log-log regression appears only as the biased baseline.

Related notes: experiment design and the z-test are in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/), and the tree-boosting maths behind the nuisance models in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/). Per-customer uplift targeting (T/X/DR-learners, Qini) is in [../10_customer_analytics/](../10_customer_analytics/). Demand forecasts conditional on a planned price are in [../05_demand_forecasting/](../05_demand_forecasting/).

Files:
- [pricing_dml_bandit.py](pricing_dml_bandit.py): synthetic tier × category × day sales with a demand-chasing pricing engine. It compares naive and linear-control OLS with **DML (cross-fitted from-scratch histogram GBDTs)** and a **tier-interacted DML final stage**, turns the elasticities into per-tier prices and a **Lagrangian discount-budget allocation**, and runs a **linear Thompson-sampling coupon bandit** against non-contextual Thompson and uniform A/B. NumPy only, about 10 s on an idle laptop.

---

## 1. The business problem

### Where it shows up
- **Price tags and price recommendations.** On a marketplace most prices are set by sellers. The platform recommends prices ("lower to ₹349 to win the buy box / get a badge"), runs pricing for its own private labels, and sets platform-funded discounts.
- **Sale events.** Which SKUs get a Big Billion Days or mega-sale discount, how deep, and who funds it (platform, brand or seller).
- **Coupons and offers.** "Extra ₹50 off on first order", bank offers, free delivery thresholds, app-only deals. These are personalised more than the list price.
- **Markdown.** Clearing ageing or seasonal stock (winter wear in March) before it must be liquidated.

### Why it matters in India
- **Price-sensitive buyers, low price points.** At ₹199–₹499, a ₹20 change is 5–10% of the price, and Tier-2/3 buyers respond more to it. Charm prices (₹199, ₹299, ₹499) matter.
- **Discount burn.** Customer acquisition has relied heavily on discounts and coupons. Discount spend as a share of GMV is watched closely, and the question "which discounts were incremental?" is a causal one.
- **Reseller and social commerce.** Resellers add their own margin on top of the platform price, so the end-customer price and elasticity differ from the platform's view.
- **Sale-driven waiting.** Buyers who expect a festive sale delay purchases, so a discount partly moves demand in time instead of creating it.

### The money metric
| Goal | Metric |
|---|---|
| Profitability | contribution margin = (price − cost − logistics − discount) × units, net of returns and RTO |
| Growth | orders, GMV, new buyers |
| Efficiency | incremental orders (or margin) per rupee of discount spend |
| Guardrails | repeat rate, return rate, price-perception complaints, seller pricing health, regulatory and fairness constraints |

A pricing model is good when it moves the margin–growth frontier outward, not when it fits sales well.

---

## 2. Problem formulation

**The causal quantity.** The **price elasticity** of demand is $\theta = \dfrac{\partial \log q}{\partial \log p}$: a 1% price increase changes quantity by $\theta$%. It is an effect of an intervention, not a correlation. You want $\theta$ overall, and per segment $\theta(x)$ (city tier, category, price band, customer type), because the optimal price and discount depend on it.

**Then a decision.** With $\theta(x)$ in hand, you solve an optimisation (price per segment, discount per segment under a budget). When you are unsure of $\theta$, you **learn while earning** with a bandit.

**Unit.** Usually SKU (or SKU × region) × day for list price and sale discounts. User × session for coupons.

**Traps in the label and the data.**
- **Endogeneity (confounding).** Prices are set in response to expected demand (festive days, traffic spikes, competitor moves, stock levels). The observational correlation between price and sales mixes the price effect with these demand shocks. This is the main trap. The demo's naive estimate has the **wrong sign**.
- **Selection in discounts.** Discounts go to slow-moving or overstocked items, so discounted items look as if discounts do not work.
- **Inter-temporal substitution.** A discount today steals from next week. The short-run elasticity overstates the long-run one.
- **Cannibalisation.** A discount on one SKU takes sales from similar SKUs. The category-level effect is smaller than the SKU-level one.
- **Stock-outs** cap observed demand at high-discount moments (censoring again, as in [../05_demand_forecasting/](../05_demand_forecasting/)).
- **Reference prices.** Customers compare with the struck-through MRP, the last price they saw and competitors. A price change has a different effect from a price level.
- **Net vs gross.** Deep discounts can raise RTO and returns (impulse COD orders, see [../07_fraud_and_rto/](../07_fraud_and_rto/)). Measure the effect on delivered-and-kept units.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `price_history` | sku_id, region, ts, list_price, selling_price, discount, who_funded, reason_code (rule, seller, test) |
| `orders` | order_id, user_id, sku_id, price_paid, coupon_id, payment_mode, delivered / returned |
| `impressions_sessions` | user_id, sku_id, ts, position, shown_price (for conversion rate per view) |
| `price_tests` | test_id, sku_id / user bucket, assigned arm, start/end (the exogenous variation) |
| `competitor_prices` | sku match, competitor, price, ts |
| `inventory` | sku_id, warehouse, on_hand, days of cover |
| `calendar` | events, festivals, salary days |

### Feature families (the confounders $X$ and effect modifiers)
| Family | Examples | Role |
|---|---|---|
| Demand shocks | festive / sale flag, traffic and search volume, days to event, weather | confounders (drive both price and demand) |
| Competition | competitor price gap, buy-box status | confounder |
| Supply | stock cover, ageing, seller rating | confounder |
| Product | category, brand, price band, MRP, rating, review count | confounder and effect modifier |
| Customer / geo | city tier, pincode cluster, new vs repeat, past coupon usage | effect modifier ($\theta(x)$) |
| Price history | last price, days since last change, MRP discount depth | reference-price effects |

**Exogenous variation is a data asset.** Log the reason for every price change. Changes from randomized price or discount tests, or from seller-led changes unrelated to demand, are what identify $\theta$. If every price change came from a demand-chasing rule, no estimator can separate the two.

---

## 4. Models

### 4.1 Baseline
**Naive log-log regression** $\log q = a + \theta \log p + \varepsilon$ on historical data, optionally with category fixed effects. Under constant elasticity, $\theta$ is the slope. It is biased whenever price responds to demand shocks in $\varepsilon$: $\operatorname{plim}\hat\theta = \theta + \dfrac{\operatorname{Cov}(\log p, \varepsilon)}{\operatorname{Var}(\log p)}$, and with demand-chasing prices the covariance is positive, which pushes $\hat\theta$ toward zero or past it. Adding linear controls helps only if the confounding is linear in them.

### 4.2 Current industry approach

#### 4.2.1 Double / debiased machine learning (DML)
The **partially linear model** (Chernozhukov et al., 2018):

$$Y = \theta D + g(X) + \varepsilon, \qquad D = m(X) + \nu, \qquad E[\varepsilon \mid X, D] = 0,\ E[\nu \mid X] = 0$$

with $Y = \log q$, $D = \log p$, and $g, m$ arbitrary nonlinear functions of the confounders. Let $\ell(X) = E[Y \mid X] = \theta m(X) + g(X)$. Then

$$Y - \ell(X) = \theta\,\big(D - m(X)\big) + \varepsilon$$

so $\theta$ is the slope of **outcome residuals on treatment residuals** (the Frisch–Waugh–Lovell idea, with ML in place of linear projections):

$$\hat\theta = \frac{\sum_i \tilde Y_i \tilde D_i}{\sum_i \tilde D_i^2}, \qquad \tilde Y_i = Y_i - \hat\ell(X_i),\quad \tilde D_i = D_i - \hat m(X_i)$$

Two ingredients make this valid with flexible ML nuisances:
1. **Neyman orthogonality.** The score $\psi = (\tilde Y - \theta \tilde D)\tilde D$ has zero derivative with respect to the nuisances at the truth. Errors in $\hat\ell$ and $\hat m$ enter the bias only as a **product** of their errors, so each can converge as slowly as $n^{-1/4}$ and $\hat\theta$ is still $\sqrt n$-consistent and asymptotically normal.
2. **Cross-fitting.** Split the data into K folds. Fit $\hat\ell, \hat m$ on K−1 folds and residualise the held-out fold, so no row is residualised by a model that memorised it. Without this, overfitted nuisances soak up the treatment signal.

Standard error from the score: $\widehat{\operatorname{Var}}(\hat\theta) = \dfrac{\frac1n\sum \psi_i^2}{\big(\frac1n\sum \tilde D_i^2\big)^2 \, n}$.

```
assign each row to one of K folds
for each fold k:
    fit l_hat on other folds: Y ~ X      (GBDT, any regressor)
    fit m_hat on other folds: D ~ X
    residualise fold k: Ytil = Y - l_hat(X), Dtil = D - m_hat(X)
theta = sum(Ytil * Dtil) / sum(Dtil^2);  se from the orthogonal score
```

Cost: 2K nuisance fits plus one regression. **Assumption:** all confounders are in $X$ (unconfoundedness). If an important demand signal is missing, use the randomized price tests as an **instrument** (DML for the partially linear IV model), or estimate directly from the test.

#### 4.2.2 Heterogeneous elasticity
Replace $\theta$ with $\theta(X)$. The **R-learner** (Nie & Wager, 2021) minimises

$$\hat\theta(\cdot) = \arg\min_{\theta}\ \sum_i \Big(\tilde Y_i - \theta(X_i)\,\tilde D_i\Big)^2 + \Lambda(\theta)$$

over any model class. With $\theta(X) = \beta^\top \phi(X)$ (for example tier dummies, as in the demo) it is least squares of $\tilde Y$ on $\tilde D \cdot \phi(X)$. This is the "linear DML" final stage in EconML. With a forest final stage you get **causal forests** / generalized random forests (Athey, Tibshirani and Wager, 2019), which find the segments themselves and give confidence intervals. Keep segments coarse enough that each has real price variation. Otherwise the estimates are noise.

#### 4.2.3 From elasticity to price
With constant elasticity $q = A p^{\theta}$ and unit cost $c$, profit $\pi(p) = (p - c)A p^{\theta}$ gives $\pi'(p) = 0 \Rightarrow$

$$p^\* = \frac{c\,\theta}{1 + \theta} \quad (\theta < -1), \qquad \text{equivalently the Lerner rule } \frac{p^\* - c}{p^\*} = -\frac{1}{\theta}.$$

If $\lvert\theta\rvert \le 1$, profit keeps rising with price, so a biased near-zero estimate always says "raise the price". Real systems use a demand model that is not constant-elasticity (a GBDT demand model as a function of price, or a piecewise elasticity), optimise over a grid of **allowed price points** (charm prices, ≤ MRP, minimum margin, max change per day, competitive bounds), and solve across SKUs jointly when there are cross-effects (an LP or MIP).

#### 4.2.4 Budget-constrained discount allocation
You have segments $s$ (tier × category, or users) and discount levels $d_j$. Each choice gives incremental orders $\Delta q_{sj}$ and spend $c_{sj} = d_j\, p_s\, q_{sj}$ (spend includes the discount on orders that would have happened anyway). Choose one level per segment:

$$\max_{x}\ \sum_{s,j} \Delta q_{sj}\,x_{sj} \quad \text{s.t.}\ \sum_{s,j} c_{sj}\,x_{sj} \le B,\ \sum_j x_{sj} = 1,\ x_{sj} \in \{0,1\}$$

This is a multiple-choice knapsack. The **Lagrangian relaxation** decouples it: for a shadow price $\lambda$, each segment picks $\arg\max_j\ \Delta q_{sj} - \lambda c_{sj}$, and you bisect on $\lambda$ until spend meets the budget. $\lambda$ is the marginal value of a rupee of budget. At user level the same rule, applied to uplift predictions, is how coupon allocation is done at scale (one $\lambda$ per budget, recomputed daily). The objective can be orders, GMV or margin. Pick it deliberately, because "orders per rupee" favours cheap items.

#### 4.2.5 Contextual bandits for discount and coupon tests
A fixed A/B test spends equal traffic on bad arms for the whole test. A bandit shifts traffic to the better arms as evidence accumulates. A **contextual** bandit learns which arm is best for which visitor.

**Linear Thompson sampling** (Agrawal and Goyal, 2013), one model per arm $k$ with context $x$:

$$A_k = \lambda I + \sum_{t: a_t = k} x_t x_t^\top, \quad b_k = \sum_{t: a_t = k} x_t r_t, \quad \tilde\beta_k \sim \mathcal N\big(A_k^{-1}b_k,\ v^2 A_k^{-1}\big)$$

$$a_t = \arg\max_k\ \text{margin}_k \cdot x_t^\top \tilde\beta_k$$

where $r$ is conversion and margin$_k$ the unit margin at discount $k$. Alternatives: LinUCB (Li et al., 2010), logistic Thompson sampling with a Laplace posterior for binary rewards, and neural or GBDT bandits with bootstrapped ensembles. Production details:
- **Batched updates** (the demo updates every 500 visitors). Posteriors refresh every few minutes, not per click.
- **Log the propensity** of every action, so that later you can evaluate new policies offline with IPS or doubly robust estimators (Dudík et al., 2011).
- **Delayed and composite rewards.** Conversion arrives in minutes, returns in weeks. Use a short-term reward with a correction model, or optimise a long-term proxy.
- **Guardrails.** Hard caps on discount depth and spend, minimum exploration, and an eligibility layer (who may be offered what).

#### Why this stack won
DML lets you use the flexible models you already have (GBDTs) for the confounding part while keeping a valid causal estimate with a standard error for the part you care about. Heterogeneous final stages give per-segment elasticities. The optimisation layer turns them into decisions under business constraints. Bandits replace long fixed A/B tests for discount levels, cutting the cost of experimentation.

### 4.3 Where it's heading (2025–2026)
- **Personalised offers, not personalised list prices.** Regulators and customers are sensitive to different people seeing different prices for the same item. Most personalisation goes through coupons, bank offers and loyalty benefits, with fairness reviews. Expect more explicit constraints in the optimisation.
- **RL for dynamic pricing and markdown**, over a learned demand simulator, with offline policy evaluation before any live traffic.
- **LLMs in the pipeline.** Product matching for competitor price monitoring, extracting promo terms, and generating offer copy. The elasticity and allocation maths stays causal and numeric.
- **Causal-ML platforms.** DML, meta-learners and bandit services offered as shared internal tools (EconML / DoubleML-style), with standard experiment logging so every price change is usable for estimation.

---

## 5. Worked example

Run `python3 pricing_dml_bandit.py`. The data has 20,000 tier × category × day rows. The pricing engine sets the price from festive days, traffic (nonlinearly), the squared competitor gap, low stock and city tier, plus an exogenous part (seller-led changes and small price tests). Demand depends on the same variables, nonlinearly, plus price with a true elasticity of −1.2 (metro), −1.8 (tier-2) and −2.6 (tier-3). Actual output:

```
Part 1: 20000 tier x category x day rows; true elasticity metro -1.2, tier-2 -1.8, tier-3 -2.6; traffic-weighted mean -1.76
  estimator                            elasticity    s.e.
  naive log-log OLS (+ category FE)         0.526   0.023
  OLS + linear controls                    -0.334   0.016
  DML, cross-fitted GBDT                   -1.698   0.017
  share of log-price variance explained by X (nuisance R^2): 0.93 -> DML learns only from the remaining 7%
  DML with tier-interacted final stage (heterogeneous elasticity):
    metro    true -1.20   DML -1.146 (se 0.019)   naive per-tier OLS +1.078
    tier-2   true -1.80   DML -1.757 (se 0.021)   naive per-tier OLS +0.488
    tier-3   true -2.60   DML -2.508 (se 0.025)   naive per-tier OLS -0.327

Part 2a: margin-optimal price per tier (unit cost Rs 260, allowed Rs 299-799)
  elasticity used        metro    tier-2    tier-3   profit vs oracle
  naive pooled e           799       799       799             89.8%
  DML pooled e             632       632       632             91.5%
  DML per-tier e           799       603       432            100.0%
  true e (oracle)          799       585       422            100.0%

Part 2b: discount budget Rs 4.0M/day across 12 tier x category segments
  plan                       planned spend  true spend  true extra orders  orders per Rs 1k
  flat 5% everywhere                 3.66M       3.67M               8619              2.35
  Lagrangian allocation              3.86M       3.96M              21652              5.47
  Lagrangian discount by segment (rows = tier, cols = category Rs 299/499/799/1299):
    metro       30%     0%     0%     0%
    tier-2      30%     0%     0%     0%
    tier-3      30%    20%     0%     0%
  shadow price lambda = 3.63 extra orders per Rs 1k at the margin (the last rupee buys less than the average rupee)

Part 3: coupon bandit, arms = discount 0%, 5%, 10%, 15%, 20% on Rs 499 (cost Rs 260)
  best arm differs by visitor: share of visitors whose optimal discount is 0%: 34%, 5%: 4%, 10%: 5%, 15%: 6%, 20%: 51%
  expected margin/visitor: best single discount Rs 17.73 (20%), per-visitor oracle Rs 19.06 -> a perfect non-contextual policy still has regret 1.33/visitor
  40000 visitors per run, update every 500, 10 runs; regret vs per-visitor oracle
  policy                   regret/visitor (Rs)  mean discount given, last 2.5k visitors, by tier
  uniform random                         2.373  metro 10.0%, tier-2 10.0%, tier-3 9.9%
  Thompson, no context                   1.932  metro 15.9%, tier-2 15.9%, tier-3 15.9%
  linear Thompson (LinTS)                0.690  metro 7.9%, tier-2 11.1%, tier-3 16.6%
```

### How to read it
- **Naive log-log has the wrong sign** (+0.53: "raising the price raises sales"). Per tier it is even worse. Linear controls remove part of the bias but not all (−0.33), because the pricing rule and the demand shocks are nonlinear in the controls (the squared competitor gap, a saturating traffic effect, a stock threshold).
- **DML recovers −1.70** against a true mean of −1.76, and the tier-interacted final stage recovers −1.15 / −1.76 / −2.51 against −1.2 / −1.8 / −2.6. The remaining 2–5% shrinkage toward zero comes from nuisance error: GBDT errors in $\hat m$ act like measurement error in $\tilde D$.
- **The identifying variation is small.** X explains 93% of the log-price variance (most of it category price levels), so DML learns from the remaining 7%. In an earlier version of the demo the exogenous price noise had a standard deviation of 0.07 (and the GBDT nuisances used 32 bins). DML then gave about −0.9, because the nuisance error was about as large as the real price variation. **If your pricing is fully rule-based, no estimator can save you. Run price tests.**
- **Pricing.** With the biased estimate ($\lvert\theta\rvert < 1$), the Lerner rule says "raise the price to the cap" everywhere and you lose about 10% of profit. A correct pooled estimate is a single price that is too high for tier-3 and too low for metro (91.5%). Per-tier DML elasticities reach the oracle profit. The metro price hits the ₹799 cap in both cases, because −1.2 implies a very high optimum.
- **Discount budget.** For a similar spend (3.96M vs 3.67M), the Lagrangian allocation buys **2.5× the incremental orders** of a flat 5% discount. It concentrates the discount where elasticity is high and prices are low, because the objective is orders per rupee. With a margin objective the allocation would change. "True spend" is a little above "planned" because the plan used estimated, slightly attenuated elasticities.
- **Bandit.** A perfect non-contextual policy (always 20%) still loses ₹1.33 per visitor against the per-visitor oracle, because 34% of visitors are best served with no discount. Uniform A/B loses ₹2.37. Non-contextual Thompson is still converging after 40k visitors (₹1.93). LinTS learns that metro and less coupon-sensitive visitors should get less and tier-3 visitors more, and cuts regret to ₹0.69 per visitor, below the best fixed discount.

---

## 6. Evaluation

### 6.1 Offline
Causal estimates have no ground truth in real data, so offline checks are indirect:

| Check | How |
|---|---|
| Recover a known effect | semi-synthetic data: real $X$, simulated price effect, as in the demo |
| Agreement with experiments | compare the DML estimate on observational data with the estimate from a randomized price test on the same SKUs |
| Placebo / refutation | a fake treatment (a future price, a shuffled price) should give ≈ 0; a random extra confounder should not move $\hat\theta$ |
| Overlap | the residual $\tilde D$ should have real spread in every segment; segments with almost no residual price variation are not identified |
| Nuisance quality | out-of-fold $R^2$ for $\hat\ell$ and $\hat m$; poor nuisances bias $\hat\theta$ toward 0 |
| Heterogeneity calibration | sort segments by predicted $\theta(x)$, check the experimental elasticity per decile; Qini / AUUC for uplift (see [../10_customer_analytics/](../10_customer_analytics/)) |
| Off-policy evaluation of a bandit or allocation policy | IPS $\hat V = \frac1n \sum \frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)} r_i$, or doubly robust, on logged data with propensities $\mu$ |

### 6.2 Online
- **A/B tests** on price or discount with randomization at the right unit: user for coupons; SKU, region or time (**switchback**) for list prices, since everyone sees the same price. Sample size and the z-test are in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).
- **Metrics:** contribution margin per visitor, orders, GMV, incremental orders per discount rupee.
- **Guardrails:** return and RTO rate, repeat purchase in 30 days, customer complaints about price, seller-side metrics (sellers losing the buy box), competitor reaction.
- **Long-term holdouts:** keep a small group with no personalised offers for months, to measure habituation ("I only buy with a coupon").

### 6.3 Why offline and online disagree
- Elasticity measured on short tests overstates the long-run effect (pull-forward, stockpiling).
- Competitors react to price moves. A test on a small slice does not trigger that, but a full rollout does.
- Interference: a discount on one SKU cannibalises similar SKUs, and user-level tests share inventory.
- Customers learn: frequent discounts lower reference prices and train people to wait.

---

## 7. Serving and production notes
- **Cadence.** Elasticities are re-estimated weekly or monthly, per category × segment. Price recommendations run daily, or hourly during sales. Coupon bandits update every few minutes.
- **Latency.** Coupon decisions happen at session or checkout time (tens of milliseconds): precompute per-segment posteriors or scores and do the Thompson draw online.
- **Cold start.** New SKUs inherit the category × price-band elasticity (hierarchical shrinkage) until they have their own variation. New bandit arms start with a prior from similar arms.
- **Logging.** Log the reason code and propensity for every price change and offer. It is what makes future estimation and off-policy evaluation possible.
- **Monitoring.** Discount spend against budget in real time, margin per order, elasticity drift by segment, the bandit's arm shares and posterior widths, and alerts on prices outside the allowed bounds.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Regressing sales on price in observational data | prices chase demand, so the estimate is biased, even the wrong sign | DML with good confounders, or randomized price tests / IV |
| No exogenous price variation | nothing identifies $\theta$; DML gives noise or attenuated estimates | run price and discount tests; log reason codes |
| In-sample nuisance predictions | overfit nuisances absorb the treatment effect | cross-fitting |
| Controls that are affected by price (conversion rate, sales rank) | "bad controls" block part of the effect | use only pre-treatment confounders |
| Too-fine segments for $\theta(x)$ | per-segment estimates are noise | coarse segments, shrinkage, causal forests with honest splitting |
| Constant elasticity with $\lvert\theta\rvert<1$ | Lerner rule says "price to infinity" | price bounds, a non-constant-elasticity demand model |
| Ignoring cannibalisation and pull-forward | discount ROI overstated | measure at category level and over a longer window |
| Discount spend counted only on incremental orders | budget overruns | spend includes the discount on orders that would happen anyway |
| Bandit without logged propensities | cannot evaluate other policies offline | log $\mu(a\mid x)$ for every action |
| Bandit optimising conversion only | gives the deepest discount | reward = margin (or long-term value), spend caps |
| Personalising list prices by user | fairness and regulatory risk, trust damage | personalise coupons/offers with policy review |
| Gross orders as the outcome | deep discounts lift orders that are later returned or refused | delivered-and-kept units, net margin |

---

## 9. Interview questions

**1. You regress log sales on log price and get a positive elasticity. What happened?**
Endogeneity. Prices are raised when demand is expected to be high (festive days, traffic peaks), so price and the demand shock are positively correlated. The OLS slope is $\theta + \operatorname{Cov}(\log p, \varepsilon)/\operatorname{Var}(\log p)$. Fix it with randomized price tests, an instrument, or DML with the confounders that drove the pricing decisions.

**2. Explain double machine learning in two minutes.**
Model $Y = \theta D + g(X) + \varepsilon$. Predict $Y$ from $X$ and $D$ from $X$ with any ML model, out of fold. Regress the $Y$ residuals on the $D$ residuals, and the slope is $\theta$. The orthogonal score makes the estimate insensitive to first-order nuisance errors, and cross-fitting removes overfitting bias, so you get a $\sqrt n$ estimate with a valid standard error even with GBDT nuisances.

**3. Why cross-fitting?**
If the nuisance models predict the rows they were trained on, they partly fit the noise, including the part correlated with the treatment, and the residuals shrink toward zero. Fitting on other folds keeps the residuals honest. Swapping folds then uses all the data.

**4. When does DML fail?**
When there are unobserved confounders (the assumption is unconfoundedness given $X$), when there is no residual price variation (overlap fails), when $X$ includes variables caused by price (bad controls), and when nuisance models are poor. Randomized tests or an instrument handle the first two.

**5. How do you get elasticity by city tier or category?**
Use a heterogeneous final stage: regress $\tilde Y$ on $\tilde D \times$ segment dummies (the R-learner with a linear model), or fit a causal forest. Check that each segment has enough residual price variation and validate the ranking against experiments.

**6. Derive the profit-maximising price under constant elasticity.**
$\pi = (p - c)Ap^\theta$. Setting $d\pi/dp = 0$ gives $p(1+\theta) = c\theta$, so $p^\* = c\theta/(1+\theta)$, or the markup $(p-c)/p = -1/\theta$. It needs $\theta < -1$. With $\theta = -2$ and cost ₹200, $p^\* = ₹400$.

**7. You have ₹1 crore of discount budget for a sale. How do you allocate it?**
Estimate incremental orders (or margin) per segment and discount level, counting the spend on orders that would happen anyway. Solve the knapsack with a Lagrangian: each segment picks the level maximising incremental value − λ × spend, and you tune λ to hit the budget. Hold out a random control to measure realised incrementality, and add guardrails (max depth, seller-funding rules).

**8. A/B test vs bandit for choosing a discount level?**
A/B gives a clean, unbiased estimate with a fixed sample size and is better when you need the measurement (for finance, or for a launch decision). A bandit lowers the cost of exploring when you mostly care about earning while learning, with many arms or frequent re-tests. Contextual bandits also personalise. Bandits make inference harder (adaptive sampling), so log propensities.

**9. How does linear Thompson sampling work?**
Keep a Bayesian linear regression per arm (precision $A_k$, vector $b_k$). For each visitor, sample coefficients from each arm's posterior, compute expected reward (margin × predicted conversion) and pick the best. Uncertain arms sometimes get high samples and are explored. Confident bad arms stop being chosen.

**10. How would you evaluate a new coupon policy without running it?**
Off-policy evaluation on logged data with known propensities: IPS weights each logged reward by $\pi(a\mid x)/\mu(a\mid x)$. Doubly robust adds a reward model to lower variance. It needs overlap: the new policy can only be evaluated on actions the old one sometimes took.

**11. A discount campaign showed +20% orders. Was it worth it?**
Check incrementality against a randomized holdout, not against last week. Subtract pull-forward (orders that would have come next week), cannibalisation of similar SKUs, and returns/RTO. Compare the incremental margin with total discount spend, including discounts given to people who would have bought anyway.

**12. Is personalised pricing a good idea?**
It can raise margin, but it carries regulatory, fairness and trust risk (two people seeing different prices for the same item). The common practice is a uniform list price with personalised offers and coupons, under explicit policy constraints and audits.

---

## 10. References
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. and Robins, J. "Double/debiased machine learning for treatment and structural parameters." *The Econometrics Journal*, 2018.
- Nie, X. and Wager, S. "Quasi-oracle estimation of heterogeneous treatment effects." *Biometrika*, 2021.
- Athey, S., Tibshirani, J. and Wager, S. "Generalized random forests." *Annals of Statistics*, 2019.
- Wager, S. and Athey, S. "Estimation and inference of heterogeneous treatment effects using random forests." *JASA*, 2018.
- Künzel, S., Sekhon, J., Bickel, P. and Yu, B. "Metalearners for estimating heterogeneous treatment effects using machine learning." *PNAS*, 2019.
- Bach, P., Chernozhukov, V., Kurz, M. S. and Spindler, M. "DoubleML: An Object-Oriented Implementation of Double Machine Learning in Python." *JMLR*, 2022.
- EconML (Microsoft Research / PyWhy): https://github.com/py-why/EconML
- Agrawal, S. and Goyal, N. "Thompson Sampling for Contextual Bandits with Linear Payoffs." ICML 2013.
- Li, L., Chu, W., Langford, J. and Schapire, R. "A Contextual-Bandit Approach to Personalized News Article Recommendation" (LinUCB). WWW 2010.
- Chapelle, O. and Li, L. "An Empirical Evaluation of Thompson Sampling." NeurIPS 2011.
- Russo, D., Van Roy, B., Kazerouni, A., Osband, I. and Wen, Z. "A Tutorial on Thompson Sampling." *Foundations and Trends in Machine Learning*, 2018.
- Dudík, M., Langford, J. and Li, L. "Doubly Robust Policy Evaluation and Learning." ICML 2011.
- Ferreira, K. J., Lee, B. H. A. and Simchi-Levi, D. "Analytics for an Online Retailer: Demand Forecasting and Price Optimization." *Manufacturing & Service Operations Management*, 2016.
- Besbes, O. and Zeevi, A. "Dynamic Pricing Without Knowing the Demand Function: Risk Bounds and Near-Optimal Algorithms." *Operations Research*, 2009.
- Angrist, J. D. and Pischke, J.-S. *Mostly Harmless Econometrics.* Princeton University Press, 2009 (instrumental variables, bad controls).
