# 04 · Trade Promotion Optimisation

Trade spend (discounts, display fees, retailer schemes and the money behind "buy 2 get 1") is usually one of the biggest lines in an FMCG company's P&L after cost of goods, often larger than the media budget. Most of it is spent with little evidence about what it bought. This tutorial covers the modelling side as Revenue Growth Management (RGM) teams run it today: **a baseline-plus-promo model of consumer sell-out (SCAN\*PRO style, with seasonality, festivals and competitor controls), decomposition of the promo bump into true incremental volume, post-promo dip (pantry loading), cannibalisation and halo across SKUs, forward buying by retailers, promo ROI net of all trade spend, and promo calendar optimisation with mixed-integer programming under budget, frequency and slot constraints.** The naive pre-vs-post comparison appears only as the baseline.

Related notes: the elasticity of the *regular* price and price-pack architecture are in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/). Forecasting with promo features (and why promos break forecasts) is in [../02_demand_forecasting/](../02_demand_forecasting/). Primary vs secondary vs tertiary sales and the KPI tree are in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/). Media spend, the other half of the RGM budget, is in [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/). Store-level promo tests and difference-in-differences are in [../08_decision_science_experiments/](../08_decision_science_experiments/). The e-commerce version of discount allocation (double ML, Lagrangian budget split, bandits) is in [../../ecommerce-ml/06_pricing_and_discounts/](../../ecommerce-ml/06_pricing_and_discounts/), and the z-test and sample size in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [trade_promotion_optimization.py](trade_promotion_optimization.py): three years of weekly sell-out and shipments for three SKUs (two shampoo packs and a conditioner of a generic brand "GlowShine") at four modern-trade accounts, with known true promo lift, display effect, post-promo dip, cannibalisation, halo and forward buying. It fits a **log-linear baseline + promo model** and shows it recovers the true parameters. It then evaluates every past promo with **naive pre-vs-post** vs the **model decomposition** vs the truth, prints a rupee **ROI waterfall**, and plans next year's calendar with **`scipy.optimize.milp`** (3,744 binary variables) under a trade budget, frequency, gap, sibling and display-slot constraints. Every plan is scored against true demand. NumPy, pandas and SciPy, about 3 s.

---

## 1. The business problem

### Where it shows up
- **Modern trade (MT) joint business plans.** Every year the key-account team agrees a promo calendar with each retail chain: which SKUs go on deal in which weeks, at what depth, with which display or catalogue feature, and who funds what. The chain sells "slots" (end-caps, front-of-store, leaflet pages) for a fee.
- **General trade (GT) schemes.** Through distributors, the company runs trade schemes for kirana stores (slab discounts, "buy 10 cases get 1 free", display incentives) and consumer schemes printed on the pack ("20% extra", "₹10 off", a free sachet of conditioner banded to a shampoo bottle).
- **E-commerce and quick commerce.** Platform deals, bank offers and "deal of the day" slots, usually co-funded by the brand. The data is much better here (daily, SKU-level, sometimes randomised), so many teams test promo mechanics online first.
- **Post-event evaluation.** After each promotion, finance asks "was it worth it?" so it can settle retailer claims and decide whether to repeat it.

### Why it matters in India
- **Trade spend is large and fragmented.** Spend runs through thousands of distributors and schemes, so it is hard to tie a rupee of spend to a unit of extra consumer demand. Claim settlement (retailers and distributors claiming scheme reimbursement) is a large back-office process of its own.
- **Primary ≠ consumer demand.** The company sees shipments to distributors and chains immediately and consumer offtake late (retail audits, chain POS feeds). Deals sold on shipments invite **forward buying** (the trade stocks up at the deal price) and **quarter-end loading**. Pre-vs-post on primary sales overstates everything.
- **Festive peaks.** Diwali, Onam, Durga Puja, Eid and the wedding season are when retailers want promos and when baseline demand is already high. Promos that "worked" at Diwali often worked because it was Diwali.
- **Pack ladders and sachets.** A deal on the 340 ml bottle pulls buyers from the 180 ml bottle and from sachets. Cannibalisation inside your own portfolio is the rule, not the exception.
- **Retailer power is growing.** Large MT chains and quick-commerce platforms negotiate slot fees and co-funding, so the depth and the slot have a real price.

### The money metric
| Goal | Metric |
|---|---|
| Profitability | incremental gross profit net of trade spend, per event and per year |
| Efficiency | promo ROI = incremental gross margin / trade spend (break-even 1.0); profit per ₹ of trade spend |
| Growth | net incremental volume (after dip and cannibalisation), value share in the chain |
| Budget | trade spend as % of gross sales, spend vs plan, accrual accuracy |
| Guardrails | share of volume sold on deal, average depth, everyday shelf price perception, retailer margin, stock-outs during events |

**Illustrative scale.** For a brand selling ₹1,000 crore a year with trade spend at 10–20% of gross sales, a 10% improvement in what that spend buys is worth ₹10–20 crore a year. These are illustrative numbers, not company data.

---

## 2. Problem formulation

**The causal quantity.** For one event (account $a$, SKU $s$, week $t_0$, mechanic $o$), the incremental volume is

$$\Delta Q = \sum_{j}\sum_{t=t_0}^{t_0+k} \Big( Q_{jt}(\text{event}) - Q_{jt}(\text{no event}) \Big)$$

summed over **all** SKUs $j$ affected (the promoted SKU, its siblings, complementary products) and over a window that covers the post-promo weeks. The second term is the **baseline**: what would have sold without the promotion. It is never observed, so it must be modelled.

**Decomposition of the bump.** The extra units in the promo week come from several sources, and only some are good for the company:

| Source | What happens | Good for the company? |
|---|---|---|
| Category expansion / consumption | people use more, or new buyers enter | yes |
| Brand switching from competitors | buyers move from a competitor | yes |
| Stockpiling (pantry loading) | buyers buy now what they would buy next month | no: shows up as a **post-promo dip** |
| Cannibalisation | buyers move from your own other SKU or pack | no: shows up as lost sales on the sibling |
| Halo | buyers add a complementary SKU (conditioner with shampoo) | yes |
| Forward buying (trade) | the retailer stocks up at the deal price | no: the deal is paid on stock that sells later at full price |

**The promo model.** On weekly sell-out (consumer offtake) $Q_{ast}$, the log-linear SCAN\*PRO-style model is

$$\log Q_{ast} = \alpha_{as} + f_s(t) + \gamma_s c_{at} + \beta_s d_{ast} + \delta_s D_{ast} + \lambda_{1s} d_{as,t-1} + \lambda_{2s} d_{as,t-2} + \sum_{j \ne s} \kappa_{sj} d_{ajt} + \varepsilon_{ast}$$

with $\alpha_{as}$ the account × SKU level, $f_s(t)$ trend, seasonality and festival terms, $c_{at}$ a competitor-promo flag, $d$ the discount depth, $D$ a display / feature flag, $\lambda_1, \lambda_2 < 0$ the post-promo dip, and $\kappa_{sj}$ the cross effects (negative for cannibalisation, positive for halo). The **baseline** is the model's prediction with all promo terms set to zero.

**Promo ROI.** With unit gross margin $m_j$ at list price, net invoice price $p_s$, forward-bought units $F$ and a display fee $C_D$:

$$\text{TS} = d\,p_s\,\big(B + \Delta Q_{s,t_0} + F\big) + C_D, \qquad \text{ROI} = \frac{\sum_j m_j\,\Delta Q_j}{\text{TS}}, \qquad \text{profit} = \sum_j m_j\,\Delta Q_j - \text{TS}$$

where $B$ is the baseline volume in the promo week. The first term of TS is the **subsidy on baseline units**: you pay the discount to people who would have bought anyway. For a deep deal it is usually the largest single cost.

**Break-even lift.** Ignoring dips and cross effects, a promo pays if $(m - d\,p)(1 + L) \ge m$, so the required lift is

$$L^\* = \frac{d\,p}{m - d\,p}$$

For a ₹150 shampoo with ₹78 margin: 24% lift at 10% off, 63% at 20% off and 136% at 30% off. Deeper deals need disproportionately more lift.

**The decision.** Choose a calendar: $x_{asto} \in \{0,1\}$ (run mechanic $o$ for SKU $s$ at account $a$ in week $t$) to maximise total incremental profit under a trade budget and business rules (section 4.2.4).

**Unit and traps.**
- **Unit.** SKU × account (chain or region) × week for MT; SKU × distributor × week or month for GT schemes.
- **Promos are not random.** They cluster in peak weeks, so pre-vs-post comparisons confuse season with promo. In the demo, 70% of past promos ran in above-median-season weeks.
- **Shipments vs sell-out.** Measure lift on consumer offtake (POS, retail audit). Shipment data includes forward buying.
- **Overlapping events.** Promos on siblings, competitors and the whole store (a chain's anniversary sale) overlap. The model needs all of them as regressors.
- **Little variation in mechanics.** If every promo was 20% off with display, you cannot learn what 10% off would do. Deliberately vary depth and mechanic.
- **Stock-outs during events** cap the observed lift (censoring). Flag them and exclude or model them.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `sell_out` | account, store (or chain total), sku, week, units, value, on-shelf availability (MT POS feed, retail audit, e-com platform) |
| `shipments` | account / distributor, sku, week, invoiced units, invoice price, off-invoice discount (primary sales from ERP) |
| `secondary_sales` | distributor, outlet, sku, date, units, scheme applied (DMS, for GT schemes) |
| `promo_calendar` | event id, account, sku, start/end week, mechanic (depth, BOGO, extra grammage, bundle), display / leaflet / feature, funding split, planned cost |
| `trade_spend_ledger` | event id, accruals, retailer claims, settled amount, deductions |
| `competitor_activity` | competitor promos and prices (retail audit, store checks, scraped e-com prices) |
| `calendar` | festivals by region (Diwali, Onam, Pongal, Eid), salary weeks, school terms, monsoon onset |
| `product` | sku, brand, pack size, price ladder position, siblings and complements |

### Feature families
| Family | Examples | Role |
|---|---|---|
| Baseline | account × SKU level, trend, Fourier seasonality, festival dummies, distribution (numeric/weighted), regular price | what would have sold without the promo |
| Own promo | depth, mechanic type, display, leaflet / feature, duration | the lift |
| Dynamics | lagged depth (weeks after the deal), weeks since last promo, deal frequency in the last 6 months | post-promo dip, promo fatigue |
| Cross-SKU | sibling SKU on deal, complement on deal, competitor on deal | cannibalisation, halo, competitive steal |
| Trade behaviour | shipments − sell-out around the event, retailer stock cover | forward buying |
| Context | store format, region, urban / rural, channel | heterogeneity in lift |

**Get sell-out data.** Lift measured on shipments includes forward buying and timing noise. Most MT chains and every e-com platform share POS data. For GT, distributor management systems give secondary sales (distributor to shop), which is closer to demand than primary but still not consumer offtake.

---

## 4. Models

### 4.1 Baseline
**Pre-vs-post comparison.** Lift = promo-week sales / average of the previous 4 weeks − 1. Often done on shipments because they are available first, and ROI = lift × margin / trade spend. It is biased in three ways:
1. **Season.** Promos run in rising or peak weeks, so the pre-period understates the baseline.
2. **Forward buying.** On shipments, the trade's stock-up looks like consumer lift.
3. **Narrow window.** It looks only at the promoted SKU in the promo week, so it ignores the dip afterwards, cannibalisation of siblings and halo on complements.

A common improvement is "last year same weeks" as the baseline, which handles season but not a moving festival date, trend, distribution changes or last year's own promos.

### 4.2 Current industry approach

#### 4.2.1 Baseline + promo regression (SCAN\*PRO family)
Fit the log-linear model of section 2 on sell-out, pooled across accounts (and often stores), with promo variables as regressors. This is the workhorse of TPO tools. Practical choices:
- **Pool and shrink.** Fit one model per category with SKU- and account-level coefficients shrunk toward the category mean (hierarchical Bayesian or mixed models). Single-SKU models are too noisy, especially for rarely promoted SKUs.
- **Mechanic encoding.** Depth as a continuous variable (or a few buckets), plus flags for display, leaflet / feature, multibuy and extra grammage. Interactions (depth × display) matter because displays amplify deals.
- **Lags and leads.** One to four lags of depth for the dip. A lead term catches "waiting for the deal" when consumers know the promo is coming.
- **Cross terms.** Only for sensible pairs (packs of the same brand, close substitutes, known complements). Every pair adds parameters, and most cross effects are small.
- **Controls.** Festivals by region, competitor promos, distribution and stock-outs. Without them, the promo coefficient absorbs whatever was happening at the same time.

In the demo, the regression recovers the true lift, display, dip, cannibalisation and halo coefficients within about two standard errors (section 5).

**Machine-learning variant.** Many TPO vendors and in-house teams now fit a gradient-boosted tree model on the same features (often with monotone constraints on depth) and read the baseline and lift by predicting with promo features switched off. It handles nonlinearity and interactions better, but the counterfactual is only as good as the promo variation in the data. Teams check it against the regression and against tests.

#### 4.2.2 Forward buying and the shipment view
Compare shipments with sell-out around each event. In the demo, the forward-buy rate is estimated as

$$\hat\phi = \frac{\sum_{\text{promo weeks}} (\text{shipments} - \text{sell-out})}{\sum_{\text{promo weeks}} d \cdot \widehat{B}}$$

so a 30% deal ships about 0.6 extra baseline weeks to the retailer at the deal price. Those units are sold to consumers later at full shelf price, so the company paid the discount for nothing. Remedies are commercial as much as analytical: **pay-for-performance (scan-based) deals** paid on units sold through the till, not on units bought; caps on deal-period orders; and accruing promo cost on sell-out.

#### 4.2.3 Event evaluation and the ROI waterfall
For each past event, run the model twice (with and without the event) and decompose:

```
baseline units (promo week)
+ promo-week lift
+ post-promo dip (t+1..t+k)
+ cannibalisation of siblings
+ halo on complements
= net incremental units
incremental gross margin (all SKUs) - discount on baseline units - discount on incremental units
  - discount on forward-bought units - fixed fees = net profit of the event
```

This waterfall is the core output of a TPO tool. It is what a key-account manager and the finance partner discuss in the post-event review.

#### 4.2.4 Calendar optimisation with mixed-integer programming
With the model, every candidate event (account, SKU, week, mechanic) gets an estimated value $v_{asto}$ (incremental margin over the window, all SKUs) and cost $c_{asto}$ (trade spend). The calendar is

$$\max_{x}\ \sum_{a,s,t,o} (v_{asto} - c_{asto})\,x_{asto}$$

subject to

$$\sum c_{asto}x_{asto} \le \text{Budget}, \qquad \sum_{t,o} x_{asto} \le F_s, \qquad \sum_{\tau=t}^{t+2}\sum_o x_{as\tau o} \le 1,$$

$$\sum_{s \in \text{shampoo}}\sum_o x_{asto} \le 1, \qquad \sum_s \sum_{o \in \text{display}} x_{asto} \le 1, \qquad x_{asto} \in \{0,1\}$$

(budget, max promos per SKU per year, a minimum 3-week gap so dips do not overlap, no two shampoo packs on deal together, one display slot per account-week). Real plans add retailer-agreed weeks, minimum promo counts in the joint business plan, a required share of volume on deal, and supply limits. The demo solves this with `scipy.optimize.milp` (HiGHS) in under a second.

Two points about the formulation:
- **Additivity.** The event values are computed one event at a time, so the objective is linear. Interactions (a deal during another SKU's dip, a deal on both packs at once) are kept small with the gap and sibling constraints. When they matter more, add pairwise variables, or use the iterative approach of Cohen et al. (2017), who show that linear approximations of the nonlinear promo problem get close to optimal.
- **Volume vs profit.** Sales teams want volume and share, finance wants ROI. Put both in by adding $\lambda \times$ incremental volume to the objective, or a volume floor as a constraint, and show the frontier. In the demo the floor is applied through $\lambda$ (a Lagrangian price on volume): a hard volume row made HiGHS much slower on this problem.

#### 4.2.5 TPM and TPO systems
- **TPM (trade promotion management)** is the planning and money workflow: the calendar, funding, accruals, retailer claims and settlement. It typically lives in an ERP or CRM suite module (SAP, Salesforce Consumer Goods Cloud) or a specialist tool.
- **TPO (trade promotion optimisation)** sits on top of TPM data and does the analytics: baseline, lift, post-event evaluation, "what-if" simulation and calendar optimisation. Analyst firms now group them together as TPx or RGM platforms.
- In practice, the largest gains often come from **clean data plumbing** (linking each promo in the calendar to its spend and its sell-out) before any optimisation.

#### Why this stack won
A baseline model on sell-out with promo, lag and cross terms is explainable to a key-account manager ("this deal sold 6,000 extra bottles in the week, lost 1,000 in the two weeks after and took 360 from the big pack"), it puts the season and festivals in the baseline where they belong, and it produces exactly the numbers the optimiser needs. MIP turns those numbers into a calendar that respects the business rules, which spreadsheets and ROI ranking break as soon as the constraints interact.

### 4.3 Where it's heading (2025–2026)
- **Store- and shopper-level models.** Loyalty and e-com data allow lift by store cluster or shopper segment, and personalised offers instead of blanket shelf discounts.
- **Causal ML for the baseline.** Double ML and synthetic-control baselines (see [../08_decision_science_experiments/](../08_decision_science_experiments/)) instead of pure regression, plus systematic in-market tests (store-level randomisation of depth) to calibrate the model.
- **Joint RGM optimisation.** Price, pack, promo and media decided together, since a promo on a ₹10 pack interacts with the price ladder ([../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/)) and with media bursts ([../05_marketing_mix_modeling/](../05_marketing_mix_modeling/)).
- **GT schemes in eB2B apps.** Distributor and retailer ordering apps make it possible to target schemes outlet by outlet and to measure secondary sales response quickly ([../06_route_to_market_and_assortment/](../06_route_to_market_and_assortment/)).
- **LLMs in the workflow.** Reading retailer claims and promo contracts, matching claims to calendar events, and drafting post-event reviews. The baseline, lift and optimisation maths stays causal and numeric.

---

## 5. Worked example

Run `python3 trade_promotion_optimization.py`. The data: 4 accounts × 3 SKUs × 156 weeks. True sell-out follows the log-linear model of section 2 with a summer/monsoon peak, a Diwali bump whose week moves each year, a 4% trend, competitor promos, and known promo parameters (for the 180 ml shampoo: lift 4.0 per unit of depth, display +0.35, dip −1.3 and −0.6 in the next two weeks, cannibalised by the big pack at −0.9). Shipments add forward buying at 2.0 × depth baseline weeks, drawn down over 2 weeks. Past promos were scheduled mostly in peak weeks. Prices, margins, slot fees and volumes are illustrative. Actual output:

```
Part 1: 4 accounts x 3 SKUs x 156 weeks = 1872 rows, 194 historical promo events
  share of promos run in above-median-season weeks: 70% (promos chase the season)
  coefficient (log scale)                             S1                      S2                      S3          
                                              true     est    se      true     est    se      true     est    se  
  promo lift per unit depth                   4.00    3.93  0.07      3.60    3.47  0.08      3.00    3.10  0.10  
  display / feature (0/1)                     0.35    0.39  0.02      0.30    0.32  0.02      0.25    0.18  0.03  
  dip week t+1                               -1.30   -1.25  0.06     -1.50   -1.50  0.06     -0.80   -0.86  0.07  
  dip week t+2                               -0.60   -0.69  0.06     -0.70   -0.60  0.06     -0.30   -0.33  0.07  
  competitor promo (0/1)                     -0.15   -0.15  0.01     -0.12   -0.11  0.01     -0.05   -0.06  0.01  
  S1 <- S2 promo (cannibalisation)        true  -0.90   est  -0.81  (se 0.06)
  S2 <- S1 promo (cannibalisation)        true  -1.40   est  -1.38  (se 0.06)
  S3 <- S1 promo (halo)                   true   0.70   est   0.71  (se 0.06)
  S3 <- S2 promo (halo)                   true   0.60   est   0.70  (se 0.06)
  forward-buy rate (extra shipped units per unit depth per baseline week): true 2.00, est 2.09
  -> at 30% depth the retailer ships ~0.6 extra baseline weeks at the deal price and sells them later at full price

Part 2: post-event evaluation of 187 historical promos (shampoo + conditioner)
  lift = promo-week units / baseline - 1 (mean over events); kept = share of the promo-week lift left
  after the dip, cannibalisation and halo (net incremental units / promo-week incremental units)
  ROI = incremental gross margin / trade spend (discount on all units shipped + display fee); break-even 1.0
                events  naive lift  true lift  model lift  kept true  kept model  ROI naive  ROI true  ROI model
  opt                                                                                                           
  10%               32        0.55       0.44        0.43       0.49        0.49       1.75      0.62       0.60
  20%               30        1.27       1.08        1.06       0.48        0.49       1.32      0.52       0.51
  30%               27        2.36       1.91        1.87       0.70        0.70       1.22      0.68       0.66
  10% +display      34        1.08       0.97        0.98       0.76        0.77       1.85      1.21       1.27
  20% +display      30        2.21       1.73        1.70       0.75        0.75       1.57      0.90       0.91
  30% +display      34        3.90       3.15        3.14       0.82        0.82       1.28      0.86       0.87
  all events: trade spend Rs 4.04 cr | ROI naive 1.39, true 0.82, model 0.82
  events that truly paid back (ROI>1): 19%; naive says 88%, model says 20%
  event-level correlation of ROI with the truth: naive 0.32, model 0.99

  Waterfall, average true S1 '20% +display' event (8 events), units then Rs:
    baseline S1 units in promo week               2,897
    + promo-week lift (S1)                       +6,252
    + post-promo dip, weeks t+1..t+2 (S1)          -982
    + cannibalisation of S2 (340 ml)               -357
    + halo on S3 (conditioner)                     +117
    = net incremental consumer units             +5,029   (80% of the promo-week lift)
    forward-bought units (shipped at deal)        1,159
    incremental gross margin, all SKUs       Rs    370,839
    - discount on baseline units             Rs    -86,908
    - discount on incremental units          Rs   -187,564
    - discount on forward-bought units       Rs    -34,763
    - display fee                            Rs    -30,000
    = net profit of the event                Rs     31,604   (ROI 1.09)

Part 3: next year's promo calendar, 4 accounts x 3 SKUs x 52 weeks x 6 options = 3744 binary variables
  maximise incremental profit s.t. trade budget Rs 80 lakh,
  max [8, 8, 6] promos per SKU-account (S1, S2, S3), 3-week gap, no S1+S2 same week, 1 display slot per account-week
  baseline forecast error (model vs true, plan year): 1.1% WAPE
  money in Rs lakh, volume in '000 units; 'plan' = what the planner's own estimates promised,
  'true' = the same calendar scored on true demand (expected values, vs a no-promo year)
                                       avg               spend  net inc. units        profit  true
  plan                        events depth displ   plan   true    plan    true   plan   true   ROI
  last year's calendar again      78   20%    46      -  196.5       -   179.9      -  -30.4  0.85
  naive pre-vs-post lifts         88   10%    62   79.7   83.2   161.2   114.9   80.1   25.4  1.31
  model (this tutorial)           67   10%    63   79.9   78.3   119.8   113.3   32.7   28.6  1.37
  oracle (true parameters)        67   10%    63   80.0   80.0   114.8   116.1   27.6   28.9  1.36
  model plan, events by option: 10% 4, 20% 0, 30% 0, 10% +display 63, 20% +display 0, 30% +display 0
  model plan, events by SKU: S1 32, S2 31, S3 4
  model plan puts 6 of its 67 events in Diwali week or the week before (plan-year week 44)
  model plan captures 99% of the oracle's true profit; MILP solve times: naive 0.2s, model 0.1s, oracle 0.4s

  Profit-volume trade-off: objective = profit + lam x net incremental units (model MILP, budget raised to Rs 150 lakh, scored on true demand)
  value per extra unit (Rs)    true inc. units  true spend  true profit true ROI
  0                                     123.0k        85.5         29.1     1.34
  10                                    131.8k        92.4         28.7     1.31
  15                                    197.0k       147.5         22.6     1.15
  30                                    197.2k       147.6         22.5     1.15

Total runtime 2.3 s
```

### How to read it
- **The model recovers the truth.** Lift, dip, cannibalisation, halo and competitor coefficients land within about two standard errors of the true values, and the forward-buy rate is 2.09 against 2.0. This works because the model has the right controls (season, Diwali, competitor) and because past promos varied in depth and display. The conditioner's display effect (0.18 vs 0.25) is the worst estimate: it has the fewest promos.
- **Naive pre-vs-post overstates lift by about 20%** (2.36 vs 1.91 at 30% off). Part of that is season (promos ran in rising weeks, so the 4 pre-weeks understate the baseline), and part is forward buying (the naive analyst used shipments).
- **The naive ROI is wrong in level and in ranking.** Naive says the average promo returned ₹1.39 per ₹1 spent and that 88% of events paid back. The truth is ₹0.82 and 19%. Event-level correlation with the true ROI is only 0.32, so naive numbers cannot even rank events. The model gets 0.82 and 0.99.
- **Only one mechanic pays on average: 10% off with display** (true ROI 1.21). Display is cheap lift, and a shallow deal subsidises fewer baseline units. Deeper deals sell many more units but give away the discount on every baseline bottle. That matches the break-even formula: at 30% off you need +136% lift before dips and cannibalisation.
- **"Kept" share.** Only 48–82% of the promo-week lift survives the dip and cannibalisation. In this simulation the kept share rises with depth, because the lift is convex in depth while the dip is concave. Real categories often show the opposite (deep deals trigger more stockpiling), so estimate it from your own data rather than assume.
- **The waterfall.** A typical 20% + display event on the 180 ml bottle sells 6,252 extra bottles in the week, but 982 are lost in the following two weeks and 357 come from the 340 ml bottle. The ₹3.7 lakh of incremental margin almost all goes back as discount: ₹0.87 lakh on bottles that would have sold anyway and ₹0.35 lakh on forward-bought stock. The event makes ₹0.32 lakh (ROI 1.09). That is better than the 0.90 average of the "20% +display" row, mainly because a deal on the 340 ml pack takes many bottles from the higher-volume 180 ml pack, and the conditioner's lift is smaller.
- **Calendar.** Repeating last year's calendar spends ₹1.97 crore (2.5× this year's budget) and loses ₹30 lakh. The naive plan promises ₹80 lakh of profit and delivers ₹25 lakh, and overruns the budget by ₹3 lakh because it ignores forward buying. The model's plan delivers ₹28.6 lakh at ROI 1.37 within budget, 99% of the oracle (the same MILP with true parameters). The planned-vs-true gap is the useful honesty check: the model promised ₹32.7 lakh and got ₹28.6 lakh, the naive planner promised ₹80 lakh.
- **The model plan is "boring".** Almost all events are 10% off with display, and S3 is rarely promoted because shampoo deals already give it a halo. The display-slot constraint (one per account-week) and the sibling rule limit Diwali to 6 events. In a real plan, retailer agreements add required deep-deal weeks, which you would add as constraints and price out.
- **Volume costs profit.** If sales values an extra unit at ₹10, the plan adds 9k units for ₹0.4 lakh of profit. At ₹15 per unit, the optimiser uses the whole ₹1.5 crore budget for 197k units, and profit falls by ₹6.5 lakh (about ₹9 of profit per extra unit). This is the frontier to put in front of the sales head and the CFO.
- **Planned vs true.** The oracle's promise (₹27.6 lakh) is close to what it gets (₹28.9 lakh; the small gap is the additive approximation in the MILP). The model promised ₹32.7 lakh and got ₹28.6 lakh: its estimates are slightly optimistic (the S1 display coefficient is 0.39 vs 0.35), and the optimiser picks exactly the events whose value is overestimated. This is the optimiser's curse, and it is why plans are re-measured after the fact.

---

## 6. Evaluation

### 6.1 Offline
| Check | How |
|---|---|
| Baseline accuracy | forecast error (WAPE, bias) of the baseline on **non-promo weeks** in a time holdout; the baseline must not drift high or low around events |
| Lift accuracy | predicted vs actual sell-out in promo weeks of a holdout period (the model is given the planned mechanic) |
| Recover a known effect | simulation with known parameters, as in the demo; and back-tests on past events that had a randomised or matched control |
| Decomposition sanity | dips should be ≤ 0, cannibalisation between close substitutes ≤ 0, kept share between 0 and 1; flag events where the sign is wrong |
| Placebo | fake promo flags in non-promo weeks should give ≈ 0 lift |
| Stability | coefficients by year and by account should not jump; large changes usually mean a missing control |
| Plan scoring | the realised profit of last year's calendar under the current model vs what was promised when it was planned |

### 6.2 In-market
- **Store-level tests.** Run the deal (or a different depth) in a random half of a chain's stores, or in matched stores, and measure lift by difference-in-differences ([../08_decision_science_experiments/](../08_decision_science_experiments/)). This is the gold standard for calibrating the model's lift and dip.
- **Geo tests for GT schemes.** Randomise schemes across distributors or towns, and measure secondary and, where possible, retail-audit sales.
- **E-commerce A/B tests** on deal depth and mechanic, where the platform allows it.
- **Metrics.** Net incremental volume over a window that includes the post-promo weeks, incremental gross profit after trade spend, category and brand share in the account, plus guardrails (stock-outs during the event, retailer margin, average shelf price).

### 6.3 Why offline and in-market disagree
- **Competitive reaction.** A rival matches your deal next week, which a model trained on the past does not foresee.
- **Promo fatigue and reference prices.** Frequent deals lower the price consumers consider normal and train them to wait. Short-run models miss this long-run cost.
- **Execution.** The display was not put up, the shelf ran out on day two, the chain did not pass the full discount through to the shelf price. The plan assumed 100% compliance.
- **Retailer behaviour.** Forward buying, diverting deal stock to other regions, and claims for promos that did not run as agreed.
- **Selection.** The events used to train the model were chosen by people who expected them to work.

---

## 7. Production notes
- **Cadence.** Re-estimate the model monthly or quarterly per category. Post-event reviews run 4–6 weeks after each event, once the dip has played out and the sell-out data has arrived. The annual calendar is optimised for the joint business plan and re-optimised quarterly.
- **Data linkage is the hard part.** Each event needs one id that links the calendar, the trade-spend ledger (accrual and settled claim), shipments and sell-out. Without it, ROI cannot be computed.
- **Simulation tool for the key-account team.** A "what-if" screen: pick account, SKU, week, mechanic and see predicted units, waterfall and ROI. Adoption depends on it giving answers in seconds and on the numbers matching the post-event reviews.
- **Constraints as data.** Store retailer agreements (fixed slots, minimum deals, blackout weeks), supply limits and pack-change dates as tables the optimiser reads, not as code.
- **Accrual accuracy.** Finance books trade spend before claims arrive. The model's predicted volume on deal drives the accrual, so bias in lift becomes bias in the P&L.
- **Monitoring.** Baseline drift by SKU, lift prediction error per event, share of events with ROI < 1, budget burn vs plan, and the planned-vs-realised profit of the calendar.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Pre-vs-post on shipments | season and forward buying look like lift | baseline model on sell-out with seasonal and festival controls |
| Counting only the promo week | ignores the post-promo dip | evaluate over a window of 2–6 weeks after the event |
| Counting only the promoted SKU | ignores cannibalisation of siblings and halo on complements | evaluate at brand or category level in the account |
| ROI on incremental units only | the discount on baseline units is often the largest cost | trade spend = depth × price × all units sold on deal (+ forward buy) + fees |
| Ignoring forward buying | the retailer stocks up at the deal price | compare shipments with sell-out; scan-based / pay-for-performance deals |
| No variation in mechanics | the model cannot learn the depth curve | plan deliberate variation and store-level tests |
| Missing overlapping events | lift absorbs competitor promos, store-wide sales or media bursts | include them as regressors; flag store events |
| Stock-outs during deals | observed lift is capped, so the model under-estimates it | on-shelf availability data; exclude or model censored weeks |
| Optimising on estimates without a holdback | optimiser's curse: plans over-promise | shrink estimates, keep a test cell, compare planned vs realised |
| Ranking events by ROI one by one | breaks interacting constraints (slots, gaps, siblings, budget) | solve the calendar as an integer program |
| Volume target with no price | sales and finance argue without numbers | show the profit-volume frontier (₹ of profit per extra unit) |
| Treating the festival bump as promo lift | Diwali week sells more anyway | festival dummies by region, with the date moving each year |

---

## 9. Interview questions

**1. Last month's 30% off deal sold 3× normal volume. Was it worth it?**
Not necessarily. Compare against a modelled baseline (not the previous month), measure over the following weeks to catch the dip, add the sibling and complement effects, and use sell-out rather than shipments. Then compare incremental margin with total trade spend, including the discount on units that would have sold anyway. At 30% off a ₹150 product with ₹78 margin, the break-even lift is about 136% before any dip.

**2. What is the baseline and how do you estimate it?**
The sales that would have happened without the promotion. Estimate it with a model fitted on all weeks: account × SKU level, trend, seasonality, festivals, distribution and competitor activity, with promo terms switched off for the counterfactual. Check it on non-promo weeks in a holdout.

**3. Where does promo volume come from?**
Category expansion and consumption, switching from competitors, stockpiling (pulled forward from later weeks), cannibalisation of your own SKUs, and halo onto complements. Only expansion, competitor switching and halo are incremental for the company.

**4. How do you measure pantry loading?**
Add lagged promo terms to the model; their negative coefficients are the post-promo dip. Check with panel data (households buying more units per trip and then skipping trips) and with the interval between purchases after a deal.

**5. What is forward buying and how does it distort ROI?**
The retailer or distributor buys extra stock at the deal price and sells it later at full price. On shipments it looks like lift, and the company pays the discount on stock that generated no extra consumer demand. Measure shipments minus sell-out around events. Fix it with scan-based (pay on sell-out) deals and order caps.

**6. Derive the break-even lift.**
Without the promo the company earns $mB$. With it, it earns $(m - dp)(1+L)B$. Break-even at $L^\* = dp/(m - dp)$. With $p = 150$, $m = 78$: 24% at 10% off, 63% at 20%, 136% at 30%.

**7. How would you plan next year's promo calendar?**
Estimate value and cost for every candidate event (account, SKU, week, mechanic) with the model, including dip and cross-SKU effects and forward buying. Solve an integer program: maximise incremental profit subject to the trade budget, max promos per SKU, minimum gaps, no simultaneous deals on close substitutes, slot capacity and retailer agreements. Show the profit-volume trade-off, and keep a test cell to measure the plan.

**8. Why integer programming and not "rank events by ROI and take the top ones"?**
Ranking works when the only constraint is the budget. Gap rules, slot capacity, sibling rules, required events and volume targets interact, and greedy choices then waste budget or break rules. MIP handles them exactly, and solvers like HiGHS solve plans of this size in seconds.

**9. Sales wants +5% volume from promotions; finance wants ROI > 1. How do you resolve it?**
Compute the frontier: add $\lambda \times$ volume to the objective (or a volume floor) and re-solve for several values. Present the profit cost per extra unit. The decision is then explicit ("the last 65k units cost about ₹9 of profit each"), and the volume target becomes a priced choice.

**10. Your model says most promotions lose money, but the key-account team says the retailer will delist us without them. What do you do?**
Both can be true. Treat required events as constraints, price them (the cost of the retailer relationship), and optimise the rest: shallower depth, better weeks, display instead of depth, scan-based funding. Show the cost of the commitments so they are negotiated with numbers.

**11. How is TPO different in general trade?**
You rarely have outlet-level sell-out. Schemes run through distributors, so you measure on secondary sales (DMS) and retail audits, at distributor or town level, with geo tests. Leakage (schemes not passed to shops) and claim verification matter more than in modern trade.

**12. How do you validate the promo model?**
Holdout accuracy on baseline weeks and promo weeks, placebo promos, sign checks on dips and cannibalisation, stability across years, and, most important, agreement with store-level tests where the deal was randomised.

---

## 10. References
- Wittink, D. R., Addona, M. J., Hawkes, W. J. and Porter, J. C. "SCAN\*PRO: The Estimation, Validation and Use of Promotional Effects Based on Scanner Data." Working paper, Cornell University, 1988.
- Blattberg, R. C. and Neslin, S. A. *Sales Promotion: Concepts, Methods, and Strategies.* Prentice Hall, 1990.
- Blattberg, R. C., Briesch, R. and Fox, E. J. "How Promotions Work." *Marketing Science*, 1995.
- Gupta, S. "Impact of Sales Promotions on When, What, and How Much to Buy." *Journal of Marketing Research*, 1988.
- Abraham, M. M. and Lodish, L. M. "PROMOTER: An Automated Promotion Evaluation System." *Marketing Science*, 1987.
- Blattberg, R. C. and Levin, A. "Modelling the Effectiveness and Profitability of Trade Promotions." *Marketing Science*, 1987.
- van Heerde, H. J., Leeflang, P. S. H. and Wittink, D. R. "The Estimation of Pre- and Postpromotion Dips with Store-Level Scanner Data." *Journal of Marketing Research*, 2000.
- van Heerde, H. J., Leeflang, P. S. H. and Wittink, D. R. "Decomposing the Sales Promotion Bump with Store Data." *Marketing Science*, 2004.
- Ailawadi, K. L. and Neslin, S. A. "The Effect of Promotion on Consumption: Buying More and Consuming It Faster." *Journal of Marketing Research*, 1998.
- Ailawadi, K. L., Harlam, B. A., César, J. and Trounce, D. "Quantifying and Improving Promotion Effectiveness at CVS." *Marketing Science*, 2007.
- Cohen, M. C., Leung, N.-H. Z., Panchamgam, K., Perakis, G. and Smith, A. "The Impact of Linear Optimization on Promotion Planning." *Operations Research*, 2017.
- Huangfu, Q. and Hall, J. A. J. "Parallelizing the Dual Revised Simplex Method." *Mathematical Programming Computation*, 2018 (HiGHS, the solver behind `scipy.optimize.milp`).
- SciPy `scipy.optimize.milp` documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
- Brodersen, K. H., Gallusser, F., Koehler, J., Remy, N. and Scott, S. L. "Inferring Causal Impact Using Bayesian Structural Time-Series Models." *Annals of Applied Statistics*, 2015.
- Hyndman, R. J. and Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.), OTexts, 2021 (baseline forecasting with regressors).
