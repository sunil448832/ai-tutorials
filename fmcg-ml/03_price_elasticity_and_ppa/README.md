# 03 · Price Elasticity and Price-Pack Architecture

Price is the biggest profit lever an FMCG company has. A 1% price rise that holds volume drops almost straight to gross profit, and in years of palm-oil, crude and wheat inflation, companies take price several times a year. The hard part is knowing what volume you will lose, where it goes, and which pack and price point to change. This tutorial covers the modelling side as Revenue Growth Management (RGM) teams run it today: **multiplicative (log-log) demand models with own and cross price elasticities and proper controls for promotions, distribution and seasonality, Bayesian shrinkage with category priors, constrained portfolio price optimisation with volume, share, price-ladder and price-point rules, grammage-versus-price decisions for ₹5 / ₹10 packs, and brand switching / cannibalisation read from the cross elasticities.** Naive log-log regression of sales on own price appears only as the biased baseline.

Related notes: the volume–price–mix decomposition that shows a price increase in the monthly review is in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/). Forecasts conditional on a planned price are in [../02_demand_forecasting/](../02_demand_forecasting/). Promotions (temporary price reductions, pantry loading, promo ROI) are in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/), and media effects in [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/). The online-retail version, with double ML and bandits for elasticity, is in [../../ecommerce-ml/06_pricing_and_discounts/](../../ecommerce-ml/06_pricing_and_discounts/). OLS from scratch is in [../../ml-coding/01_linear_regression/](../../ml-coding/01_linear_regression/), Bayesian linear regression in [../../ml-doc/03_model_selection_bayesian_regression.md](../../ml-doc/03_model_selection_bayesian_regression.md), and test design in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [price_elasticity_ppa.py](price_elasticity_ppa.py): a synthetic soap portfolio (GlowSoap 100g bar, GlowSoap 4×100g value pack, PureSoap economy bar, and RivalSoap) over 10 regions × 156 weeks with a known 4×4 elasticity matrix, promo display lift, growing distribution and Diwali peaks. It compares **naive log-log** with step-by-step controlled models and a **full own + cross elasticity model**, adds a **Bayesian MAP with category priors** for short histories, runs a **constrained SciPy (SLSQP) price optimisation with price-point snapping**, decides **raise-price vs cut-grams for a ₹10 mini pack** using a staggered downsizing and a price pilot, and reads **diversion and cannibalisation** off the matrix. NumPy, pandas and SciPy, about 2 s on a laptop.

---

## 1. The business problem

### Where it shows up
- **Price increases.** Costs rise, and the business must decide which SKUs take how much price, in which order, and in which regions. "Take 6% on the portfolio" can be done in many ways with very different volume loss.
- **Price-pack architecture (PPA).** Which pack sizes to offer, at which price points, with what price per gram between them. Should there be a ₹5 pack? Is the 4-pack too cheap per gram compared with the single bar?
- **Low unit price (LUP) packs.** Sachets and ₹5 / ₹10 / ₹20 packs are sold at fixed, round prices. When costs rise, the choice is between breaking the price point and changing the grammage.
- **Portfolio and competitor moves.** If the economy brand is cut by 10%, how much comes from the premium brand? If a rival raises price, how much do we gain?
- **Mix management.** Moving consumers up the ladder (to larger packs, premium variants) without losing them to competitors.

### Why it matters in India
- **Commodity-driven pricing.** Soap, detergent, edible oil, biscuits and tea depend on palm oil, crude-linked chemicals and packaging, wheat and sugar. Prices move several times a year, so elasticity is used constantly, not once a year.
- **MRP and price points.** Every pack carries a printed MRP. Consumers, kiranas and wholesalers think in round amounts (₹5, ₹10, ₹20, ₹38, ₹45). A ₹10 pack cannot become ₹10.80. Changing an MRP means new printed stock and old stock still sitting in the channel.
- **Sachets and LUPs.** Rural and lower-income households buy daily, in small amounts. LUP packs are a large share of volume in many categories, and their price point is part of the product.
- **Grammage changes are normal.** Cutting 25g to 22g at ₹10 is the usual response to inflation in LUP packs ("shrinkflation"). Equally, when costs or GST fall, companies add grams instead of cutting the price.
- **Trade margins.** The company sees net realisation after GST and distributor and retailer margins (often well under 75% of MRP; the demo uses 70%, illustrative). Elasticity acts on MRP, profit acts on net realisation.
- **Strong local and regional brands.** Volume lost to a price rise does not only go to the big competitor. It goes to regional brands, loose or unbranded products, and to using less.

### The money metric
| Metric | What it measures |
|---|---|
| Gross profit (₹ crore) | (net realisation − cost) × units, the objective |
| Volume (tonnes) and units | the guardrail: factories, distribution and share depend on it |
| Value and volume market share | competitive health (from the retail audit) |
| Price per gram / per ml by pack | the ladder: consumers compare across packs |
| Value growth = price × volume × mix | how the result appears in the monthly review |

A pricing model is judged by the profit it earns **within** the volume and share limits the business has set, not by its $R^2$.

---

## 2. Problem formulation

**The causal quantity.** The own price elasticity of SKU $i$ is $\varepsilon_{ii} = \partial \log q_i / \partial \log p_i$. The cross elasticity $\varepsilon_{ij} = \partial \log q_i / \partial \log p_j$ is the % change in SKU $i$'s units when SKU $j$'s price rises 1%. Positive cross elasticity means substitutes. Typical FMCG own elasticities sit between −1 and −3; a meta-analysis of 1,851 estimates found a mean of about −2.6 (Bijmolt et al., 2005).

**The demand model.** The industry workhorse is multiplicative (log-log) demand, estimated per SKU on region × week (or store × week) data:

$$\log q_{irt} = \alpha_{ir} + \sum_{j} \varepsilon_{ij} \log p_{jrt} + \beta_i\,\text{promo}_{irt} + \delta_i \log \text{WD}_{irt} + s_i(t) + u_{irt}$$

where $p$ is the average selling price, $\text{promo}$ flags display / feature support, $\text{WD}$ is weighted distribution, $s_i(t)$ is seasonality (summer, Diwali, monsoon), and $\alpha_{ir}$ are region fixed effects. The coefficients are elasticities directly.

**Why naive log-log is biased.** Drop the controls and regress $\log q_i$ on $\log p_i$ alone. The slope picks up every omitted driver that moves with price:

$$\operatorname{plim}\hat\varepsilon^{\text{naive}}_{ii} = \varepsilon_{ii} + \beta_i \frac{\operatorname{Cov}(\log p_i, \text{promo}_i)}{\operatorname{Var}(\log p_i)} + \delta_i \frac{\operatorname{Cov}(\log p_i, \log \text{WD}_i)}{\operatorname{Var}(\log p_i)} + \sum_{j\neq i} \varepsilon_{ij} \frac{\operatorname{Cov}(\log p_i, \log p_j)}{\operatorname{Var}(\log p_i)} + \dots$$

1. **Promotions.** Price cuts come with display, end-caps and feature ads, and promos cluster in Diwali weeks. Covariance of price and promo is strongly negative, $\beta > 0$, so the naive elasticity is **too negative**: the display and festive lift is credited to the price cut.
2. **Distribution growth.** Over time list prices rise (inflation) while the sales force adds outlets. Covariance is positive, $\delta > 0$, so the elasticity is **pulled toward zero**.
3. **Category-wide price moves.** When the whole category takes price, competitors' prices rise with yours. Positive covariance and positive cross elasticity, so again **toward zero**.

The biases point in opposite directions. A naive estimate can look plausible by accident, and fixing only one of them (say, adding a promo flag) can make it worse. The demo shows exactly this.

**Then a decision.** With the matrix $\mathcal E$ in hand, solve a constrained portfolio problem: prices for our SKUs that maximise gross profit subject to volume, share, ladder and price-point rules (Section 4.2.3).

**Unit.** Region × week (retail audit) or outlet × week (DMS / modern-trade POS) per SKU, usually 2–3 years. Price increases are rolled out by region over weeks, which is the most useful identifying variation you have.

**Traps in the data.**
- **Average selling price is not list price.** Audit price = value / units, which mixes list price, promo depth and pack mix. Model list price changes and promo depth separately where you can.
- **MRP changes leave old stock in the channel.** Shelves carry old and new MRP for weeks, so the effective price change is gradual.
- **Primary vs consumer sales.** Distributors load stock before a known price increase. Primary sales spike then dip; consumer offtake does not. Estimate on secondary or offtake data (see [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/)).
- **Grammage is part of price.** If grams change, the per-gram price changed even though MRP did not.
- **Little exogenous variation.** If every price move is category-wide and simultaneous, cross and own effects cannot be separated. Staggered regional rollouts and price tests are the data asset.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `retail_audit` (NielsenIQ-style) | SKU, region / channel, period, units, value, weighted and numeric distribution, average price, promo support |
| `secondary_sales` (DMS) | distributor, outlet, SKU, date, units, invoice price, scheme discount |
| `price_list_history` | SKU, region, effective date, MRP, grams, distributor price, reason (cost, GST, competition) |
| `promo_calendar` | SKU, region, start/end, mechanic (TPR, bundle, extra grams free), display support |
| `competitor_prices` | competitor SKU, region, period, price, grams (from the audit or field checks) |
| `cost_sheet` | SKU, period, material cost (palm oil, packaging), conversion, freight |
| `household_panel` (Kantar-style) | household, trip, SKU, pack, price paid (for switching and trial) |

### Feature families
| Family | Examples | Role |
|---|---|---|
| Own price | log average price, or log list price + promo depth separately | the treatment |
| Competitor and portfolio prices | log price of each close substitute, own and rival | cross elasticities |
| Promotion | TPR flag, depth, display / feature flags, bundle offers | control; it shares weeks with price cuts |
| Distribution | weighted distribution, numeric distribution, shelf share | control; trends with time and price |
| Seasonality and events | Fourier terms, Diwali / Holi / summer flags, monsoon index | control; promos cluster in festive weeks |
| Region and channel | fixed effects, rural / urban, GT / MT / e-commerce | levels; elasticity may differ by segment |
| Pack | grams, price per gram, price point flag (₹5 / ₹10 / ₹20) | PPA effects |
| Macro | category inflation, GST changes, rural wage index | slow-moving demand shifts |

---

## 4. Models

### 4.1 Baseline
**Naive log-log:** $\log q_{irt} = \alpha_{ir} + \varepsilon_{ii} \log p_{irt} + u$ per SKU, then the Lerner rule $p^\* = c\,\varepsilon/(1+\varepsilon)$ per SKU on its own. It ignores promotions, distribution, seasonality and every other SKU. Its elasticity is biased in an unknown direction (Section 2), and pricing each SKU separately ignores that volume lost by one SKU is partly caught by your other SKUs.

### 4.2 Current industry approach

#### 4.2.1 Controlled log-log demand with own and cross elasticities
Estimate the equation in Section 2 for each SKU in the category, including the prices of its closest substitutes (your own packs and brands, and the top 2–5 competitors). In practice:
- **Choose substitutes carefully.** Twenty prices in every equation is unidentifiable. Use the panel's switching data or category structure (same segment, same pack size band) to pick a short list.
- **Separate list price and promo.** Either use base price and promo depth as two regressors, or the average price plus display / feature flags. The promo lift beyond the price cut is often as large as the price effect itself.
- **Pool across regions with fixed effects.** Region levels differ hugely; the elasticity is estimated from within-region changes over time.
- **Check signs and sizes.** Own elasticities between about −0.5 and −4, cross elasticities mostly positive and smaller than own in absolute value, larger cross effects between closer substitutes.

The demand system can be made more structured. AIDS (Deaton and Muellbauer, 1980) imposes adding-up and symmetry on budget shares. Discrete-choice models (multinomial logit, nested logit, random-coefficients logit; Berry, Levinsohn and Pakes, 1995) model each consumer choosing one product and give cross elasticities that respect substitution patterns with fewer parameters, and they can simulate a pack that does not exist yet. Most RGM teams use log-log or nested logit, because they are easy to explain to a sales head.

#### 4.2.2 Hierarchical / Bayesian elasticities
A single SKU in a single region has noisy price history. RGM teams therefore pool: each SKU's elasticity is drawn from a category distribution, $\varepsilon_{ii} \sim \mathcal N(\mu_{\text{own}}, \tau^2)$, with cross elasticities shrunk toward a small positive value. With Gaussian priors the posterior mode is ridge regression toward the prior mean:

$$\hat\theta_{\text{MAP}} = \Big(\tfrac{1}{\sigma^2}X^\top X + \Lambda\Big)^{-1}\Big(\tfrac{1}{\sigma^2}X^\top y + \Lambda \mu\Big)$$

where $\Lambda$ is the prior precision (zero for the controls, $1/\tau^2$ for the elasticities). A full hierarchical model (PyMC or Stan) learns $\mu$ and $\tau$ from all SKUs and regions together (Montgomery, 1997; Rossi, Allenby and McCulloch, 2005). Priors can also come from past studies, price tests, or a meta-analysis. Sign constraints (own < 0, cross ≥ 0) are a hard version of the same idea.

#### 4.2.3 Constrained portfolio price optimisation
Use the estimated matrix to predict units for any price vector, relative to a baseline forecast $q_{i0}$ at current prices $p_{0}$:

$$q_i(p) = q_{i0}\, \exp\Big(\sum_j \varepsilon_{ij} \log \frac{p_j}{p_{j0}}\Big)$$

and solve

$$\max_{p}\ \sum_{i \in \text{ours}} (\nu\, p_i - c_i)\, q_i(p) \quad \text{s.t.} \quad \sum_{i \in \text{ours}} g_i q_i(p) \ge 0.97\,V_0, \quad \text{share}(p) \ge S_0 - 2\,\text{pt}, \quad \frac{p_{4\text{pk}}}{400} \le 0.93\,\frac{p_{\text{bar}}}{100}, \quad p_i \in \mathcal P_i$$

where $\nu$ is net realisation as a share of MRP, $g_i$ grams per pack and $\mathcal P_i$ the allowed price points. Without constraints the first-order condition for SKU $i$ is the **portfolio Lerner rule**:

$$q_i + \sum_{k \in \text{ours}} (\nu p_k - c_k)\,\frac{\partial q_k}{\partial p_i} = 0$$

The cross terms are why portfolio pricing differs from pricing each SKU alone: raising the bar's price loses less profit than it seems if the lost bars come back as 4-packs. The recipe used in practice:
1. Solve the continuous problem with SQP (SciPy SLSQP) or an interior-point solver.
2. **Snap** to allowed price points by enumerating nearby combinations (a small mixed-integer problem; with more SKUs, use a MIP solver over a price grid).
3. Check guardrails again, keep a buffer, and send 2–3 scenarios to the business rather than one answer.

Guardrails are business choices, not model outputs: volume (factory utilisation, distributor economics), share (competitive position), price ladders (Section 4.2.4), maximum change per round, and MRP rules.

#### 4.2.4 Price ladders and price-pack architecture
A price ladder lists every pack in a range with its MRP, grams and **₹ per gram**, indexed to the core pack:

| Pack | MRP | Grams | ₹/g | Index vs bar | Rule of thumb |
|---|---|---|---|---|---|
| mini | ₹10 | 25 | 0.400 | 100 | LUP may carry a per-gram premium, capped (the demo uses ≤ +20%) |
| bar | ₹40 | 100 | 0.400 | 100 | the anchor |
| 4-pack | ₹129 | 400 | 0.323 | 81 | bigger pack cheaper per gram, but not so cheap that kiranas split it |
| economy bar | ₹30 | 100 | 0.300 | 75 | separate brand, clear gap below |

(Illustrative; these are the demo's post-optimisation prices.) Gaps that are too small make packs interchangeable and invite trade-down; gaps that are too large leave a hole for a competitor. In India, LUP packs often sit at or even below the core pack per gram, because the price point matters more than ₹/g for the shopper buying for today.

#### 4.2.5 Grammage vs price for LUP packs
At a fixed price point, consumers respond to grams much less than to price. Model units as

$$\log q_{rt} = \alpha_r + \delta_t + \gamma \log g_{rt} + \beta\,\mathbb 1[\text{price} \ne \text{price point}]_{rt} + u_{rt}$$

with region and week fixed effects (two-way FE / difference-in-differences). Past grammage changes rolled out at different times across regions identify $\gamma$. A pilot at ₹12 in a few regions identifies $\beta$, which includes both the smooth price effect and the **price-point penalty**: change is harder to give, the pack falls out of the "₹10 shelf" in the shopper's head and in the kirana's hanging strip. The naive alternative, "consumers respond only to ₹ per gram with the usual elasticity", treats 12% fewer grams like a 13.6% price increase and gets both effects wrong.

Two cautions. Units holding up after a downsize is not the same as consumers being happy: **tonnes** fall even when units do not, and repeated downsizing damages trust and invites regulatory and media attention. And the ladder must still hold after the change.

#### 4.2.6 Brand switching and cannibalisation
Cross elasticities give **diversion ratios**: of the units SKU $i$ loses when its price rises, the share that goes to SKU $j$:

$$D_{ij} = -\frac{\partial q_j / \partial p_i}{\partial q_i / \partial p_i} = -\frac{\varepsilon_{ji}\, q_j}{\varepsilon_{ii}\, q_i}$$

Multiply by grams for tonnes. Summed over your own SKUs it is the share **kept in the portfolio**; the rest goes to named competitors or leaves the measured category (regional brands, loose product, using less). Run in reverse, it is the **cannibalisation rate** of a price cut or a new pack: what share of the gain came from your own SKUs. Household panels give the same quantity directly from brand-switching matrices (who bought what before and after), which is a useful check on the regression.

#### Why this stack won
A controlled log-log system is transparent (each coefficient is an elasticity a sales head can argue with), fits on the aggregated, delayed data FMCG actually has, and gives the cross elasticities that portfolio decisions need. Bayesian pooling makes it usable on short or noisy histories. The optimisation layer turns elasticities into price lists that respect what the business cannot change: price points, ladders, volume and share. The same matrix answers PPA, switching and cannibalisation questions, so one model serves the whole RGM conversation.

### 4.3 Where it's heading (2025–2026)
- **Hierarchical Bayesian elasticity at scale.** SKU × region × channel elasticities in PyMC / Stan with partial pooling, with priors updated from every price test. Posterior uncertainty is carried into the optimiser (optimise expected profit, or a lower quantile).
- **Causal ML for elasticity.** Double ML and orthogonal learners with GBDT controls when there are many confounders (outlet-level DMS data, quick-commerce feeds). See [../../ecommerce-ml/06_pricing_and_discounts/](../../ecommerce-ml/06_pricing_and_discounts/).
- **Channel-specific pricing.** Modern trade, e-commerce and quick commerce have different elasticities and pack needs (combo packs, larger sizes) from general trade, and their daily data allows faster testing.
- **Pass-through of tax and cost changes.** India's September 2025 GST rationalisation cut rates on many personal-care and food items. For LUP packs the price point cannot drop by a few paise, so the benefit is passed through grams. The grammage model in 4.2.5 runs in both directions.
- **RGM platforms and copilots.** Price, promo and PPA scenarios in one tool, with LLM assistants that explain scenarios in plain language. The elasticity estimation and the constrained optimisation stay numeric and auditable.

---

## 5. Worked example

Run `python3 price_elasticity_ppa.py`. The data has 4 SKUs × 10 regions × 156 weeks. List prices rise twice (about 7% and 6%) for every SKU, rolled out region by region. Weighted distribution grows from about 62% to 77%. Promotions cut the price 10–20% and add display (+0.45 log lift), and run in 45% of region-weeks around Diwali against 7% otherwise. The true elasticity matrix is known. Actual output:

```
Part 1: own and cross price elasticity, 4 SKUs x 10 regions x 156 weeks (6240 rows)
  corr(log own price, promo flag) = -0.64;  corr(log own price, log distribution) = +0.28  (averaged over SKUs)
  Own-price elasticity by estimator:
                   true  naive log-log  +promo+season  +distribution  full (+cross)  s.e.
  GlowSoap 100g    -1.8          -2.25          -0.33          -0.92          -1.82  0.06
  GlowSoap 4x100g  -2.4          -2.95          -0.42          -1.79          -2.49  0.07
  PureSoap 100g    -1.3          -1.76           0.38          -0.79          -1.23  0.07
  RivalSoap 100g   -2.0          -2.40          -0.06          -1.11          -1.93  0.07
  Full-model elasticity matrix (row = demand of, column = price of); truth in brackets:
                              Glow           Glow4            Pure           Rival
  GlowSoap 100g      -1.82 (-1.80)   +0.20 (+0.25)   +0.36 (+0.35)   +0.55 (+0.55)
  GlowSoap 4x100g    +0.65 (+0.60)   -2.49 (-2.40)   +0.11 (+0.10)   +0.28 (+0.25)
  PureSoap 100g      +0.30 (+0.35)   +0.05 (+0.05)   -1.23 (-1.30)   +0.22 (+0.30)
  RivalSoap 100g     +0.47 (+0.50)   +0.17 (+0.15)   +0.27 (+0.25)   -1.93 (-2.00)
  Short history (52 weeks x 3 regions = 156 rows per SKU). Priors: own N(-2.0, 0.6^2), cross N(+0.2, 0.2^2)
  estimator                          RMSE all 16  RMSE own (4)  RMSE cross (12)  max abs error
  OLS, full model                          0.270         0.498            0.121           0.71
  Bayesian MAP, category priors            0.169         0.282            0.108           0.45
  [ref] OLS, 3 years x 10 regions          0.047         0.069            0.038           0.09

Part 2: constrained price optimisation for our 3 SKUs (RivalSoap held at Rs 36)
  unit costs up 10%. Objective: gross profit = (0.70 x MRP - unit cost) x units, per year
  guardrails: our tonnes >= 97% of today, volume share drop <= 2 pt, 4-pack Rs/g <= 93% of the bar,
  PureSoap <= 75% of GlowSoap, price change -8%..+16%, MRPs on allowed price points (bars end in 0/2/5/8, 4-pack in 5/9)
  plan                              Glow  Glow4  Pure  true GP Rs cr  vs today   tonnes  vol share  guardrails met (truth)
  current prices                    38.0  139.0  26.0           21.6     +0.0%    +0.0%    +0.00pt  yes
  naive own elasticities            38.0  135.0  28.0           22.4     +3.5%    -0.5%    -0.39pt  yes
  +promo+season own elasticities    42.0  155.0  30.0           25.1    +16.1%   -12.7%    -5.08pt  NO: volume, share
  controlled, own only              40.0  129.0  28.0           22.7     +4.9%    -0.9%    -0.86pt  yes
  full matrix, SLSQP (unsnapped)    41.5  127.9  30.2           23.9    +10.5%    -3.6%    -2.20pt  NO: volume, share
  full matrix + price points        40.0  129.0  30.0           23.5     +8.7%    -2.3%    -1.52pt  yes
  oracle (true matrix)              40.0  129.0  30.0           23.5     +8.7%    -2.3%    -1.52pt  yes

Part 3: GlowSoap mini, Rs 10 / 25g. Soap-noodle cost per gram +27%. Raise the price or cut grams?
  two-way FE on 1040 region-weeks (staggered 28g->25g downsizing, Rs 12 pilot in 2 regions):
    grammage elasticity of units  est +0.30 (se 0.07)   true +0.35
    Rs 10 -> Rs 12 effect on log units  est -0.43 (se 0.01)   true -0.44   (a 'smooth' elasticity of -1.4 alone would give -0.26)
    naive rule: units respond only to Rs/g, with the bar's elasticity -1.8
  option                  Rs/g  vs bar   units  tonnes  GP naive   GP est  GP true  ladder
  absorb: Rs 10 / 25g    0.400     +0%     +0%     +0%     1.00x    1.00x    1.00x      ok
  raise: Rs 12 / 25g     0.480    +20%    -35%    -35%     1.37x    1.23x    1.23x      ok
  shrink: Rs 10 / 22g    0.455    +14%     -4%    -16%     1.09x    1.32x    1.31x      ok
  shrink: Rs 10 / 20g    0.500    +25%     -8%    -26%     1.08x    1.51x    1.49x  breaks
  units and tonnes are true changes; GP columns = gross profit relative to 'absorb', as predicted by the naive
  Rs/g rule, by the estimated model, and in truth. Ladder rule: the mini may cost at most 20% more per gram
  than the 100g bar (Rs 40 after Part 2 -> Rs 0.400/g)

Part 4: brand switching and cannibalisation implied by the elasticity matrix
  GlowSoap +10%, true           : GlowSoap loses 175 t; of that  35% stays with us (4-pack, PureSoap),  28% goes to RivalSoap,  37% leaves (other brands / loose / less use)
  GlowSoap +10%, full model     : GlowSoap loses 177 t; of that  34% stays with us (4-pack, PureSoap),  26% goes to RivalSoap,  40% leaves (other brands / loose / less use)
  GlowSoap +10%, own-only model : GlowSoap loses 177 t; of that   0% stays with us (4-pack, PureSoap),   0% goes to RivalSoap, 100% leaves (other brands / loose / less use)

  PureSoap -10%, true           : PureSoap +123 t, cannibalised from GlowSoap + 4-pack  38%, net portfolio +76 t; predicted GP change Rs -1.5 cr (true Rs -1.5 cr)
  PureSoap -10%, full model     : PureSoap +115 t, cannibalised from GlowSoap + 4-pack  42%, net portfolio +67 t; predicted GP change Rs -1.5 cr (true Rs -1.5 cr)
  PureSoap -10%, own-only model : PureSoap +115 t, cannibalised from GlowSoap + 4-pack   0%, net portfolio +115 t; predicted GP change Rs -1.0 cr (true Rs -1.5 cr)
```

### How to read it
- **Naive log-log overstates elasticity by about 25%** (−2.25 against −1.8 for GlowSoap). Price cuts sit in promo weeks with display and in Diwali weeks, so their lift is credited to price.
- **Fixing one bias makes it worse.** Adding promo and season controls removes the promo weeks' variation. What is left is mostly the list-price increases, which happened while distribution was growing and while every other soap was also taking price. The estimate collapses toward zero, and PureSoap even turns positive. Adding distribution helps (−0.92), and only adding the cross prices recovers the truth (−1.82 ± 0.06). Every cell of the 4×4 matrix is within 0.09 of the truth.
- **Short histories need priors.** With one year in three regions, OLS own elasticities are off by 0.5 on average. Category priors cut the error by about 40%. Priors help most where the data is weakest (own elasticities driven by few list-price changes).
- **Pricing.** Costs are up 10%. The naive (too elastic) model is afraid of volume loss and takes almost no price on the bar: +3.5% gross profit. The "+promo+season" model thinks demand is nearly inelastic and raises everything by 10–15%. It earns the most on paper but loses 12.7% of tonnes and 5 points of share, breaking both guardrails. Own-only elasticities do better (+4.9%) but miss that volume lost by the bar is partly caught by the 4-pack and PureSoap.
- **The full matrix matches the oracle** (+8.7%): take price on GlowSoap (₹38 → ₹40) and PureSoap (₹26 → ₹30), and **cut the 4-pack from ₹139 to ₹129** to hold tonnes. The value pack is very elastic and carries 400g per unit, so it is the cheapest way to buy back volume. This is a PPA decision, not a single-SKU one.
- **Price points cost money and buy safety.** The continuous SLSQP optimum earns +10.5% under the model, but sits exactly on the guardrails, so the small estimation error tips it over in truth. Snapping to real MRPs and re-checking the constraints lands inside them.
- **LUP pack.** The ₹12 pilot loses 35% of units, much more than a smooth −1.4 elasticity predicts, because of the price-point penalty. Units barely react to grams (γ ≈ 0.3). The naive ₹/g rule picks ₹12 (1.37× predicted, 1.23× real). The estimated model picks the 22g pack, which earns 1.31× in truth and keeps the ladder. The 20g pack earns more but loses 26% of tonnes and breaks the ladder cap. Look at the tonnes column: shrinking keeps units but not grams sold.
- **Switching.** Of the tonnes GlowSoap loses after a 10% rise, about a third stays in our portfolio, a quarter goes to RivalSoap, and the rest leaves the measured category. An own-only model cannot say any of this. For a 10% cut on PureSoap, about 40% of its gain is cannibalised from GlowSoap and the 4-pack, so the own-only model understates the profit loss by a third (₹−1.0 crore vs ₹−1.5 crore real).

---

## 6. Evaluation

### 6.1 Offline
| Check | How |
|---|---|
| Recover a known effect | simulate data with known elasticities using your real price, promo and distribution history, as in the demo |
| Holdout by time | fit on two years, predict the next quarter's units at the actual prices; compare WAPE with a model without price |
| Back-test past price increases | predict the volume impact of the last 3–5 increases with data before each, compare with what happened |
| Stability | estimates should not swing when you add a month of data or drop one region |
| Signs and sizes | own negative, cross positive and smaller; compare with priors and meta-analysis ranges |
| Variation check | how much list-price variation remains after the controls; without staggered changes the estimate is weak |
| Panel cross-check | diversion from the model vs brand-switching matrices from household panel data |

### 6.2 In market
- **Price tests by region or town.** Take the increase in matched test towns first, keep control towns, read the difference with difference-in-differences or synthetic control (module 08, decision science and experiments, in this series).
- **Read offtake, not primary.** Primary sales move with loading before the increase. Use secondary or audit data for at least 8–12 weeks.
- **Metrics:** volume and value share, tonnes, gross profit, distribution (a price increase can lose outlets), rate of sale per outlet.
- **Guardrails:** competitor reaction, trade complaints about margin, consumer complaints about grammage.

### 6.3 Why offline and in-market disagree
- **Competitors respond.** The model holds the rival's price fixed. If RivalSoap follows your increase, you lose much less volume; if it holds and promotes, you lose more.
- **Short-run vs long-run.** Promotional and short-term elasticities exceed the long-run response to a permanent list-price change (Bijmolt et al., 2005).
- **Channel pipeline.** Old-MRP stock sells for weeks after an increase, so the first month looks better than the steady state.
- **Reference prices.** A price increase lowers demand at first, then consumers adapt. A sequence of small increases is read differently from one large one.
- **Cross-elasticity extrapolation.** The model was fit on ±15% moves. A new ₹5 pack or a 30% cut is outside the data; use a discrete-choice model or a test.

---

## 7. Production notes
- **Cadence.** Re-estimate elasticities quarterly, or before every price increase round. Price scenarios run on demand when finance brings a cost update.
- **Grain.** Elasticities by brand × pack × region cluster × channel, pooled hierarchically. Decisions are made at MRP × pack × state (MRP is printed nationally or by zone, so the optimiser's output is coarse).
- **Inputs from other teams.** The baseline volume comes from the demand forecast ([../02_demand_forecasting/](../02_demand_forecasting/)), costs from finance, promo plans from trade marketing ([../04_trade_promotion_optimization/](../04_trade_promotion_optimization/)).
- **Implementation lag.** New MRPs need new printed packaging and a channel transition. Plan 6–10 weeks ahead and model the transition.
- **Governance.** Every price change logs its reason (cost, tax, competition, test). That log is what lets the next estimation separate cause from coincidence.
- **Explainability.** Show the sales head a waterfall: price effect, volume loss, recaptured by our other packs, lost to competitors, net gross profit. Nobody signs off a price list from a black box.
- **Monitoring.** Track post-increase volume against the model's prediction by region. Large misses usually mean a competitor reaction or a distribution loss, not a wrong elasticity.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Regressing units on average price alone | promo, festive, distribution and category inflation biases; sign of the error unknown | full controls, cross prices, region FE |
| Adding only a promo flag | removes the bias that hid the others; estimate collapses toward zero | control distribution and competitor prices too |
| Ignoring cross elasticities | over-states volume lost from the portfolio; misses cannibalisation | estimate the matrix for close substitutes |
| Too many cross prices | unidentified, noisy, wrong signs | short list from switching data, priors, sign constraints |
| Fitting on primary sales | channel loading before increases looks like elasticity | secondary sales or consumer offtake |
| Unconstrained optimum | lands on the edge of the data or breaks business rules | volume, share, ladder, price points, max change |
| Continuous price output | ₹41.47 is not an MRP | snap to price points, re-check guardrails |
| Treating grams like price | over-estimates volume loss from downsizing, under-estimates the price-point penalty | separate grammage and price-point effects; test |
| Judging downsizing by units | tonnes and consumer value fall silently | report tonnes and ₹/g; ladder caps |
| Ignoring competitor reaction | in-market volume differs from plan | scenario with rival follow / no follow |
| Constant elasticity far from the data | large moves extrapolate the log-log shape | bound price changes; discrete-choice model or test for new packs |
| Short-term promo elasticity used for list price | over-estimates volume loss of a permanent increase | estimate list-price changes separately from TPRs |

---

## 9. Interview questions

**1. You regress log sales on log price and get −3.5 for a shampoo. Do you believe it?**
Probably not. Price cuts in the data are mostly promotions with display and feature, often in festive weeks, so the display and seasonal lift is credited to price. Separate list-price changes from promo, control for promo support, seasonality and distribution, and include competitor prices. Then check against a price test.

**2. Why can adding a promo control make the elasticity estimate worse?**
Because biases can cancel. Promotions push the naive estimate down (too elastic); distribution growth and category-wide inflation push it toward zero. Remove only the promo bias and the remaining variation is list-price increases that coincide with distribution growth and competitor increases, so the estimate collapses toward zero. You need all the main controls together.

**3. Costs went up 10%. How would you decide which SKUs take price?**
Estimate the own and cross elasticity matrix, forecast baseline volume, then solve a constrained optimisation: maximise gross profit subject to volume and share guardrails, ladder rules and price points. Take price where demand is less elastic and where lost volume is recaptured by our other packs; use the elastic value pack to hold volume. Present 2–3 scenarios with the volume and share cost of each, and test in a few regions first.

**4. Derive the optimal price for one SKU with constant elasticity.**
Profit $(p - c)Ap^{\varepsilon}$. Setting the derivative to zero gives $p^\* = c\,\varepsilon/(1+\varepsilon)$, or markup $(p-c)/p = -1/\varepsilon$. With $\varepsilon = -2$ and cost ₹20, $p^\* = ₹40$. It needs $\varepsilon < -1$. With net realisation $\nu$ of MRP, replace $c$ by $c/\nu$.

**5. What is a diversion ratio and why does it matter?**
Of the units SKU $i$ loses when its price rises, the share that goes to SKU $j$: $D_{ij} = -\varepsilon_{ji}q_j/(\varepsilon_{ii}q_i)$. Summed over your own SKUs it tells you how much of the loss you keep. High internal diversion means a price increase costs the portfolio less than it costs the SKU.

**6. Raise a ₹10 pack to ₹12, or cut the grams?**
At a price point, consumers react much more to price than to grams, and breaking the point adds a penalty (change, shelf, habit). So a grammage cut usually loses fewer units. But tonnes fall, the ₹/g ladder moves, and repeated downsizing hurts trust. Estimate the grammage effect from past staggered changes and the price-point effect from a pilot, check the ladder, and decide on gross profit with a tonnes guardrail.

**7. What is a price ladder? What makes a good one?**
The list of packs with MRP, grams and ₹/g indexed to the core pack. Bigger packs should generally be cheaper per gram, with gaps large enough to matter and small enough not to push consumers to trade down or let kiranas split multipacks. Separate brands need a clear gap between them. LUP packs may carry a capped per-gram premium.

**8. A new ₹5 pack sold 2 crore units in its first quarter. Is it a success?**
Ask how much was cannibalised. Use the panel (did buyers come from our ₹10 pack or from competitors and new households?) or the cross elasticity / test-and-control towns. Compare incremental gross profit, not units, and account for distribution gains that came with the launch.

**9. Why use Bayesian priors for elasticities?**
Most SKU × region series have little price variation, so OLS estimates are noisy and sometimes have the wrong sign. Priors (from the category, past studies or tests) shrink noisy estimates toward sensible values and stabilise the optimiser, which otherwise chases noise. A hierarchical model learns how much to pool from the data.

**10. Your optimiser recommends a 25% price increase on one SKU. What do you do?**
Distrust it. Check whether the elasticity is near zero (biased or poorly identified), whether the move is far outside the historical price range, and whether competitor reaction is ignored. Cap the change per round, use a non-constant-elasticity model near the edges, and test.

**11. How would you measure the effect of a price increase after rolling it out?**
Use towns or regions that took it later as controls (difference-in-differences or synthetic control), on secondary or offtake data, over 8–12 weeks to get past channel loading and old-MRP stock. Read volume, share, distribution and gross profit, and check competitor prices in the same window.

**12. Volume is down 4% but value is up 2%. What happened?**
Price and mix. Decompose value growth into price (like-for-like price change), volume and mix (shift between packs and brands). A price increase with volume loss within the elasticity range is expected; a shift toward cheaper packs shows up as negative mix. The decomposition is covered in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/).

---

## 10. References
- Bijmolt, T. H. A., van Heerde, H. J. and Pieters, R. G. M. "New Empirical Generalizations on the Determinants of Price Elasticity." *Journal of Marketing Research*, 2005.
- Tellis, G. J. "The Price Elasticity of Selective Demand: A Meta-Analysis of Econometric Models of Sales." *Journal of Marketing Research*, 1988.
- Hanssens, D. M., Parsons, L. J. and Schultz, R. L. *Market Response Models: Econometric and Time Series Analysis.* 2nd ed., Kluwer, 2001.
- Blattberg, R. C. and Neslin, S. A. *Sales Promotion: Concepts, Methods, and Strategies.* Prentice Hall, 1990.
- van Heerde, H. J., Leeflang, P. S. H. and Wittink, D. R. "Decomposing the Sales Promotion Bump with Store Data." *Marketing Science*, 2004.
- Deaton, A. and Muellbauer, J. "An Almost Ideal Demand System." *American Economic Review*, 1980.
- Berry, S., Levinsohn, J. and Pakes, A. "Automobile Prices in Market Equilibrium." *Econometrica*, 1995.
- Nevo, A. "A Practitioner's Guide to Estimation of Random-Coefficients Logit Models of Demand." *Journal of Economics & Management Strategy*, 2000.
- Train, K. *Discrete Choice Methods with Simulation.* 2nd ed., Cambridge University Press, 2009.
- Montgomery, A. L. "Creating Micro-Marketing Pricing Strategies Using Supermarket Scanner Data." *Marketing Science*, 1997.
- Rossi, P. E., Allenby, G. M. and McCulloch, R. *Bayesian Statistics and Marketing.* Wiley, 2005.
- Çakır, M. and Balagtas, J. V. "Consumer Response to Package Downsizing: Evidence from the Chicago Ready-to-Eat Cereal Market." *American Journal of Agricultural Economics*, 2014.
- Thomas, M. and Morwitz, V. "Penny Wise and Pound Foolish: The Left-Digit Effect in Price Cognition." *Journal of Consumer Research*, 2005.
- Prahalad, C. K. *The Fortune at the Bottom of the Pyramid.* Wharton School Publishing, 2004 (sachets and low unit price packs).
- Angrist, J. D. and Pischke, J.-S. *Mostly Harmless Econometrics.* Princeton University Press, 2009 (omitted variable bias, difference-in-differences).
- Virtanen, P. et al. "SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python." *Nature Methods*, 2020 (SLSQP in `scipy.optimize`).
- PyMC: https://www.pymc.io and Stan: https://mc-stan.org (hierarchical Bayesian elasticity models).
