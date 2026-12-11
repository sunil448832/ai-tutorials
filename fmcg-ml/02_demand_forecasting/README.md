# 02 · Demand Forecasting and S&OP

An FMCG company makes soap, shampoo and biscuits weeks before anyone buys them. The forecast decides what the factories make, what each depot holds, how much stock distributors carry into Diwali, and how much palm oil and packaging to buy. This tutorial covers how teams build that forecast today: **one global ML model over every SKU × depot series (LightGBM-style GBDT, or the Poisson GLM used in the demo) with lag, promo, price, festival and seasonality features; stock-out masking so the model learns demand rather than censored sales; Croston, SBA and TSB for intermittent SKUs; hierarchical reconciliation with MinT; and the monthly S&OP consensus process, measured with bias and forecast value add (FVA).** Seasonal naive ("same week last year") and the moving average built into most ERP systems appear only as baselines.

Related notes: primary, secondary and tertiary sales, and why distributor loading is not demand, are in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/). The causal price elasticity behind the price feature is in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/), and promo baselines, pantry loading and promo ROI are in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/). Media effects (the TV campaign in Part 3 of the demo) are in [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/). Turning forecast error into safety stock and production plans is [../07_supply_chain_inventory/](../07_supply_chain_inventory/). The online-retail version, with a from-scratch GBDT, deep global models, foundation models and conformal P90s, is [../../ecommerce-ml/05_demand_forecasting/](../../ecommerce-ml/05_demand_forecasting/). Tree boosting maths: [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/). Metric basics: [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [fmcg_demand_forecasting.py](fmcg_demand_forecasting.py): synthetic weekly demand for 16 SKUs (soap, shampoo, talc, biscuits) × 6 depots (urban and rural) over 4 years, with summer and winter seasonality, a Diwali week that moves every year, trade promos with a post-promo dip, list-price increases, a rural monsoon dip and depot stock-outs that censor sales. It fits a **global Poisson GLM (IRLS, from scratch)** on raw and on stock-out-masked sales and compares both with seasonal naive and a 12-week moving average on lag-4 WAPE and bias; checks that the GLM recovers the true promo, price and Diwali effects; reconciles 123 series with **bottom-up vs MinT-shrink**; measures **FVA** of sales and marketing overrides; and compares **SES, Croston, SBA and TSB** on intermittent SKUs being phased out. NumPy only, about 1 s.

---

## 1. The business problem

### Where it shows up
- **Monthly S&OP (sales and operations planning).** Sales, marketing, finance and supply agree one number per SKU for the next 3–18 months. Everything downstream plans from it.
- **Production planning.** Factories plan lines and changeovers per SKU × plant × week, usually with the next 4–8 weeks frozen. A forecast that changes inside the frozen window is useless.
- **Depot and distributor replenishment.** How much each carrying-and-forwarding (C&F) depot holds, and what each distributor should order. This is where stock-outs and expiry happen.
- **Festive build-up.** Diwali gift packs, biscuits and soaps need production weeks before the festival. Getting the peak wrong costs either the season or a pile of gift tins in January.
- **Procurement.** Palm oil, wheat flour, sugar, laminates and cartons are bought months ahead on category-level forecasts.
- **Launches and phase-outs.** New packs, new price points and the old SKUs they replace.

### Why it matters in India
- **The company sees primary sales, not consumer demand.** It invoices distributors, who sell to kiranas, who sell to consumers. Distributors load stock at month and quarter end and before known price increases. Forecasting primary invoices directly bakes those loading spikes into the plan. Most mature teams forecast **secondary sales** (distributor to retailer, from the distributor management system, DMS) and derive primary from it plus the target distributor stock.
- **Festivals move.** Diwali falls anywhere from late October to mid November, so "same week last year" puts the peak in the wrong week. Regional festivals (Onam, Durga Puja, Pongal, Eid) and wedding seasons move too.
- **Seasonality is strong and category-specific.** Talc, deodorants and beverages peak in summer. Cold creams and biscuits peak in winter and the festive season. Rural demand follows the monsoon and the harvest.
- **Prices change often.** Commodity inflation drives several price increases a year, plus grammage cuts on low-unit-price packs. A forecast that ignores the price plan misses the volume dip that follows.
- **Long tail.** Premium variants in rural depots and slow regional SKUs sell a few cases a month. Many SKU × depot series are intermittent.
- **Stock-outs are common in peaks.** Depots and distributors run out during Diwali and big promos, exactly when demand is highest. Sales in those weeks understate demand.

### The money metric
The forecast is an input. What the business pays for is the stock decision made with it (business numbers here are illustrative):

| Metric | What it measures |
|---|---|
| Case fill rate / OTIF to distributors | share of ordered cases delivered on time and in full |
| Out-of-stock rate and lost sales | demand that went to a competitor's pack on the kirana shelf |
| Inventory days (depot + distributor) | working capital tied up; a few days on a ₹10,000 crore business is hundreds of crore |
| Expiry, damage and liquidation | biscuits and some foods have a short shelf life; unsold gift packs are discounted after Diwali |
| Production adherence and changeovers | how often the frozen plan had to be broken |
| Forecast accuracy and bias at lag | the planning KPI reported every month (Section 6) |

Under-forecasting loses sales and shelf space. Over-forecasting ties up cash and creates expiry. That trade-off is why bias matters as much as accuracy.

---

## 2. Problem formulation

**Task.** For each SKU $i$, depot $d$ and forecast origin $T$, predict demand $y_{i,d,T+h}$ for the weeks or months ahead. In FMCG the forecast is judged **at a lag**: the lag-$h$ forecast for week $t$ is the one made at $t-h$. The S&OP freeze sets the lag that matters, so the demo uses lag 4 (forecast made 4 weeks before the week happens).

**Reading lags.** Lag is counted per target period: lag = target period − origin. Every planning cycle produces a forecast for the whole horizon, so each target gets forecast several times, once at each lag. Monthly example:

| Origin ↓ / Target → | Jan | Feb | Mar |
|---|---|---|---|
| Oct | lag 3 | lag 4 | lag 5 |
| Nov | lag 2 | **lag 3** | lag 4 |
| Dec | lag 1 | lag 2 | **lag 3** |

Reading across a row gives one cycle's plan: in October you forecast Jan–Jul using only data up to October. Fixing a lag means reading one diagonal. For lag 3, each month is scored on the forecast made 3 months before it (Oct→Jan, Nov→Feb, Dec→Mar).

*Analogy.* A bakery's flour supplier needs 3 months' notice. Each month the owner writes estimates for the next several months. Only the month 3 ahead goes in ink, because that order is placed today. The later months stay in pencil and get rewritten next month with newer sales. In October, Jan is inked and Feb is a pencil guess (110 bags). In November, a wedding order arrives and Feb is inked at 130. At year end you judge the owner on the inked numbers, which bought the flour, not on the October pencil guess for Feb, which nobody acted on. That is lag-3 accuracy. The ink is the frozen S&OP window, the pencil is the provisional part of the plan, and the lag to score is the gap between making a forecast and locking the decision it drives. Decisions with longer lead times (imported materials, capacity, seasonal builds) commit further ahead, so they are also scored at longer lags (see the table below).

*What this means for features.* At lag 4, the forecast for week $t$ is made at $t-4$. Weeks $t-3 \dots t-1$ have not happened yet, so every input must come from week $t-4$ or earlier. This is why the scale $s$ below uses weeks $t-15 \dots t-4$. A backtest recreates this by rolling the origin forward one period at a time and keeping only the lag-$h$ forecast from each origin.

**Grain and horizon depend on the decision:**

| Decision | Grain | Horizon | Lag that matters |
|---|---|---|---|
| Depot replenishment | SKU × depot × week | 1–4 weeks | 1–2 weeks |
| Production plan | SKU × plant × week | 4–13 weeks | the frozen window (4–8 weeks) |
| Procurement | category or material × month | 3–9 months | 2–3 months |
| Annual operating plan, finance | brand × region × month | 12–18 months | quarterly |

**The model.** A global model treats all series as samples of one demand function. The demo uses a Poisson GLM with a log link and a per-series scale offset:

$$\log \mu_{i,d,t} = \log s_{i,d,t} + \mathbf x_{i,d,t}^\top \boldsymbol\beta, \qquad y_{i,d,t} \sim \text{Poisson}(\mu_{i,d,t})$$

where $s_{i,d,t}$ is the recent "clean" level of the series (mean sales over weeks $t-15 \dots t-4$ that had no promo, no Diwali and no stock-out), and $\mathbf x$ holds promo depth, price change, Diwali flags, seasonality and lag ratios. Coefficients are log uplifts: a promo coefficient of 3.5 means a 20% discount multiplies demand by $e^{0.7} \approx 2.0$. A GBDT replaces $\mathbf x^\top\boldsymbol\beta$ with a sum of trees and finds interactions by itself; the offset and the Poisson loss stay the same.

**The label and its traps.**
- **Sales are censored demand.** When the depot is out of stock, observed sales $s_t = \min(y_t, \text{available}_t)$. Training on $s_t$ teaches the model that peaks are smaller than they are. Section 4.2.2 shows the fixes.
- **Primary is not demand.** Model secondary sales or offtake. Treat distributor loading as a separate, explainable adjustment.
- **Promo and price are plans, not facts.** At forecast time you know the planned promo calendar and price list. Use the version that existed at the origin, not the final one.
- **The hierarchy must add up.** Finance plans by brand × region, supply plans by SKU × depot. If the two forecasts disagree, two plans get made.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `secondary_sales` (DMS) | distributor, outlet, SKU, invoice date, cases, value, scheme applied |
| `primary_sales` (ERP) | depot, distributor, SKU, invoice date, cases, value |
| `depot_inventory` | depot, SKU, date, closing stock, in transit (for stock-out flags) |
| `distributor_stock` | distributor, SKU, week, closing stock (days of cover) |
| `promo_calendar` (TPM system) | SKU, region, start, end, scheme type, depth, version date |
| `price_list` | SKU, region, effective date, MRP, grammage |
| `event_calendar` | date, festival, region (Diwali, Durga Puja, Onam, Eid, Pongal), wedding season |
| `weather` | district, week, rainfall vs normal (monsoon), temperature |
| `retail_audit` / `eB2B_orders` | category offtake and share, daily retailer orders where an ordering app exists |

### Feature families
| Family | Examples | Note |
|---|---|---|
| Scale | clean mean of the last 12 weeks ending at the origin | the offset; lets one model serve 50-case and 5,000-case series |
| Lags | lag-4 ratio to scale, same week last year | smallest lag ≥ forecast lag |
| Pooled lags | depot-level lag ratio over all SKUs ("depot pulse") | borrows strength; a region-wide slowdown shows here first |
| Promo plan | depth, scheme type, last week's depth (post-promo dip) | known future, from the plan version at the origin |
| Price | log list price vs the scale window, grammage change | elasticity comes from [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/) |
| Festivals | pre-Diwali, Diwali week, post-Diwali, by category | aligned to the actual date each year, not week of year |
| Seasonality | Fourier terms by category, rural × monsoon | summer talc, winter biscuits, monsoon rural dip |
| Static | category, brand, pack size, price point (₹5, ₹10), urban/rural depot | needed for new SKUs |
| Availability | stock-out flag, days of cover | used to mask the target and the scale |

---

## 4. Models

### 4.1 Baseline
**Seasonal naive** forecasts last year's same week: $\hat y_{t} = y_{t-52}$. It captures yearly seasonality and nothing else. In FMCG it breaks in three predictable ways: Diwali moves (last year's spike lands in the wrong week), promos do not repeat on the same weeks, and price increases are ignored. The **12-week moving average** (often the ERP default) is smoother but lags every peak and trough. **ETS / Holt-Winters** per series improves on both but still cannot use the promo plan or the festival date. These are the numbers any model must beat at the lag the business uses.

### 4.2 Current industry approach

#### 4.2.1 One global model over all series
Since the M5 competition (Makridakis et al., 2022), the default is one model trained on every SKU × location series, usually LightGBM with a Poisson or Tweedie objective. It learns promo, price and festival effects from hundreds of series at once, which no single series has enough history for. The demo uses a Poisson GLM instead of trees so you can read the coefficients and check them against the truth. It is fitted by Newton / IRLS with a ridge penalty $\lambda$:

$$\boldsymbol\beta \leftarrow \boldsymbol\beta + (X^\top W X + \lambda I)^{-1}\big(X^\top(\mathbf y - \boldsymbol\mu) - \lambda\boldsymbol\beta\big), \qquad W = \mathrm{diag}(\boldsymbol\mu)$$

Two details make a global model work:
- **Scale offset on clean weeks.** Divide out the series level so the model learns multiplicative effects. Compute the level on weeks without promos, festivals or stock-outs, or the level itself carries last month's promo.
- **Features relative to the scale window.** Price and seasonality enter as the difference between the target week and the weeks the scale was computed on. A 6% price rise since then is $\Delta \log p = 0.058$.

#### 4.2.2 Stock-outs and censored demand
Three ways to stop the model learning stock-outs as low demand, from simplest to most principled:
1. **Mask.** Drop stock-out weeks from the training target and from the scale and lag features. Needs a reliable stock-out flag (closing stock = 0, or sales = available stock). This is what the demo does.
2. **Impute ("unconstrained demand").** Replace censored weeks with $\max(s_t, \hat\mu_t)$ from a model, then train as usual. Useful for aggregates, where almost every week contains some stocked-out SKU (the demo uses it for the upper levels of the hierarchy).
3. **Censored likelihood.** Keep the week but change its likelihood contribution from $P(Y = s_t)$ to $P(Y \ge s_t)$:

$$\ell(\boldsymbol\beta) = \sum_{t \notin C} \log p(s_t \mid \mu_t) + \sum_{t \in C} \log\big(1 - F(s_t - 1 \mid \mu_t)\big)$$

where $C$ is the set of stock-out weeks and $F$ the Poisson or negative binomial CDF. This is the Tobit idea applied to counts (Conrad, 1976, estimated Poisson demand from censored sales).

#### 4.2.3 Intermittent SKUs: Croston, SBA, TSB
When most weeks are zero, smoothing the series directly mixes "how often" with "how much". **Croston** smooths the non-zero size $z$ and the interval between demands $p$ separately, updating only in weeks with demand, and forecasts $\hat y = \hat z / \hat p$. It is biased upward, so **SBA** (Syntetos and Boylan, 2005) multiplies by $(1 - \alpha/2)$. Both share a flaw: when a SKU stops selling, nothing updates, and the forecast stays at its old level for ever. **TSB** (Teunter, Syntetos and Babai, 2011) smooths the demand probability $\pi$ every week and the size only on demand weeks:

$$\pi_t = \pi_{t-1} + \beta(\mathbb 1[y_t > 0] - \pi_{t-1}), \qquad z_t = z_{t-1} + \alpha(y_t - z_{t-1})\ \text{if } y_t > 0, \qquad \hat y = \pi_t z_t$$

so the forecast decays when a pack is being phased out. In a modern stack, intermittent series can also go into the global GBDT with a Tweedie objective; the classical methods remain useful as fast baselines and for spare-part-like long tails.

#### 4.2.4 Hierarchical reconciliation (MinT)
Stack the forecasts of all levels (total, category, depot, SKU, SKU × depot) in $\hat{\mathbf y}$ and let $S$ be the summing matrix from the bottom level to all levels. Any reconciled forecast is $\tilde{\mathbf y} = S P \hat{\mathbf y}$:
- **Bottom-up:** $P$ selects the bottom level. Coherent, but the total inherits every bottom error.
- **Top-down:** forecast the total and split by historical shares. Loses SKU-level promos.
- **MinT** (Wickramasuriya et al., 2019): $P = (S^\top W^{-1} S)^{-1} S^\top W^{-1}$, with $W$ the covariance of base-forecast errors. With 123 series and a few dozen weeks of errors, $W$ must be shrunk: **MinT-shrink** uses $\hat W = \lambda \mathrm{diag}(\hat W_s) + (1-\lambda)\hat W_s$, with $\lambda$ chosen by the Schäfer–Strimmer (2005) formula.

MinT gains most when different levels carry different information, for example a weak SKU × depot forecast and a good brand-level one. With a strong global bottom model, bottom-up is hard to beat and MinT mostly buys coherence (Section 5).

#### 4.2.5 S&OP, consensus forecasting and FVA
The monthly S&OP cycle (Wallace and Stahl, 2008) runs in steps:
1. **Data and statistical forecast** (week 1): close last month, refresh actuals, clean stock-outs, run the model.
2. **Demand review** (week 2): sales, marketing and key accounts add what the model cannot know: a new listing with a modern-trade chain, a TV campaign, a competitor's stock-out, a distributor change. The output is the **consensus forecast**.
3. **Supply review** (week 3): plants and procurement check capacity and materials; gaps go back as scenarios.
4. **Pre-S&OP and executive S&OP** (week 4): finance reconciles volume to the plan in ₹, leadership decides trade-offs.

Every override is a model of its own, so measure it. **Forecast value add** (Gilliland, 2010) compares each step with the one before:

$$\text{FVA}_{k} = \text{WAPE}_{k-1} - \text{WAPE}_{k}$$

A positive FVA means the step helped. Fildes et al. (2009) found that large, informed adjustments tend to help and small optimistic ones tend to hurt. Log each override with its reason, and keep only the types that pay.

#### Why this stack won
A global model learns promo, price and festival effects that no single SKU has enough history for, and it uses the promo plan and Diwali date directly. Masking stock-outs keeps it from shrinking every peak. Reconciliation gives finance and supply one number. FVA keeps the human layer honest. All of it runs on a laptop-sized pipeline per category.

### 4.3 Where it's heading (2025–2026)
- **Global GBDT plus deep models.** LightGBM remains the workhorse. Deep global models (DeepAR, TFT, N-HiTS) join as ensemble members where histories are long. See [../../ecommerce-ml/05_demand_forecasting/](../../ecommerce-ml/05_demand_forecasting/).
- **Time-series foundation models.** Chronos, TimesFM and Moirai give zero-shot forecasts. Their clearest FMCG uses are new launches, the long tail and quick baselines for new markets. Benchmark them against a featured GBDT on a backtest that includes Diwali and promos.
- **Demand sensing from daily retailer orders.** eB2B ordering apps for kiranas, modern-trade POS feeds and quick-commerce sell-through give daily secondary and tertiary signals. Short-horizon (1–3 week) forecasts update from them.
- **Probabilistic forecasts into inventory optimisation.** Quantiles or sample paths feed safety stock directly instead of a mean plus a rule of thumb (see the sister series for conformal P90s).
- **LLM assistants in the demand review.** They summarise market intelligence (competitor launches, weather alerts, distributor issues) into proposed overrides with a written reason, which FVA can then score. Planners still sign off.

---

## 5. Worked example

Run `python3 fmcg_demand_forecasting.py`. The data: 16 SKUs (4 each of soap, shampoo, talc and biscuits) × 6 depots (3 urban, 3 rural) × 208 weeks. True demand has category seasonality (talc peaks in summer, biscuits in winter), a Diwali effect that is largest for biscuits and moves between weeks 42 and 45, national trade promos that cluster before Diwali, a post-promo dip, 4–5 list-price changes per SKU, a rural monsoon dip, slow depot-level and series-level drifts and negative binomial noise. Depots stock out 5% of weeks normally and 35% of peak weeks, and sales in those weeks are cut to 40–80% of expected demand. All four methods make lag-4 forecasts for the last 39 weeks (weeks 169–207) using only data up to 4 weeks before each target week. Actual output:

```
Data: 16 SKUs x 6 depots x 208 weeks = 96 bottom series; test = weeks 169..207 (39 weeks), forecasts made 4 weeks ahead
  soap      mean demand    1894 units/depot/week
  shampoo   mean demand    1212 units/depot/week
  talc      mean demand    1077 units/depot/week
  biscuits  mean demand     683 units/depot/week
  stock-out weeks: 8.9% overall, 33.9% in Diwali weeks; units lost to stock-outs: 4.2% of demand
  test-year Diwali in week-of-year 43; last year it was week 45

Part 1: lag-4 forecasts, SKU x depot x week, scored against TRUE demand
  method                             WAPE  normal   promo  Diwali    bias  promo bias  bias vs sales
  seasonal naive (last year)        0.305   0.289   0.390   0.388   +0.1%      -34.4%          +4.0%
  12-week moving average            0.238   0.208   0.399   0.351   -2.2%      -37.9%          +1.6%
  global GLM, raw sales             0.174   0.169   0.194   0.208   -5.3%      -14.5%          -1.5%
  global GLM, stock-outs masked     0.162   0.164   0.149   0.163   -1.1%       -2.2%          +2.8%
  (normal / promo / Diwali = WAPE on those weeks; 'bias vs sales' is what you would see in real life,
   where censored sales are the only actuals)

  Diwali window, total units over all 96 series (true demand vs lag-4 forecast):
    week               demand  s.naive  12wk MA  GLM raw GLM mask
    198 pre-Diwali     131926    95768   102958   103100   124684
    199 Diwali         157987    95647   103434   136738   156016
    200 post-Diwali     92349    88807   103525    89275    92261

  Coefficients recovered by the global GLM (true value in the data generator):
  parameter                true  masked     raw
  promo beta soap          2.50    2.57    2.06
  promo beta shampoo       3.00    2.78    2.32
  promo beta talc          2.00    1.97    1.42
  promo beta biscuits      3.50    3.45    2.95
  post-promo dip          -1.00   -1.07   -1.07
  price elast. soap       -0.80   -0.89   -1.03
  price elast. shampoo    -1.10   -1.06   -0.88
  price elast. talc       -0.70   -0.68   -0.84
  price elast. biscuits   -1.40   -1.05   -1.20
  Diwali week soap         0.25    0.25    0.23
  Diwali week shampoo      0.15    0.07   -0.05
  Diwali week talc         0.10    0.09    0.02
  Diwali week biscuits     0.90    0.88    0.78
  pre-Diwali soap          0.12    0.07   -0.05
  pre-Diwali shampoo       0.07    0.05   -0.13
  pre-Diwali talc          0.05    0.00   -0.13
  pre-Diwali biscuits      0.45    0.43    0.35
  rural monsoon dip       -0.12   -0.10   -0.12

Part 2: hierarchical reconciliation, 123 series in 5 levels (MinT covariance from out-of-sample errors on 29 weeks before the test)
  WAPE on the test weeks vs true demand; upper levels always use a pooled GLM per level
  bottom model    method                   total    category       depot         SKU SKU x depot  coherent
  12-wk MA (ERP)  base                     0.038       0.053       0.103       0.076       0.238        no
  12-wk MA (ERP)  bottom-up                0.102       0.147       0.127       0.178       0.238       yes
  12-wk MA (ERP)  MinT (lam=0.52)          0.054       0.063       0.106       0.095       0.198       yes
                  base total vs sum of its SKU x depot forecasts: mean gap 9.1% a week
  global GLM      base                     0.038       0.053       0.103       0.076       0.162        no
  global GLM      bottom-up                0.045       0.053       0.089       0.076       0.162       yes
  global GLM      MinT (lam=0.67)          0.045       0.052       0.090       0.076       0.163       yes
                  base total vs sum of its SKU x depot forecasts: mean gap 2.4% a week

Part 3: S&OP consensus and forecast value add (SKU x week, national, test weeks)
  marketing knows of a TV campaign for Brand A shampoo 180ml and CrunchBix family in weeks 184-189 (true lift +30%, not in the model)
  step                                           WAPE    bias  FVA vs prev
  seasonal naive                                0.208   +0.1%             
  statistical (global GLM, masked)              0.076   -1.1%       +0.132
  consensus (sales + marketing overrides)       0.090   +2.4%       -0.015
  by override type (only the cells each override touched):
  override                                     cells  WAPE stat  WAPE cons     FVA
  marketing: TV campaign +30%                     12      0.266      0.109  +0.157
  sales: promo push +20%                          59      0.073      0.180  -0.107
  sales: Diwali safety +15%                       26      0.073      0.117  -0.043
  consensus keeping only overrides with new information (campaign): WAPE 0.074, bias -0.9%

Part 4: intermittent SKU x depot series (200, premium SKUs in rural depots), 77% zero weeks in history;
  100 are being phased out (new pack launched; demand probability decays). alpha = 0.1; one flat forecast for the next 26 weeks
  true mean weekly demand over the test: stable 0.660, phase-out 0.028
  method                     stable: fc    bias  phase-out: fc  fc/true  RMSE vs rate  MAE vs sales  excess units
  SES                             0.627     -5%          0.215     7.8x         0.283         0.583           807
  Croston                         0.666     +1%          0.669    24.3x         0.523         0.816          1935
  SBA (Croston x (1-a/2))         0.632     -4%          0.635    23.0x         0.496         0.792          1800
  TSB (beta 0.1)                  0.649     -2%          0.212     7.7x         0.269         0.588           809
  TSB (beta 0.3)                  0.665     +1%          0.078     2.8x         0.389         0.533           736
  always zero                     0.000   -100%          0.000     0.0x         0.516         0.344             0
  (excess units = stock built to the forecast that did not sell in the 26 weeks; MAE is minimised by the median, which is 0)
```

### How to read it
- **The global model roughly halves seasonal-naive error** (WAPE 0.305 → 0.162) and beats the 12-week moving average by about a third. The gain is largest in promo weeks (0.390 → 0.149) because the model knows the promo plan, and in the Diwali window (0.388 → 0.163) because it knows the date.
- **Seasonal naive gets Diwali week wrong by 39%.** It forecasts about 96k units for a week that needed 158k, because last year Diwali fell two weeks later, so its copy of last year's spike lands in week 201. The moving average misses the peak too and then over-forecasts the post-Diwali week. The masked GLM is within about 1% on Diwali and post-Diwali weeks and 5% short on the pre-Diwali week.
- **Stock-outs bias the raw model low exactly when it matters.** Trained on raw sales, the GLM under-forecasts promo weeks by 14.5% and Diwali week by 13%. Its promo coefficients are 15–30% too small and its pre-Diwali effects even come out negative, because the weeks with the biggest demand were the ones most often cut by stock-outs. Masking stock-out weeks brings promo bias to −2% and recovers the true coefficients closely. Under-forecasting peaks leads to under-stocking peaks, which creates more stock-outs: a loop that confirms itself.
- **The trap in the last column.** Scored against observed sales (all you have in real life), the raw model looks nearly unbiased (−1.5%) and the masked model looks like it over-forecasts (+2.8%). A planner who "corrects" that bias recreates the problem. Score forecasts on weeks without stock-outs, or against unconstrained demand.
- **Coefficient recovery.** Promo, post-promo dip, Diwali week and monsoon effects are close to the truth. Price elasticities are noisier (biscuits −1.05 vs −1.40) because each SKU had only 4–5 price changes. That is the real situation in FMCG, and the reason price effects should come from the causal work in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/) rather than from the forecaster. Small effects (pre-Diwali talc 0.05) are hard to separate from noise.
- **Reconciliation helps most when the bottom is weak.** With the ERP moving average at SKU × depot, bottom-up totals are poor (WAPE 0.102 at total, 0.178 at SKU) because every SKU misses the same promos and Diwali in the same direction. MinT pulls in the upper-level GLMs and cuts SKU × depot WAPE from 0.238 to 0.198 and SKU WAPE from 0.178 to 0.095, while staying coherent. It does not beat the base total (0.054 vs 0.038): MinT minimises total error variance using a covariance estimated from only 29 weeks, not every level separately.
- **With a strong global bottom model, bottom-up is already as good as MinT** (0.162 vs 0.163 at the bottom, 0.089 vs 0.090 at depot). The bottom model sees all the information the upper models see, so there is little to combine. Here the value of reconciliation is coherence: the separately built base total differs from the SKU × depot sum by 2.4% a week on average, enough to make finance and supply plan different numbers.
- **FVA: the consensus step destroyed value overall** (WAPE 0.076 → 0.090, bias −1.1% → +2.4%). The breakdown shows why. The marketing override added real information the model lacked (a TV campaign) and cut WAPE on those cells from 0.266 to 0.109. The sales overrides double-counted the promo uplift the model already had (0.073 → 0.180) and added "safety" in Diwali weeks (0.073 → 0.117). Keeping only the informed override gives the best result (0.074). This is the usual finding: track FVA by override type and stop the ones that do not pay.
- **Intermittent SKUs.** For stable series all methods are within ±5% of the true rate, Croston slightly high as theory predicts, SBA correcting it. For packs being phased out, Croston and SBA keep forecasting about 0.67 units a week for SKUs that now sell 0.03 (24× too high), because they only update when a sale happens. TSB decays the demand probability every week: with $\beta = 0.1$ it is 7.7× too high, with $\beta = 0.3$ only 2.8×, at the cost of noisier forecasts on stable SKUs (RMSE 0.389 vs 0.269). Plain SES behaves like TSB(0.1) on these data. TSB's advantage is over Croston, and it keeps the size and probability separate, which inventory policies use.
- **The MAE trap.** "Always zero" has the lowest MAE (0.344) on intermittent series because MAE is minimised by the median, which is 0. It also guarantees you never stock the pack. Judge intermittent forecasts on bias, RMSE against the rate, and the inventory outcome.

---

## 6. Evaluation

### 6.1 Offline
| Metric | Formula | Use / trap |
|---|---|---|
| WAPE | $\dfrac{\sum \lvert y - \hat y\rvert}{\sum y}$ | the default; FMCG often reports "forecast accuracy" $= 1 - \text{WAPE}$ |
| Bias | $\dfrac{\sum \hat y - \sum y}{\sum y}$ | report next to WAPE always; persistent bias is worse than noise |
| Tracking signal | $\dfrac{\sum_t (\hat y_t - y_t)}{\text{MAD}}$ over a rolling window | flags series whose bias has drifted (alert beyond about ±4) |
| FVA | $\text{WAPE}_{\text{prev step}} - \text{WAPE}_{\text{step}}$ | for every process step and override type |
| MASE / RMSSE | error divided by the in-sample error of seasonal naive | compares series of different sizes |
| RMSE vs rate, inventory simulation | | for intermittent SKUs, where MAE and MAPE mislead |

Rules that matter more than the metric choice:
- **Measure at the lag that drives the decision** (lag 4 for a 4-week frozen plan), not lag 1.
- **Measure at the level the decision is made.** SKU × depot × week WAPE (0.162 in the demo) is much higher than SKU × week national (0.076) for the same forecast. Quote both and say which.
- **Exclude or flag stock-out weeks.** Otherwise the censored actuals reward under-forecasting.
- **Rolling-origin backtest** over at least one full year, with Diwali, summer and the big promo windows reported separately.

### 6.2 In market
You cannot A/B test a forecast against consumers, but you can test the plan it drives:
- Run the new forecast for one region or category (or shadow it for a quarter) and compare fill rate, out-of-stock rate, inventory days and expiry with comparable regions. Use the matched-market and difference-in-differences methods in [../08_decision_science_experiments/](../08_decision_science_experiments/) for the comparison.
- Track lost sales from DMS (orders not fulfilled) and retail audit out-of-stock, not only depot stock.
- Review FVA monthly in the S&OP meeting.

### 6.3 Why offline and in-market disagree
- Offline accuracy improved on easy, high-volume SKUs; the stock-outs happen on promo and festive SKUs.
- Censored actuals hide the errors that cause stock-outs (the demo's last column).
- Supply constraints: the plant cannot make more even if the forecast is right, or case-pack and truck-load rounding swamps the forecast change.
- Overrides: the model improved but the consensus process overwrote it.
- Distributor behaviour: secondary demand was right, but distributors ordered to their own credit limits and month-end targets.

---

## 7. Production notes
- **Cadence.** Weekly statistical refresh, monthly S&OP consensus, daily or twice-weekly demand sensing for the first 1–3 weeks where daily data exist.
- **Versioning.** Store every forecast with its origin date and the promo plan and price list versions it used. Lag accuracy and FVA need the history of forecasts, not just the latest.
- **Stock-out flags first.** The quality of the masking depends on depot and distributor stock data. Where stock is unknown, infer likely stock-outs from sudden drops to near zero that follow peaks.
- **Event calendar as data.** Diwali and regional festival dates, state-level holidays and wedding seasons are maintained in a table by region, updated a year ahead.
- **New SKUs.** Use the global model's static features (category, price point, pack size) plus analogue launches; replace the analogue curve as actuals arrive. Phase-outs: switch the old SKU to TSB-style decay or set it to zero on the delisting date.
- **Reconciliation in the pipeline.** Reconcile after the statistical forecast and again after the consensus overrides, so finance (₹, brand × region) and supply (cases, SKU × depot) use the same numbers.
- **Monitoring.** WAPE and bias by category, depot and lag; tracking signals; FVA by override type; share of weeks masked for stock-outs; data delays from DMS.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Training on sales in stock-out weeks | the model learns that peaks are small; under-stocks the next peak | mask, impute or use a censored likelihood |
| Forecasting primary invoices | distributor loading and quarter-end pushes look like demand | forecast secondary, model loading separately |
| Seasonal naive across a moving festival | spike lands in the wrong week | event features aligned to the real date |
| Scale computed over promo weeks | last month's promo inflates this month's baseline | compute the level on clean weeks |
| Using the final promo plan in the backtest | offline accuracy too good | use the plan version that existed at the origin |
| Lag features shorter than the forecast lag | not available when the forecast is made | lags ≥ the lag being forecast |
| Measuring accuracy at lag 1 | looks good, but production was frozen at lag 4 | report the lag that matches the decision |
| Judging biased overrides by WAPE alone | a +20% habit hides in averages | bias and FVA per override type |
| MAE / MAPE on intermittent SKUs | "always zero" wins | bias, RMSE vs rate, inventory simulation |
| Croston on a pack being phased out | forecast never decays; dead stock | TSB, or an explicit end-of-life date |
| Incoherent levels | finance and supply plan different numbers | bottom-up or MinT reconciliation |
| Trusting the forecaster's price elasticity | few price changes per SKU; noisy and confounded | take elasticities from a causal model and fix them in the forecaster |

---

## 9. Interview questions

**1. Should you forecast primary or secondary sales?**
Secondary (distributor to retailer), or offtake where you have it. Primary includes distributor loading at month and quarter end and before price increases, which is not consumer demand. Derive primary from the secondary forecast plus planned distributor stock norms.

**2. Your forecast for a top SKU was 15% low during Diwali two years running. What do you check?**
Whether stock-outs censored the training data (the model learned smaller peaks), whether the Diwali feature is aligned to the actual date, whether promos in Diwali weeks are in the features, and whether the forecast was measured at the right lag. Then look at overrides: did sales cut it, or did supply cap it?

**3. How do you handle stock-outs in the training data?**
Flag them from depot or distributor stock. Then mask those weeks from the target and from rolling features, or replace them with an unconstrained-demand estimate, or use a censored likelihood that treats sales as a lower bound: $P(Y \ge s)$. Also evaluate only on non-stock-out weeks.

**4. Why does a global model beat one ETS per SKU?**
It learns promo, price and festival effects from all series at once, so a SKU with only two promos still gets a good promo estimate. It uses the promo plan and event dates directly, and it can forecast new SKUs from static features. ETS sees only its own history.

**5. How would you forecast a moving festival like Diwali?**
Build an event calendar with the real date per year and region, add pre-, during- and post-event features by category, and align past years by event week rather than calendar week. Include promos, which cluster before the festival. For a big change in gifting behaviour, add the planned promo depth and media and check the post-festival dip.

**6. What is forecast value add and how do you use it?**
FVA compares the accuracy of each step in the forecasting process with the step before: naive → statistical → each override → consensus. Positive means the step helped. Track it by override type and person. Keep the overrides that add information the model lacks (campaigns, new listings) and stop the habitual ones (blanket +10%).

**7. Croston vs SBA vs TSB?**
Croston smooths demand sizes and intervals separately and forecasts size / interval. It is biased upward, which SBA corrects with a $(1 - \alpha/2)$ factor. Both update only when demand occurs, so they never decay for dying SKUs. TSB smooths the demand probability every period, so it handles obsolescence.

**8. What is MinT and when does it help?**
It reconciles forecasts at all levels with $\tilde{\mathbf y} = S(S^\top W^{-1}S)^{-1}S^\top W^{-1}\hat{\mathbf y}$, the minimum-variance coherent combination given the error covariance $W$ (shrunk in practice). It helps most when levels carry different information, such as a noisy SKU × depot forecast and a strong brand × region one. With a strong global bottom model, bottom-up is close to MinT.

**9. Accuracy is 70% at SKU × depot × week. Is that good?**
It depends on level, lag and volume. The same forecast can be, for example, 84% at SKU × national × week and 95% at category × month. Compare with the naive baseline at the same level and lag (that is FVA), check bias, and look at whether the misses are on the SKUs that drive stock-outs or expiry.

**10. How do you forecast a new pack, say a ₹5 sachet of an existing shampoo?**
Use the global model's static features (category, price point, pack size, channel) and analogue launches of similar price points. Account for cannibalisation of the existing packs (see [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/)). Plan the distribution build-up, since early sales track the number of outlets reached. Reforecast weekly as actuals arrive.

**11. A sales head insists on adding 20% to every promo week. What do you say?**
Show the FVA for that override type from past months. If the model already includes the promo, the extra 20% double-counts it and creates excess stock and expiry. Offer a specific alternative: log the reason for each override, and keep the ones with a named piece of information.

**12. How would you use a time-series foundation model here?**
As a quick baseline and for new SKUs and the long tail. For core SKUs with promo and festival plans, benchmark it on a rolling backtest that includes Diwali and promo weeks against a featured global GBDT, at the business lag, and use it only if it improves accuracy or adds value in an ensemble.

---

## 10. References
- Hyndman, R. J. and Athanasopoulos, G. *Forecasting: Principles and Practice*, 3rd ed. OTexts, 2021. https://otexts.com/fpp3/ (ETS, hierarchical forecasting, evaluation)
- Makridakis, S., Spiliotis, E. and Assimakopoulos, V. "M5 accuracy competition: Results, findings, and conclusions." *International Journal of Forecasting*, 2022.
- Ke, G. et al. "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." NeurIPS 2017.
- Croston, J. D. "Forecasting and stock control for intermittent demands." *Operational Research Quarterly*, 1972.
- Syntetos, A. A. and Boylan, J. E. "The accuracy of intermittent demand estimates." *International Journal of Forecasting*, 2005.
- Teunter, R. H., Syntetos, A. A. and Babai, M. Z. "Intermittent demand: Linking forecasting to inventory obsolescence." *European Journal of Operational Research*, 2011.
- Wickramasuriya, S. L., Athanasopoulos, G. and Hyndman, R. J. "Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization." *Journal of the American Statistical Association*, 2019.
- Schäfer, J. and Strimmer, K. "A shrinkage approach to large-scale covariance matrix estimation and implications for functional genomics." *Statistical Applications in Genetics and Molecular Biology*, 2005.
- Athanasopoulos, G., Hyndman, R. J., Kourentzes, N. and Panagiotelis, A. "Forecast reconciliation: A review." *International Journal of Forecasting*, 2024.
- Conrad, S. A. "Sales data and the estimation of demand." *Operational Research Quarterly*, 1976.
- Fildes, R., Goodwin, P., Lawrence, M. and Nikolopoulos, K. "Effective forecasting and judgmental adjustments: an empirical evaluation and strategies for improvement in supply-chain planning." *International Journal of Forecasting*, 2009.
- Gilliland, M. *The Business Forecasting Deal*. Wiley, 2010 (forecast value add).
- Wallace, T. F. and Stahl, R. A. *Sales & Operations Planning: The How-To Handbook*. T. F. Wallace & Co., 3rd ed., 2008.
- Salinas, D., Flunkert, V., Gasthaus, J. and Januschowski, T. "DeepAR: Probabilistic forecasting with autoregressive recurrent networks." *International Journal of Forecasting*, 2020.
- Ansari, A. F. et al. "Chronos: Learning the Language of Time Series." *Transactions on Machine Learning Research*, 2024.
- Das, A., Kong, W., Sen, R. and Zhou, Y. "A decoder-only foundation model for time-series forecasting" (TimesFM). ICML 2024.
- Nixtla open-source libraries: `statsforecast` (ETS, Croston, SBA, TSB) and `hierarchicalforecast` (bottom-up, MinT). https://github.com/Nixtla
