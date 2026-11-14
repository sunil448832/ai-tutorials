# 05 · SKU-Level Demand Forecasting

Every unit a marketplace sells has to be in the right warehouse before the customer clicks "Buy". Demand forecasting decides how much stock to buy, which fulfilment centre holds it, how many delivery partners are on shift, and how much capacity sellers commit before a sale event. This tutorial covers the modelling side as teams run it today: **one global gradient-boosted tree model (LightGBM-style) over all SKUs with lag, calendar and promo features, deep global multi-horizon models (DeepAR, TFT, N-HiTS, PatchTST), time-series foundation models (Chronos, TimesFM, Moirai), quantile forecasts, and hierarchical reconciliation.** Per-series statistical models (seasonal naive, ETS / Holt-Winters, Croston) appear only as baselines.

For point-in-time feature computation (lag features must be computed "as of" the forecast origin), read [Case Study 8 in ../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md#case-study-8--feature-store--ml-platform). Metric formulas for MAE and MAPE are in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/), and the tree-boosting maths in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/). Price and discount effects on demand are covered causally in [../06_pricing_and_discounts/](../06_pricing_and_discounts/).

Files:
- [demand_forecasting.py](demand_forecasting.py): a synthetic catalog of 60 SKUs (fast, mid and intermittent) with trend, category weekly patterns, seller promos and festive sales. It builds a **from-scratch histogram GBDT with a Poisson objective** (one global model) and a **global multi-horizon MLP**, compares them with seasonal naive, per-SKU Holt-Winters and Croston/SBA on WAPE, and adds **split-conformal P90** forecasts. NumPy only, about 10 s on an idle laptop.

---

## 1. The business problem

### Where it shows up
- **Replenishment and buying.** How many units of each SKU to order from the brand or seller, and when. For a marketplace with seller-held stock, the same forecast drives "how much should this seller send to our fulfilment centre".
- **Placement.** Which warehouse or dark store holds the units, so that a Lucknow order ships from Lucknow and gets a next-day promise (see [../09_delivery_eta_and_logistics/](../09_delivery_eta_and_logistics/)).
- **Sale-event planning.** Big Billion Days, the Great Indian Festival or a Meesho mega sale can multiply daily orders several times. Buyers, sellers, warehouses and courier partners need SKU-level and pincode-level numbers weeks in advance.
- **Workforce and capacity.** Pickers, packers, line-haul trucks and last-mile riders are planned from aggregated order forecasts.

### Why it matters in India
- **Huge long-tail catalogs.** Most of the SKUs on a reseller or fashion marketplace sell a few units a month. They are intermittent (mostly zeros), so classical per-series methods break, and there is no history at all for the many new listings each day.
- **Event-driven demand.** Festive sales, Diwali, wedding season, regional festivals (Onam, Durga Puja, Pongal) and monsoon create spikes and shifts that weekly seasonality does not explain. Demand also **moves in time**: people wait for the sale (a dip before) and are stocked up after (a hangover).
- **Low price points and thin margins.** A ₹250 kurta cannot absorb a lot of holding cost or markdown. Over-stocking is expensive, and under-stocking during a sale loses the order to a competitor.
- **COD and returns.** Net demand (delivered and kept) differs from gross orders. Forecasting gross orders without the RTO and return rates (see [../07_fraud_and_rto/](../07_fraud_and_rto/)) over-buys.

### The money metric
The forecast is never the goal. The **inventory decision** made with it is. The money metrics are:

| Metric | What it measures |
|---|---|
| In-stock rate / fill rate | share of demand served from stock (lost sales when it is low) |
| Inventory days / working capital | money locked in stock |
| Markdown and liquidation cost | what over-stock costs to clear |
| Split shipments, long-distance shipments | placement errors (cost and slower delivery) |

These trade off against each other, which is why you need **quantile** forecasts and not just a mean (Section 6.3).

---

## 2. Problem formulation

**Task.** Multi-horizon regression on many related time series. For each SKU (or SKU × warehouse) $i$ and forecast origin $T$, predict demand $y_{i,T+h}$ for $h = 1, \dots, H$ (for example the next 7, 28 or 90 days), ideally as a distribution or a set of quantiles.

**Unit of prediction.** It depends on the decision:

| Decision | Grain | Horizon |
|---|---|---|
| Daily replenishment | SKU × warehouse × day | 1–14 days (lead time + review period) |
| Buying / purchase orders | SKU (or style) × week | 4–12 weeks |
| Sale-event planning | SKU × event day, category × region | weeks ahead, for 3–7 event days |
| Workforce | warehouse × day × shift | 1–4 weeks |

**The label and its traps.**
- **Sales are not demand (censoring).** When a SKU is out of stock, sales are zero but demand was not. Training on raw sales teaches the model that stock-outs are low-demand days. Mask out-of-stock days, or impute them, or model them as censored.
- **Gross vs net.** Decide whether the target is orders placed, units shipped, or units delivered and kept. Returns and RTO arrive weeks later, so a "net" label is delayed.
- **Leakage through features.** Rolling means that include the target day, or promo flags that were set after the fact, leak the future. Every demand-derived feature must use data up to the forecast origin only (the demo uses lags of 7 days or more so that one model serves horizons 1 to 7).
- **The model's own effect.** Forecasts drive stock, and stock drives availability and ranking, which drive sales. This is a feedback loop. Hidden stock-outs are its most common symptom.
- **Price and promo are decisions, not just features.** The forecast should be conditional on the planned price and discount. Their causal effect on demand is the subject of [../06_pricing_and_discounts/](../06_pricing_and_discounts/).

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `orders` | order_id, sku_id, warehouse_id, pincode, ts, qty, price_paid, discount |
| `inventory_snapshots` | sku_id, warehouse_id, date, on_hand, in_transit (for stock-out masking) |
| `price_promo_calendar` | sku_id, date, list_price, planned_discount, coupon, sale_event_id |
| `event_calendar` | date, event name, event tier (mega sale / small sale / festival), region |
| `catalog` | sku_id, category path, brand, seller_id, launch_date, attributes, image/text embeddings |
| `traffic` | date, category, sessions, search queries (a leading indicator) |

### Feature families
| Family | Examples | Note |
|---|---|---|
| Lags | $y_{t-7}, y_{t-14}, y_{t-28}, y_{t-364}$ | the smallest lag must be ≥ horizon for a direct model |
| Rolling stats | mean, std and max over 7/28/90 days ending at the origin; same-weekday mean of the last 4 weeks | compute on **clean** days (no promo, no stock-out) |
| Scale | log of the recent mean level | lets one global model serve SKUs selling 0.3 and 300 units a day |
| Calendar | day of week, week of month (salary days), holidays, days to/from the next event | known in the future |
| Promo plan | planned discount, coupon, sale-event tier, ad budget | known in the future, **if** the plan is final |
| Price | own price, price relative to category median, competitor price gap | |
| Static | category, brand, seller, price band, attribute and image embeddings | the key to cold start |
| Hierarchy aggregates | category-level and warehouse-level recent demand | borrows strength for sparse SKUs |
| Availability | in-stock days in the window, current stock cover | also used to mask the target |

---

## 4. Models

### 4.1 Baseline
**Seasonal naive** ($\hat y_{T+h} = y_{T+h-7}$) is the number every model must beat. The classical per-series step up is **ETS / Holt-Winters**: level $\ell_t = \alpha(y_t - s_{t-m}) + (1-\alpha)(\ell_{t-1} + b_{t-1})$, trend $b_t = \beta(\ell_t - \ell_{t-1}) + (1-\beta)b_{t-1}$, season $s_t = \gamma(y_t - \ell_t) + (1-\gamma)s_{t-m}$, forecast $\hat y_{T+h} = \ell_T + h\,b_T + s_{T+h-m}$. For intermittent SKUs, **Croston** smooths non-zero sizes $z$ and inter-arrival intervals $p$ separately and forecasts $z/p$, and **SBA** multiplies by $(1-\alpha/2)$ to remove Croston's upward bias. These fit one model per series, cannot use promo plans or cross-SKU information, and have nothing to say about a new SKU. That is why they lose (Section 5).

### 4.2 Current industry approach

The change since about 2018 is from **local** models (one per series) to **global** models (one model trained on all series). The M5 competition (Walmart, 42,840 hierarchical series, 2020) made it concrete: the top accuracy entries were mostly LightGBM models trained across series with lag, calendar and price features, and simple per-series statistical methods were well behind (Makridakis et al., 2022). Amazon had moved to global neural multi-horizon models (MQ-RNN / MQ-CNN, DeepAR) a few years earlier.

Why a global model wins:
1. **Data.** A single SKU has a few hundred noisy days. Pooled across 100k SKUs you have tens of millions of rows, enough to learn how a 30% discount, a festive sale or a weekday affects demand.
2. **Covariates.** It uses the promo plan, price and event calendar directly, which ETS cannot.
3. **Cold start.** A new SKU gets a forecast from its static features and category-level aggregates.
4. **One pipeline.** One model to train, monitor and explain instead of 100k.

#### 4.2.1 Global GBDT with a Poisson / Tweedie objective

Each training row is a (SKU, day) pair. To make one model work for SKUs at very different volumes, divide demand features by a **scale** $s_{i,T}$ (the recent clean mean) and give the model $\log s_{i,T}$ as an **offset**, so trees learn a multiplicative deviation:

$$\log \mu_{i,t} = \log s_{i,T} + F(x_{i,t}), \qquad F(x) = f_0 + \sum_{m=1}^{M} \eta\, f_m(x)$$

where each $f_m$ is a regression tree. Count data with many zeros suits a **Poisson** negative log-likelihood (or **Tweedie**, popular in M5, when there are more zeros than Poisson allows):

$$\ell(y, F) = e^{F} - yF, \qquad g = \frac{\partial \ell}{\partial F} = \mu - y, \qquad h = \frac{\partial^2 \ell}{\partial F^2} = \mu$$

Each tree is grown with the second-order (XGBoost / LightGBM) split gain and leaf weight, over histogram bins of each feature:

$$\text{gain} = \frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}, \qquad w^\* = -\frac{G}{H+\lambda}$$

with $G, H$ the sums of $g, h$ in a node. Pseudo-algorithm (what the demo implements):

```
bin every feature into <= B quantile bins (low-cardinality features keep one bin per value)
F = log(scale) + log(sum y / sum scale)              # offset + global base rate
repeat M times:
    mu = exp(F); g = mu - y; h = mu
    for depth d in 0..D-1:                           # level-wise growth
        for each feature j: histogram of g and h per (node, bin)   # np.bincount
        cumulative sums -> gain for every (node, feature, bin); pick the best per node
        route rows to children
    leaf w = clip(-G/(H+lambda)) * eta;  F += w[leaf(row)]
forecast = exp(F)
```

Cost per tree: $O(n\,d\,D)$ for histograms plus $O(2^D d B)$ for split search, for $n$ rows and $d$ features. This is what makes LightGBM fast enough for 100M rows.

**Multi-horizon strategy.** Three choices:
- **Direct, one model for all horizons with lags ≥ H** (the demo). Simple, no error compounding, but it throws away the most recent days for short horizons.
- **One model per horizon** (or horizon as a feature). Each can use lags ≥ $h$. Common in M5 solutions.
- **Recursive.** Predict day $T+1$, feed it back as a lag. Uses recent data but compounds errors, and it is awkward at sale spikes.

#### 4.2.2 Deep global models

| Model | Idea | Output |
|---|---|---|
| **DeepAR** (Salinas et al., 2020) | autoregressive LSTM over all series; each step outputs the parameters of a likelihood (negative binomial for counts); series scaled by their mean | samples → any quantile |
| **MQ-RNN / MQ-CNN** (Wen et al., 2017) | encoder over history, decoder takes the known future covariates for each horizon and outputs several quantiles directly | direct multi-quantile |
| **Temporal Fusion Transformer** (Lim et al., 2021) | separates static covariates, past observed inputs and known future inputs; variable selection networks, LSTM encoder plus attention; quantile loss | multi-horizon quantiles, interpretable weights |
| **N-BEATS / N-HiTS** (Oreshkin et al., 2020; Challu et al., 2023) | stacks of MLP blocks with backward and forward residual links; N-HiTS adds multi-rate pooling for long horizons | multi-horizon point or quantile |
| **PatchTST** (Nie et al., 2023) | splits each series into patches, transformer over patches, channel independence | long-horizon point forecasts |

The training objective for a multi-horizon quantile model sums the pinball loss over horizons $h$ and quantiles $\tau$:

$$L = \sum_{i,T} \sum_{h=1}^{H} \sum_{\tau \in \{0.1, 0.5, 0.9\}} \rho_\tau\big(y_{i,T+h} - \hat q^{\tau}_{i,T+h}\big), \qquad \rho_\tau(u) = \max(\tau u, (\tau-1)u)$$

The demo's MLP is a stripped-down version of this family. It takes a scaled 28-day window plus the next 7 days' discount and event flags (the "known future" inputs that MQ-CNN and TFT separate out), passes them through two ReLU layers, and outputs all 7 horizons at once with an L1 (median) loss.

In practice, a tuned global GBDT is hard to beat on daily retail data with rich covariates, and deep models win more often when histories are long, there are many related series, or you need a native probabilistic output. Many production teams run **both and ensemble them**, which is also what the demo shows. Keep in mind that a simple linear model on the series often matched early long-horizon transformers (Zeng et al., 2023). Always keep strong baselines in the comparison.

#### 4.2.3 Intermittent demand in a global model
Do not build a separate Croston pipeline. Options that work:
- Poisson or Tweedie objective in the global GBDT (zeros are part of the likelihood).
- A **hurdle** model: $P(y > 0)$ times $E[y \mid y > 0]$, two GBDTs.
- Forecast at a coarser grain (SKU × week, or style × day) and **disaggregate** by historical shares.
- Judge it on the inventory outcome, not on MAE (Section 6.1 explains why "always zero" wins MAE).

#### 4.2.4 Probabilistic forecasts and conformal calibration
Inventory needs quantiles. Three routes:
1. **Quantile objective** (pinball loss) in the GBDT or the neural net, one model per quantile or multi-output.
2. **Distributional output** (negative binomial parameters, as in DeepAR), then read off quantiles.
3. **Conformal calibration** of a point model (the demo): on a held-out calibration window, compute scores $r = (y - \hat y)/\sqrt{\hat y + 1}$ (the scaling handles Poisson-like heteroscedasticity), take $\hat q$ = the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical quantile, and set $\hat y^{P90} = \hat y + \hat q \sqrt{\hat y + 1}$. Split conformal guarantees marginal coverage when calibration and test are exchangeable. Time series are not exactly exchangeable, so check coverage per segment and recalibrate on a rolling window.

#### 4.2.5 Hierarchical reconciliation
SKU forecasts should add up to the category and warehouse forecasts that finance and logistics use. Stack all levels in a vector $\hat{\mathbf y}$ and define the summing matrix $S$ (bottom level → all levels). Reconciled forecasts are $\tilde{\mathbf y} = S P \hat{\mathbf y}$ for some $P$:
- **Bottom-up:** $P$ picks the bottom level. Noisy at the top for sparse SKUs.
- **Top-down:** forecast the total and split by historical proportions. Loses SKU-level signals such as promos.
- **MinT** (Wickramasuriya et al., 2019): $P = (S^\top W^{-1} S)^{-1} S^\top W^{-1}$ with $W$ the covariance of base forecast errors (shrunk to its diagonal in practice). It is the minimum-variance unbiased combination and usually beats both. With $W = I$ it is OLS reconciliation.

#### Why this stack won
Global models share statistical strength across the catalog and use the promo plan. GBDTs train quickly on CPUs and are easy to debug with feature importance. Deep models add native multi-horizon and probabilistic outputs. Conformal or quantile layers turn any of them into the quantiles the inventory system needs.

### 4.3 Where it's heading (2025–2026)
- **Time-series foundation models.** Pretrained on large corpora of real and synthetic series and used zero-shot or lightly fine-tuned. **Chronos** (Ansari et al., 2024) scales and quantizes values into tokens and trains a T5-style language model on them, giving sample paths. **TimesFM** (Das et al., 2024) is a decoder-only transformer over patches. **Moirai** (Woo et al., 2024) handles any frequency and multiple variates. Newer releases (for example Chronos-Bolt and later TimesFM versions) are faster and add covariate support. Public benchmarks such as GIFT-Eval show them strong zero-shot. For retail with dense promo covariates, a well-featured global GBDT is often still competitive. Their clearest uses today are **cold start and the long tail**, quick baselines for new markets, and as an ensemble member.
- **LLM-assisted forecasting.** LLMs turn unstructured signals (event announcements, social trends, campaign briefs) into features or scenario adjustments. Planners still sign off the numbers.
- **Decision-focused learning.** Training the forecaster on the downstream inventory cost instead of a symmetric error.

---

## 5. Worked example

Run `python3 demand_forecasting.py`. The data: 60 SKUs over 728 days (20 fast movers, 25 mid movers, 15 intermittent), four category weekly patterns, trend, a yearly cycle, SKU-specific discount response, seller promos, two small sales and two 5-day festive sales with a pre-sale dip and a post-sale hangover. Noise is negative binomial. Days 35–573 are training, 574–629 calibration, and the last 14 weeks are the test period, which contains a festive sale. Every method makes rolling 7-day-ahead forecasts from weekly origins and uses only data before the origin. Actual output:

```
Catalog: 60 SKUs x 728 days; train days 35..573, calibration 574..629, test 630..727
  fast          20 SKUs, mean  91.59 units/day, zero days 0%
  mid           25 SKUs, mean  17.06 units/day, zero days 0%
  intermittent  15 SKUs, mean   0.75 units/day, zero days 52%
  test window contains a 5-day festive sale (days 645-649) and seller promos

Train rows for the global GBDT: 32340 (all SKUs pooled), MLP windows: 31980
Rolling 7-day-ahead forecasts, WAPE on the 14-week test period
  model                           all   fast    mid  interm.  normal  promo/event
  seasonal naive                0.615  0.593  0.692    1.227   0.559        0.758
  Holt-Winters per SKU          0.525  0.508  0.582    1.026   0.441        0.740
  HW + SBA for long tail        0.525  0.508  0.582    1.003   0.441        0.740
  global GBDT (Poisson)         0.320  0.310  0.344    0.879   0.312        0.338
  global MLP (multi-horizon)    0.325  0.315  0.356    0.859   0.318        0.345
  ensemble GBDT + MLP           0.313  0.302  0.342    0.857   0.309        0.322

  Festive-sale days, total units over all SKUs (actual vs forecast):
    day 645: actual  8764 | snaive  2188 | HW  2099 | GBDT  9621 | MLP  9684
    day 646: actual  9116 | snaive  2517 | HW  2208 | GBDT  9993 | MLP  9191
    day 647: actual 10205 | snaive  2238 | HW  2289 | GBDT  9411 | MLP 10470
    day 648: actual 10668 | snaive  2430 | HW  2385 | GBDT 10044 | MLP 10671
    day 649: actual 11570 | snaive  2346 | HW  2469 | GBDT 10845 | MLP  9878

  GBDT split share by feature: log_scale 13%, lag14/s 12%, mean7/s 12%, lag21/s 11%, lag28/s 11%, dow_mean4/s 10%

  P90 forecasts (split conformal on the 8 calibration weeks, qhat = 2.73):
    method                         coverage  pinball@0.9
    GBDT mean, used as P90             0.55        7.263
    seasonal naive x 1.3               0.66       11.882
    GBDT + conformal P90               0.90        4.501
    conformal P90 coverage by segment: fast 0.81, mid 0.91, intermittent 1.00
```

### How to read it
- **The global models cut WAPE roughly in half against seasonal naive** (0.615 → 0.320) and by about 40% against per-SKU Holt-Winters. The gain is largest on promo and event days (0.74 → 0.34). That is the covariate effect: the global models know the discount and event tier in advance, and they learned the discount response from all SKUs' promos.
- **On normal days the gap is smaller** (0.44 → 0.31). Negative binomial noise with dispersion 8 sets a floor near 0.25–0.3 for the fast SKUs, so no model can go much lower. If your model reports far below the noise floor, suspect leakage.
- **Sale days.** Seasonal naive and Holt-Winters forecast about 2,200 units a day for days that sold 9,000–11,500. That is a stock-out on the busiest day of the year. Both global models land within about 10% on most sale days.
- **Ensembling** the GBDT and MLP gives the best WAPE (0.313). Their errors are partly independent, which is why production systems commonly average a tree model and a neural model.
- **Intermittent SKUs** stay hard for every model (WAPE 0.86–1.23). SBA barely improves on Holt-Winters. On these series, WAPE is mostly noise. Judge them on fill rate and stock cost.
- **Split share** counts how often each feature is used for a split, a crude importance. The scale and lag features dominate split counts. Event and discount features need few splits but carry the sale-day gains, so do not judge features on split counts alone.
- **P90.** Using the mean as an order-up-to level covers demand on only 55% of days. "Point forecast + 30%" is a common rule of thumb and reaches 66%. Split conformal hits 0.90 overall with the lowest pinball loss. Coverage is uneven, though: 0.81 on fast SKUs and 1.00 on intermittent ones, because a single scaled score does not fit every segment. In production, calibrate per segment (Mondrian conformal) or train a quantile model.
- **A bug worth knowing about.** In the first version of the GBDT, quantile binning put the rare binary `sale_tier` feature into a single bin, so the model could not split on it and under-forecast the sale days by a third to a half. Low-cardinality features need one bin per value. LightGBM handles this, but a hand-rolled or misconfigured binning step can silently drop rare event flags.

---

## 6. Evaluation

### 6.1 Offline metrics

| Metric | Formula | Use / trap |
|---|---|---|
| WAPE | $\dfrac{\sum_{i,t} \lvert y_{it} - \hat y_{it}\rvert}{\sum_{i,t} y_{it}}$ | the default business metric; volume-weighted, works with zeros |
| MAPE | $\frac{100}{n}\sum \left\lvert \frac{y - \hat y}{y} \right\rvert$ | undefined at $y = 0$; over-penalises over-forecasts of small numbers; avoid at SKU-day level |
| sMAPE | $\frac{100}{n}\sum \frac{2\lvert y - \hat y \rvert}{\lvert y\rvert + \lvert \hat y\rvert}$ | asymmetric in practice, unstable near zero |
| Bias | $\dfrac{\sum \hat y - \sum y}{\sum y}$ | systematic over/under-forecast; track it separately, since WAPE hides it |
| MASE / RMSSE | error divided by the in-sample error of seasonal naive | scale-free across SKUs; RMSSE was the M5 metric (weighted by sales value) |
| Pinball loss | $\rho_\tau(y - \hat q^\tau)$, averaged | the metric for a quantile forecast |
| Coverage | share of $y \le \hat q^\tau$ | should be close to $\tau$, per segment and horizon |
| CRPS | $\int (F(z) - \mathbb 1[y \le z])^2 dz$ ≈ average pinball over many quantiles | whole-distribution score |

**The MAE trap on intermittent demand.** MAE is minimised by the **median**, and the median of a series that is zero on 60% of days is 0. A forecast of "always zero" can beat every sensible model on MAE while ensuring you never stock the item. Use RMSE / mean-based metrics, bias, or inventory simulation for these series.

**Backtesting.** Use **rolling-origin** evaluation (several origins, each forecasting H days with only past data), never a random split. Evaluate separately on sale-event windows, new SKUs, and each volume segment.

### 6.2 Online metrics
You cannot A/B test a forecast directly against customers. You evaluate the **decision** it drives:
- In-stock rate, lost sales (estimated from stock-out days), fill rate during events.
- Inventory days, aged-stock share, markdown spend.
- Split shipments and average shipping distance (placement quality).
- Rollout: run the new forecast for one category or region, or **shadow** it for several weeks and replay the inventory policy in a simulator.

### 6.3 From forecast to stock: the inventory link
- **Newsvendor.** With underage cost $c_u$ (lost margin) and overage cost $c_o$ (holding, markdown), the optimal order quantity is the quantile at the **critical ratio** $\tau^\* = \frac{c_u}{c_u + c_o}$. A ₹400 margin item with ₹100 overage cost wants the 80th percentile.
- **Safety stock** with lead time $L$ and roughly normal daily errors: $SS = z_{\tau}\,\sigma_d \sqrt{L}$. The order-up-to level is $\sum_{h=1}^{L+R} \hat y_{T+h} + SS$, with review period $R$.
- **Do not add daily quantiles to get a weekly quantile.** The sum of daily P90s is far above the P90 of the weekly total, because errors partly cancel. Forecast the quantile of the lead-time total directly, or simulate sample paths (DeepAR, Chronos) and sum them.

### 6.4 Why offline and online disagree
- Better WAPE on average but worse on the high-margin or sale-event SKUs that drive the money.
- Censored training data (stock-outs) make every model under-forecast the items that sold out, and the error never shows in offline WAPE because the "actuals" were censored too.
- The forecast changes the outcome: more stock → better availability → better search ranking → more sales.
- The promo plan used offline was the final plan. Online, the model saw an earlier draft of it.

---

## 7. Serving and production notes
- **Batch, not real-time.** Forecasts run nightly or weekly for all SKU × warehouse pairs. Latency is not the constraint. Compute and data freshness are.
- **Retraining.** Retrain weekly or monthly. Refresh features daily. Retrain or fine-tune before each major sale, using the last comparable event.
- **Event overrides.** Planners add event uplift from the merchandising plan. Log every manual override and measure its value afterwards, since overrides often add bias.
- **Cold start.** New SKUs use static features (category, price band, attributes, image/text embeddings) in the global model, or the forecast of the most similar existing SKUs. Foundation models are a candidate here.
- **Monitoring.** Track WAPE and bias by segment and horizon on a rolling window, P90 coverage, feature drift (promo intensity, price), the share of SKUs with stock-out masking, and data delays.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Training on sales during stock-outs | model learns stock-outs as low demand and keeps under-stocking | mask or impute out-of-stock days; censored likelihood |
| Rolling features that include the target day | offline WAPE far too good, collapses live | point-in-time features computed as of the forecast origin |
| Using lag-1 features for a 7-day horizon | features not available at forecast time | lags ≥ horizon, or one model per horizon |
| Promo flags from the final plan only | offline uses information the model would not have had | snapshot the promo plan as of the origin |
| MAPE at SKU-day level | undefined at zero, rewards under-forecasting | WAPE, RMSSE, pinball; MAPE only on aggregates |
| Judging intermittent SKUs on MAE | "always zero" wins | RMSE, bias, inventory simulation |
| Summing daily quantiles | over-stocks | forecast lead-time-total quantiles or sum sample paths |
| One global model with no scale handling | big SKUs dominate the loss, small ones are ignored | scale normalisation, log offset, Poisson/Tweedie loss |
| Quantile bins merging rare flags | model cannot see the sale | one bin per value for low-cardinality features |
| Ignoring the post-sale hangover | over-stock right after the event | pre/post event features, days-to-event |
| Random train/test split | future leaks into training | rolling-origin backtest |
| Incoherent levels | category plan ≠ sum of SKU plans | MinT reconciliation |

---

## 9. Interview questions

**1. Why do global models beat one ETS model per SKU?**
They pool data across SKUs, so they can learn effects that are rare in any single series (a 30% discount, a festive sale) and can use covariates such as the promo plan, price and static attributes. They also give new SKUs a forecast. ETS uses one series' history and nothing else.

**2. How do you make one GBDT work for SKUs that sell 0.5 and 500 units a day?**
Normalise demand features by a per-series scale, pass the log scale as an offset (or a feature), and use a Poisson or Tweedie objective with a log link so that trees learn multiplicative effects. Optionally weight the loss by sales value.

**3. Direct vs recursive multi-step forecasting?**
Recursive feeds predictions back as lags. It uses one model and recent data, but errors compound and it struggles at regime changes such as sale days. Direct uses lags ≥ h (one model with the largest horizon as minimum lag, or one model per horizon). It has no compounding but loses recency for short horizons. MQ-style neural models output all horizons at once.

**4. Your SKU sold zero for the last 5 days. Is demand zero?**
Check inventory first. If the SKU was out of stock (or delisted or suppressed in search), the zeros are censored. Mask those days in training and in evaluation, or the model learns to under-forecast exactly the items that sell out.

**5. MAPE, WAPE or RMSSE?**
WAPE for the business view (volume-weighted, handles zeros). RMSSE or MASE to compare across series of different scales. MAPE only on aggregates with no zeros. Always report bias as well. For inventory decisions, use pinball loss at the quantile you stock to.

**6. How would you forecast demand for Big Billion Days?**
Use the event tier, the planned discount per SKU, days-to-event and pre/post flags as known-future features. Train on previous editions of the same event, aligned by event day, and add category-level traffic forecasts. Produce quantiles, not a mean. Reconcile SKU, category and warehouse levels. Plan for the pre-sale dip and post-sale hangover, and let planners override with logged adjustments.

**7. How do you forecast a new SKU with no history?**
Use the global model's static features (category, brand, price band, attributes, image and text embeddings) and category-level aggregates. Or use analogues: the average launch curve of the k most similar SKUs. Foundation models can give a zero-shot baseline from a few days of data. Re-forecast frequently as sales arrive.

**8. How do quantile forecasts connect to safety stock?**
The newsvendor solution is the quantile at $c_u / (c_u + c_o)$. Forecast that quantile of the lead-time + review-period demand directly. A normal approximation gives $SS = z\sigma\sqrt{L}$. Do not sum daily quantiles.

**9. What is MinT reconciliation and why use it?**
Base forecasts at different levels do not add up. MinT finds the linear combination $\tilde y = S(S^\top W^{-1}S)^{-1}S^\top W^{-1}\hat y$ that is coherent and has minimum error variance given the base-forecast error covariance $W$. It usually improves accuracy at every level compared with bottom-up or top-down.

**10. Would you use a time-series foundation model here?**
As a baseline and for cold start and long-tail SKUs, yes, since it is cheap to try zero-shot. For core SKUs with a rich promo plan, benchmark it against a featured global GBDT on a rolling backtest that includes sale events. Use it if it wins on the decision metric or adds value in an ensemble. Also check inference cost for millions of series and whether it can use your covariates.

**11. Croston's method: what does it do and why is it biased?**
It smooths demand sizes and intervals separately and forecasts $\hat z / \hat p$. Because $E[1/\hat p] \neq 1/E[\hat p]$, the ratio over-forecasts. SBA multiplies by $(1 - \alpha/2)$. In a modern stack you mostly replace it with a Poisson/Tweedie global model or a hurdle model.

**12. Offline WAPE improved 10% but the in-stock rate did not move. Why?**
The gain may be on low-value or easy SKUs. The inventory policy may round to case packs or minimum order quantities. Lead-time variability may dominate forecast error. Censored actuals may hide the errors that matter. Evaluate value-weighted error at the stocking quantile and simulate the inventory policy.

---

## 10. References
- Hyndman, R. J. and Athanasopoulos, G. *Forecasting: Principles and Practice*, 3rd ed. OTexts, 2021. https://otexts.com/fpp3/ (ETS, hierarchical forecasting, evaluation)
- Makridakis, S., Spiliotis, E. and Assimakopoulos, V. "M5 accuracy competition: Results, findings, and conclusions." *International Journal of Forecasting*, 2022.
- Ke, G. et al. "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." NeurIPS 2017.
- Salinas, D., Flunkert, V., Gasthaus, J. and Januschowski, T. "DeepAR: Probabilistic forecasting with autoregressive recurrent networks." *International Journal of Forecasting*, 2020.
- Wen, R., Torkkola, K., Narayanaswamy, B. and Madeka, D. "A Multi-Horizon Quantile Recurrent Forecaster." NeurIPS 2017 Time Series Workshop.
- Lim, B., Arık, S. Ö., Loeff, N. and Pfister, T. "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting." *International Journal of Forecasting*, 2021.
- Oreshkin, B. N. et al. "N-BEATS: Neural basis expansion analysis for interpretable time series forecasting." ICLR 2020.
- Challu, C. et al. "N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting." AAAI 2023.
- Nie, Y. et al. "A Time Series is Worth 64 Words: Long-term Forecasting with Transformers" (PatchTST). ICLR 2023.
- Zeng, A. et al. "Are Transformers Effective for Time Series Forecasting?" AAAI 2023.
- Ansari, A. F. et al. "Chronos: Learning the Language of Time Series." *Transactions on Machine Learning Research*, 2024.
- Das, A., Kong, W., Sen, R. and Zhou, Y. "A decoder-only foundation model for time-series forecasting" (TimesFM). ICML 2024.
- Woo, G. et al. "Unified Training of Universal Time Series Forecasting Transformers" (Moirai). ICML 2024.
- Wickramasuriya, S. L., Athanasopoulos, G. and Hyndman, R. J. "Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization." *JASA*, 2019.
- Romano, Y., Patterson, E. and Candès, E. "Conformalized Quantile Regression." NeurIPS 2019.
- Croston, J. D. "Forecasting and stock control for intermittent demands." *Operational Research Quarterly*, 1972; Syntetos, A. A. and Boylan, J. E. "The accuracy of intermittent demand estimates." *International Journal of Forecasting*, 2005.
