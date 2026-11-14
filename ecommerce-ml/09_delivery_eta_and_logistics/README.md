# 09 · Delivery Promise (ETA) and Logistics

"Delivery by Thursday" on a product page is a **prediction with a guarantee attached**. Promise too late and fewer people buy. Promise too early and you break it: cancellations, "where is my order" calls, refusals at the door (which become RTO, see [../07_fraud_and_rto/](../07_fraud_and_rto/)), and lost trust. This tutorial covers how teams predict delivery time today: **quantile GBDT and DeepETA-style neural networks that output a distribution rather than a mean, with conformal calibration so the promise is kept at the advertised rate in every segment**. It ends with the logistics decisions that consume these predictions (pincode serviceability, courier allocation, warehouse assignment).

Files:
- [delivery_eta.py](delivery_eta.py): 60k synthetic shipments with heteroscedastic, right-skewed delays; a zone SLA table and OLS as baselines; a **from-scratch quantile histogram GBDT**; a **DeepETA-lite** network (feature embeddings, MLP, residual over the routing ETA, non-crossing P50/P90 heads, pinball loss, Adam); split-conformal and per-segment (Mondrian) conformal calibration of the P90 promise. NumPy only, about 20 s.

---

## 1. The business problem

### Where it shows up
- **Product page and search results:** "Delivery by Thu, 14 Nov" or "Get it in 2 days", often after a pincode check. This is shown before any order exists, millions of times a day.
- **Checkout:** the promised date, and the options (standard vs express).
- **Post-order tracking:** a revised ETA as scans come in, and proactive alerts when a shipment is at risk.
- **Planning:** which courier gets the parcel, which warehouse ships it, which pincodes are serviceable with COD.

### Why it matters in India
- **About 19,000 pincodes** with very uneven courier coverage. Metro-to-metro parcels can move by air in one to two days; a parcel to a rural pincode in the North-East or J&K can take a week or more.
- **Long-tail sellers.** Marketplaces with many small sellers (social commerce, reseller apps) see large and variable seller handling time: the parcel may not be picked up for a day or two.
- **Several third-party couriers** with different strengths by region, plus the platform's own fleet.
- **Monsoon, festivals and sale events** (Big Billion Days, Great Indian Festival, Diwali): hub backlogs make delays both longer and *more variable*.
- **Tier-2/3 last mile:** incomplete addresses and fewer delivery attempts per day.

### The money metric
Two opposing effects:
- **Shorter promise → higher conversion** (and the effect is larger for impulse, low-price items).
- **Broken promise → cost**: cancellations, refunds or coupons, support contacts, higher RTO for COD, lower repeat rate.

The product metric is usually **on-time rate at a given promise length**, measured against net revenue per visitor. If a day of lateness costs $c_{\text{late}}$ and each day of unnecessary padding costs $c_{\text{early}}$ in lost conversion, the best promise $q$ minimises $E[c_{\text{late}}(Y - q)^+ + c_{\text{early}}(q - Y)^+]$. Setting the derivative to zero gives the **newsvendor** result:

$$F_Y(q^*) = \frac{c_{\text{late}}}{c_{\text{late}} + c_{\text{early}}}$$

So the promise is a **quantile** of the delivery-time distribution, not its mean. If being late costs nine times as much as a day of padding, you promise the P90. That is why everything below predicts quantiles.

---

## 2. Problem formulation

**Task.** Conditional quantile (or full distribution) regression of delivery time $Y$, in days or hours, from order placement to delivery.

**Unit of prediction.** (item or seller, destination pincode, time of request). For the product-page promise there is no order yet, so features are what you know at browse time: seller, warehouse, pincode, courier options, calendar, current network load.

**Decomposition into legs.** Delivery time is a sum of legs, each with its own drivers:

$$Y = \underbrace{T_{\text{handling}}}_{\text{seller packs, pickup}} + \underbrace{T_{\text{first mile}}}_{\text{to origin hub}} + \underbrace{T_{\text{linehaul}}}_{\text{hub to hub}} + \underbrace{T_{\text{last mile}}}_{\text{destination hub to door}}$$

You can model each leg and combine them, or model $Y$ end to end with leg-level features. Leg models help debugging and let you update the ETA after each scan; end-to-end models capture correlations between legs (a sale week slows all of them). Many teams do both: end-to-end for the promise, legs for tracking.

**Label traps.**

| Trap | What happens | Handling |
|---|---|---|
| **Censoring** | Cancelled, lost or RTO shipments never get a delivery time. Dropping them biases toward fast deliveries (slow ones are more likely to be cancelled). | Treat as right-censored (survival loss), or at least report the drop rate by segment. |
| **Bad scans** | Couriers mark "delivered" or "attempted" early, or batch scans at night. | Cross-check with customer confirmation and GPS; down-weight couriers with poor scan quality. |
| **Calendar effects** | The promise is a date, not a duration. Cut-off times, Sundays and holidays shift everything. | Model in hours with calendar features, then convert to a date with the business calendar. |
| **Feedback loop** | Courier allocation uses the ETA model, so the data you see is shaped by past predictions. | Log the allocation policy; keep some randomised allocation for unbiased comparisons. |
| **Leakage** | Pickup scan time and hub-arrival times are known only after the order. | Separate browse-time and post-order models. |

---

## 3. Data and features

### Tables
- `orders` (order_id, ts, seller_id, warehouse_id, dest_pincode, payment mode, weight, dimensions)
- `shipment_events` (scan type, hub id, ts) for every leg. **Labels and leg durations come from here.**
- `seller_stats` (rolling handling-time quantiles, cancellation rate, pickup cut-off)
- `pincode_master` (tier, serviceability by courier and payment mode, distance to nearest hub)
- `courier_lane_stats` (rolling transit-time quantiles per origin–destination lane and courier)
- `network_state` (hub backlogs, linehaul schedules, capacity), `calendar` (holidays, sale events), `weather`

### Feature families

| Family | Examples |
|---|---|
| Route | zone (intra-city, intra-state, metro–metro, rest of India, special), distance, air vs surface, routing-engine ETA |
| Seller | rolling P50/P90 handling time, pickup cut-off, share of late pickups |
| Lane and courier | rolling P50/P90 transit per (origin hub, destination hub, courier), recent breach rate |
| Destination | pincode tier, last-mile P50/P90, delivery attempts per day, rural flag |
| Time | hour of order vs cut-off, day of week, holidays, sale-event flag, days to sale end |
| Network load | current backlog at origin and destination hubs, orders in the last hour on the lane |
| Shipment | weight, volumetric size, fragile or high-value, COD flag (COD deliveries take longer) |
| Context | monsoon, local disruptions, weather |

Rolling quantiles per lane, seller and pincode are the target encodings that trees and networks both rely on. Compute them point in time from delivered shipments only, with smoothing toward the parent level (pincode → district → state) for sparse keys.

---

## 4. Models

### 4.1 Baseline
**A static SLA table** (promise = P90 days per zone, or per origin–destination lane) plus a **linear regression** for the mean with one global safety buffer. Both are easy to explain and both fail where it matters: the variance is not constant, so a single buffer over-promises in metros and under-promises in exactly the segments where delays are long and uncertain (far pincodes in a sale week). In the demo the SLA table keeps only 47% of promises in far + sale shipments and OLS with a buffer keeps 58%. See [../../ml-coding/01_linear_regression/](../../ml-coding/01_linear_regression/) for OLS itself.

### 4.2 Current industry approach

```
  browse-time features ─┐
  routing-engine ETA  ──┼──▶  quantile GBDT  ─────┐
  lane/seller/pincode   │                         ├─▶ ensemble P50/P90 ─▶ conformal shift ─▶ promise date
  rolling quantiles   ──┼──▶  DeepETA-style net ──┘    (residual over       per segment,       (business
  network load        ──┘     (embeddings, attn/MLP,    routing ETA)         recent window)      calendar)
                               quantile heads)
```

#### 4.2.1 Pinball (quantile) loss
For quantile level $\tau$, residual $r = y - q$:

$$\rho_\tau(r) = \max\big(\tau r,\; (\tau - 1) r\big) = \begin{cases} \tau\, r & r \ge 0 \\ (\tau - 1)\, r & r < 0 \end{cases}$$

Minimising $E[\rho_\tau(Y - q)]$ over $q$ gives the $\tau$-quantile of $Y$: the subgradient is $-\tau$ when $y > q$ and $1 - \tau$ when $y < q$, and the two balance when $P(Y < q) = \tau$. At $\tau = 0.9$, under-predicting costs nine times as much per day as over-predicting, which is the newsvendor ratio from §1. For several quantiles, sum the losses: $L = \sum_{\tau \in \{0.5, 0.9\}} \rho_\tau(y - q_\tau)$.

#### 4.2.2 Quantile GBDT
Gradient boosting with the pinball loss is what LightGBM's `objective="quantile"` does. Per row,

$$g_i = \frac{\partial \rho_\tau(y_i - F_i)}{\partial F_i} = \mathbb{1}[y_i < F_i] - \tau, \qquad h_i = 1$$

The gradient carries only the *sign* of the residual, so Newton leaf values $-G/(H + \lambda)$ move slowly. The fix (Friedman's quantile TreeBoost, and LightGBM's leaf renewal) is to grow the tree on $(g, h)$ and then **re-fit each leaf to the $\tau$-quantile of the residuals that land in it**:

$$w_\ell = \eta \cdot \text{Quantile}_\tau\{\, y_i - F_i : i \in \ell \,\}$$

Pseudo-algorithm (the demo):
```
bin features into quantile bins; F = tau-quantile of y
for m in 1..M:
    g = 1[y < F] - tau; h = 1
    grow a depth-D tree with histogram split search on (g, h)    # same machinery as 07's GBDT
    for each leaf: w = eta * quantile_tau(y - F over rows in the leaf)
    F += tree(x)
    early-stop on validation pinball loss
```
Train one model per quantile (they can cross; sort or enforce monotone outputs at serving). The split-search derivation is in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/) and [../07_fraud_and_rto/](../07_fraud_and_rto/).

Why GBDT is the default: mixed tabular features, strong rolling-quantile encodings, fast retraining, small serving cost, and it captures interactions such as *far zone × sale week* (congestion multiplies linehaul) without hand-crafting. **Distributional variants** predict the parameters of a distribution instead of fixed quantiles, e.g. NGBoost (Duan et al., 2020) or a log-normal head, which gives every quantile at once.

#### 4.2.3 DeepETA-style networks
Uber described DeepETA (2022) for trip arrival times. The design ideas transfer to parcels:
1. **Predict a residual on top of a physical estimate.** The routing engine gives a road or air-network ETA; the model learns the correction: $\hat y = \text{ETA}_{\text{route}} + f_\theta(x)$.
2. **Embed every feature.** Categorical features (zone, courier, hub, pincode) get embedding tables. Continuous features are **quantile-bucketised and embedded too**, which lets a small network learn non-linear shapes cheaply.
3. **Mix the feature embeddings** with a (linear-attention) transformer encoder in Uber's case; an MLP over the concatenation is the simple version.
4. **Asymmetric loss and multiple heads.** Uber used an asymmetric Huber loss so the operating point can be tuned; for promises, pinball heads at P50 and P90 do the same job.

The demo's DeepETA-lite:

$$e = \big[E_1[b_1(x)] \,\Vert\, \dots \,\Vert\, E_F[b_F(x)]\big], \quad h = \text{ReLU}(W_2\,\text{ReLU}(W_1 e + b_1) + b_2), \quad (o_1, o_2) = W_3 h + b_3$$

$$q_{50} = \text{ETA}_{\text{route}} + \mu + \sigma\, o_1, \qquad q_{90} = q_{50} + \sigma \cdot \text{softplus}(o_2)$$

The softplus gap makes $q_{90} \ge q_{50}$ by construction (no quantile crossing). The loss is $\rho_{0.5} + \rho_{0.9}$; gradients flow back through the MLP into the embedding rows (`np.add.at`), optimised with Adam. Self-attention itself is implemented in [../../ml-coding/12_self_attention/](../../ml-coding/12_self_attention/) if you want to replace the MLP.

**When the network wins.** With very large data (billions of trips at Uber; hundreds of millions of shipments at a large marketplace), high-cardinality IDs (pincodes, hubs, sellers, lanes) as learned embeddings, and many interacting features, a network can beat GBDT and be retrained or fine-tuned continuously. With a small dataset, raw ID embeddings memorise noise. The demo shows exactly this: with seller and pincode ID embeddings and about 24 training rows per pincode, the network overfits; with rolling-history features instead, it matches the GBDT. Production systems often **ensemble** both.

#### 4.2.4 Conformal calibration of the promise
A model's P90 is only a claim. You need the promise kept 90% of the time on future data, in every segment that matters.

**Split conformal (one-sided CQR, Romano et al. 2019).** On a held-out calibration set of size $n$, compute conformity scores $s_i = y_i - \hat q_{90}(x_i)$. Let $\hat c$ be the $\lceil (n+1)(1 - \alpha) \rceil$-th smallest score, with $\alpha = 0.1$. The calibrated promise is

$$\text{promise}(x) = \hat q_{90}(x) + \hat c, \qquad P\big(Y \le \text{promise}(X)\big) \ge 1 - \alpha$$

for exchangeable data, whatever the model. If the model's P90 is already right, $\hat c \approx 0$; if it under-covers, $\hat c > 0$.

**Mondrian (group-conditional) conformal.** The guarantee above is *marginal*: 90% overall can hide 60% in far + sale shipments. Compute a separate $\hat c_g$ per group $g$ (zone group × sale week, courier, tier) so each group gets its own guarantee. The cost is a smaller calibration set per group, so the shifts are noisier and slightly conservative for small groups.

**Under drift.** Sale weeks and monsoon break exchangeability. Use a recent sliding calibration window, and adaptive conformal inference (Gibbs and Candès, 2021), which nudges the level after each observed hit or miss: $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathbb{1}[y_t > \text{promise}_t])$.

#### 4.2.5 Network and graph context
Delays propagate through the hub network: a backlog at one sortation centre slows every lane through it. Two ways to use this:
- **Features from the graph:** current backlog and throughput at each hub on the planned path, linehaul departures missed, aggregated along the route.
- **Graph neural networks** over the road or hub graph, as in Google Maps' GNN ETA model (Derrow-Pinion et al., 2021), which predicts travel time on "supersegments" by message passing between neighbouring road segments. For parcels the nodes are hubs and the edges are linehaul lanes.

#### 4.2.6 The logistics decisions that use these predictions
- **Pincode serviceability.** A classifier or rule per (pincode, courier, payment mode, weight band): can this courier deliver here at an acceptable breach and RTO rate? Its output gates the pincode check on the product page.
- **Courier allocation.** For each shipment $i$ and courier $k$, combine cost and predicted risk:

$$\min_{x_{ik} \in \{0,1\}} \sum_{i,k} x_{ik}\big(\text{cost}_{ik} + \lambda\, P(\text{late}_{ik}) + \mu\, P(\text{RTO}_{ik})\big) \;\; \text{s.t.} \;\; \sum_k x_{ik} = 1,\;\; \sum_i x_{ik} \le \text{cap}_k$$

This is an assignment problem, solved as a min-cost flow or LP relaxation in batches, or greedily with capacity-aware prices online. $P(\text{late})$ comes straight from the predicted distribution: $1 - F_{ik}(\text{promise}_i)$.
- **Warehouse (fulfilment-centre) assignment.** Choose which in-stock warehouse ships the order to minimise shipping cost plus breach risk, trading off split shipments. The same predicted distributions feed it.
- **Promise as a decision.** Some teams treat the shown promise as a lever and pick the quantile per segment to maximise conversion minus breach cost, measured by experiments (see [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/)).

#### Why this stack won
- Late is much worse than early, so **quantile and distributional outputs** replaced mean regression.
- Variance changes by segment (far pincodes, sale weeks, Tier-3 last mile), so **conditional quantiles** beat a global buffer.
- Models are always somewhat wrong, and the business needs a promise kept at a stated rate, so **conformal calibration** wraps any model with a guarantee and a cheap, frequent recalibration step.
- Data is tabular and lane-structured (GBDT shines) but also huge and ID-heavy (networks shine), so **ensembles of both** are common.

### 4.3 Where it's heading (2025–2026)
- **Foundation models for spatio-temporal data:** large models pre-trained on trajectories and network states, fine-tuned for ETA and demand. Time-series foundation models (see [../05_demand_forecasting/](../05_demand_forecasting/)) are already used for hub-volume forecasts that feed ETA features.
- **LLMs for address understanding:** parsing free-text, multilingual and Hinglish addresses into structured components and geocodes, which improves last-mile ETA and serviceability, and drafting customer-facing delay explanations.
- **Generative and diffusion-style distributional models** for full arrival-time distributions, and **online conformal methods** as the standard guarantee layer.
- **Joint optimisation** of promise, allocation and routing with learned models in the loop (predict-then-optimise, decision-focused learning).

---

## 5. Worked example

```bash
cd ecommerce-ml/09_delivery_eta_and_logistics && python3 delivery_eta.py
```

**Data.** 60,000 shipments. Delivery time = seller handling (600 sellers with their own mean) + cut-off and weekend pickup delays + linehaul (air for metro–metro, surface otherwise, slower to the special zone; one courier is good in metros and bad on far lanes; linehaul is 45% slower in sale weeks outside the city) + last mile (1,500 pincodes with their own delay, larger in Tier-3, worse in monsoon) + right-skewed gamma noise whose scale grows with zone, sale week, Tier-3 and monsoon. The "routing engine" ETA knows only distance. The split is 60% train, 10% early-stopping, 10% conformal calibration, 20% test.

Actual output:
```
shipments: 60000  delivery days: mean 5.13  median 4.42  P90 8.97  max 25.2
routing-engine ETA alone: MAE 3.17 days  (it ignores pickup, hubs and last mile)

promise = P90 (days); cover = share delivered on or before the promise (target 90%)
model (P50 / P90)                  MAE pinb90  cover    metro      far    tier3     sale far+sale  days
zone SLA table (median/P90)       1.31  0.352  89.6%    89.6%    89.8%    80.9%    54.2%    46.7%  7.30
OLS mean + global buffer          0.65  0.183  89.5%    91.3%    86.2%    84.9%    76.4%    57.9%  6.11
GBDT quantile (202/178 trees)     0.54  0.152  88.9%    88.9%    88.9%    89.1%    86.9%    86.7%  6.04
GBDT + conformal (global)         0.54  0.152  89.4%    89.4%    89.3%    89.4%    87.3%    86.7%  6.06
GBDT + conformal (per segment)    0.54  0.152  89.5%    89.7%    89.0%    89.6%    90.5%    92.9%  6.08
DeepETA-lite + id embeddings      0.58  0.176  86.7%    89.4%    81.5%    82.4%    76.1%    70.9%  5.91
DeepETA-lite (history feats)      0.55  0.153  91.8%    92.6%    90.2%    89.7%    89.0%    88.1%  6.18
DeepETA-lite + conformal (seg)    0.55  0.153  88.8%    88.6%    89.2%    87.4%    89.8%    93.6%  6.05
GBDT+net average + conformal      0.53  0.150  89.0%    88.9%    89.2%    88.4%    90.2%    93.1%  6.04

per-segment conformal shifts added to the P90 (days):
  near, normal  GBDT +0.02   DeepETA-lite -0.17
  near, sale    GBDT +0.15   DeepETA-lite -0.22
  far, normal   GBDT -0.04   DeepETA-lite -0.11
  far, sale     GBDT +0.86   DeepETA-lite +0.58
```

`MAE` is for the P50, `pinb90` is the pinball loss of the final P90 promise, `days` is the mean promise length.

### How to read it
1. **A physical ETA alone is far off** (MAE 3.17 days) because it ignores pickup, hub dwell and last mile. That is why DeepETA-style models learn a *residual* over it rather than replace it.
2. **Overall coverage hides everything.** The zone SLA table keeps 89.6% of promises overall, which looks perfect, but only 54% in sale weeks, 47% for far + sale shipments and 81% for Tier-3 pincodes. And it is the slowest promise (7.30 days on average), because one P90 per zone must cover the worst pincodes in that zone.
3. **OLS + global buffer** halves the MAE (0.65) and is still about 90% overall, but the constant buffer over-protects metros (91.3%) and leaves far + sale at 57.9%. Heteroscedastic delay needs a conditional quantile.
4. **Quantile GBDT** cuts the P50 MAE to 0.54 and the P90 pinball loss from 0.183 to 0.152, with coverage close to 90% in every segment (86.7% to 89.1%), and a shorter average promise (6.04 days, 1.3 days shorter than the SLA table). It found the zone × sale congestion interaction on its own.
5. **Global conformal** fixes the overall level (88.9% → 89.4%) but cannot fix a segment that is under-covered. **Per-segment conformal** adds +0.86 days to far + sale shipments and almost nothing elsewhere, raising sale-week coverage to 90.5% and far + sale to 92.9% (slightly above target, because that calibration group has only about 200 rows and the finite-sample rule is conservative). The average promise grows by only 0.04 days.
6. **DeepETA-lite with raw seller and pincode ID embeddings overfits** (MAE 0.58, far + sale coverage 70.9%). With 36k training rows and 1,500 pincodes, each pincode embedding sees about 24 examples. Replace raw IDs with rolling-history features and the same network matches the GBDT (MAE 0.55, pinball 0.153). At production scale, with orders of magnitude more data, ID embeddings become an advantage.
7. **The network's raw P90 is mis-calibrated in the other direction** (91.8% overall, so the promise is longer than needed). Per-segment conformal pulls it back with negative shifts (−0.17 days in the main segment). Conformal corrects in both directions.
8. **The ensemble** (average of GBDT and network quantiles, then per-segment conformal) is best on both point and quantile error (MAE 0.53, pinball 0.150) with about 90% coverage in each segment and a 6.04-day average promise.

---

## 6. Evaluation

### Offline metrics

| Metric | Formula | What it tells you |
|---|---|---|
| MAE (of P50) | $\frac{1}{n}\sum \lvert y_i - \hat q_{50,i} \rvert$ | Point accuracy, in days; robust to the long tail |
| Pinball loss at $\tau$ | $\frac{1}{n}\sum \rho_\tau(y_i - \hat q_{\tau,i})$ | Quality of the quantile itself (proper scoring rule for that quantile) |
| Coverage | $\frac{1}{n}\sum \mathbb{1}[y_i \le \text{promise}_i]$ | Promise kept rate; target $1 - \alpha$ |
| Conditional coverage | coverage within each segment | The number that actually breaks: far, sale, Tier-3, courier, seller tier |
| Sharpness | mean promise length, or mean $q_{90} - q_{50}$ | Among models with correct coverage, shorter is better |
| CRPS | $\int (F(z) - \mathbb{1}[y \le z])^2\, dz$, or the average pinball over many $\tau$ | Whole-distribution quality for distributional models |
| Lateness when late | $E[Y - \text{promise} \mid Y > \text{promise}]$ | One day late and five days late are not the same failure |

Report coverage **and** sharpness together: a promise of 30 days has 100% coverage. Regression metric definitions are in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/). Backtest with a time-based split and include at least one sale event in the test period.

### Online metrics
- **Primary:** conversion (or revenue per visitor) at the shown promise, and promise-kept rate.
- **Secondary:** cancellations before delivery, "where is my order" contacts, delivery-related negative reviews, COD refusal rate.
- **Guardrails:** promise-kept rate per segment (far pincodes, Tier-3, sale week), courier cost per shipment.

### Why offline and online disagree
- **The promise changes behaviour.** A shorter promise brings in more impulse orders, which have higher cancellation and refusal rates.
- **Allocation feedback.** Couriers are chosen using the model, so the online mix of (lane, courier) differs from the training mix.
- **Drift.** Sale-week volume, monsoon and hub outages break the exchangeability conformal relies on; online coverage drops unless calibration uses a recent window.
- **Calendar conversion.** A model accurate in hours can still miss the promise date because of cut-offs and holidays applied at serving.

---

## 7. Serving and production notes
- **Latency and volume.** The product-page promise is requested far more often than orders are placed. Cache predictions per (seller or warehouse, destination pincode, courier, day), recompute every few hours or when network state changes, and serve from a key-value store. GBDT and small networks both score in well under a millisecond.
- **Retraining.** Daily or weekly retraining for the model; **recalibrate the conformal shifts much more often** (hourly or daily on the last few days of deliveries). Recalibration is cheap and is the main defence against drift.
- **Sale events.** Pre-compute expected backlog features from forecasted volume ([../05_demand_forecasting/](../05_demand_forecasting/)); widen promises proactively rather than waiting for breaches.
- **Cold start.** New sellers: use category and region priors for handling time, then shrink toward the seller's own history. New pincodes: back off to district and state lane statistics.
- **Monitoring.** Daily coverage and mean lateness per segment, pinball loss on recent deliveries, censoring rate (cancelled or lost), courier scan-quality checks.
- **Post-order updates.** After each scan, re-predict the remaining legs and alert the customer early when the shipment is at risk.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Promising the predicted mean | Right-skewed delays mean the mean is kept only about 60% of the time | Promise a quantile chosen from the cost ratio |
| One global safety buffer | Over-promises in metros, under-promises far pincodes in sale weeks (demo: 57.9%) | Conditional quantiles plus per-segment conformal |
| Reading only overall coverage | 90% overall can hide 47% in the segment customers complain about | Report conditional coverage per segment |
| Reporting coverage without sharpness | Padding every promise looks "accurate" | Report promise length and pinball loss alongside |
| Dropping cancelled and lost shipments | Biases the label toward fast deliveries | Survival / censored loss, or track the drop rate |
| Raw high-cardinality ID embeddings on small data | Memorises noise (demo: MAE 0.58, far + sale 70.9%) | Rolling-history encodings, regularisation, more data, or hierarchical backoff |
| Separate quantile models that cross | P90 below P50 for some rows | Sort outputs, or a non-crossing parameterisation (softplus gap) |
| Static calibration during a sale | Coverage collapses as delays grow | Recent-window or adaptive conformal, recalibrated hourly |
| Post-order features in the product-page model | Great offline, unavailable at browse time | Separate browse-time and post-order models |
| Ignoring the business calendar | Accurate durations, wrong dates | Convert durations to dates with cut-offs, Sundays and holidays |
| Courier scan errors used as labels | Fake "delivered" or "attempted" scans corrupt training | Cross-check with customer confirmation and GPS |

---

## 9. Interview questions

**1. Why predict a quantile instead of the mean for a delivery promise?**
Late costs much more than early. Minimising $E[c_{\text{late}}(Y - q)^+ + c_{\text{early}}(q - Y)^+]$ gives $F(q^*) = c_{\text{late}}/(c_{\text{late}} + c_{\text{early}})$, a quantile. With a 9:1 cost ratio that is the P90. Delays are also right-skewed, so the mean is a poor promise.

**2. Show that the pinball loss is minimised by the quantile.**
$\frac{d}{dq} E[\rho_\tau(Y - q)] = -\tau P(Y > q) + (1 - \tau) P(Y < q) = P(Y < q) - \tau$. Setting this to zero gives $P(Y < q) = \tau$.

**3. How does LightGBM fit a quantile objective, given the gradient is only a sign?**
Gradients $\mathbb{1}[y < F] - \tau$ with unit hessian decide the tree structure; then each leaf's value is re-set to the $\tau$-quantile of the residuals in that leaf (leaf renewal), so steps have the right size.

**4. Your P90 model has 90% coverage overall. Are you done?**
No. Check conditional coverage by zone, tier, courier, seller tier and sale week, and check sharpness. Fix under-covered segments with per-segment (Mondrian) conformal shifts or better features for those segments.

**5. Explain split conformal calibration and its guarantee.**
On a calibration set compute $s_i = y_i - \hat q(x_i)$ and take the $\lceil (n+1)(1-\alpha) \rceil$-th smallest as $\hat c$. Then $P(Y \le \hat q(X) + \hat c) \ge 1 - \alpha$ for exchangeable data, for any model. It is marginal only, needs exchangeability (breaks under drift), and costs one held-out set.

**6. How do you keep the promise calibrated during Big Billion Days?**
Calibrate on a recent sliding window and recalibrate hourly; use adaptive conformal updates; add sale-load features (forecasted volume, current hub backlog) so the model itself widens; pre-emptively widen promises for lanes forecast to be congested.

**7. What is the DeepETA idea, and when would you use a network over GBDT?**
Predict a residual over a physical routing ETA, embed every feature (bucketise continuous ones), mix embeddings with a transformer or MLP, and train with an asymmetric loss. Use it at very large scale with many high-cardinality IDs and continuous retraining; at small scale GBDT with good target encodings usually matches it, and ensembles of both are common.

**8. How would you model delivery time when some shipments are cancelled or lost?**
They are right-censored at the cancellation time. Use a survival formulation (e.g. a hazard model or a censored quantile loss), or at minimum monitor censoring by segment; dropping them biases ETAs downward.

**9. How would you allocate shipments to couriers using the ETA model?**
For each shipment and courier, cost = shipping price + $\lambda P(\text{late})$ + $\mu P(\text{RTO})$, with $P(\text{late}) = 1 - F_{ik}(\text{promise})$ from the predicted distribution. Solve the capacity-constrained assignment as min-cost flow or an LP in batches. Keep a small randomised share for unbiased courier comparisons.

**10. How would you decide whether a pincode is serviceable for COD?**
Per (pincode, courier, payment mode), estimate delivery success and RTO rates with hierarchical smoothing (pincode → district → state), and mark serviceable when expected margin after RTO and breach costs is positive. Re-evaluate as couriers add coverage. Link to the RTO model in [../07_fraud_and_rto/](../07_fraud_and_rto/).

**11. Leg-level models or one end-to-end model?**
Legs (handling, first mile, linehaul, last mile) help debugging and post-order updates after each scan. End-to-end captures correlation between legs and directly optimises the promise. A common design: end-to-end for the promise, legs for tracking and alerts.

**12. Offline the new model shortens promises by a day at the same coverage, but online breaches rise. Why?**
Shorter promises shift the order mix (more impulse and far orders), allocation changes the lane–courier mix, calibration was done on a pre-drift window, or the calendar conversion applied cut-offs differently. Check segment coverage on live traffic and recalibrate on recent deliveries.

---

## 10. References
- Koenker, R., Bassett, G. (1978). *Regression Quantiles.* Econometrica 46(1).
- Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics 29(5). (Quantile / LAD TreeBoost.)
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Duan, T. et al. (2020). *NGBoost: Natural Gradient Boosting for Probabilistic Prediction.* ICML.
- Uber Engineering (2022). *DeepETA: How Uber Predicts Arrival Times Using Deep Learning.* Uber engineering blog.
- Derrow-Pinion, A. et al. (2021). *ETA Prediction with Graph Neural Networks in Google Maps.* CIKM.
- Vovk, V., Gammerman, A., Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer. (Conformal prediction, including Mondrian conformal.)
- Romano, Y., Patterson, E., Candès, E. (2019). *Conformalized Quantile Regression.* NeurIPS.
- Angelopoulos, A., Bates, S. (2023). *Conformal Prediction: A Gentle Introduction.* Foundations and Trends in Machine Learning.
- Gibbs, I., Candès, E. (2021). *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS.
- Gneiting, T., Raftery, A. (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation.* JASA. (Pinball loss and CRPS.)
- Repo: [linear regression](../../ml-coding/01_linear_regression/), [gradient boosting](../../ml-coding/13_gradient_boosting/), [self-attention](../../ml-coding/12_self_attention/), [optimizers (Adam)](../../ml-coding/11_optimizers/), [evaluation metrics](../../ml-coding/08_evaluation_metrics/), [A/B testing](../../ml-coding/15_ab_testing/), [RTO and fraud](../07_fraud_and_rto/), [demand forecasting](../05_demand_forecasting/).
