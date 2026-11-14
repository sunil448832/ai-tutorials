# 10 · Customer Analytics: churn, lifetime value and uplift-based targeting

Marketing and CRM teams ask three questions about every customer: *will they keep buying?* (churn), *how much are they worth?* (CLV), and *should we spend money on them, and how?* (targeting). The third is the one that costs or makes money directly, and it's a **causal** question. A model that predicts who will buy is not a model of who will buy *because of* the coupon.

Today's industry stack looks like this:
- **GBDT churn and CLV models** over RFM plus behavioural-sequence features, with deep sequence models where the data volume justifies them.
- **Uplift models** (S/T/X/DR/R meta-learners, causal forests) trained on randomized campaign data.
- **Budget-constrained allocation** on top of the uplift estimates.

RFM segmentation and BG/NBD appear here only as the baselines.

Files:
- `customer_analytics.py`: NumPy-only demo. It covers RFM + k-means (baseline); churn with a recency rule, logistic regression, and a from-scratch histogram GBDT; GBDT CLV vs a naive run-rate; and S/T/X/DR-learners and an honest causal forest on a randomized coupon campaign, scored by Qini, uplift@20% and profit under a budget.

---

## 1. The business problem

| Decision | Where it shows up | Money metric |
|---|---|---|
| Who gets a coupon / cashback / free-delivery offer | App push, WhatsApp/SMS, in-app banners, "special price for you" | **Incremental** GMV or margin per rupee of incentive |
| Who gets a win-back campaign | Lapsed-user journeys, pre-sale reactivation before Big Billion Days-style events | Reactivated buyers net of cannibalisation |
| How much to spend acquiring or retaining a customer | Performance-marketing bids, loyalty tiers | CLV / CAC ratio, payback period |
| Who should *not* be contacted | Notification fatigue, opt-outs, uninstalls | Uninstall and unsubscribe rate |
| Prioritising support / VIP treatment | Escalation queues, return-policy leniency | Retention of high-value customers |

Indian context that changes the modelling:
- **Price-sensitive Tier-2/3 buyers on low-AOV baskets.** A ₹30 coupon on a ₹250 order is a 12% discount, so incentives are expensive relative to margin. Blanket couponing usually loses money. You see this in the demo: random targeting has negative profit.
- **Many one-time buyers.** In social/reseller commerce, a large share of signups place a single order. "Churn" is the default outcome, not an exception.
- **COD and returns.** An order isn't revenue until it's delivered and not returned. RTO-heavy customers can have *negative* CLV (see [../07_fraud_and_rto/](../07_fraud_and_rto/)).
- **Sale events** shift baselines: everyone buys during the sale. Uplift measured in a sale week doesn't carry over to a normal week, and the reverse holds too.
- **Channel cost differs a lot.** Push is nearly free, WhatsApp/SMS cost per message, and coupons cost only when redeemed. The objective has to price each one.

The system-design view (feature store, campaign pipeline) is in [../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md) (Case Study 8 on the feature store). Experiment mechanics are in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

---

## 2. Problem formulation

### Churn (non-contractual)
E-commerce has no cancellation event, so you **define** churn.

- **Unit:** customer × snapshot date $t_0$.
- **Label:** $y = 1$ if the customer places no (delivered) order in $(t_0, t_0 + H]$, for example $H = 90$ days, among customers active in a lookback window.
- **Label delay:** you learn the label $H$ days after $t_0$, so the newest trainable snapshot is $t_0 = \text{today} - H$.
- **Leakage traps:** features computed after $t_0$ (such as "total orders" from a current-state table), or campaign exposure after $t_0$. Build every feature with point-in-time joins.

### CLV
- **Label:** spend (or margin) in $(t_0, t_0 + H]$. It's **zero-inflated** (most customers spend 0 in any window) and heavy-tailed.
- **Use:** rank customers for budget, set acquisition bids, and serve as a regression target with a ZILN or log1p transform.

### Uplift (the causal one)
Potential outcomes $Y(1)$ (with coupon) and $Y(0)$ (without). The target is the **conditional average treatment effect**:
$$\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x].$$
You never observe both outcomes for one customer, which is the fundamental problem of causal inference. Identification needs **unconfoundedness**, $\{Y(0), Y(1)\} \perp T \mid X$. A randomized campaign (an RCT, even a small holdout) gives you this for free, with known propensity $e(x) = P(T = 1 \mid x)$.

The four quadrants:

| | Buys without coupon | Doesn't buy without coupon |
|---|---|---|
| **Buys with coupon** | Sure thing ($\tau \approx 0$, coupon is pure cost) | **Persuadable** ($\tau > 0$, target these) |
| **Doesn't buy with coupon** | Sleeping dog ($\tau < 0$, contact hurts) | Lost cause ($\tau \approx 0$) |

A response model, $P(Y = 1 \mid T = 1, x)$, ranks sure things at the top. A churn model ranks lost causes at the top. Neither one ranks persuadables.

---

## 3. Data & features

| Table | Columns |
|---|---|
| `orders` | customer_id, order_id, ts, gmv, margin, payment_mode (COD/prepaid), coupon_id, status (delivered/RTO/returned) |
| `events` | customer_id, ts, event (app_open, search, view, add_to_cart, wishlist), item, category |
| `campaigns` | campaign_id, customer_id, arm (treatment/control), channel, sent_ts, cost |
| `support` | customer_id, ticket_ts, reason, resolution |
| `customers` | signup_ts, pincode → tier, acquisition channel, device |

Feature families (all computed as of $t_0$):

| Family | Features |
|---|---|
| RFM | recency (days since last order), frequency (orders in 365 days), monetary (AOV and total), tenure |
| Rhythm | Inter-purchase-time mean/SD, **recency ÷ typical gap** (`ipt_ratio`), days to the next expected purchase |
| Engagement sequence | Weekly sessions for the last 12 weeks, last-4 vs previous-8 weeks, slope of the trend, weeks since the last session, cart abandons, searches with no click |
| Price sensitivity | Share of orders using a coupon (`disc_share`), average discount depth, response to past campaigns |
| Experience | Return rate, RTO rate, late deliveries, support tickets, cancellation reasons |
| Payment | COD share, failed prepaid attempts |
| Context | Tier, pincode serviceability, device, acquisition channel |
| Category | Share of spend by L1 category, last category browsed |

The **sequence** family is what modern churn models add on top of RFM. Disengagement shows up in app opens and searches weeks before it shows up in orders. In the demo, this family alone takes AUC from 0.88 to 0.97.

---

## 4. Models

### 4.1 Baselines (what you must beat)

- **Segmentation:** score R, F and M into quintiles (an RFM cell such as "555"), or run k-means on standardised log-RFM ([../../ml-coding/04_kmeans/](../../ml-coding/04_kmeans/)), then label the segments ("Champions", "At risk", "Hibernating"). It's descriptive and easy to explain, but every customer in a segment gets the same action.
- **Churn:** "recency > 60 days" or logistic regression on RFM.
- **CLV:** a run-rate (past spend × horizon / tenure). The classical probabilistic alternative is **BG/NBD + Gamma-Gamma** (Fader, Hardie & Lee 2005). Purchases while alive follow Poisson($\lambda$) with $\lambda \sim$ Gamma; after each purchase the customer "dies" with probability $p \sim$ Beta; the Gamma-Gamma model handles spend per order. It needs only (recency, frequency, T, monetary), so it's a strong baseline when there are no other features. It can't use engagement, price or experience signals.
- **Targeting:** send to everyone, or to a segment, or rank by churn risk or by response probability.

### 4.2 Current industry approach

#### (a) Churn and CLV with gradient-boosted trees (plus sequence features)

GBDT (XGBoost, LightGBM, CatBoost) is still the default for tabular customer models. It handles mixed-scale raw features and missing values, learns interactions with no manual crosses, is robust to monotone transforms, and trains in minutes on tens of millions of rows. The second-order objective, at iteration $m$ with $g_i = \partial \ell/\partial F$ and $h_i = \partial^2 \ell/\partial F^2$:
$$\text{leaf value } w^* = -\frac{\sum_{i\in \text{leaf}} g_i}{\sum_{i \in \text{leaf}} h_i + \lambda},\qquad \text{gain} = \frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}.$$
For log-loss, $g = p - y$ and $h = p(1-p)$. **Histogram** training bins each feature into about 32–256 quantile bins. Each node then needs one `bincount` of $g$ and one of $h$ per feature, $O(n \cdot p)$ per level, instead of sorting. The demo's `GBDT` class implements this with an offset trick, so a whole node takes a single `bincount` (derivation in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/)).

**CLV regressor:** the same GBDT with squared loss on $\log(1 + \text{spend})$, or a two-part model $P(\text{spend} > 0) \times E[\text{spend} \mid > 0]$. The deep version is the **ZILN loss** (Wang et al. 2019, Google). A network outputs $(p, \mu, \sigma)$ for a zero-inflated lognormal, and the loss is $-\log\big[(1-p)\,\mathbb{1}[y=0] + p\,\text{LogNormal}(y;\mu,\sigma)\,\mathbb{1}[y>0]\big]$. It gives a calibrated mean and quantiles in one model.

**Sequence models** (when data is large): a GRU or transformer over the raw event stream (event type, category, price bucket, Δt embeddings), pooled and fed to a churn or CLV head, often trained multi-task. They beat hand-built sequence features once you have tens of millions of customers with rich logs. Many teams instead feed the sequence model's embedding into the GBDT.

#### (b) Uplift: meta-learners

Data: $(X_i, T_i, Y_i)$ from a randomized campaign with $e(x) = P(T = 1 \mid x)$ (0.5 in the demo). Write $\mu_t(x) = \mathbb{E}[Y \mid X = x, T = t]$. Any regressor can be the base learner; GBDT is the usual choice.

| Learner | Recipe | Strength | Weakness |
|---|---|---|---|
| **S-learner** | Fit one model $\mu(x, t)$; $\hat\tau(x) = \hat\mu(x,1) - \hat\mu(x,0)$ | Uses all data in one model, stable | Regularisation can ignore $t$ and shrink $\hat\tau$ toward 0 |
| **T-learner** | Fit $\hat\mu_1$ on treated rows and $\hat\mu_0$ on control rows; $\hat\tau = \hat\mu_1 - \hat\mu_0$ | Simple, flexible | The two models' errors don't cancel, so the difference is noisy when $\tau$ is small relative to $\mu$ |
| **X-learner** (Künzel et al. 2019) | (1) T-learner models. (2) Imputed effects $D^1_i = Y_i - \hat\mu_0(X_i)$ for treated rows and $D^0_i = \hat\mu_1(X_i) - Y_i$ for control rows. (3) Regress them: $\hat\tau_1$ on $D^1$, $\hat\tau_0$ on $D^0$. (4) $\hat\tau(x) = e(x)\hat\tau_0(x) + (1-e(x))\hat\tau_1(x)$ | Handles unbalanced arms (a small control group), and models $\tau$ directly | Several models to fit |
| **DR-learner** (Kennedy 2023) | Cross-fit $\hat\mu_0, \hat\mu_1, \hat e$; pseudo-outcome $\tilde Y = \hat\mu_1 - \hat\mu_0 + \frac{T(Y-\hat\mu_1)}{\hat e} - \frac{(1-T)(Y-\hat\mu_0)}{1-\hat e}$; regress $\tilde Y$ on $X$ | Doubly robust: consistent if either the outcome models or the propensity are right; $\mathbb{E}[\tilde Y \mid X] = \tau(X)$ | High-variance pseudo-outcomes when $e$ is near 0 or 1 |
| **R-learner** (Nie & Wager 2021) | Cross-fit $\hat m(x) = E[Y \mid x]$ and $\hat e(x)$; minimise $\sum_i\big[(Y_i - \hat m(X_i)) - (T_i - \hat e(X_i))\,\tau(X_i)\big]^2 + \Lambda(\tau)$ | The orthogonalised loss cancels first-order errors in the nuisance models (same idea as DML, [../06_pricing_and_discounts/](../06_pricing_and_discounts/)) | Needs a learner that accepts weights (weight $(T-\hat e)^2$, target $\frac{Y-\hat m}{T-\hat e}$) |

Cross-fitting: split the data into folds, fit the nuisance models ($\mu$, $e$, $m$) on the other folds, and compute pseudo-outcomes on the held-out fold. That stops overfit nuisance models from leaking into $\hat\tau$. The demo uses 2-fold cross-fitting for the DR-learner.

With observational (non-randomized) data, estimate $e(x)$ with a classifier, check **overlap** (trim customers with $\hat e \notin [0.05, 0.95]$), and don't trust any uplift model you can't validate on a randomized holdout.

#### (c) Causal forests

A causal tree (Athey & Imbens 2016) splits to make the **treatment effect** differ between children, not to predict $Y$. For a candidate split into L/R, with $\hat\tau_L = \bar Y_{T,L} - \bar Y_{C,L}$ and so on, maximise
$$n_L\,\hat\tau_L^2 + n_R\,\hat\tau_R^2 \quad(\text{equivalently, the variance of } \hat\tau \text{ across leaves}),$$
subject to a minimum number of treated *and* control units per leaf. **Honesty** means one half of the sample chooses the splits and the other half estimates the leaf effects, which removes the bias from re-using the data that picked the split and makes valid confidence intervals possible. A **causal forest** (Wager & Athey 2018) averages many honest trees grown on subsamples with feature subsampling. Generalized random forests (Athey, Tibshirani & Wager 2019) generalise this to local moment equations, with orthogonalisation through $\hat m$ and $\hat e$ for observational data. Libraries: `grf` (R), EconML (Python, Microsoft), CausalML (Python, Uber).

Pseudo-algorithm (the demo's `CausalForest`):
```
for b in 1..B:
    S = random half of the training rows
    S_split, S_est = split S into two halves
    grow tree on S_split: at each node, over a random subset of features and quantile bins,
        pick the split maximising n_L*tau_L^2 + n_R*tau_R^2 - n*tau^2
        with >= min_arm treated and control rows on each side; stop at max depth
    for each leaf: tau_leaf = mean(Y | T=1) - mean(Y | T=0) using S_est rows only   # honesty
tau_hat(x) = average over trees of tau_leaf(x)
```
Cost: about $O(B \cdot \text{depth} \cdot p \cdot n)$ with histograms. It parallelises over trees.

#### (d) From $\hat\tau$ to a decision: budget-constrained targeting

Each customer has an expected incremental profit from treatment, $\pi_i = \hat\tau_i \cdot \text{margin} - c_i(\hat\tau_i)$. The cost of a redeemed coupon is paid on *all* coupon orders, including the sure things: $c_i = \text{cost} \cdot (\hat p_{0,i} + \hat\tau_i)$. With a budget $B$:
$$\max_{z \in \{0,1\}^n} \sum_i z_i \pi_i \quad \text{s.t.}\quad \sum_i z_i\, c_i \le B.$$
That's a knapsack problem, and the greedy solution, ranking by $\pi_i / c_i$, is near-optimal at this scale. With several treatments (₹20 vs ₹50 coupon, or free delivery), solve the Lagrangian $\max_{k} [\hat\tau_{ik}\,\text{margin} - \lambda\, c_{ik}]$ per customer and tune $\lambda$ until spend meets the budget. **Never treat customers with $\hat\pi_i < 0$**, even when there's budget left over.

### 4.3 Where it's heading (2025–2026)

- **Foundation models over customer event sequences:** large transformers pretrained on everyone's event logs (next-event prediction), whose embeddings feed churn, CLV, uplift and recsys heads. This is the same move as in recommendations ([../03_recommendations/](../03_recommendations/)).
- **Sequential decisioning:** contextual bandits and offline RL for *which* offer, on *which* channel, *when*, with off-policy evaluation (IPS/DR estimators) on logged randomized data before any online test.
- **Uplift for multiple treatments and continuous doses** (discount depth as a dose), combined with elasticity models ([../06_pricing_and_discounts/](../06_pricing_and_discounts/)).
- **LLM-generated messaging:** personalised creatives, with the uplift model deciding *whether* to send and a bandit choosing *which* creative. Evaluation still needs randomized holdouts.

---

## 5. Worked example (`customer_analytics.py`)

Simulator (40,000 customers):
- A BG/NBD-like process: each customer buys at rate $\lambda \sim \text{Gamma}$ while "alive" and dies at an exponential time.
- Weekly app sessions for the last 12 weeks, which **fade over the 8 weeks before death**.
- Tier, coupon affinity, COD share and returns.
- Churn label: no order in the 90 days after the snapshot.
- Coupon campaign: randomized 50/50, outcome is an order within 30 days.
- True uplift is largest for alive, coupon-affine, Tier-2/3 customers who weren't going to buy anyway. It's slightly negative for full-price loyalists (sleeping dogs) and near zero for lapsed customers.

```bash
cd ecommerce-ml/10_customer_analytics && python3 customer_analytics.py
```

Actual output (about 11 s on an idle laptop CPU, about 30 s on a loaded one):
```
customers=40000  churn rate (no order in next 90d)=0.466  coupon: treated=0.50  conv T=0.454 C=0.413  true ATE=+0.0370

============================================================================
PART A  RFM + k-means segmentation (baseline)
============================================================================
inertia by k: k=2:7880  k=3:6114  k=4:5145  k=5:4563  k=6:3922  k=7:3604
seg   size  recency  freq   AOV  churn true uplift
0     7405        8    12   635   0.16      +0.026
1    11207       12    11   288   0.22      +0.029
2     9789      101     3   646   0.69      +0.045
3    11599      116     2   271   0.71      +0.046
mean within-segment SD of true uplift = 0.054 (vs overall SD 0.055): segments hide most of the heterogeneity

============================================================================
PART B  churn prediction and 90-day CLV
============================================================================
churn model                            ROC-AUC  top-10% lift
recency rule (score = recency)           0.877          2.11
logistic regression on RFM               0.877          2.11
LR, all features (raw)                   0.968          2.16
LR, all features (log-transformed)       0.969          2.16
GBDT on RFM only                         0.884          2.13
GBDT, RFM + sequence features            0.970          2.16
(two GBDT fits: 1.9s)
most-used GBDT split features: sess_last4(204), sess_prev8(133), weeks_since_session(126), sess_trend(123), recency(103)

90-day CLV     MAE (Rs)   spend captured by top 20%
naive run-rate     1256                       0.594
GBDT (log1p)        640                       0.665
oracle                0                       0.749

============================================================================
PART C  coupon uplift (randomized campaign, 50/50)
============================================================================
(meta-learners 4.2s, causal forest 1.6s)

targeting policy           Qini coef uplift@20% true@20% corr(tau)  profit@20% (Rs)
random                         -5.57      0.043    0.038      0.00          -16,533
response model P(Y|T=1)       -16.48     -0.008    0.006      0.03         -104,947
churn-risk targeting            6.60      0.007    0.011     -0.11            8,343
RFM segment ATE                 5.21      0.030    0.046      0.14           18,315
S-learner                     104.87      0.105    0.102      0.69           44,121
T-learner                      39.97      0.067    0.086      0.45           20,890
X-learner                      80.82      0.086    0.095      0.60           31,999
DR-learner                     60.84      0.073    0.090      0.54           25,599
causal forest (honest)         81.88      0.084    0.090      0.55           29,297
oracle (true tau)             158.12      0.125    0.127      1.00           65,885
Qini coef = mean gap between the Qini curve and the random line (incremental
conversions, observed outcomes on the test half). true@20% uses the simulator's tau.

total runtime 10.8s
```

How to read it:

**Part A: RFM segments describe, but they don't decide.** The four k-means segments are the familiar ones: two recent, frequent groups (low and high AOV) with churn of 0.16–0.22, and two lapsed groups with churn around 0.70. True uplift barely differs between segments (+0.026 to +0.046). The within-segment SD of uplift (0.054) is almost the overall SD (0.055), so segment membership explains only about $1 - (0.054/0.055)^2 \approx 4\%$ of the variance in who responds to a coupon. Targeting by segment leaves nearly all of the heterogeneity on the table.

**Part B: features beat model class.**
- The recency rule and RFM logistic regression both reach AUC 0.877, and GBDT on RFM gets 0.884. RFM has little left to give.
- Adding the **engagement-sequence** features moves *every* model to about 0.97, and the GBDT's most-used splits are all session features. The signal is the fade in app usage before orders stop.
- GBDT (0.970) is only marginally ahead of logistic regression (0.968–0.969) here, because the simulator's signal is close to monotone. On real data, with missing values, many raw counters and interactions such as "high return rate *and* COD", the GBDT gap is usually larger, and you skip the manual transforms. Don't claim a model-class win that the data doesn't show.
- Top-10% lift is capped at $1/0.466 \approx 2.15$ (all churners), and every sequence model reaches it (2.16 is rounding). AUC differences come from the middle of the ranking.
- CLV: the GBDT on log1p spend halves MAE compared with the run-rate (₹1,256 → ₹640). Its top 20% captures 66.5% of future spend vs 59.4% for the run-rate (the oracle gets 74.9%).

**Part C: targeting a coupon to 20% of customers.**
- **Random** targeting has positive uplift (+0.043), but the profit is **negative (−₹16.5k)**: most redemptions come from people who would have bought anyway, and the coupon is pure cost for them.
- **The response model is the worst policy** (−₹105k, uplift ≈ 0). It picks the customers most likely to buy *with* a coupon, who are exactly the sure things (and some sleeping dogs).
- **Churn-risk targeting** has near-zero uplift (0.007). High churn risk here mostly means lapsed customers (lost causes), and the coupon doesn't bring them back.
- **RFM segment ATE** is slightly positive. A segment-level effect can't rank customers within a segment.
- **Every meta-learner and the causal forest** has a clearly positive Qini and profit. The S-learner was best on this simulator (Qini 104.9, ₹44.1k), then the causal forest (81.9), X-learner (80.8), DR (60.8) and T-learner (40.0). The oracle, ranking by true $\tau$, reaches 158.1 / ₹65.9k, so there's still headroom.
- **T is the weakest meta-learner**, as theory predicts. $\tau$ (about 0.04) is small next to $\mu$ (about 0.4), so the difference of two separately regularised models is mostly noise. The X-learner fixes this by modelling $\tau$ directly.
- **Don't take the ranking of learners as a universal truth.** Random targeting's Qini of −5.57 (true value 0) shows the noise level at $n = 20{,}000$ test customers. In practice you compare learners with Qini on a held-out randomized set, with bootstrap CIs, and often ensemble them. The S-learner did well here because a depth-3 GBDT with $T$ as a feature can capture the interactions ($T \times$ affinity × tier) that drive $\tau$. When effects are tiny or $T$ is weak among many features, it tends to shrink $\hat\tau$ toward zero.

---

## 6. Evaluation

### Offline

| Model | Metric | Formula / note |
|---|---|---|
| Churn | ROC-AUC | Ranking quality; $P(s_\text{churner} > s_\text{non-churner})$ (Mann-Whitney; see [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/)) |
| | PR-AUC, lift@k | When the churn base rate is low, or when you only act on the top decile |
| | Calibration (Brier, reliability curve) | Needed if $p$ feeds an expected-value calculation |
| CLV | MAE / RMSE on spend, MAE on log | Heavy tails make RMSE dominated by whales |
| | Normalised Gini / spend captured by top-$k$% | What budgeting actually uses (ranking) |
| | Decile calibration | Mean predicted vs mean actual spend per predicted decile |
| Uplift | **Qini curve** | $Q(k) = Y_T(k) - Y_C(k)\,\frac{N_T(k)}{N_C(k)}$, where $Y_\cdot(k)$ and $N_\cdot(k)$ are conversions and counts among the top-$k$ ranked customers in each arm |
| | Qini coefficient | Area between $Q(k)$ and the straight line from $(0,0)$ to $(n, Q(n))$ (the demo reports its mean over $k$) |
| | Uplift curve / AUUC | $U(k) = \Big(\frac{Y_T(k)}{N_T(k)} - \frac{Y_C(k)}{N_C(k)}\Big)\,(N_T(k)+N_C(k))$ |
| | Uplift@k% | Treated minus control conversion rate in the top $k$% |
| | Policy value (IPS) | $\hat V(\pi) = \frac{1}{n}\sum_i \frac{Y_i\,\mathbb{1}[T_i = \pi(X_i)]}{P(T_i = \pi(X_i))}$, estimated from RCT data, and directly in money if $Y$ is profit |

Uplift metrics **need randomized data**, because they compare treated and control customers inside the same score bucket. On observational data, these curves are as confounded as the model.

### Online
- **Always keep a global holdout** (for example 5–10% who never get the campaign) so you can measure *incremental* conversions, GMV and margin of the whole program, not just the redemption rate.
- **Policy A/B test:** arm 1 is targeted by the uplift model, arm 2 by the old rule, and each arm has its own random control. Compare incremental profit per rupee spent ([../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/); CUPED helps a lot for spend metrics).
- **Guardrails:** unsubscribe/uninstall rate, notification opt-outs, return and RTO rate of coupon orders, and long-term frequency (do coupons train customers to wait for coupons?).

### Why offline and online disagree
- **Interference and cannibalisation:** a coupon shifts an order earlier (forward-buying) instead of creating one. A 30-day outcome overstates the 90-day effect.
- **Effects aren't stationary:** uplift measured before a sale event doesn't hold during it, and coupon fatigue builds up across repeated campaigns.
- **The training campaign differs from the deployment campaign** in creative, channel or coupon value, so $\tau$ doesn't transfer.
- **Churn AUC vs retention impact:** a highly accurate churn model can produce zero retention gain if the flagged customers aren't persuadable (see Part C: churn-risk targeting).

---

## 7. Serving & production notes

- **Batch scoring** daily or weekly into the CRM / campaign tool. There's no real-time requirement except for triggered journeys (cart abandonment), which use lightweight real-time features.
- **Point-in-time features** from a feature store. Train/serve skew in "days since last order" is a classic bug when one side uses UTC and the other uses IST, or one counts cancelled orders and the other doesn't.
- **Retraining:** churn and CLV monthly, with labels arriving $H$ days late. Uplift models need **fresh randomized data**, so every campaign keeps a random control slice (explore) as part of the design.
- **Cold start:** new customers have no history. Use acquisition channel, first-order features and device/pincode context, and a separate "first 30 days" model.
- **Monitoring:** feature drift (PSI on recency and sessions), score distribution, calibration on matured labels, and realised incremental profit per campaign against the model's forecast.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Targeting by response propensity | It targets sure things, so you pay for orders you'd get anyway (demo: −₹105k) | Model uplift $\tau(x)$ on randomized data |
| Targeting by churn risk | High-risk customers are often lost causes | Use churn for prioritisation and uplift for the decision |
| No control group in campaigns | You can't measure incrementality or train uplift models | A permanent random holdout plus a per-campaign control slice |
| Uplift from observational logs | Past targeting rules confound treatment with outcome | Use an RCT, or a propensity model with overlap checks; validate on an RCT |
| T-learner with a small $\tau$ | The difference of two noisy models is mostly noise | X/DR/R-learners, causal forests, shared representations |
| Ignoring coupon cost on non-incremental orders | Uplift > 0 but profit < 0 (the demo's random policy) | Optimise expected profit $\tau\cdot m - c\,(p_0 + \tau)$, not uplift |
| Churn label leakage | Features computed after $t_0$ give an inflated AUC that collapses in production | Point-in-time joins, snapshot-based training sets |
| Defining churn without a horizon or eligibility rule | Labels mean different things across cohorts | Fixed $H$, active-base eligibility, document it |
| Evaluating uplift with AUC on $Y$ | It measures response prediction, not effect ranking | Qini/AUUC/uplift@k on randomized holdout data |
| RFM segments as targeting rules | Segments hide nearly all the effect heterogeneity (demo: about 4% explained) | Use segments for reporting and CATE for decisions |
| Measuring a 30-day outcome only | Forward-buying looks like incrementality | Longer outcome windows, a long-term holdout |
| CLV that ignores returns and RTO | COD-heavy, high-RTO customers look valuable | Net-of-returns margin as the label |

---

## 9. Interview questions

**Q1. Define churn for an e-commerce marketplace.**
It's non-contractual, so pick a horizon $H$ (such as 90 days) and an eligibility rule (active in the last 12 months), and label churn as "no delivered order in $(t_0, t_0+H]$". Choose $H$ from the inter-purchase-time distribution: roughly the 80th–90th percentile gap for the category mix. Remember that the label arrives $H$ days late.

**Q2. Your churn model has AUC 0.92. Marketing used it to send retention coupons to the top 10%, and retention didn't move. Why?**
Churn risk isn't the same as persuadability. The top-risk customers are mostly lost causes, or they'd have returned anyway. The right object is $\tau(x)$, estimated from a randomized campaign, and the right metric is incremental retention against a control group.

**Q3. Explain S, T and X-learners. When does T fail, and how does X fix it?**
S fits one model with $T$ as a feature. T fits separate treated and control models and takes the difference. X imputes individual effects with the cross-arm model, regresses those directly, and blends the two estimates by propensity. T fails when $\tau$ is small relative to $\mu$, or when one arm is small, because each model's error enters the difference undamped. X models $\tau$ itself (usually simpler than $\mu$) and weights toward the arm that has more data.

**Q4. Write the DR-learner pseudo-outcome. Why is it "doubly robust"?**
$\tilde Y = \hat\mu_1(X) - \hat\mu_0(X) + \frac{T(Y-\hat\mu_1(X))}{\hat e(X)} - \frac{(1-T)(Y-\hat\mu_0(X))}{1-\hat e(X)}$. Its conditional mean equals $\tau(X)$ if *either* the outcome models *or* the propensity is correct, because the bias terms multiply each other (a product of errors). Cross-fit to avoid overfitting bias.

**Q5. How does a causal tree choose splits differently from a regression tree? What is honesty?**
It maximises heterogeneity of the treatment effect ($n_L\hat\tau_L^2 + n_R\hat\tau_R^2$), with minimum treated and control counts per leaf, instead of minimising the MSE of $Y$. Honesty uses separate samples for choosing splits and estimating leaf effects. Re-using the data that chose a split overstates the effect there. Honesty removes that bias and enables valid confidence intervals.

**Q6. How do you evaluate an uplift model? Why can't you use AUC?**
You never observe an individual's $\tau$, so there's no label to compute AUC against. On randomized holdout data, rank by $\hat\tau$ and compare treated vs control outcomes within the top-$k$ (Qini curve, AUUC, uplift@k), or estimate the targeting policy's value with IPS. AUC on $Y$ measures response prediction, which is the wrong thing.

**Q7. You have a ₹10 lakh coupon budget and two coupon values. How do you allocate?**
Estimate $\hat\tau_{ik}$ for each customer and coupon (a multi-treatment uplift model on randomized data), and compute expected profit $\pi_{ik} = \hat\tau_{ik} m - c_k(\hat p_{0i} + \hat\tau_{ik})$. Solve the Lagrangian: each customer gets $\arg\max_k(\pi_{ik} - \lambda\,\text{cost}_{ik})$ or nothing, and binary-search $\lambda$ until the spend matches the budget. Skip anyone with negative expected profit. Validate with a policy A/B test that has a holdout.

**Q8. Your only data is from past campaigns that targeted "high-value" users. Can you build an uplift model?**
Not reliably. Treatment is confounded with value. You can estimate a propensity, restrict to the region with overlap and use DR/R-learners, but you need at least a small randomized campaign to validate. Push for building randomization into every campaign from now on.

**Q9. BG/NBD vs GBDT for CLV: when would you pick each?**
BG/NBD + Gamma-Gamma needs only RFM summaries, extrapolates to any horizon, and is interpretable. It's good for small data, finance reporting, or as a feature. A GBDT (or ZILN deep model) uses engagement, price, returns and context, and is usually much more accurate at a fixed horizon. It needs labelled history at that horizon and doesn't extrapolate. In practice, BG/NBD outputs ($P(\text{alive})$, expected transactions) often become *features* in the GBDT.

**Q10. Which features would you add beyond RFM for churn, and why do they help?**
Engagement sequences (sessions, searches, cart adds over recent weeks, trend, time since the last session), recency relative to the customer's own rhythm, and experience signals (late deliveries, returns, tickets, RTO). Disengagement shows up in browsing weeks before it shows up in orders. In the demo, these features moved AUC from 0.88 to 0.97, and the GBDT's top splits were all session features.

**Q11. What's a sleeping dog, and how would you detect one?**
A customer for whom contact *reduces* the outcome ($\tau < 0$): for example, full-price loyalists who get annoyed by notifications, or who start waiting for coupons. Detect them as customers with $\hat\tau < 0$ and a confidence interval excluding 0 (causal forests give CIs), and confirm with a randomized test that suppresses contact for them.

**Q12. Why might the measured 30-day uplift of a coupon overstate its value?**
Forward-buying: the coupon moves an order that would have happened in month 2 into month 1. It can also train customers to wait for coupons, lowering future full-price purchases. Measure longer windows with a long-running holdout, and track post-campaign frequency.

---

## 10. References

- Künzel, Sekhon, Bickel, Yu, *Metalearners for Estimating Heterogeneous Treatment Effects using Machine Learning*, PNAS 2019.
- Nie & Wager, *Quasi-Oracle Estimation of Heterogeneous Treatment Effects* (R-learner), Biometrika 2021.
- Kennedy, *Towards Optimal Doubly Robust Estimation of Heterogeneous Causal Effects*, Electronic Journal of Statistics 2023 (arXiv:2004.14497).
- Chernozhukov et al., *Double/Debiased Machine Learning for Treatment and Structural Parameters*, Econometrics Journal 2018.
- Athey & Imbens, *Recursive Partitioning for Heterogeneous Causal Effects*, PNAS 2016.
- Wager & Athey, *Estimation and Inference of Heterogeneous Treatment Effects using Random Forests*, JASA 2018.
- Athey, Tibshirani, Wager, *Generalized Random Forests*, Annals of Statistics 2019.
- Radcliffe, *Using Control Groups to Target on Predicted Lift: Building and Assessing Uplift Models*, Direct Marketing Analytics Journal 2007 (Qini).
- Gutierrez & Gérardy, *Causal Inference and Uplift Modelling: A Review of the Literature*, PMLR 67 (2017).
- Diemert, Betlei, Renaudin, Amini, *A Large Scale Benchmark for Uplift Modeling* (Criteo uplift dataset), AdKDD 2018.
- Chen et al., *CausalML: Python Package for Causal Machine Learning*, 2020 (arXiv:2002.11631); Microsoft EconML (github.com/py-why/EconML).
- Chen & Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016; Ke et al., *LightGBM*, NeurIPS 2017.
- Wang, Liu, Miao, *A Deep Probabilistic Model for Customer Lifetime Value Prediction* (ZILN), 2019 (arXiv:1912.07753).
- Fader, Hardie, Lee, *"Counting Your Customers" the Easy Way: An Alternative to the Pareto/NBD Model* (BG/NBD), Marketing Science 2005.
- Fader & Hardie, *The Gamma-Gamma Model of Monetary Value*, 2013 note (brucehardie.com).

Related notes: [../06_pricing_and_discounts/](../06_pricing_and_discounts/) (elasticity and DML for discount depth), [../07_fraud_and_rto/](../07_fraud_and_rto/) (RTO-adjusted value), [../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/) (calibration), [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/) (GBDT derivation).
