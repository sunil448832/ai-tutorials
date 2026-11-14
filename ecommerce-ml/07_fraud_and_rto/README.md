# 07 · Fraud, Abuse and COD RTO Prediction

Indian e-commerce loses more money to **orders that come back** than to stolen cards. A cash-on-delivery (COD) parcel that the customer refuses at the door is a *return to origin* (RTO). You pay forward shipping, reverse shipping and handling, the stock is stuck in transit for one to three weeks, and you earn nothing. This tutorial covers the modelling side of RTO prediction and the related abuse problems (return abuse, fake reviews, seller fraud), using the stack teams run today: **gradient-boosted trees on point-in-time features, identity-graph features (and GNNs for rings), sequence models over events, and a cost-based decision layer.**

For the **system design** view (real-time architecture, velocity counters, rules engine, review queues, randomized allow-through), read [Case Study 5 in ../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md#case-study-5--fraud-detection). This file does not repeat it. It focuses on what is specific to e-commerce: the RTO label, the cost model, the class-weight trap, graph features, and anomaly triage for abuse.

Files:
- [rto_prediction.py](rto_prediction.py): synthetic COD order stream with reseller and abuse rings, point-in-time features with a label-maturity lag, union-find identity components, a **from-scratch histogram GBDT** (Newton boosting, early stopping) against a logistic-regression baseline, per-order cost-optimal "hide COD" thresholds, and an isolation forest for return-abuse triage. NumPy only, about 20 s.

---

## 1. The business problem

### Where it shows up
- **Checkout payment page.** Decide whether to offer COD for this cart, offer COD with a fee, ask for a small prepaid token ("pay ₹49 now, rest on delivery"), or show prepaid only.
- **After the order, before dispatch.** Trigger an IVR or WhatsApp confirmation, ask the customer to fix the address, or hold dispatch until confirmed.
- **Trust and safety.** Flag accounts that abuse returns ("empty box" claims, wardrobing, swapping a used item into the return), sellers who place fake orders to climb search rankings, and review rings.

### Why it matters in India
- **COD is a large share of orders**, especially among Tier-2/3 and first-time online shoppers who do not trust prepaying or have no card or UPI habit yet. Social and reseller commerce (one person orders for friends or relatives and adds a margin) makes it worse, because the end customer may change their mind.
- **Low price points.** On a ₹300 order the contribution margin may be ₹30 to ₹80 while forward plus reverse logistics costs ₹100 or more. One RTO wipes out the margin of several delivered orders. (All rupee figures here are illustrative.)
- **Impulse buying during sale events** (Big Billion Days, Great Indian Festival, festive sales) inflates both orders and refusals.
- **Address quality.** Free-text addresses like "near Hanuman temple, opp. school" fail more often, especially in rural pincodes.

### The money metric
"RTO rate" alone is the wrong target: hide COD from everyone and RTO falls to zero along with conversion. The target is **net contribution per order placed**:

$$\text{net} = \sum_{\text{delivered}} \text{margin} - \sum_{\text{RTO}} C_{\text{RTO}} - \sum_{\text{blocked good orders}} \text{lost margin}$$

Every decision in this file trades the second term against the third.

### Relatives of RTO (same toolkit, different labels)

| Problem | Unit | Label | Strongest signal families |
|---|---|---|---|
| COD RTO | order | refused / undeliverable | customer history, identity graph, pincode, address quality, cart, session |
| Return abuse | account | confirmed abusive return (QC failed, empty box) | return and claim mix, device/address sharing, event sequence |
| Fake reviews | review / reviewer | moderator-labelled fake | burstiness, reviewer–product graph, text similarity, LLM text classifiers |
| Seller fraud (fake orders, brushing) | seller | confirmed by investigation | buyer–seller shared devices/addresses/payment handles, rating velocity |
| Payment fraud, promo abuse | transaction / account | chargeback / multi-account | velocity, graph, device; see [Case Study 5](../../ai-system-design/08-ml-system-design.md#case-study-5--fraud-detection) |

---

## 2. Problem formulation

**Task.** Binary classification feeding a cost-sensitive decision. The model outputs $p_i = P(\text{RTO} \mid x_i)$ for order $i$ at checkout. A separate decision layer turns $p_i$ and the order's costs into an action.

**Unit of prediction.** One order at checkout (or at dispatch for the confirmation-call model). Every feature is computed **as of that moment**.

**Label.** $y_i = 1$ if the shipment ends in RTO. Traps:

| Trap | What happens | Handling |
|---|---|---|
| **Delayed labels** | RTO status settles 5 to 20 days after dispatch (attempts, then the return leg). The newest orders look like non-RTO because they have not failed *yet*. | Train only on matured orders, or treat it as censored time-to-event data. Never label "not RTO yet" as 0. History features must also use matured labels only (the demo enforces a 12-day lag). |
| **Reason mixing** | Customer refused, customer unreachable, wrong address, courier never attempted (fake "customer refused" scans), pincode not serviceable. | Separate labels by reason code. Do not blame the customer for courier failures; that is its own model. |
| **Selective labels** | Orders where COD was hidden never produce a COD outcome. Retrain on the policy's survivors and the model forgets the risky region. | A small random holdout where COD is always offered, sized in rupees. See [§5.4 of the system design](../../ai-system-design/08-ml-system-design.md#54-deep-dive-a--labels-delay-selection-and-what-a-negative-means). |
| **The intervention changes the label** | A confirmation call made the customer cancel, so the order is now a "cancel" not an "RTO". | Log the treatment. Choosing between actions is a treatment-effect problem; see [../10_customer_analytics/](../10_customer_analytics/) for uplift methods. |
| **Leakage** | "Number of delivery attempts", "courier NDR code", "days in transit" exist only after dispatch. | Point-in-time feature store with an "available at" timestamp per feature. If offline PR-AUC jumps, assume leakage first. |

**Imbalance.** COD RTO is a minority class but not extreme (about 6% in the demo; card fraud is nearer 0.1%). Imbalance changes **which metric you read** and **how you set the threshold**. It does not by itself call for resampling.

---

## 3. Data and features

### Tables
- `orders` (order_id, account_id, ts, payment_mode, cart_value, n_items, discount, category mix, address_id, pincode)
- `shipments` (courier, dispatch_ts, attempts, NDR codes, final_status, rto_reason). **Labels come from here; features from here are leakage.**
- `accounts` (signup date, phone verification, devices), `addresses` (raw text, geocode confidence), `pincodes` (tier, courier coverage)
- `events` (app sessions: views, searches, cart edits, address edits, coupon attempts), with timestamps
- identity edges: account to phone, device, address, UPI handle, payout bank account (for sellers)

### Feature families

| Family | Examples | Notes |
|---|---|---|
| Customer history | prior orders, prior RTO rate (smoothed), cancel rate, COD share, days since first order | Smooth with a Beta prior: $\hat r = \frac{k + \alpha}{n + \alpha + \beta}$, so a new customer gets $\frac{\alpha}{\alpha + \beta}$, not 0 or NaN |
| Identity graph | component size, component RTO rate, number of distinct names/addresses in the component, age of the oldest account, GNN embedding | Catches resellers and abusers running many fresh accounts |
| Geography | pincode RTO rate, tier, courier coverage, distance from warehouse | Target-encode with time-respecting windows only |
| Address quality | completeness score, geocode confidence, landmark-only, house number present, phone number typed in the address | Produced by a text model (fine-tuned multilingual encoder or small LLM); see [../08_catalog_understanding/](../08_catalog_understanding/) for the text side |
| Cart | value, discount, category, the same SKU in several sizes, item count | "Same kurta in S, M and L" means the customer plans to refuse or return two |
| Session sequence | time from landing to checkout, address edited several times, coupon hunting, night ordering, model-produced session embedding | Raw events go into a sequence model (§4.2.4) |
| Verification | phone OTP verified, IVR confirmed, WhatsApp reply | Some are post-checkout, so they belong in the dispatch-time model |

---

## 4. Models

### 4.1 Baseline
**Pincode blocklists plus a logistic regression.** Hiding COD in pincodes whose historical RTO rate is high is the usual first step; it punishes every customer in the pincode for the average and catches few RTOs (in the demo the best validation threshold blocks nothing on test). A logistic regression over the same features is the honest model baseline: easy to explain, but it is additive in the logit, so it misses interactions such as *new account × deep discount × night* unless you hand-craft them. Its derivation is in [../../ml-coding/02_logistic_regression/](../../ml-coding/02_logistic_regression/).

### 4.2 Current industry approach

```
            point-in-time features                     models                     decision layer
 ┌───────────────────────────────────────┐
 │ history aggregates (matured labels)   │──┐
 │ pincode / courier / seller encodings  │  │    ┌──────────────────────┐
 │ address-quality score (text model)    │──┼──▶ │ GBDT (LightGBM/XGB)  │──▶ calibrated p ──┐
 │ graph aggregates (union-find, daily)  │  │    │ logloss, early stop  │                   │
 │ GNN embedding of the account          │──┤    └──────────────────────┘                   ▼
 │ sequence embedding of the session     │──┘                                 E[cost] per action per order
 └───────────────────────────────────────┘                                   allow · confirm · partial prepaid · hide COD
                 rules engine (hours-scale response) ───────────────────────────────▶ overrides
```

#### 4.2.1 Gradient-boosted trees: the workhorse
GBDT (LightGBM, XGBoost, CatBoost) is the default for tabular risk models: it captures interactions without hand-crafting, handles missing values and skewed features, trains in minutes, scores in microseconds, and gives per-decision TreeSHAP reasons. The demo implements the same algorithm in NumPy.

**Objective.** The model is an additive sum of trees, $F(x) = F_0 + \sum_{m=1}^{M} \eta\, f_m(x)$, and $p = \sigma(F)$. Each tree minimises a second-order expansion of the regularised logloss around the current $F$. With per-row gradient and hessian

$$g_i = s_i\,(p_i - y_i), \qquad h_i = s_i\, p_i (1 - p_i)$$

(where $s_i$ is the class weight, 1 for negatives and $w_+$ for positives, i.e. `scale_pos_weight`), the best value for a leaf containing rows $I$ is the Newton step

$$w^* = -\frac{G}{H + \lambda}, \qquad G = \sum_{i \in I} g_i,\; H = \sum_{i \in I} h_i$$

and splitting a node into left and right children improves the objective by

$$\text{gain} = \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda}$$

(XGBoost also subtracts a per-leaf penalty $\gamma$). The derivation is in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/).

**Histogram trick (LightGBM).** Bucket every feature into about 32 to 255 quantile bins once. For each node, sum $g$ and $h$ per bin (one `bincount`), take cumulative sums, and every candidate split's $G_L, H_L$ is read off directly. Split search becomes $O(n \cdot d)$ per tree level instead of $O(n \log n \cdot d)$. The demo builds all (feature, node, bin) histograms of a level in one `bincount` call.

**Pseudo-algorithm (what the demo does):**
```
bin features into quantile bins; F = log-odds of base rate
for m in 1..M:
    p = sigmoid(F); g = s*(p - y); h = s*p*(1-p)
    grow a depth-D tree level by level:
        for each node: histograms of g, h per (feature, bin) -> cumulative sums
        pick the (feature, bin) with max gain, subject to min hessian per child
    leaf values = -eta * G / (H + lambda)
    F += tree(x)
    stop if validation logloss has not improved for `patience` trees
```

**Complexity.** Training $O(M \cdot D \cdot n \cdot d)$ for the histogram passes; scoring $O(M \cdot D)$ per order (hundreds of comparisons, microseconds).

**Calibration.** GBDT with logloss is usually close to calibrated, but always check a reliability table on a *later* time slice and fit isotonic or Platt scaling if needed, because the decision layer consumes $p$ directly.

#### 4.2.2 The class-weight trap
Weighting positives by $w_+$ is like duplicating each positive $w_+$ times, which multiplies the predicted odds by $w_+$:

$$\frac{p^{w}}{1 - p^{w}} \approx w_+ \cdot \frac{p}{1 - p} \quad\Longrightarrow\quad p = \frac{p^{w}/w_+}{p^{w}/w_+ + (1 - p^{w})}$$

Ranking barely changes (PR-AUC 0.345 vs 0.344 in the demo), but the probabilities are inflated (mean 0.306 against a 0.059 base rate). Undo the weight or recalibrate before any cost formula. The same correction applies to negative downsampling in CTR models ([../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/)); see Saerens et al. (2002) and King and Zeng (2001).

#### 4.2.3 Identity-graph features and GNNs
Abusers and reseller rings create fresh accounts, so per-account history is empty exactly when it is needed. The graph reconnects them.

**Union-find components (the demo).** Nodes are accounts; two accounts are linked when they share a device, phone, address or UPI handle. Union-find with path compression finds connected components in $O(E\,\alpha(V))$, where $\alpha$ is the inverse Ackermann function, effectively constant. Then compute per-component aggregates **from matured labels only**: size, RTO rate (smoothed), distinct names, oldest account age. Serve them as GBDT columns, refreshed daily.

**Hub nodes.** One shared device in a cyber café or phone shop, or a courier's number typed into the address field, can merge hundreds of unrelated accounts. In the demo, one ring member who used a 300-account café device would create a 303-account component; ignoring devices with more than 50 accounts keeps the largest component at 23. Always cap degree or drop known hubs.

**GNNs for rings.** When ring structure dominates, a graph neural network learns account embeddings from neighbours. A GraphSAGE-style layer is

$$h_v^{(k)} = \text{ReLU}\Big(W^{(k)} \big[\, h_v^{(k-1)} \,\Vert\, \text{mean}_{u \in N(v)}\, h_u^{(k-1)} \big]\Big)$$

trained with a node-level logloss on labelled accounts, on a heterogeneous graph (account, device, address, payment-instrument nodes). Fraud-specific variants deal with camouflage, where fraudsters connect to many benign nodes: CARE-GNN filters neighbours by similarity, PC-GNN resamples to balance classes, and eBay's xFraud uses a heterogeneous graph transformer. In production the usual pattern is to **train the GNN offline, export embeddings or a GNN score, and feed them to the GBDT** as features, rather than serving the GNN in the checkout path.

#### 4.2.4 Sequence models over events
Aggregates like "orders in 7 days" throw away order and timing. A sequence model reads the raw event stream of the session or account: (event type, item category, price bucket, time gap) tokens such as `view → search "kurti" → add 3 sizes → edit address → apply coupon → COD`. A GRU or a small transformer encoder over the last $L$ events produces an embedding $z = \text{Enc}(e_1, \dots, e_L)$ trained either end-to-end on the RTO label or self-supervised (next-event prediction), then exported as GBDT features. Feedzai's interleaved-sequence RNN (Branco et al., 2020) is a published example for card fraud. The value is in patterns such as hurried checkout after many address edits, or a new account that goes straight to high-value COD.

#### 4.2.5 Address and text signals
Address quality is one of the strongest RTO features. Current practice is a fine-tuned multilingual encoder, or an LLM distilled into one, that parses free-text Hinglish or vernacular addresses into components (house, street, locality, landmark, pincode), scores completeness, and flags mismatches between the typed locality and the pincode. The same encoders classify review text for fake-review models.

#### 4.2.6 The decision layer: per-order expected cost
For each order and action, compute the expected cost from calibrated $p$:

$$E[\text{cost} \mid \text{allow}] = p\, C_{\text{RTO}}, \qquad E[\text{cost} \mid \text{hide COD}] = (1 - p)\, C_{\text{block}}$$

$$\text{hide COD} \iff p > t_i^* = \frac{C_{\text{block},i}}{C_{\text{block},i} + C_{\text{RTO},i}}$$

In the demo (illustrative) $C_{\text{RTO}} = ₹110 + 3\%$ of order value $+ ₹50$ for a Tier-3 pincode, and $C_{\text{block}} = 18\%$ margin $\times (1 - 0.35)$, since 35% of blocked customers switch to prepaid. The threshold therefore differs by order: $t_i^*$ ranges from 0.02 for very cheap carts going to Tier-3 pincodes (little margin at stake, a costly return) to 0.69 for expensive carts (a lot of margin at stake). A ₹3,000 phone and a ₹199 T-shirt must not share a threshold.

With more actions (confirmation call, COD fee, partial prepaid), each has its own cost and its own effect on $p$, estimated from experiments; pick the action with minimum expected cost. The general cost-matrix form is Elkan (2001): predict positive when $p > \frac{c_{10} - c_{00}}{c_{10} - c_{00} + c_{01} - c_{11}}$.

#### 4.2.7 Anomaly triage for sparse-label abuse
For return abuse and seller fraud, labels are scarce and the patterns move. An unsupervised score ranks accounts for **human investigation**, and investigator verdicts become labels for a supervised GBDT. Isolation forest (Liu, Ting and Zhou, 2008) is the common choice:

```
for t in 1..T: subsample psi rows (e.g. 256); build a tree with random feature and random split
               in [min, max], up to depth ceil(log2 psi)
h_t(x) = depth reached + c(leaf size);   s(x) = 2^( -mean_t h_t(x) / c(psi) )
```

$$c(n) = 2H(n-1) - \frac{2(n-1)}{n}, \qquad H(k) \approx \ln k + 0.5772$$

$s \to 1$ means isolated quickly (anomalous). Training is $O(T\,\psi \log \psi)$, independent of $n$. It wins over per-feature z-scores when abusers are mildly odd on several features at once.

#### Why this stack won
- **Tabular, mixed-type, shifting data**: GBDT is accurate, fast to retrain weekly, and explainable with TreeSHAP.
- **Fresh-account abuse**: graph features recover the history a new account lacks; GNN embeddings when rings dominate.
- **Order and timing matter**: sequence embeddings add what aggregates lose.
- **Money, not F1**: a separate cost-based decision layer lets you change policy (costs, actions, regions) without retraining.

### 4.3 Where it's heading (2025–2026)
- **Foundation models over event and transaction sequences.** Payments companies have publicly described transformer models pre-trained self-supervised on very large transaction histories (Stripe announced a payments foundation model in 2025), whose embeddings feed many downstream risk models. The e-commerce analogue is one pre-trained encoder over account event streams reused for RTO, return abuse and promo abuse.
- **Graph transformers and temporal GNNs** on large heterogeneous identity graphs, still mostly served as precomputed embeddings.
- **LLMs in the review loop.** LLMs summarise an account's activity and evidence for investigators, draft case notes, extract structured fields from free-text addresses and return-reason comments, and classify review text. They usually sit beside the scoring model, not in the checkout path.
- **Generated labels and synthetic attacks.** LLM-assisted labelling of fake reviews and simulated abuse patterns for red-teaming the model.

---

## 5. Worked example

```bash
cd ecommerce-ml/07_fraud_and_rto && python3 rto_prediction.py
```

**What the script builds.**
1. **Identity graph.** 25,000 accounts. 250 rings (4 to 39 accounts) share two devices and have much higher refusal tendency; 2,000 benign family pairs share a device; one 300-account café device is a hub. Union-find with a hub-degree cap of 50 gives the components.
2. **Order stream.** 100,000 COD orders over 100 "days" of 1,000 orders; the first 40 days are burn-in for history. The true RTO probability includes non-additive effects (new account × deep discount, new account × night, new account × expensive cart, multi-size fashion carts, a step for bad addresses, fashion × Tier-3, very cheap carts). A label becomes visible to history features only 12 days after the order.
3. **Models**, on a time-ordered 60/20/20 split: pincode rate only; LR on all features; GBDT without graph features; GBDT with graph features; GBDT with `scale_pos_weight`. Early stopping uses the validation slice.
4. **Decision layer** with per-order costs, and an isolation forest on a separate 3,000-account return dataset with 60 injected abusers.

Actual output:
```
identity graph: 25000 accounts, 250 rings (size 4-39), largest component 23 with hub cap vs 303 without
COD orders: 60000 (after a 40k-order burn-in for history)   RTO rate: train 0.067  val 0.059  test 0.059
label maturity: 12 days of 1000 orders   hub-degree cap for device links: 50

-- test ranking and calibration (random scorer: PR-AUC = base rate) --
model                                 PR-AUC  ROC-AUC  logloss  mean p
pincode RTO rate only                  0.113    0.653      nan   0.087
LR baseline (all features)             0.287    0.798    0.185   0.054
GBDT, no graph (190 trees)             0.310    0.806    0.182   0.054
GBDT + graph (144 trees)               0.344    0.825    0.176   0.055
GBDT + graph, w+=13.9 (144 trees)      0.345    0.824    0.418   0.306
oracle (true p, unreachable)           0.485    0.887    0.150   0.060
random                                 0.059    0.500

-- GBDT + graph: share of total split gain --
  prior_rto_rate       0.177
  address_score        0.151
  log_component_size   0.095
  component_rto_rate   0.089
  pincode_rto_rate     0.089
  multi_size_cart      0.085
  discount_pct         0.062

-- hide-COD policies on test: 12000 orders, 711 would-be RTOs --
   per-order costs: RTO mean Rs 145, blocked good order mean Rs 65; t_i ranges 0.02-0.69
policy                                  blocked RTO caught good lost  Rs/1k ord  saving
allow COD for everyone                     0.0%          0         0       9154    0.0%
pincode blocklist (val-tuned 0.29)         0.0%          0         0       9154    0.0%
LR baseline, per-order t_i                 4.6%        190       360       7610   16.9%
GBDT no graph, per-order t_i               5.1%        215       394       7261   20.7%
GBDT + graph, global t=0.31                2.6%        161       156       7817   14.6%
GBDT + graph, per-order t_i                5.5%        237       421       7162   21.8%
GBDT weighted, raw p, per-order t_i       45.1%        610      4797      20842 -127.7%
GBDT weighted, de-weighted, t_i            4.8%        212       364       7274   20.5%

-- reliability on test: mean predicted vs observed, by decile of GBDT + graph score --
decile      LR    GBDT  GBDT w raw  observed
     1   0.013   0.007       0.066     0.012
     5   0.028   0.019       0.198     0.026
     9   0.095   0.098       0.582     0.107
    10   0.208   0.263       0.780     0.297

-- return-abuse triage: 3000 accounts, 60 injected abusers, top-60 queue --
return rate only   precision@60 = 0.67   PR-AUC = 0.696
max |z-score|      precision@60 = 0.60   PR-AUC = 0.562
isolation forest   precision@60 = 0.90   PR-AUC = 0.955
```

### How to read it
1. **Hub cap.** Without the degree cap, one ring member's visit to the café device creates a 303-account component that would smear the ring's bad history over 300 strangers. With the cap the largest component is 23.
2. **Ranking.** A random scorer has PR-AUC equal to the base rate (0.059). Pincode alone reaches 0.113. LR on all features, including the graph columns, reaches 0.287. GBDT without graph features already beats it (0.310) because it finds the interactions on its own. Adding graph features lifts GBDT to **0.344** (5.8 times random). The oracle row, using the true probability, shows the ceiling of 0.485: the rest is irreducible noise plus the hidden customer tendency that no feature fully reveals.
3. **Graph features carry weight.** Component size and component RTO rate together take about 18% of the total split gain, behind only the account's own history and address quality. They matter most for new accounts inside rings, which have no history of their own.
4. **Class weights.** The weighted GBDT ranks the same (0.345) but its mean probability is 0.306 against a 0.059 base rate, and its logloss is more than twice as bad. Fed raw into the per-order thresholds, it hides COD on 45% of orders and **more than doubles** the cost (−127.7%). After undoing the weight it saves 20.5%.
5. **Per-order thresholds matter.** The same GBDT + graph model saves 14.6% with one global threshold (0.31, from average costs) and **21.8%** with per-order $t_i^*$, because cheap carts going far get a low threshold (hide COD readily) and expensive carts a high one (hide COD only when nearly sure).
6. **Pincode blocklists fail here.** The cost-minimising pincode threshold on validation blocks nothing on test: no pincode is bad enough that hiding COD from *everyone* in it pays off.
7. **Calibration.** By decile, the unweighted GBDT tracks observed RTO (0.098 vs 0.107 in decile 9, 0.263 vs 0.297 in decile 10). It is slightly under-confident at the top and over-confident at the bottom, which is what isotonic calibration on a later slice would fix. The raw weighted model is far off everywhere.
8. **Isolation forest.** The return rate alone finds 40 of 60 abusers in a 60-account queue; max |z| finds 36. The isolation forest finds 54 (precision 0.90) because abusers are moderately odd on several features at once.

---

## 6. Evaluation

### Offline metrics

| Metric | Formula | Use |
|---|---|---|
| PR-AUC / average precision | $AP = \frac{1}{n_+}\sum_{k:\,y_{(k)} = 1} \text{Precision@}k$ | Main ranking metric; random = base rate |
| ROC-AUC | $P(s(x^+) > s(x^-))$ | Report it, but it compresses differences at low base rates |
| Precision@k, Recall@k | $k$ = investigation capacity, or the number of orders you will act on | What operations experiences |
| Logloss, Brier | $\text{Brier} = \frac{1}{n}\sum (p_i - y_i)^2$ | Calibration; required because $p$ feeds a cost formula |
| Reliability table / ECE | $\text{ECE} = \sum_b \frac{n_b}{n}\,\lvert \bar p_b - \bar y_b \rvert$ | Check per decile and per segment |
| Policy cost / net saving | $\sum_i \big[\mathbb{1}[\text{allow}_i]\, y_i C_{\text{RTO},i} + \mathbb{1}[\text{block}_i](1 - y_i)\, C_{\text{block},i}\big]$ | The business metric; compare **policies**, not just models |
| Segment metrics | all of the above by tier, category, new vs repeat, state | Catch a model that only works in metros |

From-scratch AP, ROC-AUC and the confusion-matrix family: [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/).

**Backtest protocol.** Train on weeks $1..T$, leave a gap equal to the label-maturity window, validate on the following weeks, test later still. Random splits leak future account and pincode behaviour into training.

### Online metrics
- **Primary:** net contribution per order placed (or per checkout session), including margin lost from blocked customers who walked away.
- **Secondary:** RTO rate, COD share, prepaid conversion among blocked customers, cancellation rate.
- **Guardrails:** conversion of new and Tier-3 customers, complaints mentioning COD, share of COD hidden by state and tier, seller cancellation rate.

Randomise by **customer**, not order, so COD does not flicker on and off for one person. See [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

### Why offline and online disagree
- **Behavioural response.** Blocked customers switch to prepaid (some still refuse), go elsewhere, or return on another account. The prepaid conversion rate in $C_{\text{block}}$ is only learned online.
- **Selective labels.** After launch, training data comes only from orders where COD was offered. Without the randomized holdout the model drifts.
- **Adversaries.** Ring operators learn which devices and address patterns get flagged and rotate them.
- **Feature availability.** A graph or sequence feature that is fresh offline may be a day stale online.

---

## 7. Serving and production notes
- **Latency.** Checkout scoring has a budget of tens of milliseconds. Precompute history, graph aggregates and GNN embeddings (daily or hourly); compute cart and session features at request time; the session sequence encoder runs streaming or is replaced by a precomputed embedding plus live counters. GBDT inference is microseconds in-process.
- **Two models.** Checkout-time (payment options) and dispatch-time (adds confirmation replies; decides calls and holds).
- **Retraining.** Weekly, more often around sale events. Keep a champion/challenger in shadow. Labels mature in about two weeks, so monitor with fast proxies (cancellations, failed confirmations, first-attempt NDRs).
- **Cold start.** New accounts: graph, device, address, cart and session features plus the smoothed prior. New pincodes: back off to district or state.
- **Monitoring.** Score drift (PSI), daily block rate by segment, calibration on matured labels, component-size distribution (a sudden giant component means a hub slipped through), and the exploration-holdout RTO rate.
- **Explainability.** Coarse customer-facing messages ("COD unavailable for this order"); TreeSHAP reason codes internally.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Weighted or downsampled model probabilities used as real probabilities | Inflated $p$ blocks far too many orders (demo: −127.7%) | Undo the weight with the odds formula, or recalibrate on a later slice |
| One global threshold | Ignores that costs vary 10× across orders (demo: 14.6% vs 21.8% saving) | Per-order $t_i^* = C_{\text{block},i}/(C_{\text{block},i} + C_{\text{RTO},i})$ |
| Threshold 0.5 by default | No link to costs | Expected-cost decision layer |
| Reading accuracy or ROC-AUC only | 94% accuracy by predicting "no RTO" | PR-AUC, precision/recall at the operating point, rupee cost |
| History features built from unmatured labels | Recent RTOs look like successes; train/serve skew | Lag every label-derived aggregate by the maturity window |
| Post-dispatch features at checkout | Huge offline lift, nothing online | "Available at" timestamp per feature; point-in-time joins |
| No degree cap in the identity graph | One café device or courier phone merges hundreds of strangers into a "ring" | Cap degree, drop known hubs, monitor the largest component |
| Serving a GNN in the checkout path | Latency and freshness problems | Precompute embeddings or scores offline, serve as GBDT features |
| Pincode blocklists as the main lever | Punishes whole regions, catches few RTOs | Order-level model; pincode is one feature |
| Blaming customers for courier failures | Fake "customer refused" scans corrupt labels | Separate reason codes, courier-quality model, call-back verification |
| No exploration holdout | The blocked region never gets labels | A small randomized "always offer COD" arm with a rupee budget |
| SMOTE on tabular risk data | Synthetic points in sparse space, distorted probabilities | Class weights or nothing, then calibrate |
| Regional unfairness | Hiding COD by tier or state excludes whole regions | Segment guardrails; prefer softer actions (confirmation, partial prepaid) first |

---

## 9. Interview questions

**1. Design an RTO model for COD orders.**
Label = RTO with reason codes (drop courier-caused), unit = order at checkout, features as of checkout with label-derived aggregates lagged by the maturity window: account history, identity-graph components, pincode, address-quality score, cart, session. LightGBM with logloss and early stopping on a time-later slice, then a reliability check. Evaluate with PR-AUC and policy cost. A separate decision layer picks the action per order by expected cost. Launch as an A/B test with a randomized holdout.

**2. Why GBDT and not a deep network for this?**
Tabular, mixed-type features, a few million rows, weekly retrains, millisecond budgets and a need for per-decision reasons. GBDT is usually as accurate or better on such data, trains in minutes and has exact TreeSHAP. Deep models earn their place for raw sequences and graphs, and their outputs are typically fed into the GBDT as features.

**3. Derive the GBDT leaf value and split gain for logloss.**
Second-order Taylor expansion: $\sum_i [g_i w + \frac{1}{2} h_i w^2] + \frac{1}{2}\lambda w^2$ per leaf, minimised at $w^* = -G/(H + \lambda)$ with value $-\frac{1}{2}G^2/(H + \lambda)$. The gain of a split is the decrease: $\frac{1}{2}[G_L^2/(H_L + \lambda) + G_R^2/(H_R + \lambda) - G^2/(H + \lambda)] - \gamma$. For logloss $g = p - y$, $h = p(1 - p)$.

**4. You trained with `scale_pos_weight`. Can you use the output in the cost formula?**
No. The weight multiplies the odds by $w_+$. Divide the odds back, or recalibrate with isotonic regression on a later slice. Ranking is unaffected.

**5. Derive the threshold for hiding COD, and why it is per order.**
Hide when $p\,C_{\text{RTO}} > (1 - p)\,C_{\text{block}}$, i.e. $p > C_{\text{block}}/(C_{\text{block}} + C_{\text{RTO}})$. $C_{\text{RTO}}$ depends on weight and distance, $C_{\text{block}}$ on margin and the prepaid conversion rate, so each order has its own threshold.

**6. How do graph features help, and what goes wrong with them?**
Rings and resellers create new accounts that share devices, phones, addresses or UPI handles. Connected components (union-find) and component-level matured RTO rates give a new account the history of its cluster. Failure modes: hub nodes merging strangers (cap degree), leakage if the component's label stats include unmatured or future orders, and camouflage (fraudsters linking to good accounts), which GNN variants like CARE-GNN address.

**7. When would you use a GNN, and how would you serve it?**
When ring structure is the dominant signal and hand-built aggregates plateau. Train GraphSAGE or a heterogeneous GNN offline on the account–device–address graph, export embeddings or a score daily, and feed them to the GBDT. Live graph traversal rarely fits the checkout budget.

**8. What do sequence models add over aggregate features?**
Order and timing: address edits right before checkout, hurried sessions, an account's first order going straight to high-value COD. A GRU or transformer encoder over recent events produces an embedding, trained on the label or self-supervised, exported as features.

**9. RTO labels arrive two weeks late. What does that change?**
Exclude unmatured orders from training (or model censoring), lag every label-derived feature by the window so training matches serving, and monitor with fast proxies until labels mature.

**10. After launch, how do you keep learning about orders you blocked?**
A small randomized arm where COD is always offered gives unbiased labels and an unbiased policy-value estimate; size it in rupees. Without it, retraining on post-policy data hides the risky region from the model.

**11. How would you find return abusers with almost no labels?**
Account-level features (return and claim mix, QC failures, device and address sharing, event sequences), an isolation forest or similar score to rank a fixed-size investigation queue, investigator verdicts as labels, then a supervised GBDT. Add graph features for multi-account abuse. Keep humans in the loop before penalising anyone.

**12. Offline the new model saves 20%, online 5%. Why?**
Customer response (prepaid switchers who still refuse, returning on new accounts), an optimistic prepaid conversion assumption in $C_{\text{block}}$, stale graph or sequence features online, leakage in a feature, or drift such as a sale event. Check calibration on live traffic, conversion of blocked users, and feature freshness.

---

## 10. References
- Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Prokhorenkova, L. et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS.
- Lundberg, S. et al. (2020). *From Local Explanations to Global Understanding with Explainable AI for Trees.* Nature Machine Intelligence.
- Hamilton, W., Ying, R., Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs (GraphSAGE).* NeurIPS.
- Dou, Y. et al. (2020). *Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters (CARE-GNN).* CIKM.
- Liu, Y. et al. (2021). *Pick and Choose: A GNN-based Imbalanced Learning Approach for Fraud Detection (PC-GNN).* WWW.
- Rao, S. et al. (2021). *xFraud: Explainable Fraud Transaction Detection.* VLDB.
- Branco, B. et al. (2020). *Interleaved Sequence RNNs for Fraud Detection.* KDD.
- Hooi, B. et al. (2016). *FRAUDAR: Bounding Graph Fraud in the Face of Camouflage.* KDD.
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* ICDM.
- Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning.* IJCAI.
- Saerens, M., Latinne, P., Decaestecker, C. (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities.* Neural Computation 14(1).
- King, G., Zeng, L. (2001). *Logistic Regression in Rare Events Data.* Political Analysis 9(2).
- Niculescu-Mizil, A., Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning.* ICML.
- Saito, T., Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE.
- Repo: [system design Case Study 5](../../ai-system-design/08-ml-system-design.md#case-study-5--fraud-detection), [gradient boosting](../../ml-coding/13_gradient_boosting/), [evaluation metrics](../../ml-coding/08_evaluation_metrics/), [logistic regression](../../ml-coding/02_logistic_regression/), [A/B testing](../../ml-coding/15_ab_testing/).
