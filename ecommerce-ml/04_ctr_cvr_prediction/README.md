# 04 · CTR / CVR Prediction: DCN-v2, DIN, ESMM and Calibration

> The ranking model behind the feed and sponsored listings as built in 2024–2026: hashed **embedding tables**, **explicit feature crosses (DCN-v2)**, **target attention over the behaviour sequence (DIN/DIEN/SIM)**, **multi-task heads (ESMM, MMoE, PLE)**, and **calibrated** probabilities that an ad auction can multiply by a bid.
> Logistic regression and factorization machines appear only as baselines. Candidate generation (which items reach this model) is in [../03_recommendations/](../03_recommendations/); the system-design view is in Case Study 1 of [../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md).

Files:
- `deep_ctr_models.py`: NumPy-only demo on 1M synthetic impressions. It includes a ~150-line reverse-mode autograd, LR + hashing and FM baselines, DCN-v2, DIN-style attention, calibration after negative downsampling, and naive CVR vs ESMM. `--gradcheck` verifies the gradients.

---

## 1. The business problem

**Where it shows up:**
- **Feed / listing ranking:** ordering the ~1,000 candidates from retrieval on the home feed, a category page or search results by $P(\text{click})$, $P(\text{order}\mid\text{click})$ and so on.
- **Sponsored listings / ads:** "Sponsored" products in Flipkart, Amazon India or Meesho search and feeds. Sellers bid per click (CPC) or per order (CPA, "pay per sale"). The platform ranks ads by **expected revenue per impression**, which needs a *calibrated* probability:
$$\text{eCPM} = 1000 \times \text{bid}_{\text{CPC}} \times \text{pCTR}\qquad\text{or}\qquad 1000 \times \text{bid}_{\text{CPA}} \times \text{pCTR}\times\text{pCVR}$$
- **Push notifications, banners, coupons:** the same model family decides who gets what.

**Money metric.** For ads: revenue = $\sum$ clicks × price per click, subject to advertiser ROI (sellers stop bidding if their orders don't pay back). For organic ranking: orders or GMV per session, net of returns/RTO.

**Why calibration, not just ranking, matters.** Organic ranking only needs the *order* of scores, so AUC is enough. But an auction multiplies $\text{pCTR}$ by a bid, and a multi-objective score multiplies $\text{pCTR}\times\text{pCVR}\times\text{price}$. If pCTR is 2× too high for one category, that category's ads win auctions they shouldn't, and advertisers get charged on the wrong basis. Calibration is a business requirement here.

**Indian e-commerce specifics:**
- **Low price points and COD.** A ₹199 kurti and a ₹15,000 phone have very different CTR/CVR profiles. A COD order is not a real conversion until it is delivered (RTO risk), so the CVR label may be "delivered", not "ordered" (see [../07_fraud_and_rto/](../07_fraud_and_rto/)).
- **Tier-dependent price sensitivity.** The same product converts very differently in Tier-3 and metro pincodes. This is a *cross* feature (tier × price band) that linear models miss unless you hand-craft it. The demo builds it in.
- **Long tail of small sellers** with few impressions each: ID embeddings are sparse, so hashing, shared content features and good regularisation matter.
- **Sale events** shift base rates sharply (CTR and CVR often jump during Big Billion Days), which breaks calibration unless you recalibrate quickly.

---

## 2. Problem formulation

- **Unit of prediction:** one **impression** (user, item/ad, context, position, time).
- **pCTR** $= P(\text{click}=1 \mid \text{impression})$: binary classification on impressions.
- **pCVR** $= P(\text{order}=1 \mid \text{click}=1, \text{impression})$: defined *given a click*.
- **pCTCVR** $= P(\text{click}=1, \text{order}=1 \mid \text{impression}) = \text{pCTR}\times\text{pCVR}$.
- **Loss:** binary cross-entropy (log loss). It is a proper scoring rule, so minimising it gives calibrated probabilities when the training distribution matches serving.

**Label traps:**
| Trap | What goes wrong | Fix |
|---|---|---|
| **Sample selection bias (SSB) for CVR** | CVR is trained on clicked impressions only, but used to score *all* impressions at serving | ESMM-style entire-space training (Section 4.4) |
| **Data sparsity for CVR** | Clicks are ~5% of impressions and orders ~1–2%, so CVR has 20–50× less data than CTR | Share embeddings with CTR (multi-task) |
| **Delayed conversions** | An order may come hours or days after the click; recent clicks look like "no order" | Attribution window; wait before labelling; delayed-feedback models (Chapelle 2014) |
| **Position bias** | Slot 1 gets clicked because it is slot 1 | Position as a feature at training, fixed to a constant at serving; or a separate position tower (shallow tower whose output is added only at training) |
| **Negative downsampling** | Training on 5% positives is wasteful, so negatives are subsampled, which inflates pCTR | Correct the probability (Section 4.5) |
| **Leakage** | Features computed with future data (CTR counters including the label's own click) | Point-in-time feature joins; log features at serving time |
| **Duplicate / bot impressions** | Inflated negatives, fraudulent clicks on ads | Dedup per (user, item, session); click-fraud filters |

---

## 3. Data and features

**Tables:** `impressions(imp_id, user_id, item_id, ad_id, position, surface, ts, device, served_features)`, `clicks(imp_id, ts)`, `orders(imp_id or click_id, order_id, ts, status: delivered/returned/RTO)`, `ads(ad_id, seller_id, bid, campaign, budget)`, `catalog`, `users`.

**Feature families (all become embeddings):**
| Family | Examples | Encoding |
|---|---|---|
| Sparse IDs | user_id, item_id, seller_id, brand, campaign | Hashed into an embedding table |
| Categorical | category path, price bucket, discount bucket, pincode tier, language, device, OS, hour, day-of-week, surface | Embedding per value |
| Numeric | price, rating, item age, historical CTR | Bucketise (quantiles), then embed; or log-transform and feed to the MLP |
| **Behaviour sequence** | last 50–1,000 clicked / carted / ordered item IDs with their categories and timestamps | Embeddings + pooling (mean, or **target attention**) |
| Real-time counters | item CTR in the last 1 h, user clicks in this session | Streaming aggregates, bucketised |
| Context / auction | position, number of ads on the page, query (for search ads) | Embedding |
| Cross features | tier × price band, user × category | Learned by DCN/FM, or hand-crafted for LR |

**Embedding tables at scale.** IDs number in the hundreds of millions, so you cannot keep a row per value. The standard tools are:
- **Feature hashing:** $\text{row} = h(\text{field}, \text{value}) \bmod M$. It needs no vocabulary, handles new values, and has a fixed memory cost. Collisions add noise (two items share a row), which is tolerable for tail IDs. Field-aware hashing (hash the field name with the value) stops "user 42" and "item 42" colliding systematically. The demo uses one shared hashed table of $2^{15}$ rows for every field.
- **Frequency thresholding:** IDs with fewer than $n$ occurrences map to a shared "rare" bucket.
- **Compositional / quotient-remainder embeddings** (Shi et al. 2020): two smaller tables combined, so every ID gets a unique vector.
- **Sharding:** tables of hundreds of GB are split across GPUs (model parallel), while the dense MLP is data parallel. This is how TorchRec and DLRM-style training work.
- **Behaviour-sequence items share the target item's table.** That is what lets attention compare a past click with the candidate.

---

## 4. Models

### 4.1 Baseline (the heuristic you must beat)
**Logistic regression with feature hashing**, trained online with FTRL-Proximal (McMahan et al. 2013): $\hat p = \sigma(w_0 + \sum_f w_{h(f, x_f)})$. It is fast, sparse and well calibrated. But it has *no interactions*: the tier × price effect and "does this candidate match what the user just clicked" both have to be hand-crafted as cross features. **Factorization machines** (Rendle 2010) add all pairwise interactions through factorised weights, $\sum_{f<g}\langle v_f, v_g\rangle$, computed in $O(Fk)$ as $\tfrac12\sum_k[(\sum_f v_{fk})^2 - \sum_f v_{fk}^2]$. Historical context: field-aware FM (FFM) and Facebook's GBDT-leaves + LR (He et al. 2014) won CTR competitions in 2014–2016 before deep models replaced them in production.

### 4.2 The modern template: embeddings → interaction → MLP → heads
Almost every production CTR model since 2016 (Wide & Deep, Cheng et al. 2016; DeepFM, Guo et al. 2017; DCN; DLRM) has the same skeleton:
```
sparse features ──▶ embedding lookup (hashed tables) ─┐
behaviour sequence ─▶ embeddings ─▶ pooling / attention ─┼─▶ x0 = concat ─▶ [explicit cross net] ∥ [deep MLP] ─▶ task heads (CTR, CVR, …)
dense features ─────▶ normalise / bucketise ──────────┘
```
They differ in (a) how they model **feature interactions** and (b) how they **pool the sequence**. DeepFM puts an FM layer next to the MLP. DCN-v2 replaces the FM with a learnable cross network.

### 4.3 DCN-v2: explicit feature crosses (Wang et al. 2021)
An MLP *can* learn multiplicative interactions, but inefficiently (Beutel et al. 2018 and the DCN-v2 paper both show MLPs struggle to fit even simple dot-product crosses). DCN-v2 adds layers that compute them explicitly:
$$x_{l+1} = x_0 \odot (W_l\, x_l + b_l) + x_l,\qquad x_0 = [e_1; e_2; \dots; e_F] \in \mathbb{R}^D$$
- Each layer raises the polynomial degree by one: after $L$ cross layers the output contains all feature crosses up to degree $L+1$, with learned weights. The residual $+x_l$ keeps the lower orders.
- $W_l \in \mathbb{R}^{D\times D}$ is full rank. In production it is made **low-rank**, $W_l = U_l V_l^\top$ with $U,V\in\mathbb{R}^{D\times r}$, optionally as a **mixture of low-rank experts** gated by $x_l$. This cuts the cost from $O(D^2)$ to $O(Dr)$.
- **Structures:** *stacked* (cross net → MLP) or *parallel* (cross net ∥ MLP, concatenated before the head). The demo uses parallel.
- Compared with FM: FM's pairwise weight is fixed at $\langle v_f, v_g\rangle$ and stops at degree 2; DCN-v2 learns a full matrix of bit-wise crosses and higher degrees.

### 4.4 DIN / DIEN / SIM: target attention over the behaviour sequence
**The problem with pooling.** A user's last 50 clicks span sarees, phone covers and kids' shoes. Mean-pooling them into one vector blurs the interests together. When the candidate is a phone cover, only the phone-related clicks matter.

**DIN (Zhou et al. 2018, Alibaba)** makes the user representation depend on the **candidate**:
$$v_U(A) = \sum_{j=1}^{T} a(e_j, v_A)\, e_j,\qquad a(e_j, v_A) = \text{MLP}\big([e_j;\ v_A;\ e_j \odot v_A;\ e_j - v_A]\big)$$
where $e_j$ is the embedding of the $j$-th past behaviour and $v_A$ that of the candidate ad/item. The original DIN does **not** softmax-normalise the weights, so that the *intensity* of an interest (how many matching clicks) is kept. It also introduced the Dice activation and mini-batch-aware regularisation for huge ID tables. The pooled vector is concatenated with the other embeddings and goes into the MLP (or the DCN body, as in the demo).

**DIEN (Zhou et al. 2019)** puts a GRU with an attentional update gate over the sequence to model *how* interests evolve over time.
**Long sequences: SIM (Pi et al. 2020).** Attention over thousands of lifetime behaviours is too slow, so a cheap *general search unit* first retrieves the top-K relevant behaviours (for example, same category as the candidate, or nearest by embedding), and exact target attention runs only on those. Kuaishou's TWIN (KDD 2023) refines the same two-stage idea.

**Cost:** $O(T \cdot d)$ per candidate. With 1,000 candidates and $T=100$, that is fine on GPU. The user-side part (embedding the sequence) is computed once per request and shared across candidates.

### 4.5 Multi-task: ESMM, MMoE, PLE
**ESMM (Ma et al. 2018, Alibaba).** It models the funnel impression → click → order over the **entire impression space**:
$$\underbrace{P(y{=}1, z{=}1 \mid x)}_{\text{pCTCVR}} = \underbrace{P(y{=}1\mid x)}_{\text{pCTR}} \times \underbrace{P(z{=}1 \mid y{=}1, x)}_{\text{pCVR}}$$
$$\mathcal{L} = \sum_{\text{all impressions}} \text{BCE}\big(y, \text{pCTR}\big) + \sum_{\text{all impressions}} \text{BCE}\big(y\cdot z,\ \text{pCTR}\times\text{pCVR}\big)$$
- pCVR is never fitted directly on clicked-only rows. It is an auxiliary factor that the model infers over all impressions, which addresses **SSB**.
- The CTR and CVR towers share the embedding tables, so the data-rich CTR task trains embeddings for the data-poor CVR task, which addresses **sparsity**.
- Gradients for logits $z_1, z_2$ (with $p = p_1 p_2$ and $c$ = click, $b$ = buy): $\partial\mathcal{L}/\partial z_1 = (p_1 - c) + \frac{(p-b)(1-p_1)}{1-p}$, $\partial\mathcal{L}/\partial z_2 = \frac{(p-b)(1-p_2)}{1-p}$. These are implemented in `esmm_loss`.
- Known limitation: later work (e.g. ESCM², Wang et al. 2022) shows ESMM's pCVR is itself biased and adds counterfactual (IPS/DR) regularisers. In practice, ESMM-style entire-space training is a strong default, not a solved problem.

**MMoE (Ma et al. 2018, Google)** handles tasks that conflict (click vs order vs return):
$$f^k(x) = \sum_{i=1}^{n} g^k_i(x)\, f_i(x),\qquad g^k(x) = \text{softmax}(W_{g^k} x),\qquad \hat y_k = h^k\big(f^k(x)\big)$$
Here there are $n$ shared expert MLPs $f_i$, and each task $k$ has its own gate. **PLE (Tang et al. 2020, Tencent)** gives each task private experts plus shared experts, stacked in several extraction levels. This reduces the "seesaw" effect where improving one task hurts another. It is the most common multi-task ranker structure today. The final ranking score is a weighted combination, e.g. $\text{pCTR}^{\alpha}\cdot(\text{pCVR}\cdot\text{price})^{\beta}\cdot(1-\text{pReturn})^{\gamma}$, with exponents tuned online.

### 4.6 Calibration and negative-downsampling correction
**Downsampling.** Keep every positive and a fraction $r$ of negatives. The model then learns odds that are $1/r$ times too high:
$$\frac{p'}{1-p'} = \frac{1}{r}\cdot\frac{p}{1-p}\quad\Longrightarrow\quad p = \frac{p'}{p' + (1-p')/r}\qquad(\text{equivalently } \text{logit}(p) = \text{logit}(p') + \log r)$$
This is exact if the model is otherwise calibrated. AUC does not change (the map is monotone), but log loss and every bid-weighted decision do. He et al. (2014) describe the same correction.

**Post-hoc calibration.** Even without downsampling, deep models drift: overfitting on ID embeddings, distribution shift, sale events. Fit a small calibrator on fresh held-out traffic:
- **Platt scaling:** $p = \sigma(a\cdot\text{logit}(\hat p) + b)$, which is two parameters.
- **Isotonic regression:** monotone, piecewise-constant. It is flexible but needs a lot of data.
- **Per-segment calibration** (per category, surface or position). Check the **calibration ratio** $\sum \hat p / \sum y$ per segment; production targets are typically within a few percent of 1.0.

### 4.7 Ads auction (brief)
- Rank by $\text{eCPM}_i = \text{bid}_i \times \text{pCTR}_i$ (plus quality or relevance terms).
- **GSP (generalised second price):** the winner of slot $i$ pays just enough to keep its slot: $\text{CPC}_i = \frac{\text{bid}_{i+1}\,\text{pCTR}_{i+1}}{\text{pCTR}_i}$ (plus a small increment).
- pCTR enters both the *ranking* and the *price*, so systematic over-prediction for one advertiser lets it win too often *and* pay too little per click. That is why calibration is monitored per advertiser segment.
- With CPA bidding, $\text{eCPM} = \text{bid}_{\text{CPA}}\times\text{pCTR}\times\text{pCVR}$, so CVR calibration matters as much as CTR calibration.

### 4.8 Where it's heading (2024–2026)
- **Scaling laws for rankers.** Wukong (Zhang et al. 2024, Meta) builds the interaction layers from stacked FM-like blocks and shows quality improving steadily with compute. HSTU (Zhai et al. 2024) reformulates ranking as generative sequence transduction over the user's raw action stream, replacing much hand-engineered feature work.
- **Lifelong sequences:** SIM/TWIN-style retrieval over thousands to tens of thousands of past events.
- **Foundation-model features:** text and image embeddings of items (from multimodal encoders) as features to help the long tail and cold items; LLM-generated attributes.
- **Unified multi-scenario models** that serve home, search and ads from one backbone with scenario-specific towers.

---

## 5. Worked example: `deep_ctr_models.py`

**Synthetic logs with known structure** (illustrative effect sizes). 1,000,000 impressions over 7 days, 5,000 users, 2,000 items in 40 categories. True click logit:
- base $-3.6$ (overall CTR ≈ 5.3%);
- $+2.5\cdot\max_j \text{sim}^+(\text{candidate}, \text{past click}_j)$: only the *single most similar* same-category item in the user's 10-item history matters (an attention-shaped signal);
- $-0.30\cdot(\text{price}-3.5)\cdot(\text{tier}-1)$: Tier-3 users prefer cheap items, metro users premium ones (a pure cross);
- $-0.12\cdot\text{position}$, $+0.4\cdot[\text{android} \wedge \text{evening}]$, item quality, a 10% "clickbait" item flag (+CTR, −CVR), user bias.

Purchase given click depends on quality, clickbait (−), tier × price and interest match. For evaluation only, a "would buy if clicked" label is drawn for *every* impression, so pCVR can be scored over the whole impression space (impossible with real logs).

**Protocol.** Train on days 0–4, test on days 5–6. CTR models train on **negative-downsampled** data ($r=0.2$: every click plus 20% of non-clicks) and are evaluated on the full, untouched test days. All models use Adam; deep models run one epoch (the usual practice for CTR models, which overfit ID embeddings quickly after the first epoch).

**Actual output** (`python3 deep_ctr_models.py`, about 35 s):
```
impressions 1,000,000 | CTR 5.30% | CVR|click 31.56% | train days 0-4: 714,650, test days 5-6: 285,350
negative downsampling r=0.2: train rows 173,162, train CTR 21.83%

CTR model                   AUC  logloss raw  logloss corr  ECE corr  fit s
LR + hashing             0.6819       0.3034        0.1971    0.0020    2.7
FM (k=8)                 0.7146       0.2930        0.1927    0.0035    2.6
DCN-v2 (mean-pool seq)   0.7289       0.2778        0.1901    0.0027    4.1
DIN attn + DCN-v2        0.7292       0.2796        0.1901    0.0023    6.6
constant train CTR       0.5000                     0.2082
oracle (true pCTR)       0.8041                     0.1723    0.0007

Calibration of DIN on test, 5 equal-count bins (actual CTR 5.33%; mean pCTR raw 19.15%, corrected 5.10%)
 bin  mean raw p  mean corr p  observed
   0      0.0537       0.0113    0.0129
   1      0.1070       0.0234    0.0248
   2      0.1611       0.0371    0.0384
   3      0.2335       0.0576    0.0609
   4      0.4024       0.1258    0.1295

CVR: naive model sees 37,809 clicked rows; ESMM sees all 173,162 rows
model              AUC clicked  AUC all imp.*  mean pCVR all  CTCVR AUC
naive CVR (DIN)         0.7506         0.7315         0.2429     0.8086
ESMM (DIN body)         0.7557         0.7407         0.2399     0.8177
oracle                  0.7862         0.7806         0.2192     0.8760
* vs simulated buy-if-clicked labels on EVERY test impression (only possible in simulation)

total runtime 35.4s
```
`python3 deep_ctr_models.py --gradcheck` prints max relative errors of 3.5e-11 (FM), 1.3e-06 (DCN-v2), 5.0e-06 (DIN) and 3.4e-05 (ESMM).

**How to read it:**
1. **Interactions matter.** LR + hashing (no crosses) reaches 0.682 AUC. FM's pairwise terms add +0.033. The DCN-v2 cross network + MLP adds another +0.014 over FM (0.729), and log loss falls from 0.1971 to 0.1901. The tier × price cross and the candidate × history match are exactly what LR cannot represent without hand-made features.
2. **DIN ≈ DCN-v2 here (0.7292 vs 0.7289).** Be honest about this in an interview. With a 10-item history covering 4 interests, the mean-pooled sequence vector times the candidate embedding (which the cross layer computes) already captures most of the match signal. Target attention pays off when sequences are long and diverse (hundreds of events, many interests), which is the production setting DIN was built for. Across five earlier tuning runs (different epochs and learning rates), DIN minus DCN-v2 ranged from −0.002 to +0.008 AUC.
3. **The oracle gap (0.804 vs 0.729)** is mostly estimation error. 173k training rows are not enough to learn 5,000 user and 2,000 item embeddings well. Real systems train on billions of rows.
4. **Downsampling correction is essential.** Raw DIN predicts a mean pCTR of 19.15% against an actual 5.33% (because the training CTR was 21.8%). After $p = p'/(p' + (1-p')/r)$, the mean is 5.10% and every bin matches the observed CTR within about 0.4 percentage points. Log loss drops from 0.2796 to 0.1901, **while AUC is identical**. A raw model would be ranked "fine" by AUC and still overcharge every advertiser by about 3.6×.
5. **ESMM beats the naive CVR model** on every column: CVR AUC over all impressions 0.7407 vs 0.7315, CTCVR AUC (what ranking actually uses) 0.8177 vs 0.8086. The naive model is trained on clicked rows, where interest match (which raises CVR) is over-represented, so it over-predicts on the full space (mean 0.243 vs oracle 0.219). ESMM is less biased (0.240) but not unbiased, consistent with the ESCM² critique.
6. **ESMM needs more training than CTR.** Its CVR head only gets gradient through the product $p_1 p_2$. With one epoch, ESMM was *worse* than the naive model in a trial run (all-impression CVR AUC 0.719 vs 0.732); with two epochs it wins. Multi-task gains depend on training details.
7. **Downsampling and ESMM are compatible.** Every click (hence every purchase) is kept, so $P(\text{buy}\mid x, \text{kept}) = \text{pCTR}'(x)\cdot\text{pCVR}(x)$. Only the CTR head needs the correction; pCVR is unchanged. The demo corrects pCTR before computing CTCVR.

---

## 6. Evaluation

### Offline
| Metric | Formula | Notes |
|---|---|---|
| Log loss | $-\frac1n\sum[y\log\hat p + (1-y)\log(1-\hat p)]$ | Primary for CTR: measures ranking *and* calibration |
| Normalised entropy (NE) | $\frac{\text{logloss}}{-[\bar y\log\bar y + (1-\bar y)\log(1-\bar y)]}$ | Log loss relative to predicting the base rate; comparable across days with different CTR (He et al. 2014). Demo DIN: 0.1901 / 0.2082 ≈ 0.91 |
| AUC | $P(\hat p_{+} > \hat p_{-})$ | Ranking only; blind to calibration ([../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/)) |
| GAUC | $\frac{\sum_u w_u\,\text{AUC}_u}{\sum_u w_u}$, $w_u$ = impressions or clicks of user $u$ | Ranking *within* a user; what the feed actually needs (introduced in the DIN paper) |
| Calibration ratio | $\sum\hat p / \sum y$ | Overall and **per segment** (category, position, tier, advertiser) |
| ECE | $\sum_b \frac{n_b}{n}\lvert\bar{\hat p}_b - \bar y_b\rvert$ | Reliability diagram summary |

Small offline gains matter: in large CTR systems, +0.001 AUC or −0.1% NE is often considered significant, because it multiplies over billions of impressions. Check them with multiple seeds and days.

### Online
- **Ads:** revenue per mille (RPM), CTR, advertiser ROI / conversions per spend, auction-level calibration.
- **Organic feed:** orders and GMV per session, CTR, add-to-cart rate.
- **Guardrails:** latency, return and RTO rates, seller diversity, ad load, user complaints; budget pacing for ads.
- A/B test design: [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/). Ads experiments can have marketplace interference (advertisers' budgets are shared across arms), so budget-split or advertiser-level randomisation may be needed.

### Why offline and online disagree
- **Calibration shifts** move auction outcomes even when AUC is unchanged.
- **Feedback loops:** the new model changes which items are shown, so the test logs (collected under the old model) do not represent its traffic.
- **Delayed conversions:** the offline CVR label is truncated by the attribution window.
- **Position:** offline, position is the logged one; online, the model also changes the positions.
- **Proxy mismatch:** CTR gains on clickbait items that later get returned.

---

## 7. Serving and production notes
- **Latency:** score ~500–2,000 candidates in 10–40 ms. Compute user-side work (sequence embeddings, user tower of the MLP) once per request and broadcast it to all candidates; batch candidates on GPU or use optimised CPU inference.
- **Embedding tables:** most of the model's memory. Hash, threshold rare IDs, quantise to fp16/int8 for serving, and shard tables across hosts.
- **Training cadence:** online / streaming training every few minutes to hours on fresh logs for CTR (IDs and trends change fast), with a full retrain periodically. CVR labels wait for the attribution window.
- **Log features at serving time** ("log and wait") instead of re-joining them later. This avoids training/serving skew and leakage.
- **Calibration layer:** the last step before the auction, refitted frequently (hourly or daily) and per segment. Recalibrate immediately when a sale event starts.
- **Monitoring:** calibration ratio per segment, prediction distribution drift, feature null rates, embedding-table hit rates, and NE on the last hour versus a baseline.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Forgetting the downsampling correction | pCTR inflated (demo: 19.2% predicted vs 5.3% actual); auctions overcharge | $p = p'/(p'+(1-p')/r)$, then a per-segment calibration check |
| Judging a CTR model by AUC alone | Blind to calibration, which drives bids and value models | Track log loss / NE and the calibration ratio too |
| CVR trained on clicks, served on impressions | Sample selection bias; over-prediction on unclicked regions | ESMM / entire-space multi-task; IPS/DR-style corrections |
| Labelling CVR before the attribution window closes | Recent clicks look like non-conversions; pCVR biased down | Wait or model the delay (Chapelle 2014) |
| Position used as a normal feature at serving | The model learns "slot 1 is good" and can't use it fairly | Fixed position at serving, or a separate position (shallow) tower |
| Training several epochs over ID embeddings | Sudden overfitting after epoch 1 (a known "one-epoch" phenomenon in deep CTR models) | One epoch on fresh data; early stopping on next-day data |
| Hash table too small | Collisions blur popular IDs | Size the table for the head IDs; frequency thresholds; compositional embeddings |
| Feature leakage via counters | CTR counter includes the label's own click | Point-in-time joins; log features as served |
| Shared-bottom multi-task with conflicting tasks | One task improves while another degrades (seesaw) | MMoE / PLE gates, loss weighting, task-specific towers |
| Not recalibrating during sale events | Base-rate shift makes every pCTR wrong | Fast recalibration, event features, fresher training data |
| Mean-pooling very long histories | Interests blur; relevant past behaviour drowned out | DIN-style target attention; SIM-style retrieval of relevant behaviours |
| Duplicated impressions in training | Overweights some users and inflates negatives | Dedup on (user, item, session) |

---

## 9. Interview questions

1. **Why do ads need calibrated pCTR when feed ranking only needs AUC?**
   An auction multiplies pCTR by bids, and GSP prices depend on the ratio of neighbouring eCPMs. Over-predicting for one advertiser lets it win too often and pay the wrong price. Organic ranking within a list only uses the order of scores.

2. **You downsampled negatives at 10%. How do you correct the predictions?**
   The odds are inflated by $1/r$: $p = p'/(p'+(1-p')/r)$, or add $\log r$ to the logit. AUC is unchanged; log loss and calibration are fixed. Then verify the calibration ratio per segment.

3. **Explain DCN-v2's cross layer. Why not just use a deeper MLP?**
   $x_{l+1} = x_0 \odot (W x_l + b) + x_l$ adds one degree of explicit feature crossing per layer, with a residual. MLPs approximate multiplicative interactions inefficiently. Low-rank $W = UV^\top$ (or a mixture of low-rank experts) keeps it cheap.

4. **What problem does DIN solve, and why no softmax?**
   Mean-pooling a diverse history blurs interests. DIN weights each past behaviour by its relevance to the *candidate* (target attention), so the user representation changes per candidate. Without softmax, the pooled vector's magnitude keeps the *intensity* of the interest (many matching clicks vs one).

5. **How do you handle sequences of 10,000 events?**
   SIM-style two stages: a cheap search (same category, or embedding nearest neighbours) picks the top-K relevant behaviours, then exact target attention runs on those. Precompute and cache the user-side part per request.

6. **What is sample selection bias in CVR, and how does ESMM fix it?**
   CVR is trained on clicked impressions but applied to all impressions. ESMM trains pCTR and pCTCVR = pCTR × pCVR on all impressions, with shared embeddings. pCVR is learned implicitly over the entire space, and it borrows representation from the data-rich CTR task.

7. **MMoE vs PLE vs shared-bottom?**
   Shared-bottom forces all tasks to use one representation, so conflicting tasks hurt each other. MMoE gives each task a softmax gate over shared experts. PLE adds task-private experts and multi-level extraction, which reduces the seesaw effect.

8. **Conversions arrive up to 7 days after the click. How do you train CVR?**
   Options: wait for the window (stale data); train now and correct with a delayed-feedback model that estimates the probability that a conversion is still coming (Chapelle 2014); or use importance weighting for not-yet-observed conversions. Monitor the calibration of recent cohorts separately.

9. **The new model wins +0.3% AUC offline but RPM drops online. Why?**
   Likely calibration drift (prices and auction outcomes changed), feedback-loop or position effects, or gains concentrated on low-bid or low-value traffic. Check the calibration ratio per advertiser and position, and NE, not only AUC.

10. **How do you build features for a ₹199 product listed by a new seller yesterday?**
    Hashed ID (with almost no data) plus content: category, price bucket, attributes, text and image embeddings, seller-level aggregates (with smoothing toward category priors). Exploration slots collect early feedback. Expect weak calibration, so monitor new items as a segment.

11. **How does eCPM change for CPA ads, and what does that imply for the model?**
    $\text{eCPM} = \text{bid}_{\text{CPA}}\times\text{pCTR}\times\text{pCVR}$. Both models must be calibrated, and CVR must be defined on the impression space (ESMM) because the auction scores unclicked impressions.

12. **Why one epoch?**
    Deep CTR models with large ID embedding tables often overfit sharply at the start of the second epoch: the embeddings memorise the training impressions. Streaming one-pass training on fresh data is both the fix and the natural production setup.

---

## 10. References
- McMahan et al. *Ad Click Prediction: a View from the Trenches.* KDD 2013 (FTRL, hashing, calibration in production).
- He et al. *Practical Lessons from Predicting Clicks on Ads at Facebook.* ADKDD 2014 (GBDT+LR, normalised entropy, downsampling correction).
- Rendle. *Factorization Machines.* ICDM 2010.
- Cheng et al. *Wide & Deep Learning for Recommender Systems.* DLRS 2016.
- Guo et al. *DeepFM: A Factorization-Machine based Neural Network for CTR Prediction.* IJCAI 2017.
- Beutel et al. *Latent Cross: Making Use of Context in Recurrent Recommender Systems.* WSDM 2018 (MLPs model multiplicative interactions inefficiently).
- Wang et al. *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems.* WWW 2021.
- Naumov et al. *Deep Learning Recommendation Model for Personalization and Recommendation Systems (DLRM).* 2019.
- Zhou et al. *Deep Interest Network for Click-Through Rate Prediction.* KDD 2018.
- Zhou et al. *Deep Interest Evolution Network for Click-Through Rate Prediction.* AAAI 2019.
- Pi et al. *Search-based User Interest Modeling with Lifelong Sequential Behavior Data for CTR Prediction (SIM).* CIKM 2020.
- Chang et al. *TWIN: TWo-stage Interest Network for Lifelong User Behavior Modeling in CTR Prediction at Kuaishou.* KDD 2023.
- Ma et al. *Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate (ESMM).* SIGIR 2018.
- Wang et al. *ESCM²: Entire Space Counterfactual Multi-Task Model for Post-Click Conversion Rate Estimation.* SIGIR 2022.
- Ma et al. *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE).* KDD 2018.
- Tang et al. *Progressive Layered Extraction (PLE): A Novel Multi-Task Learning Model for Personalized Recommendations.* RecSys 2020.
- Chapelle. *Modeling Delayed Feedback in Display Advertising.* KDD 2014.
- Shi et al. *Compositional Embeddings Using Complementary Partitions for Memory-Efficient Recommendation Systems.* KDD 2020.
- Zhang et al. *Towards Understanding the Overfitting Phenomenon of Deep Click-Through Rate Models.* CIKM 2022 (the one-epoch phenomenon).
- Zhang et al. *Wukong: Towards a Scaling Law for Large-Scale Recommendation.* ICML 2024.
- Zhai et al. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU).* ICML 2024.
