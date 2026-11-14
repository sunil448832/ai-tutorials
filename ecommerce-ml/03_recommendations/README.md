# 03 · Recommendations: Two-Tower Retrieval and Sequential Recommenders

> Modelling view of e-commerce recommendations as built in 2024–2026: a **two-tower retriever trained with in-batch sampled softmax + logQ correction**, a **transformer over the user's behaviour sequence**, ANN serving, and a multi-task ranker on top.
> Explicit-rating matrix factorisation (biased MF, SGD, ALS) is already covered in [../../ml-coding/14_matrix_factorization/](../../ml-coding/14_matrix_factorization/). It is not repeated here; it only appears as historical context.
> For the system-design view (QPS, feature store, latency budget, architecture diagram), see Case Study 1 in [../../ai-system-design/08-ml-system-design.md](../../ai-system-design/08-ml-system-design.md).

Files:
- `two_tower_and_sequential.py`: NumPy-only demo. It compares popularity and item-item CF (baselines) with a two-tower retriever (with and without logQ) and a SASRec-style self-attention model, using a temporal holdout. The gradients are written by hand, and `--gradcheck` verifies them.

---

## 1. The business problem

Recommendations are on almost every screen of a shopping app:

| Surface | Example | What it should do | Typical candidate source |
|---|---|---|---|
| Home feed | Meesho / Flipkart / Myntra home page, infinite scroll | Personalised discovery for the session's intent | Two-tower ANN, sequence model, trending, exploration |
| "Similar products" | Product detail page (PDP), below the hero image | **Substitutes**: other kurtis like this one | Item-to-item embeddings (co-view, image/text similarity) |
| "Frequently bought together" | PDP / cart | **Complements**: phone → cover, kurti → leggings | Co-purchase statistics, directional item-to-item model |
| "Because you viewed X" | Home widgets, push notifications | Resume an unfinished intent | Last-N items → item-to-item |
| Post-purchase / reorder | Order confirmation, grocery reorder | Repeat or complementary buys | Purchase history, repeat-cycle models |

**Why it matters.** A large share of sessions never use the search bar. This is especially true for first-time, Tier-2/3 users who browse rather than type (typing Hinglish or vernacular queries is effortful; see [../02_query_understanding/](../02_query_understanding/)). For a social-commerce or reseller app, the feed *is* the store. Resellers scroll the feed, pick products and share them to WhatsApp, so a "click" may really be a "share to my customers".

**The money metric** is orders or GMV per active user (or per session), and for marketplaces also *net* GMV after returns and RTO (return-to-origin of COD orders that the customer refuses; see [../07_fraud_and_rto/](../07_fraud_and_rto/)). CTR is the cheap proxy you train on. The gap between "clicked" and "kept the order" shapes the whole design: optimising clicks alone leads to clickbait thumbnails and cheap items that get returned.

**Indian e-commerce specifics that change the modelling:**
- **Huge long tail with a very high churn of new listings.** Small sellers list products every day at low price points. Cold-start items are the normal case, so ID-only models are not enough. The item tower needs content features (see [../08_catalog_understanding/](../08_catalog_understanding/)).
- **Sparse, short histories.** Many users are new or infrequent, so the model has to read intent from the current session (a sequence model) rather than from a long profile.
- **Sale events** (Big Billion Days, Great Indian Festival, Diwali sales). Traffic, the mix of new users and the price distribution all shift for a few days. A model trained on last month is stale during the event, and popularity is extremely skewed.
- **Price sensitivity varies by tier and region**, and the same category behaves very differently in a metro and in a Tier-3 town. User and context features such as pincode tier, language and device price band matter.

---

## 2. Problem formulation

### Two stages: retrieval, then ranking
```
catalogue (10^7–10^8 items) ──retrieval──▶ ~500–2,000 candidates ──ranking──▶ ~50 ──re-rank──▶ ~20 shown
         two-tower ANN, sequence model,        multi-task DNN (DCN-v2/DIN,        diversity, dedup,
         item-to-item, trending, exploration   MMoE/PLE) → see 04                 business rules
```
- **Retrieval (candidate generation)**, which is the focus of this file, must be *recall-oriented* and cheap: score $10^7$ items in about 10–30 ms. Only **factorised** models work at this stage, i.e. score $= f(\text{user}) \cdot g(\text{item})$, because the item side can then be precomputed and indexed for nearest-neighbour search.
- **Ranking** is *precision-oriented* and expensive: rich user × item cross features and multi-task heads (click, add-to-cart, order). This is the CTR/CVR problem in [../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/).

### Task and label
- **Retrieval task:** extreme multi-class classification. Given the user context $x$ (profile + recent sequence + time + surface), predict *which item* they interact with next: $P(i \mid x) = \frac{\exp s(x,i)}{\sum_{j \in \mathcal{I}} \exp s(x,j)}$.
- **Unit of prediction:** (request context, item). Each logged positive interaction is one training example, which turns into "predict this item from the prefix before it".
- **Label: implicit feedback.** Clicks, add-to-cart, wishlist, order, share. There are no explicit negatives; an unclicked item may simply never have been seen. Common choices:
  - Positives: click with dwell time > a few seconds, add-to-cart, order. Weight them by value, e.g. order > cart > click.
  - Negatives: **sampled**, either in-batch, random from the catalogue, or mixed (Section 4.2). Do not treat "every unclicked item" as negative.

**Label traps:**
| Trap | What happens | Mitigation |
|---|---|---|
| Exposure bias | You only observe clicks on items the old system showed | Log impressions; add exploration traffic; use multiple retrieval sources |
| Position bias | Items in slot 1 get clicked because they are in slot 1 | Position as a training-only feature or debiasing, mainly at the ranker; see [../01_search_ranking/](../01_search_ranking/) |
| Popularity / sampling bias | In-batch negatives over-represent popular items | logQ correction (Section 4.2) |
| Leakage | Random splits let the model see future interactions ("trained on Diwali, tested on September") | **Temporal split**: train before T, evaluate after T |
| Repeat consumption | Groceries are re-bought; fashion rarely is | Separate "buy again" source; decide whether the eval excludes seen items |
| Accidental clicks, bots, resellers | Noisy or atypical behaviour | Dwell filters, bot filtering, reseller-specific models |

---

## 3. Data and features

**Tables you would have:**
- `events(user_id, item_id, event_type, ts, surface, position, session_id, device)`: impressions, clicks, add-to-cart, orders, shares
- `catalog(item_id, category_path, price, discount, seller_id, brand, attributes, title, images, created_at)`
- `users(user_id, pincode, tier, language, signup_date, device_model)`
- `orders(order_id, user_id, item_id, payment_mode, delivered/returned/RTO, ts)`

**Feature families:**

| Tower | Family | Concrete features |
|---|---|---|
| User / query tower | Identity | hashed `user_id` embedding (optional: hurts cold users, helps heavy users) |
| | Behaviour sequence | last 50–200 item IDs with event type, timestamp gap, surface; the core input to a sequence model |
| | Aggregates | category affinity vector, median price clicked, recency of last order, COD share |
| | Context | hour, day of week, sale-event flag, surface (home vs PDP), app language, device price band, pincode tier |
| Item tower | Identity | hashed `item_id` embedding |
| | Content | category path, brand, seller, price bucket, discount, attributes; text embedding of the title; image embedding |
| | Quality / popularity | trailing CTR, conversion rate and return rate, rating; usually given to the *ranker*, not the retriever (it adds popularity bias) |
| | Freshness | age of the listing; whether the item launched in the last 7 days |

Rule of thumb: the retriever's item tower should work for an item with **zero interactions**. The content features (category, price, text/image embedding) make that possible, and the ID embedding is a residual on top.

---

## 4. Models

### 4.1 Baseline (the heuristic you must beat)
**Popularity** (trending in the last N hours, per category and region) plus **item-item collaborative filtering**: $s(i,j) = \frac{|U_i \cap U_j|}{\sqrt{|U_i|\,|U_j|}}$ (cosine on co-clicks), and the score for user $u$ is $\sum_{i \in I_u} s(i,j)$. Item-to-item CF ("customers who viewed this also viewed", Linden et al. 2003) is still a strong, cheap, explainable candidate source, and it remains in production as *one of several* retrieval sources. Historically, matrix factorisation for implicit data (weighted ALS, Hu et al. 2008; BPR, Rendle et al. 2009) replaced it as the main model; see [../../ml-coding/14_matrix_factorization/](../../ml-coding/14_matrix_factorization/). Two-tower models generalise MF: MF is a two-tower model whose towers are just ID lookups.

### 4.2 Current industry approach (1): two-tower retrieval

**Architecture.**
$$u = f_\theta(\text{user features, sequence, context}) \in \mathbb{R}^d,\qquad v_i = g_\phi(\text{item ID, category, price, text, image}) \in \mathbb{R}^d,\qquad s(u,i) = \frac{u^\top v_i}{\tau}$$
Each tower is an MLP over concatenated embeddings. $u$ and $v$ are often L2-normalised, with a temperature $\tau \approx 0.05$. Covington et al. (2016) introduced the "average the embeddings of watched items, then an MLP" user tower for YouTube. The demo uses a minimal version: $u = W^\top \text{mean}(v_{h_1..h_L})$ and $v_i = E_i + C_{\text{cat}(i)}$.

**Training objective: sampled softmax with in-batch negatives.** The full softmax over $10^7$ items is too expensive. In a batch of $B$ (user, positive item) pairs, the other $B-1$ positives act as negatives:
$$\mathcal{L} = -\frac{1}{B}\sum_{b=1}^{B} \log \frac{\exp\big(s(u_b, v_b) - \log Q(b)\big)}{\sum_{j=1}^{B}\exp\big(s(u_b, v_j) - \log Q(j)\big)}$$
It is cheap because the batch's item vectors are already computed: one $B \times B$ matrix multiply.

**Why logQ correction.** In-batch negatives are not uniform. An item appears in the batch with probability $Q(j) \propto$ its frequency as a positive, so popular items are used as negatives far more often than tail items. Sampled-softmax theory (Bengio & Senécal 2008; Jean et al. 2015) says that subtracting $\log Q(j)$ from each logit gives a consistent estimate of the full-softmax gradient. Without it, the model learns $s(u,j) \approx \log P(j\mid u) - \log Q(j)$, which **pushes popular items down** and over-recommends the tail. Yi et al. (2019, YouTube) made this practical for streaming training by estimating $Q(j)$ online from the average gap between occurrences of each item. The demo shows the effect directly (Section 5).

**Gradient** (for one row $b$; $p_{bj}$ is the softmax over the corrected logits):
$$\frac{\partial \mathcal{L}_b}{\partial u_b} = \frac{1}{\tau}\Big(\sum_j p_{bj} v_j - v_b\Big),\qquad \frac{\partial \mathcal{L}_b}{\partial v_j} = \frac{1}{\tau}\big(p_{bj} - \mathbb{1}[j=b]\big)\,u_b$$
In matrix form: $G = (P - I)/B$, $\nabla U = GV$, $\nabla V = G^\top U$. That is all `in_batch_softmax` in the demo does.

**Negatives in practice:**
- *In-batch only:* biased toward popular items (fixed by logQ) and never shows tail items as negatives.
- *Mixed negative sampling* (Yang et al. 2020): in-batch negatives plus a set of uniformly sampled catalogue items, each with its own $\log Q$.
- *Hard negatives:* items that were shown but not clicked, or items with a high retriever score from another category. They help precision but are risky because some are false negatives. Use a small fraction.
- *Duplicates:* if item $j$ is the positive of two rows in the batch, mask it out as a negative for the other row (the demo does this).

**Pseudo-algorithm**
```
precompute q[j] = frequency of item j as a positive   (or streaming estimate, Yi et al.)
for each batch of (user_context_b, pos_item_b), b = 1..B:
    U = user_tower(context)            # B × d
    V = item_tower(pos_items)          # B × d
    S = U V^T / tau  - log q[pos_items][None, :]
    mask S[b, j] where pos_item_j == pos_item_b and j != b
    loss = cross_entropy(S, labels = arange(B))
    backprop into both towers
serving: V_all = item_tower(all items) → build ANN index (HNSW / ScaNN / IVF-PQ)
         at request time: u = user_tower(context); top-K = ANN(u)   # no logQ at serving
```
**Complexity:** training costs $O(B^2 d)$ for the logits plus the towers, per batch. Serving costs one user-tower forward pass plus an ANN query, roughly $O(\log N)$ for HNSW, instead of $O(Nd)$ brute force. Item embeddings for $10^8$ items × 64 dims × 1 byte (int8/PQ) ≈ 6.4 GB.

**Why two-tower won over MF:** it uses side features, so cold items and users get embeddings; it fits the streaming training pipelines already built for ranking; one model serves many surfaces (by adding the surface as a context feature); and it serves through the same ANN infrastructure as semantic search (see [../01_search_ranking/](../01_search_ranking/)).

### 4.3 Current industry approach (2): sequential recommenders

The user tower above treats history as a *bag*. But "what will you click next" depends heavily on **order and recency**. A user who just viewed three blue kurtis wants a fourth or matching leggings, whatever they bought last month. Sequential models encode the ordered history.

**SASRec (Kang & McAuley 2018):** a causal transformer over the item sequence.
$$x_t = v_{h_t} + p_t,\qquad H = \text{TransformerBlock}^{(L)}(x_1..x_T)\ \text{with causal mask},\qquad P(i_{t+1} = j) \propto \exp(H_t^\top v_j)$$
For one head of one block:
$$q_t = x_t W_Q,\quad k_s = x_s W_K,\quad a_{ts} = \text{softmax}_{s \le t}\Big(\frac{q_t^\top k_s}{\sqrt d}\Big),\quad H_t = x_t + \sum_{s\le t} a_{ts}\, x_s W_V$$
plus LayerNorm, a feed-forward layer and dropout (see [../../ml-coding/12_self_attention/](../../ml-coding/12_self_attention/)). Training predicts the next item at **every** position, so one sequence of length $T$ yields $T$ examples in one forward pass. The output layer **shares** the item embedding table $v_j$, so the sequence model is itself a two-tower model: the user tower is the transformer and the item tower is the embedding (+ content). That is why it plugs straight into ANN serving.

**BERT4Rec (Sun et al. 2019):** a bidirectional transformer trained with masked-item prediction (a Cloze task). The original paper reported large gains over SASRec. Petrov & Macdonald (2022) found these gains hard to reproduce and largely due to training differences: SASRec trained with a full or large sampled softmax (instead of one negative + BCE) is as strong or stronger. The practical lesson: **the loss and the negatives matter more than the architecture.**

**Other families:** GRU4Rec (Hidasi et al. 2016) for session-based recommendation without user IDs (useful for logged-out users); graph models (PinSage, Ying et al. 2018) when the item-item graph is the main signal.

**Production details:**
- The input is a sequence of *events*, not just item IDs: embed (item, event type, surface, time gap) and sum them.
- The sequence length is usually 50–200 recent events, combined with long-term aggregates (category affinity) for older behaviour.
- The user vector is computed **at request time** from a real-time event stream, so the feed reacts within the session. This is the main operational difference from a nightly-batch MF.
- Complexity is $O(T^2 d)$ per sequence for attention, which is fine for $T \le 200$.

**Pseudo-algorithm (SASRec with sampled softmax)**
```
for each batch of user sequences (right-aligned, padded, length T):
    X = item_emb[seq] + pos_emb                       # B × T × d
    H = causal_transformer(X)                         # B × T × d
    targets = seq shifted left by one
    for every non-pad position t: logits = H_t · V_{in-batch / sampled}^T − log q
    loss = cross_entropy(logits, targets); backprop
serving: u = H_last for the user's latest T events → ANN over item_emb
```

### 4.4 The ranking stage: multi-task models (brief; detail in 04)
The top ~1,000 candidates are scored by a heavier model with cross features, trained on impressions with several heads: $P(\text{click})$, $P(\text{add-to-cart} \mid \text{click})$, $P(\text{order} \mid \text{click})$, and sometimes $P(\text{return})$. Shared-bottom networks suffer when the tasks conflict, so **MMoE** (Ma et al. 2018: several expert MLPs with a per-task softmax gate) and **PLE** (Tang et al. 2020: shared plus task-specific experts, progressively extracted) are the standard choices. The final score is a value model, e.g. $\text{score} = p_{\text{click}}\cdot(w_1 + w_2\, p_{\text{order}\mid\text{click}} \cdot \text{price}) - w_3\, p_{\text{return}}$, with weights tuned by A/B tests. ESMM, DIN, DCN-v2 and calibration are covered in [../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/).

### 4.5 "Similar products" vs "frequently bought together"
| | Similar products (substitutes) | Frequently bought together (complements) |
|---|---|---|
| Relationship | Symmetric: kurti A ≈ kurti B | **Directional**: phone → cover is good, cover → phone is not |
| Training signal | Co-view in the same session, same-query clicks, image/text similarity | Co-purchase in the same order or cart within a short window |
| Model | Item-item two-tower or the same item embedding with cosine similarity; image+text embeddings for cold items | Directed co-purchase counts with lift, $\frac{P(j\mid i)}{P(j)}$; a "next-basket" sequence model; separate query/target item towers |
| Main constraint | Show alternatives in the *same* category and price band | *Different* category; usually cheaper than the anchor item |
| Pitfall | Recommending exact duplicates from other sellers (needs dedup; see [../08_catalog_understanding/](../08_catalog_understanding/)) | Popular items (a charging cable) co-occur with everything; use lift, not raw counts |

### 4.6 Cold start
- **New item:** the content tower (category, price, text and image embedding) gives a usable vector on day 0. Reserve a few exploration slots in the feed, use a bandit or a boost for new items, and keep their ID embedding at zero until they get traffic. Note: the demo's item tower is ID + *category* only, which is too coarse to rank a new item above warm ones in the same category. Its new items get zero recall (Section 5), which is why production towers include text and image features.
- **New user:** context features (pincode tier, language, device, acquisition campaign, first query) plus in-session sequence modelling. After 3–5 clicks, a sequence model is already personalising.
- **Sale events:** short-window popularity and trending sources get more weight; retrain or fine-tune on event data daily.

### 4.7 Where it's heading (2024–2026)
- **Generative retrieval with semantic IDs (TIGER, Rajput et al. 2023).** Each item gets a short tuple of discrete codes ("semantic ID") from an RQ-VAE over its content embedding, so similar items share code prefixes. A seq2seq transformer *generates* the semantic ID of the next item from the history, and beam search replaces ANN. New items get IDs from content immediately, which helps cold start.
- **Generative recommenders / HSTU (Zhai et al. 2024, Meta).** Recommendation is reformulated as sequential transduction over a user's whole action stream, using a modified attention block (HSTU) that scales to very long sequences and very large models. The paper reports quality that keeps improving with compute (scaling-law behaviour), which the older DLRM-style rankers did not show. Retrieval and ranking are both expressed as generative tasks.
- **LLM / foundation-model features.** Text and image foundation-model embeddings in the item tower; LLM-generated item attributes; LLMs as rerankers or explainers for cold-start and conversational shopping. Heavy LLMs are mostly *offline* (labelling, feature generation, distillation) because of serving cost.

---

## 5. Worked example: `two_tower_and_sequential.py`

**Synthetic data with known structure.** 3,000 users, 1,500 items in 30 categories, 60 days. Each user has 2–3 favourite categories and a private "style" vector. Each *next* click is generated by:
- 30% long-term taste: a category from the user's favourites;
- 40% "similar item": the same category as the last click, with style close to the last item;
- 30% "complement": a fixed complement category of the last click (phone → cover).

Item popularity is long-tailed, and 8% of items launch in the last 15% of the window (cold items). By construction, the *order* of clicks carries signal, so a sequence model should win.

**Protocol.** Temporal split at day 50: train on clicks before day 50. For each warm user, the target is the **first post-cutoff click on an item they have not clicked before**. Training data is every (prefix → next item) pair inside the training window, using the last 20 items of the prefix. Already-clicked items are excluded from ranking. With one target per user, Recall@10 equals HitRate@10.

**Models.** Popularity; item-item cosine CF (top-100 neighbours, shrinkage 10); two-tower (ID + category item tower, mean-pooled history user tower, in-batch softmax, Adam, 6 epochs) with and without logQ; SASRec-lite (same item tower and loss, with a one-layer, single-head causal self-attention user tower read out at the last position). The SASRec-lite gradients through attention are derived by hand. `python3 two_tower_and_sequential.py --gradcheck` prints max relative errors of 3.7e-08 (two-tower) and 1.5e-05 (SASRec-lite).

**Actual output** (`python3 two_tower_and_sequential.py`, about 35 s on a laptop CPU):
```
clicks 61,271 | users 3000 | items 1500 | train density 0.0091
temporal split at day 50/60: 48,094 (prefix -> next item) training pairs | 2498 test users | 2.2% of test targets are items launched after the cutoff

model                  Recall@10   NDCG@10  Coverage  pop. rank  fit s
Popularity                0.0645    0.0360      1.2%          5    0.0
Item-item cosine CF       0.1653    0.0859     47.7%         75    0.1
Two-tower, no logQ        0.0661    0.0305     90.1%        690    5.3
  train loss by epoch: 5.319 -> 4.686
Two-tower + logQ          0.1585    0.0849     51.0%         69    5.7
  train loss by epoch: 5.568 -> 4.711
SASRec-lite               0.2450    0.1383     62.7%        105   18.6
  train loss by epoch: 5.228 -> 4.157

total runtime 33.0s
```
`Coverage` = share of the catalogue that appears in at least one user's top-10. `pop. rank` = median popularity rank of the recommended items (0 = most clicked). It measures popularity bias.

**How to read it:**
1. **Popularity** reaches only 6% recall and uses 1.2% of the catalogue (the same ~18 items for everybody).
2. **Item-item CF is a strong baseline.** It reaches 0.165 recall without any training. Always report it; a neural retriever that cannot beat it is not worth its serving cost.
3. **Two-tower without logQ collapses to 0.066.** Its recommendations have median popularity rank 690 of 1,500, so it recommends the tail. That is the sampling-bias effect from Section 4.2: popular items appear as in-batch negatives in almost every batch and get pushed down. **Adding logQ (one line of code) recovers 2.4× the recall**, and the popularity rank moves to 69, close to item-item CF.
4. **Two-tower + logQ ≈ item-item CF here.** Both see history as an unordered bag. In this data the strongest signal is "what did you click *last*", which a mean-pool cannot isolate. With real side features (text, image, price, context) and cold items, the two-tower has advantages item-item CF cannot match. This demo does not show those.
5. **SASRec-lite gives +48% Recall@10 and +61% NDCG@10 over the best bag-of-items model.** Attention with the last item as the query learns to weight the most recent clicks, which the generator uses 70% of the time. Coverage is higher too (62.7%), because recommendations follow each user's recent context rather than their global profile.
6. **2.2% of targets are cold items** (launched after the cutoff). None of the models hit them. Popularity and CF have no data on them, and the demo's item tower knows only their category. That is the case for content features and exploration slots.

**Caveats (say them in an interview):** the generator was *designed* with sequential structure, so the size of SASRec's win is a property of the simulation, not a general fact. No hyperparameters were tuned on the test window (they are reasonable defaults). Real SASRec uses LayerNorm, FFN, dropout, several blocks and a loss at every position.

---

## 6. Evaluation

### Offline metrics (formulas in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/))
| Metric | Formula | Notes |
|---|---|---|
| Recall@K | $\frac{\lvert \text{top-}K \cap \text{relevant}\rvert}{\min(K, \lvert\text{relevant}\rvert)}$ | The main **retrieval** metric (K = 100–1,000 for candidate generation; K = 10 for a final list) |
| HitRate@K | $\mathbb{1}[\text{any relevant in top-}K]$ | Same as Recall@K for one target |
| NDCG@K | $\frac{\sum_{r=1}^{K} rel_r / \log_2(r+1)}{\text{IDCG@K}}$ | Rewards putting the hit near the top |
| MRR | $\frac{1}{\lvert U\rvert}\sum_u \frac{1}{\text{rank}_u}$ | Sensitive to the first hit only |
| Catalogue coverage | $\frac{\lvert\bigcup_u \text{top-}K(u)\rvert}{\lvert\mathcal{I}\rvert}$ | Long-tail and seller health |
| Popularity bias / novelty | median popularity rank of recommended items; $-\log_2 P(i)$ averaged | Detects collapse to bestsellers (or, as in the demo, to the tail) |
| Intra-list diversity | $1 - \text{mean pairwise cosine}$ within a list | Feed quality |

**Protocol rules:**
- **Temporal split, not random and not leave-one-out at random times.** Random splits leak future co-occurrences into training.
- **Do not use sampled metrics** (ranking the true item against 100 random negatives) for model comparison. Krichene & Rendle (2020) showed that they can reverse the ranking of models. Rank against the full catalogue, or at least against a large, fixed candidate pool.
- **Evaluate retrieval by what the ranker will see:** Recall@500 of the candidate set, measured on items the ranker would have placed in the top-20, so that both stages are tuned to the same objective.
- Slice by user type (new / light / heavy), tier, category and new items. Averages hide cold-start failures.

### Online metrics
- **Primary:** orders or GMV per user (or per session), net of returns/RTO for marketplaces.
- **Secondary:** feed CTR, add-to-cart rate, session depth (scroll), D7 retention.
- **Guardrails:** p99 latency, return rate, RTO rate, share of impressions to new sellers and new items, diversity, complaints.
- Run A/B tests with user-level randomisation and CUPED variance reduction ([../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/)). For a retrieval change, also check ranker-level metrics: did the share of final impressions coming from the new source change?

### Why offline and online disagree
- **Feedback loop:** offline logs only contain items the *old* system exposed, so a model that recommends unexposed items gets no credit offline and may win online (or the reverse).
- **Ranker interaction:** better retrieval recall does not help if the ranker discards the new candidates.
- **Proxy vs goal:** Recall@K on clicks rewards clickbait; online GMV and returns punish it.
- **Novelty effect:** new recommendations get extra curiosity clicks in the first week of an A/B test.
- **Distribution shift:** a test window that includes a sale event behaves differently from the training window.

---

## 7. Serving and production notes
- **Latency:** user tower 2–5 ms (CPU or GPU), ANN top-1,000 in 5–15 ms. Several retrieval sources run in parallel, then dedup and union. Use ANN with HNSW (Malkov & Yashunin) or ScaNN (Guo et al. 2020); IVF-PQ when memory is tight. See the latency budget in the system-design note.
- **Freshness:** the user vector is computed per request from the real-time event stream (Kafka → feature store). Item embeddings for new listings are computed within minutes by the item tower and upserted into the index; the index is rebuilt fully every day.
- **Retraining:** daily incremental or streaming training on new logs, plus a weekly full retrain. Re-estimate $Q(j)$ in streaming fashion. Before a sale event, warm-start on last year's event data.
- **Versioning:** user and item towers must come from the *same* model version, so swap the index and the user tower atomically. A mismatched pair silently returns garbage.
- **Monitoring:** embedding norm drift, ANN recall against brute force on a sample, share of candidates per source, coverage of new items, null or default-feature rates.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| In-batch negatives without logQ | Popular items over-penalised; tail-heavy, irrelevant recommendations (demo: recall 0.066 vs 0.159) | Subtract $\log Q(j)$; mixed negative sampling |
| logQ applied at serving | Shifts scores toward popular items in the wrong place | Use logQ only in the training loss |
| Random train/test split | Leakage of future co-clicks; inflated offline metrics | Global temporal split |
| Sampled-metric evaluation | Can reverse model rankings | Full-catalogue ranking |
| Same item as positive and in-batch negative | The model is pushed away from its own label | Mask duplicate targets in the batch |
| ID-only item tower | New listings unreachable (demo: 0 recall on cold items) | Content features (text, image, category, price) in the item tower |
| Popularity features in the retriever | Retriever collapses to bestsellers | Leave popularity to the ranker; or use it with care |
| Towers from different versions | Silently wrong ANN results | Atomic deploy of tower + index; version checks |
| Optimising clicks only | Clickbait, cheap items, high returns/RTO | Multi-task ranker with order and return heads; net-GMV objective |
| Treating unclicked as negative in eval | Penalises items the user never saw | Evaluate on logged positives; use exposure-aware or interleaving online tests |
| Ignoring sale-event shift | Model is stale during the most important days | Event-aware features, warm start on past events, more weight on trending sources |
| No diversity control | Ten near-identical kurtis | Re-rank with MMR/DPP-style diversity; per-seller caps |

---

## 9. Interview questions

1. **Why can't you use the ranking model for retrieval?**
   Ranking models use user × item cross features, so each item needs a separate forward pass, i.e. $10^7$ passes per request. Retrieval needs a factorised score $f(u)\cdot g(i)$, so item vectors can be precomputed and searched with ANN in $O(\log N)$.

2. **Explain in-batch negatives and the logQ correction.**
   The other positives in the batch serve as negatives, so the logits are one $B\times B$ matmul. Items appear as negatives in proportion to their popularity $Q(j)$. Without correction the model learns $\log P(j\mid u) - \log Q(j)$ and under-ranks popular items. Subtracting $\log Q(j)$ from the logits during training gives an unbiased estimate of the full-softmax gradient (Yi et al. 2019).

3. **Two-tower vs matrix factorisation?**
   MF is a two-tower model with ID-only towers. Two-tower adds side features (cold start), context (time, surface), sequence inputs and nonlinearity, and trains in the same streaming pipeline as the ranker.

4. **Why do sequential models beat bag-of-items models in e-commerce?**
   Intent is short-lived and ordered: what you viewed in the last few minutes predicts the next click better than last month's profile. A transformer can weight recent and relevant items, while a mean-pool cannot. The demo shows +48% Recall@10 on data with that structure.

5. **SASRec vs BERT4Rec?**
   SASRec is causal (next-item); BERT4Rec is bidirectional with masked-item training. Replication studies show that with comparable training (full or large sampled softmax), SASRec matches or beats BERT4Rec. The loss and the negatives matter more than the direction of attention.

6. **How do you handle a product listed 10 minutes ago?**
   The item tower computes an embedding from content (title text embedding, image embedding, category, price), so it is retrievable immediately. Add exploration slots or a new-item boost to collect feedback, then let the ID embedding learn.

7. **"Similar products" vs "frequently bought together": same model?**
   No. Substitutes are symmetric and same-category, learned from co-view and content similarity. Complements are directional and cross-category, learned from co-purchase with lift rather than raw counts so that universal items don't dominate.

8. **Recall@500 improved offline but orders did not move online. Why?**
   The ranker may discard the new candidates. Offline logs are biased toward what the old system showed. The improvement might be on items with low conversion. Check the share of final impressions coming from the new candidates, and evaluate retrieval against the ranker's top picks.

9. **How would you evaluate a recommender offline without leakage?**
   Global temporal split; rank against the full catalogue (no sampled metrics); exclude or separately handle repeat items; slice by new/heavy users, tier and new items; report coverage and popularity bias alongside recall/NDCG.

10. **How does the system change during Big Billion Days?**
    Popularity and trending sources get more weight; new users arrive with no history, so context and session sequence features matter; models are warm-started on past event data and retrained daily; guardrails tighten (latency, stock-outs: never recommend out-of-stock items).

11. **What is generative retrieval with semantic IDs?**
    Items are mapped to short code tuples (RQ-VAE over content embeddings) so similar items share prefixes. A seq2seq model generates the next item's code from the history; beam search replaces ANN. It helps cold start and makes the item space hierarchical (TIGER, 2023). HSTU (2024) extends the generative framing to ranking at very large scale.

12. **Your retriever outputs only bestsellers. Debug it.**
    Check whether popularity features are in the item tower, whether logQ is applied with the wrong sign or at serving, the temperature (too high flattens personalisation), and whether the user tower is collapsing (low variance across users). Measure the median popularity rank of recommendations per user segment.

---

## 10. References
- Covington, Adams, Sargin. *Deep Neural Networks for YouTube Recommendations.* RecSys 2016.
- Yi, Yang, Hong, Cheng, Heldt, Kumthekar, Zhao, Wei, Chi. *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys 2019.
- Yang et al. *Mixed Negative Sampling for Learning Two-tower Neural Networks in Recommendations.* WWW 2020 (Companion).
- Bengio, Senécal. *Adaptive Importance Sampling to Accelerate Training of a Neural Probabilistic Language Model.* IEEE TNN 2008. Jean, Cho, Memisevic, Bengio. *On Using Very Large Target Vocabulary for Neural Machine Translation.* ACL 2015.
- Kang, McAuley. *Self-Attentive Sequential Recommendation (SASRec).* ICDM 2018.
- Sun et al. *BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer.* CIKM 2019.
- Petrov, Macdonald. *A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation.* RecSys 2022.
- Hidasi, Karatzoglou, Baltrunas, Tikk. *Session-based Recommendations with Recurrent Neural Networks (GRU4Rec).* ICLR 2016.
- Ying et al. *Graph Convolutional Neural Networks for Web-Scale Recommender Systems (PinSage).* KDD 2018.
- Ma et al. *Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE).* KDD 2018.
- Tang, Liu, Zhao, Gong. *Progressive Layered Extraction (PLE).* RecSys 2020.
- Rajput et al. *Recommender Systems with Generative Retrieval (TIGER).* NeurIPS 2023.
- Zhai et al. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU).* ICML 2024.
- Krichene, Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020.
- Malkov, Yashunin. *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* IEEE TPAMI 2020. Guo et al. *Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN).* ICML 2020.
- Historical context: Linden, Smith, York. *Amazon.com Recommendations: Item-to-Item Collaborative Filtering.* IEEE Internet Computing 2003. Hu, Koren, Volinsky. *Collaborative Filtering for Implicit Feedback Datasets.* ICDM 2008. Rendle et al. *BPR: Bayesian Personalized Ranking from Implicit Feedback.* UAI 2009.
