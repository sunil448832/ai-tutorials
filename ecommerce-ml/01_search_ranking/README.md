# 01 · Search Retrieval & Ranking

> Demo: [`search_ranking.py`](search_ranking.py). It builds BM25 and a two-tower dense retriever, fuses them with RRF, trains a LambdaMART ranker made of gradient-boosted trees, and learns from position-biased clicks with IPS. NumPy only, about 30 s.

Related: query rewriting, spell correction and query classification happen *before* retrieval in [../02_query_understanding/](../02_query_understanding/). Two-tower training is covered in more depth in [../03_recommendations/](../03_recommendations/). Metric definitions are in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/), and the tree-boosting maths is in [../../ml-coding/13_gradient_boosting/](../../ml-coding/13_gradient_boosting/). For a system-design view of a multi-stage ranker, see [Case Study 1 (recommendation system)](../../ai-system-design/08-ml-system-design.md#case-study-1--recommendation-system) and [the retrieval cascade in Case Study 2](../../ai-system-design/08-ml-system-design.md#25-deep-dive-b--the-retrieval-cascade).

---

## 1. The business problem

The search bar is the highest-intent surface on the app. A user who types a query has already decided to buy something. Home-feed users are still browsing. On most marketplaces, search sessions convert several times better than feed sessions (illustrative, but true everywhere). So a small gain in search relevance turns straight into GMV.

What makes Indian e-commerce search hard:

| Property | What it does to search |
|---|---|
| **Vernacular and Hinglish queries** ("lal chappal", "ladies kurti sasta", "joote") | Sellers write English titles ("Red Sandals for Women"). There is **zero lexical overlap**, so BM25 returns nothing or returns junk. |
| **Huge long-tail seller catalog** (tens of millions of listings, many near-duplicates) | You need a retrieval stage measured in milliseconds, plus dedup and diversity in the final page. |
| **Keyword stuffing** by sellers ("kurti kurti kurti red blue green kurti") | Raw term-matching scores reward spam. The ranker must learn quality signals. |
| **Low price points and budget intent** ("under 500", "sasta") | Relevance depends on price. A ₹1,800 kurti is *not* relevant to "sasta kurti". |
| **Model-number queries** ("boat airdopes 141", "redmi 13c cover") | Dense embeddings blur rare tokens. Exact lexical match is still required. |
| **Sale events** (Big Billion Days, Diwali sales) | Query mix, CTR and inventory all shift for a week. A model trained on normal weeks miscalibrates. |

**Money metric:** search GMV per search session, or search conversion rate (orders ÷ search sessions). **Supporting metrics:** CTR@k, add-to-cart rate, null-result rate, query reformulation rate. **Guardrails:** return rate (a relevance-bait listing that gets returned costs more than it earns), latency p99, and seller-side fairness or exposure.

---

## 2. Problem formulation

Search is a **multi-stage ranking** problem:

```
query ──► query understanding (02) ──► retrieval: 10^7 ─► ~10^3 ──► L1 rank: 10^3 ─► ~10^2 ──► L2 rank: 10^2 ─► 50 ──► business rules / blending ──► page
                                        BM25 + dense ANN            GBDT LambdaMART          cross-encoder / DNN        ads, dedup, diversity
```

- **Unit of prediction:** a (query, product, context) triple. The output is a *score*. Only the order within a query matters.
- **Task type:** learning-to-rank. Pointwise (predict relevance or CTR per item), pairwise (predict which of two items is better), or listwise (optimise a list metric such as NDCG directly). LambdaMART is a pairwise loss weighted by a listwise metric.

### Labels and their traps

| Label source | What it is | Trap |
|---|---|---|
| **Human relevance judgements** (graded 0–3, e.g. Amazon's ESCI scheme: Exact / Substitute / Complement / Irrelevant) | Raters follow a guideline | Expensive, slow, a few thousand queries per month. Raters are not your users (a Tier-1 rater misreads Tier-3 intent). |
| **LLM-generated relevance labels** | An LLM is prompted with the guideline, the query and the product title, attributes and image caption, and returns a grade | Cheap at scale (millions of pairs). Must be calibrated against a human gold set. Biases include favouring longer titles and missing vernacular nuance. Now standard practice (see §4.4). |
| **Clicks** | Implicit feedback from logs | **Position bias**: rank 1 gets clicked because it is rank 1. **Presentation bias**: image quality, discount badges. **Selection bias**: items never shown have no label at all. |
| **Add-to-cart and orders** | A stronger signal, closer to money | Sparse. **Delayed** (orders after days, returns after weeks). Confounded by price and delivery promise. |
| **Returns and RTO** | Negative signal | Known 1–3 weeks later. Use it as a down-weight or a guardrail, not as the primary label. |

A common production recipe is **graded label = f(order, add-to-cart, click, skip)**, debiased for position, plus an LLM or human graded label on a sample for offline evaluation. Multi-objective blending is covered in [../04_ctr_cvr_prediction/](../04_ctr_cvr_prediction/).

**Leakage traps:** features computed over a window that includes the label event (for example, an item's CTR that counts this very click). Random query splits where the same query string appears in train and test. Always split by time.

---

## 3. Data and features

**Tables:** `search_log(query, user, ts, shown[], positions[], clicks[], carts[], orders[])`, `catalog(product, title, attributes, category, brand, price, seller, images)`, `product_stats(daily ctr, cvr, rating, reviews, return_rate)`, `user_profile`, `query_stats(volume, null-rate, category distribution)`.

| Family | Examples | Notes |
|---|---|---|
| **Lexical match** | BM25 on title, BM25 on attributes, fraction of query terms in title, exact phrase match, model-number match | Computed per field. Titles get stuffed, but structured attributes don't. |
| **Semantic match** | bi-encoder cosine, cross-encoder score (L2 only), category match between the query classifier and the product category | The query classifier comes from [02](../02_query_understanding/). |
| **Attribute match** | colour, brand, material, size, gender match *after normalisation* ("lal" → red) | Encode it as match / contradict / unspecified. A contradicted attribute is a hard negative. |
| **Product quality** | rating, number of reviews, return rate, seller rating, image quality score, catalog completeness | Rating is noisy with few reviews: use a Bayesian average or feed both features to trees. |
| **Behavioural** | historical CTR and CVR of the product (overall and for this query), add-to-cart rate | These must be *position-debiased* and time-windowed. Leakage risk is high. |
| **Price and offer** | log price, discount %, price relative to the query's median price, COD available, delivery days | These interact with budget intent in the query. |
| **Context** | user's past categories, device, city tier, language setting, sale-day flag | Used for personalised search (L2). |

The demo uses 17 of these: `bm25, dense_cos, rrf, in_bm25_top, in_dense_top, frac_q_in_title, pred_cat_match, n_attrs, budget_query, color_match, brand_match, material_match, title_len, rating, log_reviews, hist_ctr, log_price`.

---

## 4. Models

### 4.1 Baseline: BM25 over an inverted index

This is the score Elasticsearch and OpenSearch compute by default, and the number every learned stack must beat:

$$
\text{BM25}(q,d)=\sum_{t\in q}\text{IDF}(t)\cdot\frac{f_{t,d}\,(k_1+1)}{f_{t,d}+k_1\left(1-b+b\,\frac{\lvert d\rvert}{\text{avgdl}}\right)},\qquad \text{IDF}(t)=\ln\!\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)
$$

Here $k_1\approx1.2$ saturates term frequency (so stuffing "kurti" five times helps less and less), and $b\approx0.75$ normalises for title length. Scoring is term-at-a-time over posting lists, so the cost is proportional to the posting-list lengths of the query terms rather than to $N$. BM25 fails on vocabulary mismatch (Hinglish, synonyms) and cannot use quality signals. Both failures show up clearly in the demo.

### 4.2 Current industry approach, stage 1: hybrid retrieval

**Dense bi-encoder (two-tower).** One encoder embeds the query, $u=f_\theta(q)$, and another embeds the product, $v=g_\phi(d)$, usually from title, attributes and category, sometimes with image features. Both vectors are L2-normalised and relevance is $s(q,d)=u^\top v$. Production encoders are transformers: multilingual models such as mE5, BGE-M3, LaBSE or MuRIL, fine-tuned on (query, purchased product) pairs, typically distilled to around 100M parameters or fewer for query-time latency. The product side is embedded offline, so only the query tower runs online.

**Training objective: in-batch sampled softmax with logQ correction** (Yi et al. 2019). For a batch of $B$ (query, clicked product) pairs, every other product in the batch acts as a negative:

$$
\mathcal{L}=-\frac1B\sum_{i=1}^{B}\log\frac{\exp\!\big(s(q_i,d_i)/\tau-\log Q(d_i)\big)}{\sum_{j=1}^{B}\exp\!\big(s(q_i,d_j)/\tau-\log Q(d_j)\big)}
$$

$Q(d)$ is how often $d$ appears as a positive, which is how often it gets sampled as an in-batch negative. Without the $-\log Q$ term, popular products are over-penalised as negatives and the model under-retrieves bestsellers. Temperature $\tau\approx0.05$–$0.1$. On top of in-batch negatives, production systems add **hard negatives**: BM25 top results that were not clicked, or products from the same category with a contradicted attribute. Hard negatives teach fine distinctions such as "red" vs "maroon".

**ANN serving.** Exact top-$k$ over $10^7$–$10^8$ vectors per query is too slow, so an approximate index is used:
- **HNSW** (Malkov & Yashunin): a multi-layer proximity graph searched greedily. Queries take $O(\log N)$ hops, recall above 0.95 at around 1 ms. Memory is high (vectors plus about 32 links per node).
- **IVF-PQ** (FAISS, ScaNN): cluster into $\sqrt{N}$ lists, probe a few, and compress vectors with product quantisation to 16–64 bytes. Lower memory, slightly lower recall.
- **Filtered ANN:** search usually has hard filters (in-stock, serviceable pincode, category). Pre-filter with per-partition indexes or use filter-aware HNSW. Post-filtering an unfiltered top-$k$ can return empty pages.

**Why hybrid and not dense-only.** Dense retrieval wins on paraphrase and vernacular. BM25 wins on rare exact tokens: model numbers, brand spellings, sizes. In the demo, dense retrieval recovers 87% of relevant items on Hinglish queries where BM25 gets 38%, but only 30% of exact-SKU matches where BM25 gets 100%. You run both and fuse them. Learned sparse retrieval (SPLADE) is a third option that keeps an inverted index but expands terms.

**Reciprocal rank fusion** (Cormack et al. 2009) merges ranked lists without calibrating their scores against each other:

$$
\text{RRF}(d)=\sum_{r\in\text{retrievers}}\frac{1}{k+\text{rank}_r(d)},\qquad k=60
$$

In practice you often **union** the candidate sets (BM25 top-$K$ ∪ dense top-$K$) and let the L1 ranker sort them, using RRF score and per-retriever ranks as features. In the demo, truncating RRF to 100 items loses recall that the union keeps.

### 4.3 Current industry approach, stage 2: multi-stage learning-to-rank

**L1 ranker: GBDT with a LambdaMART objective.** GBDTs remain the workhorse L1 ranker on tabular features in 2024–2026 (LightGBM `lambdarank`, XGBoost `rank:ndcg`). They are fast (about 10 µs per item), robust to feature scale, need no feature engineering for interactions, and are hard to beat. Qin et al. (ICLR 2021) showed that well-tuned GBDTs match or beat neural rankers on standard LTR benchmarks.

**RankNet → LambdaRank → LambdaMART** (Burges 2010). For a query, take every pair $(i,j)$ with $y_i>y_j$. RankNet models $P(i\succ j)=\sigma(s_i-s_j)$ and minimises the cross-entropy $C_{ij}=\log(1+e^{-\sigma(s_i-s_j)})$, with gradient

$$
\lambda_{ij}=\frac{\partial C_{ij}}{\partial s_i}=\frac{-\sigma}{1+e^{\sigma(s_i-s_j)}} .
$$

RankNet treats a swap at ranks 40/41 the same as a swap at ranks 1/2. **LambdaRank** fixes this by scaling each pair's gradient by how much NDCG would change if the two items swapped places:

$$
\lambda_{ij}\leftarrow\lambda_{ij}\cdot\lvert\Delta\text{NDCG}_{ij}\rvert,\qquad \lvert\Delta\text{NDCG}_{ij}\rvert=\frac{\lvert(2^{y_i}-2^{y_j})\,(D_i-D_j)\rvert}{\text{IDCG}},\quad D_r=\frac{1}{\log_2(1+\text{rank}_r)}
$$

$$
\lambda_i=\sum_{j:\,y_i>y_j}\lambda_{ij}-\sum_{j:\,y_j>y_i}\lambda_{ji}
$$

**LambdaMART** fits each boosting tree to these $\lambda_i$ as pseudo-gradients, using Newton leaf values with hessians $h_i=\sum\sigma^2\rho_{ij}(1-\rho_{ij})\lvert\Delta\text{NDCG}_{ij}\rvert$:

$$
\gamma_{\text{leaf}}=-\frac{\sum_{i\in\text{leaf}}\lambda_i}{\sum_{i\in\text{leaf}}h_i+\lambda_{\text{reg}}},\qquad \text{split gain}=\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}
$$

```
LambdaMART(groups, T trees, lr):
  bin each feature into ≤ 32–255 quantile bins          # LightGBM histogram trick
  s = 0 for every row
  repeat T times:
     for each query: compute (λ_i, h_i) from current s and labels     # O(n_q^2) pairs
     grow a depth-d tree on (binned X, λ, h) using histogram split search
     s += lr * tree(X)
```

The cost per tree is $O(\sum_q n_q^2)$ for the lambdas plus $O(N\cdot F)$ for histogram building per level. Truncating $\Delta$NDCG at $k$ means pairs that both sit below rank $k$ contribute nothing.

**L2 ranker: neural, personalised, sometimes a cross-encoder.** Over the top ~100–200 items, production systems run either:
- a **DNN ranker** (DCN-v2, DIN-style attention over the user's recent behaviour; see [04](../04_ctr_cvr_prediction/)) trained multi-task on click, add-to-cart and order, which adds personalisation and context, or
- a **cross-encoder** (a BERT-style model reading `[CLS] query [SEP] title + attributes`), which scores relevance jointly and is much more accurate than a bi-encoder on fine distinctions. It is expensive (about 1–5 ms per pair on GPU), so it is often **distilled** into the L1 GBDT as a feature, or used only to generate training labels.

Final scores are blended: $\text{score}=w_1\,p(\text{click})+w_2\,p(\text{order}\mid\text{click})\cdot\text{price}+\dots$, then business rules (sponsored slots, dedup of near-duplicate listings from [08](../08_catalog_understanding/), seller diversity).

### 4.4 Current industry approach: unbiased LTR and LLM labels

**Position bias.** Under the **examination hypothesis**, $P(\text{click}\mid d,k)=\theta_k\cdot\gamma_d$: the probability of examining rank $k$ times the relevance of $d$. Training on raw clicks teaches the model to reproduce the old ranking. **Inverse propensity scoring** (Joachims et al. 2017) re-weights each click:

$$
\mathbb{E}\!\left[\frac{c_{d,k}}{\theta_k}\right]=\gamma_d \quad\Rightarrow\quad \mathcal{L}_{\text{IPS}}=\sum_{(q,d,k):\,c=1}\frac{1}{\theta_k}\,\ell(s_d,\cdot)
$$

You estimate $\theta_k$ by randomising a small slice of traffic: swap result 1 with result $k$ (RandPair), then compare click rates on the *same* documents at the two positions, which gives $\hat\theta_k/\hat\theta_1$. Alternatives without interventions are regression EM (Wang et al. 2018), intervention harvesting across rankers (Agarwal et al. 2019), or adding position as a feature during training and fixing it to a constant at serving. Clip $1/\theta_k$ (for example at 10–20) to control variance.

**LLM-generated relevance labels.** Since 2023, large search teams have used LLMs as relevance raters. Thomas et al. (SIGIR 2024, Bing) report LLM labels that agree with human preferences about as well as human raters do, at a tiny fraction of the cost. A typical recipe:
1. Write the rating guideline as a prompt: grade 0–3, ESCI definitions, Indian context ("sasta" means budget intent, Hinglish colour words).
2. Label a human gold set of a few thousand pairs, measure agreement (Cohen's κ, per-grade confusion), and iterate on the prompt.
3. Label millions of (query, candidate) pairs. Use them (a) for offline NDCG evaluation on every model change, (b) as training labels or distillation targets for the GBDT and cross-encoder, and (c) to mine hard negatives for the bi-encoder.
4. Re-audit regularly. LLM raters drift with prompt or model version, and they tend to over-reward keyword-matching titles.

### 4.5 Where it's heading (2025–2026)

- **LLM rerankers.** Listwise prompting (RankGPT, Sun et al. 2023) is too slow for head traffic, but it is distilled into smaller cross-encoders and used on the long tail and on null-result queries.
- **LLM query rewriting before retrieval** ("shaadi ke liye lehenga under 2000" → structured filters + rewritten query), covered in [02](../02_query_understanding/).
- **Multimodal retrieval.** Joint text+image embeddings (CLIP/SigLIP-style, [08](../08_catalog_understanding/)) let "flower print kurti" match products whose titles never mention the print.
- **Generative retrieval.** The model decodes product IDs (semantic IDs, as in DSI / TIGER) instead of searching an index. This is still research-stage for large, fast-changing catalogs, but it is being piloted for recommendations ([03](../03_recommendations/)).
- **Conversational and agentic shopping assistants.** They sit on top of the same retrieval and ranking stack, which they call as tools.

---

## 5. Worked example (the demo)

`python3 search_ranking.py` builds the following world, using fixed seeds:

- **4,000 products** in 12 categories. Each has a brand, colour and material, an English title, and a hidden quality score. Quality is observed only through noisy proxies: rating, reviews and historical CTR. Ratings with fewer than 15 reviews are random 3.8–5.0, which is the "4.8 stars from 3 reviews" problem. 12% of listings are keyword-stuffed with low quality. 15% carry a model code such as `x217`.
- **Queries** come from intents (category plus optional colour, brand, material, budget, or a model code). 40% are typed in Hinglish ("lal suti kurtis", "kala joote"), and 10% are navigational ("boat x217").
- **Relevance labels** (0–3) follow a non-additive guideline. The wrong category gets 0. A contradicted typed attribute caps the grade at 1. A budget query with price above ₹500 caps it at 1. Otherwise quality decides.
- **A two-tower** model (token-embedding towers with mean pooling) is trained for 600 steps of in-batch softmax with logQ correction on a 20k-row click log.
- **Ranking:** 300 training queries and 150 test queries. NDCG@10 uses the ideal ranking over the *whole catalog*, so retrieval misses are penalised too.

Real output:

```
catalog: 4000 products, 363 title terms, avg title 9.5 tokens, 11% keyword-stuffed
two-tower step    0  in-batch softmax loss 8.285
two-tower step  300  in-batch softmax loss 1.395
two-tower step  599  in-batch softmax loss 1.434
ranker queries: 300 train / 150 test (31% of test query strings never appear in the click log)

--- stage 1 retrieval, test queries: recall of products with rel>=2 ---
retriever                         all  English  Hinglish  model-code
BM25 top-100                    0.624    0.824     0.382       1.000
dense two-tower top-100         0.865    0.859     0.872       0.296
hybrid RRF top-100              0.855    0.840     0.873       0.987
hybrid union (<=200)            0.892    0.902     0.879       1.000
(model-code column: recall of the exact SKU on 15 navigational queries)

--- stage 2 ranking of the hybrid union, test queries: NDCG@10 (ideal = full catalog) ---
ranker                                       all  English  Hinglish spam@10
BM25 retrieval + BM25 order (baseline)     0.335    0.441     0.209   32.7%
hybrid + RRF order                         0.583    0.558     0.613   15.1%
hybrid + linear regression on labels       0.835    0.822     0.851    0.5%
hybrid + LambdaMART (30 trees, depth 4)    0.864    0.857     0.874    1.5%
(LambdaMART trained in 12.8s)

--- learning from position-biased clicks (logged under the RRF order, top-10 shown) ---
propensity p(rank)/p(1): true 1.00 0.50 0.33 0.25 0.20 0.17
                         est. 1.00 0.49 0.33 0.25 0.21 0.17
LambdaMART on naive clicks                 0.661    0.647     0.679    9.9%
LambdaMART on IPS-corrected clicks         0.817    0.808     0.827    0.3%

total runtime 36.0s
```

Training time and total runtime vary from machine to machine. The metrics are deterministic.

How to read it:

1. **BM25 collapses on Hinglish.** Recall is 0.38 vs 0.82 on English, because "lal chappal" shares no tokens with "red sandals". BM25 also puts keyword-stuffed listings in a third of the top-10 slots, since stuffing raises term frequency. Its NDCG@10 is 0.335.
2. **The dense two-tower** learns "chappal ≈ sandals" and "lal ≈ red" purely from co-clicks. Its Hinglish recall (0.87) matches its English recall. But it **misses 70% of exact model-code matches**: a code seen a handful of times in the click log gets a poorly trained embedding, and mean pooling dilutes it. This is the textbook argument for hybrid retrieval.
3. **The hybrid union** keeps the strengths of both: 0.89 recall overall and 1.00 on model codes. Truncated RRF top-100 drops a few items that the union keeps.
4. **Learned ranking gives the biggest jump** (0.58 → 0.84–0.86). Quality, attribute-match and budget features push down keyword-stuffed and contradicting listings. **LambdaMART beats the linear model** (0.864 vs 0.835) because the relevance guideline is made of gates: wrong category means 0, and a contradicted attribute or price above budget caps the grade at 1. Trees express those as splits. A linear score cannot.
5. **Position bias.** Clicks logged under the RRF order give CTR@1 far above CTR@10, mostly because of position. LambdaMART trained on raw CTR learns to imitate the logging ranker (0.661). After estimating propensities with the swap experiment (the estimates match the truth to two decimals) and dividing CTR by $\hat\theta_k$, the same model reaches 0.817. That is most of the way to the 0.864 trained on true graded labels, using clicks only.

What the toy leaves out: no transformer encoders, exact search instead of HNSW, no cross-encoder L2, and the query-understanding outputs (normalised colour and brand, budget flag) are taken as given. Topic [02](../02_query_understanding/) builds them.

---

## 6. Evaluation

### Offline

| Metric | Formula | Use |
|---|---|---|
| Recall@K (retrieval) | $\frac{\lvert\text{relevant}\cap\text{top-}K\rvert}{\lvert\text{relevant}\rvert}$ | Retrieval stage. The ranker cannot fix what retrieval missed. |
| NDCG@k | $\frac{1}{\text{IDCG@}k}\sum_{r=1}^{k}\frac{2^{y_r}-1}{\log_2(r+1)}$ | Graded relevance. The main ranking metric. |
| MRR | $\frac{1}{\lvert Q\rvert}\sum_q\frac{1}{\text{rank of first relevant}}$ | Navigational queries (one right answer). |
| Null / low-result rate | share of queries with fewer than $n$ results above threshold | Catches vocabulary mismatch. Watch it for vernacular queries. |
| Slice metrics | NDCG by query frequency (head/torso/tail), language, category, new products | Average NDCG hides tail regressions. |

Full metric derivations: [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/). Compute IDCG over *all* judged items for the query, not just retrieved ones, or retrieval regressions will look free.

**Offline labels:** a fixed human gold set (a few thousand queries) plus LLM-judged labels on fresh queries, plus **counterfactual click metrics** (IPS-weighted CTR of the new ranking on old logs). The last is noisy when the new ranking differs a lot from the logged one.

### Online

A/B test on **search conversion, GMV per search session, and add-to-cart rate**. **Interleaving** (team-draft interleaving of the two rankers' results within one page) needs 10–100× less traffic than A/B to detect a ranking preference, so it is used to screen candidates before a full A/B test. The A/B test design (sample size, CUPED variance reduction) is in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

**Guardrails:** p99 latency, return rate of search orders, null-result rate, query reformulation rate (users re-typing means they failed), sponsored revenue, seller exposure concentration.

### Why offline and online disagree

- Offline labels measure topical relevance. Users also care about price, delivery date and image, which raters ignore.
- Click-trained offline metrics inherit position bias from the logging ranker, so they favour rankers that look like the current one.
- Novel results the new ranker surfaces have no labels and get counted as irrelevant (the "unjudged = bad" assumption).
- Sale-day traffic, or a holdout period that does not match the A/B period.

---

## 7. Serving and production notes

- **Latency budget** (illustrative, for p99 around 150–200 ms end to end): query understanding 10–20 ms, BM25 and ANN in parallel 15–30 ms, L1 GBDT over about 1,000 candidates 10–20 ms, L2 DNN over about 200 candidates 20–40 ms, blending and rules 5 ms.
- **Indexing:** product embeddings are recomputed when titles or images change and on model releases. Re-embedding the whole catalog is a batch job. Query and product towers must use **the same model version**, or vectors become incompatible, so an index swap is a versioned, atomic rollout.
- **Retraining:** the GBDT ranker weekly or daily on fresh logs. Bi-encoders less often (monthly), since a retrain forces a full re-index. Retrain or re-weight before sale events, or add a sale-day feature.
- **Cold start (new products):** no clicks, so behavioural features are missing. Rely on content (dense retrieval works from day one), use a Bayesian prior for CTR, and give new items an **exploration** boost in a few slots.
- **Caching:** head queries (the top 10–20% of distinct queries cover most traffic) can cache retrieval results for minutes. Tail queries cannot.
- **Monitoring:** null-result rate, CTR@k by slice, feature drift (especially behavioural features during sales), ANN recall against exact search on a sample, and embedding-norm drift.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Training on raw clicks | The model learns the old ranking's position bias and feedback-loops on it | IPS with estimated propensities, position-as-feature, randomised slices |
| Dense-only retrieval | Misses model numbers, sizes, exact brand strings (demo: 30% recall on SKU codes) | Hybrid BM25 + dense, union candidates, learned fusion |
| BM25 on stuffed titles | Spam ranks high (demo: 33% of BM25 top-10 is stuffed listings) | k1 saturation helps a little. Quality features and a learned ranker fix it. Penalise stuffing at catalog ingestion ([08](../08_catalog_understanding/)). |
| No logQ correction in in-batch softmax | Popular items get over-penalised as negatives, so bestsellers drop out of retrieval | Subtract $\log Q(d)$ from logits, or use mixed negative sampling |
| Truncating fused lists too early | A retriever's unique hits get cut | Union candidates, let L1 sort |
| IDCG computed over retrieved items only | Retrieval regressions look free offline | IDCG over all judged items |
| Rating as a raw feature | "5.0 from 2 reviews" beats "4.3 from 20k" | Bayesian average, or rating × log(reviews) given to trees |
| Behavioural feature leakage | Item CTR includes the click being predicted, so offline numbers look great and online does nothing | Point-in-time feature joins, time-based split |
| Unclipped IPS weights | Huge variance from rare low-position clicks | Clip $1/\theta_k$, self-normalised IPS |
| LLM labels used without calibration | Systematic biases (prefers verbose titles, misses vernacular) leak into the ranker | Gold set agreement checks, prompt versioning, periodic human audit |
| Mismatched tower versions | Query vectors from model v2 against an index built with v1 give garbage | Version embeddings and swap index and model atomically |

---

## 9. Interview questions

1. **Why do you need both BM25 and dense retrieval?** Dense retrieval handles vocabulary mismatch (Hinglish, synonyms, paraphrase). BM25 handles rare exact tokens (model numbers, sizes, brand strings) that embeddings blur. Run both, union or RRF-fuse, and let the ranker arbitrate.
2. **Explain LambdaMART in two minutes.** RankNet gives a pairwise logistic gradient on score differences. LambdaRank scales each pair's gradient by $\lvert\Delta\text{NDCG}\rvert$ of swapping the two items, so top-of-list mistakes dominate. LambdaMART fits boosted regression trees to those per-item lambdas with Newton leaf values. It optimises NDCG "implicitly" even though NDCG is non-differentiable.
3. **Pointwise vs pairwise vs listwise?** Pointwise regresses or classifies each item: simple, calibrated, but it spends capacity on items that are never shown. Pairwise learns relative order, which matches the ranking task better. Listwise (ListNet, softmax loss, LambdaRank-style weighting) optimises the list metric directly. Pointwise CTR models are still used when you need calibrated probabilities for blending with bids ([04](../04_ctr_cvr_prediction/)).
4. **How do you handle position bias?** Use the examination model $P(c)=\theta_k\gamma_d$. Estimate $\theta_k$ by result randomisation (swap 1↔k) or by EM or intervention harvesting. Train with IPS weights $1/\theta_k$ (clipped), or add position as a training feature and set it to a constant at serving.
5. **What is in-batch softmax and why logQ?** Other positives in the batch serve as free negatives. But items appear as negatives in proportion to their popularity, which biases the model against popular items. Subtracting $\log Q(d)$ corrects the sampled softmax towards the full softmax.
6. **How would you get relevance labels for 10 million query-product pairs?** Write the human guideline as an LLM prompt, validate against a human gold set (κ, per-grade confusion), label at scale, and use the labels for offline evaluation and as training or distillation targets. Keep human audits to catch drift.
7. **Why might a model with better offline NDCG lose the A/B test?** The labels ignore price and delivery, there are unjudged novel results, offline click metrics favour the logging ranker, latency went up, or returns increased.
8. **Cross-encoder vs bi-encoder?** A bi-encoder embeds query and product independently, so product vectors can be precomputed and ANN works: fast, less accurate. A cross-encoder attends over both jointly: accurate, but $O(\text{candidates})$ transformer passes per query, so it is used only at L2 over about 100 items, or distilled.
9. **A new seller uploads 50k products. How do they get found?** Dense and BM25 retrieval work from content on day one. Behavioural features are missing, so use priors or category averages. Reserve exploration slots and track time-to-first-impression.
10. **"lal chappal" returns zero results. What do you check?** Query understanding (transliteration and synonyms, [02](../02_query_understanding/)), whether dense retrieval ran or timed out, filters (pincode serviceability, stock), and whether the ANN index has the category. Then look at null-result rate by language slice.
11. **How do you make BM25 robust to keyword stuffing?** $k_1$ saturation and $b$ length normalisation limit the gain. The real fix is not trusting titles alone: use attribute-field matches, quality features, and catalog-side stuffing detection.
12. **What would you change for Big Billion Days?** Pre-warm caches for predicted head queries, add a sale-day feature or a short-window model, refresh behavioural features hourly, tighten latency (scale out ANN replicas), and watch return-rate guardrails because discount-driven clicks are less intent-pure.

---

## 10. References

- Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in IR.
- Burges, C. et al. (2005). *Learning to Rank using Gradient Descent* (RankNet). ICML.
- Burges, C. (2010). *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research Tech Report MSR-TR-2010-82.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS.
- Qin, Z. et al. (2021). *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* ICLR.
- Cormack, G., Clarke, C. & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
- Malkov, Y. & Yashunin, D. (2018). *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs.* IEEE TPAMI.
- Karpukhin, V. et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
- Nigam, P. et al. (2019). *Semantic Product Search.* KDD (Amazon).
- Huang, J.-T. et al. (2020). *Embedding-based Retrieval in Facebook Search.* KDD.
- Yi, X. et al. (2019). *Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations.* RecSys.
- Formal, T. et al. (2021). *SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking.* SIGIR.
- Chen, J. et al. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings.* arXiv:2402.03216.
- Nogueira, R. & Cho, K. (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
- Joachims, T., Swaminathan, A. & Schnabel, T. (2017). *Unbiased Learning-to-Rank with Biased Feedback.* WSDM.
- Wang, X. et al. (2018). *Position Bias Estimation for Unbiased Learning to Rank in Personal Search.* WSDM.
- Agarwal, A. et al. (2019). *Estimating Position Bias without Intrusive Interventions.* WSDM.
- Reddy, C. et al. (2022). *Shopping Queries Dataset: A Large-Scale ESCI Benchmark for Improving Product Search.* arXiv:2206.06588.
- Thomas, P. et al. (2024). *Large Language Models can Accurately Predict Searcher Preferences.* SIGIR.
- Sun, W. et al. (2023). *Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents.* EMNLP.
- Tay, Y. et al. (2022). *Transformer Memory as a Differentiable Search Index.* NeurIPS.
