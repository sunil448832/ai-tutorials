# E-commerce ML: Classical Problems

This folder covers the ML problems an Indian e-commerce company runs every day: search, recommendations, ads, forecasting, pricing, fraud and RTO, catalog, logistics and customer analytics. Meesho, Flipkart, Myntra and Amazon India all solve some version of these. The notes are written for **Data Scientist / ML Engineer interviews** at those companies, where the case round asks things like *"how would you rank search results?"* or *"predict which COD orders will be returned"*.

Each tutorial is built around **what industry runs now (2024–2026)**: hybrid retrieval, two-tower and sequential recommenders, DCN-v2 / DIN / multi-task rankers, global GBDT and time-series foundation models, causal ML (DML, meta-learners), graph features, multimodal embeddings and LLM-based extraction. Older techniques appear only as the **baseline** each modern method has to beat, because interviewers still ask why the old way loses.

Every folder has:
- **`README.md`**: the business problem, formulation and label traps, features, models (baseline → current industry approach → where it's heading), a worked example, evaluation, production notes, pitfalls, interview questions and references
- **`*.py`**: a from-scratch NumPy demo on synthetic e-commerce data that implements a simplified version of the modern method and compares it with the baseline. It runs in under a minute.

## Problems

| # | Problem | Where you see it on the app | Current industry methods (baseline in brackets) | Priority |
|---|---|---|---|---|
| 01 | [Search retrieval & ranking](01_search_ranking/) | Search results page | Hybrid BM25 + dense retrieval, ANN (HNSW), RRF, multi-stage LambdaMART → cross-encoder reranking, unbiased LTR, LLM relevance labels (BM25 only) | ⭐⭐⭐ |
| 02 | [Query understanding & autocomplete](02_query_understanding/) | Search bar, typo / Hinglish queries | Multilingual embedding classifiers, seq2seq / LLM spell correction and transliteration, LLM query rewriting, semantic autocomplete (noisy channel, trie) | ⭐⭐ |
| 03 | [Recommendations](03_recommendations/) | Home feed, "Similar products", "Frequently bought together" | Two-tower with in-batch softmax + logQ, sequential transformers (SASRec), MMoE / PLE ranking, semantic-ID generative retrieval, HSTU (popularity, item-item CF) | ⭐⭐⭐ |
| 04 | [CTR / CVR prediction & ads](04_ctr_cvr_prediction/) | Feed ranking, sponsored listings | DCN-v2, DeepFM, DIN target attention, ESMM / MMoE multi-task, calibration, eCPM auctions (LR, FM) | ⭐⭐⭐ |
| 05 | [Demand forecasting](05_demand_forecasting/) | Inventory, sale-event planning | Global GBDT with lag / promo features, DeepAR / TFT / PatchTST, Chronos / TimesFM foundation models, quantile forecasts, MinT reconciliation (seasonal naive, ETS) | ⭐⭐ |
| 06 | [Pricing & discounts](06_pricing_and_discounts/) | Price tags, coupons, sale discounts | Double ML elasticity, heterogeneous effects, contextual bandits, budget-constrained coupon allocation (naive log-log) | ⭐⭐ |
| 07 | [Fraud, abuse & RTO](07_fraud_and_rto/) | COD eligibility, returns, reviews | GBDT workhorse, graph features + GNNs for rings, event-sequence models, address NLP, cost-sensitive policy layer (logistic regression) | ⭐⭐⭐ |
| 08 | [Catalog understanding](08_catalog_understanding/) | Seller listing upload, duplicate listings | CLIP / SigLIP multimodal embeddings, transformer taxonomy classifiers, LLM / VLM attribute extraction, embedding + ANN dedup (TF-IDF, MinHash) | ⭐⭐ |
| 09 | [Delivery ETA & logistics](09_delivery_eta_and_logistics/) | "Delivery by Tue" promise | GBDT and DeepETA-style models, quantile / distributional outputs, conformal-calibrated promises (linear regression) | ⭐⭐ |
| 10 | [Customer analytics](10_customer_analytics/) | Retention campaigns, CRM | Uplift with T / X / DR-learners, causal forests, GBDT + sequence churn, ML-based CLV (RFM, BG/NBD) | ⭐⭐⭐ |

⭐⭐⭐ = the most common e-commerce case-round topics; know them end to end.

## How to run

```bash
pip install -r ../ml-coding/requirements.txt      # numpy only
python 01_search_ranking/search_ranking.py         # each folder has one script
```

## The framework every case round expects

Use the same skeleton for every problem. The tutorials follow it.

```
1. Business goal     What money metric moves? (GMV, orders, margin, RTO cost, retention)
2. ML formulation    Task type, unit of prediction, label definition and its traps
3. Data              Tables, label delay, leakage, bias (position, selection, survivorship)
4. Features          User × item × context × time; offline/online parity
5. Baseline          Heuristic / popularity / last-value first, and the number to beat
6. Model             Classical model you can defend → when a deep model is worth the cost
7. Offline eval      Metric that matches the decision (NDCG, PR-AUC, WAPE, Qini, calibration)
8. Online eval       A/B test on the business metric + guardrails (latency, returns, seller fairness)
9. Production        Latency budget, retrain cadence, cold start, monitoring and drift
```

### Traps that come up in every problem

| Trap | Where it bites | Covered in |
|---|---|---|
| **Implicit feedback is not ground truth.** No click ≠ dislike; the item may not have been seen | Search, recs, CTR | 01, 03, 04 |
| **Position / exposure bias.** The current model chose what users saw, so logs reflect its choices | Search, recs, ads | 01, 03, 04 |
| **Delayed labels.** RTO, returns and churn are known days or weeks later | Fraud / RTO, churn, CVR | 04, 07, 10 |
| **Leakage through time.** Random splits leak the future; split by time | Everything | all |
| **Confounding.** Price, discounts and targeting were not assigned at random | Pricing, uplift | 06, 10 |
| **Sale-event non-stationarity.** Big sale days break seasonality and models trained on normal weeks | Forecasting, ranking, ETA | 05, 09 |
| **Long tail and cold start.** Most SKUs and sellers have little data | Recs, forecasting, catalog | 03, 05, 08 |
| **Offline ≠ online.** A better AUC or NDCG can lose the A/B test | Everything | all |

## Indian e-commerce context, in brief

These traits make the problems different from the US-centric textbook versions. Each tutorial points out where they matter.

- **New and price-sensitive users**, many from Tier-2/3 cities and new to online shopping. Price and discount are strong features, and trust signals such as ratings and returns matter more.
- **Vernacular and Hinglish queries** ("saree under 500", "kurti for ladies", "joote"), plus transliteration and misspellings. See 02.
- **Cash on delivery** is common, so orders get refused at the door (RTO) and logistics money is lost. See 07.
- **Long-tail, unbranded catalogs** from many small sellers produce duplicate listings and messy titles and attributes. See 08.
- **Sale events** (festive season, big billion-day style sales) cause demand, traffic and delivery-time spikes. See 05, 09.
- **Pincode-level logistics** means serviceability and ETA vary sharply by location. See 09.

## Related material in this repo

- [../ml-coding/](../ml-coding/): from-scratch implementations these tutorials build on, especially [08 evaluation metrics](../ml-coding/08_evaluation_metrics/) (NDCG, AUC, AP), [13 gradient boosting](../ml-coding/13_gradient_boosting/), [14 matrix factorization](../ml-coding/14_matrix_factorization/) and [15 A/B testing](../ml-coding/15_ab_testing/)
- [../ai-system-design/08-ml-system-design.md](../ai-system-design/08-ml-system-design.md): the system-design view (architecture, scale, serving). Case Study 1 covers recommendations, 5 fraud and 8 the feature store
- [../ml-doc/](../ml-doc/): theory behind the models (regression, classification, clustering, ensembles)

## Suggested study path

1. **Week 1, ranking core:** 01 → 03 → 04. These share one pattern (candidate generation → ranking → re-ranking) and one set of biases.
2. **Week 2, risk and operations:** 07 → 09 → 05.
3. **Week 3, causal and customer:** 06 → 10. Both need you to separate correlation from the effect of an action.
4. **Then:** 02 and 08, the text-heavy problems.

For each topic, read the README, close it, and explain the problem out loud in the framework above in 20 minutes. Then run the script and answer the interview questions.

> Numbers attributed to the synthetic demos are real outputs of the scripts. Any business numbers (RTO rates, latency budgets, catalog sizes) are illustrative unless a public source is cited.
