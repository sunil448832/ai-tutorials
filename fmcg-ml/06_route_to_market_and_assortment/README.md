# 06 · Route-to-Market and Assortment

A brand only sells where it is on the shelf. In Indian general trade that shelf belongs to millions of small kiranas, paan shops, chemists and rural general stores, reached through distributors whose salesmen walk a fixed "beat" every week. Route-to-market (RTM) analytics decides **which outlets to serve, what each one should stock, and how the salesman's week is planned.** This tutorial covers the modelling side as sales and RTM analytics teams run it today: **outlet segmentation with k-means on behaviour features, "must-sell" and next-best-SKU recommendations by collaborative filtering (similar outlets and item-item), distribution whitespace from an outlet-potential model net of cost to serve, and beat planning with a sweep + 2-opt routing heuristic**, all feeding the salesman app and the eB2B ordering apps that kiranas now use. The "top sellers for everyone" list appears only as the baseline.

Related notes: k-means from scratch is in [../../ml-coding/04_kmeans/](../../ml-coding/04_kmeans/), nearest-neighbour methods in [../../ml-coding/03_knn/](../../ml-coding/03_knn/), and matrix factorisation (the next step after neighbourhood CF) in [../../ml-coding/14_matrix_factorization/](../../ml-coding/14_matrix_factorization/). The consumer-side version of recommendation (two-tower retrieval, sequential models) is in [../../ecommerce-ml/03_recommendations/](../../ecommerce-ml/03_recommendations/), and last-mile routing in [../../ecommerce-ml/09_delivery_eta_and_logistics/](../../ecommerce-ml/09_delivery_eta_and_logistics/). Testing a new assortment or beat plan on a subset of outlets is covered by [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/). Numeric and weighted distribution, outlet cohorts and the primary / secondary sales flow are defined in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/), and the trade schemes that ride on beat visits are evaluated in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/). The series index is [../README.md](../README.md).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [rtm_assortment.py](rtm_assortment.py): four parts on synthetic general-trade data with known truth. (1) 3,000 outlets from 5 true outlet types, segmented by **k-means++ from scratch** (k chosen by elbow and silhouette) against an A/B/C value-tier baseline, scored by adjusted Rand index. (2) 60 SKUs ordered monthly from a known propensity model; **similar-outlet CF (user-kNN)** and **item-item CF** against "top sellers for everyone" and a segment must-sell list, scored by hit rate@5 on the next 3 months of orders. (3) A territory of 4,000 outlets; an **outlet-potential regression net of cost to serve** picks 300 whitespace outlets against "nearest first" and "biggest first". (4) **Sweep beats + nearest-neighbour + 2-opt** routes for one salesman against legacy beats. NumPy, pandas and SciPy, about 5 s.

---

## 1. The business problem

### Where it shows up
- **Assortment per outlet.** Which 5 SKUs should the salesman push in this shop this week? Which "must-sell" lines should every outlet of a type carry? This is the recommendation list on the salesman's handheld (sales force automation, SFA) and on the retailer's eB2B ordering app.
- **Distribution expansion.** Which unserved outlets, villages and towns should a distributor add? The RTM team calls this **whitespace**: places where the brand could sell but is not present.
- **Beat planning.** Which outlets the salesman visits on Monday, Tuesday and so on, in what order, and how often. A beat is a fixed day route. A salesman typically covers 30–40 outlets a day, six days a week (illustrative).
- **Outlet segmentation.** Grouping outlets so that each group gets its own visit frequency, assortment, credit terms, display contracts and scheme (trade discount) design.
- **Channel design.** Whether a town is served directly by a distributor, by a sub-stockist or wholesaler, or through an eB2B app (the brand's own retailer app or a third-party one).

### Why it matters in India
- **General trade is most of the volume.** Roughly a crore small shops (illustrative order of magnitude), most with 100–200 sq ft of shelf space. A kirana stocks a few thousand items across all brands, so each brand fights for a handful of facings.
- **Numeric and weighted distribution drive sales.** A brand that reaches more shops sells more, almost mechanically. "Add 10,000 outlets in rural Uttar Pradesh" is a typical annual target.
- **Rural reach is costly.** Villages are far apart and orders are small (sachets, ₹5 and ₹10 packs). Cost to serve per rupee of sales is several times higher than in a city. Rural demand also follows the monsoon and harvest, so the value of a rural outlet changes over the year.
- **The salesman is the channel.** Lines per call (how many SKUs on each bill) is a core KPI. A good next-SKU suggestion turns into extra lines on the bill only if the salesman or the retailer acts on it.
- **eB2B apps.** Retailers increasingly order through apps run by the brand (several large FMCG companies run their own retailer apps) or by B2B platforms. These show recommendations directly to the shop owner, record every order at outlet × SKU level, and make in-app A/B tests possible.

### The money metric
| Goal | Metric |
|---|---|
| Reach | numeric distribution (% of outlets in the universe that stock the SKU), weighted distribution (same, weighted by outlet category sales) |
| Assortment depth | lines per call, unique SKUs billed per outlet per month, must-sell compliance (% of target outlets billing every must-sell line) |
| Productivity | bills per salesman per day, productive calls (visits with an order) / total calls, drop size (₹ per bill) |
| Cost | cost to serve per outlet (salesman time, travel, distributor margin, credit), km per salesman per week |
| Bottom line | incremental secondary sales and contribution from new outlets and new lines, net of cost to serve |
| Guardrails | outlet churn (outlets that stop billing), distributor ROI, stock-outs at the distributor, retailer credit overdues |

A recommendation that the shop would have ordered anyway is worth nothing. A new outlet that costs more to serve than it earns is worth less than nothing. Measure both incrementally.

---

## 2. Problem formulation

Four connected problems, each with its own unit.

**Outlet segmentation (unit: outlet).** Standardise outlet features $z_i \in \mathbb{R}^d$ (value, lines, pack mix, category mix, order frequency, distance). k-means finds $k$ centres $\mu_1,\dots,\mu_k$ and assignments $c(i)$ that minimise the within-cluster sum of squares

$$\min_{c,\ \mu}\ \sum_{i=1}^{n} \lVert z_i - \mu_{c(i)} \rVert^2 .$$

Lloyd's algorithm alternates "assign each outlet to its nearest centre" and "move each centre to the mean of its outlets". k-means++ seeds the centres far apart, which avoids most bad local optima. $k$ is chosen by the elbow in the objective, the **silhouette** $s_i = \dfrac{b_i - a_i}{\max(a_i, b_i)}$ ($a_i$ = mean distance to own cluster, $b_i$ = mean distance to the nearest other cluster), and, above all, whether the sales team can act on the segments.

**Next-best SKU (unit: outlet × SKU).** Let $n_{os}$ be the number of months outlet $o$ ordered SKU $s$ in the history window and $r_{os} = \log(1 + n_{os})$. For each outlet, score every SKU it has **never** ordered and recommend the top $K$. Two neighbourhood scores:

$$\text{user-kNN:}\quad \hat r_{os} = \frac{\sum_{o' \in N_K(o)} \operatorname{sim}(o, o')\ \mathbb{1}[n_{o's} > 0]}{\sum_{o' \in N_K(o)} \operatorname{sim}(o, o')}, \qquad \operatorname{sim}(o, o') = \frac{r_o^\top r_{o'}}{\lVert r_o\rVert\,\lVert r_{o'}\rVert}$$

$$\text{item-item:}\quad \hat r_{os} = \sum_{s'} r_{os'}\ \operatorname{sim}(s', s)$$

where $N_K(o)$ is the $K$ most similar outlets. The target is a future order of a new line. Score with **hit rate@K**: the share of outlets for which at least one of the $K$ recommended SKUs was ordered for the first time in the next 3 months. Precision@K and recall@K complete the picture.

**Whitespace (unit: unserved outlet, then town).** Fit an outlet-potential model on served outlets, $\log y_o = x_o^\top \beta + \varepsilon_o$, with $x_o$ from an outlet census (size, type, main-road location, pincode affluence, town class). Predict for unserved outlets with the log-normal mean correction $\hat y_o = \exp(x_o^\top\hat\beta + \hat\sigma^2/2)$. The net monthly value of adding outlet $o$ is

$$\hat\pi_o = m\,\hat y_o - v\,\big(c_{\text{visit}} + 2\,d_o\,c_{\text{km}}\big)$$

with contribution margin $m$, $v$ visits a month, and $d_o$ the detour from the nearest served outlet. Add the top $N$ by $\hat\pi_o$, subject to salesman capacity. Aggregate $\hat\pi_o > 0$ by town for the town-level view.

**Beat planning (unit: salesman × week).** Partition the salesman's outlets into $D$ day-beats of roughly equal size and order each beat into a closed route from the distributor. This is a **capacitated vehicle routing problem** (VRP): NP-hard, solved in practice by heuristics. A 2-opt move removes edges $(a, b)$ and $(c, d)$ and reconnects $(a, c)$ and $(b, d)$ by reversing the stretch between them. It is taken when

$$\Delta = d(a, c) + d(b, d) - d(a, b) - d(c, d) < 0 .$$

**Traps in the label and the data.**
- **Ordered ≠ demanded.** An outlet that never ordered a SKU may never have been offered it (the salesman did not carry it, or the distributor was out of stock). Zero orders are a mix of "does not want" and "never had the chance". This is the stock-out trap again.
- **Popularity is driven by distribution.** SKUs look popular because the sales team pushed them. Recommending top sellers reinforces the past push.
- **Hit rate is not uplift.** A recommendation that would have been ordered anyway scores a hit but adds nothing. Only an in-market test measures incremental lines.
- **Served outlets are not a random sample.** Old beats favoured big shops close to the distributor (the demo builds this in). A potential model trained on served outlets must use features that explain why they were served, or it extrapolates badly.
- **Outlet identity is messy.** The same shop appears under different names in two distributors' DMS, or a shop closes and a new one opens at the same address. Outlet master data (geo-tag, phone, GST number) has to be cleaned first.
- **Secondary sales are what the distributor billed**, not what the shop sold. A shop may stock up before a scheme ends.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `outlet_master` | outlet_id, distributor_id, beat_id, salesman_id, outlet type / channel, geo lat-long, town, pincode, onboarding date, credit limit |
| `secondary_sales` (DMS) | invoice_id, outlet_id, sku_id, date, qty, value, scheme applied |
| `sfa_visits` | salesman_id, outlet_id, visit date-time, geo-tag, productive (order or no order), reason for no order |
| `eb2b_orders` | outlet_id, sku_id, ts, qty, recommendation shown (yes / which slot), clicked, ordered |
| `outlet_census` | all outlets in a town (served or not): type, size, location, footfall proxy, categories sold; from a census agency or field survey |
| `geo_and_town` | town class, population, rural / urban, pincode affluence index, road network distances |
| `distributor_stock` | distributor_id, sku_id, date, on-hand (to know which SKUs were actually available) |
| `sku_master` | sku_id, brand, category, pack size, price point (₹5, ₹10, ₹99), launch date, must-sell flag |

### Feature families
| Family | Examples | Used for |
|---|---|---|
| Outlet scale | monthly purchase value, bills per month, drop size, active SKU lines | segmentation, potential |
| Outlet mix | category shares (personal care, home care, foods), sachet share, premium share | segmentation, recommendations |
| Location | distance to town, town class, rural / urban, main road, pincode affluence | segmentation, whitespace, beats |
| Purchase history | outlet × SKU order counts and recency, months since first order | collaborative filtering |
| Availability | distributor stock-out days per SKU, salesman carried the SKU | masking "never offered" from "not wanted" |
| Census | shop size, type, footfall proxy, competitor brands visible | whitespace potential for unserved outlets |
| Cost | travel time from the nearest served outlet, visit frequency needed, credit risk | net value of adding an outlet |

---

## 4. Models

### 4.1 Baseline
- **Segmentation:** A / B / C tiers by sales value (top third, middle, bottom). Easy to explain, but it mixes a high-value chemist with a high-value grocer, and a small paan shop with a small rural kirana, although they need different assortments.
- **Recommendations:** the national (or regional) **top sellers list for everyone**, minus what the outlet already buys. It is also the default must-sell list in many sales teams.
- **Whitespace:** "add the nearest unserved shops" (salesman's choice, lowest effort) or "add the biggest shops".
- **Beats:** legacy beats that grew one outlet at a time, so a beat can criss-cross the town.

### 4.2 Current industry approach

#### 4.2.1 Outlet segmentation with k-means
Standardise each feature (z-scores) so that rupees and percentages are comparable, and log-transform skewed ones (value, distance). Run k-means++ with several restarts. Check the elbow and the silhouette for $k$ from 2 to about 10. Profile the clusters in original units (₹ value, lines, sachet share) and name them ("rural sachet kirana", "urban chemist"). Then **review them with the sales team**: a segment is only useful if it gets a different action (visit frequency, assortment, scheme, display contract).

```
standardise features (log value, log km, shares as is)
for k in 2..10:
    run k-means++ with 10 restarts; keep the lowest inertia
    record inertia and silhouette (on a sample)
pick k from the elbow + silhouette + business review
profile clusters in original units; name them; assign actions
```

In practice the segmentation is often two-level: a fixed **channel** (grocery, chemist, cosmetics, paan, wholesale; recorded at onboarding) and a data-driven **value / behaviour** segment inside it. Gaussian mixtures give soft memberships. Hierarchical clustering helps when the number of segments is not known.

#### 4.2.2 Must-sell lists and next-best SKU by collaborative filtering
Two layers, as in most retailer apps:

1. **Must-sell list per segment.** The top lines within each outlet segment (from 4.2.1), plus lines the brand wants pushed (new launches, high-margin SKUs). It is set by the category and sales teams, and is a compliance KPI.
2. **Personalised next-best SKUs.** For each outlet, rank the SKUs it does not order yet by collaborative filtering:
   - **Similar-outlet CF (user-kNN).** Find the 50 outlets whose order history looks most like this one (cosine on $\log(1 + \text{count})$). Recommend what they order and this outlet does not. It captures local taste that the segment misses: regional food preferences, community, which competitor is strong in the street.
   - **Item-item CF.** SKUs ordered by the same outlets are similar. Score a new SKU by its similarity to what the outlet already orders. It is cheap to serve (one SKU × SKU matrix) and stable, which is why it is the workhorse in retail.
   - **Matrix factorisation / implicit ALS** (Hu, Koren and Volinsky, 2008) and GBDT rankers on outlet, SKU and CF features are the next step at scale (see [../../ml-coding/14_matrix_factorization/](../../ml-coding/14_matrix_factorization/)).

```
R = log(1 + months ordered)      # outlets x SKUs, history window only
user-kNN: S = cosine(R rows); keep top 50 per outlet; score = S @ (R > 0) / row sum
item-item: T = cosine(R columns); score = R @ T
mask SKUs the outlet already orders (and SKUs not stocked by its distributor)
recommend top 5; blend with the segment must-sell list and business rules
```

**Business rules on top:** only SKUs the distributor has in stock, price points the outlet type can sell (no ₹500 packs in a paan shop), new-launch slots, and no more than 2 lines from the same brand.

#### 4.2.3 Distribution whitespace
1. **Outlet universe.** Start from a census of all outlets in each town (served and unserved), from a field survey, a census agency, or the geo-tagged outlets an eB2B platform sees.
2. **Potential model.** Regress log monthly purchases of served outlets on census features (size, type, location, affluence, town class). Use a GBDT if you have many outlets and features. Predict potential for unserved outlets.
3. **Net value.** Subtract cost to serve (visits × (time cost + detour distance × ₹/km), plus distributor margin and credit risk).
4. **Choose.** Rank by net value, respect salesman capacity per beat, and roll up to towns. A town with low numeric distribution but tiny shops can have less whitespace than a well-served town with many valuable unserved shops.
5. **Channel choice for the remote tail.** Villages that fail the direct-coverage test may still be served through a wholesaler, a rural sub-stockist, a van route on a weekly market day (haat), or an eB2B app with consolidated delivery.

#### 4.2.4 Beat planning
1. **Cluster into beats with a size constraint.** The **sweep algorithm** (Gillett and Miller, 1974) sorts outlets by angle around the distributor and cuts them into equal-sized beats. Plain k-means gives compact beats but unequal sizes. Capacitated clustering or a VRP solver balances both.
2. **Order each beat.** Nearest neighbour gives a first route, and **2-opt** removes crossings until no swap shortens it.
3. **Visit frequency.** Big outlets may need two visits a week, small ones one visit every two weeks. Frequency becomes a constraint per outlet.
4. **Solver.** At scale, use an open-source VRP solver (Google OR-Tools, or the LKH heuristic) with time windows (shops open late, some close for lunch), road travel times and frequency.

#### Why this stack won
Each piece is cheap, transparent and easy to explain to an area sales manager. k-means segments read as outlet types. Neighbourhood CF gives reasons for each recommendation ("shops like yours order this"). The whitespace model ties directly to rupees. Sweep + 2-opt routes are close to optimal for beats of 30–40 outlets, and far better than legacy beats. And the order and visit data from SFA and eB2B apps now exist at outlet × SKU level, which is what all of these methods need.

### 4.3 Where it's heading (2025–2026)
- **eB2B apps as the recommendation surface.** Retailer apps show personalised baskets, "frequently ordered together" and scheme nudges directly to the shop owner. Every impression and order is logged, so recommendations can be A/B tested and trained on clicks and orders, not just on history.
- **Sequence and graph models.** Transformer models over an outlet's order sequence, and graph neural networks over outlet–SKU–distributor graphs, for larger catalogues. Neighbourhood CF stays as the strong baseline.
- **Uplift-based recommendations.** Rank by the expected *incremental* lines from showing a SKU, not the probability of ordering it, using randomised recommendation slots for training.
- **Geo-spatial data.** Satellite and map data, footfall from mobile data, and outlet images (shelf photos from the salesman app, read by computer vision) to estimate the potential of unserved outlets and to measure shelf share.
- **Dynamic beats.** Beats re-planned every week from predicted order likelihood. The salesman skips outlets likely to order through the app and spends the time on outlets that need a visit.
- **LLM assistants for salesmen.** Voice assistants in regional languages that explain "why this SKU" and the current schemes. The ranking itself stays a numeric model.

---

## 5. Worked example

Run `python3 rtm_assortment.py`. The data:
- **Part 1:** 3,000 outlets drawn from 5 true outlet types with known feature means (urban grocery, paan / convenience, rural kirana, chemist / cosmetics, wholesaler). Seven features: log monthly purchase value, active SKU lines, sachet share, personal-care share, foods share, orders per month, log km to the nearest town.
- **Part 2:** the same outlets order 60 SKUs (3 categories × sachet / small / large packs). The monthly order probability is $\sigma(a_o + b_s + \text{taste}_{\text{segment}, \text{category}, \text{pack}} + 1.2\,u_o^\top v_s)$. The last term is local taste that the segment does not capture. 6 months of history, 3 months to score.
- **Part 3:** 4,000 outlets in 12 towns. True potential is log-linear in shop size, type, main road, affluence and town class, with noise. Old beats served big shops close to the distributor more often.
- **Part 4:** 210 outlets for one salesman (a town and 4 villages), 6 beats of 35.

All rupee values are illustrative. Actual output:

```
Part 1: outlet segmentation, 3000 outlets, 5 true outlet types urban grocery 31%, paan/convenience 25%, rural kirana 29%, chemist/cosmetics 9%, wholesaler 6%
     k   inertia  silhouette  ARI vs truth
     2     14400       0.321         0.496
     3     10158       0.383         0.749
     4      6420       0.459         0.901
     5      5585       0.432         0.985
     6      5370       0.327         0.865
     7      5133       0.262         0.722
     8      4945       0.182         0.620
  k=4 clusters (true types with >50% of their outlets in it): rural kirana | urban grocery + wholesaler | paan/convenience | chemist/cosmetics
  baseline A/B/C value tiers: ARI 0.367   |   k-means k=5: ARI 0.985
  k=5 cluster profiles (means; value = monthly purchase, Rs thousand):
           share  n_lines  sachet_share  pc_share  food_share  orders_pm  log_km_town  value_Rs_k majority true type
  cluster                                                                                                           
  0         0.30    31.93          0.25      0.30        0.45       5.54         0.90       29.20      urban grocery
  1         0.25    11.78          0.65      0.35        0.35       8.00         0.79        6.11   paan/convenience
  2         0.29    16.07          0.55      0.30        0.45       2.82         2.71        9.97       rural kirana
  3         0.07    25.55          0.35      0.30        0.40       2.45         1.50      100.23         wholesaler
  4         0.09    22.37          0.25      0.71        0.10       4.19         1.22       18.44  chemist/cosmetics

Part 2: next-best-SKU, 3000 outlets x 60 SKUs; fit on 6 months, score on the next 3
  lines ordered per outlet in history: mean 21.5; outlets that add >= 1 new line in the next 3 months: 98% (mean 4.4 new lines)
  method                          hit@5  precision@5  recall@5
  top sellers for everyone        0.647        0.189     0.223
  segment must-sell list          0.675        0.208     0.243
  similar-outlet CF (kNN 50)      0.866        0.337     0.415
  item-item CF                    0.819        0.303     0.366
  oracle (true propensity)        0.896        0.376     0.465
  hit@5 by true outlet type:
    type                   top sellers  segment list    outlet kNN     item-item
    urban grocery                0.733         0.766         0.929         0.902
    paan/convenience             0.605         0.630         0.819         0.746
    rural kirana                 0.661         0.640         0.852         0.821
    chemist/cosmetics            0.432         0.564         0.805         0.665
    wholesaler                   0.632         0.716         0.889         0.900

Part 3: whitespace, 4000 outlets in 12 towns, served 57% (numeric distribution); served outlets buy Rs 196.9 lakh/month
  served shops are bigger: median size 160 vs 117 sq ft unserved; potential model R^2 on unserved (log scale): 0.80
  net value of a new outlet = 22% contribution x monthly potential - 4 visits x (Rs 150 + 2 x detour km x Rs 12)
  add 300 outlets; true outcomes (Rs per month):
  plan                                 potential, lakh  cost, lakh  net, lakh  loss-making adds
  nearest unserved (min detour)                  22.20        1.83       3.05               19%
  biggest shops first                            33.09        1.95       5.33                5%
  model: pred. contribution - cost               41.55        1.92       7.22                0%
  oracle (true net value)                        45.07        1.93       7.98                0%
  town view, modelled net whitespace (Rs thousand / month, profitable unserved outlets only):
        outlets  numeric_dist      town_cls  whitespace_net_k
  town                                                       
  T07       346          0.67  class-1 town            201.25
  T05       307          0.65  class-1 town            161.24
  T01       330          0.49    small town            140.22
  T11       335          0.54    small town            130.20
  T04       326          0.52    small town            122.12
  T03       360          0.59    small town            115.00

Part 4: beat planning, 210 outlets for one salesman (town + 4 villages), 6 beats Mon-Sat, target 35 outlets/day
  plan                            km/week  max km/day  outlets/day min-max
  legacy beats + NN route             387        70.1                35-35
  legacy beats + NN + 2-opt           333        58.1                35-35
  k-means beats + NN + 2-opt          145        27.9                25-44
  sweep beats + NN + 2-opt            144        33.4                35-35
  sweep + 2-opt cuts travel by 63% vs legacy beats; at ~25 km/h that frees 9.8 salesman-hours a week

Total runtime 5.6 s
```

### How to read it
- **Segmentation.** A/B/C value tiers agree poorly with the true outlet types (ARI 0.37), because value alone mixes a chemist with a grocer of the same size. k-means on behaviour features recovers the 5 types almost exactly (ARI 0.985), and the cluster profiles read like the types: the paan cluster orders 8 times a month with 65% sachets, the chemist cluster has 71% personal care, the wholesaler cluster buys about ₹1 lakh a month in few orders.
- **Choosing k is a judgement call.** The elbow flattens after k = 5 (the inertia drop goes from 835 to 215), but the silhouette slightly prefers k = 4, which merges the 6% wholesalers into urban grocery. Silhouette favours a few well-separated groups and is blind to a small group that matters a lot. Wholesalers need different terms, so the business answer is 5. In real data there is no ARI column. You have only the elbow, the silhouette and the sales team.
- **Recommendations.** "Top sellers for everyone" hits a newly ordered line for 65% of outlets. The segment must-sell list adds only 3 points, because it still ignores local taste. Similar-outlet CF reaches 0.866 hit@5 and 0.337 precision, close to the oracle that knows the true propensities (0.896, 0.376). That is **1.8× the new-line orders per recommendation** of the baseline (33.7 vs 18.9 per 100 recommendations). Item-item CF is a little behind user-kNN here, because the hidden local-taste factor is easier to spot from whole-outlet similarity.
- **The gain is largest where the outlet is least like the average.** For chemists, top sellers hits 43% (the national list is full of foods and home-care packs a chemist never stocks), and user-kNN hits 81%.
- **Whitespace.** Adding the nearest 300 unserved outlets is cheap but picks small shops: ₹3.05 lakh a month net, and 19% of them lose money. "Biggest first" does better (₹5.33 lakh). The potential model, net of cost to serve, earns ₹7.22 lakh, about 90% of the oracle, with no loss-making adds. Its R² on unserved outlets (0.80) is high because selection into "served" depended only on observed features (size, distance, main road). With unobserved selection (the salesman knew which shops sell well) it would be lower.
- **Town view.** The two class-1 towns already have the highest numeric distribution (65–67%) and still hold the most whitespace, because their unserved shops are worth more. "Go where distribution is lowest" is not the same as "go where the money is".
- **Beats.** Legacy beats that scatter each day across the territory cost 387 km a week. 2-opt alone saves 14% but cannot fix bad beats. Sweep beats + 2-opt cut travel by 63% to 144 km with exactly 35 outlets a day. Plain k-means beats are just as short, but the days range from 25 to 44 outlets, which no salesman can keep. The balance constraint matters as much as the distance.

---

## 6. Evaluation

### 6.1 Offline
| Problem | Check | How |
|---|---|---|
| Segmentation | stability | rerun on another month or a bootstrap sample; ARI between the two runs should be high |
| Segmentation | separation and usefulness | silhouette, cluster profiles in business units, and whether segments differ on the outcome you will act on (response to a scheme, growth) |
| Recommendations | hit rate@K, precision@K, recall@K, NDCG | time split: fit on months 1–6, score first-time orders in months 7–9; never a random split of order lines |
| Recommendations | coverage and novelty | share of the catalogue ever recommended; share of recommendations that are not top-20 sellers |
| Recommendations | availability-aware scoring | exclude SKUs the distributor did not stock in the test window, or they count as misses that no model could hit |
| Whitespace | potential model accuracy | back-test on outlets added last year: predicted vs realised sales after 6 months |
| Beats | km, time, balance | km per week, longest day, outlets per day spread, share of visits within shop opening hours |

### 6.2 In market
- **Recommendation tests.** Randomise at the outlet level (or at the salesman level, because a salesman who sees recommendations changes his behaviour for all his outlets). Compare lines per call, unique SKUs billed and secondary value per outlet over 8–12 weeks. In an eB2B app, randomise the recommendation slot. Clustered tests need more units than you think: see [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).
- **Whitespace pilots.** Add outlets in a random half of the candidate towns or beats, and compare against the other half. Track sales after the first-order spike (the opening scheme), churn after 3 months, and the real cost to serve.
- **Beat changes.** Pilot with a few distributors. Measure km and time from the SFA geo-tags, productive calls, and secondary sales. Watch for outlets lost because their visit day moved.

### 6.3 Why offline and online disagree
- **Hit rate rewards the obvious.** Offline, recommending what the outlet was about to order anyway scores well. In market it adds no lines. An uplift test is the only true measure.
- **Feedback loops.** Recommendations change what outlets order, and the next model is trained on that. Popular SKUs get more popular. Keep a small random exploration slot.
- **The salesman is a filter.** On SFA, recommendations reach the shop only through the salesman, who skips SKUs he finds hard to sell or that carry no scheme. On eB2B apps they reach the retailer directly.
- **Supply.** A recommended SKU that the distributor does not have is a lost order and a lost bit of trust in the app.
- **Seasonality.** A model trained before the monsoon or before Diwali recommends the wrong mix after it.

---

## 7. Production notes
- **Cadence.** Segments are refreshed quarterly (they drive contracts and visit frequency, so they must be stable). Recommendations are refreshed weekly, or daily on eB2B apps. Whitespace runs once or twice a year with the annual distribution plan. Beats are re-planned when outlets are added or removed, not every week.
- **Serving.** Recommendations are precomputed per outlet and pushed to the salesman app before the beat starts, because rural connectivity is patchy. eB2B apps serve them online with business-rule filters (stock at the distributor, active schemes).
- **Outlet master data.** De-duplicate outlets across distributors, keep geo-tags accurate, and give each outlet one stable ID. Most RTM analytics problems start as master-data problems.
- **Explainability.** Each recommendation carries a reason ("shops like yours order this", "new launch", "scheme this month"). Salesmen ignore lists they don't trust.
- **Cold start.** A new outlet gets its segment's must-sell list until it has 2–3 months of orders. A new SKU enters through business-rule slots (launch push) until it has orders to learn from.
- **Monitoring.** Lines per call, must-sell compliance by segment, recommendation acceptance rate, km per salesman per week from geo-tags, new-outlet churn.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Segmenting on value alone | different outlet types end up in one tier and get one action | behaviour and mix features, standardised and log-transformed |
| Unscaled features in k-means | the feature with the largest units (₹) decides the clusters | z-scores, log for skewed features |
| Picking k by silhouette alone | small but important groups (wholesalers) get merged | elbow + silhouette + business review |
| Treating "never ordered" as "does not want" | SKUs never offered look unwanted | mask by availability and salesman coverage; explore |
| Random train/test split of order lines | leaks the future; inflates hit rate | time split, score first-time orders only |
| Calling hit rate "incremental sales" | counts lines the outlet would have ordered anyway | outlet- or salesman-randomised tests |
| Recommending SKUs the distributor lacks | lost orders, lost trust in the app | filter by distributor stock |
| Whitespace from served outlets only, ignoring why they were served | potential extrapolates badly to unserved outlets | census features that explain selection; back-test on recent additions |
| Ignoring cost to serve | far, tiny outlets add volume but lose money | net value = contribution − cost to serve |
| "Lowest numeric distribution first" | small-shop towns get priority over valuable ones | rank by net rupee whitespace |
| Beats without a size constraint | some days are impossible, outlets get skipped | sweep or capacitated clustering, visit-time balance |
| Re-planning beats too often | outlets lose their fixed visit day and churn | stable beats; change in planned waves |

---

## 9. Interview questions

**1. How would you segment 5 lakh kirana outlets?**
Start from the action: what will differ by segment (visit frequency, assortment, schemes)? Build features on scale, category and pack mix, order frequency and location. Standardise and log-transform skewed ones. Run k-means++ with restarts for a range of k, use the elbow and silhouette, profile clusters in rupee terms, and review with sales. Often a fixed channel (grocery, chemist, paan) is combined with a data-driven value segment inside it.

**2. Why not just A/B/C by sales value?**
It ranks outlets but does not describe them. A ₹30,000-a-month chemist and a ₹30,000-a-month grocer need different SKUs. In the demo A/B/C has an ARI of 0.37 against the true outlet types, and k-means on behaviour has 0.985.

**3. How do you choose k?**
Elbow in within-cluster sum of squares, silhouette, stability across samples, and above all whether each segment gets a distinct action. Silhouette can merge a small, important group. In the demo it prefers 4 and merges wholesalers into urban grocery.

**4. Design a "must-sell / next-best SKU" list for a kirana app.**
Two layers. A segment must-sell list set by category teams (core lines plus launches). And a personalised ranking of lines the outlet does not order yet, by similar-outlet CF or item-item CF on $\log(1 + \text{count})$, later matrix factorisation or a GBDT ranker. Filter by distributor stock and price point, cap per brand, add a reason, and A/B test on lines per call.

**5. User-kNN vs item-item CF: when would you use which?**
Item-item is cheaper to serve (one SKU × SKU matrix, a few hundred SKUs), stable over time, and easy to explain ("goes with what you order"). User-kNN captures local taste across the whole basket and did better in the demo, but needs an outlet × outlet search, which you do with approximate nearest neighbours at scale. Many teams blend both with a ranker.

**6. How do you evaluate the recommendations offline?**
Time split. Fit on history and score only first-time orders of a SKU in the next window. Report hit rate@K, precision@K, recall@K and coverage. Exclude SKUs the distributor did not stock. Then say clearly that this is not uplift.

**7. Your recommendations have a great hit rate but lines per call did not move. Why?**
They recommended lines the outlet was going to order anyway. Or the salesman did not show them, or the distributor did not have stock. Fix: train and rank on incremental effect using randomised recommendation slots, check acceptance by salesman, and filter by stock.

**8. How do you find distribution whitespace?**
Get an outlet universe (census), fit a potential model on served outlets with features that also exist for unserved ones, predict potential, subtract cost to serve, rank, and roll up to towns. Validate on outlets added last year. Use cheaper channels (wholesaler, eB2B, van sales) for outlets that fail the direct-coverage test.

**9. Numeric distribution is 40% in town A and 70% in town B. Where do you expand?**
Not necessarily in A. Compute the net rupee value of the unserved outlets in each. B's remaining outlets may be larger and closer to existing beats. In the demo the two best-covered class-1 towns hold the most whitespace.

**10. How would you plan beats for a salesman with 210 outlets?**
Six balanced day-beats, then a route for each. Sweep by angle around the distributor (or capacitated clustering) to get compact, equal-sized beats, nearest neighbour for an initial route, then 2-opt. Add visit frequency, time windows and road distances with a VRP solver like OR-Tools at scale. In the demo this cuts weekly km by 63% against legacy beats.

**11. Why not just use k-means to make beats?**
k-means minimises distance but ignores capacity. The demo's k-means beats are as short as sweep beats but range from 25 to 44 outlets a day. You need a size constraint.

**12. How do eB2B ordering apps change route-to-market?**
Retailers order directly, so outlet × SKU orders, impressions and clicks are logged, recommendations reach the shop owner without the salesman filter, and in-app A/B tests are possible. Salesman visits can shift to relationship, display and collection work, and beats can be re-planned around outlets that order through the app.

---

## 10. References
- Lloyd, S. "Least squares quantization in PCM." *IEEE Transactions on Information Theory*, 1982 (k-means).
- Arthur, D. and Vassilvitskii, S. "k-means++: The Advantages of Careful Seeding." SODA 2007.
- Rousseeuw, P. J. "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis." *Journal of Computational and Applied Mathematics*, 1987.
- Hubert, L. and Arabie, P. "Comparing partitions." *Journal of Classification*, 1985 (adjusted Rand index).
- Sarwar, B., Karypis, G., Konstan, J. and Riedl, J. "Item-based collaborative filtering recommendation algorithms." WWW 2001.
- Linden, G., Smith, B. and York, J. "Amazon.com recommendations: item-to-item collaborative filtering." *IEEE Internet Computing*, 2003.
- Hu, Y., Koren, Y. and Volinsky, C. "Collaborative Filtering for Implicit Feedback Datasets." ICDM 2008.
- Koren, Y., Bell, R. and Volinsky, C. "Matrix Factorization Techniques for Recommender Systems." *IEEE Computer*, 2009.
- Gillett, B. E. and Miller, L. R. "A Heuristic Algorithm for the Vehicle-Dispatch Problem." *Operations Research*, 1974 (the sweep algorithm).
- Croes, G. A. "A Method for Solving Traveling-Salesman Problems." *Operations Research*, 1958 (2-opt).
- Clarke, G. and Wright, J. W. "Scheduling of Vehicles from a Central Depot to a Number of Delivery Points." *Operations Research*, 1964 (savings algorithm).
- Toth, P. and Vigo, D. (eds.) *Vehicle Routing: Problems, Methods, and Applications.* SIAM, 2nd ed., 2014.
- Helsgaun, K. "An effective implementation of the Lin–Kernighan traveling salesman heuristic." *European Journal of Operational Research*, 2000 (LKH).
- Google OR-Tools (routing library): https://developers.google.com/optimization/routing
- Ailawadi, K. L. and Farris, P. W. "Managing Multi- and Omni-Channel Distribution: Metrics and Research Directions." *Journal of Retailing*, 2017 (numeric and weighted distribution metrics).
