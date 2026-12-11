# 01 · FMCG Data Analysis and KPIs

Every FMCG company runs a monthly business review where one question comes up: **"why did sales move?"** The answer is almost never in the headline growth number. Primary sales can rise because distributors were loaded with stock. Value can rise while fewer tonnes reach consumers. A brand can grow and still lose market share. This tutorial covers the analysis toolkit that sales, finance and analytics teams use today: **reconciling primary, secondary and tertiary sales through distributor stock, KPI trees with an exact log decomposition, price–volume–mix bridges that separate list-price increases from grammage cuts, numeric vs weighted distribution and market share from a retail audit (with sampling error), ABC / Pareto analysis of SKUs, outlet cohort retention, and a structured root-cause drill-down.** These now run on outlet-level distributor (DMS) and eB2B data, with automated driver analysis and machine-written first drafts of the commentary. "Topline growth %" appears only as the baseline.

Related notes: the series index and the case-round framework are in [../README.md](../README.md). Forecasting the demand these KPIs describe is in [../02_demand_forecasting/](../02_demand_forecasting/). The causal side of the price and pack changes seen here (elasticity, grammage vs price) is in [../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/), and whether a trade scheme's volume was incremental is in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/). Media effects are in [../05_marketing_mix_modeling/](../05_marketing_mix_modeling/), and what each outlet should stock in [../06_route_to_market_and_assortment/](../06_route_to_market_and_assortment/). Cohort and retention analysis for online customers is in [../../ecommerce-ml/10_customer_analytics/](../../ecommerce-ml/10_customer_analytics/), and the bootstrap and z-test behind "is this change real?" in [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [fmcg_data_analysis.py](fmcg_data_analysis.py): a synthetic company with two brands (GlowWash shampoo, GlowSoap soap; 42 SKUs) selling through distributors to 10,000 outlets over 24 months, about 1.5 million invoice lines. The simulation injects known causes: a list-price increase, a grammage cut on ₹2 and ₹10 packs, urban trade-up, a distributor change in East-zone rural, quarter-end pipeline loading, a high-churn Diwali-scheme outlet cohort and faster-growing competitors. The script answers "Q3 FY26 primary is up 11%, are we winning?" with seven decompositions (sales flow, PVM with grammage split, KPI tree, retail-audit share and distribution, ABC, cohorts, root cause) and checks each against the injected truth. NumPy and pandas, about 5 s.

---

## 1. The business problem

### Where it shows up
- **Monthly and quarterly business reviews (MBR / QBR).** The sales head, the brand team and finance look at the same numbers and need one agreed story: what moved, where, and why.
- **Quarterly results.** Listed Indian FMCG companies report volume growth (often as **underlying volume growth, UVG**) next to value growth, because investors know value growth alone can hide price increases.
- **Target setting and incentives.** Distributor and salesman targets are set on primary or secondary sales. The KPI tree (outlets, lines, value per line) is what a salesman can actually act on.
- **Early warning.** A drop in billed outlets in one district, or a SKU losing numeric distribution, shows up in secondary data weeks before it shows up in the retail audit.
- **Portfolio decisions.** ABC analysis drives which SKUs to cut or consolidate, and which "must-sell" SKUs every outlet should carry.

### Why it matters in India
- **The company does not see the consumer.** Most volume goes company → distributor → kirana → shopper. Primary (company invoices to distributors) is known daily. Secondary (distributor invoices to outlets, from the DMS) is known with a lag of days. Consumer offtake comes from a retail audit, monthly or bi-monthly, on a sample of shops.
- **Quarter-end loading.** Sales teams under target push stock into distributors in March, June, September and December. Primary jumps, the distributor's days of stock rise, and the next quarter starts slow.
- **Price points are fixed.** A ₹2 shampoo sachet or a ₹10 soap must stay at ₹2 and ₹10. When palm oil or packaging costs rise, the company cuts grams instead of raising the price. Value per pack stays the same, but tonnes fall. Growth "in packs" and growth "in tonnes" then disagree.
- **Millions of small outlets.** Distribution (how many shops stock you) is a growth lever on its own. Losing a rural distributor can take thousands of shops offline for months.
- **Festival timing moves.** Diwali fell on 31 Oct–1 Nov in 2024 and on 20 Oct in 2025. Month-on-month YoY comparisons around it are meaningless. Compare quarters or festival-aligned windows.
- **Rural vs urban, general vs modern trade.** Rural general trade buys sachets and small packs. Urban modern trade (supermarkets) buys large packs and grows faster, so channel shifts show up as mix.

### The money metric
| Metric | What it tells you | Trap |
|---|---|---|
| Primary sales (₹, tonnes) | what the company billed; drives revenue recognition | includes distributor stock building |
| Secondary sales (₹, tonnes) | what reached outlets | includes retailer stock building; only covers outlets in the DMS |
| Consumer offtake / retail audit sales | what shoppers bought | sampled, late, covers only audited channels |
| Underlying volume growth (tonnes or standard units) | real demand change | grammage cuts lower it without any shopper buying less often |
| Market share (value and volume) | are we winning against competitors? | the audit has sampling error |
| Numeric and weighted distribution | how many shops, and how much of the category, we reach | numeric alone over-weights tiny shops |
| Distributor days of stock | pipeline health | a high number means future primary will be weak |
| Gross margin, trade spend % of sales | profitability of the growth | price-led growth with falling volume is fragile |

All business numbers in this tutorial are illustrative.

---

## 2. Problem formulation

**The task is descriptive and diagnostic, not predictive.** You take a change in a total, $V_1 - V_0$, and split it into named, additive pieces that someone can act on. Every good decomposition has three properties:
1. **Exact.** The pieces add up to the total, with no "other" bucket hiding most of it.
2. **Actionable.** Each piece maps to a lever and an owner (price → RGM team, outlets billed → sales, distribution → RTM, share → brand).
3. **Comparable.** The same definitions every month, the same fiscal calendar, the same SKU and outlet master.

**The sales flow.** For a distributor (or the whole pipeline) in month $t$:

$$\text{Primary}_t = \text{Secondary}_t + (\text{Stock}_t - \text{Stock}_{t-1}), \qquad \text{days of cover}_t = \frac{\text{Stock}_t}{\text{Secondary}_{t+1}/30}$$

The same identity holds one level down, between secondary and consumer offtake, with retailer stock. If primary grows faster than secondary over a quarter, the difference sits in the distributor's warehouse.

**The KPI tree.** Secondary value per month factors as

$$V = O \times B \times L \times v$$

with $O$ outlets billed, $B$ bills per outlet, $L$ lines (SKUs) per bill and $v$ rupees per line. In logs the change is additive: $\Delta \ln V = \Delta\ln O + \Delta\ln B + \Delta\ln L + \Delta\ln v$. To express each driver in growth points, scale by the actual growth $g = V_1/V_0 - 1$:

$$\text{contribution}_k = \frac{\Delta \ln x_k}{\Delta \ln V}\, g$$

The contributions add exactly to $g$, and the result does not depend on the order of the factors (unlike sequential "first change outlets, then lines" substitution).

**Price–volume–mix (PVM).** With SKUs $i$, volume $q_i$ (tonnes), price per tonne $p_i$, total volume $Q = \sum_i q_i$, shares $s_i = q_i / Q$ and average price $\bar p_0 = V_0 / Q_0$:

$$\underbrace{(Q_1 - Q_0)\,\bar p_0}_{\text{volume}} \;+\; \underbrace{Q_1\Big(\sum_i s_{1i}\,p_{0i} - \bar p_0\Big)}_{\text{mix}} \;+\; \underbrace{\sum_i q_{1i}\,(p_{1i} - p_{0i})}_{\text{price}} \;=\; V_1 - V_0$$

Volume is "same mix, same prices, more tonnes". Mix is "the tonnes moved to SKUs that are more expensive per tonne". Price is "the same SKUs cost more per tonne".

<details>
<summary><b>Worked example: PVM step by step</b> (click to expand)</summary>

The formula walks from last year's value to this year's in three steps, changing **one thing at a time**. Each step's change in ₹ is one term. Two SKUs, in kg to keep the numbers small:

| SKU | LY kg | LY ₹/kg | LY value | TY kg | TY ₹/kg | TY value |
|---|---|---|---|---|---|---|
| A: GlowSoap (regular) | 80 | 400 | 32,000 | 75 | 420 | 31,500 |
| B: GlowSoap Premium | 20 | 600 | 12,000 | 35 | 630 | 22,050 |
| **Total** | $Q_0 = 100$ | | $V_0 = 44{,}000$ | $Q_1 = 110$ | | $V_1 = 53{,}550$ |

Value rose ₹9,550 (+21.7%). Three things changed at once: more kg in total (100 → 110), a shift toward Premium (its share went from 20% to 32%), and +5% on both prices. Last year's average price is $\bar p_0 = 44{,}000 / 100 = ₹440$ per kg.

```
 ₹44,000  ──volume──►  ₹48,400  ──mix──►  ₹51,000  ──price──►  ₹53,550
 last year            TY kg, LY mix,     TY kg, TY mix,     this year
 (actual)             LY prices          LY prices          (actual)
           +4,400                +2,600              +2,550
```

1. **Volume, $(Q_1 - Q_0)\,\bar p_0$.** *If we had only sold more kg, with last year's mix and prices?* We sold 10 extra kg, and an average kg was worth ₹440, so 10 × 440 = **+₹4,400**.
2. **Mix, $Q_1\big(\sum_i s_{1i}\,p_{0i} - \bar p_0\big)$.** *Same 110 kg, same old prices, but more of it was Premium?*
   - The inner sum is this year's shares at last year's prices: 68.2% × 400 + 31.8% × 600 = ₹463.64 per kg, which is ₹23.64 above $\bar p_0$.
   - Multiply by $Q_1$: 110 × 23.64 = **+₹2,600**.
   - Equivalently, the TY kg at LY prices are worth 75×400 + 35×600 = ₹51,000, while 110 kg at the LY mix would be worth 110 × 440 = ₹48,400.
3. **Price, $\sum_i q_{1i}\,(p_{1i} - p_{0i})$.** *For the soap actually sold this year, how much more per kg?* For A, 75 × 20 = 1,500. For B, 35 × 30 = 1,050. Total **+₹2,550**. Each SKU is compared with itself, so shifts between SKUs can't leak into price.

| Cause | ₹ | % of LY |
|---|---|---|
| Volume (more kg) | +4,400 | +10.0% |
| Mix (shift to Premium) | +2,600 | +5.9% |
| Price (both pricier) | +2,550 | +5.8% |
| **Total** | **+9,550** | **+21.7%** |

The pieces add up exactly to $V_1 - V_0$, and each points to a different decision:
- **Volume** means more soap reached homes, which is healthy.
- **Mix** means shoppers traded up. That's good for margin, but check that regular-soap buyers aren't leaving.
- **Price** is the fragile kind: with falling volume it hides lost shoppers behind a rising ₹ number.

Think of a café whose revenue went up. The three questions are whether more cups sold (volume), whether more people picked the large instead of the small (mix), or whether the menu prices went up (price).

Measuring volume in kg or tonnes, not packs, matters here. If a 100g bar and a 50g bar each count as "1 pack", a shift from big to small bars looks like flat volume even though less soap was sold. The script's Part 2 shows that gap: the bridge in packs vs the bridge in tonnes.

</details>

**Grammage vs list price.** Price per tonne is pack price over pack size, $p_i = P_i / w_i$, so $\Delta \ln p_i = \Delta \ln P_i - \Delta \ln w_i$. Splitting each SKU's price effect in proportion to these two log terms separates "we raised the list price" from "we cut the grams". This is the pack-size part of the bridge.

**Unit of analysis.** Pick the grain where the definitions are clean. PVM at SKU grain (prices are set per SKU). KPI tree at outlet × month (that is where a bill happens). Share at category × channel × region × audit period. Never compare a quarter with a month, or a fiscal quarter with a calendar quarter.

**Traps in the data.**
- **Different volume units.** Tonnes, litres, packs, cases and "standard units" give different volume growth. Packs ignore grammage cuts. Tonnes treat a 650 ml bottle as 108 sachets. State the unit every time.
- **Calendar.** Indian fiscal year April–March, retail-audit periods that are not calendar months, different numbers of selling days and Sundays, festival shifts.
- **Master data.** SKU code changes after a pack change, outlets duplicated across two distributors, a distributor change that creates "new" outlets. These break YoY comparisons at the lowest grain.
- **Coverage.** DMS covers outlets served by your distributors. Wholesale, cash-and-carry, modern trade direct and e-commerce often sit outside it. The retail audit covers a sample of the universe.

---

## 3. Data and features

### Tables
| Table | Key columns | Source and cadence |
|---|---|---|
| `primary_sales` | invoice_id, distributor_id, sku_id, date, units, gross value, trade discounts, net value | ERP (SAP), daily |
| `secondary_sales` | invoice_id, distributor_id, outlet_id, salesman_id, beat_id, sku_id, date, units, value, scheme_id | DMS, daily with a lag; eB2B apps for app orders |
| `distributor_stock` | distributor_id, sku_id, date, closing units, damaged / near-expiry | DMS, daily or weekly |
| `outlet_master` | outlet_id, channel (GT, MT, chemist, wholesale), town class, rural/urban, geo, first bill date, distributor | DMS + sales force app |
| `sku_master` | sku_id, brand, variant, pack size (g/ml), MRP, price-point flag, launch / delist dates, old→new code map | MDM |
| `price_list` | sku_id, effective date, list price, MRP, grammage | RGM / pricing |
| `retail_audit` | period, market (region × channel × town class), category, brand, SKU, value, volume, numeric and weighted distribution | NielsenIQ-style, monthly or bi-monthly |
| `household_panel` | period, brand, penetration, purchase frequency, volume per buyer | Kantar-style panel |
| `calendar` | date, fiscal week / month / quarter, festival flags, selling days | internal |

### Derived measures (what the review deck shows)
| Family | Measures | Formula |
|---|---|---|
| Sales flow | primary, secondary, offtake; pipeline days | identities in Section 2 |
| Growth | value, volume (tonnes, packs), UVG, price/mix | PVM bridge |
| Reach | outlets billed, unique outlets in quarter, productive calls | count distinct |
| Depth | lines per bill, bills per outlet, ₹ per line | ratios from the KPI tree |
| Distribution | numeric (ND), weighted (WD) | ND $= \frac{\sum_o h_o}{N}$, WD $= \frac{\sum_o h_o C_o}{\sum_o C_o}$, with $h_o = 1$ if outlet $o$ handled the item and $C_o$ its category sales |
| Share | value share, volume share | our sales ÷ category sales in the audit universe |
| Portfolio | ABC class, SKU count per class, tail SKUs | cumulative value share |
| Outlet health | cohort retention at m+1, m+3, m+6, m+12 | share of a cohort billed $k$ months after first bill |

**Weighted vs numeric distribution.** Numeric distribution counts shops. Weighted distribution counts shops by how much of the category they sell. A WD/ND ratio above 1 means you are in the bigger shops. A 650 ml bottle with ND 28% and WD 54% is in big urban stores. A sachet with ND near WD is everywhere. Losing ND with little loss of WD means you lost small shops.

---

## 4. Models

### 4.1 Baseline
**Topline growth %.** "Primary sales up 10.8% YoY, ahead of the 8% target." It answers none of the questions that lead to a decision: was it consumer demand or pipeline? Volume or price? Which region? Did we gain share? It also tends to be the number that incentives are paid on, which is why it gets gamed by quarter-end loading.

A slightly better baseline is a **sequential variance walk** ("first the volume change at old prices, then price, the remainder is mix"). It adds up, but the split depends on the order you choose, and the "remainder" quietly absorbs any data problem.

### 4.2 Current industry approach

#### 4.2.1 Reconcile the sales flow first
Before explaining growth, decide which growth is real. Put primary, secondary and offtake side by side for the same period, with distributor days of cover. Rules of thumb used in reviews:
- If primary growth is well above secondary growth, check closing stock. The gap is pipeline fill and will reverse next quarter.
- If secondary growth is well above offtake growth, retailers are stocking up (often during a trade scheme), or the audit misses channels where you are growing (modern trade, e-commerce, quick commerce).
- Report **secondary or offtake** as the demand measure in the review, and primary only as a financial number.

#### 4.2.2 KPI tree with log decomposition
Build the tree down to what a salesman controls: outlets billed (coverage), bills per outlet (visit productivity, beat adherence), lines per bill (range selling, must-sell SKUs) and ₹ per line (price, pack size and quantity). Decompose each slice (zone × channel × town class) with the log formula in Section 2, so every slice's drivers add up to its growth. Then show each slice's contribution to the total in growth points, $(V_{1,s} - V_{0,s}) / V_0$. A slice can have a terrible growth rate and still not matter, or a mild one and drive the whole miss.

#### 4.2.3 Price–volume–mix bridge with grammage
Run the PVM bridge at SKU grain twice:
- in **tonnes** (the economic volume; grammage cuts show as price), and
- in **packs** (what the shopper and the salesman count; grammage cuts are invisible).

Then split the price effect into list price and grammage using $\Delta \ln P$ vs $-\Delta \ln w$. Present it as a waterfall: last year's value → volume → mix → list price → grammage → this year's value. Mix can be split further into channel mix and pack mix by running the bridge at nested grains (Kitagawa-style), or by a Shapley split over the factors when there are more than two.

#### 4.2.4 Distribution and share from the retail audit
The audit measures a stratified sample of shops (by region, town class and channel) and projects to the universe with expansion weights. Market share is a **ratio estimator**:

$$\widehat{\text{share}} = \frac{\sum_{o \in S} w_o\, y_o}{\sum_{o \in S} w_o\, C_o}$$

with $w_o$ the projection weight, $y_o$ our sales and $C_o$ category sales. Its standard error comes from the stratified design (or a stratified bootstrap, as in the demo). **A share move smaller than about two standard errors is noise.** Audit companies publish their own confidence intervals. Ask for them before celebrating a 0.3-point gain.

#### 4.2.5 ABC / Pareto
Sort SKUs by value (or gross margin), take the cumulative share, and label the SKUs making up the first 80% A, the next 15% B, the last 5% C. Use it for: which SKUs must never go out of stock (A), which to cut or merge (C, unless they are strategic: a new launch, a price-point pack, a rural sachet that holds distribution), and how much complexity the tail costs (changeovers, distributor stock, invoice lines).

#### 4.2.6 Outlet cohort retention
Group outlets by month of first bill. Track the share still billed $k$ months later. A constant monthly churn $h$ gives $r(k) = (1-h)^k$, so $\hat h = 1 - r(k)^{1/k}$. Outlets won with a big trade scheme often churn fast once the scheme ends. Cohort curves show this; a total "outlets billed" line hides it because new outlets keep replacing lost ones. For a proper fit with heterogeneity across outlets, use the shifted-beta-geometric model (Fader and Hardie, 2007).

#### 4.2.7 The root-cause walk-through
A fixed order of questions, each answered with one of the tools above:

```
1. Is it real?          primary vs secondary vs offtake; pipeline days; calendar and festival shifts
2. Value or volume?     PVM in tonnes and packs; list price vs grammage vs mix
3. Where?               contribution by zone x channel x pack, largest absolute drags first
4. Which driver?        KPI tree in the worst slices: outlets, bills, lines, Rs/line
5. Market or us?        category growth and share from the audit, with its error band
6. Why there?           join to events: distributor changes, price moves, competitor launches,
                        stock-outs, schemes; then check the outlet cohorts and distribution
7. So what?             one owner and one action per driver, with the size of the prize
```

Automated versions of step 3 search over all slices for the few that explain most of a change. Adtributor (Bhagwan et al., 2014) picks dimension values with high "surprise" (their share of the change compared with their share of the base) and high explanatory power. Most BI tools now ship a similar "key drivers" or "explain the increase" feature.

#### Why this stack won
It is exact, so finance can reconcile it to the ledger. Every piece maps to a lever and an owner. It runs on data the company already has (ERP, DMS, the audit). And it is cheap enough to run every month at every level of the hierarchy. Sophisticated models come later (Sections 03–05 of this series). They are only trusted once the descriptive layer agrees on what happened.

### 4.3 Where it's heading (2025–2026)
- **Outlet-level data everywhere.** eB2B ordering apps for kiranas and DMS integration give daily outlet × SKU secondary for most general trade. Analysis moves from "region × month" to "outlet × week", and distribution can be measured directly, not only from the audit.
- **Semantic layers and metric stores.** One definition of "UVG", "outlets billed" or "weighted distribution", versioned in code (dbt-style), so the sales deck and the finance deck stop disagreeing.
- **Automated driver analysis and anomaly alerts.** Systems that run the walk-through every night on every district and SKU and flag the few slices that moved: Adtributor-style search, Shapley splits, and control charts on KPI-tree ratios.
- **LLM-written commentary.** Language models draft the review narrative from the decomposition tables ("value +5.4%, driven by price +7.3%; tonnes −3.7%, mostly grammage and East rural"). They must only restate numbers produced by the exact decomposition, with every number traceable to a query. Free-form "insights" from an LLM reading raw tables are not trusted.
- **Blended measurement.** Combining DMS secondary, eB2B, modern-trade and quick-commerce feeds with the retail audit to get a fuller offtake picture, since the audit under-covers fast-growing channels.

---

## 5. Worked example

Run `python3 fmcg_data_analysis.py`. The company sells 42 SKUs (shampoo sachets and bottles, soap bars and multipacks) to 10,000 outlets in rural general trade, urban general trade and urban modern trade, across four zones, from January 2024 to December 2025. The review compares Q3 FY26 (Oct–Dec 2025) with Q3 FY25. The injected truth: list price +6% on shampoo bottles and +8% on soap 100 g and 4-packs from April 2025; grammage cut from 6.0 to 5.5 ml on the ₹2 sachet and from 45 to 41 g on the ₹10 bar at the same price; unit elasticity −0.5 to the list-price rise; urban trade-up to large packs and modern trade growing 8% a year faster; flat underlying demand otherwise; 40% of East-zone rural outlets unbilled from September to November 2025 (15% in December) after a distributor change; distributor stock of 20 days normally, 25 days at quarter ends and 33 days in December 2025; monthly churn of 9% for outlets won by a Diwali 2024 scheme (first 6 months) against 2.5% for other new outlets; competitors growing 14% a year in value. Actual output:

```
Data: 10000 outlets, 42 SKUs, 24 months (Jan 2024-Dec 2025), 1,543,312 invoice lines, 412,217 bills

Part 1: headline vs reality, Q3 FY26 (Oct-Dec 2025) vs Q3 FY25, value in Rs crore
  sales measure                         Q3 FY25  Q3 FY26   growth
  primary (company -> distributor)         9.99    11.07   +10.8%
  secondary (distributor -> outlet)       10.04    10.58    +5.4%
  distributor stock, days of cover at month end (from DMS closing stock):
    Sep24 25  Oct24 20  Nov24 20  Dec24 25  Sep25 25  Oct25 20  Nov25 20  Dec25 33
  pipeline fill in Dec 2025 vs a normal Dec: Rs 0.90 cr of primary that consumers have not bought (true days 33 vs normal quarter-end 25)
  monthly secondary YoY (Diwali moved from Nov 2024 to Oct 2025): Oct +20.2%, Nov -8.8%, Dec +6.9%

Part 2: value growth bridge, Q3 FY26 vs Q3 FY25 (SKU grain)
  value Rs 10.04 cr -> Rs 10.58 cr = +5.4%
  component                           tonnes basis   packs basis
  volume                                     -3.7%         -3.1%
  price, all                                 +7.3%         +5.1%
    of which list price (Rs/pack)            +5.1%
    of which grammage (g per pack)           +2.3%
  mix (SKU)                                  +1.8%         +3.5%
  total                                      +5.4%         +5.4%
  volume growth: tonnes -3.7%, packs -3.1%
  injected: list price +6% bottles, +8% bars (73% of LY value); grammage -8.3% Rs2 sachet, -8.9% Rs10 bar (27%)
  expected from the injected levers: list price +5.1%, grammage +2.3% (check)
  tonnes share by pack (LY -> TY): Rs10 bar 21.2%->19.2%, sachet Rs2 19.5%->18.0%, 4x100 g 17.3%->20.0%, 100 g 16.9%->15.8%, 340 ml 7.3%->8.7%, 180 ml 6.9%->6.5%

Part 3: KPI tree, secondary value = outlets billed x bills/outlet x lines/bill x Rs/line
  (monthly averages; contribution = share of the value growth from each driver, log split)
  slice            value gr pts of total  outlets billed    bills/outlet      lines/bill         Rs/line
  TOTAL               +5.4%        +5.4%           +1.7%           -0.5%           -0.4%           +4.6%
  rural GT            +1.8%        +0.5%           +1.9%           +0.1%           -0.4%           +0.2%
  urban GT            +4.5%        +2.0%           +1.5%           -0.6%           +0.1%           +3.5%
  urban MT            +9.9%        +2.9%           +0.7%           -2.1%           +0.1%          +11.2%
  North rural GT      +6.0%        +0.4%           +8.0%           +0.2%           -1.4%           -0.7%
  South rural GT     +10.5%        +0.7%          +10.2%           +0.3%           -0.4%           +0.5%
  East rural GT      -22.1%        -1.2%          -22.3%           -0.3%           +0.8%           -0.3%
  West rural GT       +8.4%        +0.5%           +7.6%           +0.3%           -0.4%           +1.0%
  levels, total:  outlets billed 7,100.3 -> 7,220.3, bills / outlet / month 2.5 -> 2.5, lines / bill 3.7 -> 3.7, Rs / line 507.2 -> 530.4

Part 4: retail audit view (category = our brands + competitors, all universe outlets)
  audit sample 1201 of 10000 outlets, stratified by zone x segment
  value measure                 audit estimate  census truth
  category growth                       +11.0%        +10.8%
  our offtake growth              +5.7% ± 1.9%         +5.4%
  market share Q3 FY25                   24.9%         25.2%
  market share Q3 FY26                   23.8%         24.0%
  share change (pts)                  -1.18 ± 0.34      -1.21
  distribution in Q3 FY26 (outlet handled the pack in the quarter), audit estimate [truth]:
  pack                   numeric          weighted  weighted / numeric
  sachet Rs2          72% [73%]        67% [74%]                0.93
  80 ml               66% [66%]        79% [80%]                1.20
  180 ml              50% [51%]        71% [72%]                1.43
  650 ml              28% [28%]        54% [55%]                1.95
  Rs10 bar            71% [71%]        78% [78%]                1.09
  4x100 g             48% [47%]        70% [71%]                1.46
  East rural GT, any of our SKUs, Q3 FY25: numeric 69%, weighted 75% (census)
  East rural GT, any of our SKUs, Q3 FY26: numeric 62%, weighted 69% (census)

Part 5: ABC / Pareto of the 42 SKUs, Q3 FY26 value
  class A: 20 SKUs (48% of SKUs) -> 80% of value
  class B: 14 SKUs (33% of SKUs) -> 15% of value
  class C:  8 SKUs (19% of SKUs) -> 5% of value
  top 5 SKUs: GS Classic 4x100 g 9.3%, GS Classic 100 g 7.9%, GW Anti-dandruff sachet Rs2 7.1%, GW Anti-dandruff 340 ml 6.8%, GS Classic Rs10 bar 5.8%
  bottom 5 SKUs: GW Onion 650 ml 0.56%, GW Onion 80 ml 0.54%, GW Kids 180 ml 0.53%, GW Kids 650 ml 0.53%, GW Kids 80 ml 0.44%
  C SKUs are 4% of invoice lines but 4.7% of value

Part 6: outlet cohort retention (share of a cohort billed k months after its first bill)
  cohort (first bill)            outlets     m+1     m+3     m+6     m+9    m+12  monthly churn est (true)
  Apr-Sep 2024, normal               720     97%     94%     86%     81%     74%             2.5% (2.5%)
  Oct-Nov 2024, Diwali scheme        800     91%     78%     60%     54%     46%             8.1% (9.0%)
  Dec 2024-Mar 2025, normal          480     97%     93%     84%     76%     73%             3.0% (2.5%)
  churn estimate = 1 - (m+6 retention)^(1/6); '-' = not yet observable (data ends Dec 2025)

Part 7: root cause, where did the tonnes go? (Q3 FY26 vs Q3 FY25, secondary)
  total tonnes 243.4 -> 234.4 (-3.7%)
  change in tonnes by zone x segment, as % of LY total (largest drags first):
    East   rural GT    -1.9%
    East   urban GT    -0.7%
    South  urban GT    -0.7%
    West   urban GT    -0.4%
    North  urban GT    -0.3%
    North  rural GT    -0.3%
    West   rural GT    -0.1%
    South  rural GT    +0.1%
    East   urban MT    +0.1%
    West   urban MT    +0.1%
    South  urban MT    +0.2%
    North  urban MT    +0.3%
  same change by lever (sums to the total):
    lever                                                             pts  injected cause
    grammage cut on Rs 2 / Rs 10 packs (same packs, fewer grams)    -3.4%  6.0->5.5 ml, 45->41 g
    East rural GT, at 2024 grammage                                 -1.6%  distributor change, 32% outlet-months lost
    rest, bottles and bars (price up, trade-up)                     +1.6%  elasticity -0.5; trade-up, MT +8%/yr
    rest, Rs 2 sachet and Rs 10 bar                                 -0.3%  flat demand, outlet churn

Answer for the business review
  baseline read (topline only): primary +10.8% YoY -> 'best quarter, keep pushing'
  decomposed read:
    +5.3 pts of primary growth is distributor stock (pipeline fill), not consumer demand; secondary is +5.4%
    secondary +5.4% = price +7.3% (list +5.1%, grammage +2.3%) + mix +1.8% + volume -3.7%
    tonnes -3.7% (packs -3.1%): grammage -3.4%, East rural distributor -1.6%, rest of India +1.3%
    category grew +10.8%; share 25.2% -> 24.0% (audit 24.9% -> 23.8%, change s.e. 0.34 pts)

(runtime 10.8 s)
```

### How to read it
- **The baseline read is wrong.** Primary is up 10.8%, but secondary is up only 5.4%. The 5.3-point gap is pipeline fill: distributors closed December at 33 days of stock against a normal quarter end of 25. About ₹0.9 crore of primary has not been bought by any shopper and will come out of Q4 primary.
- **Monthly YoY is useless around Diwali.** October +20%, November −9%: the festival moved from early November 2024 to 20 October 2025. The quarter is the right unit.
- **Value is up, tonnes are down.** Secondary +5.4% = price +7.3% + mix +1.8% + volume −3.7%. The bridge splits price into list price +5.1% and grammage +2.3%, and both match what the injected levers imply (the "check" line). In packs, the grammage cut is invisible, so price looks smaller (+5.1%) and mix looks bigger (+3.5%).
- **Mix is positive for two reasons.** Urban shoppers traded up to 4×100 g and 340 ml (tonnes share 17.3% → 20.0% and 7.3% → 8.7%), and the East rural loss removed cheap-per-tonne sachets and ₹10 bars. Losing rural volume *improves* mix. That is why mix alone is never a health measure.
- **The KPI tree finds the place.** Total outlets billed rose 1.7%, so the company-level tree looks fine. One level down, East rural GT is −22% in value, all of it from outlets billed (−22.3%), costing 1.2 points of total growth. In the other three zones, rural outlets billed grew 8–10%. The tree also shows modern trade growing mainly through ₹ per line (+11%): price, trade-up and bigger orders.
- **Market or us?** The category grew 10.8% and we grew 5.4%, so share fell 1.2 points (25.2% → 24.0%). The 1,201-shop audit estimates −1.18 ± 0.34 points, a real loss. But its estimate of our own growth (+5.7% ± 1.9%) is too noisy to separate +4% from +7%. Use the audit for share and the DMS for our own growth.
- **Distribution.** The 650 ml bottle is in 28% of shops but 54% of category sales (WD/ND 1.95): big urban stores. The sachet is near 1.0 (everywhere). In East rural GT, numeric distribution fell 7 points (69% → 62%) and weighted 6 points: the distributor change lost mostly smaller shops. The sachet's audit WD (67%) sits 7 points under the census (74%): WD depends on a few large shops, so it is noisier than ND.
- **Pareto.** 20 of 42 SKUs (48%) make 80% of value. The C tail is mostly Kids and Onion bottles, 5% of value and 4% of invoice lines. With variant popularity this flat, an "80/20" rule would be the wrong mental model: this portfolio is closer to 50/80.
- **Cohorts.** The Diwali-scheme cohort keeps only 60% of its outlets at six months against 86% for normal cohorts. The estimated churn of 8.1% a month is close to the injected 9% (it averages in month 7, when churn drops to 2.5%), and the normal cohorts give 2.5% and 3.0% against 2.5%. Outlets "won" by the scheme mostly bought the scheme.
- **Root cause in tonnes.** −3.7% tonnes = grammage −3.4 pts + East rural −1.6 pts + bottles and bars elsewhere +1.6 pts (trade-up and MT growth beat the −3% elasticity effect) + sachets and bars elsewhere −0.3 pts. Every lever maps to an injected cause.
- **The review answer:** "Consumer demand grew 5.4% in value, all of it price and mix. Tonnes fell 3.7%, most of it the planned grammage cut. The one real problem is East rural coverage after the distributor change (−1.6 pts of tonnes, −1.2 pts of value growth). We lost 1.2 share points in a category growing 11%. Q4 primary will be weak because of December loading. The Diwali scheme bought short-lived outlets."

---

## 6. Evaluation

A decomposition has no accuracy score, but it can be checked.

### 6.1 Offline checks
| Check | How |
|---|---|
| Exactness | each bridge sums to the total change; each slice's pieces sum to its growth |
| Reconciliation | DMS secondary + change in distributor stock = primary, per distributor, within a tolerance; differences flag missing DMS uploads |
| Known-event recovery | replay a past quarter with a documented price increase or grammage change; the bridge should attribute roughly the planned amount to it |
| Stability | rerun with a different volume unit (tonnes vs packs) and a different grain (SKU vs brand); the story should not flip |
| Sampling error | report audit share changes with a confidence interval (design-based or stratified bootstrap) |
| Calendar | same number of selling days and same festival position, or adjust for them |

### 6.2 In-market checks
- **Did the action fix the driver?** If the walk-through blames East rural outlets billed, the next review should show outlets billed recovering there after a new distributor is appointed.
- **Lead–lag.** Secondary should lead the audit by one period. If an audit share gain never shows in secondary, suspect sampling noise or channel coverage.
- **Panel cross-check.** Household panel penetration and frequency should move in the direction the audit and secondary suggest.
- **Test before rollout.** If the review proposes an action (a new scheme, a must-sell list), test it on matched towns first (module 08 of the series).

### 6.3 Why the numbers disagree
- Primary vs secondary: distributor stock changes, credit notes, returns and damages, timing of invoicing at month end.
- Secondary vs audit: retailer stock, channels outside the DMS (wholesale, modern trade direct, e-commerce, quick commerce), the audit's sample error and its own universe definition.
- Audit vs panel: the panel measures household purchases (including channels the audit misses) with its own sample error.
- Finance vs sales: gross vs net of trade discounts, accrual timing, and different calendars.

---

## 7. Production notes
- **One metric layer.** Define every KPI once (UVG, outlets billed, lines per call, ND, WD) in a versioned semantic layer. Most review arguments are definition arguments.
- **Master data first.** Keep an old→new SKU code map for every pack change, so that a grammage change does not look like one SKU delisted and another launched. Deduplicate outlets across distributors and keep a stable outlet ID through distributor changes.
- **Fiscal calendar and restatement.** Store the fiscal period with every fact. When distributors upload late, restate the last periods and show the reviewer that it happened.
- **Grain and freshness.** Primary daily, secondary daily with a 1–3 day lag, audit monthly with a 4–6 week lag. Do not mix a fresh secondary month with a stale audit month in one slide without saying so.
- **Pipeline monitoring.** Alert when a distributor's days of cover goes above a threshold, especially in the last week of a quarter.
- **Automated drill-down.** Run the PVM bridge and the KPI tree every month for every zone × channel × brand, rank slices by absolute contribution, and attach the top three to the review deck. Use the Pareto of contributions, not of growth rates.
- **Generated commentary.** If an LLM drafts the narrative, give it only the decomposition tables, require every number in the text to match a cell, and keep a human owner for the final story.

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Reporting primary growth as demand | quarter-end loading looks like growth and reverses next quarter | review secondary and offtake; show distributor days of cover |
| Value growth only | price increases hide volume loss | always show volume (and UVG) next to value |
| Volume in packs only | grammage cuts are invisible | show tonnes and packs; split price into list price and grammage |
| Volume in tonnes only | a 650 ml bottle counts as 108 sachets; small-pack trends vanish | add packs or standard units for price-point SKUs |
| Month-on-month YoY around festivals | Diwali moving between months creates fake swings | compare quarters or festival-aligned periods |
| Ranking slices by growth rate | tiny slices with big % changes dominate the deck | rank by absolute contribution to the total |
| Sequential variance walks | the split depends on the order of steps | log or Shapley decomposition |
| Reading mix as health | losing cheap rural volume improves mix | read mix together with volume and distribution |
| Numeric distribution alone | 1,000 tiny shops gained can be worth less than 10 big ones lost | report weighted distribution too |
| Treating a 0.3-point share move as real | audit sampling error can be several tenths of a point | ask for confidence intervals; look at trends over several periods |
| Total outlets billed as a health measure | new outlets hide churn of old ones | cohort retention curves |
| Distributor change breaking outlet IDs | outlets look lost and "new" outlets appear | stable outlet IDs across distributors |
| Cutting C-class SKUs blindly | some hold rural distribution, a price point or a new launch | check role, outlet reach and margin before delisting |

---

## 9. Interview questions

**1. Primary sales are up 11% but secondary only 5%. What do you check?**
Distributor closing stock and days of cover, especially at quarter end. The gap is pipeline fill if stock days rose. Also check returns, credit notes and missing DMS uploads. Report secondary as demand, and warn that next quarter's primary will be weak as distributors sell down.

**2. Volume is down 4% but value is up 5%. What happened?**
Run a PVM bridge. Price increases, grammage cuts at fixed price points, and mix toward higher-priced SKUs, channels or regions can each lift value while volume falls. Then check whether volume fell because shoppers bought less (elasticity, share loss) or because of grammage (same packs, fewer grams) or distribution loss.

**3. Write down the price–volume–mix decomposition.**
Volume $=(Q_1 - Q_0)\bar p_0$, mix $= Q_1(\sum s_{1i}p_{0i} - \bar p_0)$, price $= \sum q_{1i}(p_{1i} - p_{0i})$. They sum to $V_1 - V_0$ exactly. Run it at the grain where prices are set (SKU), and state the volume unit.

**4. How does a grammage cut show up in the numbers?**
In packs, nothing changes: same packs at the same price. In tonnes, volume falls and price per tonne rises. Split the price effect using $\Delta\ln p = \Delta \ln P - \Delta \ln w$ to show "list price" and "grammage" separately. UVG in tonnes will look weak even if shoppers buy the same number of packs.

**5. Numeric vs weighted distribution: what is the difference, and what does WD/ND tell you?**
Numeric is the share of shops that stock the item. Weighted is the share of category sales made in those shops. WD/ND above 1 means you are in the bigger shops (typical for large packs and modern trade). If ND falls but WD barely moves, you lost small shops.

**6. Build a KPI tree for secondary sales and explain how you decompose its change.**
Value = outlets billed × bills per outlet × lines per bill × ₹ per line. Take logs so the changes add, then scale each log change by actual growth over total log change. The pieces add to the growth and do not depend on order. Go down the tree in the worst slices by absolute contribution.

**7. The retail audit says our share rose 0.3 points. Do we celebrate?**
Not yet. Ask for the confidence interval; audit share changes can easily carry a standard error of several tenths of a point. Look for the same direction in secondary sales, the panel and consecutive periods. Check whether the audit universe or panel of shops changed.

**8. Sales dropped 3% this quarter. Walk me through your root-cause analysis.**
(1) Is it real: primary vs secondary vs offtake, calendar, festival shift. (2) Value vs volume: PVM. (3) Where: contribution by region, channel and pack, largest absolute drags. (4) Which driver: KPI tree in the worst slices. (5) Market or us: category growth and share. (6) Why: events such as distributor changes, price moves, competitor launches, stock-outs. (7) Action, owner and size of the prize.

**9. Total outlets billed is stable. Is outlet health fine?**
Not necessarily. Acquisition can hide churn. Cohort retention by month of first bill shows whether new outlets stay. Scheme-acquired outlets often churn fast once the scheme ends, which a flat total line hides.

**10. How would you use ABC analysis, and when would you keep a C SKU?**
Rank SKUs by value or margin, then class by cumulative share (80/15/5). A SKUs get availability priority, C SKUs are candidates to cut. Keep a C SKU if it holds a price point (₹5 / ₹10 pack), opens rural or new outlets, is a recent launch still building, or protects shelf space against a competitor.

**11. Why compare quarters and not months around Diwali?**
Diwali moves between October and November. A month-level YoY then compares a festival month with a normal one and shows a big rise followed by a big fall. Comparing quarters, or windows aligned to the festival date, removes the shift.

**12. How would you automate the monthly "why did sales move?" analysis?**
Exact decompositions (PVM, KPI tree) run on every slice of a fixed hierarchy, slices ranked by absolute contribution, an Adtributor-style search for the few dimension values that explain most of the change, and alerts on pipeline days and churn. A language model can draft the text from those tables, with every number traced to a query.

---

## 10. References
- Kitagawa, E. M. "Components of a Difference Between Two Rates." *Journal of the American Statistical Association*, 1955 (the classic rate / composition decomposition behind mix effects).
- Shorrocks, A. F. "Decomposition procedures for distributional analysis: a unified framework based on the Shapley value." *Journal of Economic Inequality*, 2013.
- Bhagwan, R., Kumar, R., Ramjee, R., Varghese, G., Mohapatra, S., Manoharan, H. and Shah, P. "Adtributor: Revenue Debugging in Advertising Systems." USENIX NSDI 2014.
- Fader, P. S. and Hardie, B. G. S. "How to Project Customer Retention." *Journal of Interactive Marketing*, 2007 (the shifted-beta-geometric model).
- Cochran, W. G. *Sampling Techniques*, 3rd ed. Wiley, 1977 (stratified sampling and ratio estimators, the basis of retail audit projection).
- Efron, B. and Tibshirani, R. J. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
- Ehrenberg, A. S. C. *Repeat-Buying: Facts, Theory and Applications*, 2nd ed. Griffin, 1988.
- Sharp, B. *How Brands Grow: What Marketers Don't Know.* Oxford University Press, 2010 (penetration, double jeopardy, distribution as a growth driver).
- Kimball, R. and Ross, M. *The Data Warehouse Toolkit*, 3rd ed. Wiley, 2013 (fact and dimension design for sales data).
- Juran, J. M. "The Non-Pareto Principle; Mea Culpa." *Quality Progress*, 1975 (origin of the "vital few" Pareto idea in quality management).
- dbt (data build tool) and its semantic layer for versioned metric definitions: https://github.com/dbt-labs/dbt-core
- pandas documentation (groupby, merge, pivot): https://pandas.pydata.org/docs/
