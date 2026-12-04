# FMCG Analytics & ML: Decisions, Forecasting, Pricing and Growth

This folder covers the analytics and ML problems a fast-moving consumer goods (FMCG / CPG) company works on every week: reading sales data, forecasting demand, setting prices and pack sizes, planning trade promotions, splitting the marketing budget, deciding what each shop should stock, planning inventory and production, and testing ideas before rolling them out. Hindustan Unilever, P&G, Nestlé, ITC, Dabur, Marico, Britannia and Colgate all solve some version of these. The notes are written for **Data Scientist / Analytics / Revenue Growth Management (RGM) interviews** at those companies, where the case round asks things like *"volume is down 4% but value is up 2%, what happened?"*, *"was last quarter's promotion worth it?"* or *"how would you split ₹100 crore of media spend?"*.

FMCG differs from e-commerce in one way that shapes everything: **the company usually doesn't sell to the consumer.** It sells to distributors (primary sales). Distributors sell to millions of small shops (secondary sales). Shops sell to consumers (tertiary or consumer offtake), and the company sees that last step only through retail audits (NielsenIQ), household panels (Kantar) and modern-trade or e-commerce feeds. Most of the data is aggregated, delayed and observational, so causal reasoning and careful decomposition matter more than large-scale deep learning.

> **New to FMCG? Start with [00 · FMCG business primer](00_fmcg_business_primer.md).** It explains every business term used in the modules (primary / secondary / tertiary sales, numeric and weighted distribution, volume vs value, price waterfall, trade spend, baseline and lift, pantry loading, adstock, safety stock and many more) with a worked example and an everyday analogy for each, following one soap bar from factory to shopper.

Every folder has:
- **`README.md`**: the business problem, how to frame it, data and its traps, models (baseline → current industry approach → where it's heading), a worked example, how to evaluate it, production notes, pitfalls, interview questions and references
- **`*.py`**: a demo on synthetic FMCG data (NumPy, pandas, SciPy) that implements a simplified version of the modern method and compares it with the baseline. It runs in under a minute.

## Problems

| # | Problem | Decision it drives | Methods covered (baseline in brackets) | Priority |
|---|---|---|---|---|
| 00 | [FMCG business primer](00_fmcg_business_primer.md) | Understanding what every term in a business review means | Plain-English definitions, worked examples and analogies for ~90 FMCG terms; no code | Start here |
| 01 | [FMCG data analysis & KPIs](01_fmcg_data_analysis/) | Monthly business review: why did sales move? | Primary / secondary / tertiary sales, KPI trees, numeric and weighted distribution, market share, volume–price–mix decomposition, ABC / Pareto, outlet cohorts (topline growth % only) | ⭐⭐⭐ |
| 02 | [Demand forecasting & S&OP](02_demand_forecasting/) | How much to make and ship, per SKU × depot × week | Global ML models with lag, promo and festival features, Croston/TSB for intermittent SKUs, hierarchical reconciliation (MinT), forecast value add, bias tracking (seasonal naive) | ⭐⭐⭐ |
| 03 | [Price elasticity & price-pack architecture](03_price_elasticity_and_ppa/) | List price, price increases, pack sizes and price points (₹5 / ₹10 packs) | Own and cross elasticity with controls, constrained price optimisation, price ladders, grammage vs price changes, brand switching (naive log-log) | ⭐⭐⭐ |
| 04 | [Trade promotion optimisation](04_trade_promotion_optimization/) | Which promotions to run, when, at what depth | Baseline vs incremental volume, pantry loading and post-promo dip, cannibalisation and halo, promo ROI, promo calendar optimisation with integer programming (pre vs post comparison) | ⭐⭐⭐ |
| 05 | [Marketing mix modelling](05_marketing_mix_modeling/) | How to split the media budget across TV, digital, print, in-store | Adstock, Hill saturation, Bayesian regression with priors, ROI and marginal ROI, response curves, budget reallocation, calibration with lift tests (last-touch / spend share) | ⭐⭐⭐ |
| 06 | [Route-to-market & assortment](06_route_to_market_and_assortment/) | What each kirana should stock, which outlets to add, how reps plan visits | Outlet segmentation, "must-sell SKU" recommendations for shops (eB2B apps), distribution whitespace, beat planning (top sellers for everyone) | ⭐⭐ |
| 07 | [Supply chain & inventory](07_supply_chain_inventory/) | Stock levels at depots and distributors, production plans | Safety stock with forecast error, newsvendor, (s, S) policy simulation, production planning LP, service level vs working capital (fixed weeks of cover) | ⭐⭐ |
| 08 | [Decision science & experimentation](08_decision_science_experiments/) | Should we roll this out nationally? | Store / town-level tests, matched markets, difference-in-differences, synthetic control, CUPED, power for clustered tests, expected value and value of information (before vs after) | ⭐⭐⭐ |

⭐⭐⭐ = the most common FMCG case-round topics; know them end to end.

## How to run

```bash
pip install -r requirements.txt                   # numpy, pandas, scipy
python 01_fmcg_data_analysis/fmcg_data_analysis.py  # each folder has one script
```

## The framework every case round expects

Use the same skeleton for every problem. The tutorials follow it.

```
1. Business decision  What will someone do differently with the answer? (price, promo, budget, stock)
2. Money metric       Volume, value (₹), market share, gross margin, trade spend ROI, working capital
3. Formulation        Unit of analysis (SKU × outlet × week? brand × region × month?), causal or predictive?
4. Data               Primary / secondary / retail audit / panel; delay, aggregation, missing channels
5. Baseline           Last year same period, simple average, spend share; the number to beat
6. Model              Something you can explain to a sales head first; complexity only if it pays
7. Validation         Holdout by time, back-test against a known test or a past event
8. Decision           Turn the estimate into an action under constraints (budget, capacity, price points)
9. Measure            Test-and-learn on a subset of towns / outlets before national rollout
```

### Traps that come up in every problem

| Trap | Where it bites | Covered in |
|---|---|---|
| **Primary ≠ consumer demand.** Distributors load stock at quarter end; primary sales jump while consumers buy the same | KPIs, forecasting, inventory | 01, 02, 07 |
| **Volume vs value.** Price increases and mix shifts can make value grow while volume falls | KPIs, pricing | 01, 03 |
| **Promotions confound everything.** Prices drop when promotions run, and promotions run in peak season | Pricing, promo, MMM | 03, 04, 05 |
| **Pantry loading and pull-forward.** A promo week borrows sales from the following weeks | Promo, forecasting | 02, 04 |
| **Cannibalisation.** Growth of one SKU may just be taken from your own other SKUs | Pricing, PPA, promo | 03, 04 |
| **Stock-outs hide demand.** Zero sales on a day the shelf was empty is not zero demand | Forecasting, assortment | 02, 06, 07 |
| **Seasonality and festivals.** Diwali, summer (for soft drinks, ice cream, talc), monsoon, wedding season | Forecasting, MMM, tests | 02, 05, 08 |
| **Correlation in media data.** TV and digital rise together before festivals; regression can't separate them without priors or experiments | MMM | 05 |
| **Before/after is not a test.** Market-wide shocks (GST change, inflation, competitor launch) move everything | Promo, experiments | 04, 08 |

## Indian FMCG context, in brief

These traits make the problems different from the US-centric textbook versions. Each tutorial points out where they matter.

- **General trade dominates.** Most sales still go through ~1 crore small kirana shops served by distributors and their salesmen on fixed weekly "beats". Modern trade (supermarkets) and e-commerce / quick commerce are growing fast but smaller. See 01, 06.
- **Low price points.** Sachets and ₹1 / ₹5 / ₹10 packs are how rural and lower-income households buy. When costs rise, companies often cut the grams in the pack instead of raising the price. See 03.
- **Rural vs urban.** Demand, pack mix, and the response to price and media differ sharply. Rural demand follows the monsoon and harvest. See 02, 05.
- **Festive and seasonal peaks.** Diwali gifting (chocolates, biscuits), summer (beverages, talc, ice cream), winter (skin creams). See 02, 04.
- **Commodity inflation.** Palm oil, crude-linked packaging and wheat costs swing margins, so price increases happen several times a year. See 03.
- **Data arrives late and aggregated.** Retail audits arrive monthly or bi-monthly and only cover a sample of shops; distributor management systems (DMS) give secondary sales by outlet. See 01, 08.

## Related material in this repo

- [../ecommerce-ml/](../ecommerce-ml/): the online-retail versions of several of these problems: [05 demand forecasting](../ecommerce-ml/05_demand_forecasting/) (global GBDT, foundation models), [06 pricing](../ecommerce-ml/06_pricing_and_discounts/) (double ML, bandits) and [10 customer analytics](../ecommerce-ml/10_customer_analytics/) (uplift)
- [../ml-coding/](../ml-coding/): from-scratch building blocks, especially [13 gradient boosting](../ml-coding/13_gradient_boosting/) and [15 A/B testing](../ml-coding/15_ab_testing/)
- [../ml-doc/](../ml-doc/): the theory behind the regression, Bayesian and clustering models used here

## Suggested study path

0. **Day 1, learn the language:** read the [business primer](00_fmcg_business_primer.md) end to end, then keep its [quick reference table](00_fmcg_business_primer.md#14-quick-reference-table) open while reading the modules.
1. **Week 1, read the business:** 01 → 02 → 07. Learn the sales flow, then forecast it, then plan stock against it.
2. **Week 2, Revenue Growth Management:** 03 → 04 → 05. Price, promotion and media are the three levers RGM teams pull, and all three are causal questions.
3. **Week 3, execution and decisions:** 06 → 08. How the plan reaches the shop, and how to prove it worked.

For each topic, read the README, close it, and explain the problem out loud in the framework above in 20 minutes. Then run the script and answer the interview questions.

> Numbers attributed to the synthetic demos are real outputs of the scripts. Company names describe the kind of business, not their internal methods; any business numbers (outlet counts, margins, trade spend shares) are illustrative unless a public source is cited.
