# 07 · Supply Chain and Inventory

A forecast is only a number until someone decides how much stock to hold, where, and how much to make. In FMCG that decision runs through a chain: plants make the product, depots (carrying and forwarding agents, C&FAs) hold it regionally, distributors hold it locally, and kiranas buy from distributors. Too little stock loses sales to the competitor on the next shelf. Too much locks up working capital, and festive packs left after Diwali are sold off at a loss. This tutorial covers the modelling side as supply chain planning teams run it today: **safety stock from forecast error and lead-time variance (and by Monte Carlo when the formulas' assumptions fail), the newsvendor model for one-shot festive packs, simulation of order-up-to and (s, S) policies to trade service level against working capital, production planning as a linear programme with shadow prices, and multi-echelon thinking: risk pooling across distributors and the bullwhip effect that primary loading creates.** The fixed "weeks of cover" rule appears only as the baseline.

Related notes: the forecasts and the forecast-error distributions that drive every number here come from [../02_demand_forecasting/](../02_demand_forecasting/). The primary vs secondary sales flow and why quarter-end loading distorts primary sales are explained in [../01_fmcg_data_analysis/](../01_fmcg_data_analysis/). Promotions that create demand spikes (and pantry loading) are in [../04_trade_promotion_optimization/](../04_trade_promotion_optimization/), and outlet-level availability in [../06_route_to_market_and_assortment/](../06_route_to_market_and_assortment/). The e-commerce versions are [../../ecommerce-ml/05_demand_forecasting/](../../ecommerce-ml/05_demand_forecasting/) (quantile forecasts, stock-out censoring) and [../../ecommerce-ml/09_delivery_eta_and_logistics/](../../ecommerce-ml/09_delivery_eta_and_logistics/). Forecast error metrics are in [../../ml-coding/08_evaluation_metrics/](../../ml-coding/08_evaluation_metrics/). The series index is [../README.md](../README.md).

**New to FMCG?** Business terms used here (primary vs secondary sales, distribution, trade spend, baseline, lift and others) are defined with examples and analogies in the [FMCG business primer](../00_fmcg_business_primer.md).

Files:
- [supply_chain_inventory.py](supply_chain_inventory.py): five parts on synthetic data with known truth. (1) **Safety stock** for one SKU at a depot with a seasonal forecast and a variable lead time: five methods scored on 20,000 fresh replenishment cycles. (2) **Newsvendor** for a Diwali gift pack, with a salvageable and a perishable version. (3) **Order-up-to and (s, S) simulation** for 30 SKUs against a fixed weeks-of-cover buffer: stock-outs, fill rate, working capital and total cost. (4) A **production planning LP** (2 plants, 4 lines, 3 products, 3 depots, 10 weeks with a Diwali peak) solved with `scipy.optimize.linprog`, with shadow prices of line hours. (5) A **20 distributors → depot → factory** chain showing the bullwhip effect, the extra damage from quarter-end loading, the fix with secondary-sales-based smoothed replenishment, and risk pooling. NumPy, pandas and SciPy, under 1 s.

---

## 1. The business problem

### Where it shows up
- **Depot and distributor stock norms.** How many days of each SKU should the Lucknow depot hold? How much should a distributor in Nashik keep? These norms are set per SKU and reviewed monthly.
- **Replenishment.** Each week (or day), the system decides what each depot orders from the plants and what each distributor orders from the depot. Many companies now run auto-replenishment for distributors from their secondary sales.
- **Festive and seasonal packs.** Diwali gift packs, Raksha Bandhan chocolate boxes, winter-only creams and summer-only coolers are made once or twice per season. Whatever is left is sold off at a discount, repacked or written off.
- **Production planning.** Which plant and line makes which SKU in which week, how much to build ahead of the Diwali or summer peak, and when to run overtime or use a contract manufacturer.
- **Network decisions.** How many depots, which distributors get served from which depot, and where to hold safety stock.

### Why it matters in India
- **Long, variable lead times.** Trucks from a plant in Himachal or Uttarakhand to a depot in the North-East or the South take days, and the time varies: monsoon road closures, state-border checks, festive traffic, truck shortages. Lead-time variance often matters more than forecast error (Part 1 of the demo).
- **Many small nodes.** Thousands of distributors each hold a little stock. Each has its own working-capital limit and its own idea of how much to keep.
- **Primary loading.** Sales teams push stock into distributors at month or quarter end to hit primary targets. The factory sees a spike, then a dip. This is the FMCG form of the **bullwhip effect** (Part 5).
- **Seasonal capacity crunch.** Diwali, the summer peak for beverages and talc, and the post-harvest rural demand surge need more output than plants can make in those weeks. Building ahead is cheaper than losing sales, but costs storage and working capital.
- **Shelf life and pack changes.** Foods have short shelf lives. Price changes and grammage changes ([../03_price_elasticity_and_ppa/](../03_price_elasticity_and_ppa/)) make old stock with the old MRP a liability.

### The money metric
| Metric | What it measures |
|---|---|
| Case fill rate | share of ordered cases shipped in full (depot → distributor, distributor → outlet) |
| Cycle service level (CSL) / stock-out rate | share of replenishment cycles (or SKU-weeks) without a stock-out |
| On-shelf availability | share of outlets where the SKU is on the shelf (from retail audits or salesman apps) |
| Inventory days / weeks of cover | stock ÷ average daily (weekly) sales, at each echelon |
| Working capital in stock | ₹ crore tied up in inventory; a key number for the CFO |
| Obsolescence / write-offs | ₹ of expired, damaged or post-season stock |
| Supply chain cost | production + overtime + freight + warehousing per case |
| Forecast-to-plan stability | how much the production plan changes week to week (nervousness) |

Service and working capital pull in opposite directions. The job is not to maximise either, but to get the most service per rupee of stock.

---

## 2. Problem formulation

**Safety stock (unit: SKU × location).** With a reorder point policy, a stock-out happens if demand during the lead time exceeds the reorder point $r = \hat{f} \, \mathbb{E}[L] + SS$. Let daily forecast errors have standard deviation $\sigma_e$ and lead time $L$ (days) have mean $\mu_L$ and standard deviation $\sigma_L$. If errors are independent across days and independent of $L$, lead-time demand has variance $\mu_L \sigma_e^2 + \hat{f}^2 \sigma_L^2$, so

$$SS = z_{\alpha} \sqrt{\mu_L \, \sigma_e^2 + \hat{f}^2 \, \sigma_L^2}, \qquad z_{\alpha} = \Phi^{-1}(\alpha)$$

for a target **cycle service level** $\alpha$ (probability of no stock-out per cycle). Two things matter: use the **forecast error** $\sigma_e$, not the spread of sales (seasonality is predictable and should not be buffered), and do not drop the **lead-time term** $\hat{f}^2 \sigma_L^2$. When errors are skewed or correlated over time, estimate the quantile of lead-time demand directly by Monte Carlo from empirical errors and lead times.

**Newsvendor (unit: one seasonal SKU, one order).** Selling price $p$, unit cost $c$, salvage value $v$ for leftovers. Under-stocking a unit costs $C_u = p - c$, over-stocking costs $C_o = c - v$. The expected-profit-maximising order is the **critical ratio** quantile of the demand distribution $F$:

$$q^\* = F^{-1}\!\left(\frac{C_u}{C_u + C_o}\right).$$

With lognormal demand of median $m$ and log-scale $\sigma$, $q^\* = m \exp(\sigma \, \Phi^{-1}(CR))$. So the order depends on **salvage value** as much as on the forecast.

**Periodic-review policies (unit: SKU × location × week).** Review every $R$ weeks, lead time $L$ weeks, so each order must cover $L + R$ weeks.
- **Order-up-to (base stock), $(R, S)$:** order $S - IP$ every review, where $IP$ = on hand + on order − backorders, and $S = (L+R)\mu + z\,\sigma\sqrt{L+R}$.
- **$(R, s, S)$:** order $S - IP$ only if $IP \le s$. With a fixed cost $K$ per order, $S - s$ is roughly the economic order quantity $\sqrt{2K\lambda/h}$ (annual demand $\lambda$, holding cost $h$ per unit per year).
- **Weeks of cover (baseline):** $S = (L + R + B)\mu$ with the same buffer $B$ weeks for every SKU. It ignores that a steady soap SKU and a lumpy premium serum need very different buffers relative to their sales.

**Production planning LP (unit: line × product × week).** Decision variables: production $x_{lkt}$ on line $l$ of product $k$ in week $t$, overtime hours $o_{lt}$, shipments $y_{pdkt}$ from plant $p$ to depot $d$, depot inventory $I_{dkt}$ and lost sales $u_{dkt}$:

$$\min \sum c_{lk} x_{lkt} + c^{OT} o_{lt} + c^{F}_{pd} y_{pdkt} + h_k I_{dkt} + \pi_k u_{dkt}$$

subject to line hours $\sum_k x_{lkt}/\rho_{lk} \le H_l - \text{changeover}_l + o_{lt}$, $0 \le o_{lt} \le O_l$; plant flow $\sum_{l \in p} x_{lkt} = \sum_d y_{pdkt}$; depot balance $I_{dk,t-1} + \sum_p y_{pdkt} + u_{dkt} - I_{dkt} = D_{dkt}$; and a safety stock floor $I_{dkt} \ge SS_{dk}$. The dual value (shadow price) of each capacity row is the value of one more line-hour in that week.

**Bullwhip (unit: echelon).** The bullwhip ratio at an echelon is $\operatorname{Var}(\text{orders it places}) / \operatorname{Var}(\text{consumer demand})$. For an order-up-to policy with a $p$-period moving-average forecast and lead time plus review $L$, Chen et al. (2000) show

$$\frac{\operatorname{Var}(q)}{\operatorname{Var}(D)} \ge 1 + \frac{2L}{p} + \frac{2L^2}{p^2},$$

and the ratios multiply up the chain when each echelon forecasts from the orders of the one below.

**Traps in the data.**
- **Sales are not demand.** Shipments on a day the depot was out of stock are zero, not demand of zero. Safety stock from censored sales is too small. See the stock-out trap in [../02_demand_forecasting/](../02_demand_forecasting/).
- **Primary is not consumer demand.** Distributor orders include loading, scheme-driven buying and credit effects. Plan on secondary sales (or offtake) where you can.
- **Lead times in the ERP are promises.** Planned lead times are often fixed numbers. Use actual dispatch-to-receipt times from transport records.
- **Bias.** The safety stock formula assumes unbiased forecasts. A forecast that is 10% high every week already carries "safety stock"; one that is 10% low needs more than the formula says.

---

## 3. Data and features

### Tables
| Table | Key columns |
|---|---|
| `forecast_snapshots` | sku_id, location_id, forecast_date, target_week, forecast (all past versions, to measure error at the right lag) |
| `secondary_sales` (DMS) | distributor_id, sku_id, date, cases sold to outlets |
| `primary_sales` / `shipments` | invoice_id, from (plant / depot), to (depot / distributor), sku_id, dispatch date, receipt date, cases |
| `inventory_snapshots` | location_id, sku_id, date, on hand, in transit, blocked, expiry date |
| `orders` | distributor or depot order, ordered qty, confirmed qty, shipped qty (for fill rate and lost orders) |
| `production` | plant, line, sku_id, date, planned and actual cases, run hours, changeover hours, overtime |
| `master_data` | sku_id, case size, shelf life, unit cost, MRP, launch / delist dates; line-SKU capabilities and rates |
| `costs` | freight per case per lane, warehousing per pallet, overtime cost, holding cost rate |

### Feature families
| Family | Examples | Used for |
|---|---|---|
| Forecast error | error by SKU × location × lag, its spread and bias, by season | safety stock |
| Lead time | mean, spread and tail of dispatch-to-receipt by lane and month (monsoon) | safety stock, reorder points |
| Demand shape | volume, coefficient of variation, share of zero weeks (intermittency), seasonality | policy choice per SKU class |
| Economics | unit cost, margin, holding rate, salvage value, shelf life | target service level, newsvendor |
| Capacity | line rates, available hours, changeover times, overtime limits, contract manufacturer capacity | production LP |
| Network | lanes, freight rates, depot capacity, distributor-depot mapping | sourcing, multi-echelon |

---

## 4. Models

### 4.1 Baseline
- **Stock norms in days or weeks of cover.** "Depots hold 15 days, distributors hold 7 days" for every SKU. Easy to explain and audit, but it gives the same buffer to a steady soap and a lumpy premium SKU, and ignores lead-time variance.
- **Festive packs ordered at the forecast** (or the forecast plus a flat percentage), regardless of what leftovers are worth.
- **Chase production planning.** Each plant makes what its own depots need each week. The peak is met with overtime, and whatever cannot be made is lost.
- **Replenishment from primary orders.** The depot forecasts from distributor orders, which already contain loading and order batching.

### 4.2 Current industry approach

#### 4.2.1 Safety stock from forecast error and lead-time variance
1. Measure forecast error at the **lead-time lag** (the forecast made $L$ weeks before), not one-week-ahead error, from forecast snapshots.
2. Measure lead time from actual receipts, per lane and season.
3. Set $SS = z\sqrt{\mu_L\sigma_e^2 + \hat f^2\sigma_L^2}$ per SKU × location, with $z$ set by SKU class (below).
4. When errors are skewed, lead times have long tails, or demand is intermittent, use **simulation**: resample past errors and lead times, compute the lead-time demand distribution, and read off the quantile.
5. Back-test: did the achieved CSL match the target last quarter? If not, recalibrate.

**Differentiated service levels.** Not every SKU deserves 98%. A common scheme is an ABC × XYZ grid: A (high value) × X (steady) SKUs get high service at little cost, C × Z (low value, lumpy) SKUs get lower targets or are made to order. In the money version, set the target by the newsvendor logic per SKU: $\alpha^\* = C_u/(C_u + C_o)$ per week of exposure, where $C_u$ is the lost margin (and the risk that the kirana switches brand) and $C_o$ is the holding cost.

#### 4.2.2 Newsvendor for seasonal packs
For a one-shot buy, take the **quantile** forecast at the critical ratio, not the mean. Estimate the spread from past festive launches (actual ÷ forecast) and check for bias. A gift pack that can be liquidated through wholesale or repacked after Diwali has a high critical ratio, so you order above the median. A perishable sweets pack with little salvage value has a critical ratio near 0.5, so you order at the median. Extensions: a second (smaller, costlier) production run mid-season, which turns it into a two-stage problem, and pricing the post-season markdown.

#### 4.2.3 Policy simulation: order-up-to and (s, S)
Formulas assume normal demand, backorders and no ordering cost. Real depots have lost sales, case packs, minimum truck loads and lumpy SKUs. So planning teams **simulate** candidate policies on historical or bootstrapped demand and plot the **service vs working-capital curve**:

```
for each SKU class and each candidate policy (weeks-of-cover B, CSL target, (s, S)):
    simulate 3-5 years of weekly demand (bootstrap actuals or a fitted distribution)
    each week: receive due orders, serve demand (lost or backordered), review, order
    record stock-out weeks, fill rate, average stock (Rs), orders placed
pick the policy on the efficient frontier that meets the service target at least cost
```

Order-up-to suits fast movers reviewed weekly. $(s, S)$ suits SKUs where each order has a real fixed cost (a truck, a production run, a handling charge), because it orders less often in larger lots.

#### 4.2.4 Production planning as an LP
A weekly or monthly **master production schedule** (part of S&OP) chooses volumes by plant, line and week to meet the demand plan at least cost. The LP decides:
- **Pre-build.** Make stock in the weeks before Diwali when lines have spare hours, and carry it.
- **Sourcing.** Which plant serves which depot each week. A cheaper-to-ship plant that is full is no use.
- **Overtime and outsourcing.** Use overtime or a contract manufacturer only when its cost is below the shadow price of capacity.

The LP also returns **shadow prices**. A line-hour worth ₹9,800 in the peak week tells you overtime at ₹6,000 an hour pays, and how much a third-party manufacturer is worth. Real changeovers depend on the sequence and need binary set-up variables (a MILP, solved with HiGHS via `scipy.optimize.milp`, CBC or a commercial solver). Exact sequencing on a line is then a separate scheduling step. The demo uses the common simplification of a fixed changeover loss per extra product on a line.

#### 4.2.5 Multi-echelon inventory and the bullwhip effect
- **Where to hold safety stock.** Demand at 20 distributors partly cancels out. Holding the buffer once at the depot needs roughly $1/\sqrt{n}$ of the stock if demand is independent (**risk pooling**), less saving if a common shock (a heat wave, a price increase) moves everyone together. Distributors then hold mainly cycle stock plus a small buffer for the short depot lead time. **Multi-echelon inventory optimisation (MEIO)** formalises this, for example with the guaranteed-service model (Graves and Willems, 2000).
- **Bullwhip.** Each echelon that forecasts from the orders of the one below, adds order-up-to adjustments and batches orders, amplifies variability. Quarter-end loading makes it much worse.
- **Fixes.** Share secondary sales (DMS) with the depot and plants and plan on them; replenish distributors from what they sold (**auto-replenishment / vendor-managed inventory**); smooth orders with a proportional controller $q_t = \hat f_t + \alpha(\text{target} - IP_t)$, $0 < \alpha < 1$; and **stop or flatten quarter-end loading** by moving targets to secondary sales.

#### Why this stack won
Each piece maps to a number finance and sales already track: working capital, fill rate, overtime, lost margin. The formulas are transparent and per-SKU, the simulations cover what the formulas miss, and LP solvers (HiGHS is open-source and in SciPy) solve plans of this size in seconds. Secondary-sales visibility from distributor management systems made the bullwhip fixes practical. None of it needs deep learning. The gains come from using the forecast error properly and from planning the whole chain together.

### 4.3 Where it's heading (2025–2026)
- **Probabilistic forecasts feeding inventory directly.** Quantile and sample-path forecasts (from global GBDT, deep models or time-series foundation models) replace "point forecast + normal error". Safety stock becomes a quantile of simulated lead-time demand.
- **Inventory optimisation by simulation and stochastic optimisation.** Solvers that optimise policy parameters for each SKU × location on simulated demand, with lost sales, case packs, truck loads and shelf life, instead of closed-form formulas.
- **Reinforcement learning for replenishment.** Tested at scale by some large retailers. Promising for multi-echelon problems with many constraints, but still harder to trust and audit than base-stock policies. The demo-style simulators are the environments these methods train in.
- **Distributor auto-replenishment.** Suggested orders for each distributor computed from secondary sales, stock and norms, pushed through the DMS or the eB2B app, with the distributor confirming. This is the practical end of the bullwhip.
- **Control towers.** Near-real-time visibility of stock, in-transit trucks and stock-out risk across plants, depots and distributors, with alerts and suggested transfers.
- **Integrated business planning.** S&OP that links the volume plan to the financial plan, with scenario planning for commodity prices, monsoon and demand shocks. LLM assistants that summarise exceptions and explain plan changes sit on top. The optimisation stays numeric.

---

## 5. Worked example

Run `python3 supply_chain_inventory.py`. The data:
- **Part 1:** one SKU (Brand A shampoo) at a depot. Daily forecast with a summer peak and a Diwali bump, around 400 cases a day. True daily error CV 0.30. Lead time from the plant is gamma-distributed, mean 10 days, sd 3. The planner sees 2 years of history and 104 past lead times. Target CSL 95%.
- **Part 2:** a Diwali gift pack. Net realisation ₹380, cost ₹210. Demand lognormal with median 1 lakh packs and $\sigma = 0.35$. Two salvage values: ₹150 (liquidate through wholesale) and ₹40 (perishable).
- **Part 3:** 30 SKUs at a depot, 8 to 2,146 cases a week, CV from 0.13 (fast movers) to 0.86 (slow, lumpy). Weekly review, 2-week lead time, lost sales. Holding cost 24% a year, ₹3,000 per order line, lost margin 30% of cost.
- **Part 4:** 2 plants, 4 lines (two single-product, two multi-product with a 10-hour weekly changeover loss), 3 product families, 3 depots, 10 weeks. Demand peaks at 1.45× the base in week 7 (Diwali). 120 regular hours and up to 24 overtime hours per line per week.
- **Part 5:** 20 distributors with 500 cases a week each (sd 100 own noise + 40 common shock), lead times 1 week (depot → distributor) and 2 weeks (factory → depot), weekly review, backorders.

All rupee values are illustrative. Actual output:

```
Part 1: safety stock for Brand A shampoo at one depot, target cycle service level 95%
  history: sd of daily sales 134 cases (includes seasonality), sd of forecast error 122 cases (CV 0.29, true 0.3)
  lead time from 104 past orders: mean 9.8 days, sd 3.0 (true 10, 3)
                                    SS days of cover  SS Rs lakh (avg)  achieved CSL  fill rate
method                                                                                         
fixed 7 days of cover                            7.0              26.1         0.973      0.996
z * sd(sales) * sqrt(L)                          1.7               6.2         0.714      0.951
z * sd(error) * sqrt(L), no LT var               1.5               5.7         0.697      0.948
z * sqrt(L sd_e^2 + f^2 sd_L^2)                  5.1              19.1         0.931      0.990
Monte Carlo (empirical)                          4.9              18.1         0.921      0.989
  at the average rate, lead-time variance is 91% of lead-time demand variance

Part 2: newsvendor for a Diwali gift pack (one order, 5-week season)
  demand ~ lognormal, median 100k packs, sigma_log 0.35; estimated from 12 past launches: sigma_log 0.38, bias ratio 1.02
  gift pack, liquidated at Rs 150: Cu = 170, Co = 60, critical ratio 0.74
                                    order k  exp profit Rs lakh  P(stock-out)  leftover k
policy                                                                                   
order = forecast mean                 106.3               146.9          0.43        14.7
mean + 20% buffer                     127.6               150.3          0.24        28.9
newsvendor (est. from 12 launches)    130.0               150.2          0.23        30.8
newsvendor (true distribution)        125.1               150.4          0.26        27.1
  perishable sweets pack, Rs 40 salvage: Cu = 170, Co = 170, critical ratio 0.50
                                    order k  exp profit Rs lakh  P(stock-out)  leftover k
policy                                                                                   
order = forecast mean                 106.3               130.7          0.43        14.7
mean + 20% buffer                     127.6               118.5          0.24        28.9
newsvendor (est. from 12 launches)    101.8               131.3          0.48        12.2
newsvendor (true distribution)        100.0               131.4          0.50        11.4

Part 3: inventory policy for 30 SKUs at a depot, weekly review, lead time 2 weeks, lost sales, 4 simulated years
  weekly demand 8-2146 cases/SKU, CV 0.13-0.86 (fast movers steady, slow movers lumpy); holding 24%/yr, order cost Rs 3000
                                  stock-out weeks  worst SKU  fill rate  SKUs < 98% fill  stock Rs lakh  weeks of cover  orders/SKU/yr  total cost Rs lakh/yr
policy                                                                                                                                                       
weeks-of-cover buffer 0.25 wk               0.217      0.284      0.949               28          106.1           0.900           52.0                  175.1
weeks-of-cover buffer 0.50 wk               0.155      0.255      0.970               27          129.3             1.1           52.0                  141.6
weeks-of-cover buffer 1.00 wk               0.087      0.202      0.989               19          182.1             1.5           52.0                  116.0
weeks-of-cover buffer 1.50 wk               0.050      0.163      0.995               13          238.8             2.0           52.0                  115.7
weeks-of-cover buffer 2.00 wk               0.032      0.144      0.998               11          296.7             2.5           52.0                  123.6
order-up-to, CSL 80.0%                      0.133      0.192      0.967               28          124.0             1.1           52.0                  139.6
order-up-to, CSL 90.0%                      0.079      0.149      0.983               23          147.4             1.3           52.0                  116.2
order-up-to, CSL 95.0%                      0.052      0.106      0.990               15          168.1             1.4           52.0                  106.3
order-up-to, CSL 98.0%                      0.028      0.067      0.996                9          192.6             1.6           52.0                  102.1
order-up-to, CSL 99.0%                      0.020      0.062      0.997                4          209.4             1.8           52.0                  102.6
(s, S), s = CSL 95%, S = s + EOQ            0.009      0.038      0.998                1          282.5             2.4           17.0                   87.0
  same SKU-weeks with a stock-out as order-up-to 95% (5.2%): weeks-of-cover needs about Rs 237 lakh of stock vs Rs 168 lakh (29% less working capital)
  same volume fill rate as order-up-to 95% (0.990): weeks-of-cover needs about Rs 196 lakh of stock vs Rs 168 lakh (14% less working capital)

Part 4: production plan, 2 plants x 4 lines x 3 products x 3 depots x 10 weeks (scipy linprog / HiGHS)
  weekly demand 124k-200k cases (Diwali peak week 7); regular capacity about 162k cases/week before overtime
  cost in Rs lakh over 10 weeks (illustrative):
                                 production  overtime  freight  holding  lost margin  total  service
plan                                                                                                
chase, nearest plant (baseline)       704.0      17.7    238.5     42.2        532.6 1535.0    0.882
chase, any plant                      801.1      11.1    317.6     42.2         23.5 1195.6    0.995
LP: pre-build + any plant             806.4      10.7    318.4     44.9        0.000 1180.4    1.000
  week by week (thousand cases):
week              1   2   3   4   5   6   7   8   9   10
demand k         131 131 138 145 159 180 200 166 131 124
LP production k  131 134 137 153 173 175 183 166 131 124
LP depot stock k  69  71  70  78  92  87  69  69  69  69
LP overtime h      0   0   0   0  41  48  67  22   0   0
baseline lost k   10  10  13  16  21  29  37  24  10   8
  shadow price of one more regular line-hour in the LP plan (Rs), top 4:
    L3 soap/det      week  7: Rs 9,785
    L2 liquids/det   week  7: Rs 9,000
    L3 soap/det      week  6: Rs 8,054
    L2 liquids/det   week  6: Rs 7,500
  LP solve time for 3 plans: 0.03 s

Part 5: multi-echelon chain, 20 distributors -> depot -> factory, 4 simulated years
  secondary demand 500 cases/week per distributor (sd 100 own + 40 common shock); lead times 1 week (depot->distributor), 2 weeks (factory->depot)
                                   var ratio primary  var ratio factory  peak/mean production  distributor stock wks  depot stock wks  distributor fill  distributor stock-out wks  depot stock-out wks
policy                                                                                                                                                                                                 
MA(4) order-up-to                               2.47              10.75                  1.77                  0.519            0.304             0.986                      0.089                0.192
MA(4) + quarter-end loading                    14.12              48.22                  3.08                  0.640            0.443             0.989                      0.069                0.370
secondary-based, smoothed (a=0.3)              0.436              0.463                  1.16                  0.516            0.267             0.989                      0.074                0.077
  theory for one MA(4) order-up-to stage with lead time + review 2 weeks (Chen et al. 2000): ratio = 1 + 2L/p + 2L^2/p^2 = 2.50
  risk pooling: safety stock (cases) for a 2-week exposure at 95% CSL
                                  SS at 20 distributors  SS pooled at depot  saving
demand correlation                                                                 
independent (no common shock)                     4,652               1,040    0.78
with common shock (as simulated)                  5,011               2,132    0.57

Total runtime 0.5 s
```

### How to read it
- **Safety stock: the lead-time term dominates.** Here 91% of the variance of lead-time demand comes from the variable lead time, not from forecast error. The two formulas that drop it hold only 1.5–1.7 days of stock and achieve a CSL of 70%, against a 95% target. The full formula holds 5.1 days and reaches 93%. The Monte Carlo method reaches 92%.
- **Why not exactly 95%?** The lead time is right-skewed (gamma), so the normal approximation slightly under-covers the tail, and the mean lead time was estimated at 9.8 days against a true 10. Safety stock is only as good as its inputs. That is why teams back-test achieved service every quarter and recalibrate $z$.
- **The rule of thumb is not "safe", just unmeasured.** Seven days of cover gives 97% CSL here, but costs ₹26 lakh against ₹19 lakh for the formula. For a SKU with a steadier lead time it would waste more. For one with a longer, more variable lead time it would stock out. Using the spread of **sales** instead of forecast **error** makes little difference in this example, because seasonality is mild. For a strongly seasonal SKU it would overstate the buffer.
- **Newsvendor: the salvage value changes the answer.** For the gift pack that can be liquidated at ₹150, the critical ratio is 0.74. The optimal order is 1.25 lakh packs, 18% above the mean forecast, and earns ₹3.5 lakh more than ordering the mean. For the perishable pack (salvage ₹40) the ratio is 0.50, the optimal order is the median (1.0 lakh), and the "mean + 20%" habit that happened to work for the gift pack now loses ₹12.9 lakh. The same buffer rule is right for one product and wrong for the other.
- **Estimating the spread from 12 past launches** gives $\sigma = 0.38$ instead of 0.35. The resulting orders are within 4% of the optimum and lose almost nothing (₹0.1–0.2 lakh). The newsvendor profit curve is flat near its peak, so a rough quantile beats a precise mean.
- **Policies: weeks of cover misallocates stock.** It gives every SKU the same buffer in weeks. Steady fast movers get more than they need and lumpy slow movers get too little: even with a 2-week buffer, the worst SKU is out of stock 14% of weeks. Order-up-to sizes each buffer from that SKU's own variability. At the same share of stock-out weeks it needs **29% less working capital** (₹168 vs ₹237 lakh). At the same volume fill rate it needs 14% less. The gap is smaller on fill rate because weeks-of-cover's stock-outs fall on slow SKUs that carry little volume.
- **Choosing the service level is a cost question.** Total cost (holding + ordering + lost margin) is lowest around a 98% CSL for this portfolio (₹102 lakh a year). Above that, extra stock costs more than the margin it saves.
- **(s, S) cuts ordering cost.** With ₹3,000 per order line, ordering every week costs ₹47 lakh a year across 30 SKUs. (s, S) with an EOQ lot orders 17 times a year per SKU instead of 52. It holds more stock (₹283 lakh) but has the lowest total cost (₹87 lakh a year), and its larger lots also give it fewer stock-outs.
- **Production LP: flexible sourcing is the big win, pre-build the finishing touch.** Serving each depot only from its nearest plant loses 12% of demand (₹533 lakh of margin) because plant P1's lines cannot make enough for North and East. Letting any plant serve any depot recovers almost all of it at higher freight. Adding pre-build lets the LP make extra stock in weeks 2–5 (depot stock rises from 69k to 92k cases), run overtime in weeks 5–8, and serve 100% of demand for ₹15 lakh less than chase.
- **Shadow prices.** In the Diwali week, one more regular hour on line L3 is worth ₹9,785, above the ₹6,000 overtime cost, which is why overtime is maxed out. The shadow price is what you could pay a contract manufacturer for an hour of equivalent output.
- **Bullwhip.** With a 4-week moving-average order-up-to policy, distributor orders (primary sales) have 2.47 times the variance of consumer demand, matching Chen et al.'s 2.50. The depot forecasts from those orders and amplifies again: factory orders have 10.75 times the variance. Quarter-end loading (1.5 weeks of extra stock pushed in the last two weeks of each quarter) raises the ratios to 14 and 48. The factory's peak week becomes 3.1 times its average, and the depot is out of stock in 37% of weeks, because its own forecast keeps chasing the loading spikes.
- **The fix.** Planning the depot on **secondary sales** and smoothing orders ($\alpha = 0.3$) brings both ratios below 1 (0.44 and 0.46), with the same distributor stock and service and fewer depot stock-outs (8% of weeks). Primary sales become nearly as smooth as consumer demand.
- **Risk pooling.** Holding the 2-week buffer once at the depot instead of at each of 20 distributors needs 78% less safety stock if demand is independent, and 57% less with the common shock in this data. Correlated demand (a heat wave, a price change) reduces, but does not remove, the pooling benefit.

---

## 6. Evaluation

### 6.1 Offline
| Problem | Check | How |
|---|---|---|
| Safety stock | achieved vs target CSL | replay the last 4–8 quarters with the policy; count cycles (or SKU-weeks) with a stock-out; reliability plot of target vs achieved by SKU class |
| Safety stock | input quality | forecast error at the lead-time lag, bias, lead-time distribution per lane and month |
| Newsvendor | expected profit, leftover %, stock-out probability | back-test on past festive seasons using the forecast made at order time, not the final one |
| Policies | service vs working capital frontier | simulate on bootstrapped or historical demand with lost sales, case packs and truck minimums |
| Production plan | cost, service, feasibility | re-run past months with actual demand; compare with what was actually done; check line utilisation and overtime realism |
| Bullwhip | variance ratios per echelon | $\operatorname{Var}$(orders) / $\operatorname{Var}$(secondary) and $\operatorname{Var}$(production) / $\operatorname{Var}$(secondary), monthly and by quarter-end vs other weeks |

### 6.2 In market
- **Pilot a stock-norm change in a few depots or distributors.** Compare fill rate, stock-out days, inventory days and write-offs against similar depots over 2–3 months (matched comparison or difference-in-differences; [../../ml-coding/15_ab_testing/](../../ml-coding/15_ab_testing/) covers the basics).
- **Auto-replenishment pilots.** Switch a random subset of distributors to suggested orders. Track their stock days, outlet fill rate, the share of suggested orders accepted, and secondary sales (lost sales from stock-outs should fall).
- **Plan adherence.** Compare the production plan with what was made. A plan the plant cannot follow is not a good plan, however cheap the LP says it is.

### 6.3 Why offline and online disagree
- **Lost sales are invisible.** When a depot is out of stock, the distributor orders a competitor's product or nothing. Historical demand is censored, so simulations understate true demand and service.
- **Behaviour changes.** When distributors see high fill rates they order less buffer, and stock moves up the chain. When they expect shortages before Diwali they over-order (shortage gaming).
- **Lead times change.** Truck shortages, monsoon and festive traffic make lead times longer and more variable exactly when demand peaks.
- **Plans meet the shop floor.** Changeovers take longer than the master data says, breakdowns happen, and raw or packing material arrives late.
- **Incentives.** Sales targets on primary volume restart loading even after a planning fix. The bullwhip is partly an incentive problem.

---

## 7. Production notes
- **Cadence.** Safety stock and norms recalculated monthly per SKU × location. Replenishment daily or weekly. Production plan weekly with a frozen window of 1–2 weeks (to stop the plant changing plans every day). Network and stock-holding decisions yearly.
- **Granularity.** SKU × depot is the core grain. Distributors are often handled by class (big urban, small rural) with standard norms, plus auto-replenishment where DMS data is clean.
- **Segment the portfolio.** ABC × XYZ classes with different service targets and policies: order-up-to for fast movers, (s, S) for slow ones, make-to-order or central stocking for the long tail.
- **Guardrails on the output.** Minimum and maximum days of cover per SKU, case-pack and truck rounding, shelf-life limits (no more stock than can be sold before expiry), and a cap on week-to-week plan changes.
- **Explainability.** Show the planner why the norm changed: "lead time to Guwahati became more variable" or "forecast error fell after the new model". Planners override what they don't understand.
- **Solver choice.** HiGHS (open-source, in SciPy) handles LPs and MILPs of this size. National plans with thousands of SKUs and set-up variables need a commercial solver or decomposition, and a time limit with a "good enough" gap.
- **Monitoring.** Achieved vs target service by class, inventory days by echelon, write-offs, plan adherence, overtime hours, bullwhip ratios, and a weekly exception list (projected stock-outs and excess stock).

---

## 8. Pitfalls

| Pitfall | Why it hurts | Fix |
|---|---|---|
| Safety stock from the spread of sales | seasonality and promo spikes are predictable; buffering them wastes stock (or under-buffers if sales are smooth but the forecast is poor) | use forecast error at the lead-time lag |
| Ignoring lead-time variance | the term can dominate; CSL far below target (70% vs 95% in the demo) | measure actual lead times per lane and season; include $\hat f^2\sigma_L^2$ or simulate |
| Same weeks of cover for every SKU | overstocks steady fast movers, understocks lumpy slow movers | per-SKU buffers from variability; ABC × XYZ targets |
| Confusing CSL and fill rate | a 95% CSL can mean 99% fill (or less) depending on order size; targets get misread | state which one; simulate both |
| Ordering a seasonal pack at the mean forecast | ignores the cost asymmetry; wrong in either direction | newsvendor quantile from the salvage value |
| Forecast bias treated as noise | biased low forecasts need more stock than any formula gives | track and correct bias separately (tracking signal) |
| Safety stock from censored sales | stock-out days look like low demand; buffers too small | mask or impute stock-out days |
| Planning the depot on distributor orders | inherits loading and batching; bullwhip | plan on secondary sales from the DMS |
| Quarter-end loading | spikes and dips at the factory, overtime then idle lines, stock-outs | secondary-based targets and auto-replenishment |
| Chase plans for a festive peak | lost sales or expensive overtime in the peak weeks | LP with pre-build; read the shadow prices |
| LP plans the plant can't follow | ignores real changeover times, crew limits, material availability | add the binding constraints; freeze the near term; check plan adherence |
| Pooling assumed with correlated demand | promised savings do not appear | estimate correlation; common shocks reduce pooling |

---

## 9. Interview questions

**1. How do you set safety stock for a SKU at a depot?**
Measure the forecast error at the lead-time lag and the actual lead-time distribution. Then $SS = z\sqrt{\mu_L\sigma_e^2 + \hat f^2\sigma_L^2}$ with $z$ from the target cycle service level. If errors are skewed or lead times have a long tail, simulate lead-time demand from empirical errors and lead times and take the quantile. Back-test the achieved service.

**2. Why use forecast error and not the standard deviation of sales?**
Variation the forecast already predicts (seasonality, promotions, Diwali) does not need a buffer. Only the part you cannot predict does. Sales spread can be larger or smaller than forecast error, so it gives the wrong buffer in either direction.

**3. Lead time goes from 10 ± 1 to 10 ± 3 days during the monsoon. What happens to safety stock?**
The lead-time term $\hat f^2\sigma_L^2$ rises nine-fold. In the demo, with $\sigma_L = 3$ days, it is 91% of lead-time demand variance, and ignoring it gives 70% CSL against a 95% target. Raise seasonal norms for monsoon-affected lanes, or reduce the variance (dedicated transporters, buffer at a closer depot).

**4. CSL vs fill rate: what's the difference?**
CSL is the probability of no stock-out in a replenishment cycle. Fill rate is the share of demand served from stock. A 90% CSL can still give a 98% fill rate if stock-outs are short. Sales teams usually care about fill rate; formulas usually target CSL.

**5. How many Diwali gift packs should we make?**
Newsvendor: $q^\* = F^{-1}(C_u/(C_u + C_o))$ with $C_u = p - c$ and $C_o = c - v$. Take the distribution from past festive launches (actual ÷ forecast). With a ₹150 salvage, the ratio is 0.74 and you order 18% above the mean forecast. With a ₹40 salvage, the ratio is 0.50 and you order the median.

**6. The planning head says "keep 3 weeks of cover for everything". What do you say?**
It overstocks steady SKUs and understocks lumpy ones. Simulate it against order-up-to with per-SKU buffers on the service vs working-capital curve. In the demo, for the same stock-out rate, the per-SKU policy needs 29% less stock. Keep weeks of cover as a reporting unit, not as the policy.

**7. When would you use (s, S) instead of order-up-to?**
When each order has a real fixed cost (truck, production set-up, handling) or minimum lot. (s, S) orders less often in larger lots. In the demo, with ₹3,000 per order line, it cuts orders from 52 to 17 a year per SKU and has the lowest total cost despite holding more stock.

**8. Formulate the production plan for Diwali as an LP.**
Variables: production by line, product and week; overtime; shipments plant → depot; depot inventory; lost sales. Minimise production + overtime + freight + holding + lost margin, subject to line hours (minus changeover loss) plus overtime, plant flow balance, depot inventory balance and a safety stock floor. The LP pre-builds before the peak and chooses sourcing. Set-up decisions need binaries (MILP).

**9. What is a shadow price, and how would you use it?**
The dual value of a constraint: how much the optimal cost falls with one more unit of the resource. In the demo, a line-hour in the Diwali week is worth about ₹9,800. If a contract manufacturer or overtime costs less than that per equivalent hour, use it. Shadow prices also show which line to debottleneck first.

**10. What is the bullwhip effect, and why is it worse in FMCG?**
Order variability grows at each step up the chain because each echelon forecasts from the orders below and over-reacts. Causes: demand signal processing, order batching, price promotions (forward buying), shortage gaming (Lee, Padmanabhan and Whang, 1997). In FMCG, quarter-end primary loading adds a strong cause. In the demo, factory order variance is 10.8× consumer demand without loading and 48× with it.

**11. How would you reduce it?**
Plan the depot and factory on secondary sales, not distributor orders. Auto-replenish distributors from their sales. Smooth orders with a proportional controller. Move sales targets toward secondary sales so loading stops. Cut lead times and order batching. In the demo the secondary-based smoothed policy brings the ratios below 1 with the same distributor stock and service.

**12. Where should safety stock sit: at 20 distributors or at the depot?**
Pooling at the depot needs much less stock because independent demands partly cancel ($\sqrt{n}$ effect): 78% less in the demo, 57% with a common shock. But the depot is further from the outlet, so distributors still need cycle stock and a small buffer. Multi-echelon optimisation (for example the guaranteed-service model) sets both levels jointly.

---

## 10. References
- Silver, E. A., Pyke, D. F. and Thomas, D. J. *Inventory and Production Management in Supply Chains.* CRC Press, 4th ed., 2017.
- Nahmias, S. and Olsen, T. L. *Production and Operations Analysis.* Waveland Press, 7th ed., 2015.
- Chopra, S. and Meindl, P. *Supply Chain Management: Strategy, Planning, and Operation.* Pearson, 6th ed., 2016.
- Zipkin, P. H. *Foundations of Inventory Management.* McGraw-Hill, 2000.
- Arrow, K. J., Harris, T. and Marschak, J. "Optimal Inventory Policy." *Econometrica*, 1951 (the newsvendor and its critical ratio).
- Scarf, H. "The Optimality of (S, s) Policies in the Dynamic Inventory Problem." In *Mathematical Methods in the Social Sciences*, Stanford University Press, 1960.
- Lee, H. L., Padmanabhan, V. and Whang, S. "Information Distortion in a Supply Chain: The Bullwhip Effect." *Management Science*, 1997.
- Chen, F., Drezner, Z., Ryan, J. K. and Simchi-Levi, D. "Quantifying the Bullwhip Effect in a Simple Supply Chain: The Impact of Forecasting, Lead Times, and Information." *Management Science*, 2000.
- Disney, S. M. and Towill, D. R. "On the bullwhip and inventory variance produced by an ordering policy." *Omega*, 2003 (proportional order-up-to smoothing).
- Eppen, G. D. "Effects of Centralization on Expected Costs in a Multi-Location Newsboy Problem." *Management Science*, 1979 (risk pooling).
- Clark, A. J. and Scarf, H. "Optimal Policies for a Multi-Echelon Inventory Problem." *Management Science*, 1960.
- Graves, S. C. and Willems, S. P. "Optimizing Strategic Safety Stock Placement in Supply Chains." *Manufacturing & Service Operations Management*, 2000 (guaranteed-service model).
- Huangfu, Q. and Hall, J. A. J. "Parallelizing the dual revised simplex method." *Mathematical Programming Computation*, 2018 (HiGHS, the solver behind `scipy.optimize.linprog`).
- SciPy `optimize.linprog` and `optimize.milp` documentation: https://docs.scipy.org/doc/scipy/reference/optimize.html
