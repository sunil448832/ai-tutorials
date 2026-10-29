# 16 · Dynamic Programming

## Common-sense idea

DP is recursion with a **whiteboard**: you write down the answer to each sub-question so you never solve
it twice. The entire skill is **naming the sub-question** precisely — "`dp[i]` = the answer for the first
`i` items" or "… ending at `i`" — and then asking **"what was the last decision?"** The recurrence is a
max / min / sum over the possible last decisions.

## The recipe (do these five every time, in words, before code)

1. **State** — what must I know to finish from here? (index `i`; maybe a capacity `j`; maybe a flag "holding").
2. **Transition** — enumerate the *last* choice; combine with max/min/sum.
3. **Base** — the empty problem.
4. **Order** — compute smaller states first (or just memoise top-down with `@lru_cache`).
5. **Answer** — which state holds it? (often `dp[n]`; sometimes `max(dp)`).

Top-down with `functools.lru_cache` is always acceptable in an interview; convert to bottom-up only if
asked about space.

## The invariant

> Every `dp[state]` is the **exact** answer to its sub-question, computed only from states already final.

---

## Base 1 — 1-D "take or skip": [House Robber](https://leetcode.com/problems/house-robber/)

`dp[i]` = best loot from the first `i` houses. Last decision: skip house `i` (`dp[i−1]`) or take it (`dp[i−2] + a[i]`).

```python
def rob(a):
    prev2 = prev1 = 0                      # dp[i-2], dp[i-1]
    for x in a:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1
```

**Complexity:** O(n) time · O(1) space.

| Twist | Change |
|---|---|
| [Climbing Stairs](https://leetcode.com/problems/climbing-stairs/) / [Fibonacci](https://leetcode.com/problems/fibonacci-number/) | `dp[i] = dp[i-1] + dp[i-2]` (count, not max) |
| [Min Cost Climbing Stairs](https://leetcode.com/problems/min-cost-climbing-stairs/) | `dp[i] = cost[i] + min(dp[i-1], dp[i-2])` |
| [House Robber II](https://leetcode.com/problems/house-robber-ii/) (circle) | `max(rob(a[1:]), rob(a[:-1]))` |
| **[House Robber III](https://leetcode.com/problems/house-robber-iii/) ★ (tree)** | same two states returned per node → [09](09-tree.md) |
| [Delete and Earn](https://leetcode.com/problems/delete-and-earn/) | bucket by value → House Robber over values |
| [Decode Ways](https://leetcode.com/problems/decode-ways/) | `dp[i] = dp[i-1]·[s[i-1] != '0'] + dp[i-2]·[10 ≤ s[i-2:i] ≤ 26]` |
| [Paint House](https://leetcode.com/problems/paint-house/) / [Paint Fence](https://leetcode.com/problems/paint-fence/) | state includes the last colour |
| [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) (Kadane) | `dp[i] = max(a[i], dp[i-1] + a[i])` → [05](05-kadane-and-voting.md) |

## Base 2 — 1-D unbounded choices, minimise: [Coin Change](https://leetcode.com/problems/coin-change/)

`dp[a]` = fewest coins for amount `a`. Last decision: which coin was added last → `1 + min(dp[a − c])`.

```python
def coin_change(coins, amount):
    INF = float('inf'); dp = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and dp[a - c] + 1 < dp[a]: dp[a] = dp[a - c] + 1
    return -1 if dp[amount] == INF else dp[amount]
```

**Complexity:** O(amount · len(coins)) time · O(amount) space.

| Twist | Change |
|---|---|
| [Coin Change II](https://leetcode.com/problems/coin-change-ii/) (count **combinations**) | coins **outer**, amounts inner ascending → order of coins doesn't matter |
| [Combination Sum IV](https://leetcode.com/problems/combination-sum-iv/) (count **permutations**) | amounts outer, coins inner |
| [Perfect Squares](https://leetcode.com/problems/perfect-squares/) | coins = squares |
| [Word Break](https://leetcode.com/problems/word-break/) | `dp[i] = any(dp[j] and s[j:i] in words)` |
| [Integer Break](https://leetcode.com/problems/integer-break/) | `dp[n] = max(j·(n-j), j·dp[n-j])` |
| [Minimum Cost For Tickets](https://leetcode.com/problems/minimum-cost-for-tickets/) | last ticket bought covers 1/7/30 days |

Why loop order matters (coins outer = combinations): each coin type is "offered" once, so `{1,2}` and `{2,1}` can't both form.

## Base 3 — 1-D "ending at i": [Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/)

`dp[i]` = LIS ending at `i` = `1 + max(dp[j] for j < i if a[j] < a[i])`. O(n²).

The O(n log n) version keeps `tails[k]` = smallest possible tail of an increasing subsequence of length `k+1`;
each `x` either extends the longest or lowers some tail (`bisect_left`).

```python
def length_of_lis(a):
    tails = []
    for x in a:
        i = bisect.bisect_left(tails, x)
        if i == len(tails): tails.append(x)
        else: tails[i] = x
    return len(tails)
```

**Complexity:** O(n log n) time — one binary search per element · O(n) space for `tails`.

| Twist | Change |
|---|---|
| [Number of LIS](https://leetcode.com/problems/number-of-longest-increasing-subsequence/) | carry `(length, count)` per `i` |
| [Longest Arithmetic](https://leetcode.com/problems/longest-arithmetic-subsequence/) / [Longest Divisible Subset](https://leetcode.com/problems/largest-divisible-subset/) | condition on `a[j]` vs `a[i]` changes |
| [Russian Doll Envelopes](https://leetcode.com/problems/russian-doll-envelopes/) | sort by width asc, height **desc**, then LIS on heights |
| [Maximum Length of Pair Chain](https://leetcode.com/problems/maximum-length-of-pair-chain/) | sort + LIS (or greedy) |
| [Longest String Chain](https://leetcode.com/problems/longest-string-chain/) | `dp[word] = 1 + max(dp[word minus one char])` |

## Base 4 — 2-D, two sequences: [Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/)

`dp[i][j]` = LCS of `a[:i]` and `b[:j]`. Last decision: if the last chars match, use them (`1 + dp[i-1][j-1]`);
else drop one of them (`max(dp[i-1][j], dp[i][j-1])`).

```python
def lcs(a, b):
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if a[i-1] == b[j-1] else max(dp[i-1][j], dp[i][j-1])
    return dp[m][n]
```

**Complexity:** O(m·n) time · O(m·n) space (two rows bring it down to O(min(m, n))).

| Twist | Change |
|---|---|
| [Edit Distance](https://leetcode.com/problems/edit-distance/) | match → diagonal; else `1 + min(replace=diag, delete=up, insert=left)`; base `dp[i][0]=i`, `dp[0][j]=j` |
| [Longest Palindromic Subsequence](https://leetcode.com/problems/longest-palindromic-subsequence/) | `LCS(s, s[::-1])` |
| [Delete Operation for Two Strings](https://leetcode.com/problems/delete-operation-for-two-strings/) / [Min ASCII Delete Sum](https://leetcode.com/problems/minimum-ascii-delete-sum-for-two-strings/) | `m + n − 2·LCS` |
| [Uncrossed Lines](https://leetcode.com/problems/uncrossed-lines/) | literally LCS |
| [Distinct Subsequences](https://leetcode.com/problems/distinct-subsequences/) | match → `dp[i-1][j-1] + dp[i-1][j]`; else `dp[i-1][j]` |
| [Interleaving String](https://leetcode.com/problems/interleaving-string/) | `dp[i][j]` = can `s1[:i]`, `s2[:j]` form `s3[:i+j]` |
| [Longest Common **Substring**](https://leetcode.com/problems/maximum-length-of-repeated-subarray/) | mismatch resets to 0; answer = max over the grid |
| [Shortest Common Supersequence](https://leetcode.com/problems/shortest-common-supersequence/) | `m + n − LCS`, reconstruct from the table |
| [Regular Expression](https://leetcode.com/problems/regular-expression-matching/) / [Wildcard Matching](https://leetcode.com/problems/wildcard-matching/) | `*` branches: match zero (`dp[i][j-2]`) or one more (`dp[i-1][j]`) |

## Base 5 — 2-D grid paths: [Unique Paths](https://leetcode.com/problems/unique-paths/)

`dp[r][c]` = ways to reach `(r,c)` = `dp[r-1][c] + dp[r][c-1]` (last step came from above or from the left).

```python
def unique_paths(m, n):
    row = [1] * n
    for _ in range(1, m):
        for c in range(1, n): row[c] += row[c - 1]     # row[c] (above) + row[c-1] (left)
    return row[-1]
```

**Complexity:** O(m·n) time · O(n) space — one rolling row.

| Twist | Change |
|---|---|
| [Unique Paths II](https://leetcode.com/problems/unique-paths-ii/) | obstacle → 0 |
| [Minimum Path Sum](https://leetcode.com/problems/minimum-path-sum/) | `cell + min(up, left)` |
| [Minimum Falling Path Sum](https://leetcode.com/problems/minimum-falling-path-sum/) / [Triangle](https://leetcode.com/problems/triangle/) | three parents |
| [Maximal Square](https://leetcode.com/problems/maximal-square/) | `dp = 1 + min(up, left, diag)` if cell is 1 |
| [Dungeon Game](https://leetcode.com/problems/dungeon-game/) | compute **backwards** from the princess |
| [Cherry Pickup](https://leetcode.com/problems/cherry-pickup/) | two walkers at once: state `(step, c1, c2)` |

## Base 6 — 0/1 knapsack: [Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/)

`dp[s]` = can some subset of the items seen so far sum to `s`. For each item, update `s` **downward** so
the item is used at most once (`dp[s − x]` still refers to "without this item").

```python
def can_partition(nums):
    total = sum(nums)
    if total % 2: return False
    target = total // 2; dp = [True] + [False] * target
    for x in nums:
        for s in range(target, x - 1, -1):          # downward = 0/1; upward would be unbounded
            dp[s] = dp[s] or dp[s - x]
    return dp[target]
```

**Complexity:** O(n · target) time, target = sum/2 · O(target) space.

| Twist | Change |
|---|---|
| [Target Sum](https://leetcode.com/problems/target-sum/) (count ± assignments) | subset with sum `(total + S) / 2`; count instead of bool |
| [Last Stone Weight II](https://leetcode.com/problems/last-stone-weight-ii/) | minimise `total − 2·s` over reachable `s ≤ total/2` |
| 0/1 Knapsack (values + weights) | `dp[cap] = max(dp[cap], dp[cap − w] + v)` |
| [Ones and Zeroes](https://leetcode.com/problems/ones-and-zeroes/) | 2-D capacity `(zeros, ones)`, both downward |
| [Coin Change](https://leetcode.com/problems/coin-change/) (unbounded) | iterate capacity **upward** |
| [Partition to K Equal Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/) | bitmask DP or backtracking |

## Base 7 — Interval DP: [Burst Balloons](https://leetcode.com/problems/burst-balloons/)

`dp[l][r]` = best for the open interval `(l, r)`. Decide which balloon `k` is burst **last** (so its
neighbours are the fixed `l` and `r`): `nums[l]·nums[k]·nums[r] + dp[l][k] + dp[k][r]`. Fill by increasing length.

```python
def max_coins(nums):
    a = [1] + nums + [1]; n = len(a)
    dp = [[0] * n for _ in range(n)]
    for length in range(2, n):
        for l in range(0, n - length):
            r = l + length
            dp[l][r] = max(a[l] * a[k] * a[r] + dp[l][k] + dp[k][r] for k in range(l + 1, r))
    return dp[0][n - 1]
```

**Complexity:** O(n³) time — O(n²) intervals, each tries O(n) last balloons · O(n²) space.

Family: Matrix Chain Multiplication, Minimum Cost to Cut a Stick, Strange Printer, Palindrome Partitioning II,
Minimum Score Triangulation, Stone Game (and the "two players take from ends" games).

## Base 8 — State-machine DP: [Stock with Cooldown](https://leetcode.com/problems/best-time-to-buy-and-sell-stock-with-cooldown/)

States per day: `hold` (own a share), `sold` (sold today), `rest` (free, didn't sell today).

```python
def max_profit_cooldown(p):
    hold, sold, rest = float('-inf'), 0, 0
    for x in p:
        hold, sold, rest = max(hold, rest - x), hold + x, max(rest, sold)
    return max(sold, rest)
```

**Complexity:** O(n) time · O(1) space.

Family: Stock with Transaction Fee (`hold, free`), Stock III / IV (add a transaction count dimension),
Paint House (state = last colour), Wiggle Subsequence (`up, down`).

## Base 9 — Bitmask DP (rarer)

State = `(mask of used items, current position)`: [Shortest Path Visiting All Nodes](https://leetcode.com/problems/shortest-path-visiting-all-nodes/), [Partition to K Equal
Sum Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/), [Can I Win](https://leetcode.com/problems/can-i-win/), Travelling Salesman. `n ≤ ~20` is the giveaway.

## Memoised recursion template

```python
from functools import lru_cache
def min_items_to_reach(a, target):             # fewest items (each used once) summing to target
    n = len(a)
    @lru_cache(maxsize=None)
    def f(i, remaining):
        if remaining == 0: return 0                                # base: done
        if i == n: return float('inf')                             # base: ran out of items
        best = f(i + 1, remaining)                                 # skip item i
        if a[i] <= remaining: best = min(best, 1 + f(i + 1, remaining - a[i]))   # take item i
        return best
    return f(0, target)
```

**Complexity:** O(n · target) time and space — that many distinct `(i, remaining)` states, each O(1) work.

Write the recursion first, exactly as you'd explain it; the cache turns it into DP.

## Recall triggers

* "number of ways", "minimum cost", "maximum value", "is it possible", "longest/shortest subsequence" → DP.
* Two strings / arrays → 2-D grid DP (`i`, `j` prefixes).
* Capacity / target sum / subset → knapsack (direction of the inner loop = 0/1 vs unbounded).
* "burst / remove / merge in some order, what's the best" → interval DP with "last operation".
* Buy/sell/cooldown/fee → state machine.
* "list all" → backtracking, not DP.

## Pitfalls

* Mis-naming the state ("first i" vs "ending at i") and then the answer is in the wrong cell.
* Knapsack inner-loop direction.
* Coin Change II loop order (combinations vs permutations).
* Forgetting an `INF` sentinel means "impossible", then returning it as a real answer.
