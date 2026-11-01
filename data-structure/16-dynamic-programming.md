# 16 · Dynamic Programming

## Common-sense idea

DP is recursion with a **whiteboard**: you write down the answer to each sub-question so you never solve
it twice. The entire skill is **naming the sub-question** precisely — "`f(i)` = the answer for the first
`i` items" or "… ending at `i`" — and then asking **"what was the last decision?"** The recurrence is a
max / min / sum over the possible last decisions.

**Write the recursion first, always.** It is the one pattern that covers every problem below: a function
`f(state)`, a base case, and a `return` that tries every last decision. `@cache` turns it into DP. The
bottom-up loop is not a new idea to memorise — it is the *same* recursion with the calls replaced by table
lookups, filled in an order you can read off the calls (see [Recursion → bottom-up](#recursion--bottom-up-a-mechanical-conversion)).

## The recipe (do these five every time, in words, before code)

1. **State** — the arguments of `f`: what must I know to finish from here? (index `i`; maybe a capacity `j`; maybe a flag "holding").
2. **Transition** — the `return` line: enumerate the *last* choice; combine with max/min/sum.
3. **Base** — the `if ...: return` lines: the empty problem.
4. **Order** — nothing to do top-down; `@cache` handles it. Bottom-up: compute the states `f` calls before `f` itself.
5. **Answer** — the top-level call (often `f(n)`; sometimes `max(f(i) for i ...)`).

Top-down with `@cache` is always acceptable in an interview; convert to bottom-up only if asked about
space or if recursion would go too deep.

```python
from functools import cache        # Python 3.9+; lru_cache(maxsize=None) on older versions
import sys
sys.setrecursionlimit(10**5)       # default is 1000; f(n) with n in the thousands needs more
```

## The invariant

> Every `f(state)` / `dp[state]` is the **exact** answer to its sub-question, computed only from states already final.

In the twist tables below, recurrences are written as `dp[...]`. Read `dp[x]` as `f(x)` and each row is the recursion.

---

## Base 1 — 1-D "take or skip": [House Robber](https://leetcode.com/problems/house-robber/)

`f(i)` = best loot from the first `i` houses. Last decision: skip house `i` (`f(i−1)`) or rob it (`f(i−2) + a[i−1]`).

**Recursive:**

```python
def rob(a):
    @cache
    def f(i):                                  # best loot from the first i houses
        if i <= 0: return 0
        return max(f(i - 1), f(i - 2) + a[i - 1])   # skip the last house, or rob it
    return f(len(a))
```

**Bottom-up:** `f(i)` only reads `f(i−1)` and `f(i−2)`, so two variables are enough.

```python
def rob(a):
    prev2 = prev1 = 0                      # dp[i-2], dp[i-1]
    for x in a:
        prev2, prev1 = prev1, max(prev1, prev2 + x)
    return prev1
```

**Complexity:** O(n) time · O(n) space recursive (cache + stack), O(1) bottom-up.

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

`f(a)` = fewest coins for amount `a`. Last decision: which coin was added last → `1 + min(f(a − c))`.

**Recursive:**

```python
def coin_change(coins, amount):
    INF = float('inf')
    @cache
    def f(a):                                  # fewest coins that make amount a
        if a == 0: return 0
        return min((f(a - c) + 1 for c in coins if c <= a), default=INF)   # try each last coin
    ans = f(amount)
    return -1 if ans == INF else ans
```

**Bottom-up:** `f(a)` calls smaller amounts, so fill `a` upward.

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

**Why loop order matters — read it off the recursion.** Permutations: `f(a) = sum(f(a − c) for c in coins)`
— any coin can come last, so `{1,2}` and `{2,1}` are counted separately. Combinations need the coin index in the state so
coins are used in a fixed order:

```python
def change(amount, coins):                     # Coin Change II
    @cache
    def f(i, a):                               # ways to make a using only coins[i:]
        if a == 0: return 1
        if i == len(coins) or a < 0: return 0
        return f(i + 1, a) + f(i, a - coins[i])     # never use coin i again, or use one more of it
    return f(0, amount)
```

The bottom-up "coins outer" loop is exactly this `i` dimension, compressed to one row.

## Base 3 — 1-D "ending at i": [Longest Increasing Subsequence](https://leetcode.com/problems/longest-increasing-subsequence/)

`f(i)` = LIS ending at `i` = `1 + max(f(j) for j < i if a[j] < a[i])`. O(n²).

**Recursive:**

```python
def length_of_lis(a):
    @cache
    def f(i):                                  # longest increasing subsequence that ends at a[i]
        return 1 + max((f(j) for j in range(i) if a[j] < a[i]), default=0)
    return max((f(i) for i in range(len(a))), default=0)    # the answer can end anywhere
```

The O(n log n) version below is a greedy trick, not a translation of the recursion — learn the O(n²)
recursion for the pattern and this one as a separate fact. It keeps `tails[k]` = smallest possible tail of an
increasing subsequence of length `k+1`; each `x` either extends the longest or lowers some tail (`bisect_left`).

```python
def length_of_lis(a):
    tails = []
    for x in a:
        i = bisect.bisect_left(tails, x)
        if i == len(tails): tails.append(x)
        else: tails[i] = x
    return len(tails)
```

**Complexity:** O(n²) recursive · O(n log n) time with `tails` — one binary search per element · O(n) space.

| Twist | Change |
|---|---|
| [Number of LIS](https://leetcode.com/problems/number-of-longest-increasing-subsequence/) | carry `(length, count)` per `i` |
| [Longest Arithmetic](https://leetcode.com/problems/longest-arithmetic-subsequence/) / [Longest Divisible Subset](https://leetcode.com/problems/largest-divisible-subset/) | condition on `a[j]` vs `a[i]` changes |
| [Russian Doll Envelopes](https://leetcode.com/problems/russian-doll-envelopes/) | sort by width asc, height **desc**, then LIS on heights |
| [Maximum Length of Pair Chain](https://leetcode.com/problems/maximum-length-of-pair-chain/) | sort + LIS (or greedy) |
| [Longest String Chain](https://leetcode.com/problems/longest-string-chain/) | `dp[word] = 1 + max(dp[word minus one char])` |

## Base 4 — 2-D, two sequences: [Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/)

`f(i, j)` = LCS of `a[:i]` and `b[:j]`. Last decision: if the last chars match, use them (`1 + f(i-1, j-1)`);
else drop one of them (`max(f(i-1, j), f(i, j-1))`).

**Recursive:**

```python
def lcs(a, b):
    @cache
    def f(i, j):                               # LCS of a[:i] and b[:j]
        if i == 0 or j == 0: return 0
        if a[i-1] == b[j-1]: return 1 + f(i-1, j-1)
        return max(f(i-1, j), f(i, j-1))       # drop the last char of a, or of b
    return f(len(a), len(b))
```

**Bottom-up:** same lines with `f(` → `dp[`; both indices only decrease, so loop both upward.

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

`f(r, c)` = ways to reach `(r,c)` = `f(r-1, c) + f(r, c-1)` (last step came from above or from the left).

**Recursive:**

```python
def unique_paths(m, n):
    @cache
    def f(r, c):                               # ways to reach (r, c) from (0, 0)
        if r == 0 or c == 0: return 1          # top row / left column: one straight path
        return f(r - 1, c) + f(r, c - 1)       # came from above, or from the left
    return f(m - 1, n - 1)
```

**Bottom-up:** keep one rolling row and loop `c` **upward**. When you reach `c`, `row[c]` has not been
updated yet, so it still holds row `r−1` (**above** = `f(r−1, c)`); `row[c−1]` was just updated, so it holds
row `r` (**left** = `f(r, c−1)`). The recursion reads the left cell in the *same* row, so that cell must be new — upward.

```python
def unique_paths(m, n):
    row = [1] * n
    for _ in range(1, m):
        for c in range(1, n): row[c] += row[c - 1]     # row[c] (above) + row[c-1] (left)
    return row[-1]
```

**Complexity:** O(m·n) time · O(m·n) space recursive, O(n) bottom-up — one rolling row.

| Twist | Change |
|---|---|
| [Unique Paths II](https://leetcode.com/problems/unique-paths-ii/) | obstacle → 0 |
| [Minimum Path Sum](https://leetcode.com/problems/minimum-path-sum/) | `cell + min(up, left)` |
| [Minimum Falling Path Sum](https://leetcode.com/problems/minimum-falling-path-sum/) / [Triangle](https://leetcode.com/problems/triangle/) | three parents |
| [Maximal Square](https://leetcode.com/problems/maximal-square/) | `dp = 1 + min(up, left, diag)` if cell is 1 |
| [Dungeon Game](https://leetcode.com/problems/dungeon-game/) | compute **backwards** from the princess |
| [Cherry Pickup](https://leetcode.com/problems/cherry-pickup/) | two walkers at once: state `(step, c1, c2)` |

## Base 6 — 0/1 knapsack: [Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/)

`f(i, s)` = can some subset of the first `i` items sum to `s`. Last decision: skip item `i−1`, or use it once.

**Recursive:**

```python
def can_partition(nums):
    total = sum(nums)
    if total % 2: return False
    @cache
    def f(i, s):                               # can some of nums[:i] sum to s?
        if s == 0: return True
        if i == 0 or s < 0: return False
        return f(i - 1, s) or f(i - 1, s - nums[i - 1])   # skip the last item, or use it once
    return f(len(nums), total // 2)
```

**Bottom-up:** the table is `dp[i][s]`, but row `i` only reads row `i−1`, so keep one row and update `s`
**downward**. Going down, `dp[s − x]` hasn't been overwritten yet, so it still holds the old row —
"without this item", exactly `f(i − 1, s − x)`.

```python
def can_partition(nums):
    total = sum(nums)
    if total % 2: return False
    target = total // 2; dp = [True] + [False] * target
    for x in nums:
        for s in range(target, -1, -1):             # downward, and includes target
            if s >= x:                              # f(i - 1, s - x) needs s - x >= 0
                dp[s] = dp[s] or dp[s - x]          # f(i - 1, s) or f(i - 1, s - x)
    return dp[target]
```

Shorter form you will often see: `for s in range(target, x - 1, -1)` — the `if s >= x` moved into where the range stops.

The recursion also explains the direction rule. 0/1 calls `f(i − 1, s − x)` (old row → loop downward).
Unbounded calls `f(i, s − x)` (same item again, same row → loop upward, so the new value is used).

**Complexity:** O(n · target) time, target = sum/2 · O(n · target) space recursive, O(target) bottom-up.

| Twist | Change |
|---|---|
| [Target Sum](https://leetcode.com/problems/target-sum/) (count ± assignments) | subset with sum `(total + S) / 2`; count instead of bool |
| [Last Stone Weight II](https://leetcode.com/problems/last-stone-weight-ii/) | minimise `total − 2·s` over reachable `s ≤ total/2` |
| 0/1 Knapsack (values + weights) | `f(i, cap) = max(f(i-1, cap), f(i-1, cap − w) + v)` |
| [Ones and Zeroes](https://leetcode.com/problems/ones-and-zeroes/) | 2-D capacity `(zeros, ones)`, both downward |
| [Coin Change](https://leetcode.com/problems/coin-change/) (unbounded) | iterate capacity **upward** |
| [Partition to K Equal Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/) | bitmask DP or backtracking |

## Base 7 — Interval DP: [Burst Balloons](https://leetcode.com/problems/burst-balloons/)

`f(l, r)` = best for the open interval `(l, r)`. Decide which balloon `k` is burst **last** (so its
neighbours are the fixed `l` and `r`): `nums[l]·nums[k]·nums[r] + f(l, k) + f(k, r)`.

**Recursive:**

```python
def max_coins(nums):
    a = [1] + nums + [1]
    @cache
    def f(l, r):                               # best for the balloons strictly between l and r
        return max((a[l] * a[k] * a[r] + f(l, k) + f(k, r) for k in range(l + 1, r)), default=0)
    return f(0, len(a) - 1)
```

**Bottom-up:** `f(l, r)` calls strictly shorter intervals, so fill by increasing length.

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

`f(i, holding)` = best profit from day `i` onward, given whether you hold a share. The decision is today's
action: wait, buy, or sell (and selling forces a skipped day).

**Recursive:**

```python
def max_profit_cooldown(p):
    @cache
    def f(i, holding):                         # best profit from day i on
        if i >= len(p): return 0
        if holding:
            return max(f(i + 1, True), p[i] + f(i + 2, False))   # keep, or sell (tomorrow is cooldown)
        return max(f(i + 1, False), f(i + 1, True) - p[i])       # wait, or buy
    return f(0, False)
```

**Bottom-up:** the same machine run forward, one variable per state. Day by day the states are `hold` (own a share),
`sold` (sold today) and `rest` (free, didn't sell today). The cooldown becomes its own state instead of an `i + 2`.

```python
def max_profit_cooldown(p):
    hold, sold, rest = float('-inf'), 0, 0
    for x in p:
        hold, sold, rest = max(hold, rest - x), hold + x, max(rest, sold)
    return max(sold, rest)
```

**Complexity:** O(n) time · O(n) space recursive, O(1) bottom-up.

Family: Stock with Transaction Fee (`hold, free`), Stock III / IV (add a transaction count argument `f(i, holding, k)`),
Paint House (state = last colour), Wiggle Subsequence (`up, down`).

## Base 9 — Bitmask DP (rarer)

State = `(mask of used items, current position)`: [Shortest Path Visiting All Nodes](https://leetcode.com/problems/shortest-path-visiting-all-nodes/), [Partition to K Equal
Sum Subsets](https://leetcode.com/problems/partition-to-k-equal-sum-subsets/), [Can I Win](https://leetcode.com/problems/can-i-win/), Travelling Salesman. `n ≤ ~20` is the giveaway.
Almost always written recursively: `f(mask, pos)` tries every unused item `j` and calls `f(mask | 1 << j, j)`.

---

## Recursion → bottom-up: a mechanical conversion

You never need to invent the loop. Write the recursion, then translate it line by line:

| Recursion | Bottom-up |
|---|---|
| arguments of `f` | dimensions of `dp` (sized by each argument's range) |
| base-case `if ...: return v` | initial values in those cells |
| the calls inside `f` | **loop order**: compute what `f` calls first |
| the `return` line | the loop body, with `f(` → `dp[` |
| top-level call `f(n)` | the answer `dp[n]` |

Reading the loop order off the calls:

* calls `f(i − 1)`, `f(i − 2)` … → loop `i` **upward**.
* calls `f(i + 1)` (state = "from `i` onward") → loop `i` **downward**.
* calls `f(l, k)`, `f(k, r)` → loop by **interval length**.

**Saving space (one row instead of the full table).** If `f(i, …)` only calls `f(i, …)` and `f(i − 1, …)`, keep one
array and overwrite it in place: while you sweep, the cells already visited hold row `i` (new), the rest still hold row `i − 1` (old).

Rules to avoid mistakes:

* For each call in the recursion, ask: does it read the **previous row** (`f(i − 1, …)`) or the **same row** (`f(i, …)`)?
* Previous row at a smaller index (0/1 knapsack `f(i − 1, s − x)`) → that cell must still be old → loop **downward**.
* Same row at a smaller index (unbounded `f(i, s − x)`, Unique Paths `f(r, c − 1)`) → that cell must already be new → loop **upward**.
* If the recursion needs both the old and the new value of the same cell (LCS reads `f(i − 1, j − 1)` and `f(i, j − 1)`),
  one row can't hold both — keep two rows (`prev`, `cur`) instead.
* When unsure, write the full 2-D table first (it is the recursion copied line by line) and compress only after it passes.
* Check that the range still includes the answer cell (`range(target, -1, -1)`, not `range(target)`).

LCS side by side:

```text
def f(i, j):                                  dp = [[0]*(n+1) for _ in range(m+1)]   # args → dims
    if i == 0 or j == 0: return 0             # row 0 and column 0 stay 0            # base → init
    if a[i-1] == b[j-1]:                      for i in range(1, m+1):                # calls go to i-1, j-1
        return 1 + f(i-1, j-1)                    for j in range(1, n+1):            #   → loop upward
    return max(f(i-1, j), f(i, j-1))                  dp[i][j] = 1 + dp[i-1][j-1] if a[i-1] == b[j-1] \
                                                                 else max(dp[i-1][j], dp[i][j-1])
return f(m, n)                                return dp[m][n]                         # top call → answer
```

## Recall triggers

* "number of ways", "minimum cost", "maximum value", "is it possible", "longest/shortest subsequence" → DP.
* Two strings / arrays → `f(i, j)` over prefixes.
* Capacity / target sum / subset → knapsack `f(i, cap)` (old row = 0/1, same row = unbounded).
* "burst / remove / merge in some order, what's the best" → interval `f(l, r)` with "last operation".
* Buy/sell/cooldown/fee → state machine: `f(i, holding, ...)`.
* "list all" → backtracking, not DP.

## Pitfalls

* Mis-naming the state ("first i" vs "ending at i") and then the answer is in the wrong cell.
* Knapsack inner-loop direction (read it off the recursion: `f(i − 1, …)` vs `f(i, …)`).
* Coin Change II loop order (combinations vs permutations).
* Forgetting an `INF` sentinel means "impossible", then returning it as a real answer.
* Recursion depth: Python's default limit is 1000. Raise it with `sys.setrecursionlimit`; if the depth would
  pass ~10⁵, convert to bottom-up.
* `@cache` arguments must be hashable — pass indices, not lists or slices.
