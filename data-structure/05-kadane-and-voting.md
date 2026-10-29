# 05 · Kadane (running best) & Boyer–Moore Voting

Two tiny single-pass patterns that each unlock a family.

---

## A. Kadane — "continue or restart?"

### Common-sense idea

You walk along collecting coins (some negative). At each step you ask one question:
**"Would I rather carry my past with me, or start fresh here?"**
If the streak so far is a net negative, it's dead weight — drop it.

### The invariant

> `cur` = the best sum of a subarray **ending exactly here**. `best` = the best `cur` seen so far.

Three equivalent views (knowing all three lets you adapt it):
* Greedy: `cur = max(x, cur + x)`.
* Prefix sum: best ending at `i` = `prefix[i] − min(prefix[:i])`.
* DP: `dp[i] = max(a[i], dp[i-1] + a[i])` — the first DP you ever learn ([16](16-dynamic-programming.md)).

### Base: [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) ★

```python
def max_subarray(nums):
    cur = best = nums[0]
    for x in nums[1:]:
        cur = max(x, cur + x)          # restart or continue
        best = max(best, cur)
    return best
```

**Complexity:** O(n) time · O(1) space.

### Extensions

| Problem | Twist | Code delta |
|---|---|---|
| [Best Time to Buy and Sell Stock](https://leetcode.com/problems/best-time-to-buy-and-sell-stock/) | profit ending today = `price − min price so far` | track `lo` instead of `cur` |
| [Maximum Product Subarray](https://leetcode.com/problems/maximum-product-subarray/) | a negative flips best↔worst → carry **both** max and min | `cur_max, cur_min` |
| [Maximum Sum Circular Subarray](https://leetcode.com/problems/maximum-sum-circular-subarray/) | wrap-around best = `total − min subarray` | run Kadane for max and min |
| [Maximum Absolute Sum of Any Subarray](https://leetcode.com/problems/maximum-absolute-sum-of-any-subarray/) | `max(maxKadane, −minKadane)` | both |
| [Longest Turbulent Subarray](https://leetcode.com/problems/longest-turbulent-subarray/) / [Max Ascending Sum](https://leetcode.com/problems/maximum-ascending-subarray-sum/) | "continue" has a different condition | same shape |
| [Jump Game](https://leetcode.com/problems/jump-game/) (can reach end) | running *farthest reach*; if `i > reach`, stuck | same single-pass mindset |
| [Max Subarray Sum with One Deletion](https://leetcode.com/problems/maximum-subarray-sum-with-one-deletion/) | two states: no deletion yet / already deleted | state DP |
| [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) of size K | fixed window, not Kadane | → [04](04-sliding-window.md) |

#### [Best Time to Buy and Sell Stock](https://leetcode.com/problems/best-time-to-buy-and-sell-stock/)

```python
def max_profit(p):
    lo = p[0]; best = 0
    for x in p[1:]:
        best = max(best, x - lo)       # sell today against the cheapest day so far
        lo = min(lo, x)
    return best
```

**Complexity:** O(n) time · O(1) space.

(It *is* Kadane on the array of daily differences.)

#### [Maximum Product Subarray](https://leetcode.com/problems/maximum-product-subarray/)

```python
def max_product(nums):
    best = cur_max = cur_min = nums[0]
    for x in nums[1:]:
        cands = (x, cur_max * x, cur_min * x)      # a negative x turns the worst into the best
        cur_max, cur_min = max(cands), min(cands)
        best = max(best, cur_max)
    return best
```

**Complexity:** O(n) time · O(1) space.

#### [Maximum Sum Circular Subarray](https://leetcode.com/problems/maximum-sum-circular-subarray/)

```python
def max_subarray_sum_circular(a):
    total = sum(a)
    best = cur = a[0]; worst = wcur = a[0]
    for x in a[1:]:
        cur = max(x, cur + x);   best = max(best, cur)
        wcur = min(x, wcur + x); worst = min(worst, wcur)
    return best if best < 0 else max(best, total - worst)   # all negative → wrap would be empty
```

**Complexity:** O(n) time · O(1) space — `sum` plus one pass running Kadane for max and min together.

Common sense: a wrapping subarray is the whole circle minus a non-wrapping *middle*; maximise it by
minimising the middle.

---

## B. Boyer–Moore Voting — "pair off and cancel"

### Common-sense idea

A battle royale: every soldier of a different army kills one of yours and dies too. If one army has
**more than half** the soldiers, it is guaranteed to have someone standing at the end — no matter the order.

### The invariant

> After processing a prefix, `count` = (occurrences of `cand`) − (everything else) **within the stretch
> since `cand` was last chosen**; whenever it hits 0, the stretch is perfectly cancelled and can be forgotten.

### Base: [Majority Element](https://leetcode.com/problems/majority-element/) ★ (> n/2)

```python
def majority_element(nums):
    cand, count = None, 0
    for x in nums:
        if count == 0: cand = x        # fresh start: current element becomes the candidate
        count += 1 if x == cand else -1
    return cand                        # problem guarantees a majority exists
```

**Complexity:** O(n) time · O(1) space.

### Extensions

| Problem | Twist | Code delta |
|---|---|---|
| **[Majority Element II](https://leetcode.com/problems/majority-element-ii/) ★** (> n/3) | at most 2 such elements → 2 candidates; an outsider decrements **both** | verify at the end |
| General > n/k | `k−1` candidates (Notion's "bucket" version) | dict of size `k−1` |
| Check if majority exists (not guaranteed) | run voting, then **count** to verify | +1 pass |

#### [Majority Element II](https://leetcode.com/problems/majority-element-ii/) ★

```python
def majority_element_ii(nums):
    c1 = c2 = None; n1 = n2 = 0
    for x in nums:
        if x == c1: n1 += 1
        elif x == c2: n2 += 1
        elif n1 == 0: c1, n1 = x, 1
        elif n2 == 0: c2, n2 = x, 1
        else: n1 -= 1; n2 -= 1                       # x kills one of each candidate
    return [c for c in (c1, c2) if c is not None and nums.count(c) > len(nums) // 3]
```

**Complexity:** O(n) time — one voting pass plus two `count` passes to verify · O(1) space.

Why verify: for n/3, surviving is *necessary* but not *sufficient* (e.g. `[1,2,3]` leaves two survivors with
no real majority). For n/2 with a guaranteed answer, no check needed.

## Recall triggers

* "maximum sum/product of a contiguous subarray" → Kadane (carry min too if product).
* "best single buy/sell" → min-so-far.
* "circular" → total − min.
* "appears more than n/2 (n/3, n/k) times" + "O(1) space" → voting with 1 (2, k−1) candidates.

## Pitfalls

* Kadane: initialising `best = 0` fails on all-negative input. Start with `nums[0]`.
* Product: forgetting to carry the minimum.
* Voting: returning candidates without verification when the majority isn't guaranteed.
