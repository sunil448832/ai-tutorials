# 02 · Prefix Sum

## Common-sense idea

An **odometer**. If you note the odometer reading at every town, the distance between any two towns is a
*subtraction* — you never re-drive the road.

`prefix[i]` = sum of the first `i` elements. Then `sum(l..r) = prefix[r+1] - prefix[l]`.

## The invariant

> `prefix[0] = 0` and `prefix` has `n+1` entries. Every range sum is one subtraction.

That leading zero is the "odometer reading before the trip started". Forget it and every subarray that
starts at index 0 goes missing.

## Base: [Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) ★  (odometer + the Two Sum notebook)

"I'm at odometer reading `cur`. A subarray *ending here* sums to `k` iff some earlier reading was `cur - k`.
How many earlier readings equal `cur - k`? Ask the notebook."

```python
def subarray_sum(nums, k):
    count, cur = 0, 0
    seen = {0: 1}                      # the empty prefix: reading 0 before we started
    for x in nums:
        cur += x
        count += seen.get(cur - k, 0)  # ask: how many earlier readings were cur-k?
        seen[cur] = seen.get(cur, 0) + 1
    return count
```

**Complexity:** O(n) time · O(n) space — one pass; the notebook holds up to n+1 prefix readings.

**Why not a sliding window?** Negative numbers mean growing the window can *shrink* the sum, so the
window's "grow until too big, shrink until ok" logic breaks. Prefix + hash works for any sign.

## The three variants of the notebook

| Question asked | What you store under `seen[prefix]` |
|---|---|
| *how many* subarrays | the count |
| *longest* subarray | the **first** index (never overwrite) |
| *shortest* subarray | the **latest** index (always overwrite) |

## Extensions

| Problem | Twist | Code delta |
|---|---|---|
| [Range Sum Query – Immutable](https://leetcode.com/problems/range-sum-query-immutable/) | pure odometer | build once, answer in O(1) |
| **[Range Sum Query 2D](https://leetcode.com/problems/range-sum-query-2d-immutable/) ★** | odometer in 2-D → inclusion–exclusion | pad a zero row & column |
| [Contiguous Array](https://leetcode.com/problems/contiguous-array/) (equal 0s and 1s) | map 0→−1; want longest subarray with sum 0 | store first index |
| [Subarray Sums Divisible by K](https://leetcode.com/problems/subarray-sums-divisible-by-k/) | key = `cur % k` | Python `%` already non-negative |
| [Continuous Subarray Sum](https://leetcode.com/problems/continuous-subarray-sum/) (multiple of k, len ≥ 2) | key = `cur % k`, store first index, need gap ≥ 2 | `seen = {0: -1}` |
| [Product of Array Except Self](https://leetcode.com/problems/product-of-array-except-self/) | prefix product × suffix product | two passes, no division |
| [Find Pivot Index](https://leetcode.com/problems/find-pivot-index/) | `left == total - left - x` | running sum vs total |
| [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) (Kadane) | `prefix[i] - min(prefix[:i])` | → [05](05-kadane-and-voting.md) |
| [Count Number of Nice Subarrays](https://leetcode.com/problems/count-number-of-nice-subarrays/) / [Binary Subarrays With Sum](https://leetcode.com/problems/binary-subarrays-with-sum/) | odd count / 1-count as the "sum" | identical to base |
| [Range addition](https://leetcode.com/problems/range-addition/) / [Car Pooling](https://leetcode.com/problems/car-pooling/) / [Corporate Flight Bookings](https://leetcode.com/problems/corporate-flight-bookings/) | **difference array**: +v at l, −v at r+1, then prefix | → [18 sweep line](18-intervals-greedy-math-bits.md) |
| [Path Sum III](https://leetcode.com/problems/path-sum-iii/) (tree) | prefix sum along root→node path, un-record on return | base + backtracking |

### [Range Sum Query 2D](https://leetcode.com/problems/range-sum-query-2d-immutable/) ★

`S[r][c]` = sum of the rectangle from `(0,0)` to `(r-1,c-1)` (one-indexed padding).
A query rectangle = big rectangle − strip above − strip left + top-left corner (it was subtracted twice).

```python
class NumMatrix:
    def __init__(self, m):
        R, C = len(m), len(m[0])
        self.S = [[0] * (C + 1) for _ in range(R + 1)]
        for r in range(R):
            row = 0
            for c in range(C):
                row += m[r][c]                                  # odometer along the row
                self.S[r+1][c+1] = self.S[r][c+1] + row         # plus the rectangle above

    def sumRegion(self, r1, c1, r2, c2):
        S = self.S
        return S[r2+1][c2+1] - S[r1][c2+1] - S[r2+1][c1] + S[r1][c1]
```

**Complexity:** build O(R·C) time · O(R·C) space; each `sumRegion` query O(1).

### [Contiguous Array](https://leetcode.com/problems/contiguous-array/) (longest → first index)

```python
def find_max_length(nums):
    first = {0: -1}; cur = best = 0
    for i, x in enumerate(nums):
        cur += 1 if x else -1
        if cur in first: best = max(best, i - first[cur])   # same reading seen → zero-sum gap
        else: first[cur] = i                                 # keep the earliest
    return best
```

**Complexity:** O(n) time · O(n) space — one pass; up to 2n+1 distinct readings stored.

### [Product of Array Except Self](https://leetcode.com/problems/product-of-array-except-self/) (prefix × suffix)

```python
def product_except_self(nums):
    n = len(nums); res = [1] * n
    left = 1
    for i in range(n):
        res[i] = left; left *= nums[i]              # res[i] = product of everything left of i
    right = 1
    for i in range(n - 1, -1, -1):
        res[i] *= right; right *= nums[i]           # × product of everything right of i
    return res
```

**Complexity:** O(n) time · O(1) extra space — two passes; the output array is not counted.

## Recall triggers

* "sum of a subarray / range / submatrix", "count subarrays with sum …", values can be negative → prefix sum.
* "equal number of X and Y" → map to +1/−1, look for prefix repeats.
* "divisible by k" → store `prefix % k`.
* Many range-sum **queries** after a fixed array → precompute prefix; many range **updates** then one read → difference array.
* Positive values only and "longest/shortest window" → sliding window is simpler ([04](04-sliding-window.md)).

## Pitfalls

* Forgetting `seen = {0: 1}` (or `{0: -1}` for index problems).
* Updating the notebook *before* querying (counts the empty subarray at the wrong moment).
* 2-D: off-by-one without padding. Always pad; never special-case `r1 == 0`.
