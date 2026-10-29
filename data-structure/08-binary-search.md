# 08 · Binary Search = "find the first TRUE"

## Common-sense idea

Forget "find the target". Picture a row of answers to a yes/no question that looks like
`F F F F T T T T`. Check the middle: **T** → the boundary is here or to the left; **F** → strictly to the
right. Halve until the boundary is pinned. *Every* binary-search problem is this once you phrase the
predicate right — including "find target" (`a[i] >= target`, then check equality).

## The invariant (one template, zero off-by-one anxiety)

> `lo` ≤ answer ≤ `hi`; everything `< lo` is **F**; everything `≥ hi` is **T** (`hi` starts at an
> exclusive bound that is treated as a virtual **T**).

```python
def first_true(lo, hi, pred):          # hi is EXCLUSIVE; returns hi if nothing in [lo, hi) is true
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid): hi = mid         # mid might be the answer → keep it in range
        else:         lo = mid + 1     # mid is definitely not → exclude it
    return lo
```

**Complexity:** O(log(hi − lo)) calls to `pred` · O(1) space.

Three rules that make it unbreakable: `while lo < hi`, `hi = mid`, `lo = mid + 1`. Learn **only** this.
(`lo <= hi` / `hi = mid - 1` templates also work; just don't mix the two.)

## Base: lower_bound ★ and friends

LeetCode: [Binary Search](https://leetcode.com/problems/binary-search/) · [Search Insert Position](https://leetcode.com/problems/search-insert-position/)

```python
lower_bound = lambda a, t: first_true(0, len(a), lambda i: a[i] >= t)   # first index with a[i] >= t
upper_bound = lambda a, t: first_true(0, len(a), lambda i: a[i] >  t)   # first index with a[i] >  t
```

**Complexity:** O(log n) time · O(1) space.

| Problem | Predicate / formula |
|---|---|
| [Search Insert Position](https://leetcode.com/problems/search-insert-position/) | `lower_bound` |
| [Find First and Last Position](https://leetcode.com/problems/find-first-and-last-position-of-element-in-sorted-array/) | `lower_bound(t)`, `upper_bound(t) - 1` |
| Count occurrences | `upper − lower` |
| [Sqrt(x)](https://leetcode.com/problems/sqrtx/) | last `m` with `m*m <= x` = `first_true(m*m > x) − 1` |
| [First Bad Version](https://leetcode.com/problems/first-bad-version/) | `pred = isBad` |
| Python | `bisect.bisect_left` = lower_bound, `bisect_right` = upper_bound, `insort` keeps a list sorted |

**bisect in practice ★ (Find Servers That Handled Most Requests)**: keep the free servers in a *sorted list*;
`bisect_left(free, i % k)` gives the first free server with id ≥ `i % k`; wrap to `0` if none; busy servers
sit in a heap keyed by finish time and are `insort`ed back when released. Also: Time-Based Key-Value Store
(`bisect_right` on timestamps), LIS in O(n log n) ([16](16-dynamic-programming.md)).

## Base: [Search in Rotated Sorted Array](https://leetcode.com/problems/search-in-rotated-sorted-array/) ★

A rotated sorted array is two sorted halves. Whatever `mid` you pick, **at least one half `[lo, mid]` or
`[mid, hi]` is sorted** — and inside a sorted half, "is the target in here?" is a trivial range check.
Go into the sorted half if the target is there; otherwise go to the other half.

```python
def search_rotated(a, t):
    lo, hi = 0, len(a) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if a[mid] == t: return mid
        if a[lo] <= a[mid]:                           # left half is sorted
            if a[lo] <= t < a[mid]: hi = mid - 1
            else:                   lo = mid + 1
        else:                                         # right half is sorted
            if a[mid] < t <= a[hi]: lo = mid + 1
            else:                   hi = mid - 1
    return -1
```

**Complexity:** O(log n) time · O(1) space — half the range is discarded every step.

| Twist | Change |
|---|---|
| **[Rotated II](https://leetcode.com/problems/search-in-rotated-sorted-array-ii/) ★ (duplicates)** | when `a[lo] == a[mid] == a[hi]` you can't tell which half is sorted → `lo += 1; hi -= 1` (Notion's "mix binary with linear"; worst case O(n)) |
| [Find Minimum in Rotated Sorted Array](https://leetcode.com/problems/find-minimum-in-rotated-sorted-array/) | predicate `a[mid] <= a[-1]` → first TRUE is the minimum (clean F..F T..T) |
| [Find Peak Element](https://leetcode.com/problems/find-peak-element/) | predicate `a[mid] > a[mid+1]` ("descent has begun") → first TRUE |
| [Single Element in a Sorted Array](https://leetcode.com/problems/single-element-in-a-sorted-array/) | predicate on pair alignment: `a[mid] != a[mid ^ 1]` |
| [Search a 2D Matrix](https://leetcode.com/problems/search-a-2d-matrix/) | treat as 1-D: `mat[mid // C][mid % C]` |

## Base: Binary Search on the **Answer** — [Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/)

When the question is *"the minimum X such that feasible(X)"* and feasibility is monotonic in X
(if speed `k` works, every faster speed works), the F..F T..T row is over **candidate answers**, not indices.

```python
def min_eating_speed(piles, h):
    def can(k): return sum(-(-p // k) for p in piles) <= h     # ceil division
    return first_true(1, max(piles), can)       # max(piles) is always feasible → safe exclusive bound
```

**Complexity:** O(n log M) time, M = max(piles) — log M feasibility checks, each O(n) · O(1) space.

| Problem | Candidate X | `feasible(X)` |
|---|---|---|
| [Capacity To Ship Packages Within D Days](https://leetcode.com/problems/capacity-to-ship-packages-within-d-days/) | capacity | greedy days with capacity X ≤ D |
| [Split Array Largest Sum](https://leetcode.com/problems/split-array-largest-sum/) | max subarray sum | greedy pieces with sum ≤ X ≤ m |
| [Minimum Days to Make m Bouquets](https://leetcode.com/problems/minimum-number-of-days-to-make-m-bouquets/) | day | bouquets by day X ≥ m |
| [Koko](https://leetcode.com/problems/koko-eating-bananas/) / [Minimum Speed to Arrive on Time](https://leetcode.com/problems/minimum-speed-to-arrive-on-time/) | speed | time ≤ limit |
| [Kth Smallest in Sorted Matrix](https://leetcode.com/problems/kth-smallest-element-in-a-sorted-matrix/) / [Multiplication Table](https://leetcode.com/problems/kth-smallest-number-in-multiplication-table/) | value | `count(≤ X) >= k` |
| [Minimize Max Distance to Gas Station](https://leetcode.com/problems/minimize-max-distance-to-gas-station/) | distance | stations needed ≤ k |
| [Magnetic Force Between Balls](https://leetcode.com/problems/magnetic-force-between-two-balls/) (maximise min) | **flip**: last TRUE = `first_true(not feasible) − 1` | |
| [Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/) (alt) | effort | BFS using only edges ≤ X |

The recipe: (1) identify the monotone yes/no question, (2) write `feasible` as a greedy O(n) check,
(3) `first_true` over `[lowest possible, highest possible]`.

## [Median of Two Sorted Arrays](https://leetcode.com/problems/median-of-two-sorted-arrays/) ★ (partition search)

The median splits the merged array into two equal halves. Decide **how many to take from A** (`i`); the rest
(`j = half − i`) come from B. The cut is correct when every left element ≤ every right element —
only two comparisons across the cut are needed because each side is sorted. Binary search `i`.

```python
def find_median_sorted_arrays(A, B):
    if len(A) > len(B): A, B = B, A                   # search over the smaller array
    m, n = len(A), len(B); half = (m + n + 1) // 2
    lo, hi = 0, m
    while lo <= hi:
        i = (lo + hi) // 2; j = half - i
        Aleft  = A[i-1] if i > 0 else float('-inf')
        Aright = A[i]   if i < m else float('inf')
        Bleft  = B[j-1] if j > 0 else float('-inf')
        Bright = B[j]   if j < n else float('inf')
        if Aleft <= Bright and Bleft <= Aright:       # valid cut
            if (m + n) % 2: return max(Aleft, Bleft)
            return (max(Aleft, Bleft) + min(Aright, Bright)) / 2
        if Aleft > Bright: hi = i - 1                 # took too many from A
        else:              lo = i + 1
```

**Complexity:** O(log min(m, n)) time — binary search over the smaller array only · O(1) space.

Same idea: Kth Element of Two Sorted Arrays.

## Recall triggers

* Sorted input (or a rotated one) → binary search on indices.
* "minimum/maximum X such that …" with a monotone feasibility → binary search on the answer + greedy check.
* "O(log n)" in the constraints → binary search or heap.
* "find the boundary / first / last / insert position / peak / min in rotated" → `first_true` with the right predicate.
* Two sorted arrays, k-th / median → partition search.

## Pitfalls

* Mixing templates (`hi = mid` with `lo <= hi` loops forever).
* Predicate not monotone (then binary search is simply invalid — find another formulation).
* Overflow doesn't exist in Python, but `(lo + hi) // 2` vs `lo + (hi - lo) // 2` is worth saying out loud in other languages.
* For "maximise the minimum", flip the predicate and take `first_true − 1`.
