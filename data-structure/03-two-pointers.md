# 03 · Two Pointers

Two families share the name. Learn both pictures.

---

## A. Opposite ends (converging)

### Common-sense idea

Picture the n×n table of all pairs. Two pointers at the two ends of a **sorted** array. If the pair's sum
is too small, the only way to make it bigger is to move `l` right — and *every* pair that uses the current
`a[l]` is also too small, so a whole row of the table is thrown away in one step. Too big → move `r` left,
throwing away a column. n steps throw away the whole table: O(n²) → O(n).

### The invariant

> Everything outside `[l, r]` has been **proven useless**. You only ever move the pointer whose
> current element can no longer participate in a better answer.

### Base: [Two Sum II](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/) (sorted) ★

```python
def two_sum_sorted(a, target):
    l, r = 0, len(a) - 1
    while l < r:
        s = a[l] + a[r]
        if s == target: return [l, r]
        if s < target: l += 1          # a[l] is too small for everyone → discard it
        else: r -= 1                   # a[r] is too big for everyone → discard it
```

**Complexity:** O(n) time · O(1) space — every step discards one element for good.

### Extensions

| Problem | Twist | Code delta |
|---|---|---|
| **[3Sum](https://leetcode.com/problems/3sum/) ★** | fix `i`, Two Sum II on the rest; skip duplicate `i`, `l`, `r` | outer loop + dedupe |
| **[3Sum Closest](https://leetcode.com/problems/3sum-closest/) ★** | same walk, track `min abs(s - target)` | replace `==` branch |
| **[4Sum](https://leetcode.com/problems/4sum/) / kSum ★** | peel one number per level until `k == 2` | recursion over `k` |
| **[Container With Most Water](https://leetcode.com/problems/container-with-most-water/) ★** | area is capped by the *shorter* wall → moving the taller one can't help | move the shorter |
| [Trapping Rain Water](https://leetcode.com/problems/trapping-rain-water/) | water at `i` = `min(maxL, maxR) - h[i]`; the side with the smaller max is *decided* | track `lmax`, `rmax` |
| [Valid Palindrome](https://leetcode.com/problems/valid-palindrome/) / [Reverse String](https://leetcode.com/problems/reverse-string/) | compare from both ends | skip non-alnum |
| [Squares of a Sorted Array](https://leetcode.com/problems/squares-of-a-sorted-array/) | largest magnitude is at one of the ends | fill result from the back |
| [Boats to Save People](https://leetcode.com/problems/boats-to-save-people/) | heaviest pairs with lightest if it fits | sort, greedy |
| [Two Sum on a BST](https://leetcode.com/problems/two-sum-iv-input-is-a-bst/) | inorder → sorted → same | iterators or list |

#### [3Sum](https://leetcode.com/problems/3sum/) ★

```python
def three_sum(nums):
    nums.sort(); res = []
    for i in range(len(nums) - 2):
        if i > 0 and nums[i] == nums[i-1]: continue       # same first number → same triples
        if nums[i] > 0: break                             # sorted: nothing can cancel a positive
        l, r = i + 1, len(nums) - 1
        while l < r:
            s = nums[i] + nums[l] + nums[r]
            if s < 0: l += 1
            elif s > 0: r -= 1
            else:
                res.append([nums[i], nums[l], nums[r]])
                l += 1; r -= 1
                while l < r and nums[l] == nums[l-1]: l += 1   # skip duplicate l
    return res
```

**Complexity:** O(n²) time (sort O(n log n) + an O(n) two-pointer scan per `i`) · O(1) extra space besides the sort and the output.

Dedupe rule you can reason out: once a *value* has been used in a given slot, using the same value again
in that slot can only reproduce triples you already have.

#### kSum ★ (recursion down to Two Sum II)

```python
def k_sum(nums, target, k):
    nums.sort(); res = []
    def rec(start, k, target, path):
        if k == 2:                                        # leaf = Two Sum II
            l, r = start, len(nums) - 1
            while l < r:
                s = nums[l] + nums[r]
                if s < target: l += 1
                elif s > target: r -= 1
                else:
                    res.append(path + [nums[l], nums[r]])
                    l += 1; r -= 1
                    while l < r and nums[l] == nums[l-1]: l += 1
            return
        for i in range(start, len(nums) - k + 1):
            if i > start and nums[i] == nums[i-1]: continue
            rec(i + 1, k - 1, target - nums[i], path + [nums[i]])
    rec(0, k, target, [])
    return res
```

**Complexity:** O(n^(k−1)) time — k−2 nested choices, each ending in an O(n) Two Sum II scan · O(k) recursion depth (plus the output).

This is also a preview of [15 backtracking](15-backtracking.md): choose → recurse → (implicitly) un-choose.

#### [Container With Most Water](https://leetcode.com/problems/container-with-most-water/) ★

```python
def max_area(h):
    l, r, best = 0, len(h) - 1, 0
    while l < r:
        best = max(best, (r - l) * min(h[l], h[r]))
        if h[l] < h[r]: l += 1          # the short wall limits us; try to replace it
        else: r -= 1
    return best
```

**Complexity:** O(n) time · O(1) space.

Why it's safe: keeping the short wall and moving the tall one gives a smaller width with the *same* cap.

#### [Trapping Rain Water](https://leetcode.com/problems/trapping-rain-water/)

```python
def trap(h):
    l, r = 0, len(h) - 1
    lmax = rmax = water = 0
    while l < r:
        if h[l] < h[r]:                 # left side's bound is settled: rmax >= h[r] > h[l]... and lmax known
            lmax = max(lmax, h[l]); water += lmax - h[l]; l += 1
        else:
            rmax = max(rmax, h[r]); water += rmax - h[r]; r -= 1
    return water
```

**Complexity:** O(n) time · O(1) space — one pass; the two running maxima replace the O(n) prefix/suffix arrays.

Common sense: water above `i` is decided by the *smaller* of the two sides' maxima. If `h[l] < h[r]`, the right
side guarantees a wall at least `h[r] > h[l]` tall, so the left max is the binding one — settle `l`.

---

## B. Same direction (reader / writer, partition)

### Common-sense idea

One pointer **reads**, one **writes**. The writer only advances when it accepts an element. Everything
before the writer is the finished output; everything between writer and reader is garbage you've already
examined.

Three-region version (Dutch National Flag): `[0, low)` = 0s, `[low, i)` = 1s, `[i, high]` = **unknown**, `(high, n)` = 2s.

### The invariant

> The regions are always correct; each step shrinks the *unknown* region by one.

### Base: [Sort Colors](https://leetcode.com/problems/sort-colors/) ★

```python
def sort_colors(a):
    low, i, high = 0, 0, len(a) - 1
    while i <= high:                                  # while unknown region non-empty
        if a[i] == 0:
            a[low], a[i] = a[i], a[low]; low += 1; i += 1
        elif a[i] == 2:
            a[i], a[high] = a[high], a[i]; high -= 1  # DON'T advance i: the new a[i] is unexamined
        else:
            i += 1
```

**Complexity:** O(n) time · O(1) space — single pass; every step shrinks the unknown region by one.

Why `i` advances after a 0-swap but not after a 2-swap: the element that comes from `low` was already
examined (it's a 1, or `i == low`); the element that comes from `high` is from the unknown region.

### Extensions

| Problem | Twist | Code delta |
|---|---|---|
| [Remove Duplicates from Sorted Array](https://leetcode.com/problems/remove-duplicates-from-sorted-array/) | accept if `a[r] != a[w-1]` | 2 pointers |
| [Remove Element](https://leetcode.com/problems/remove-element/) / [Move Zeroes](https://leetcode.com/problems/move-zeroes/) | accept if `a[r] != val` | then fill/swap tail |
| Partition step of Quick Sort / Quickselect | 2-region version | → [06](06-sorting-and-index-tricks.md) |
| [Merge Sorted Array](https://leetcode.com/problems/merge-sorted-array/) (in place) | write from the **back** so nothing is overwritten | three indices |
| [Partition List](https://leetcode.com/problems/partition-list/) (linked) | two output lists then join | dummies |
| [String Compression](https://leetcode.com/problems/string-compression/) | writer writes char + count | |
| [Backspace String Compare](https://leetcode.com/problems/backspace-string-compare/) | writer = simulated keyboard, or scan from end | |

```python
def remove_duplicates(a):
    w = 1
    for r in range(1, len(a)):
        if a[r] != a[w - 1]:
            a[w] = a[r]; w += 1
    return w
```

**Complexity:** O(n) time · O(1) space.

## Recall triggers

* **Sorted** + pair/triple/target → converge from the ends.
* "In place", "O(1) extra space", "partition into groups" → reader/writer.
* `k`-sum → peel to 2-sum.
* Walls/heights at two ends → move the limiting (shorter) side.
* Fast/slow pointers on a linked list are the same family → [17](17-linked-list.md).

## Pitfalls

* Forgetting to **sort** first (converging pointers need monotonicity).
* Dedupe by skipping equal *adjacent* values in the same slot — not by using a set of tuples (slow).
* In Dutch flag, advancing `i` after swapping with `high`.
