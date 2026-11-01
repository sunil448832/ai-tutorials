# 19 · Time Complexity of Recursion

## Common-sense idea

A recursive function is a **tree of calls**. Each call does some work of its own (loops, slicing, merging)
and then hands smaller pieces to its children. The total running time is

> **sum over every call in the tree of the work that call does itself.**

Two steps, always in this order:

1. **Write the relation** `T(n)` straight from the code — *before* thinking about the answer.
2. **Solve it** — unroll it, or draw the tree and add up each level, or apply the master theorem.

## Step 1 — writing `T(n)` from code

Read the function and fill in this template:

```
T(n) = (number of recursive calls) × T(size of each call)  +  (work done in this call, outside the calls)
```

* **Number of calls** — how many times does the body call itself? (Inside a loop, count the loop iterations.)
* **Size of each call** — `n − 1`? `n / 2`? `n − 2`? Read it off the argument.
* **Work outside the calls** — count loops, and **hidden costs**: `a[1:]` and `a[:mid]` copy (O(n)), `s + t`
  builds a new string (O(n)), `x in list` scans (O(n)), `path[:]` copies (O(len(path))).
* **Base case** — `T(0)` or `T(1)` = O(1) unless the base case itself loops.

```python
def total(a, i):                       # sum of a[i:]
    if i == len(a): return 0           # base: T(0) = O(1)
    return a[i] + total(a, i + 1)      # 1 call of size n−1, O(1) work
```

→ `T(n) = T(n − 1) + O(1)`.

```python
def total(a):                          # same answer, written with slicing
    if not a: return 0
    return a[0] + total(a[1:])         # 1 call of size n−1, but a[1:] copies n−1 items
```

→ `T(n) = T(n − 1) + O(n)`. Same logic, different relation — the slice changes the answer from O(n) to O(n²).

## Step 2 — three ways to solve it

**Unrolling (substitution).** Replace `T(n − 1)` by its own definition, repeat until you see the pattern, stop at the base case.

```
T(n) = T(n−1) + c
     = T(n−2) + c + c
     = T(n−3) + 3c
     = T(n−k) + k·c          ← pattern after k steps
     = T(0)   + n·c          ← base reached when k = n
     = O(n)
```

**Recursion tree.** Draw the calls level by level. For each level write *(number of calls) × (work per call)*,
then add the levels. Best for anything with two or more calls.

**Master theorem.** A shortcut for divide-and-conquer only: `T(n) = a·T(n/b) + O(n^d)`. See [below](#the-master-theorem-divide-and-conquer-shortcut).

---

## Base 1 — one call, shrink by 1, constant work: `T(n) = T(n−1) + O(1)`

```python
def factorial(n):
    if n <= 1: return 1
    return n * factorial(n - 1)
```

**Relation:** one call of size `n − 1`, one multiplication → `T(n) = T(n − 1) + c`.

**Solve (unroll):** `T(n) = T(n−k) + k·c`; the base is reached at `k = n` → `T(n) = n·c` → **O(n)**.

Same shape: sum of a list by index, print a linked list, reverse a linked list recursively, [Climbing Stairs](https://leetcode.com/problems/climbing-stairs/) with memo (see [Base 9](#base-9--memoised-recursion-states--work-per-state)).

## Base 2 — one call, shrink by 1, linear work: `T(n) = T(n−1) + O(n)`

```python
def selection_sort(a, start=0):
    if start == len(a): return
    m = min(range(start, len(a)), key=a.__getitem__)    # O(n − start) scan
    a[start], a[m] = a[m], a[start]
    selection_sort(a, start + 1)
```

**Relation:** one call of size `n − 1`, plus a scan of `n` items → `T(n) = T(n − 1) + c·n`.

**Solve (unroll):**

```
T(n) = c·n + T(n−1)
     = c·n + c·(n−1) + T(n−2)
     = c·(n + (n−1) + … + 1)
     = c·n(n+1)/2
     = O(n²)
```

Same shape: insertion sort, quicksort's **worst case** (pivot is always the min → sizes `n − 1` and `0`),
any `f(a[1:])` recursion (the slice is the O(n) work).

## Base 3 — one call, halve, constant work: `T(n) = T(n/2) + O(1)`

```python
def binary_search(a, x, lo, hi):              # search a[lo:hi]
    if lo >= hi: return -1
    mid = (lo + hi) // 2
    if a[mid] == x: return mid
    if a[mid] < x: return binary_search(a, x, mid + 1, hi)
    return binary_search(a, x, lo, mid)
```

**Relation:** only **one** of the two branches runs, size `n/2`, O(1) work → `T(n) = T(n/2) + c`.

**Solve (unroll):**

```
T(n) = T(n/2) + c
     = T(n/4) + 2c
     = T(n/2^k) + k·c
```

The base is reached when `n/2^k = 1` → `k = log₂ n` → `T(n) = c·log₂ n` → **O(log n)**.

Same shape: fast power `pow(x, n)` (`n → n/2`), searching a balanced BST, GCD (Euclid is O(log min(a, b))).

## Base 4 — one call, halve, linear work: `T(n) = T(n/2) + O(n)`

```python
def quickselect(a, k):                        # k-th smallest, average case
    pivot = random.choice(a)
    lo = [x for x in a if x < pivot]          # O(n) partition
    eq = [x for x in a if x == pivot]
    hi = [x for x in a if x > pivot]
    if k < len(lo): return quickselect(lo, k)
    if k < len(lo) + len(eq): return pivot
    return quickselect(hi, k - len(lo) - len(eq))
```

**Relation:** one call on roughly half (on average), O(n) partition → `T(n) = T(n/2) + c·n`.

**Solve (unroll):** `c·n + c·n/2 + c·n/4 + … ≤ c·n·(1 + 1/2 + 1/4 + …) = 2c·n` → **O(n)**.

The work shrinks geometrically, so the first call dominates. Worst case (bad pivots every time) is Base 2: O(n²).

## Base 5 — two calls, halve, constant work: `T(n) = 2T(n/2) + O(1)`

```python
def max_of(a, lo, hi):                        # max of a[lo:hi], hi − lo ≥ 1
    if hi - lo == 1: return a[lo]
    mid = (lo + hi) // 2
    return max(max_of(a, lo, mid), max_of(a, mid, hi))
```

**Relation:** two calls of size `n/2`, O(1) work → `T(n) = 2T(n/2) + c`.

**Solve (recursion tree):**

```
level 0:   1 call   × c  =  c
level 1:   2 calls  × c  =  2c
level 2:   4 calls  × c  =  4c
  …
level k:   2^k calls × c                (last level: 2^k = n, so k = log₂ n)

total = c·(1 + 2 + 4 + … + n) = c·(2n − 1) = O(n)
```

**O(n)** — it is just "visit every element once", split differently.

Same shape: DFS on a balanced binary tree. For **any** tree (balanced or not) use the simpler argument: every node is visited once with O(1) work → O(n).

## Base 6 — two calls, halve, linear work: `T(n) = 2T(n/2) + O(n)`

```python
def merge_sort(a):
    if len(a) <= 1: return a
    mid = len(a) // 2
    left, right = merge_sort(a[:mid]), merge_sort(a[mid:])
    out, i, j = [], 0, 0                      # O(n) merge
    while i < len(left) and j < len(right):
        if left[i] <= right[j]: out.append(left[i]); i += 1
        else: out.append(right[j]); j += 1
    return out + left[i:] + right[j:]
```

**Relation:** two calls of size `n/2`, O(n) merge (and O(n) slicing) → `T(n) = 2T(n/2) + c·n`.

**Solve (recursion tree):**

```
level 0:   1 call   × c·n     = c·n
level 1:   2 calls  × c·n/2   = c·n
level 2:   4 calls  × c·n/4   = c·n
  …                                          every level costs c·n
number of levels = log₂ n

total = c·n · log₂ n = O(n log n)
```

Same shape: quicksort's **average** case, building a balanced BST from a sorted array **with slicing**
(without slicing it is Base 5: O(n)), counting inversions, closest pair of points.

## Base 7 — two calls, shrink by 1: `T(n) = 2T(n−1) + O(1)`

```python
def hanoi(n, src, dst, via):
    if n == 0: return
    hanoi(n - 1, src, via, dst)
    print(src, '→', dst)
    hanoi(n - 1, via, dst, src)
```

**Relation:** two calls of size `n − 1`, O(1) work → `T(n) = 2T(n − 1) + c`.

**Solve (recursion tree):** the size only drops by 1, so the tree is `n` levels deep and doubles every level.

```
level k:  2^k calls × c
total = c·(1 + 2 + … + 2^n) = c·(2^(n+1) − 1) = O(2^n)
```

Same shape: subsets by take/skip (`f(i + 1)` with and without `a[i]`), naive 0/1 knapsack, any "include or exclude" recursion **without** memo.

## Base 8 — two calls of different sizes: `T(n) = T(n−1) + T(n−2) + O(1)`

```python
def fib(n):
    if n < 2: return n
    return fib(n - 1) + fib(n - 2)
```

**Relation:** `T(n) = T(n − 1) + T(n − 2) + c`.

**Solve (bound it from both sides):**

* Upper: `T(n − 2) ≤ T(n − 1)`, so `T(n) ≤ 2T(n − 1) + c` → Base 7 → **O(2^n)**.
* Lower: `T(n − 1) ≥ T(n − 2)`, so `T(n) ≥ 2T(n − 2)` → doubles every 2 steps → **Ω(2^(n/2)) ≈ 1.41^n**.
* Exact: guess `T(n) = x^n`; then `x² = x + 1` → `x = (1 + √5)/2 ≈ 1.618` → **Θ(1.618^n)**.

In an interview, "O(2^n)" is the expected answer; say the tight bound is φ^n if asked.

Same shape: naive [Decode Ways](https://leetcode.com/problems/decode-ways/), naive [House Robber](https://leetcode.com/problems/house-robber/) — the reason these problems need memo.

## Base 9 — memoised recursion: (states) × (work per state)

With `@cache`, a state is computed **once**; every later call with the same arguments is an O(1) lookup.
So the relation-and-tree approach over-counts. Use this rule instead:

> **T = (number of distinct states) × (work done inside one call, not counting the recursive calls).**

```python
@cache
def fib(n):
    if n < 2: return n
    return fib(n - 1) + fib(n - 2)
```

States: `n + 1` values of `n`. Work per state: O(1). → **O(n)** (down from O(1.618^n)).

Applied to the [DP file](16-dynamic-programming.md):

| Problem | State | # states | Work per state | Total |
|---|---|---|---|---|
| House Robber | `f(i)` | n | O(1) | O(n) |
| Coin Change | `f(a)` | amount | O(len(coins)) — loop over coins | O(amount · coins) |
| LIS | `f(i)` | n | O(n) — loop over `j < i` | O(n²) |
| LCS | `f(i, j)` | m · n | O(1) | O(m · n) |
| Partition Equal Subset | `f(i, s)` | n · target | O(1) | O(n · target) |
| Burst Balloons | `f(l, r)` | n² | O(n) — loop over `k` | O(n³) |
| Bitmask DP | `f(mask, pos)` | 2ⁿ · n | O(n) — loop over next item | O(2ⁿ · n²) |

**Space:** cache size (= number of states) + recursion depth (the longest chain of calls).

## Base 10 — backtracking: (number of calls) × (work per call)

Backtracking explores every branch, so count the nodes of the recursion tree.

```python
def permutations(nums):
    res = []
    def rec(path, used):
        if len(path) == len(nums): res.append(path[:]); return      # O(n) copy at each leaf
        for i in range(len(nums)):
            if not used[i]:
                used[i] = True; path.append(nums[i])
                rec(path, used)
                path.pop(); used[i] = False
    rec([], [False] * len(nums))
    return res
```

**Relation:** with `k` items left to place, the call loops over all `n` items and recurses on `k` of them →
`T(k) = k·T(k − 1) + O(n)`.

**Solve (unroll):** `n · (n−1) · (n−2) · … · 1 = n!` leaves, each paying an O(n) copy → **O(n · n!)**. (The inner
nodes add up to about `e · n!` calls, still within the same bound.)

The quick rule: **(branching factor)^(depth) × (work per leaf)**.

| Problem | Tree | Total |
|---|---|---|
| [Subsets](https://leetcode.com/problems/subsets/) | 2 choices per element, depth n → 2ⁿ nodes, O(n) copy each | O(n · 2ⁿ) |
| [Permutations](https://leetcode.com/problems/permutations/) | n, n−1, n−2, … choices → n! leaves, O(n) copy each | O(n · n!) |
| [Combinations](https://leetcode.com/problems/combinations/) (n choose k) | C(n, k) leaves, O(k) copy each | O(k · C(n, k)) |
| [Combination Sum](https://leetcode.com/problems/combination-sum/) | up to n choices, depth ≤ target / min(candidates) | O(n^(target/min)) — loose bound |
| [Letter Combinations of a Phone Number](https://leetcode.com/problems/letter-combinations-of-a-phone-number/) | ≤ 4 choices, depth n | O(n · 4ⁿ) |
| [N-Queens](https://leetcode.com/problems/n-queens/) | n choices, then ≤ n−1, … (pruned) | O(n!) |
| [Word Search](https://leetcode.com/problems/word-search/) | each of m·n cells starts a path, ≤ 3 choices, depth L | O(m · n · 3^L) |

---

## The master theorem (divide-and-conquer shortcut)

For `T(n) = a·T(n/b) + O(n^d)` — `a` calls, each on `1/b` of the input, `n^d` work outside the calls.

**Where it comes from.** Level `k` of the recursion tree has `a^k` calls, each of size `n/b^k`:

```
work at level k = a^k · (n / b^k)^d = n^d · (a / b^d)^k
```

So the levels form a geometric series with ratio `r = a / b^d`. Only three things can happen:

| Case | Ratio | What dominates | `T(n)` |
|---|---|---|---|
| `a < b^d` | r < 1, levels shrink | the **top** call | O(n^d) |
| `a = b^d` | r = 1, every level equal | all log n levels | O(n^d · log n) |
| `a > b^d` | r > 1, levels grow | the **leaves** | O(n^(log_b a)) |

Checks against the bases above:

| Relation | a, b, d | Compare | Result |
|---|---|---|---|
| `T(n/2) + O(1)` (binary search) | 1, 2, 0 | 1 = 2⁰ | O(log n) |
| `T(n/2) + O(n)` (quickselect avg) | 1, 2, 1 | 1 < 2¹ | O(n) |
| `2T(n/2) + O(1)` (tree max) | 2, 2, 0 | 2 > 2⁰ | O(n^(log₂2)) = O(n) |
| `2T(n/2) + O(n)` (merge sort) | 2, 2, 1 | 2 = 2¹ | O(n log n) |
| `3T(n/2) + O(n)` (Karatsuba) | 3, 2, 1 | 3 > 2¹ | O(n^(log₂3)) ≈ O(n^1.58) |
| `8T(n/2) + O(n²)` (naive block matrix multiply) | 8, 2, 2 | 8 > 2² | O(n³) |

**It does not apply to `T(n − 1)` relations** (the input shrinks by subtraction, not division). For those:

* `T(n) = T(n − 1) + f(n)` → just add up: `T(n) = f(n) + f(n−1) + … + f(1)`.
* `T(n) = a·T(n − 1) + O(1)` with `a ≥ 2` → O(aⁿ).

---

## Cheat sheet

| Relation | Typical code | Complexity |
|---|---|---|
| `T(n−1) + O(1)` | factorial, linked-list recursion | O(n) |
| `T(n−1) + O(n)` | selection sort, `f(a[1:])`, quicksort worst | O(n²) |
| `T(n/2) + O(1)` | binary search, fast power | O(log n) |
| `T(n/2) + O(n)` | quickselect average | O(n) |
| `2T(n/2) + O(1)` | balanced tree DFS, divide-and-conquer max | O(n) |
| `2T(n/2) + O(n)` | merge sort, quicksort average | O(n log n) |
| `2T(n−1) + O(1)` | Tower of Hanoi, take/skip without memo | O(2ⁿ) |
| `T(n−1) + T(n−2) + O(1)` | naive Fibonacci | O(φⁿ) ≈ O(1.618ⁿ) |
| `n·T(n−1) + O(n)` | permutations | O(n · n!) |
| with `@cache` | any DP | (# states) × (work per state) |

## Recall triggers

* One recursive call, input shrinks by a **constant** → linear chain: add up the work per call.
* One recursive call, input **halves** → log n levels.
* Two or more calls → draw the tree; check whether the levels grow, stay equal or shrink.
* Calls inside a `for` loop → branching factor = loop length → exponential or factorial.
* `@cache` → stop drawing trees; count states.

## Pitfalls

* Forgetting hidden O(n) work: slices (`a[1:]`, `s[:mid]`), string concatenation, `path[:]`, `x in list`, `sorted()` inside the call.
* Treating "two calls" as automatically exponential — `2T(n/2)` is O(n) or O(n log n); only `2T(n − 1)` is O(2ⁿ).
* Using `T(n/2)` for a tree that may be unbalanced — count work per node instead (every node once → O(n)).
* Applying the master theorem to `T(n − 1)` relations.
* Counting a memoised recursion with the full call tree instead of distinct states.
* Ignoring recursion depth in **space**: a chain of n calls is O(n) stack even when no extra data is stored.
