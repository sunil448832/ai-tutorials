# 06 · Sorting & Index Tricks

A toolbox file. Part A is "know each sort in one sentence and know which *piece* of it gets reused".
Part B is the family of "the array index is itself a hash key" tricks from your Notion page.

---

## A. Sorting — one sentence each, and what you reuse

| Sort | One-sentence picture | Cost | The reusable piece |
|---|---|---|---|
| Selection ★ | repeatedly find the min of the unsorted part and swap it to the front | O(n²), ≤ n−1 swaps | — |
| Insertion | take the next card and slide it left into place | O(n²); O(n) if nearly sorted | shell sort = insertion with gaps |
| Shell ★ | insertion sort with gap `n/2, n/4, …, 1` so far elements move early | ~O(n^1.5), in place | — |
| Merge ★ | split in half, sort each, **merge** two sorted lists | O(n log n), stable, extra memory | the merge step (merge lists, count inversions, external sort) |
| Quick ★ | pick a pivot, **partition** `< = >`, recurse on each side | O(n log n) avg, in place | the partition step (quickselect, Sort Colors) |
| Counting ★ | small integer range → count each value, write them out | O(n + range) | bucketing (Top-K Frequent, Sort Characters by Frequency) |
| Heap | push everything, pop everything | O(n log n), in place | the heap itself → [10](10-heap.md) |
| Python `sort` | Timsort (merge + insertion), stable, `key=` | O(n log n) | sort as *preprocessing* for two pointers / greedy / intervals |

```python
def merge(a, b):                        # THE reusable step of merge sort
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]: out.append(a[i]); i += 1
        else:            out.append(b[j]); j += 1
    out.extend(a[i:]); out.extend(b[j:])
    return out

def merge_sort(a):
    if len(a) <= 1: return a
    m = len(a) // 2
    return merge(merge_sort(a[:m]), merge_sort(a[m:]))

def quick_sort(a):                      # the clear 3-way version (Notion's)
    if len(a) <= 1: return a
    p = a[len(a) // 2]
    return (quick_sort([x for x in a if x < p]) + [x for x in a if x == p]
            + quick_sort([x for x in a if x > p]))

def quickselect(a, k):                  # k-th largest in O(n) average — the interview favourite
    p = random.choice(a)
    big   = [x for x in a if x > p]
    eq    = [x for x in a if x == p]
    small = [x for x in a if x < p]
    if k <= len(big):           return quickselect(big, k)
    if k <= len(big) + len(eq): return p
    return quickselect(small, k - len(big) - len(eq))

def counting_sort(a):                   # when values live in a small known range
    lo, hi = min(a), max(a)
    cnt = [0] * (hi - lo + 1)
    for x in a: cnt[x - lo] += 1
    out = []
    for v, c in enumerate(cnt): out.extend([v + lo] * c)
    return out
```

**Complexity:**

- `merge`: O(len(a) + len(b)) time · O(len(a) + len(b)) space
- `merge_sort`: O(n log n) time (every case) · O(n) space
- `quick_sort`: O(n log n) average, O(n²) worst (bad pivots) · O(n) space for the new lists
- `quickselect`: O(n) average, O(n²) worst · O(n) space
- `counting_sort`: O(n + R) time · O(n + R) space, R = max − min + 1

Common sense for quickselect: after one partition you *know* which bucket holds the k-th largest, so you
throw the other two away. Expected work n + n/2 + n/4 + … = 2n.

Where sorting is the **first line** of the solution: Merge Intervals, Meeting Rooms, 3Sum, Non-overlapping
Intervals, Kruskal, Largest Number (custom comparator), Relative Sort, Sort by frequency, H-Index.

---

## B. Index tricks — "the index is the hash key"

### Common-sense idea

When the values are integers in a known range (`0..n-1` or `1..n`), the array itself can be the hash map:
*value `v` "belongs" at index `v-1`*. Everything in this family is "send everyone to their own seat and
see who's missing / who's doubled".

### 1. [Rotate Array](https://leetcode.com/problems/rotate-array/) ★ (reverse three times)

Picture a line of people; rotating right by `k` means the last `k` go to the front.
**Reverse the whole line**: the last `k` are now in front — but each group is backwards.
**Reverse each group** to fix the order.

```python
def rotate(a, k):
    n = len(a); k %= n
    def rev(i, j):
        while i < j:
            a[i], a[j] = a[j], a[i]; i += 1; j -= 1
    rev(0, n - 1); rev(0, k - 1); rev(k, n - 1)
```

**Complexity:** O(n) time · O(1) space — each element is swapped at most twice.

Same trick: reverse words in a string in place (reverse all, then each word); rotate a matrix (transpose,
then reverse each row).

### 2. Minimum Swaps to Sort ★ (cycles)

Every element knows where it *belongs*. Follow "where do I go?" from an index and you come back to where you
started → a **cycle**. A cycle of length `L` needs exactly `L−1` swaps (each swap seats one person for good).

```python
def min_swaps(a):
    pos = sorted(range(len(a)), key=lambda i: a[i])  # pos[i] = original index of the i-th smallest
    seen = [False] * len(a); swaps = 0
    for i in range(len(a)):
        if seen[i] or pos[i] == i: continue
        L = 0; j = i
        while not seen[j]:
            seen[j] = True; j = pos[j]; L += 1
        swaps += L - 1
    return swaps
```

**Complexity:** O(n log n) time (the sort dominates; the cycle walk is O(n)) · O(n) space.

(Notion's note: selection sort also counts swaps but gives an upper bound; cycles give the exact minimum.)

### 3. Cyclic sort — [First Missing Positive](https://leetcode.com/problems/first-missing-positive/)

Everyone has a numbered seat. Walk the row; whenever the person at `i` isn't in their seat and their seat
exists and isn't already correctly taken, swap them to it. Repeat at the same `i` (a new person arrived).
Afterwards, the first seat with the wrong person is the missing number.

```python
def first_missing_positive(a):
    n = len(a)
    for i in range(n):
        while 1 <= a[i] <= n and a[a[i] - 1] != a[i]:
            j = a[i] - 1
            a[i], a[j] = a[j], a[i]
    for i in range(n):
        if a[i] != i + 1: return i + 1
    return n + 1
```

**Complexity:** O(n) time — every swap puts one value into its final slot, so there are ≤ n swaps in total · O(1) space.

O(n): every swap seats someone permanently.

### 4. Mark by sign — [Find All Duplicates](https://leetcode.com/problems/find-all-duplicates-in-an-array/) / [Disappeared Numbers](https://leetcode.com/problems/find-all-numbers-disappeared-in-an-array/)

Instead of moving people, **flip a flag at their seat**: visit `v` → negate `a[v-1]`. Seeing an already-
negative seat means `v` was seen before; seats still positive at the end were never visited.

```python
def find_duplicates(a):
    res = []
    for x in a:
        i = abs(x) - 1
        if a[i] < 0: res.append(abs(x))
        a[i] = -abs(a[i])
    return res
```

**Complexity:** O(n) time · O(1) extra space — the signs in the input are the "visited" marks; output not counted.

### 5. Index as a linked list — [Find the Duplicate Number](https://leetcode.com/problems/find-the-duplicate-number/)

`i → a[i]` is a pointer. One value repeated ⇒ two indices point to the same place ⇒ a cycle whose
entry is the duplicate. Floyd's tortoise–hare → [17 linked list](17-linked-list.md).

### Extensions table

| Problem | Trick | One-liner |
|---|---|---|
| [Missing Number](https://leetcode.com/problems/missing-number/) (0..n) | arithmetic / XOR | `n*(n+1)//2 - sum`, or XOR all indices and values |
| [Set Mismatch](https://leetcode.com/problems/set-mismatch/) | mark by sign | negative twice → dup; never negative → missing |
| [Couples Holding Hands](https://leetcode.com/problems/couples-holding-hands/) | cycles over pairs | swaps = pairs − cycles |
| [Array Nesting](https://leetcode.com/problems/array-nesting/) | follow `i → a[i]`, longest cycle | visited marks |
| [Find All Numbers Disappeared](https://leetcode.com/problems/find-all-numbers-disappeared-in-an-array/) | mark by sign | positive seats at the end |
| [Kth Missing Positive Number](https://leetcode.com/problems/kth-missing-positive-number/) | binary search on `a[i] - (i+1)` | → [08](08-binary-search.md) |
| [Wiggle Sort](https://leetcode.com/problems/wiggle-sort/) / Rearrange | swap by parity of index | in place |

## Recall triggers

* "values in 1..n", "O(1) extra space", "missing / duplicate / appears twice" → seat tricks.
* "rotate" → three reversals.
* "minimum swaps" → cycle decomposition.
* "k-th largest / smallest, O(n)" → quickselect (or heap of size k).
* "values in a small range" → counting / bucket.
