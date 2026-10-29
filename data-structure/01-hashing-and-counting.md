# 01 · Hashing & Counting

## Common-sense idea

A hash map is a **notebook with instant lookup**: "have I seen X before, and what did I note about it?"

Whenever the brute force is *"for each element, scan everything else looking for its partner"*,
the notebook replaces the inner scan: as you walk, **first ask the notebook for your partner, then write yourself in**.

Counting is the special case where the key space is tiny (26 letters, 10 digits): a count array becomes a
**signature** of a string — two strings with the same signature are anagrams, regardless of order.

## The invariant

> At index `i`, the notebook contains exactly what you need to know about everything *before* `i`
> (one-pass), or about the *whole* input (two-pass / preprocess).

The only design question is: **what is the partner, and can I compute it from the current element alone?**

## Base: [Two Sum](https://leetcode.com/problems/two-sum/)

Partner of `x` is `target - x`. Computable from `x` alone → hash map.

```python
def two_sum(nums, target):
    seen = {}                          # value -> index, for everything left of i
    for i, x in enumerate(nums):
        if target - x in seen:         # 1. ask the notebook for my partner
            return [seen[target - x], i]
        seen[x] = i                    # 2. then write myself in
```

**Complexity:** O(n) time · O(n) space — one pass, each notebook lookup is O(1); the map holds up to n values.

Why *ask before write*: so an element never pairs with itself. That ordering is the whole trick;
every "pair" problem reuses it.

## Base: [Valid Anagram](https://leetcode.com/problems/valid-anagram/) (counting signature)

```python
def is_anagram(s, t):
    if len(s) != len(t): return False
    cnt = [0] * 26
    for a, b in zip(s, t):
        cnt[ord(a) - 97] += 1
        cnt[ord(b) - 97] -= 1
    return not any(cnt)
```

**Complexity:** O(n) time · O(1) space — the count array is always 26 long.

One array, +1 for `s`, −1 for `t`; anagram ⇔ everything cancels. (Notion's rule: *"problem about the alphabet → 26-letter dictionary"*.)

## Extensions

| Problem | The twist (what is the "partner"?) | Code delta |
|---|---|---|
| [Contains Duplicate](https://leetcode.com/problems/contains-duplicate/) | partner = myself | `set` |
| [Group Anagrams](https://leetcode.com/problems/group-anagrams/) | key = signature | `key = tuple(cnt)` or `''.join(sorted(w))` → `dict[key].append(w)` |
| **[Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) ★** | "am I a *run start*?" = `x-1` not in set | only run starts walk forward → O(n) |
| **[Valid Sudoku](https://leetcode.com/problems/valid-sudoku/) ★** | map `(r,c)` to a box id | `box = (r//3)*3 + c//3`; three families of `seen` sets |
| **[Encode / Decode Strings](https://leetcode.com/problems/encode-and-decode-strings/) ★** | not hashing — *framing*: length prefix | `f"{len(s)}#{s}"` |
| [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) | count, then bucket by count | `buckets[count].append(val)`, read from the top |
| **[Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) ★** | partner = `prefix - k` | → [02 prefix sum](02-prefix-sum.md) |
| [Two Sum II](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/) (sorted input) | no notebook needed | → [03 two pointers](03-two-pointers.md) |
| [Isomorphic Strings](https://leetcode.com/problems/isomorphic-strings/) / [Word Pattern](https://leetcode.com/problems/word-pattern/) | two notebooks, one per direction | `s2t`, `t2s` must both agree |
| [First Unique Character](https://leetcode.com/problems/first-unique-character-in-a-string/) / [Ransom Note](https://leetcode.com/problems/ransom-note/) | count then scan | `Counter` |
| [Longest Palindrome](https://leetcode.com/problems/longest-palindrome/) (build) | pairs of counts + at most one odd | sum `c//2*2`, +1 if any odd |
| [LRU Cache](https://leetcode.com/problems/lru-cache/) | notebook + recency order | → [17 linked list](17-linked-list.md) |
| [4Sum II](https://leetcode.com/problems/4sum-ii/) (count tuples) | partner = `-(c+d)` for pre-counted `(a+b)` | `Counter(a+b)` then lookup |
| [Copy List with Random Pointer](https://leetcode.com/problems/copy-list-with-random-pointer/) / [Clone Graph](https://leetcode.com/problems/clone-graph/) | notebook old → new | → [11 graph](11-graph-traversal.md) |

### [Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) ★

```python
def longest_consecutive(nums):
    s = set(nums); best = 0
    for x in s:                        # iterate the set, not nums (duplicates)
        if x - 1 not in s:             # only a run START does work
            n = 1
            while x + n in s: n += 1
            best = max(best, n)
    return best
```

**Complexity:** O(n) time · O(n) space — the inner `while` runs only from run starts, so each number is walked at most once in total.

Why O(n): each number is walked over by exactly one run start. If you drop the `x-1` check it becomes O(n²).

### [Valid Sudoku](https://leetcode.com/problems/valid-sudoku/) ★ (index mapping)

```python
def is_valid_sudoku(board):
    rows = [set() for _ in range(9)]
    cols = [set() for _ in range(9)]
    boxes = [set() for _ in range(9)]
    for r in range(9):
        for c in range(9):
            v = board[r][c]
            if v == '.': continue
            b = (r // 3) * 3 + c // 3           # the only "trick"
            if v in rows[r] or v in cols[c] or v in boxes[b]: return False
            rows[r].add(v); cols[c].add(v); boxes[b].add(v)
    return True
```

**Complexity:** O(1) time · O(1) space — the board is fixed at 9×9 (for an n×n board: O(n²) time and space).

Common sense for `b`: there are 3 box-rows and 3 box-columns; `r//3` says which box-row, `c//3` which box-column.

### [Encode / Decode Strings](https://leetcode.com/problems/encode-and-decode-strings/) ★ (framing, not hashing)

How does a network know where one message ends? Either a delimiter (breaks when the data contains it)
or a **length header** (always works). Choose the length header.

```python
def encode(strs):
    return ''.join(f"{len(s)}#{s}" for s in strs)

def decode(s):
    out, i = [], 0
    while i < len(s):
        j = s.index('#', i)            # end of the length field
        n = int(s[i:j])
        out.append(s[j+1 : j+1+n])
        i = j + 1 + n
    return out
```

**Complexity:** O(L) time · O(L) space for both `encode` and `decode`, L = total characters across all strings.

### [Top K Frequent](https://leetcode.com/problems/top-k-frequent-elements/) (bucket by count)

```python
def top_k_frequent(nums, k):
    cnt = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]   # a value appears at most n times
    for v, c in cnt.items(): buckets[c].append(v)
    out = []
    for c in range(len(buckets) - 1, 0, -1):
        out.extend(buckets[c])
        if len(out) >= k: return out[:k]
```

**Complexity:** O(n) time · O(n) space — counting plus n+1 buckets; no sort needed.

Counting sort in disguise: the "key space" (counts 0..n) is small, so bucket instead of heap/sort.

## Recall triggers

* "pair / two elements / complement / seen before" → hash map, ask-then-write.
* "anagram / permutation of a string / same letters" → 26-count signature.
* "consecutive / sequence from a set" → set + run-start check.
* "frequency / most common / top k" → `Counter`, then bucket (O(n)) or heap (O(n log k)).
* Input is **sorted** → you probably don't need a hash map (two pointers / binary search).
* Input values are small integers **1..n** → index-as-hash tricks ([06](06-sorting-and-index-tricks.md)).

## Pitfalls

* Writing to the map before querying (self-pairing).
* Using a `list` for membership (`in` is O(n)) where a `set` is needed.
* Counting problems: using a dict when a fixed-size array is simpler and lets you compare with `==`.
