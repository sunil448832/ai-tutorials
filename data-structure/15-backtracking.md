# 15 · Backtracking

## Common-sense idea

Exploring a maze with a pencil. At each fork: **choose** a corridor, **walk** it, and if it dead-ends,
**erase back to the fork** and try the next one. The code shape is always

```
choose → recurse → un-choose
```

The *un-choose* (`pop`) is what lets one `path` list be reused for every branch.

## The invariant

> `path` is exactly the sequence of choices on the current root-to-here route — no more, no less.
> Every recursive call receives a state from which the remaining choices are well-defined (`start`, `used`, `remaining`).

## Base: [Subsets](https://leetcode.com/problems/subsets/)

Order the elements; at each level only consider elements **after** the last one chosen (`start`). That
single rule makes every subset appear exactly once. Every node of the recursion tree *is* a subset, so record on entry.

```python
def subsets(nums):
    res = []
    def rec(start, path):
        res.append(path[:])                    # record: every node is an answer
        for i in range(start, len(nums)):
            path.append(nums[i])               # choose
            rec(i + 1, path)                   # explore (no reuse → i+1)
            path.pop()                         # un-choose
    rec(0, [])
    return res
```

**Complexity:** O(n·2ⁿ) time — 2ⁿ subsets, each copied in O(n) · O(n) recursion space (output O(n·2ⁿ)).

## The three knobs (turn them and you get the whole family)

1. **Candidates** for the next choice: `i+1` onward (no reuse) · `i` onward (reuse allowed) · all unused (permutations) · structural (next row, next cut, 4 neighbours).
2. **When to record**: every node (subsets) · leaf only (`len == k`, `remaining == 0`, `row == n`).
3. **Dedupe**: sort, then `if i > start and nums[i] == nums[i-1]: continue` (skip an equal *sibling*).
   Plus **pruning**: stop early when the partial path can't succeed (`cand > remaining`, column conflict).

| Problem | Candidates | Record when | Dedupe / prune |
|---|---|---|---|
| [Subsets](https://leetcode.com/problems/subsets/) | `i+1` | every node | — |
| [Subsets II](https://leetcode.com/problems/subsets-ii/) | `i+1` | every node | sort + skip equal sibling |
| [Combinations](https://leetcode.com/problems/combinations/) (k of n) | `i+1` | `len(path) == k` | prune if not enough left |
| [Combination Sum](https://leetcode.com/problems/combination-sum/) | `i` (reuse) | `remaining == 0` | sort; `break` when `cand > remaining` |
| [Combination Sum II](https://leetcode.com/problems/combination-sum-ii/) | `i+1` | `remaining == 0` | skip equal sibling |
| [Combination Sum III](https://leetcode.com/problems/combination-sum-iii/) | `i+1` over 1..9 | `len == k and remaining == 0` | |
| [Permutations](https://leetcode.com/problems/permutations/) | any `not used[i]` | `len == n` | — |
| [Permutations II](https://leetcode.com/problems/permutations-ii/) | any unused | `len == n` | sorted; skip if `nums[i]==nums[i-1] and not used[i-1]` |
| [Letter Combinations of a Phone Number](https://leetcode.com/problems/letter-combinations-of-a-phone-number/) | letters of next digit | `len == len(digits)` | — |
| [Generate Parentheses](https://leetcode.com/problems/generate-parentheses/) | `(` if `open < n`; `)` if `close < open` | `len == 2n` | the rule *is* the prune |
| [Palindrome Partitioning](https://leetcode.com/problems/palindrome-partitioning/) | next cut end `j` | `i == len(s)` | only if `s[i:j]` is a palindrome |
| [Word Search](https://leetcode.com/problems/word-search/) | 4 neighbours | `idx == len(word)` | mark cell, unmark after |
| [N-Queens](https://leetcode.com/problems/n-queens/) | columns of the next row | `row == n` | sets for cols / both diagonals |
| [Sudoku Solver](https://leetcode.com/problems/sudoku-solver/) | digits 1–9 for the next empty cell | board full | row/col/box sets |
| [Restore IP Addresses](https://leetcode.com/problems/restore-ip-addresses/) | next 1–3 chars | 4 parts & string consumed | 0–255, no leading 0 |
| [Word Break II](https://leetcode.com/problems/word-break-ii/) / [Expression Add Operators](https://leetcode.com/problems/expression-add-operators/) | next split | end of string | memo / carry `prev` operand |
| **kSum ★** | `i+1` | `k == 2` → two pointers | skip equal sibling ([03](03-two-pointers.md)) |
| [Splitting a String Into Descending Consecutive Values](https://leetcode.com/problems/splitting-a-string-into-descending-consecutive-values/) | next prefix | end | numeric rule |

## Worked variants

```python
def permute(nums):
    res = []; used = [False] * len(nums)
    def rec(path):
        if len(path) == len(nums): res.append(path[:]); return
        for i in range(len(nums)):
            if used[i]: continue
            used[i] = True; path.append(nums[i])
            rec(path)
            path.pop(); used[i] = False
    rec([])
    return res

def combination_sum(cands, target):
    cands.sort(); res = []
    def rec(start, remaining, path):
        if remaining == 0: res.append(path[:]); return
        for i in range(start, len(cands)):
            if cands[i] > remaining: break          # sorted → nothing further can fit
            path.append(cands[i])
            rec(i, remaining - cands[i], path)      # i, not i+1: reuse allowed
            path.pop()
    rec(0, target, [])
    return res

def generate_parenthesis(n):
    res = []
    def rec(s, open_, close):
        if len(s) == 2 * n: res.append(s); return
        if open_ < n:      rec(s + '(', open_ + 1, close)
        if close < open_:  rec(s + ')', open_, close + 1)
    rec('', 0, 0)
    return res

def solve_n_queens(n):
    res = []; cols = set(); d1 = set(); d2 = set(); placed = []
    def rec(r):
        if r == n:
            res.append(['.' * q + 'Q' + '.' * (n - q - 1) for q in placed]); return
        for c in range(n):
            if c in cols or (r - c) in d1 or (r + c) in d2: continue
            cols.add(c); d1.add(r - c); d2.add(r + c); placed.append(c)
            rec(r + 1)
            cols.remove(c); d1.remove(r - c); d2.remove(r + c); placed.pop()
    rec(0)
    return res

def exist(board, word):                              # Word Search
    R, C = len(board), len(board[0])
    def rec(r, c, i):
        if i == len(word): return True
        if not (0 <= r < R and 0 <= c < C) or board[r][c] != word[i]: return False
        tmp, board[r][c] = board[r][c], '#'          # choose (mark visited)
        found = any(rec(r + dr, c + dc, i + 1) for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)))
        board[r][c] = tmp                            # un-choose
        return found
    return any(rec(r, c, 0) for r in range(R) for c in range(C))

def partition(s):                                    # Palindrome Partitioning
    res = []
    def rec(i, path):
        if i == len(s): res.append(path[:]); return
        for j in range(i + 1, len(s) + 1):
            p = s[i:j]
            if p == p[::-1]:
                path.append(p); rec(j, path); path.pop()
    rec(0, [])
    return res
```

**Complexity:**

- `permute`: O(n·n!) time · O(n) extra space
- `combination_sum`: O(N^(T/m + 1)) time worst case, N = candidates, T = target, m = smallest candidate · O(T/m) recursion depth
- `generate_parenthesis`: O(4ⁿ/√n) results (Catalan number), each O(n) to build · O(n) recursion depth
- `solve_n_queens`: O(n!) time — row r has at most n − r safe columns · O(n) space for the sets
- `exist`: O(R·C·3^L) time, L = len(word) — after the first step there are ≤ 3 unvisited directions · O(L) recursion depth
- `partition`: O(n·2ⁿ) time — 2ⁿ⁻¹ ways to cut, O(n) palindrome checks/copies · O(n) recursion depth

Common sense for the N-Queens diagonals: along a `\` diagonal `r − c` is constant; along a `/` diagonal `r + c` is constant.

## Backtracking → DP

If the same state (e.g. `(i, remaining)`) is reached many times **and** you only need a count / min / max
rather than every solution, memoise the recursion — that is DP ([16](16-dynamic-programming.md)).
"List all" → backtracking. "How many / best" → DP.

## Recall triggers

* "all subsets / combinations / permutations / partitions / placements / paths" → backtracking.
* "generate valid …" → backtracking with the validity rule as the prune.
* Grid + "find a word / path exists using each cell once" → DFS with mark/unmark.
* Duplicates in input + "unique results" → sort + skip equal sibling.

## Pitfalls

* `res.append(path)` instead of `res.append(path[:])` (all results alias the same list).
* Forgetting to un-choose (or un-marking the grid cell).
* Using a `set` of tuples to dedupe instead of the sibling-skip (exponential blow-up before dedupe).
* Reuse allowed but passing `i+1` (or vice versa).
