# Coding-Interview Patterns — learn ~30 base questions, solve the rest by "what's the twist?"

Everything from your Notion page (★) is here, regrouped by **pattern** instead of by data structure,
plus the patterns the page was missing (backtracking, DP, linked list, intervals, bits).

The goal of each file is the same: give you **one physical/common-sense picture** and **one invariant**
per pattern, derive the base code from that picture (so it is re-derivable, not memorised), and then show
every extension as a one-line *twist* on the base.

## How to use this (the drill that actually builds recall)

1. Read only the **Common-sense idea** and **The invariant** of a pattern. Close the file.
2. Write the **base problem** from the invariant alone. Compare. If yours differs, ask:
   *did I break the invariant, or is this just style?*
3. For each **extension**, read only the *twist* column and attempt it. The twist is the only new thing.
4. Daily 2-minute drill: open a random LeetCode title, say aloud
   **(a)** what it smells like → **(b)** the pattern → **(c)** the invariant → **(d)** the twist vs. the base.
   If you can say those four things, you can write the code.

## The pattern map — "what the problem smells like" → pattern → base question

| It smells like… | Pattern | Base question(s) | File |
|---|---|---|---|
| "find a partner / have I seen this before?" | Hash map | [Two Sum](https://leetcode.com/problems/two-sum/) | [01](01-hashing-and-counting.md) |
| Tiny alphabet (26 letters, 10 digits) | Counting array (signature) | [Valid Anagram](https://leetcode.com/problems/valid-anagram/) | [01](01-hashing-and-counting.md) |
| Sum/count of a **range** or subarray; values may be negative | Prefix sum (+ hash map) | [Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) ★ | [02](02-prefix-sum.md) |
| **Sorted** array + pair/triple with a target; in-place partition | Two pointers | [Two Sum II](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/) ★, [Sort Colors](https://leetcode.com/problems/sort-colors/) ★ | [03](03-two-pointers.md) |
| Longest/shortest/count **substring or subarray** with a monotonic condition | Sliding window | [Longest Substring w/o Repeating](https://leetcode.com/problems/longest-substring-without-repeating-characters/) ★ | [04](04-sliding-window.md) |
| Best subarray ending here: "continue or restart?" | Kadane / running best | [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) ★ | [05](05-kadane-and-voting.md) |
| Element appearing > n/k times in O(1) space | Boyer–Moore voting | [Majority Element](https://leetcode.com/problems/majority-element/) ★ | [05](05-kadane-and-voting.md) |
| Values in 1..n, O(1) space, missing/duplicate; rotations; swaps | Index tricks / cyclic sort | [Rotate Array](https://leetcode.com/problems/rotate-array/) ★, [First Missing Positive](https://leetcode.com/problems/first-missing-positive/) | [06](06-sorting-and-index-tricks.md) |
| Nearest greater/smaller; matching brackets; nesting; "most recent unfinished thing" | (Monotonic) stack | [Daily Temperatures](https://leetcode.com/problems/daily-temperatures/) ★, [Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) | [07](07-stack.md) |
| Sorted / monotonic yes-no question; "minimum X such that feasible(X)" | Binary search = *first true* | lower_bound ★, [Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) | [08](08-binary-search.md) |
| Tree: ask children, combine answers | Tree DFS returning a summary | [Max Depth](https://leetcode.com/problems/maximum-depth-of-binary-tree/) → [Validate BST](https://leetcode.com/problems/validate-binary-search-tree/) ★ | [09](09-tree.md) |
| Tree: change the structure | Rewire via return value | [Insert](https://leetcode.com/problems/insert-into-a-binary-search-tree/) ★ / [Delete](https://leetcode.com/problems/delete-node-in-a-bst/) ★ in BST | [09](09-tree.md) |
| Tree: by levels, nearest, width | BFS | [Level Order](https://leetcode.com/problems/binary-tree-level-order-traversal/) ★ | [09](09-tree.md) |
| Many prefix queries on a word set | Trie | [Implement Trie](https://leetcode.com/problems/implement-trie-prefix-tree/) ★ | [09](09-tree.md) |
| Repeatedly need the current min/max from a changing set; top-k; merge k sorted; scheduling | Heap | [Kth Largest](https://leetcode.com/problems/kth-largest-element-in-an-array/), [Merge K Lists](https://leetcode.com/problems/merge-k-sorted-lists/), [Task Scheduler](https://leetcode.com/problems/task-scheduler/) ★ | [10](10-heap.md) |
| Connected regions, reachability, flood | DFS / BFS on graph or grid | [Number of Islands](https://leetcode.com/problems/number-of-islands/) | [11](11-graph-traversal.md) |
| Shortest path with **unit** steps, "minimum minutes/moves" | BFS (often multi-source) | [Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) | [11](11-graph-traversal.md) |
| Ordering with prerequisites; cycle in a directed graph | Topological sort | [Course Schedule](https://leetcode.com/problems/course-schedule/) ★ | [12](12-topological-sort-and-cycles.md) |
| Edges arrive one by one; group things that are "the same" | Union–Find | [Redundant Connection](https://leetcode.com/problems/redundant-connection/) ★, [Accounts Merge](https://leetcode.com/problems/accounts-merge/) ★ | [13](13-union-find.md) |
| Shortest path with **weights** | Dijkstra / Bellman–Ford / Floyd–Warshall | [Network Delay Time](https://leetcode.com/problems/network-delay-time/) ★ | [14](14-shortest-paths.md) |
| "List **all** combinations / permutations / placements" | Backtracking | [Subsets](https://leetcode.com/problems/subsets/), [Permutations](https://leetcode.com/problems/permutations/) | [15](15-backtracking.md) |
| "Number of ways / min cost / max value / is it possible" with overlapping sub-choices | Dynamic programming | [House Robber](https://leetcode.com/problems/house-robber/), [Coin Change](https://leetcode.com/problems/coin-change/), [LCS](https://leetcode.com/problems/longest-common-subsequence/), [Partition Equal Subset](https://leetcode.com/problems/partition-equal-subset-sum/) | [16](16-dynamic-programming.md) |
| Linked list: reverse, middle, cycle, k-group | Pointer surgery / fast–slow | [Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/), [Linked List Cycle](https://leetcode.com/problems/linked-list-cycle/) | [17](17-linked-list.md) |
| Intervals, meetings, calendars | Sort + sweep | [Merge Intervals](https://leetcode.com/problems/merge-intervals/) | [18](18-intervals-greedy-math-bits.md) |
| Primes, gcd, XOR tricks | Math / bits | Prime check ★, [Single Number](https://leetcode.com/problems/single-number/) | [18](18-intervals-greedy-math-bits.md) |

## The minimum set (≈30 base questions)

If you can derive each of these from its invariant, every extension in these files is a one-line twist.

| # | Base question | Pattern it anchors |
|---|---|---|
| 1 | [Two Sum](https://leetcode.com/problems/two-sum/) | hash map "partner lookup" |
| 2 | [Valid Anagram](https://leetcode.com/problems/valid-anagram/) | counting signature |
| 3 | [Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) ★ | set + "am I a run start?" |
| 4 | [Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) ★ | prefix sum + hash |
| 5 | [3Sum](https://leetcode.com/problems/3sum/) ★ (via [Two Sum II](https://leetcode.com/problems/two-sum-ii-input-array-is-sorted/)) | opposite-end two pointers |
| 6 | [Sort Colors](https://leetcode.com/problems/sort-colors/) ★ | partition (Dutch flag) pointers |
| 7 | [Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/) ★ | "longest" window |
| 8 | [Minimum Window Substring](https://leetcode.com/problems/minimum-window-substring/) ★ | "shortest" window + need/have |
| 9 | [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) ★ | Kadane |
| 10 | [Majority Element](https://leetcode.com/problems/majority-element/) ★ | voting |
| 11 | [Rotate Array](https://leetcode.com/problems/rotate-array/) ★ + [First Missing Positive](https://leetcode.com/problems/first-missing-positive/) | index tricks / cyclic sort |
| 12 | [Daily Temperatures](https://leetcode.com/problems/daily-temperatures/) ★ | monotonic stack |
| 13 | [Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) | plain stack |
| 14 | lower_bound ★ + [Search in Rotated Sorted Array](https://leetcode.com/problems/search-in-rotated-sorted-array/) ★ | binary search as "first true" |
| 15 | [Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) | binary search on the answer |
| 16 | [Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/) + [Linked List Cycle](https://leetcode.com/problems/linked-list-cycle/) | pointer surgery, fast–slow |
| 17 | [Max Depth](https://leetcode.com/problems/maximum-depth-of-binary-tree/) → [Validate BST](https://leetcode.com/problems/validate-binary-search-tree/) ★ | tree DFS returning a summary |
| 18 | [Delete Node in a BST](https://leetcode.com/problems/delete-node-in-a-bst/) ★ | rewire via return |
| 19 | [Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/) ★ | tree BFS |
| 20 | [Construct Binary Tree from Preorder & Inorder](https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) ★ | split by root |
| 21 | [Implement Trie](https://leetcode.com/problems/implement-trie-prefix-tree/) ★ | trie |
| 22 | [Kth Largest Element](https://leetcode.com/problems/kth-largest-element-in-an-array/) + [Merge K Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/) | heap: top-k, k-way merge |
| 23 | [Task Scheduler](https://leetcode.com/problems/task-scheduler/) ★ | heap + cooldown queue |
| 24 | [Number of Islands](https://leetcode.com/problems/number-of-islands/) | grid DFS / components |
| 25 | [Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) | multi-source BFS |
| 26 | [Course Schedule](https://leetcode.com/problems/course-schedule/) ★ | topological sort / cycle |
| 27 | [Redundant Connection](https://leetcode.com/problems/redundant-connection/) ★ | union–find |
| 28 | [Network Delay Time](https://leetcode.com/problems/network-delay-time/) ★ | Dijkstra |
| 29 | [Subsets](https://leetcode.com/problems/subsets/) + [Permutations](https://leetcode.com/problems/permutations/) | backtracking knobs |
| 30 | [House Robber](https://leetcode.com/problems/house-robber/) + [Coin Change](https://leetcode.com/problems/coin-change/) | 1-D DP (take/skip, unbounded) |
| 31 | [Longest Common Subsequence](https://leetcode.com/problems/longest-common-subsequence/) + [Partition Equal Subset Sum](https://leetcode.com/problems/partition-equal-subset-sum/) | 2-D DP, 0/1 knapsack |
| 32 | [Merge Intervals](https://leetcode.com/problems/merge-intervals/) | sort + sweep |

## Suggested order

01 → 02 → 03 → 04 → 05 → 07 → 08 → 17 → 09 → 10 → 11 → 12 → 13 → 14 → 15 → 16 → 06 → 18

(06 and 18 are "toolbox" files — read them once, revisit when a problem points there.)

[19](19-recursion-time-complexity.md) — how to find the time complexity of a recursive function: write `T(n)` from
the code, then solve it (unrolling, recursion tree, master theorem, memo = states × work). Read it alongside 08, 15 and 16.

## Conventions

* Python 3, as on your Notion page. `heapq`, `deque`, `bisect`, `Counter`, `defaultdict` are assumed imported.
* Every code block is derived from the invariant stated just above it. If a line looks arbitrary, re-read the invariant — it isn't.
* "Twist" tables list what changes relative to the base. If a twist needs more than one line, the problem is probably two patterns composed; the table says which.
