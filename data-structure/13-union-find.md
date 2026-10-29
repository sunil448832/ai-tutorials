# 13 · Union–Find (Disjoint Set Union)

## Common-sense idea

**Friend circles.** Each person points to a representative. "Are we in the same circle?" = do we end up at
the same representative. "Merge two circles" = make one representative point to the other.

Two cheap tricks make it almost O(1):
* **Path compression** — once you learn who your real boss is, point to them directly next time.
* **Union by size/rank** — attach the smaller circle under the bigger one so chains stay short.

Use it when **edges arrive one at a time** and you need "connected?" after each, or when you need to
**group things by an equivalence** (same account, same island, equal variables).

## The invariant

> `find(x)` returns the same root for every member of a set, and different roots for different sets.
> `union` returns `False` iff the two were *already* connected — that's your cycle detector.

## Base: [Number of Connected Components](https://leetcode.com/problems/number-of-connected-components-in-an-undirected-graph/)

```python
class DSU:
    def __init__(self, n):
        self.p = list(range(n)); self.sz = [1] * n; self.count = n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]          # path halving: skip a generation
            x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b: return False                     # already connected → this edge closes a cycle
        if self.sz[a] < self.sz[b]: a, b = b, a
        self.p[b] = a; self.sz[a] += self.sz[b]; self.count -= 1
        return True

def count_components(n, edges):
    d = DSU(n)
    for a, b in edges: d.union(a, b)
    return d.count
```

**Complexity:** `find`/`union` amortised O(α(n)) ≈ O(1) with union by size + path halving; `count_components` O(n + E·α(n)) time · O(n) space.

## Extensions

| Problem | Twist | Code delta |
|---|---|---|
| **[Redundant Connection](https://leetcode.com/problems/redundant-connection/) ★** | process edges in order; the first `union` that returns `False` is the answer | one loop |
| [Graph Valid Tree](https://leetcode.com/problems/graph-valid-tree/) | no union fails **and** `count == 1` (equivalently `len(edges) == n−1` and connected) | |
| **[Accounts Merge](https://leetcode.com/problems/accounts-merge/) ★** | union every email in an account with its first email; group emails by root; attach the name; sort | dict-keyed DSU |
| [Number of Islands II](https://leetcode.com/problems/number-of-islands-ii/) (online additions) | add land, union with land neighbours, `count` after each | grid id = `r*C + c` |
| [Number of Provinces](https://leetcode.com/problems/number-of-provinces/) | adjacency matrix → union | |
| [Satisfiability of Equality Equations](https://leetcode.com/problems/satisfiability-of-equality-equations/) | union all `a==b`, then any `a!=b` with same root → false | two passes |
| [Smallest String With Swaps](https://leetcode.com/problems/smallest-string-with-swaps/) | union swappable indices; sort chars within each group | groups → sorted |
| [Most Stones Removed](https://leetcode.com/problems/most-stones-removed-with-same-row-or-column/) | union stones sharing a row or column; answer = stones − components | row/col ids |
| [Longest Consecutive Sequence](https://leetcode.com/problems/longest-consecutive-sequence/) (alt) | union `x` with `x+1` | |
| [Similar String Groups](https://leetcode.com/problems/similar-string-groups/) | union similar pairs | O(n²·L) |
| [Evaluate Division](https://leetcode.com/problems/evaluate-division/) (alt) | **weighted** union–find storing ratio to parent | → [14](14-shortest-paths.md) |
| [Min Cost to Connect All Points](https://leetcode.com/problems/min-cost-to-connect-all-points/) / Kruskal MST | sort edges by weight, take an edge iff `union` succeeds | |
| [Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/) (alt) | Kruskal-style: add edges by weight until start and end connect | |
| [Regions Cut By Slashes](https://leetcode.com/problems/regions-cut-by-slashes/) / [Swim in Rising Water](https://leetcode.com/problems/swim-in-rising-water/) (alt) | cells split into parts; union | |
| [Count Unreachable Pairs](https://leetcode.com/problems/count-unreachable-pairs-of-nodes-in-an-undirected-graph/) | sizes of components → pairwise products | `sz` |

### [Redundant Connection](https://leetcode.com/problems/redundant-connection/) ★

```python
def find_redundant_connection(edges):
    d = DSU(len(edges) + 1)                         # nodes are 1..n
    for a, b in edges:
        if not d.union(a, b): return [a, b]         # endpoints already connected → cycle edge
```

**Complexity:** O(n·α(n)) time · O(n) space.

Common sense: a tree has exactly `n−1` edges; the extra one is the first edge that connects two nodes
already in the same circle.

### [Accounts Merge](https://leetcode.com/problems/accounts-merge/) ★ (dict-keyed DSU over strings)

```python
def accounts_merge(accounts):
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)

    owner = {}
    for name, *emails in accounts:
        for e in emails:
            owner[e] = name
            union(e, emails[0])                     # everyone in this account joins the first email
    groups = defaultdict(list)
    for e in owner: groups[find(e)].append(e)       # group by root
    return [[owner[root]] + sorted(es) for root, es in groups.items()]
```

**Complexity:** O(N log N) time, N = total emails (sorting each group dominates; the unions are ≈ O(N)) · O(N) space.

### Kruskal — [Min Cost to Connect All Points](https://leetcode.com/problems/min-cost-to-connect-all-points/)

```python
def min_cost_connect_points(pts):
    n = len(pts); edges = []
    for i in range(n):
        for j in range(i + 1, n):
            edges.append((abs(pts[i][0] - pts[j][0]) + abs(pts[i][1] - pts[j][1]), i, j))
    edges.sort(); d = DSU(n); cost = 0
    for w, i, j in edges:
        if d.union(i, j):                           # cheapest edge that doesn't form a cycle
            cost += w
            if d.count == 1: break
    return cost
```

**Complexity:** O(n² log n) time — n²/2 edges are built and sorted · O(n²) space for the edge list.

Common sense: always take the cheapest edge that *connects two different circles*; an edge inside a circle
is wasted money.

## Union–Find vs DFS/BFS

| Situation | Prefer |
|---|---|
| static graph, one connectivity query | DFS/BFS |
| edges added incrementally, queries interleaved | Union–Find |
| grouping by equivalence (same email/variable/row) | Union–Find |
| need paths/distances, not just "connected?" | DFS/BFS |
| undirected cycle detection while building | Union–Find |

## Recall triggers

* "merge / group / same component / connected after each operation" → Union–Find.
* "redundant / extra edge / valid tree" → first failing union.
* "minimum spanning / connect all with min cost" → Kruskal (sort + union).
* Strings or arbitrary keys as nodes → dict-based DSU with `setdefault`.

## Pitfalls

* Forgetting to `find` before comparing (comparing `parent[a] == parent[b]` instead of roots).
* 1-indexed nodes (Redundant Connection) → size the array `n+1`.
* Union by size without updating `count` — then "number of components" is wrong.
