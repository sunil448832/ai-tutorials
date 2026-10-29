# 12 · Topological Sort & Cycle Detection

## Common-sense idea

Getting dressed: socks before shoes, shirt before jacket. A **topological order** is any order in which
every arrow points forward.

**Kahn's algorithm** = "do whatever has no remaining prerequisites": repeatedly take something with
in-degree 0, remove it, and release its dependents. If you get stuck before taking everything, some people
are waiting on each other in a circle → **cycle**.

**DFS version** = three colours: white (untouched), **grey (on my current path)**, black (finished).
Walking into a grey node means you looped back onto your own path → cycle. Finishing order reversed is a topo order.

## The invariant

> Kahn: everything in the queue has all prerequisites already in `order`.
> DFS: a node is grey iff it is on the current recursion stack.

## Base: [Course Schedule II](https://leetcode.com/problems/course-schedule-ii/) ★ (Kahn)

```python
def find_order(n, prerequisites):
    adj = [[] for _ in range(n)]; indeg = [0] * n
    for course, pre in prerequisites:            # [a, b] means b before a
        adj[pre].append(course); indeg[course] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        u = q.popleft(); order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)        # last prerequisite satisfied
    return order if len(order) == n else []      # short → cycle
```

**Complexity:** O(V + E) time · O(V + E) space.

Course Schedule I ★ = `len(order) == n`.

## Base: Cycle in a Directed Graph ★ (DFS, three colours)

LeetCode: [Course Schedule](https://leetcode.com/problems/course-schedule/)

```python
def has_cycle(n, adj):
    state = [0] * n                              # 0 white, 1 grey (on path), 2 black (done)
    def dfs(u):
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1: return True        # back edge onto my own path
            if state[v] == 0 and dfs(v): return True
        state[u] = 2
        return False
    return any(state[i] == 0 and dfs(i) for i in range(n))
```

**Complexity:** O(V + E) time · O(V) space for `state` and the recursion.

(Notion's `visited` + `recStack` arrays are the same thing as the 3 states.)
Append `u` to a list when it turns black; reverse that list → topological order.

**Undirected** graph cycle: DFS with a `parent` argument (a visited neighbour that isn't my parent = cycle),
or Union–Find (an edge whose endpoints already share a root) → [13](13-union-find.md).

## Extensions

| Problem | Twist | Code delta |
|---|---|---|
| **[Alien Dictionary](https://leetcode.com/problems/alien-dictionary/) ★** | edges come from the **first differing char** of adjacent words; invalid if a longer word precedes its own prefix; incomplete order → cycle → `""` | build edges, then Kahn |
| **[Course Schedule IV](https://leetcode.com/problems/course-schedule-iv/) ★** (many "is u a prereq of v?" queries) | *reachability*, i.e. **transitive closure**: DFS from each node collecting a reachable set, or propagate ancestor sets along topo order, or Floyd–Warshall on booleans | precompute, answer O(1) |
| [Minimum Height Trees](https://leetcode.com/problems/minimum-height-trees/) | peel leaves (degree 1) layer by layer on an undirected tree; the last 1–2 nodes are the centres | Kahn with `deg == 1` |
| [Parallel Courses](https://leetcode.com/problems/parallel-courses/) / Longest Path in a DAG | DP along topological order: `dist[v] = max(dist[v], dist[u] + 1)` | Kahn + array |
| [Sequence Reconstruction](https://leetcode.com/problems/sequence-reconstruction/) (unique order?) | unique ⇔ queue size is always 1 | Kahn + check |
| [Find Eventual Safe States](https://leetcode.com/problems/find-eventual-safe-states/) | reverse the graph and run Kahn from terminal nodes; or DFS where grey/cycle = unsafe | |
| [Sort Items by Groups Respecting Dependencies](https://leetcode.com/problems/sort-items-by-groups-respecting-dependencies/) | two topo sorts (groups, then items within group) | |
| Build Order / Task scheduling with deps | plain Kahn | |
| [Loud and Rich](https://leetcode.com/problems/loud-and-rich/) | DFS memo along "richer than" edges | |
| [Detect cycle in a linked list](https://leetcode.com/problems/linked-list-cycle/) | Floyd → [17](17-linked-list.md) | |

### [Alien Dictionary](https://leetcode.com/problems/alien-dictionary/) ★

The dictionary only tells you about **the first position where two neighbours differ** — nothing after
it. And `["abc", "ab"]` is impossible (a word can't come before its own prefix).

```python
def alien_order(words):
    adj = {c: set() for w in words for c in w}
    indeg = {c: 0 for c in adj}
    for a, b in zip(words, words[1:]):
        for x, y in zip(a, b):
            if x != y:
                if y not in adj[x]:
                    adj[x].add(y); indeg[y] += 1
                break                                        # only the first difference counts
        else:                                                # no difference found in the common prefix
            if len(a) > len(b): return ""                    # "abc" before "ab" → invalid
    q = deque(c for c in indeg if indeg[c] == 0); out = []
    while q:
        u = q.popleft(); out.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return ''.join(out) if len(out) == len(adj) else ""      # cycle → ""
```

**Complexity:** O(C) time, C = total characters in `words` (Kahn over ≤ 26 letters is O(1)) · O(U + E) ≤ O(26²) space, U = distinct letters.

### [Course Schedule IV](https://leetcode.com/problems/course-schedule-iv/) ★ (transitive closure)

```python
def check_if_prerequisite(n, prerequisites, queries):
    adj = [[] for _ in range(n)]
    for a, b in prerequisites: adj[a].append(b)              # a is a prerequisite of b
    reach = [set() for _ in range(n)]
    def dfs(start, u):
        for v in adj[u]:
            if v not in reach[start]:
                reach[start].add(v); dfs(start, v)
    for i in range(n): dfs(i, i)
    return [v in reach[u] for u, v in queries]
```

**Complexity:** O(n·(n + E)) to build — one DFS per node — then O(1) per query · O(n²) space for the reach sets.

Common sense: "transitive" questions (prerequisite-of-a-prerequisite, friend-of-a-friend, `a/b · b/c`) →
compute the closure once. For dense small graphs Floyd–Warshall's triple loop (`reach[i][j] |= reach[i][k] and reach[k][j]`)
is the same idea → [14](14-shortest-paths.md).

### [Minimum Height Trees](https://leetcode.com/problems/minimum-height-trees/) (peel leaves)

```python
def find_min_height_trees(n, edges):
    if n == 1: return [0]
    adj = defaultdict(set)
    for a, b in edges: adj[a].add(b); adj[b].add(a)
    leaves = [i for i in range(n) if len(adj[i]) == 1]; remaining = n
    while remaining > 2:
        remaining -= len(leaves); new = []
        for leaf in leaves:
            nb = adj[leaf].pop(); adj[nb].discard(leaf)
            if len(adj[nb]) == 1: new.append(nb)
        leaves = new
    return leaves
```

**Complexity:** O(n) time — every node is peeled once · O(n) space.

Common sense: the centre of a tree is what's left after you keep trimming the outermost layer.

## Recall triggers

* "prerequisites / dependencies / order of tasks / build order / dictionary order" → topological sort.
* "is it possible to finish / detect a cycle in a directed graph" → Kahn count check or 3-colour DFS.
* "is X an ancestor / prerequisite of Y, many queries" → transitive closure.
* "minimum height tree / centre" → peel leaves.
* "longest chain of dependencies" → DP along topo order.

## Pitfalls

* Edge direction: `[a, b]` in Course Schedule means **b → a** (take b first). Say it out loud.
* Alien Dictionary: forgetting to register characters that never appear in an edge (they still belong in the output), and forgetting the prefix check.
* Using a plain `visited` set to detect directed cycles (you need the *on-path* state, not just "seen").
