# 14 · Shortest Paths (Dijkstra, Bellman–Ford, Floyd–Warshall)

## Common-sense idea — pick the algorithm by the shape of the question

| Edges | Question | Algorithm | Picture |
|---|---|---|---|
| all weight 1 | shortest from one source | **BFS** | ripples ([11](11-graph-traversal.md)) |
| non-negative weights | shortest from one source | **Dijkstra** | water poured into pipes reaches nodes in distance order |
| negative weights allowed, or "**at most k** edges/stops" | shortest from one source | **Bellman–Ford** | relax every edge k times; after round k you have the best path with ≤ k edges |
| small graph, **all pairs** or **transitive** relations | distance/ratio/reachability between any two | **Floyd–Warshall** | "can going *via* k improve i→j?" |
| cost of a path = **max** edge on it (not sum) | minimise the bottleneck | Dijkstra with `max` instead of `+`, or binary search + BFS, or Kruskal | |
| connect everything cheaply | minimum spanning tree | Prim (Dijkstra-like) / Kruskal ([13](13-union-find.md)) | |

## The invariant (Dijkstra)

> When a node is **popped** from the heap, its distance is final — nothing can make it shorter, because
> every other unfinished path is already at least this long and edges can't subtract.

That is also exactly why negative edges break it.

## Base: [Network Delay Time](https://leetcode.com/problems/network-delay-time/) ★ (Dijkstra with lazy deletion)

```python
def network_delay_time(times, n, k):
    adj = defaultdict(list)
    for u, v, w in times: adj[u].append((v, w))
    dist = {}                                   # node -> final distance (settled set)
    h = [(0, k)]
    while h:
        d, u = heapq.heappop(h)
        if u in dist: continue                  # stale entry: u already settled with a smaller d
        dist[u] = d
        for v, w in adj[u]:
            if v not in dist: heapq.heappush(h, (d + w, v))
    return max(dist.values()) if len(dist) == n else -1
```

**Complexity:** O(E log E) time — every edge pushes at most one heap entry · O(V + E) space.

"Lazy deletion": push duplicates freely; skip them on pop if already settled. No decrease-key needed
(Notion's note: *"don't need a visited set since we update costs multiple times"* — the `dist` check does the job).

Common sense for the answer: the time for the signal to reach *everyone* is the time to reach the *farthest* node.

## Extensions

| Problem | Twist | Code delta |
|---|---|---|
| **[Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/) ★** | path cost = **max** edge; minimise it | `max(d, w)` instead of `d + w` |
| [Swim in Rising Water](https://leetcode.com/problems/swim-in-rising-water/) | same minimax with cell heights | `max(d, grid[nr][nc])` |
| [Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/) | at most k stops → Dijkstra can settle a node via a path that uses too many edges | **Bellman–Ford**, k+1 rounds on a copy |
| **[Evaluate Division](https://leetcode.com/problems/evaluate-division/) ★** | edge a→b weight a/b, b→a weight b/a; query = product along any path | DFS/BFS multiplying; Floyd–Warshall if many queries |
| [Find the City With the Smallest Number of Neighbors at a Threshold](https://leetcode.com/problems/find-the-city-with-the-smallest-number-of-neighbors-at-a-threshold-distance/) | all pairs | Floyd–Warshall |
| **[Course Schedule IV](https://leetcode.com/problems/course-schedule-iv/) ★** (reachability closure) | boolean Floyd–Warshall | `reach[i][j] |= reach[i][k] and reach[k][j]` |
| [Min Cost to Connect All Points](https://leetcode.com/problems/min-cost-to-connect-all-points/) | MST | Prim: Dijkstra where key = **edge** weight, not path sum |
| [Shortest Path in a Grid with Obstacles Elimination](https://leetcode.com/problems/shortest-path-in-a-grid-with-obstacles-elimination/) | state = `(r, c, k_left)`, unit cost | BFS |
| 0-1 BFS (edges weigh 0 or 1) | deque: push front on weight 0, back on 1 | |
| [Minimum Cost to Reach Destination in Time](https://leetcode.com/problems/minimum-cost-to-reach-destination-in-time/) / [Path with max probability](https://leetcode.com/problems/path-with-maximum-probability/) | Dijkstra with a second dimension / maximise product (negate log or use max-heap) | |
| [Number of Ways to Arrive at Destination](https://leetcode.com/problems/number-of-ways-to-arrive-at-destination/) | Dijkstra + count paths with equal distance | |
| [Reachable Nodes in Subdivided Graph](https://leetcode.com/problems/reachable-nodes-in-subdivided-graph/) | Dijkstra then count partial edges | |

### [Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/) ★ (minimax Dijkstra)

```python
def minimum_effort_path(hts):
    R, C = len(hts), len(hts[0])
    best = [[float('inf')] * C for _ in range(R)]; best[0][0] = 0
    h = [(0, 0, 0)]
    while h:
        d, r, c = heapq.heappop(h)
        if (r, c) == (R - 1, C - 1): return d
        if d > best[r][c]: continue
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                nd = max(d, abs(hts[nr][nc] - hts[r][c]))      # bottleneck, not sum
                if nd < best[nr][nc]:
                    best[nr][nc] = nd; heapq.heappush(h, (nd, nr, nc))
```

**Complexity:** O(R·C·log(R·C)) time · O(R·C) space.

Why the Dijkstra argument still holds: `max` is monotone like `+` — extending a path never lowers its cost.

### [Cheapest Flights Within K Stops](https://leetcode.com/problems/cheapest-flights-within-k-stops/) (Bellman–Ford, bounded edges)

```python
def find_cheapest_price(n, flights, src, dst, k):
    dist = [float('inf')] * n; dist[src] = 0
    for _ in range(k + 1):                           # at most k stops = at most k+1 edges
        nxt = dist[:]                                # relax from LAST round's values only
        for u, v, w in flights:
            if dist[u] + w < nxt[v]: nxt[v] = dist[u] + w
        dist = nxt
    return -1 if dist[dst] == float('inf') else dist[dst]
```

**Complexity:** O(k·E) time, E = number of flights · O(n) space.

Common sense: round `i` finds the best way to reach each node with ≤ i edges. The copy prevents a single
round from chaining two edges.

### [Evaluate Division](https://leetcode.com/problems/evaluate-division/) ★ (path product)

```python
def calc_equation(equations, values, queries):
    g = defaultdict(dict)
    for (a, b), v in zip(equations, values):
        g[a][b] = v; g[b][a] = 1 / v
    def solve(a, b):
        if a not in g or b not in g: return -1.0
        seen = {a}; stack = [(a, 1.0)]
        while stack:
            u, acc = stack.pop()
            if u == b: return acc
            for v, w in g[u].items():
                if v not in seen: seen.add(v); stack.append((v, acc * w))
        return -1.0
    return [solve(a, b) for a, b in queries]
```

**Complexity:** O(Q·(V + E)) time — one DFS per query · O(V + E) space for the graph.

`a/c = (a/b)·(b/c)` is path multiplication. Notion's Floyd–Warshall version precomputes every pair.

### Floyd–Warshall template

```python
# d[i][j] = direct edge weight, 0 on the diagonal, inf otherwise
for k in range(n):
    for i in range(n):
        for j in range(n):
            if d[i][k] + d[k][j] < d[i][j]:
                d[i][j] = d[i][k] + d[k][j]
```

**Complexity:** O(n³) time · O(1) extra space (updates the n×n matrix in place).

`k` must be the **outer** loop ("allowed intermediates so far"). O(n³) — fine up to n ≈ 400.

### Prim (MST as a Dijkstra variant)

```python
def prim(n, adj):                                   # adj[u] = [(v, w)]
    seen = [False] * n; h = [(0, 0)]; cost = 0
    while h:
        w, u = heapq.heappop(h)
        if seen[u]: continue
        seen[u] = True; cost += w
        for v, wv in adj[u]:
            if not seen[v]: heapq.heappush(h, (wv, v))   # key = edge weight, not accumulated path
    return cost
```

**Complexity:** O(E log E) time · O(V + E) space.

## Recall triggers

* "shortest / cheapest / fastest" + weights ≥ 0 → Dijkstra.
* "minimise the maximum …" on a path → minimax Dijkstra (or binary search on answer + BFS).
* "within k stops / at most k edges" or negative weights → Bellman–Ford.
* "for all pairs", "transitive", "a/b and b/c → a/c", n ≤ 400 → Floyd–Warshall.
* "connect all nodes with minimum total cost" → MST (Prim/Kruskal).
* All weights equal → just BFS.

## Pitfalls

* Dijkstra with negative edges (silently wrong).
* Marking visited when *pushing* in Dijkstra (that's BFS logic; Dijkstra settles on *pop*).
* Bellman–Ford without the copy array when edges are bounded.
* Floyd–Warshall with `k` in the inner loop.
