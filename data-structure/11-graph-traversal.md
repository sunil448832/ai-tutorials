# 11 · Graph & Grid Traversal (DFS / BFS)

## Common-sense idea

* **DFS** = explore one corridor to its end before backtracking (recursion, or an explicit stack).
* **BFS** = ripples from a stone dropped in water; the ring number **is** the distance (queue).
* **Visited** = chalk marks so you never walk in circles.

Settle three things before writing any graph code:

1. **What are the nodes and edges?** Adjacency list? Grid cells with 4 neighbours? Implicit states (a word,
   a lock combination, a board)?
2. **DFS or BFS?** Connectivity / "visit everything" / any order → DFS. *Shortest* path with unit steps → BFS.
3. **Where do you mark visited?** When you **enqueue/push**, not when you pop — otherwise a node can be queued
   many times (Notion's "mark upfront").

## The invariant

> DFS: everything reachable from the start gets visited exactly once.
> BFS: when a node is dequeued, its distance is final, and nodes come out in non-decreasing distance.

## Templates

```python
def dfs(u):                                      # recursive
    visited.add(u)
    for v in adj[u]:
        if v not in visited: dfs(v)

def dfs_iter(src):                               # explicit stack (no recursion limit)
    visited = {src}; stack = [src]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in visited: visited.add(v); stack.append(v)

def bfs(src):
    dist = {src: 0}; q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; q.append(v)
    return dist

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))        # grid neighbours
def neighbours(r, c, R, C):
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < R and 0 <= nc < C: yield nr, nc
```

**Complexity:** every traversal is O(V + E) time · O(V) space for `visited`/`dist` and the stack/queue; on an R×C grid that is O(R·C).

Build an adjacency list from an edge list: `adj = defaultdict(list); for u, v in edges: adj[u].append(v); adj[v].append(u)`.

## Base: [Number of Islands](https://leetcode.com/problems/number-of-islands/) (count components)

The number of islands = the number of times you have to **start a fresh DFS**. Sink each island as you
visit it (mutating the grid is the visited set).

```python
def num_islands(g):
    R, C = len(g), len(g[0]); count = 0
    def sink(r, c):
        if not (0 <= r < R and 0 <= c < C) or g[r][c] != '1': return
        g[r][c] = '0'
        for dr, dc in DIRS: sink(r + dr, c + dc)
    for r in range(R):
        for c in range(C):
            if g[r][c] == '1':
                count += 1; sink(r, c)
    return count
```

**Complexity:** O(R·C) time — each cell is sunk at most once · O(R·C) worst-case recursion depth (a grid that is all land).

## Base: [Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) (multi-source BFS)

"Minimum minutes until everything is reached" → BFS where **all sources start in the queue at t = 0**.
Each BFS layer is one minute.

```python
def oranges_rotting(g):
    R, C = len(g), len(g[0]); q = deque(); fresh = 0
    for r in range(R):
        for c in range(C):
            if g[r][c] == 2: q.append((r, c))
            elif g[r][c] == 1: fresh += 1
    t = 0
    while q and fresh:
        for _ in range(len(q)):                  # one layer = one minute
            r, c = q.popleft()
            for nr, nc in neighbours(r, c, R, C):
                if g[nr][nc] == 1:
                    g[nr][nc] = 2; fresh -= 1; q.append((nr, nc))
        t += 1
    return -1 if fresh else t
```

**Complexity:** O(R·C) time · O(R·C) space for the queue.

## Extensions

| Problem | Twist | Which template |
|---|---|---|
| [Max Area of Island](https://leetcode.com/problems/max-area-of-island/) / [Flood Fill](https://leetcode.com/problems/flood-fill/) | DFS returns size / repaints | islands |
| **[Clone Graph](https://leetcode.com/problems/clone-graph/) ★** | `old → new` map doubles as visited; create the clone **before** recursing (cycles) | DFS |
| **[Pacific Atlantic Water Flow](https://leetcode.com/problems/pacific-atlantic-water-flow/) ★** | reverse the flow: DFS **from the oceans uphill**; answer = intersection of the two reach sets | DFS from boundary |
| **[Surrounded Regions](https://leetcode.com/problems/surrounded-regions/) ★** | only `O`s connected to the border survive → DFS from border `O`s and mark safe; flip the rest | DFS from boundary |
| [01 Matrix](https://leetcode.com/problems/01-matrix/) / [Walls and Gates](https://leetcode.com/problems/walls-and-gates/) / [Map of Highest Peak](https://leetcode.com/problems/map-of-highest-peak/) | BFS from **all** zeros / gates at once | multi-source BFS |
| [Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/) | 8 directions, BFS | BFS |
| [Word Ladder](https://leetcode.com/problems/word-ladder/) | nodes = words, edges = one letter apart (bucket by pattern `h*t`) | BFS |
| [Open the Lock](https://leetcode.com/problems/open-the-lock/) / [Minimum Knight Moves](https://leetcode.com/problems/minimum-knight-moves/) / [Sliding Puzzle](https://leetcode.com/problems/sliding-puzzle/) / [Minimum Genetic Mutation](https://leetcode.com/problems/minimum-genetic-mutation/) | BFS over implicit states | BFS |
| [Shortest Bridge](https://leetcode.com/problems/shortest-bridge/) | DFS to find island 1, multi-source BFS to island 2 | both |
| [Is Graph Bipartite?](https://leetcode.com/problems/is-graph-bipartite/) | 2-colour while traversing; conflict → no | BFS/DFS |
| [Number of Connected Components](https://leetcode.com/problems/number-of-connected-components-in-an-undirected-graph/) / [Graph Valid Tree](https://leetcode.com/problems/graph-valid-tree/) | count DFS starts; tree ⇔ `n−1` edges & connected | DFS or [13 UF](13-union-find.md) |
| [Keys and Rooms](https://leetcode.com/problems/keys-and-rooms/) / [Find if Path Exists](https://leetcode.com/problems/find-if-path-exists-in-graph/) | plain reachability | DFS |
| [All Paths From Source to Target](https://leetcode.com/problems/all-paths-from-source-to-target/) (DAG) | enumerate paths → backtracking | DFS + path |
| [Reconstruct Itinerary](https://leetcode.com/problems/reconstruct-itinerary/) | Eulerian path: DFS consuming edges, **post-order** append, reverse | DFS |
| [Number of Enclaves](https://leetcode.com/problems/number-of-enclaves/) / [Number of Closed Islands](https://leetcode.com/problems/number-of-closed-islands/) | start from boundary, count what's left | DFS from boundary |
| [Shortest Path with Obstacles Elimination](https://leetcode.com/problems/shortest-path-in-a-grid-with-obstacles-elimination/) | BFS over state `(r, c, k_left)` | BFS |

### [Pacific Atlantic](https://leetcode.com/problems/pacific-atlantic-water-flow/) ★ — "start from the destination"

Asking each of n² cells "can you reach the ocean?" costs n² DFSs. Flip it: **which cells can the ocean reach
climbing uphill?** One DFS per ocean, seeded from every boundary cell.

```python
def pacific_atlantic(h):
    R, C = len(h), len(h[0])
    def reach(seeds):
        seen = set(seeds); stack = list(seeds)
        while stack:
            r, c = stack.pop()
            for nr, nc in neighbours(r, c, R, C):
                if (nr, nc) not in seen and h[nr][nc] >= h[r][c]:   # uphill = reverse of the flow
                    seen.add((nr, nc)); stack.append((nr, nc))
        return seen
    pac = reach([(0, c) for c in range(C)] + [(r, 0) for r in range(R)])
    atl = reach([(R - 1, c) for c in range(C)] + [(r, C - 1) for r in range(R)])
    return [list(p) for p in pac & atl]
```

**Complexity:** O(R·C) time — each search visits a cell at most once · O(R·C) space.

Surrounded Regions ★ is the same move: seed from the border `O`s, mark reachable as safe (`T`), then every
remaining `O` is captured and every `T` becomes `O` again.

### [Clone Graph](https://leetcode.com/problems/clone-graph/) ★

```python
def clone_graph(node):
    if not node: return None
    copy = {}
    def dfs(n):
        if n in copy: return copy[n]
        copy[n] = Node(n.val)                       # register BEFORE recursing (cycles)
        copy[n].neighbors = [dfs(x) for x in n.neighbors]
        return copy[n]
    return dfs(node)
```

**Complexity:** O(V + E) time · O(V) space for the copy map and the recursion.

Same shape: Copy List with Random Pointer.

### [Word Ladder](https://leetcode.com/problems/word-ladder/) (BFS over implicit graph)

```python
def ladder_length(begin, end, word_list):
    words = set(word_list)
    if end not in words: return 0
    q = deque([(begin, 1)]); seen = {begin}
    while q:
        w, d = q.popleft()
        if w == end: return d
        for i in range(len(w)):
            for ch in 'abcdefghijklmnopqrstuvwxyz':
                nw = w[:i] + ch + w[i+1:]
                if nw in words and nw not in seen:
                    seen.add(nw); q.append((nw, d + 1))
    return 0
```

**Complexity:** O(N·L²·26) time — up to N words dequeued, each makes 26·L candidates costing O(L) to build/hash · O(N·L) space, L = word length.

Common sense: you never build the graph; "neighbours" are generated on demand.

## Recall triggers

* "islands / regions / connected / flood / reachable" → DFS (count fresh starts).
* "minimum steps / minutes / moves", unit cost → BFS; many sources → multi-source BFS.
* "boundary / border / edge of the grid" in the statement → start the search **from the boundary**.
* "clone / deep copy" → map old→new as visited.
* Weighted edges → not plain BFS → [14](14-shortest-paths.md).
* Prerequisites / order → [12](12-topological-sort-and-cycles.md).

## Pitfalls

* Marking visited on pop (BFS) → duplicates in the queue, wrong complexities.
* Recursion depth on big grids (10⁴+ cells) → iterative stack or `sys.setrecursionlimit`.
* Forgetting that a grid problem's "graph" may be *implicit*; don't materialise an adjacency list for grids.
