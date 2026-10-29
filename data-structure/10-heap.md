# 10 · Heap (priority queue)

## Common-sense idea

A heap is a **bag that always hands you the smallest (or largest) item** in O(log n), while new items keep
arriving. Use it whenever you *repeatedly* need "the current best" from a set that changes. If you only
need it once, sort or quickselect instead.

Python: `heapq` is a **min**-heap. For a max-heap push `-x`. Push tuples `(key, tiebreak, payload)` so
payloads are never compared.

## The invariant

> The heap contains exactly the candidates that could still be "the best next thing", and its top is the best.

## Base: [Kth Largest Element](https://leetcode.com/problems/kth-largest-element-in-an-array/) (a heap of size k)

A VIP room with `k` seats. The *weakest* person inside is the k-th strongest overall. A newcomer only gets in
by evicting the weakest. A **min**-heap of size k keeps the k largest; its top is the answer.

```python
def kth_largest(nums, k):
    h = []
    for x in nums:
        heapq.heappush(h, x)
        if len(h) > k: heapq.heappop(h)      # evict the weakest
    return h[0]
```

**Complexity:** O(n log k) time · O(k) space — the heap never holds more than k+1 items.

O(n log k). (Quickselect gives O(n) average → [06](06-sorting-and-index-tricks.md).)

### Top-k family

| Problem | Heap holds | Key |
|---|---|---|
| [Kth Largest in a Stream](https://leetcode.com/problems/kth-largest-element-in-a-stream/) | k largest | min-heap |
| [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) | k most frequent | `(count, val)`; or bucket sort O(n) |
| [K Closest Points to Origin](https://leetcode.com/problems/k-closest-points-to-origin/) | k closest | max-heap of size k on `-dist` |
| [Kth Largest](https://leetcode.com/problems/kth-largest-element-in-an-array/) Sum of Subarray / [Kth Smallest Pair Distance](https://leetcode.com/problems/find-k-th-smallest-pair-distance/) | value (bs on answer often better) | |
| [Sort Characters by Frequency](https://leetcode.com/problems/sort-characters-by-frequency/) / [Reorganize String](https://leetcode.com/problems/reorganize-string/) | all chars by count | max-heap |

## Base: K-way merge — [Merge K Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/)

Put the **head of each list** in the heap. Pop the smallest; push that same list's next element. The heap
never holds more than k items, so each of the n elements costs log k.

```python
def merge_k_lists(lists):
    h = [(node.val, i, node) for i, node in enumerate(lists) if node]
    heapq.heapify(h)
    dummy = cur = ListNode()
    while h:
        _, i, node = heapq.heappop(h)
        cur.next = node; cur = node
        if node.next: heapq.heappush(h, (node.next.val, i, node.next))
    return dummy.next
```

**Complexity:** O(N log k) time, N = total nodes, k = number of lists · O(k) space — the heap holds one node per list.

| Problem | Twist |
|---|---|
| **[Design Twitter](https://leetcode.com/problems/design-twitter/) ★** | each followee's tweet list is a sorted list (newest first); news feed = k-way merge, stop after 10 |
| [Kth Smallest Element in a Sorted Matrix](https://leetcode.com/problems/kth-smallest-element-in-a-sorted-matrix/) | rows are the lists; push `(val, r, c)` then `(r, c+1)` |
| [Find K Pairs with Smallest Sums](https://leetcode.com/problems/find-k-pairs-with-smallest-sums/) | lists = `nums1[i] + nums2[*]`; push `(i, j+1)` |
| [Smallest Range Covering Elements from K Lists](https://leetcode.com/problems/smallest-range-covering-elements-from-k-lists/) | heap of current heads + track max; range = `max − top` |
| [Merge Sorted Array](https://leetcode.com/problems/merge-sorted-array/) / [Merge Two Lists](https://leetcode.com/problems/merge-two-sorted-lists/) | k = 2 → just two pointers |
| [Ugly Number II](https://leetcode.com/problems/ugly-number-ii/) / [Super Ugly Number](https://leetcode.com/problems/super-ugly-number/) | k generators merged | |

```python
class Twitter:                                             # Design Twitter ★ (essentials)
    def __init__(self):
        self.t = 0; self.tweets = defaultdict(list); self.follows = defaultdict(set)
    def postTweet(self, u, tid):
        self.tweets[u].append((self.t, tid)); self.t += 1
    def getNewsFeed(self, u):
        h = []
        for f in self.follows[u] | {u}:
            if self.tweets[f]:
                i = len(self.tweets[f]) - 1
                t, tid = self.tweets[f][i]
                h.append((-t, tid, f, i))                  # newest tweet of each followee
        heapq.heapify(h); res = []
        while h and len(res) < 10:
            _, tid, f, i = heapq.heappop(h); res.append(tid)
            if i: t, tid2 = self.tweets[f][i - 1]; heapq.heappush(h, (-t, tid2, f, i - 1))
        return res
    def follow(self, u, v):   self.follows[u].add(v)
    def unfollow(self, u, v): self.follows[u].discard(v)
```

**Complexity:** `postTweet`, `follow`, `unfollow` O(1); `getNewsFeed` O(F + 10 log F), F = number of followees · O(users + tweets + follow edges) space.

## Base: Scheduling / simulation — [Task Scheduler](https://leetcode.com/problems/task-scheduler/) ★

Greedy rule: **always run the most frequent available task** (max-heap). After running, a task is on
cooldown for `n` ticks — it can't go straight back into the heap, so it waits in a **queue** tagged with the
time it becomes ready. Each tick: run one from the heap, then release anything whose ready-time has arrived.

```python
def least_interval(tasks, n):
    heap = [-c for c in Counter(tasks).values()]; heapq.heapify(heap)
    cooldown = deque(); t = 0                        # (remaining_count, ready_time)
    while heap or cooldown:
        t += 1
        if heap:
            c = heapq.heappop(heap) + 1              # run one unit (counts are negative)
            if c: cooldown.append((c, t + n))
        if cooldown and cooldown[0][1] == t:
            heapq.heappush(heap, cooldown.popleft()[0])
    return t
```

**Complexity:** O(T log σ) time, T = the returned number of time units, σ ≤ 26 distinct tasks · O(σ) space.

(There's also an O(n) formula: `max(len(tasks), (maxf − 1) · (n + 1) + #tasks_with_maxf)` — the heap
version is the one you can *re-derive*.)

| Problem | Twist |
|---|---|
| [Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) | sort by start; min-heap of **end times**; if earliest end ≤ start, reuse that room; answer = max heap size |
| [Minimum Cost to Connect Sticks](https://leetcode.com/problems/minimum-cost-to-connect-sticks/) / Ropes | always combine the two smallest (Huffman) |
| [Reorganize String](https://leetcode.com/problems/reorganize-string/) | pop most frequent, hold it back one turn, push previous back |
| **[Find Servers That Handled Most Requests](https://leetcode.com/problems/find-servers-that-handled-most-number-of-requests/) ★** | heap of busy `(end, id)` + sorted list of free ids + `bisect` ([08](08-binary-search.md)) |
| [Process Tasks Using Servers](https://leetcode.com/problems/process-tasks-using-servers/) | two heaps: free `(weight, id)`, busy `(end, weight, id)` |
| [Single-Threaded CPU](https://leetcode.com/problems/single-threaded-cpu/) | sort by enqueue; heap by `(processing, index)` |
| [Car Pooling](https://leetcode.com/problems/car-pooling/) / Maximum CPU Load | sweep line beats heap → [18](18-intervals-greedy-math-bits.md) |
| [Furthest Building You Can Reach](https://leetcode.com/problems/furthest-building-you-can-reach/) | heap of the largest climbs used by ladders; replace with bricks |
| [IPO](https://leetcode.com/problems/ipo/) | two heaps: affordable projects by profit, locked projects by capital |

```python
def min_meeting_rooms(intervals):
    intervals.sort(); ends = []
    for s, e in intervals:
        if ends and ends[0] <= s: heapq.heapreplace(ends, e)   # reuse the room that frees earliest
        else: heapq.heappush(ends, e)
    return len(ends)
```

**Complexity:** O(n log n) time — sort plus one heap operation per meeting · O(n) space for the heap.

## Base: Two heaps — [Find Median from Data Stream](https://leetcode.com/problems/find-median-from-data-stream/)

Keep the lower half in a **max**-heap and the upper half in a **min**-heap, sizes equal or lower bigger by one.
The median is at the tops. Route every new number through the lower heap so the two halves stay ordered.

```python
class MedianFinder:
    def __init__(self): self.lo = []; self.hi = []            # lo: max-heap (negated), hi: min-heap
    def addNum(self, x):
        heapq.heappush(self.lo, -x)
        heapq.heappush(self.hi, -heapq.heappop(self.lo))      # move lo's max to hi → halves ordered
        if len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))  # rebalance sizes
    def findMedian(self):
        if len(self.lo) > len(self.hi): return -self.lo[0]
        return (-self.lo[0] + self.hi[0]) / 2
```

**Complexity:** `addNum` O(log n) · `findMedian` O(1) · O(n) space.

Twists: Sliding Window Median (lazy deletion with a dict of "to-remove"), IPO, Kth Largest with removals.

## Heap vs the alternatives

| Need | Use |
|---|---|
| best element once | `max/min` or sort |
| k best, static data | quickselect O(n) or heap O(n log k) |
| best repeatedly, data changes | heap |
| best repeatedly, only pushes at the back, pops anywhere (window) | monotonic deque ([07](07-stack.md)) |
| shortest path by weight | heap inside Dijkstra ([14](14-shortest-paths.md)) |

## Recall triggers

* "k largest / smallest / closest / most frequent" → heap of size k.
* "merge k sorted …", "news feed", "kth smallest in matrix" → k-way merge.
* "schedule / cooldown / rooms / CPU / servers" → heap keyed by time (+ a queue for cooldown).
* "median of a stream" → two heaps.
* "always combine two smallest" → heap (Huffman).

## Pitfalls

* Comparing payloads: always add an index tiebreaker in the tuple.
* Forgetting `heapq` is min-only; negate for max.
* Lazy deletion: when you can't remove from the middle, mark as deleted and skip on pop.
