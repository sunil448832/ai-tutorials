# 17 · Linked List

## Common-sense idea

A conga line where each person only knows the person **in front**. You can't look back, so you carry a
`prev` pointer by hand. Nearly every bug is *"I overwrote `.next` before saving it"*. Use a **dummy head**
so the first node is never a special case.

## The invariant

> Before you change `cur.next`, you have saved whatever `cur.next` pointed to.
> Everything behind `prev` is already in its final shape.

## Base 1: [Reverse Linked List](https://leetcode.com/problems/reverse-linked-list/) — save, flip, advance

```python
def reverse(head):
    prev, cur = None, head
    while cur:
        nxt = cur.next            # save
        cur.next = prev           # flip
        prev, cur = cur, nxt      # advance
    return prev
```

**Complexity:** O(n) time · O(1) space.

Recursive: `new_head = reverse(head.next); head.next.next = head; head.next = None; return new_head` — also O(n) time, but O(n) space for the call stack.

## Base 2: Fast & slow pointers

LeetCode: [Middle of the Linked List](https://leetcode.com/problems/middle-of-the-linked-list/) · [Linked List Cycle](https://leetcode.com/problems/linked-list-cycle/) · [Linked List Cycle II](https://leetcode.com/problems/linked-list-cycle-ii/)

Two runners, one at double speed. When the fast one hits the end, the slow one is at the **middle**.
If there's a loop, the fast one laps the slow one and they **meet**. After meeting, restart one runner at
the head; walking both at speed 1 they meet at the **cycle entrance** (the distances line up: head→entrance
equals meeting-point→entrance modulo the cycle).

```python
def middle(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
    return slow                                   # second middle for even length

def detect_cycle(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:                          # met inside the loop
            p = head
            while p is not slow: p, slow = p.next, slow.next
            return p                              # entrance
    return None
```

**Complexity:**

- `middle`: O(n) time · O(1) space
- `detect_cycle`: O(n) time · O(1) space — fast laps slow within one cycle length

Find the Duplicate Number treats the array as `i → nums[i]` and runs exactly this.

## Extensions — almost all are compositions of reverse / middle / merge / dummy

| Problem | Twist | Composition |
|---|---|---|
| [Merge Two Sorted Lists](https://leetcode.com/problems/merge-two-sorted-lists/) | pick the smaller head each time | dummy + two pointers |
| [Merge K Sorted Lists](https://leetcode.com/problems/merge-k-sorted-lists/) | heap of heads | → [10](10-heap.md) |
| [Remove Nth Node From End](https://leetcode.com/problems/remove-nth-node-from-end-of-list/) | lead `fast` by `n+1` from a dummy, move both | gap pointers |
| [Reorder List](https://leetcode.com/problems/reorder-list/) | middle → reverse second half → interleave | middle + reverse |
| [Palindrome Linked List](https://leetcode.com/problems/palindrome-linked-list/) | middle → reverse second half → compare | middle + reverse |
| [Add Two Numbers](https://leetcode.com/problems/add-two-numbers/) | carry, dummy | |
| [Swap Nodes in Pairs](https://leetcode.com/problems/swap-nodes-in-pairs/) | reverse with k = 2 | |
| [Reverse Nodes in k-Group](https://leetcode.com/problems/reverse-nodes-in-k-group/) | count k; reverse that segment onto the (recursively reversed) rest | reverse |
| [Reverse Linked List II](https://leetcode.com/problems/reverse-linked-list-ii/) (m..n) | walk to `m−1`, reverse `n−m+1` nodes, stitch | reverse |
| [Rotate List](https://leetcode.com/problems/rotate-list/) | connect tail to head, cut at `n − k % n` | length |
| Remove Duplicates from Sorted List [I](https://leetcode.com/problems/remove-duplicates-from-sorted-list/)/[II](https://leetcode.com/problems/remove-duplicates-from-sorted-list-ii/) | dummy + skip runs | |
| [Partition List](https://leetcode.com/problems/partition-list/) | two dummies (less / greater), join | |
| [Odd Even Linked List](https://leetcode.com/problems/odd-even-linked-list/) | two chains, join | |
| [Intersection of Two Linked Lists](https://leetcode.com/problems/intersection-of-two-linked-lists/) | switch heads at the end: `a+b == b+a` steps | |
| [Copy List with Random Pointer](https://leetcode.com/problems/copy-list-with-random-pointer/) | map old→new (same as Clone Graph) or interleave copies | hash map |
| [Sort List](https://leetcode.com/problems/sort-list/) | merge sort: middle, split, merge | middle + merge |
| [LRU Cache](https://leetcode.com/problems/lru-cache/) | hash map + doubly linked list for O(1) move-to-front | |
| [Flatten a Multilevel Doubly Linked List](https://leetcode.com/problems/flatten-a-multilevel-doubly-linked-list/) | DFS with a stack | |
| [Linked List Cycle II](https://leetcode.com/problems/linked-list-cycle-ii/) / [Happy Number](https://leetcode.com/problems/happy-number/) / [Find the Duplicate](https://leetcode.com/problems/find-the-duplicate-number/) | Floyd | fast/slow |

```python
def merge_two_lists(a, b):
    dummy = cur = ListNode()
    while a and b:
        if a.val <= b.val: cur.next, a = a, a.next
        else:              cur.next, b = b, b.next
        cur = cur.next
    cur.next = a or b
    return dummy.next

def remove_nth_from_end(head, n):
    dummy = ListNode(0, head); fast = slow = dummy
    for _ in range(n + 1): fast = fast.next       # gap of n+1 so slow stops BEFORE the target
    while fast: fast, slow = fast.next, slow.next
    slow.next = slow.next.next
    return dummy.next

def reorder_list(head):
    # 1. middle
    slow = fast = head
    while fast.next and fast.next.next: slow, fast = slow.next, fast.next.next
    # 2. reverse second half
    second, slow.next = slow.next, None
    prev = None
    while second: second.next, prev, second = prev, second, second.next
    # 3. interleave
    first, second = head, prev
    while second:
        first.next, second.next, first, second = second, first.next, first.next, second.next

def reverse_k_group(head, k):
    node, n = head, 0
    while node and n < k: node, n = node.next, n + 1
    if n < k: return head                         # fewer than k left → leave as is
    prev, cur = reverse_k_group(node, k), head    # reverse the rest first, then this group onto it
    for _ in range(k):
        nxt = cur.next; cur.next = prev; prev, cur = cur, nxt
    return prev

def get_intersection_node(a, b):
    p, q = a, b
    while p is not q:
        p = p.next if p else b                    # when one ends, jump to the other head
        q = q.next if q else a
    return p
```

**Complexity:**

- `merge_two_lists`: O(m + n) time · O(1) space
- `remove_nth_from_end`: O(n) time · O(1) space — one pass
- `reorder_list`: O(n) time · O(1) space
- `reverse_k_group`: O(n) time · O(n/k) recursion depth
- `get_intersection_node`: O(m + n) time · O(1) space — each pointer walks at most m + n steps

### [LRU Cache](https://leetcode.com/problems/lru-cache/)

Hash map for O(1) lookup + doubly linked list for O(1) "move to front / evict from back". In Python,
`OrderedDict` is that pair — say so, and offer to hand-roll the DLL if asked.

```python
class LRUCache:
    def __init__(self, cap): self.cap = cap; self.d = OrderedDict()
    def get(self, k):
        if k not in self.d: return -1
        self.d.move_to_end(k); return self.d[k]
    def put(self, k, v):
        if k in self.d: self.d.move_to_end(k)
        self.d[k] = v
        if len(self.d) > self.cap: self.d.popitem(last=False)   # evict least recent
```

**Complexity:** `get` and `put` O(1) · O(capacity) space.

Hand-rolled: `Node(key, val, prev, next)`, sentinel `head`/`tail`, helpers `_remove(node)` and `_add_front(node)`;
`get` = remove + add_front; `put` = update/insert + evict `tail.prev`.

## Recall triggers

* "reverse / reorder / palindrome" → save-flip-advance (+ middle).
* "middle / cycle / nth from end / kth from end" → two pointers with a gap or double speed.
* "merge" → dummy + pick smaller; k lists → heap.
* "O(1) get/put with recency" → hash map + DLL.
* Array where values are indices and one is repeated → Floyd on `i → a[i]`.

## Pitfalls

* Overwriting `.next` before saving it.
* Off-by-one in the gap for "nth from end" — start both from a dummy and lead by `n+1`.
* Even-length middle: decide whether you want the first or second middle **before** writing the loop condition.
