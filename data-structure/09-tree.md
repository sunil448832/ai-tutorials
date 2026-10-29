# 09 · Trees (DFS summaries, rewiring, building, BFS, Trie)

## Common-sense idea

Almost every tree problem is a **manager asking two reports a question, combining their answers, and
reporting upward**. Before writing code, decide only two things:

1. **What question does each node answer about its own subtree?** (one number, a tuple, a boolean, a node…)
2. **How does a node combine its children's answers** (+ its own value)?

Base case = the empty tree answers the "neutral" value. The recursion writes itself.

## The invariant

> `dfs(node)` returns a **complete, correct summary of node's subtree** — nothing more, nothing less.
> If one number can't capture it, return a tuple. If the final answer isn't a subtree summary
> (e.g. diameter passes *through* a node), update a global `best` as a side effect and still return the summary.

## Base: [Maximum Depth](https://leetcode.com/problems/maximum-depth-of-binary-tree/)

```python
def max_depth(root):
    if not root: return 0
    return 1 + max(max_depth(root.left), max_depth(root.right))
```

**Complexity:** O(n) time · O(h) space for the recursion, h = tree height (O(log n) balanced, O(n) skewed).

---

## A. "Return a summary" — the big family

| Problem | Each subtree reports | Combine |
|---|---|---|
| [Max Depth](https://leetcode.com/problems/maximum-depth-of-binary-tree/) | height | `1 + max` |
| [Balanced Binary Tree](https://leetcode.com/problems/balanced-binary-tree/) | height, or `-1` if unbalanced | `-1` propagates |
| [Diameter](https://leetcode.com/problems/diameter-of-binary-tree/) | height; **global** best = `lh + rh` | |
| [Max Path Sum](https://leetcode.com/problems/binary-tree-maximum-path-sum/) | best *downward* path (clamped at 0); **global** = `l + r + val` | |
| **[Validate BST](https://leetcode.com/problems/validate-binary-search-tree/) ★** | `(is_valid, min, max)` — or pass `(lo, hi)` bounds down | `l.max < val < r.min` |
| **[House Robber III](https://leetcode.com/problems/house-robber-iii/) ★** | `(take_this, skip_this)` | `take = val + l.skip + r.skip; skip = max(l) + max(r)` |
| [Same Tree](https://leetcode.com/problems/same-tree/) / [Symmetric](https://leetcode.com/problems/symmetric-tree/) / [Subtree of Another](https://leetcode.com/problems/subtree-of-another-tree/) | boolean on two nodes at once | `and` |
| [Count Good Nodes](https://leetcode.com/problems/count-good-nodes-in-binary-tree/) | pass max-so-far **down** | count |
| [Lowest Common Ancestor](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/) | the node if `p`/`q` found below; both sides non-null ⇒ I'm the LCA | |
| Path Sum [I](https://leetcode.com/problems/path-sum/)/[II](https://leetcode.com/problems/path-sum-ii/)/[III](https://leetcode.com/problems/path-sum-iii/) | remaining target passed down | |
| [Binary Tree Cameras](https://leetcode.com/problems/binary-tree-cameras/) / [Distribute Coins](https://leetcode.com/problems/distribute-coins-in-binary-tree/) | state tuple or excess coins | |
| [Sum Root to Leaf Numbers](https://leetcode.com/problems/sum-root-to-leaf-numbers/) | pass running number down | |
| [Longest Univalue Path](https://leetcode.com/problems/longest-univalue-path/) / [Longest ZigZag](https://leetcode.com/problems/longest-zigzag-path-in-a-binary-tree/) | best downward path in each direction | global |

```python
def is_valid_bst(root, lo=float('-inf'), hi=float('inf')):   # bounds-down version
    if not root: return True
    if not (lo < root.val < hi): return False
    return is_valid_bst(root.left, lo, root.val) and is_valid_bst(root.right, root.val, hi)

def rob(root):                                               # House Robber III ★
    def dfs(n):
        if not n: return (0, 0)                              # (take, skip)
        l, r = dfs(n.left), dfs(n.right)
        return (n.val + l[1] + r[1], max(l) + max(r))
    return max(dfs(root))

def diameter(root):
    best = 0
    def h(n):
        nonlocal best
        if not n: return 0
        lh, rh = h(n.left), h(n.right)
        best = max(best, lh + rh)                            # path through n
        return 1 + max(lh, rh)                               # summary for the parent
    h(root); return best

def lca(root, p, q):
    if not root or root is p or root is q: return root
    l, r = lca(root.left, p, q), lca(root.right, p, q)
    return root if (l and r) else (l or r)
```

**Complexity:** every function here: O(n) time — each node is visited once · O(h) recursion space.

Common sense for Validate BST: a "BST check at one node" isn't enough (grandchildren can violate the
grandparent); the node must know the **range** it is allowed to be in.

---

## B. "Rewire via return value" — when you change the structure

The only way to replace a child is through the **parent's pointer**. So the function *returns the new
subtree root* and the caller assigns it: `root.left = f(root.left)`. Nothing else is needed — no parent pointers.

| Problem | Twist |
|---|---|
| **[Insert into BST](https://leetcode.com/problems/insert-into-a-binary-search-tree/) ★** | reach `None` → return the new node |
| **[Delete Node in BST](https://leetcode.com/problems/delete-node-in-a-bst/) ★** | no left → return right; no right → return left; both → copy in-order successor's value, then delete that successor from the right subtree |
| [Invert Binary Tree](https://leetcode.com/problems/invert-binary-tree/) | swap the two returned children |
| [Trim a BST](https://leetcode.com/problems/trim-a-binary-search-tree/) | out of range → return the kept side |
| [Remove Leaf Nodes with Given Value](https://leetcode.com/problems/delete-leaves-with-a-given-value/) / [Prune Tree](https://leetcode.com/problems/binary-tree-pruning/) | after recursing, if leaf & matches → return `None` |
| [Flatten Binary Tree to Linked List](https://leetcode.com/problems/flatten-binary-tree-to-linked-list/) | return the tail; stitch |
| [Convert Sorted Array to BST](https://leetcode.com/problems/convert-sorted-array-to-binary-search-tree/) | middle = root, recurse on halves |
| [Merge Two Binary Trees](https://leetcode.com/problems/merge-two-binary-trees/) | return merged node |

```python
def insert(root, v):
    if not root: return TreeNode(v)
    if v < root.val: root.left = insert(root.left, v)
    else:            root.right = insert(root.right, v)
    return root

def delete(root, key):
    if not root: return None
    if key < root.val:   root.left = delete(root.left, key)
    elif key > root.val: root.right = delete(root.right, key)
    else:
        if not root.left:  return root.right
        if not root.right: return root.left
        succ = root.right
        while succ.left: succ = succ.left              # smallest in the right subtree
        root.val = succ.val
        root.right = delete(root.right, succ.val)      # that successor has ≤ 1 child → easy case
    return root
```

**Complexity:** `insert` and `delete`: O(h) time · O(h) recursion space — O(log n) on a balanced BST, O(n) on a skewed one.

---

## C. Build a tree from traversals ★

LeetCode: [Construct Binary Tree from Preorder and Inorder Traversal](https://leetcode.com/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) · [Construct Binary Tree from Inorder and Postorder Traversal](https://leetcode.com/problems/construct-binary-tree-from-inorder-and-postorder-traversal/)

Preorder's first element is the root. Find it in inorder: everything **left** of it is the left subtree,
everything **right** is the right subtree. Recurse. Use a dict for O(1) lookup and consume preorder through an
iterator (left subtree first — exactly the order preorder lists its roots).

```python
def build_tree(preorder, inorder):
    idx = {v: i for i, v in enumerate(inorder)}
    pre = iter(preorder)
    def rec(lo, hi):                     # builds the subtree whose inorder slice is inorder[lo:hi]
        if lo >= hi: return None
        v = next(pre); node = TreeNode(v)
        m = idx[v]
        node.left  = rec(lo, m)          # must come before right: preorder order
        node.right = rec(m + 1, hi)
        return node
    return rec(0, len(inorder))
```

**Complexity:** O(n) time — each node built once, root lookup O(1) via the dict · O(n) space (dict + O(h) recursion).

Twists: Inorder + Postorder → root is postorder's **last**; iterate postorder in reverse and build **right first**.
Preorder + Postorder → ambiguous in general; use `pre[1]` as the left root.
Serialize/Deserialize → preorder with `#` for null (so no inorder needed).

---

## D. BST = sorted order

Inorder traversal of a BST is sorted. That's the whole trick for: [Kth Smallest](https://leetcode.com/problems/kth-smallest-element-in-a-bst/) (inorder, stop at k),
[BST Iterator](https://leetcode.com/problems/binary-search-tree-iterator/) (controlled inorder with a stack), [Inorder Successor](https://leetcode.com/problems/inorder-successor-in-bst/), [Two Sum IV](https://leetcode.com/problems/two-sum-iv-input-is-a-bst/), [Range Sum of BST](https://leetcode.com/problems/range-sum-of-bst/) (prune
subtrees outside the range), [Recover BST](https://leetcode.com/problems/recover-binary-search-tree/) (find the two inverted neighbours in inorder), [Convert BST to
Greater Tree](https://leetcode.com/problems/convert-bst-to-greater-tree/) (reverse inorder with a running sum).

### Iterative traversals ★ = simulate the call stack

LeetCode: [Inorder](https://leetcode.com/problems/binary-tree-inorder-traversal/) · [Preorder](https://leetcode.com/problems/binary-tree-preorder-traversal/) · [Postorder](https://leetcode.com/problems/binary-tree-postorder-traversal/)

```python
def inorder(root):
    res, stack, cur = [], [], root
    while cur or stack:
        while cur: stack.append(cur); cur = cur.left     # go as far left as possible
        cur = stack.pop(); res.append(cur.val)           # visit
        cur = cur.right                                  # then the right subtree
    return res
```

**Complexity:** O(n) time · O(h) space for the explicit stack (output not counted).

Preorder: pop, visit, push right then left. **Postorder**: do "root, right, left" (preorder with children
swapped) and reverse the result — that's the Notion "2nd solution". The Notion "state machine" version
(`(node, 0/1/2)`) is literally the recursion's program counter; use it when you need true postorder online.

---

## E. BFS / level order ★

LeetCode: [Binary Tree Level Order Traversal](https://leetcode.com/problems/binary-tree-level-order-traversal/)

`len(queue)` at the start of a round = exactly this level. That snapshot is the only idea.

```python
def level_order(root):
    if not root: return []
    q, res = deque([root]), []
    while q:
        level = []
        for _ in range(len(q)):                  # snapshot: process one level
            n = q.popleft(); level.append(n.val)
            if n.left:  q.append(n.left)
            if n.right: q.append(n.right)
        res.append(level)
    return res
```

**Complexity:** O(n) time · O(w) space for the queue, w = the widest level (up to ~n/2).

| Twist | Change |
|---|---|
| [Right Side View](https://leetcode.com/problems/binary-tree-right-side-view/) | last element of each level |
| [Zigzag Level Order](https://leetcode.com/problems/binary-tree-zigzag-level-order-traversal/) | reverse every other level |
| [Minimum Depth](https://leetcode.com/problems/minimum-depth-of-binary-tree/) | first leaf popped |
| [Average](https://leetcode.com/problems/average-of-levels-in-binary-tree/) / [Largest Value in Each Level](https://leetcode.com/problems/find-largest-value-in-each-tree-row/) | aggregate per level |
| [Populating Next Right Pointers](https://leetcode.com/problems/populating-next-right-pointers-in-each-node/) | link consecutive nodes within a level |
| [Maximum Width](https://leetcode.com/problems/maximum-width-of-binary-tree/) | carry `(node, index)` with `2i, 2i+1`; width = `last − first + 1` |
| [Vertical Order Traversal](https://leetcode.com/problems/vertical-order-traversal-of-a-binary-tree/) | carry `(node, col)`; group by col |
| [Cousins in Binary Tree](https://leetcode.com/problems/cousins-in-binary-tree/) | same level, different parent |
| [All Nodes Distance K](https://leetcode.com/problems/all-nodes-distance-k-in-binary-tree/) | treat as a graph (parent map) → BFS from target |

---

## F. Trie (prefix tree) ★

LeetCode: [Implement Trie (Prefix Tree)](https://leetcode.com/problems/implement-trie-prefix-tree/)

A tree where **the path spells the word**. Node = `children` map + `end` flag (+ optional `count`).
Use when you have many prefix queries against a fixed word set (autocomplete, word search on a grid).

```python
class TrieNode:
    __slots__ = ('ch', 'end', 'cnt')
    def __init__(self): self.ch = {}; self.end = False; self.cnt = 0   # cnt = words passing through

class Trie:
    def __init__(self): self.root = TrieNode()
    def insert(self, w):
        n = self.root
        for c in w:
            n = n.ch.setdefault(c, TrieNode()); n.cnt += 1
        n.end = True
    def _walk(self, s):
        n = self.root
        for c in s:
            n = n.ch.get(c)
            if n is None: return None
        return n
    def search(self, w):       n = self._walk(w); return bool(n and n.end)
    def starts_with(self, p):  return self._walk(p) is not None
```

**Complexity:** `insert`, `search`, `starts_with`: O(L) time each, L = word/prefix length · O(total characters inserted) space for the nodes.

| Problem | Twist |
|---|---|
| **[Sum of Prefix Scores of Strings](https://leetcode.com/problems/sum-of-prefix-scores-of-strings/) ★** | `cnt` on every node; score(word) = Σ `cnt` along its path |
| [Design Add and Search Words](https://leetcode.com/problems/design-add-and-search-words-data-structure/) (`.`) | at `.` try every child (DFS) |
| [Word Search II](https://leetcode.com/problems/word-search-ii/) | DFS the grid **while walking the trie**; dead end when no child; remove found words to prune |
| [Longest Word in Dictionary](https://leetcode.com/problems/longest-word-in-dictionary/) / [Replace Words](https://leetcode.com/problems/replace-words/) / [Longest Common Prefix](https://leetcode.com/problems/longest-common-prefix/) | walk while `end` / stop at first `end` |
| [Maximum XOR of Two Numbers](https://leetcode.com/problems/maximum-xor-of-two-numbers-in-an-array/) | binary trie, greedily take the opposite bit |

---

## Recall triggers

* "for every node … subtree" → return a summary (tuple if needed).
* "modify / delete / insert / prune / invert" → `root.left = f(root.left)`.
* "shortest / nearest / by level / width / view" → BFS.
* "BST" → use the ordering (inorder = sorted; bounds; prune).
* "build from traversals" → first of preorder is root; split inorder.
* "prefix / starts with / autocomplete / many words on a grid" → Trie.

## Pitfalls

* Validating a BST by checking only children (need bounds).
* Rewiring without assigning the return value (`insert(root.left, v)` with no `root.left =`).
* Forgetting the `len(q)` snapshot in level order.
* Returning a *local* answer when the real answer passes through the node (diameter, max path sum) → global `best`.
