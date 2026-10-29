# 07 · Stack & Monotonic Stack

## Common-sense idea

A stack holds **"the most recent unfinished thing"**. Use it whenever an element must be matched with the
*nearest earlier* something: brackets, nested structures, undo, function calls — and, most importantly for
interviews, *"the next greater/smaller element"*.

**Monotonic stack picture**: people stand in a queue waiting for someone **taller** to arrive. When a taller
person arrives, everyone at the back who is shorter gets their answer ("the next taller is you") and leaves.
Whoever remains is still waiting — and because the shorter ones keep leaving, the line is always sorted
(decreasing heights). That sortedness is what "monotonic" means; it's a *consequence*, not something you enforce.

## The invariant

> The stack holds (indices of) elements whose answer is **not yet known**, in monotonic order.
> Each element is pushed once and popped once → O(n).

## Base: [Daily Temperatures](https://leetcode.com/problems/daily-temperatures/) ★ (next greater element)

```python
def daily_temperatures(t):
    res = [0] * len(t)
    stack = []                                  # indices still waiting for a warmer day
    for i, x in enumerate(t):
        while stack and t[stack[-1]] < x:       # x answers everyone shorter at the back
            j = stack.pop()
            res[j] = i - j
        stack.append(i)                         # now I wait
    return res
```

**Complexity:** O(n) time — each index is pushed once and popped at most once · O(n) space for the stack.

The four variants are the same loop with one comparison flipped or the scan reversed:

| Want | Scan | Pop while | Answer for popped `j` | Answer for `i` (if "previous") |
|---|---|---|---|---|
| next greater | left→right | `a[top] < x` | `i` | — |
| next smaller | left→right | `a[top] > x` | `i` | — |
| previous greater | left→right | `a[top] <= x` | — | `stack[-1]` after popping |
| previous smaller | left→right | `a[top] >= x` | — | `stack[-1]` after popping |

## Extensions

| Problem | Twist | Code delta |
|---|---|---|
| [Next Greater Element I](https://leetcode.com/problems/next-greater-element-i/) | same on `nums2`, map results, look up `nums1` | dict |
| [Next Greater Element II](https://leetcode.com/problems/next-greater-element-ii/) (circular) | scan `2n` with `i % n` | one loop |
| **[Online Stock Span](https://leetcode.com/problems/online-stock-span/) ★** | previous greater; span = `i − prev_greater_index` | push `(price, index)` |
| [Largest Rectangle in Histogram](https://leetcode.com/problems/largest-rectangle-in-histogram/) | bar `j` spans from *prev smaller* to *next smaller* | compute both in one pass |
| [Maximal Rectangle](https://leetcode.com/problems/maximal-rectangle/) | histogram per row + above | row loop |
| [Trapping Rain Water](https://leetcode.com/problems/trapping-rain-water/) (stack version) | a pop forms a basin between `stack[-1]` and `i` | width × bounded height |
| [Remove K Digits](https://leetcode.com/problems/remove-k-digits/) / [Remove Duplicate Letters](https://leetcode.com/problems/remove-duplicate-letters/) / [Smallest Subsequence](https://leetcode.com/problems/smallest-subsequence-of-distinct-characters/) | greedily pop a bigger char when a smaller arrives | increasing stack of chars |
| [Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) | next-greater logic + drop indices that left the window | **deque** |
| [Sum of Subarray Minimums](https://leetcode.com/problems/sum-of-subarray-minimums/) | each `a[i]` is the min of `left_i × right_i` subarrays | prev smaller & next smaller |
| [Car Fleet](https://leetcode.com/problems/car-fleet/) | sort by position; a car joins the fleet ahead if it would catch it | stack of arrival times |
| [132 Pattern](https://leetcode.com/problems/132-pattern/) | scan right→left, track max popped "2" | decreasing stack |
| [Asteroid Collision](https://leetcode.com/problems/asteroid-collision/) | push; collide with top while moving opposite | pop/push |

### [Largest Rectangle in Histogram](https://leetcode.com/problems/largest-rectangle-in-histogram/)

When bar `top` is popped by `i`, `i` is its **next smaller** (right boundary) and the new `stack[-1]` is its
**previous smaller** (left boundary). Width = `i − left − 1`. A sentinel `0` at the end pops everything.

```python
def largest_rectangle(h):
    h = h + [0]; stack = []; best = 0
    for i, x in enumerate(h):
        while stack and h[stack[-1]] >= x:
            top = stack.pop()
            left = stack[-1] if stack else -1
            best = max(best, h[top] * (i - left - 1))
        stack.append(i)
    return best
```

**Complexity:** O(n) time — each bar pushed and popped once · O(n) space.

### [Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) (monotonic **deque**)

Same "shorter people leave when a taller arrives" rule, plus: the person at the *front* leaves when they
fall out of the window. Front is always the window max.

```python
def max_sliding_window(a, k):
    dq = deque(); res = []                       # indices, values decreasing
    for i, x in enumerate(a):
        while dq and a[dq[-1]] <= x: dq.pop()    # x makes them irrelevant forever
        dq.append(i)
        if dq[0] <= i - k: dq.popleft()          # fell out of the window
        if i >= k - 1: res.append(a[dq[0]])
    return res
```

**Complexity:** O(n) time — each index enters and leaves the deque at most once · O(k) space for the deque (plus the output).

### [Remove K Digits](https://leetcode.com/problems/remove-k-digits/) (greedy monotonic increasing)

A bigger digit followed by a smaller one should go (removing it lowers the number most). So: while the top
is bigger than the incoming digit and removals remain → pop.

```python
def remove_k_digits(num, k):
    st = []
    for d in num:
        while k and st and st[-1] > d: st.pop(); k -= 1
        st.append(d)
    st = st[:len(st) - k] if k else st           # still have removals → trim the tail
    return ''.join(st).lstrip('0') or '0'
```

**Complexity:** O(n) time — each digit pushed and popped at most once · O(n) space.

---

## Plain stack problems (matching / nesting)

| Problem | Picture | Core line |
|---|---|---|
| [Valid Parentheses](https://leetcode.com/problems/valid-parentheses/) | push openers; a closer must match the top | `if not st or st.pop() != pair[ch]: return False` |
| [Min Stack](https://leetcode.com/problems/min-stack/) | store `(val, min_so_far)` per entry | `min = min(val, st[-1][1])` |
| **[Implement Queue using Stacks](https://leetcode.com/problems/implement-queue-using-stacks/) ★** | pouring a stack reverses it; pour `in → out` **only when `out` is empty** (pouring twice un-reverses) | amortised O(1) |
| [Evaluate Reverse Polish Notation](https://leetcode.com/problems/evaluate-reverse-polish-notation/) | operand → push; operator → pop two, push result | mind the order for `-` and `/` |
| [Basic Calculator](https://leetcode.com/problems/basic-calculator/) | push `(result, sign)` at `(`, pop at `)` | |
| [Decode String](https://leetcode.com/problems/decode-string/) `3[a2[c]]` | at `[` push `(current_string, repeat)`; at `]` pop and multiply | |
| [Simplify Path](https://leetcode.com/problems/simplify-path/) | `..` pops, `.` ignored | split on `/` |
| [Daily Temperatures](https://leetcode.com/problems/daily-temperatures/) / Next Greater | see above | |
| Iterative DFS / tree traversal | the stack **is** the call stack | → [09 tree](09-tree.md) |
| [Backspace String Compare](https://leetcode.com/problems/backspace-string-compare/) | `#` pops | or two pointers from the end |

```python
class MyQueue:                                   # Notion ★
    def __init__(self): self.inp, self.out = [], []
    def push(self, x): self.inp.append(x)
    def _shift(self):
        if not self.out:                         # only pour when out is empty
            while self.inp: self.out.append(self.inp.pop())
    def pop(self):  self._shift(); return self.out.pop()
    def peek(self): self._shift(); return self.out[-1]
    def empty(self): return not self.inp and not self.out
```

**Complexity:** `push` O(1); `pop`/`peek` amortised O(1) — each element is moved from `inp` to `out` at most once (a single call can be O(n)) · O(n) space.

## Recall triggers

* "next / previous greater / smaller", "how many days until…", "span", "nearest taller" → monotonic stack.
* "largest rectangle / area under bars" → prev & next smaller.
* "maximum of every window" → monotonic deque.
* "remove digits/letters to get the smallest result" → greedy pop with an increasing stack.
* "parentheses / nested / decode / calculator" → plain stack with state pushed at `(`/`[`.

## Pitfalls

* Pushing values instead of **indices** when you need distances or widths.
* Strict vs non-strict comparison decides how ties are handled — pick it by asking "should an equal element
  answer me or not?"
* Forgetting the sentinel (append a `0` / `-inf`) to flush the stack at the end.
