# 04 · Sliding Window

## Common-sense idea

A **caterpillar**. The head (`right`) moves forward eating; when the stomach breaks a rule (a repeated
char, too many distinct, sum too big…), the tail (`left`) moves forward until the rule holds again.
Both ends only ever move forward → O(n).

It works only when the condition is **monotonic**: growing the window can only make it worse, shrinking
only better. (Negative numbers in a "sum" window break this → use [02 prefix sum](02-prefix-sum.md).)

## The invariant

Two shapes — know which one the question is:

| Question | Loop shape | Invariant after each `right` |
|---|---|---|
| **Longest** window that satisfies a rule | `add right; while BROKEN: drop left; best = max` | window is valid |
| **Shortest** window that satisfies a rule | `add right; while SATISFIED: best = min; drop left` | window is minimal-from-the-left |
| **Fixed** size `k` | `add right; if size > k: drop left; if size == k: check` | window is exactly `k` |

Everything else is: *what do I keep in the "stomach" so that checking the rule is O(1)?* (a set, a count map,
a running sum, a `maxf`, a `have/need` counter).

## Base: [Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/) ★

Rule: no repeats. Stomach: a set.

```python
def length_of_longest_substring(s):
    seen = set(); left = best = 0
    for right, ch in enumerate(s):
        while ch in seen:                      # rule broken → shrink until fixed
            seen.remove(s[left]); left += 1
        seen.add(ch)
        best = max(best, right - left + 1)
    return best
```

**Complexity:** O(n) time — each character enters and leaves the window at most once · O(min(n, σ)) space, σ = alphabet size.

(Optional speed-up: keep `last[ch]` and jump `left = max(left, last[ch] + 1)`. Same invariant.)

## Base: [Minimum Window Substring](https://leetcode.com/problems/minimum-window-substring/) ★ (the "shortest" shape)

Rule: window contains all of `t`. Stomach: `window` counts + `have` = number of distinct chars whose
requirement is currently met. `have == len(need)` is the O(1) rule check (instead of comparing two dicts).

```python
def min_window(s, t):
    need = Counter(t); required = len(need)
    window = {}; have = 0
    left = 0; best = (float('inf'), 0, 0)
    for right, ch in enumerate(s):
        window[ch] = window.get(ch, 0) + 1
        if ch in need and window[ch] == need[ch]: have += 1       # just met this char's need
        while have == required:                                     # satisfied → try to shrink
            if right - left + 1 < best[0]: best = (right - left + 1, left, right)
            lc = s[left]; window[lc] -= 1
            if lc in need and window[lc] < need[lc]: have -= 1     # just broke this char's need
            left += 1
    return "" if best[0] == float('inf') else s[best[1]:best[2] + 1]
```

**Complexity:** O(|s| + |t|) time — `left` and `right` each move at most |s| times · O(σ) space for the two counters.

The `==` on entry and `<` on exit are the two edges of "exactly meeting the requirement".

## Extensions

| Problem | Rule (what breaks the window) | Stomach | Shape |
|---|---|---|---|
| **[Longest Repeating Character Replacement](https://leetcode.com/problems/longest-repeating-character-replacement/) ★** | `len - maxFreq > k` | counts + `maxf` | longest |
| [Max Consecutive Ones III](https://leetcode.com/problems/max-consecutive-ones-iii/) | zeros in window `> k` | zero count | longest |
| [Fruit Into Baskets](https://leetcode.com/problems/fruit-into-baskets/) / [At Most K Distinct Chars](https://leetcode.com/problems/longest-substring-with-at-most-k-distinct-characters/) | distinct `> k` | count map | longest |
| [Minimum Size Subarray Sum](https://leetcode.com/problems/minimum-size-subarray-sum/) (positives) | `sum >= target` ⇒ satisfied | running sum | shortest |
| [Permutation in String](https://leetcode.com/problems/permutation-in-string/) / [Find All Anagrams](https://leetcode.com/problems/find-all-anagrams-in-a-string/) | counts differ | 26-array vs 26-array | fixed = `len(p)` |
| Max Sum Subarray of Size K | — | running sum | fixed |
| [Sliding Window Maximum](https://leetcode.com/problems/sliding-window-maximum/) | need max in window | monotonic deque | fixed → [07](07-stack.md) |
| [Subarrays with K Different Integers](https://leetcode.com/problems/subarrays-with-k-different-integers/) (exactly K) | `atMost(k) - atMost(k-1)` | count map | longest ×2 |
| [Count Subarrays Where Max Appears ≥ K Times](https://leetcode.com/problems/count-subarrays-where-max-element-appears-at-least-k-times/) | occurrences of max `>= k` ⇒ every left-extension counts | counter | counting |
| [Longest Subarray of 1s After Deleting One](https://leetcode.com/problems/longest-subarray-of-1s-after-deleting-one-element/) | zeros `> 1` | zero count | longest −1 |
| [Minimum Window Subsequence](https://leetcode.com/problems/minimum-window-subsequence/) | order matters → not a window; two pointers / DP | | |
| [Longest Substring with At Least K Repeating](https://leetcode.com/problems/longest-substring-with-at-least-k-repeating-characters/) | not monotonic; fix #distinct (1..26) then window | | 26 windows |

### [Longest Repeating Character Replacement](https://leetcode.com/problems/longest-repeating-character-replacement/) ★

```python
def character_replacement(s, k):
    count = {}; left = maxf = best = 0
    for right, ch in enumerate(s):
        count[ch] = count.get(ch, 0) + 1
        maxf = max(maxf, count[ch])
        if (right - left + 1) - maxf > k:      # 'if', not 'while': window only ever needs to shrink by 1
            count[s[left]] -= 1; left += 1
        best = max(best, right - left + 1)
    return best
```

**Complexity:** O(n) time · O(σ) space (≤ 26 counts).

Why `maxf` is never decreased: a stale, too-large `maxf` only prevents the window from shrinking, and a window
of that size was valid at some point — since we want the *longest*, that's harmless. (For a "count all valid
windows" variant you *would* need the true max.)

### [Permutation in String](https://leetcode.com/problems/permutation-in-string/) (fixed window, signature compare)

```python
def check_inclusion(p, s):
    if len(p) > len(s): return False
    need = [0] * 26; win = [0] * 26
    for ch in p: need[ord(ch) - 97] += 1
    for i, ch in enumerate(s):
        win[ord(ch) - 97] += 1
        if i >= len(p): win[ord(s[i - len(p)]) - 97] -= 1    # drop the char that fell out
        if win == need: return True
    return False
```

**Complexity:** O(|p| + 26·|s|) = O(|s|) time — one 26-entry comparison per step · O(1) space.

### "Exactly K" = atMost(K) − atMost(K−1)

```python
def subarrays_with_k_distinct(a, k):
    def at_most(k):
        cnt = {}; left = res = 0
        for right, x in enumerate(a):
            cnt[x] = cnt.get(x, 0) + 1
            while len(cnt) > k:
                cnt[a[left]] -= 1
                if cnt[a[left]] == 0: del cnt[a[left]]
                left += 1
            res += right - left + 1            # every window ending at right with left' >= left is valid
        return res
    return at_most(k) - at_most(k - 1)
```

**Complexity:** O(n) time — two linear `at_most` passes · O(k) space for the window counter.

`res += right - left + 1` is the counting trick: once `[left, right]` is valid, so are all its suffixes.

## Recall triggers

* "substring / subarray / contiguous" + "longest / shortest / count / exists" + a rule → window.
* Positive numbers and "sum ≥/≤ target" → window. Negatives → prefix sum.
* "at most K" → longest shape; "exactly K" → atMost(K) − atMost(K−1).
* "anagram / permutation of p in s" → fixed window of `len(p)` with 26-count compare.
* Strings → the stomach is almost always a 26-array or a count map (Notion's rule).

## Pitfalls

* Mixing the two shapes (shrinking on *valid* in a longest problem, or vice versa).
* Updating `best` before fixing the window (longest shape) — always fix first, then measure.
* Deleting zero-count keys when the rule depends on `len(count)`.
