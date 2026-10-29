# 18 · Intervals, Greedy, Math, Bits

Four small toolboxes. Each has one picture and one base; the rest are twists.

---

## A. Intervals — sort by start, sweep, carry the current block

### Common-sense idea

Lay the intervals on a timeline sorted by start. Walk left to right carrying the **current merged block**.
The next interval overlaps iff it starts before the block ends.

### Base: [Merge Intervals](https://leetcode.com/problems/merge-intervals/)

```python
def merge(intervals):
    intervals.sort(); out = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)   # overlaps → extend the block
        else: out.append([s, e])                               # gap → start a new block
    return out
```

**Complexity:** O(n log n) time (the sort dominates; the sweep is O(n)) · O(n) space for the output.

| Problem | Twist |
|---|---|
| [Insert Interval](https://leetcode.com/problems/insert-interval/) | three phases: all before, merge the overlapping ones, all after |
| [Meeting Rooms](https://leetcode.com/problems/meeting-rooms/) (can attend all?) | sort; any `start < prev_end` → no |
| [Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) (rooms needed) | heap of end times ([10](10-heap.md)) **or** sweep line: `+1` at start, `−1` at end, max running count |
| [Non-overlapping Intervals](https://leetcode.com/problems/non-overlapping-intervals/) (min removals) | sort by **end**; greedily keep the one that ends earliest (classic activity selection) |
| [Minimum Number of Arrows to Burst Balloons](https://leetcode.com/problems/minimum-number-of-arrows-to-burst-balloons/) | same as above, counting groups |
| [Interval List Intersections](https://leetcode.com/problems/interval-list-intersections/) | two pointers; intersection = `[max(s), min(e)]`; advance the one that ends first |
| [Employee Free Time](https://leetcode.com/problems/employee-free-time/) | merge all, gaps are the answer |
| My Calendar [I](https://leetcode.com/problems/my-calendar-i/)/[II](https://leetcode.com/problems/my-calendar-ii/)/[III](https://leetcode.com/problems/my-calendar-iii/), Car Pooling, Corporate Flight Bookings | **difference array** / sweep line |
| [Remove Covered Intervals](https://leetcode.com/problems/remove-covered-intervals/) | sort by start asc, end desc; keep if end > max end so far |
| Maximum CPU Load / Max overlapping | sweep line |

```python
def erase_overlap_intervals(intervals):          # Non-overlapping Intervals
    intervals.sort(key=lambda x: x[1])           # by END
    end = float('-inf'); removed = 0
    for s, e in intervals:
        if s >= end: end = e                     # compatible → keep
        else: removed += 1                       # overlaps the kept one → drop this one
    return removed

def car_pooling(trips, capacity):                # sweep line / difference array
    delta = defaultdict(int)
    for n, s, e in trips: delta[s] += n; delta[e] -= n
    load = 0
    for t in sorted(delta):
        load += delta[t]
        if load > capacity: return False
    return True
```

**Complexity:**

- `erase_overlap_intervals`: O(n log n) time · O(1) extra space besides the sort
- `car_pooling`: O(n log n) time — sorting the event times · O(n) space

Common sense for "keep the earliest-ending": it leaves the most room for everything after it.
Common sense for sweep line: everyone entering raises the headcount, leaving lowers it; the peak headcount
is the number of rooms.

---

## B. Greedy — only when a local choice can never hurt

### Common-sense idea

Greedy is valid when you can argue: *"swapping my choice for any other can't make the future worse"*
(exchange argument). If you can't say that sentence, it's probably DP.

| Problem | The local rule | Why it's safe |
|---|---|---|
| [Jump Game](https://leetcode.com/problems/jump-game/) | carry `farthest` reach; stuck if `i > farthest` | reaching further never hurts |
| [Jump Game II](https://leetcode.com/problems/jump-game-ii/) | BFS by "levels" of reach: when `i == current_end`, jump, `current_end = farthest` | each level = one jump |
| [Gas Station](https://leetcode.com/problems/gas-station/) | if total gas ≥ total cost a solution exists; start just after the point where the running tank went negative | any start before it fails at the same spot |
| [Partition Labels](https://leetcode.com/problems/partition-labels/) | cut when `i == last occurrence of every char seen in this part` | |
| [Hand of Straights](https://leetcode.com/problems/hand-of-straights/) / [Divide Array in Sets of K](https://leetcode.com/problems/divide-array-in-sets-of-k-consecutive-numbers/) | always start a run from the smallest remaining | smallest can only be a run start |
| [Task Scheduler](https://leetcode.com/problems/task-scheduler/) (formula) | `max(n_tasks, (maxf−1)(n+1) + #maxf)` | |
| [Candy](https://leetcode.com/problems/candy/) | two passes (left→right, right→left), take max | |
| [Assign Cookies](https://leetcode.com/problems/assign-cookies/) / [Boats to Save People](https://leetcode.com/problems/boats-to-save-people/) / [Two City Scheduling](https://leetcode.com/problems/two-city-scheduling/) | sort, pair extremes or by cost difference | |
| Minimum Platforms / [Meeting Rooms II](https://leetcode.com/problems/meeting-rooms-ii/) | sweep | |
| [Maximum Subarray](https://leetcode.com/problems/maximum-subarray/) | Kadane ([05](05-kadane-and-voting.md)) | |
| Huffman / [Connect Sticks](https://leetcode.com/problems/minimum-cost-to-connect-sticks/) | combine two smallest | |
| Kruskal / Prim | cheapest safe edge | |

```python
def can_jump(a):
    far = 0
    for i, x in enumerate(a):
        if i > far: return False
        far = max(far, i + x)
    return True

def jump(a):                                     # Jump Game II
    jumps = cur_end = far = 0
    for i in range(len(a) - 1):
        far = max(far, i + a[i])
        if i == cur_end: jumps += 1; cur_end = far
    return jumps

def can_complete_circuit(gas, cost):
    if sum(gas) < sum(cost): return -1
    start = tank = 0
    for i in range(len(gas)):
        tank += gas[i] - cost[i]
        if tank < 0: start, tank = i + 1, 0      # everything from start..i fails here
    return start
```

**Complexity:**

- `can_jump`: O(n) time · O(1) space
- `jump`: O(n) time · O(1) space
- `can_complete_circuit`: O(n) time · O(1) space

---

## C. Math

### Prime check ★ — why 6k ± 1

LeetCode: [Count Primes](https://leetcode.com/problems/count-primes/) · [Pow(x, n)](https://leetcode.com/problems/powx-n/)

Every integer is `6k + r` with `r ∈ {0,1,2,3,4,5}`. `6k, 6k+2, 6k+4` are even; `6k+3` is divisible by 3.
So after ruling out 2 and 3, **every prime is `6k ± 1`** — test only those divisors, up to √n.

```python
def is_prime(n):
    if n < 2: return False
    if n < 4: return True
    if n % 2 == 0 or n % 3 == 0: return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0: return False
        i += 6
    return True

def count_primes(n):                             # Sieve of Eratosthenes: all primes < n
    if n < 3: return 0
    is_p = [True] * n; is_p[0] = is_p[1] = False
    for i in range(2, int(n ** 0.5) + 1):
        if is_p[i]: is_p[i*i::i] = [False] * len(is_p[i*i::i])
    return sum(is_p)

def gcd(a, b):
    while b: a, b = b, a % b
    return a                                     # lcm = a * b // gcd

def my_pow(x, n):                                # fast exponentiation: square and halve
    if n < 0: x, n = 1 / x, -n
    res = 1
    while n:
        if n & 1: res *= x
        x *= x; n >>= 1
    return res
```

**Complexity:**

- `is_prime`: O(√n) time · O(1) space
- `count_primes`: O(n log log n) time · O(n) space
- `gcd`: O(log min(a, b)) time · O(1) space
- `my_pow`: O(log n) time · O(1) space

| Problem | Trick |
|---|---|
| [Happy Number](https://leetcode.com/problems/happy-number/) | Floyd cycle detection on the digit-square function |
| [Reverse Integer](https://leetcode.com/problems/reverse-integer/) / [Palindrome Number](https://leetcode.com/problems/palindrome-number/) | peel digits with `% 10`, `// 10` |
| [Plus One](https://leetcode.com/problems/plus-one/) / [Add Strings](https://leetcode.com/problems/add-strings/) / [Multiply Strings](https://leetcode.com/problems/multiply-strings/) | grade-school; product digit `i+j`, `i+j+1` |
| Excel Sheet Column [Number](https://leetcode.com/problems/excel-sheet-column-number/)/[Title](https://leetcode.com/problems/excel-sheet-column-title/) | base 26 **with offset 1** (`n -= 1` before `% 26`) |
| [Roman to Integer](https://leetcode.com/problems/roman-to-integer/) | subtract when a smaller symbol precedes a larger |
| [Factorial Trailing Zeroes](https://leetcode.com/problems/factorial-trailing-zeroes/) | count factors of 5: `n//5 + n//25 + …` |
| [Sqrt(x)](https://leetcode.com/problems/sqrtx/) | binary search ([08](08-binary-search.md)) |
| [Rotate Image](https://leetcode.com/problems/rotate-image/) | transpose, then reverse each row |
| [Spiral Matrix](https://leetcode.com/problems/spiral-matrix/) | shrink four bounds |
| [Set Matrix Zeroes](https://leetcode.com/problems/set-matrix-zeroes/) | use first row/column as the marker arrays |
| [Pow(x, n)](https://leetcode.com/problems/powx-n/), [Super Pow](https://leetcode.com/problems/super-pow/) | square-and-multiply; Python `pow(a, b, m)` |
| [Count Primes](https://leetcode.com/problems/count-primes/) | sieve |
| [Ugly Number II](https://leetcode.com/problems/ugly-number-ii/) | k-way merge of ×2, ×3, ×5 streams |
| [Random Pick with Weight](https://leetcode.com/problems/random-pick-with-weight/) | prefix sums + `bisect` |
| [Shuffle an Array](https://leetcode.com/problems/shuffle-an-array/) | Fisher–Yates |

---

## D. Bits

LeetCode: [Single Number](https://leetcode.com/problems/single-number/) · [Single Number III](https://leetcode.com/problems/single-number-iii/) · [Missing Number](https://leetcode.com/problems/missing-number/) · [Counting Bits](https://leetcode.com/problems/counting-bits/) · [Number of 1 Bits](https://leetcode.com/problems/number-of-1-bits/)

| Identity | Meaning | Use |
|---|---|---|
| `x & (x - 1)` | clear the lowest set bit | count bits, power of two (`x & (x-1) == 0`) |
| `x & -x` | isolate the lowest set bit | split groups by a bit |
| `a ^ a = 0`, `a ^ 0 = a` | XOR cancels pairs | Single Number, Missing Number |
| `(a & b) << 1` | the carry | Sum of Two Integers (`a ^ b` is the carry-less sum) |
| `1 << k`, `x >> k & 1` | set / read bit k | bitmasks over subsets |

```python
def single_number(a):                            # every element twice except one
    r = 0
    for x in a: r ^= x
    return r

def single_number_iii(a):                        # two singles: split by a bit where they differ
    x = 0
    for v in a: x ^= v
    low = x & -x
    p = q = 0
    for v in a:
        if v & low: p ^= v
        else: q ^= v
    return [p, q]

def missing_number(a):
    r = len(a)
    for i, x in enumerate(a): r ^= i ^ x
    return r

def count_bits(n):                               # dp[i] = dp[i >> 1] + (i & 1)
    dp = [0] * (n + 1)
    for i in range(1, n + 1): dp[i] = dp[i >> 1] + (i & 1)
    return dp

def hamming_weight(x):
    c = 0
    while x: x &= x - 1; c += 1
    return c

def subsets_by_mask(nums):                       # every mask 0..2^n-1 is a subset
    n = len(nums)
    return [[nums[i] for i in range(n) if mask >> i & 1] for mask in range(1 << n)]
```

**Complexity:**

- `single_number`: O(n) time · O(1) space
- `single_number_iii`: O(n) time · O(1) space
- `missing_number`: O(n) time · O(1) space
- `count_bits`: O(n) time · O(n) space (the output)
- `hamming_weight`: O(k) time, k = number of set bits (≤ 32) · O(1) space
- `subsets_by_mask`: O(n·2ⁿ) time · O(n·2ⁿ) space for the output

| Problem | Trick |
|---|---|
| [Single Number II](https://leetcode.com/problems/single-number-ii/) (others appear 3×) | count bits mod 3, or the `ones/twos` state machine |
| [Reverse Bits](https://leetcode.com/problems/reverse-bits/) | build result bit by bit, 32 times |
| Power of [Two](https://leetcode.com/problems/power-of-two/) / [Four](https://leetcode.com/problems/power-of-four/) | `x & (x-1) == 0` (+ `x & 0x55555555` for four) |
| [Maximum XOR of Two Numbers](https://leetcode.com/problems/maximum-xor-of-two-numbers-in-an-array/) | binary trie ([09](09-tree.md)) or prefix-greedy with a set |
| [Bitwise AND of Numbers Range](https://leetcode.com/problems/bitwise-and-of-numbers-range/) | shift both until equal; shift back |
| [Gray Code](https://leetcode.com/problems/gray-code/) | `i ^ (i >> 1)` |
| [UTF-8 Validation](https://leetcode.com/problems/utf-8-validation/) | check leading bits |

## Recall triggers

* "intervals / meetings / calendar / overlapping" → sort, then sweep or heap of ends.
* "minimum removals to make non-overlapping" → sort by end, keep earliest end.
* "can reach / minimum jumps / circuit" → carry a running best (greedy).
* "prime / gcd / power" → the four functions above.
* "appears once while others appear twice" / "missing" / "O(1) space, no extra memory" → XOR.
* "n ≤ 20 and subsets" → bitmask.
