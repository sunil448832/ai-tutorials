"""Tabular Q-learning — the base algorithm (09 Module 2), on the 7×7 board. Pure Python, no dependencies.

PHASE 1  DATA       act ε-greedily on the Q-table, one step at a time, in the real environment
PHASE 2  TRAINING   after every step, move Q[s][a] toward the Bellman target  r + γ · max_a' Q[s'][a']
PHASE 3  INFERENCE  the greedy policy a = argmax_a Q[s][a]; ε and the learning rate are discarded

Every later algorithm in 09 is this loop with one or two pieces swapped (09 §2.7).
"""
import random

N, GOAL = 7, (6, 6)
MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]          # right, down, left, up   as (row, col)
ARROWS = "→↓←↑"
GAMMA, LR, EPSILON, EPISODES = 1.0, 0.1, 0.1, 5_000


# ─────────────────────────── the environment ───────────────────────────
def step(s, a):
    """Deterministic moves; a wall keeps you in place; −1 per move; the episode ends at the goal."""
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    s2 = (min(max(r, 0), N - 1), min(max(c, 0), N - 1))
    return s2, -1.0, s2 == GOAL


# ═══════════════════════ PHASE 1 + 2: act, then back up, one step at a time ═══════════════════════
def greedy(Q, s):
    return max(range(4), key=lambda a: Q[s][a])


def train(episodes=EPISODES, seed=0, trace_steps=0):
    random.seed(seed)
    Q = {(r, c): [0.0] * 4 for r in range(N) for c in range(N)}     # one row per state, one number per action
    n = 0
    for ep in range(episodes):
        s = (random.randrange(N), random.randrange(N))              # a random start every episode
        while s != GOAL:
            # PHASE 1: DATA — one ε-greedy step in the real environment
            a = random.randrange(4) if random.random() < EPSILON else greedy(Q, s)
            s2, r, done = step(s, a)
            # PHASE 2: TRAINING — one Bellman backup on the transition just seen
            target = r + (0.0 if done else GAMMA * max(Q[s2]))      # a guess built from the next state's guess
            td_error = target - Q[s][a]                              # how wrong the current guess was
            if n < trace_steps:
                print(f"  step {n + 1}: s={s} a={ARROWS[a]} r={r:+.0f} s'={s2} done={done}  "
                      f"target={target:+.2f}  Q[s][a] {Q[s][a]:+.2f} → {Q[s][a] + LR * td_error:+.3f}")
            Q[s][a] += LR * td_error
            s, n = s2, n + 1
    return Q


# ═══════════════════════ PHASE 3: INFERENCE — the greedy policy ═══════════════════════
def show(Q):
    print("policy (greedy arrow per cell)            V(s) = max_a Q(s,a)")
    for r in range(N):
        arrows = " ".join("G" if (r, c) == GOAL else ARROWS[greedy(Q, (r, c))] for c in range(N))
        values = " ".join(f"{max(Q[(r, c)]):5.1f}" for c in range(N))
        print(f"  {arrows}                  {values}")


def evaluate(Q):
    """Follow the greedy policy from every start; count how many reach the goal by a shortest path."""
    solved = optimal = 0
    for r in range(N):
        for c in range(N):
            if (r, c) == GOAL:
                continue
            s, moves = (r, c), 0
            while s != GOAL and moves < 50:
                s, _, _ = step(s, greedy(Q, s))
                moves += 1
            solved += s == GOAL
            optimal += s == GOAL and moves == (N - 1 - r) + (N - 1 - c)
    print(f"reached the goal from {solved}/48 start cells; by a shortest path from {optimal}/48")


if __name__ == "__main__":
    print("first updates (every Q starts at 0, so every target is −1 and every guess moves 0.1 toward it):")
    Q = train(trace_steps=4)
    print()
    show(Q)
    s = (5, 5)
    print(f"\nat {s}: V = {max(Q[s]):.2f}")
    for a in range(4):
        print(f"  {ARROWS[a]}  Q = {Q[s][a]:6.2f}   A = Q − V = {Q[s][a] - max(Q[s]):+.2f}")
    evaluate(Q)
