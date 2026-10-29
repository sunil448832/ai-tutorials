"""Shared environments and evaluation helpers for the one-program-per-family RL code in 09 Module 4 (§4).

Every environment is the §2.2 board (or a close relative), so the algorithms can be compared directly:
  GridEnv        7×7 board, 4 discrete moves, −1 per move, reach (6,6)          DQN, IQL
  VecGridEnv     the same board, N copies stepped together as tensors            PPO
  rollout_paths  the board as "prompt → token sequence" (start cell → moves)     GRPO, DPO
  PointEnv       continuous version: (x, y) ∈ [0,6]², action (dx, dy) ∈ [−1,1]²  SAC
  TicTacToe      a two-player game                                               AlphaZero
"""
import math
import random

import torch

N, GOAL = 7, (6, 6)
MOVES = [(0, 1), (1, 0), (0, -1), (-1, 0)]          # right, down, left, up   as (row, col)
ARROWS = "→↓←↑"
MOVES_T = torch.tensor(MOVES)


def expert_action(pos):
    """A shortest-path oracle: alternate right and down along the diagonal staircase."""
    r, c = pos
    if r == N - 1:
        return 0                                   # bottom row: go right
    if c == N - 1:
        return 1                                   # right column: go down
    return 1 if r < c else 0                       # staircase: right, down, right, down …


# ─────────────────────────── discrete board ───────────────────────────
class GridEnv:
    """7×7 board, start anywhere, reach (6,6). Reward −1 per move. Episode cut off after 50 moves.

    obs = (row/6, col/6): two numbers, so a network can generalise across cells.
    """
    MAX_STEPS = 50
    n_actions, obs_dim = 4, 2

    def obs_of(self, pos):
        return (pos[0] / (N - 1), pos[1] / (N - 1))

    def reset(self, start=None):
        self.pos = start
        while self.pos is None or self.pos == GOAL:
            self.pos = (random.randrange(N), random.randrange(N))
        self.t = 0
        return self.obs_of(self.pos)

    def step(self, a):
        dr, dc = MOVES[a]
        self.pos = (min(max(self.pos[0] + dr, 0), N - 1), min(max(self.pos[1] + dc, 0), N - 1))
        self.t += 1
        terminated = self.pos == GOAL                # a real end: no future
        truncated = self.t >= self.MAX_STEPS         # a time limit: the future still exists
        return self.obs_of(self.pos), -1.0, terminated, truncated


class VecGridEnv:
    """n copies of GridEnv as tensors, with automatic reset. Returns the pre-reset obs for bootstrapping."""
    MAX_STEPS = 50
    n_actions, obs_dim = 4, 2

    def __init__(self, n):
        self.n = n
        self.pos = torch.zeros(n, 2, dtype=torch.long)
        self.t = torch.zeros(n, dtype=torch.long)
        self._reset_where(torch.ones(n, dtype=torch.bool))

    def _reset_where(self, m):
        while m.any():
            self.pos[m] = torch.randint(0, N, (int(m.sum()), 2))
            self.t[m] = 0
            m = m & (self.pos == torch.tensor(GOAL)).all(1)      # re-draw any start on the goal

    def obs(self):
        return self.pos.float() / (N - 1)

    def step(self, a):
        self.pos = (self.pos + MOVES_T[a]).clamp(0, N - 1)
        self.t += 1
        final_obs = self.obs()                                   # obs BEFORE auto-reset
        terminated = (self.pos == torch.tensor(GOAL)).all(1)
        truncated = (self.t >= self.MAX_STEPS) & ~terminated
        self._reset_where(terminated | truncated)
        reward = torch.full((self.n,), -1.0)
        return self.obs(), reward, terminated, truncated, final_obs


# ─────────────────────────── the board as "prompt → token sequence" ───────────────────────────
def random_starts(n):
    out = []
    while len(out) < n:
        s = (random.randrange(N), random.randrange(N))
        if s != GOAL:
            out.append(s)
    return out


def rollout_paths(policy, starts, max_len=16, greedy=False):
    """Generate a move sequence ('completion') for each start cell ('prompt'), stopping at the goal.

    Returns obs [B, T, 2], actions [B, T], mask [B, T] (1 = a real token), reached [B], length [B], end_pos [B, 2].
    Generation runs without gradients, like an inference engine; log-probs are recomputed for training.
    """
    B = len(starts)
    pos = torch.tensor(starts, dtype=torch.long)
    alive = torch.ones(B, dtype=torch.bool)
    obs_l, act_l, mask_l = [], [], []
    for _ in range(max_len):
        obs = pos.float() / (N - 1)
        with torch.no_grad():
            logits = policy(obs)
        a = logits.argmax(-1) if greedy else torch.distributions.Categorical(logits=logits).sample()
        obs_l.append(obs); act_l.append(a); mask_l.append(alive.clone())
        pos = torch.where(alive.unsqueeze(1), (pos + MOVES_T[a]).clamp(0, N - 1), pos)
        alive = alive & ~(pos == torch.tensor(GOAL)).all(1)
    mask = torch.stack(mask_l, 1).float()
    return (torch.stack(obs_l, 1), torch.stack(act_l, 1), mask,
            ~alive, mask.sum(1), pos)


def sequence_logprob(policy, obs, actions, mask):
    """log π(completion | prompt) = Σ_t log π(a_t | s_t) over real tokens; also returns per-token log-probs."""
    logp_tok = torch.log_softmax(policy(obs), -1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return (logp_tok * mask).sum(1), logp_tok


# ─────────────────────────── continuous board ───────────────────────────
class PointEnv:
    """Continuous board: position (x, y) ∈ [0, 6]², action (dx, dy) ∈ [−1, 1]². Reach within 0.5 of (6, 6)."""
    SIZE, RADIUS, MAX_STEPS = 6.0, 0.5, 50
    obs_dim, act_dim = 2, 2

    def reset(self, start=None):
        self.pos = list(start) if start else None
        while self.pos is None or self._at_goal():
            self.pos = [random.uniform(0, self.SIZE), random.uniform(0, self.SIZE)]
        self.t = 0
        return self.obs()

    def _at_goal(self):
        return math.dist(self.pos, (self.SIZE, self.SIZE)) <= self.RADIUS

    def obs(self):
        return (self.pos[0] / self.SIZE, self.pos[1] / self.SIZE)

    def step(self, action):
        self.pos = [min(max(p + max(min(float(a), 1.0), -1.0), 0.0), self.SIZE)
                    for p, a in zip(self.pos, action)]
        self.t += 1
        terminated = self._at_goal()
        truncated = self.t >= self.MAX_STEPS
        return self.obs(), -1.0, terminated, truncated


# ─────────────────────────── tic-tac-toe ───────────────────────────
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """Boards are CANONICAL: +1 = the player to move, −1 = the opponent. After a move the board is negated."""

    @staticmethod
    def initial():
        return [0] * 9

    @staticmethod
    def legal(board):
        return [i for i in range(9) if board[i] == 0]

    @staticmethod
    def play(board, i):
        """Current player moves at i. Returns (next canonical board, done, value for the player who just moved)."""
        b = board.copy()
        b[i] = 1
        if any(b[x] == b[y] == b[z] == 1 for x, y, z in LINES):
            return [-v for v in b], True, 1.0          # mover won
        if 0 not in b:
            return [-v for v in b], True, 0.0          # draw
        return [-v for v in b], False, 0.0


# ─────────────────────────── evaluation on the discrete board ───────────────────────────
def evaluate_grid(act_fn, env=None, show=True):
    """Run a greedy policy from all 48 start cells. act_fn(obs_tuple) -> action index."""
    env = env or GridEnv()
    rows, solved, optimal = [], 0, 0
    for r in range(N):
        row = []
        for c in range(N):
            if (r, c) == GOAL:
                row.append("G"); continue
            row.append(ARROWS[act_fn(env.reset(start=(r, c)))])
            s, n, done, term = env.reset(start=(r, c)), 0, False, False
            while not done:
                s, _, term, trunc = env.step(act_fn(s))
                n, done = n + 1, term or trunc
            solved += term
            optimal += term and n == (N - 1 - r) + (N - 1 - c)
        rows.append(" ".join(row))
    if show:
        print("\n".join(rows))
    print(f"reached the goal from {solved}/48 start cells; by a shortest path from {optimal}/48")
    return solved, optimal
