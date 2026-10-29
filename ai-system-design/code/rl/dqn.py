"""DQN — the value-based family (09 §2.6).

PHASE 1  DATA       act ε-greedily on Q_θ, store every (s, a, r, s', done) in a replay buffer
PHASE 2  TRAINING   sample a minibatch, regress Q_θ(s, a) onto the Bellman target r + γ max_a' Q(s', a')
PHASE 3  INFERENCE  deploy Q_θ alone: a = argmax_a Q_θ(s, a)

Task: the 7×7 board, −1 per move, reach (6,6). The network sees (row/6, col/6) and must generalise across cells.
"""
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import N, GOAL, GridEnv, evaluate_grid


# ─────────────────────────── models ───────────────────────────
class QNet(nn.Module):
    """Q_θ(s) → one value per action. The only network that is trained."""
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, s):
        return self.net(s)


class ReplayBuffer:
    """Circular buffer of single transitions (s, a, r, s', done). No trajectory structure: sampling is uniform."""
    def __init__(self, capacity, obs_dim):
        self.s, self.s2 = torch.zeros(capacity, obs_dim), torch.zeros(capacity, obs_dim)
        self.a = torch.zeros(capacity, dtype=torch.long)
        self.r, self.done = torch.zeros(capacity), torch.zeros(capacity)
        self.capacity, self.idx, self.size = capacity, 0, 0

    def add(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i] = torch.tensor(s), a, r
        self.s2[i], self.done[i] = torch.tensor(s2), float(done)
        self.idx = (i + 1) % self.capacity                 # the oldest entry is overwritten first
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        ix = torch.randint(0, self.size, (batch_size,))    # uniform and random → decorrelated
        return self.s[ix], self.a[ix], self.r[ix], self.s2[ix], self.done[ix]


@dataclass
class Config:
    total_steps: int = 30_000      # environment steps = datapoints collected
    buffer_size: int = 10_000
    learning_starts: int = 1_000   # random play before the first update, so early minibatches are diverse
    train_freq: int = 1            # one gradient step every train_freq env steps
    batch_size: int = 64
    gamma: float = 0.99
    lr: float = 1e-3
    target_update: int = 500       # C: copy Q_θ → Q_targ every C env steps
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000  # linear annealing of ε
    max_grad_norm: float = 10.0
    log_every: int = 5_000
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — ε-greedy interaction into the buffer ═══════════════════════
def epsilon(step, cfg):
    frac = min(step / cfg.eps_decay_steps, 1.0)
    return cfg.eps_start + frac * (cfg.eps_end - cfg.eps_start)


def collect_step(env, q, buf, s, step, cfg):
    """One environment step with the current Q_θ. Returns the next state and the finished episode's return (or None)."""
    if random.random() < epsilon(step, cfg):
        a = random.randrange(env.n_actions)                # explore
    else:
        with torch.no_grad():
            a = q(torch.tensor(s)).argmax().item()         # exploit
    s2, r, terminated, truncated = env.step(a)
    buf.add(s, a, r, s2, terminated)                       # done = TERMINATED only: a time-out still has a future
    if terminated or truncated:
        return env.reset(), r, True                        # new episode; the loop does not stop
    return s2, r, False


# ═══════════════════════ PHASE 2: TRAINING — one Double-DQN update from the buffer ═══════════════════════
def update(q, q_targ, opt, buf, cfg):
    s, a, r, s2, done = buf.sample(cfg.batch_size)
    q_sa = q(s).gather(1, a.unsqueeze(1)).squeeze(1)                    # Q_θ(s, a)
    with torch.no_grad():
        a_star = q(s2).argmax(1, keepdim=True)                          # online net CHOOSES a*   (Double DQN)
        q_next = q_targ(s2).gather(1, a_star).squeeze(1)                # target net EVALUATES it
        y = r + cfg.gamma * (1.0 - done) * q_next                       # Bellman target; no gradient
    loss = F.smooth_l1_loss(q_sa, y)                                    # Huber: robust to large TD errors
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(q.parameters(), cfg.max_grad_norm)
    opt.step()
    return loss.item()


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    env = GridEnv()
    q = QNet(env.obs_dim, env.n_actions)
    q_targ = QNet(env.obs_dim, env.n_actions)
    q_targ.load_state_dict(q.state_dict())                 # start identical; frozen between syncs
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    buf = ReplayBuffer(cfg.buffer_size, env.obs_dim)

    s, ep_return, returns, losses = env.reset(), 0.0, [], []
    for step in range(1, cfg.total_steps + 1):
        s, r, ep_done = collect_step(env, q, buf, s, step, cfg)         # PHASE 1: one new datapoint
        ep_return += r
        if ep_done:
            returns.append(ep_return); ep_return = 0.0

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:  # PHASE 2: one minibatch update
            losses.append(update(q, q_targ, opt, buf, cfg))

        if step % cfg.target_update == 0:                               # target sync
            q_targ.load_state_dict(q.state_dict())

        if step % cfg.log_every == 0:
            recent, recent_l = returns[-100:], losses[-500:]
            print(f"step {step:6d}  ε={epsilon(step, cfg):.2f}  avg return (last 100 eps) "
                  f"{sum(recent) / max(len(recent), 1):6.1f}  loss {sum(recent_l) / max(len(recent_l), 1):.4f}")
    return q, env


# ═══════════════════════ PHASE 3: INFERENCE — the greedy policy, no exploration ═══════════════════════
def act(q):
    """The deployed policy: argmax over Q_θ. The buffer, target net and ε schedule are training scaffolding."""
    return lambda s: q(torch.tensor(s)).argmax().item()


@torch.no_grad()
def show_values(q, env):
    """V(s) = max_a Q_θ(s, a) for every cell: with γ = 0.99 and −1 per move, V ≈ −(1 − 0.99^d) / 0.01."""
    for r in range(N):
        print(" ".join("  0.0" if (r, c) == GOAL else f"{q(torch.tensor(env.obs_of((r, c)))).max().item():5.1f}"
                       for c in range(N)))


if __name__ == "__main__":
    q, env = train()
    with torch.no_grad():
        evaluate_grid(act(q), env)
    print()
    show_values(q, env)
