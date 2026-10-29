"""IQL — the offline RL family (09 §4.5), compared with behaviour cloning on the same log.

PHASE 1  DATA       a FIXED log of (s, a, r, s', done) from past behaviour, built once; no environment access afterwards
PHASE 2  TRAINING   V ← upper expectile of Q over the data's actions;  Q ← TD toward r + γV(s');
                    π ← advantage-weighted regression on the data's own actions
PHASE 3  INFERENCE  deploy π — after off-policy evaluation and a safety gate, because it has never acted

The log comes from a mostly-BAD behaviour policy (it drifts up and left, away from the goal), plus a few expert
episodes. BC copies the most common action in each cell; IQL uses the rewards in the log to pick the BEST action in it.
"""
import copy
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import GridEnv, evaluate_grid, expert_action


def mlp(inp, out, hidden=64):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


@dataclass
class Config:
    steps: int = 20_000
    batch_size: int = 256
    gamma: float = 0.99
    expectile: float = 0.8         # τ: how close V gets to the BEST in-data action (0.5 = average)
    beta: float = 3.0              # inverse temperature of advantage weighting
    tau: float = 0.005             # target-Q Polyak rate
    lr: float = 3e-4
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — the fixed log, collected once ═══════════════════════
def collect_log(n_episodes=400, expert_fraction=0.1, seed=0):
    """Past behaviour: 90% of episodes from a drifting policy (40% up, 40% left, 10% right, 10% down), 10% expert."""
    random.seed(seed)
    env, data = GridEnv(), []
    for _ in range(n_episodes):
        expert = random.random() < expert_fraction
        s, done = env.reset(), False
        while not done:
            a = expert_action(env.pos) if expert else random.choices([0, 1, 2, 3], [0.1, 0.1, 0.4, 0.4])[0]
            s2, r, terminated, truncated = env.step(a)
            data.append((s, a, r, s2, float(terminated)))
            s, done = s2, terminated or truncated
    s, a, r, s2, d = map(list, zip(*data))
    return (torch.tensor(s), torch.tensor(a), torch.tensor(r), torch.tensor(s2), torch.tensor(d))


# ═══════════════════════ PHASE 2: TRAINING — three losses, never an unseen action ═══════════════════════
def train_iql(data, cfg=Config()):
    torch.manual_seed(cfg.seed)
    S, A, R, S2, D = data
    q1, q2, v, pi = mlp(2, 4), mlp(2, 4), mlp(2, 1), mlp(2, 4)
    q1_t, q2_t = copy.deepcopy(q1), copy.deepcopy(q2)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=cfg.lr)
    opt_v, opt_pi = torch.optim.Adam(v.parameters(), lr=cfg.lr), torch.optim.Adam(pi.parameters(), lr=cfg.lr)

    for step in range(1, cfg.steps + 1):
        ix = torch.randint(0, len(S), (cfg.batch_size,))
        s, a, r, s2, d = S[ix], A[ix], R[ix], S2[ix], D[ix]

        # V: an upper expectile of Q over the actions IN THE DATA
        with torch.no_grad():
            q_t = torch.min(q1_t(s), q2_t(s)).gather(1, a.unsqueeze(1)).squeeze(1)
        diff = q_t - v(s).squeeze(1)
        weight = torch.where(diff > 0, cfg.expectile, 1 - cfg.expectile)
        v_loss = (weight * diff.pow(2)).mean()
        opt_v.zero_grad(); v_loss.backward(); opt_v.step()

        # Q: one-step TD toward r + γ V(s')
        with torch.no_grad():
            y = r + cfg.gamma * (1 - d) * v(s2).squeeze(1)
        q_loss = sum(F.mse_loss(q(s).gather(1, a.unsqueeze(1)).squeeze(1), y) for q in (q1, q2))
        opt_q.zero_grad(); q_loss.backward(); opt_q.step()

        # π: advantage-weighted regression on the data's own actions
        with torch.no_grad():
            adv = q_t - v(s).squeeze(1)
            w = torch.exp(cfg.beta * adv).clamp(max=100.0)
        pi_loss = -(w * torch.log_softmax(pi(s), -1).gather(1, a.unsqueeze(1)).squeeze(1)).mean()
        opt_pi.zero_grad(); pi_loss.backward(); opt_pi.step()

        with torch.no_grad():                                          # Polyak target update
            for net, tgt in ((q1, q1_t), (q2, q2_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.mul_(1 - cfg.tau).add_(cfg.tau * p)
    return pi


def train_bc(data, steps=5_000, lr=1e-3, seed=0):
    """Behaviour cloning: plain supervised learning on (s, a) from the same log. The baseline IQL must beat."""
    torch.manual_seed(seed)
    S, A = data[0], data[1]
    pi = mlp(2, 4)
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    for _ in range(steps):
        ix = torch.randint(0, len(S), (256,))
        loss = F.cross_entropy(pi(S[ix]), A[ix])
        opt.zero_grad(); loss.backward(); opt.step()
    return pi


# ═══════════════════════ PHASE 3: INFERENCE ═══════════════════════
def act(pi):
    return lambda s: pi(torch.tensor(s)).argmax().item()


if __name__ == "__main__":
    data = collect_log()
    acts = data[1].bincount(minlength=4).tolist()
    print(f"log: {len(data[0])} transitions;  action counts → {acts[0]}  ↓ {acts[1]}  ← {acts[2]}  ↑ {acts[3]};  "
          f"transitions that reach the goal: {int(data[4].sum())}")
    bc = train_bc(data)
    with torch.no_grad():
        print("\nBehaviour cloning (copies the log):")
        evaluate_grid(act(bc))
    pi = train_iql(data)
    with torch.no_grad():
        print("\nIQL (offline RL on the same log):")
        evaluate_grid(act(pi))
