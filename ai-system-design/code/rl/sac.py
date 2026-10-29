"""SAC — the off-policy actor-critic family, continuous actions (09 §4.4).

PHASE 1  DATA       random actions to fill the buffer, then a ~ π_θ(·|s); store (s, a, r, s', done)
PHASE 2  TRAINING   one update per env step: twin critics → soft Bellman target; actor → maximise Q − α log π;
                    α → hold entropy at a target; target critics → Polyak average
PHASE 3  INFERENCE  deploy the actor alone, deterministic: a = tanh(mean)

Task: the continuous board, position (x, y) ∈ [0,6]², action (dx, dy) ∈ [−1,1]², reach within 0.5 of (6,6).
Best play is a diagonal step (+1, +1) every move: 6 steps from (0,0).
"""
import copy
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import PointEnv


# ─────────────────────────── models ───────────────────────────
def mlp(inp, out, hidden=128):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class Actor(nn.Module):
    """Gaussian policy squashed by tanh into [−1, 1]."""
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)

    def forward(self, s, deterministic=False):
        mu, log_std = self.net(s).chunk(2, -1)
        log_std = log_std.clamp(-5, 2)
        if deterministic:
            return torch.tanh(mu), None
        u = mu + log_std.exp() * torch.randn_like(mu)                  # reparameterisation trick
        a = torch.tanh(u)
        logp = torch.distributions.Normal(mu, log_std.exp()).log_prob(u).sum(-1)
        logp = logp - torch.log(1 - a.pow(2) + 1e-6).sum(-1)           # correct the density for the tanh squash
        return a, logp


class Critic(nn.Module):
    """Q(s, a): state and action in, one number out."""
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, 1)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], -1)).squeeze(-1)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim):
        self.s, self.s2 = torch.zeros(capacity, obs_dim), torch.zeros(capacity, obs_dim)
        self.a = torch.zeros(capacity, act_dim)
        self.r, self.done = torch.zeros(capacity), torch.zeros(capacity)
        self.capacity, self.idx, self.size = capacity, 0, 0

    def add(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = torch.tensor(s), a, r, torch.tensor(s2), float(done)
        self.idx, self.size = (i + 1) % self.capacity, min(self.size + 1, self.capacity)

    def sample(self, n):
        ix = torch.randint(0, self.size, (n,))
        return self.s[ix], self.a[ix], self.r[ix], self.s2[ix], self.done[ix]


@dataclass
class Config:
    total_steps: int = 15_000
    random_steps: int = 1_000      # uniform random actions first, to fill the buffer
    buffer_size: int = 100_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005             # Polyak averaging rate for the target critics
    lr: float = 3e-4
    log_every: int = 3_000
    seed: int = 0


class SAC:
    """All trainable pieces in one place: actor, twin critics, their targets, and the temperature α."""
    def __init__(self, env, cfg):
        self.actor = Actor(env.obs_dim, env.act_dim)
        self.q1, self.q2 = Critic(env.obs_dim, env.act_dim), Critic(env.obs_dim, env.act_dim)
        self.q1_t, self.q2_t = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.log_alpha = torch.zeros(1, requires_grad=True)             # temperature α, learned
        self.target_entropy = -float(env.act_dim)                       # standard heuristic: −|A|
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)


# ═══════════════════════ PHASE 1: DATA — off-policy interaction into the buffer ═══════════════════════
def collect_step(env, agent, buf, s, step, cfg):
    if step <= cfg.random_steps:
        a = torch.empty(env.act_dim).uniform_(-1, 1)
    else:
        with torch.no_grad():
            a, _ = agent.actor(torch.tensor(s))                          # stochastic: exploration is built in
    s2, r, terminated, truncated = env.step(a.tolist())
    buf.add(s, a, r, s2, terminated)                                     # done = terminated only
    if terminated or truncated:
        return env.reset(), True
    return s2, False


# ═══════════════════════ PHASE 2: TRAINING — critics, actor, temperature, targets ═══════════════════════
def update(agent, buf, cfg):
    s, a, r, s2, done = buf.sample(cfg.batch_size)
    alpha = agent.log_alpha.exp().detach()

    with torch.no_grad():                                                # soft Bellman target
        a2, logp2 = agent.actor(s2)
        q_next = torch.min(agent.q1_t(s2, a2), agent.q2_t(s2, a2)) - alpha * logp2
        y = r + cfg.gamma * (1 - done) * q_next
    q_loss = F.mse_loss(agent.q1(s, a), y) + F.mse_loss(agent.q2(s, a), y)
    agent.opt_q.zero_grad(); q_loss.backward(); agent.opt_q.step()

    a_new, logp = agent.actor(s)                                         # actor: maximise Q − α log π
    actor_loss = (alpha * logp - torch.min(agent.q1(s, a_new), agent.q2(s, a_new))).mean()
    agent.opt_actor.zero_grad(); actor_loss.backward(); agent.opt_actor.step()

    alpha_loss = -(agent.log_alpha * (logp.detach() + agent.target_entropy)).mean()   # α: move entropy to target
    agent.opt_alpha.zero_grad(); alpha_loss.backward(); agent.opt_alpha.step()

    with torch.no_grad():                                                # slow target update
        for net, tgt in ((agent.q1, agent.q1_t), (agent.q2, agent.q2_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.mul_(1 - cfg.tau).add_(cfg.tau * p)


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    env = PointEnv()
    agent = SAC(env, cfg)
    buf = ReplayBuffer(cfg.buffer_size, env.obs_dim, env.act_dim)
    s, ep_len, lengths = env.reset(), 0, []
    for step in range(1, cfg.total_steps + 1):
        s, ep_done = collect_step(env, agent, buf, s, step, cfg)       # PHASE 1
        ep_len += 1
        if ep_done:
            lengths.append(ep_len); ep_len = 0
        if step > cfg.random_steps:
            update(agent, buf, cfg)                                      # PHASE 2: one update per env step
        if step % cfg.log_every == 0:
            recent = lengths[-50:]
            print(f"step {step:5d}  avg episode length {sum(recent) / max(len(recent), 1):5.1f}  "
                  f"α {agent.log_alpha.exp().item():.3f}")
    return agent.actor, env


# ═══════════════════════ PHASE 3: INFERENCE — deterministic actor ═══════════════════════
@torch.no_grad()
def evaluate(actor, env):
    """tanh(mean) from a 7×7 grid of start points; compare with the optimum max(6−x, 6−y)."""
    worse, total_extra = 0, 0
    for x in range(7):
        for y in range(7):
            if (x, y) == (6, 6):
                continue
            s, n, done, term = env.reset(start=(float(x), float(y))), 0, False, False
            while not done:
                a, _ = actor(torch.tensor(s), deterministic=True)
                s, _, term, trunc = env.step(a.tolist())
                n, done = n + 1, term or trunc
            optimum = max(6 - x, 6 - y)
            total_extra += n - optimum
            worse += (not term) or n > optimum
    a, _ = actor(torch.tensor(env.reset(start=(0.0, 0.0))), deterministic=True)
    print(f"action at (0,0): ({a[0]:+.2f}, {a[1]:+.2f})   ← ideal (+1, +1)")
    print(f"48 starts: {48 - worse} optimal, {worse} not;  total extra steps vs optimum: {total_extra}")


if __name__ == "__main__":
    actor, env = train()
    evaluate(actor, env)
