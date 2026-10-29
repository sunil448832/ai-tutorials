"""PPO with GAE — the on-policy actor-critic family (09 §4.1).

PHASE 1  DATA       N parallel envs × T steps with the current actor; store log π_old and V(s); compute GAE advantages
PHASE 2  TRAINING   K epochs of minibatch steps on the clipped surrogate + value loss − entropy; then DISCARD the batch
PHASE 3  INFERENCE  deploy the actor alone; the critic is thrown away

Task: 16 copies of the 7×7 board stepped together as tensors.
"""
import random
from dataclasses import dataclass

import torch
import torch.nn as nn

from envs import GridEnv, VecGridEnv, evaluate_grid


# ─────────────────────────── models ───────────────────────────
def mlp(inp, out, hidden=64):
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.actor = mlp(obs_dim, n_actions)       # π_θ(a | s) as logits      — deployed
        self.critic = mlp(obs_dim, 1)              # V_ψ(s)                    — training only

    def dist(self, s):
        return torch.distributions.Categorical(logits=self.actor(s))

    def value(self, s):
        return self.critic(s).squeeze(-1)


@dataclass
class Config:
    n_envs: int = 16
    n_steps: int = 64              # steps per env per rollout → batch = 16 × 64 = 1,024
    iterations: int = 60
    epochs: int = 4                # K: passes over each batch
    minibatch: int = 256
    gamma: float = 0.99
    lam: float = 0.95              # GAE λ
    clip: float = 0.2
    lr: float = 3e-4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    log_every: int = 10
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — rollout with the current policy, then GAE ═══════════════════════
def collect_rollout(env, ac, s, cfg, finished_returns, running):
    """n_envs × n_steps transitions. Stores what training needs: s, a, log π_old(a|s), V(s), r, done."""
    S, A, LOGP, R, DONE, V = [], [], [], [], [], []
    for _ in range(cfg.n_steps):
        with torch.no_grad():
            d = ac.dist(s)
            a = d.sample()
            v = ac.value(s)
        s2, r, terminated, truncated, final_obs = env.step(a)
        with torch.no_grad():                                   # time-out: the future still had value, keep it
            r = r + cfg.gamma * ac.value(final_obs) * truncated.float()
        S.append(s); A.append(a); LOGP.append(d.log_prob(a)); V.append(v)
        R.append(r); DONE.append((terminated | truncated).float())
        running += -1.0                                         # bookkeeping of episode returns for the log
        for i in torch.nonzero(terminated | truncated).flatten().tolist():
            finished_returns.append(running[i].item()); running[i] = 0.0
        s = s2
    with torch.no_grad():
        next_v = ac.value(s)                                    # bootstrap value for the last step
    return (S, A, LOGP, R, DONE, V, next_v), s


def compute_gae(rollout, cfg):
    """Â_t = δ_t + γλ Â_{t+1},  δ_t = r_t + γ V(s_{t+1}) − V(s_t).  Returns (advantages, critic targets)."""
    S, A, LOGP, R, DONE, V, next_v = rollout
    adv, last = torch.zeros(cfg.n_steps, cfg.n_envs), torch.zeros(cfg.n_envs)
    for t in reversed(range(cfg.n_steps)):
        nonterminal = 1.0 - DONE[t]
        v_next = next_v if t == cfg.n_steps - 1 else V[t + 1]
        delta = R[t] + cfg.gamma * v_next * nonterminal - V[t]
        last = delta + cfg.gamma * cfg.lam * nonterminal * last
        adv[t] = last
    ret = adv + torch.stack(V)                                  # R_t = Â_t + V(s_t): what the critic regresses to
    obs_dim = S[0].shape[-1]
    return dict(s=torch.stack(S).reshape(-1, obs_dim), a=torch.stack(A).reshape(-1),
                logp_old=torch.stack(LOGP).reshape(-1), adv=adv.reshape(-1), ret=ret.reshape(-1))


# ═══════════════════════ PHASE 2: TRAINING — K epochs on the same batch ═══════════════════════
def update(ac, opt, b, cfg):
    for _ in range(cfg.epochs):
        for idx in torch.randperm(len(b["s"])).split(cfg.minibatch):
            d = ac.dist(b["s"][idx])
            ratio = torch.exp(d.log_prob(b["a"][idx]) - b["logp_old"][idx])        # ρ = π_θ / π_old
            adv = b["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)                           # normalise per minibatch
            pg_loss = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            v_loss = (ac.value(b["s"][idx]) - b["ret"][idx]).pow(2).mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * d.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
            opt.step()
    with torch.no_grad():
        clip_frac = ((ratio - 1).abs() > cfg.clip).float().mean().item()           # share of samples that hit the clip
    return v_loss.item(), clip_frac


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    env = VecGridEnv(cfg.n_envs)
    ac = ActorCritic(env.obs_dim, env.n_actions)
    opt = torch.optim.Adam(ac.parameters(), lr=cfg.lr, eps=1e-5)
    s, finished_returns, running = env.obs(), [], torch.zeros(cfg.n_envs)
    for it in range(1, cfg.iterations + 1):
        rollout, s = collect_rollout(env, ac, s, cfg, finished_returns, running)   # PHASE 1
        batch = compute_gae(rollout, cfg)
        v_loss, clip_frac = update(ac, opt, batch, cfg)                            # PHASE 2, then the batch is dropped
        if it % cfg.log_every == 0:
            recent = finished_returns[-200:]
            print(f"iter {it:3d}  avg return {sum(recent) / len(recent):6.1f}  "
                  f"value loss {v_loss:.3f}  clip frac {clip_frac:.2f}")
    return ac


# ═══════════════════════ PHASE 3: INFERENCE — actor only ═══════════════════════
def act(ac):
    return lambda s: ac.actor(torch.tensor(s)).argmax().item()


if __name__ == "__main__":
    ac = train()
    with torch.no_grad():
        evaluate_grid(act(ac), GridEnv())
