"""GRPO + RLVR (DeepSeek) — the critic-free group-baseline family (09 §4.2).

PHASE 1  DATA       for each of B prompts generate G completions with π_θ; score each with a VERIFIER (a program);
                    advantage of completion i = (r_i − group mean) / group std, copied to all its tokens
PHASE 2  TRAINING   μ steps on PPO's clipped surrogate (per token) − β · KL(π_θ ‖ π_ref); no critic anywhere
PHASE 3  INFERENCE  deploy π_θ alone and decode; the verifier is not needed

The board is posed like an LLM task:
  prompt      = a start cell
  completion  = a sequence of move tokens (at most 16), generated one token at a time
  verifier    = reward 1 if the moves reach (6,6) within (shortest distance + 2) moves, else 0
"""
import copy
import random
from dataclasses import dataclass

import torch
import torch.nn as nn

from envs import GridEnv, evaluate_grid, random_starts, rollout_paths


# ─────────────────────────── model ───────────────────────────
class PolicyLM(nn.Module):
    """The 'language model': state → logits over 4 move tokens."""
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 4))

    def forward(self, s):
        return self.net(s)


@dataclass
class Config:
    iterations: int = 150
    prompts_per_step: int = 32     # B
    group_size: int = 8            # G completions per prompt
    max_tokens: int = 16
    inner_steps: int = 2           # μ: gradient steps per batch (π_old ≠ π_θ after the first one)
    clip: float = 0.2
    beta: float = 0.01             # KL weight toward π_ref (0 is common for verifiable rewards)
    lr: float = 1e-3
    ref_reset_every: int = 50      # R1 resets π_ref periodically so the leash moves with the model
    log_every: int = 15
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — generate groups, verify, group-relative advantage ═══════════════════════
def verifier(starts, reached, length, slack=2):
    """RLVR reward: a program, not a model. 1.0 if the completion reaches the goal within budget."""
    shortest = torch.tensor([(6 - r) + (6 - c) for r, c in starts], dtype=torch.float)
    return (reached & (length <= shortest + slack)).float()


def token_logprobs(model, obs, acts):
    return torch.log_softmax(model(obs), -1).gather(-1, acts.unsqueeze(-1)).squeeze(-1)


def generate_groups(policy, ref, cfg):
    """B prompts × G completions, scored by the verifier. Returns everything training needs, plus log stats."""
    prompts = random_starts(cfg.prompts_per_step)
    starts = [p for p in prompts for _ in range(cfg.group_size)]                   # repeat each prompt G times
    obs, acts, mask, reached, length, _ = rollout_paths(policy, starts, cfg.max_tokens)   # no gradients, like vLLM
    rewards = verifier(starts, reached, length).view(cfg.prompts_per_step, cfg.group_size)   # [B, G]

    mean, std = rewards.mean(1, keepdim=True), rewards.std(1, keepdim=True, unbiased=False)
    adv = ((rewards - mean) / (std + 1e-4)).view(-1)                               # one advantage per completion
    keep = (std > 0).expand_as(rewards).reshape(-1)                                 # drop all-same groups (no signal)
    with torch.no_grad():
        logp_old = token_logprobs(policy, obs, acts)                               # π_old: the generator's log-probs
        logp_ref = token_logprobs(ref, obs, acts)                                  # π_ref: the KL anchor
    stats = dict(pass_rate=rewards.mean().item(), zero_var=(std == 0).float().mean().item(),
                 solved_len=length[reached].mean().item() if reached.any() else 0.0)
    return dict(obs=obs[keep], acts=acts[keep], mask=mask[keep], adv=adv[keep].unsqueeze(1),
                logp_old=logp_old[keep], logp_ref=logp_ref[keep]), stats


# ═══════════════════════ PHASE 2: TRAINING — clipped surrogate + KL, token-level average ═══════════════════════
def update(policy, opt, d, cfg):
    if len(d["obs"]) == 0:
        return
    for _ in range(cfg.inner_steps):
        logp = token_logprobs(policy, d["obs"], d["acts"])
        ratio = torch.exp(logp - d["logp_old"])                                    # ρ_t = π_θ / π_old per token
        surrogate = torch.min(ratio * d["adv"], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * d["adv"])
        diff = d["logp_ref"] - logp
        kl = torch.exp(diff) - diff - 1                                            # k3 estimator of KL(π_θ ‖ π_ref), ≥ 0
        m = d["mask"]
        loss = -((surrogate - cfg.beta * kl) * m).sum() / m.sum()                  # average over all real tokens (DAPO)
        opt.zero_grad()
        loss.backward()
        opt.step()


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    policy = PolicyLM()
    ref = copy.deepcopy(policy).requires_grad_(False)                              # π_ref: frozen
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    for it in range(1, cfg.iterations + 1):
        data, st = generate_groups(policy, ref, cfg)                               # PHASE 1
        update(policy, opt, data, cfg)                                             # PHASE 2
        if it % cfg.ref_reset_every == 0:
            ref.load_state_dict(policy.state_dict())
        if it % cfg.log_every == 0 or it == 1:
            print(f"iter {it:3d}  pass rate {st['pass_rate']:.2f}  zero-variance groups {st['zero_var']:.2f}  "
                  f"mean length (solved) {st['solved_len']:4.1f}")
    return policy


# ═══════════════════════ PHASE 3: INFERENCE — decode with π_θ ═══════════════════════
def act(policy):
    return lambda s: policy(torch.tensor(s)).argmax().item()     # greedy decoding, one token at a time


if __name__ == "__main__":
    policy = train()
    with torch.no_grad():
        evaluate_grid(act(policy), GridEnv())
