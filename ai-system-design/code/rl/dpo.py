"""DPO — the offline preference family (09 §4.3), on the same 'prompt → move tokens' task as GRPO.

PHASE 1  DATA       sample two completions per prompt from π_ref; a labeller picks the winner; precompute π_ref log-probs
PHASE 2  TRAINING   −log σ( β [ (log π_θ(y_w) − log π_ref(y_w)) − (log π_θ(y_l) − log π_ref(y_l)) ] ); no rollouts
PHASE 3  INFERENCE  deploy π_θ alone and decode

The 'SFT model' wanders: it prefers right/down only slightly, and the same in every cell. The labeller prefers the
completion that ends closer to the goal (shorter if both arrive). Iterative DPO repeats the whole thing with pairs
sampled from the improved model, as in Llama 3's post-training.
"""
import copy
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import GOAL, GridEnv, evaluate_grid, random_starts, rollout_paths, sequence_logprob


# ─────────────────────────── model ───────────────────────────
class PolicyLM(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 4))

    def forward(self, s):
        return self.net(s)


def make_sft_model():
    """A weak 'SFT' model: fixed logits → right 0.30, down 0.30, left 0.20, up 0.20 in every cell."""
    m = PolicyLM()                                             # hidden layers keep their random init,
    with torch.no_grad():                                      # so the network CAN depend on the state
        m.net[-1].weight.zero_()                               # …but the output ignores it, for now
        m.net[-1].bias.copy_(torch.log(torch.tensor([0.3, 0.3, 0.2, 0.2])))
    return m


@dataclass
class Config:
    n_pairs: int = 4_000
    max_tokens: int = 16
    beta: float = 1.0              # how strongly to stay near π_ref (0.1–0.3 collapsed here; see 09 §4.3.5)
    rounds: int = 3                # iterative DPO: new pairs from the improved model each round
    epochs: int = 3
    batch_size: int = 128
    lr: float = 1e-3
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — sample, label, precompute the reference ═══════════════════════
def preference_label(end_pos, length):
    """The 'labeller': lower is better — distance to the goal first, then length."""
    dist = (GOAL[0] - end_pos[:, 0]).abs() + (GOAL[1] - end_pos[:, 1]).abs()
    return dist.float() * 100 + length


def build_pairs(ref, cfg):
    """Two completions per prompt from π_ref → (chosen, rejected) with π_ref log-probs computed ONCE."""
    prompts = random_starts(cfg.n_pairs)
    a = rollout_paths(ref, prompts, cfg.max_tokens)
    b = rollout_paths(ref, prompts, cfg.max_tokens)
    score_a, score_b = preference_label(a[5], a[4]), preference_label(b[5], b[4])
    keep = score_a != score_b                                    # drop ties
    a_wins = (score_a < score_b)[keep]
    pick = lambda x, y: torch.where(a_wins.view(-1, *[1] * (x.dim() - 1)), x[keep], y[keep])
    chosen = tuple(pick(x, y) for x, y in zip(a[:3], b[:3]))     # (obs, actions, mask) of the winner
    rejected = tuple(pick(y, x) for x, y in zip(a[:3], b[:3]))
    with torch.no_grad():
        ref_c = sequence_logprob(ref, *chosen)[0]
        ref_r = sequence_logprob(ref, *rejected)[0]
    return chosen, rejected, ref_c, ref_r


# ═══════════════════════ PHASE 2: TRAINING — the DPO loss on fixed pairs ═══════════════════════
def update(policy, pairs, cfg):
    chosen, rejected, ref_c, ref_r = pairs
    n = len(ref_c)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    acc = []
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n).split(cfg.batch_size):
            lp_c = sequence_logprob(policy, *(x[idx] for x in chosen))[0]
            lp_r = sequence_logprob(policy, *(x[idx] for x in rejected))[0]
            margin = cfg.beta * ((lp_c - ref_c[idx]) - (lp_r - ref_r[idx]))   # implicit reward difference
            loss = -F.logsigmoid(margin).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            acc.append((margin > 0).float().mean().item())
    return n, sum(acc) / len(acc)


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    sft = make_sft_model().requires_grad_(False)
    policy = copy.deepcopy(sft).requires_grad_(True)            # start from the SFT model
    for k in range(1, cfg.rounds + 1):
        ref = copy.deepcopy(policy).requires_grad_(False)        # this round's reference = last round's model
        pairs = build_pairs(ref, cfg)                            # PHASE 1 (offline, before any training)
        n, acc = update(policy, pairs, cfg)                      # PHASE 2
        rate, extra = sample_stats(policy)
        print(f"round {k}: {n} pairs  preference accuracy {acc:.2f}  →  "
              f"sampled: reaches goal {rate:.0%}, extra moves {extra:.1f}")
    return policy, sft


# ═══════════════════════ PHASE 3: INFERENCE ═══════════════════════
@torch.no_grad()
def sample_stats(model, n=2_000, max_tokens=16):
    """Decode by sampling from n random prompts: how often the goal is reached, and how many wasted moves."""
    starts = random_starts(n)
    _, _, _, reached, length, _ = rollout_paths(model, starts, max_tokens)
    shortest = torch.tensor([(6 - r) + (6 - c) for r, c in starts], dtype=torch.float)
    return reached.float().mean().item(), (length[reached] - shortest[reached]).mean().item()


def act(policy):
    return lambda s: policy(torch.tensor(s)).argmax().item()


if __name__ == "__main__":
    policy, sft = train()
    rate, extra = sample_stats(sft)
    print(f"\nfor comparison, the SFT model: reaches goal {rate:.0%}, extra moves {extra:.1f}")
    print("\nGreedy policy after iterative DPO:")
    evaluate_grid(act(policy), GridEnv())
