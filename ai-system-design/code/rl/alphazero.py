"""AlphaZero — the model-based / planning family (09 §4.6), on tic-tac-toe.

PHASE 1  DATA       self-play: at every move run MCTS guided by f_θ; store (board, π_MCTS); label with the result z
PHASE 2  TRAINING   f_θ learns to imitate the search (p → π_MCTS) and predict the outcome (v → z)
PHASE 3  INFERENCE  MCTS with the trained f_θ, play the most-visited move (search is used at play time too)

The model is GIVEN: the rules. MCTS is a fixed procedure, not trained. Only f_θ(board) → (p, v) learns.
"""
import functools
import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from envs import TicTacToe as T


# ─────────────────────────── model ───────────────────────────
class Net(nn.Module):
    """f_θ(canonical board) → (logits over 9 squares, value in [−1, 1] for the player to move)."""
    def __init__(self, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(9, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.policy_head, self.value_head = nn.Linear(hidden, 9), nn.Linear(hidden, 1)

    def forward(self, b):
        h = self.body(b)
        return self.policy_head(h), torch.tanh(self.value_head(h)).squeeze(-1)


# ─────────────────────────── search (used in phase 1 and phase 3) ───────────────────────────
class Node:
    def __init__(self, prior):
        self.prior, self.visits, self.value_sum, self.children = prior, 0, 0.0, {}

    def q(self):                      # mean value, from the view of the player who MOVED INTO this node
        return self.value_sum / self.visits if self.visits else 0.0


def evaluate_leaf(net, board):
    """One network call: masked priors over legal moves, and the value for the player to move."""
    with torch.no_grad():
        logits, v = net(torch.tensor(board, dtype=torch.float))
    legal = T.legal(board)
    p = torch.softmax(logits[legal], 0).tolist()
    return dict(zip(legal, p)), v.item()


def mcts(net, board, sims, c_puct=1.5, noise=False, alpha=0.6, eps=0.25):
    """Run `sims` simulations from `board`; return visit counts per move."""
    root = Node(1.0)
    priors, _ = evaluate_leaf(net, board)
    if noise:                                                    # Dirichlet noise at the root → exploration
        d = torch.distributions.Dirichlet(torch.full((len(priors),), alpha)).sample().tolist()
        priors = {m: (1 - eps) * p + eps * n for (m, p), n in zip(priors.items(), d)}
    root.children = {m: Node(p) for m, p in priors.items()}

    for _ in range(sims):
        node, b, path, value = root, board, [root], None
        # 1. SELECT — walk down by PUCT until an unexpanded node or the end of the game
        while node.children:
            total = math.sqrt(node.visits)
            move, node = max(node.children.items(),
                             key=lambda kv: kv[1].q() + c_puct * kv[1].prior * total / (1 + kv[1].visits))
            b, done, mover_value = T.play(b, move)
            path.append(node)
            if done:
                value = -mover_value                             # value for the player to move NOW
                break
        # 2. EXPAND + EVALUATE — ask the network (no random rollouts)
        if value is None:
            priors, value = evaluate_leaf(net, b)
            node.children = {m: Node(p) for m, p in priors.items()}
        # 3. BACK UP — flip the sign at every level (players alternate)
        for n in reversed(path):
            n.value_sum += -value                                # stored from the mover's view
            n.visits += 1
            value = -value
    return {m: child.visits for m, child in root.children.items()}


@dataclass
class Config:
    iterations: int = 40
    games_per_iter: int = 30
    sims: int = 50                 # MCTS simulations per move
    temp_moves: int = 3            # sample from visit counts for the first moves, then play the most visited
    buffer_size: int = 5_000       # positions
    train_steps: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4     # the c‖θ‖² term
    seed: int = 0


# ═══════════════════════ PHASE 1: DATA — self-play with search ═══════════════════════
def self_play_game(net, cfg):
    """One game against itself. Returns training examples (board, π_MCTS, z)."""
    board, history, move_no = T.initial(), [], 0
    while True:
        counts = mcts(net, board, cfg.sims, noise=True)
        total = sum(counts.values())
        pi = [counts.get(i, 0) / total for i in range(9)]           # the search's improved policy
        history.append((board, pi))
        moves, weights = zip(*counts.items())
        move = random.choices(moves, weights)[0] if move_no < cfg.temp_moves else max(counts, key=counts.get)
        board, done, mover_value = T.play(board, move)
        move_no += 1
        if done:
            out, z = [], mover_value                                 # z for each position, from its mover's view
            for b, p in reversed(history):
                out.append((b, p, z))
                z = -z
            return out


# ═══════════════════════ PHASE 2: TRAINING — imitate the search, predict the result ═══════════════════════
def update(net, opt, buffer, cfg):
    for _ in range(cfg.train_steps):
        batch = random.sample(buffer, min(cfg.batch_size, len(buffer)))
        b = torch.tensor([x[0] for x in batch], dtype=torch.float)
        pi = torch.tensor([x[1] for x in batch])
        z = torch.tensor([x[2] for x in batch])
        logits, v = net(b)
        loss = F.mse_loss(v, z) - (pi * torch.log_softmax(logits, -1)).sum(-1).mean()   # (z−v)² − π·log p
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def train(cfg=Config()):
    random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buffer = []
    for it in range(1, cfg.iterations + 1):
        net.eval()
        for _ in range(cfg.games_per_iter):                          # PHASE 1
            buffer += self_play_game(net, cfg)
        buffer = buffer[-cfg.buffer_size:]
        net.train()
        loss = update(net, opt, buffer, cfg)                         # PHASE 2
        if it % 5 == 0:
            print(f"iter {it:2d}  positions in buffer {len(buffer):5d}  loss {loss:.3f}")
    net.eval()
    return net


# ═══════════════════════ PHASE 3: INFERENCE — search with the trained network ═══════════════════════
def az_move(net, sims=50):
    return lambda b: max((c := mcts(net, b, sims)), key=c.get)


@functools.lru_cache(maxsize=None)
def perfect_value(board):
    """Minimax value for the player to move (+1 win, 0 draw, −1 loss) — the ground truth for evaluation."""
    best = -2.0
    for m in T.legal(list(board)):
        b, done, mover_value = T.play(list(board), m)
        best = max(best, mover_value if done else -perfect_value(tuple(b)))
    return best


def perfect_move(board):
    def score(m):
        b, done, mv = T.play(board, m)
        return mv if done else -perfect_value(tuple(b))
    return max(T.legal(board), key=score)


def play_match(agent_x, agent_o, games):
    """Returns (X wins, draws, O wins)."""
    xw = d = ow = 0
    for _ in range(games):
        board, turn = T.initial(), 0
        while True:
            move = (agent_x if turn == 0 else agent_o)(board)
            board, done, mover_value = T.play(board, move)
            if done:
                if mover_value == 0: d += 1
                elif turn == 0: xw += 1
                else: ow += 1
                break
            turn ^= 1
    return xw, d, ow


if __name__ == "__main__":
    net = train()
    az = az_move(net)
    rnd = lambda b: random.choice(T.legal(b))
    print("AlphaZero (X) vs random  (O), 100 games:  X wins / draws / O wins =", play_match(az, rnd, 100))
    print("random  (X) vs AlphaZero (O), 100 games:  X wins / draws / O wins =", play_match(rnd, az, 100))
    print("AlphaZero vs perfect play, both sides:", play_match(az, perfect_move, 1), play_match(perfect_move, az, 1))
    with torch.no_grad():
        _, v = net(torch.tensor(T.initial(), dtype=torch.float))
    print(f"network's value of the empty board: {v.item():+.2f}   (true value 0: perfect play is a draw)")
