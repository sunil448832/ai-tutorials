# RL from scratch — the base algorithm, then one program per family

Runnable companions to [`09-reinforcement-learning.md`](../../09-reinforcement-learning.md). Every program trains on CPU in about a minute or less and prints what it learned. Each file is laid out in the same three phases, marked in the source: **PHASE 1: DATA** (where experience comes from), **PHASE 2: TRAINING** (the loss and the update), **PHASE 3: INFERENCE** (what is deployed and how it acts).

```bash
python q_learning.py       # the base algorithm: pure Python, no dependencies, < 1 s
pip install torch          # the only dependency for the rest (the CPU build is enough)
python dqn.py              # or any file below
```

| File | Family | Algorithm | Task | Doc |
|---|---|---|---|---|
| `q_learning.py` | **The base algorithm** | Tabular Q-learning, ε-greedy, traced update by update | 7×7 board | Module 2, §2.4 |
| `dqn.py` | Value-based | DQN (Double DQN, target net, replay): the base with a network | 7×7 board | §2.6 |
| `ppo.py` | Policy gradient with a critic | PPO + GAE, 16 parallel boards | 7×7 board | §4.1 |
| `grpo.py` | Critic-free policy gradient (LLM) | GRPO + RLVR (DeepSeek) | board as prompt → move tokens, verifier reward | §4.2 |
| `dpo.py` | Offline preference | Iterative DPO | board as prompt → move tokens, preference pairs | §4.3 |
| `sac.py` | Off-policy actor-critic | SAC with auto-tuned temperature | continuous board | §4.4 |
| `iql.py` | Offline RL | IQL, compared with behaviour cloning | fixed log of mostly bad play | §4.5 |
| `alphazero.py` | Model-based / planning | AlphaZero (MCTS + policy/value net, self-play) | tic-tac-toe | §4.6 |

`envs.py` holds the shared environments and the evaluation helper. All outputs printed in the doc are from seed 0 and were re-run in October 2026.
