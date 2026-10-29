---
title: "09 — Reinforcement Learning: Components, One Base Algorithm, the Families, and the Ones That Matter for LLMs and Robotics"
subtitle: "Six modules: what RL is made of (with one analogy and one worked board); tabular Q-learning as the base algorithm, then the same with a network; the seven families; five of them in full with runnable code (PPO, GRPO + RLVR, DPO, SAC, IQL); which family when; which of π, V and Q to learn. Then a playbook for applying and modifying them, the landmark training runs, and a study plan"
purpose: "The RL deep-dive. 04 §4–§7 covers the LLM post-training losses (RM, PPO, DPO, GRPO) at code level; this file covers the whole field and links to 04 instead of repeating it"
companions:
  - "04-training-methods.md — the LLM post-training losses as code (§4 reward models, §5 PPO, §6 DPO, §7 GRPO/RLVR, §8.6 one-GPU recipe)"
  - "06-agent-architecture.md — the agent harness that agentic RL (§14.12 here) trains a model to drive"
  - "code/rl/ — the runnable programs: q_learning.py (Module 2), dqn.py (§2.6), ppo.py, grpo.py, dpo.py, sac.py, iql.py (Module 4), alphazero.py (§4.6)"
---

# How to Use This File

**Goal.** Understand RL well enough to (a) read any RL paper and place it in a family, (b) explain how the landmark systems were trained, and (c) design, run and *modify* RL for a new problem of your own: LLM fine-tuning, agents, robot control, recommendation, optimisation.

**The file is six modules, read in order, then three reference parts.**

| Module | Question it answers | Sections |
|---|---|---|
| **1. What RL is, and what it is made of** | What is RL? What exactly are a policy, V, Q, advantage, return, critic, baseline, KL, …? Each defined once with a formula and one analogy, then computed by hand on a 7×7 board | §1.1–§1.9 |
| **2. The base algorithm** | Tabular Q-learning in under 100 lines of plain Python, traced update by update; then the identical loop with a network (DQN). Every later algorithm is this loop with one or two pieces swapped | §2.1–§2.7 |
| **3. The families** | The axes that split the field, the seven families, the same driver analogy for each, one loss per family | §3.1–§3.5 |
| **4. The families that matter for LLMs and robotics, in full** | PPO, GRPO + RLVR, DPO (LLMs); SAC, IQL (robotics). Each: idea → algorithm in three phases → hyperparameters → runnable code → real output → what matters → scaling up → doubts answered. AlphaZero briefly | §4.1–§4.6 |
| **5. The families compared** | What differs, measured on the same board; should you use RL at all; which family for which situation | §5.1–§5.4 |
| **6. Which of π, V and Q to learn** | The four questions that decide it, the analogy, and a per-algorithm lookup | §6.1–§6.5 |
| **Part B — Applying and modifying RL** | Formulation, reward design and hacking, the 2026 LLM recipe, empirical findings, debugging, worked designs, the four places to change an algorithm | §7–§13 |
| **Part C — How the famous systems were trained** | DQN/Atari, AlphaGo→MuZero, OpenAI Five, AlphaStar, robotics, GT Sophy, tokamak, AlphaDev, YouTube, AlphaChip, InstructGPT, DeepSeek-R1, agentic RL; cross-cutting lessons | §14–§15 |
| **Part D — Learning path** | A 12-week plan, videos and courses, papers | §16–§18 |

**Five facts to carry through the file.**

1. **RL is supervised learning where you generate your own labels by acting, and the labels are delayed and noisy.** Every algorithm answers three problems: *exploration* (which data do I collect?), *credit assignment* (which action caused the reward?), *stability* (the data changes whenever the policy does). (§1.9)
2. **Every algorithm is the same three-phase loop:** data (where experience comes from) → training (what loss, on what batch) → inference (what ships and how it acts). Learn the loop once on tabular Q-learning (§2) and every family is a substitution in it (§2.7).
3. **There are seven families, and one famous algorithm per family is enough to understand all of them.** Every "new" algorithm is a patch to one of these (§3.2, §13).
4. **Reward design is the job; the algorithm is a detail.** OpenAI Five hand-weighted 20+ reward terms; GT Sophy redesigned its reward a week before the race; most LLM RL papers since 2025 are about where the reward comes from and how it gets hacked. (§8)
5. **Scale is environment throughput.** AlphaZero used 5,000 TPUs for self-play and 16 for training; a robot learned to walk in 4 minutes because 4,096 simulations ran on one GPU; LLM RL time is dominated by generating rollouts. (Part C, §9)

**Reading orders.** *New to RL:* §1 → §2 → §3 → §4.1 (PPO) → §5 → §6, then Silver's lectures 1–7 (§17). *Want LLM RL:* §1.6–§1.8 → §3.4 → §4.2 (GRPO) → §4.3 (DPO) → §14.10–§14.12 → §9, with `04` §5–§7 open. *Want robotics RL:* §2.6 → §4.1 → §4.4 (SAC) → §4.5 (IQL) → §14.5 → the robot design in §12. *Have a problem to solve:* §5.3 → §7 → §5.4 → §13 → the matching design in §12.

**On numbers.** Figures in Part C were checked against the primary papers or official lab blogs in October 2026. A few that could not be verified are marked *(unverified)*. Every program output printed in Modules 2 and 4 is real, from seed 0.

---

# Module 1 — What RL Is, and What It Is Made Of

# 1. Definitions, Formulas, and One Analogy

## 1.1 What reinforcement learning is

**Definition.** Reinforcement learning is learning to act by trial and error. An **agent** repeatedly observes the **state** of an **environment**, chooses an **action**, and receives a number called the **reward**. It adjusts its behaviour so that the *total future* reward is as large as possible. Nobody tells it the right action; it finds out by trying actions and seeing what follows.

Three things separate it from supervised learning, and every RL algorithm is a response to them:

| Supervised learning | Reinforcement learning |
|---|---|
| A fixed dataset with correct labels | The agent **generates its own data by acting**; the data changes as the agent changes |
| The label says *what the right answer was* | The reward only says *how good what you did was* (evaluative, not instructive) |
| Feedback is immediate, per example | Feedback is **delayed**: a reward at step 20 may be due to a decision at step 3 |

**The analogy used throughout this file: a new driver learning the way to the office across a city.** Every RL object maps onto it, and the same analogy is reused for every family (§3.2) and for the π/V/Q decision (§6), so learn it once:

| Driving | RL object | Symbol |
|---|---|---|
| An intersection | state | `s` |
| A turn taken there | action | `a` |
| Minutes spent on the next street segment (the fewer the better) | reward (= −minutes) | `r` |
| Arriving at the office | the terminal state; the episode ends | `done` |
| The driver's habits: at each intersection, how they tend to turn | policy | `π(a│s)` |
| Minutes still to go from this intersection, driving as they usually do | state value (= −V) | `V(s)` |
| Minutes still to go if they take *this* turn here, then drive as usual | action value (= −Q) | `Q(s,a)` |
| How much better this turn is than their usual choice here | advantage | `A(s,a)` |
| A navigator who estimates minutes-to-go at every spot | critic | `V_ψ` |
| A diary of every past drive, including wrong turns from months ago | replay buffer | `D` |
| A stopwatch that says whether a trip was on time | verifier | |
| The old habits, kept for comparison so new habits do not drift too far | reference policy | `π_ref` |
| A map of the city | model of the environment | `P(s'│s,a)` |

## 1.2 The loop and the MDP

```
            ┌──────────────── action a_t ────────────────┐
            │                                             ▼
     ┌─────────────┐                             ┌──────────────┐
     │   AGENT     │                             │ ENVIRONMENT  │
     │  π_θ(a | s) │ ◄── state s_{t+1}, reward ──│  P(s'|s,a)   │
     └─────────────┘         r_{t+1}             │  R(s,a)      │
                                                 └──────────────┘
```

The agent observes a state, picks an action, and the environment returns a reward and the next state. The agent's only goal is to collect as much reward as possible over the whole episode, not just now.

The formal object is a **Markov Decision Process**, the tuple `(S, A, P, R, γ)`. *Markov* means the current state contains everything needed to predict the future; the history adds nothing.

| Symbol | Meaning | Atari | Go | LLM with a verifier | Robot arm |
|---|---|---|---|---|---|
| `S` | states | last 4 frames, 84×84 | board + history | prompt + tokens so far | joint angles, velocities, camera |
| `A` | actions | 18 joystick moves | 361 points + pass | the vocabulary (~150k tokens) | a vector of torques, continuous |
| `P(s'│s,a)` | transition | the emulator | the rules (deterministic) | append the token (deterministic) | physics, unknown and noisy |
| `R(s,a)` | reward | score change, clipped | +1 win / −1 loss at the end | 1 if the final answer verifies, else 0, at the end | task progress − energy − jerk |
| `γ` | discount | 0.99 | 1 (episodic) | 1 (episodic) | 0.99 |

If the agent cannot see the full state (poker, Dota's fog of war, a robot without terrain sensors) it is a **POMDP**, and the policy needs memory: an LSTM (OpenAI Five, AlphaStar), frame stacking (DQN), or, for LLMs, the whole context window.

## 1.3 The objective: reward, return, discount

```
  return      G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + …  =  Σ_k γ^k r_{t+k+1}
  objective   J(θ) = E_{τ ~ π_θ} [ G_0 ]
```

Find the policy parameters θ that maximise the expected discounted return over trajectories τ the policy itself generates. Everything in RL is a way of estimating this expectation and climbing its gradient, directly or indirectly.

| Object | Definition | Analogy |
|---|---|---|
| **Reward** `r_{t+1}` | One number from the environment after one action. The only training signal RL has | The minutes one street segment cost |
| **Return** `G_t` | The *total future* reward from step t onward. Not the reward at t, not the reward so far | The minutes the whole rest of the trip will take |
| **Discount** `γ ∈ (0, 1]` | How much the future is worth now. `γ = 0.99` gives an effective horizon of about `1/(1−γ) = 100` steps; `γ = 1` counts every future step fully and needs episodes to end | How far ahead the driver cares: a commuter cares about the whole trip (γ = 1); a taxi paid per segment cares less about distant ones |

## 1.4 The objects in the data

| Object | Symbol | Definition | Analogy |
|---|---|---|---|
| **State** / observation | `s_t` | What the agent sees at step t. The *observation* may be a partial view of the true state | The intersection, or what the driver can see of it |
| **Action** | `a_t` | What the agent does. Discrete (a move, a token) or continuous (a torque, a steering angle) | A turn, or a steering angle |
| **Transition** | `(s, a, r, s', done)` | One step. The unit stored in a replay buffer | One diary line: "was here, turned this way, it cost this many minutes, ended up there" |
| **Trajectory** / episode | `τ = (s_0, a_0, r_1, s_1, …)` | A full run from reset to the end. For an LLM: prompt → completion | One whole trip |
| **Terminated** vs **truncated** | `done` | *Terminated*: the episode really ended (goal reached, game lost): no future. *Truncated*: a time limit cut it off: the future still exists. Storing `done = truncated` is the most common value-learning bug (§2.6.5) | Arriving at the office vs the dashcam running out of memory mid-trip |

## 1.5 The policy

```
  π(a | s)  =  a probability distribution over actions, at EVERY state;   Σ_a π(a | s) = 1
```

The policy is what acts. It is a **signpost in every state**, not a stored path: at each state it says how likely each action is. A *deterministic* policy puts all its mass on one action. For an LLM, π is the next-token distribution. In value-based methods the policy is never stored; it is implicit: `π(s) = argmax_a Q(s, a)`.

*Analogy:* the driver's habits. At every intersection in the city, even ones never visited, they have some tendency to turn each way. Habits are not a route; a route is what happens when you follow the habits from one start.

## 1.6 Value functions: V, Q, advantage, and the Bellman equations

| Object | Formula | In words | Analogy |
|---|---|---|---|
| **State value** `V^π(s)` | `E_π [ G_t │ s_t = s ]` | How good it is to be in `s` if you follow π from here on | Minutes still to go from this intersection, driving as you usually do. A property of the *place*, averaged over the turns you would plausibly take there |
| **Action value** `Q^π(s,a)` | `E_π [ G_t │ s_t = s, a_t = a ]` | How good it is to take `a` in `s` first, then follow π. Lets you *compare actions*, which V alone cannot | Minutes still to go if you turn left *here*, then drive as usual. Now left, right and straight can be compared from the same spot |
| **Advantage** `A^π(s,a)` | `Q^π(s,a) − V^π(s)` | How much better `a` is than π's average in `s`. Positive → do more of it; negative → less. **This is the learning signal of every policy-gradient method** | If your usual choice here averages 12 minutes to go and turning left gives 9, the advantage of left is +3: turn left more often. A turn that gives 14 has advantage −2: do it less |

Both values are properties of the state *and the policy*: under a random policy every state is worth less than under a good one, just as every intersection is "farther" for someone who turns at random. They also depend on the reward design (§2.2): change what counts as success and every value changes.

*A second analogy, if the first does not land.* The state is the country you live in, an action is the career you choose next, the policy is how you tend to choose careers, and the return is your success over the rest of your life. `V(USA)` is how promising it is to live there given how you usually pick careers; `Q(USA, software)` is how promising it is to live there *and* go into software first; the advantage of software is how much better that is than your usual choice.

**How they connect** (deterministic transitions):

```
  Q(s,a) = r + γ V(s')                     one step of reward, then V takes over
  V(s)   = Σ_a π(a|s) Q(s,a)               V is the policy-weighted average of the Q's
  V(s)   = max_a Q(s,a)                    for a greedy (optimal) policy
```

**The Bellman expectation equation**, what every value method regresses onto:

```
  V^π(s)   = E_{a~π, s'~P} [ r + γ V^π(s') ]
  Q^π(s,a) = E_{s'~P} [ r + γ E_{a'~π} Q^π(s',a') ]
```

**The Bellman optimality equation**, what Q-learning solves:

```
  Q*(s,a)  = E_{s'} [ r + γ max_{a'} Q*(s',a') ]          π*(s) = argmax_a Q*(s,a)
```

**Bootstrapping.** Bellman turns a long-horizon quantity (the sum of all future rewards) into a one-step regression target: "my value should equal the reward I just got plus the value of where I landed." Learning a guess from a guess is what lets RL learn from incomplete episodes, and it is also the root of RL's instability (§1.9). Where the first non-guess comes from is answered with the algorithm, in §2.5.

**A numeric check with a stochastic policy.** At some state, `π(←) = 0.7, π(→) = 0.3`, `Q(←) = 10, Q(→) = 2`. Then `V = 0.7·10 + 0.3·2 = 7.6`, `A(←) = +2.4` (do more), `A(→) = −5.6` (do less). A policy-gradient step raises `π(←)`, which raises V, which shrinks `A(←)` toward 0: the advantage of the preferred action vanishes once it *is* the usual choice.

## 1.7 Estimating a return: Monte Carlo, TD, GAE

`G_t` is a random variable; training needs an estimate of it.

| Estimator | Target for `V(s_t)` | Bias | Variance | Used by | Analogy |
|---|---|---|---|---|---|
| **Monte Carlo** | the actual `G_t`, after the episode ends | none | high (a sum of many random rewards) | GRPO (one reward at the end), REINFORCE | Wait until you reach the office, then read the clock |
| **TD(0)** | `r_{t+1} + γ V(s_{t+1})` | high early (V is wrong) | low | DQN, SAC, IQL | After one segment, trust the navigator's estimate from the next intersection |
| **n-step / TD(λ) / GAE** | a weighted blend of 1…∞-step targets | tunable | tunable | PPO (GAE, λ = 0.95), AlphaStar (TD(λ)) | Drive a few segments, then trust the navigator |

**The TD error** `δ_t = r_{t+1} + γ V(s_{t+1}) − V(s_t)` is a one-step estimate of the advantage: "was this step better or worse than the navigator expected?" **GAE** (Generalised Advantage Estimation) blends TD errors with a decay λ: `Â_t = Σ_l (γλ)^l δ_{t+l}`. λ = 0 is TD(0); λ = 1 is Monte Carlo.

**The bias–variance knob is the most important intuition in RL.** Every algorithm sits somewhere on it. LLM RL with one terminal reward and no critic sits at the pure Monte Carlo end, which is why it needs many samples per prompt (the group in GRPO) to tame the variance.

## 1.8 The objects in training

| Object | Definition | Why it exists | Analogy |
|---|---|---|---|
| **Loss** | A differentiable function of the network's outputs whose minimisation improves the objective. RL losses are *surrogates*: their value is not the return, and a loss going to zero does not mean the policy is good (§2.6.4) | Networks are trained by gradient descent; the return itself is not differentiable w.r.t. θ | |
| **On-policy** vs **off-policy** | On-policy: train only on data the *current* policy just produced (PPO, GRPO). Off-policy: train on data from any policy, including old versions of itself (DQN, SAC, IQL) | Off-policy reuses data and is sample-efficient; on-policy is more stable because the data matches the policy being updated | Learning only from this week's trips vs from the whole diary |
| **Replay buffer** `D` | A store of past transitions, sampled uniformly at random | Breaks the correlation between consecutive steps and reuses each one many times (off-policy methods only) | The diary, read in shuffled order |
| **Baseline** `b(s)` | Any quantity subtracted from the return before it multiplies `∇ log π`. Does not bias the gradient, but cuts its variance | With −1 per move every return is negative and every action would be pushed *down*; the baseline turns "all bad" into "better or worse than usual" | "Better or worse than my usual time from here?" rather than "how long did it take?" |
| **Actor** / **critic** | Actor = the policy π_θ. Critic = a learned `V_ψ(s)` or `Q(s,a)` that scores the actor's actions | The critic is a learned, state-dependent baseline, and lets the actor learn from single steps instead of whole episodes | The driver and the navigator |
| **π_old** and the **importance ratio** `ρ = π_θ(a│s) / π_old(a│s)` | π_old is the policy at *collection* time, kept only as stored log-probs. ρ measures how far the current policy has moved from it on this sample | Lets one batch be used for several gradient steps (PPO, GRPO) while correcting for the mismatch | "How differently would I turn here now, compared with when I made this trip?" |
| **Clipping** `clip(ρ, 1−ε, 1+ε)` | Stop the ratio's gradient once it leaves `[1−ε, 1+ε]` (ε ≈ 0.2) | One over-large step wrecks the policy, and the next batch is collected by the wrecked policy. Clipping bounds each step | Change habits a little per week, never all at once |
| **Entropy** `H(π(·│s))` | How spread out the policy is. An *entropy bonus* in the loss keeps it from collapsing early | Exploration; a collapsed policy stops finding new behaviour | Keeping some variety in your turns so you keep discovering streets |
| **Reference policy** `π_ref` and **KL penalty** | A frozen copy of the starting model; `KL(π_θ ‖ π_ref)` added to the loss or subtracted from the reward | Keeps an LLM close to its pretrained prior so it does not forget general ability or drift into reward hacks | The old habits, kept so the new ones cannot drift into something absurd |
| **Target network** | A frozen, periodically refreshed copy of the Q-network used to compute Bellman targets | Without it the target moves with every update and the regression chases its own tail | A navigator whose estimates are updated only once a week, so you are not chasing a moving opinion |
| **Verifier** vs **reward model** | Verifier: a *program* that checks an output (tests pass, answer matches). Reward model: a *network* trained on human preferences | A program cannot be fooled except through the checker itself; a learned reward model can be, and that is the main source of reward hacking (§8) | A stopwatch vs a passenger's opinion |
| **World model** | A learned or given model of `P(s'│s,a)` and `R` | Lets the agent plan (search) before acting, or train on imagined experience (AlphaZero, MuZero, Dreamer) | The map |

## 1.9 The three hard problems

Supervised learning has a fixed dataset, fixed labels, i.i.d. samples. In RL the dataset is generated by the model being trained, the labels are its own guesses, and both change every update. Most "RL doesn't work" stories are one of these feedback loops running away.

**Exploration: you only learn about actions you try.**

| Technique | Example |
|---|---|
| ε-greedy, annealed | DQN: ε from 1.0 to 0.1 over the first 1M frames |
| Entropy bonus or max-entropy objective | PPO's `ent_coef`, SAC |
| Sampling temperature | LLM rollouts at T = 1.0 |
| Noise at the search root | AlphaZero: Dirichlet noise on the MCTS prior |
| Intrinsic motivation / curiosity | Agent57 on Montezuma's Revenge |
| Population / league diversity | AlphaStar's exploiters, OpenAI Five's past selves |
| Curriculum | Terrain levels, automatic domain randomisation, pass-rate-filtered prompts in RLVR |
| **A pretrained prior** | **The dominant trick of the LLM era.** The base model already puts probability on good answers; RL sharpens it (§10) |

**Credit assignment: which decision earned the reward?** A reward at step 20,000 (a Dota win) must be attributed to a decision at step 300. The tools: discounting with a horizon that can be annealed; a learned critic plus GAE; **reward shaping** (dense intermediate rewards); for LLM agents, step-level advantages from shared states (GiGPO, §14.12). **Potential-based shaping** `F = γΦ(s') − Φ(s)` is the one kind of shaping that provably cannot change the optimal policy. Prefer it.

**Stability: the deadly triad.** Function approximation + bootstrapping + off-policy data can diverge. Every deep RL algorithm carries counter-measures:

| Instability | Counter-measure |
|---|---|
| Moving targets | Target networks, Polyak averaging |
| Correlated data | Replay buffers, many parallel environments |
| Too-large policy steps | PPO clip, KL-to-reference |
| Stale data in async systems | Importance-sampling correction (V-trace, truncated IS, CISPO) |
| Reward scale varying across tasks | Reward clipping, normalisation |
| Overestimation | Double Q, twin critics |
| Entropy collapse | Entropy bonus, clip-higher, temperature schedules |

**Doubt: is RL "mastering a skill" the way a person does?** Partly. Learning to ride a bike has three stages, and they map onto three techniques: following instructions (**SFT / imitation**), wobbly trial and error with feedback (**RL**), and compiling slow deliberation into a fast reflex (**distillation**: AlphaZero distilling MCTS into its network, R1 rejection-sampling its RL traces into SFT data). RL's specific contribution is turning "can do it sometimes" (high pass@k) into "does it reliably" (high pass@1), which shows up as policy entropy falling during training. Two caveats: RL can also *discover* steps nobody taught it (AlphaGo's move 37), and over-sharpening has a cost that human practice does not: a collapsed policy stops exploring and its pass@k can drop below the base model's (§10).

---

# Module 2 — The Base Algorithm: Q-Learning

# 2. One Loop to Learn First

The board of §2.2 is the task for every program in this file. Tabular Q-learning is the base algorithm for three reasons: it is the Bellman optimality equation of §1.6 turned directly into code; it has every piece every later algorithm has (a policy, a value, an exploration rule, a bootstrapped target, a learning-rate update); and it has no network, so you can watch each number change. DQN (§2.6) is the same loop with the table replaced by a network, and §2.7 shows what each remaining family swaps.

## 2.1 The three phases every algorithm has

Every algorithm in this file, and every program in [`code/rl/`](code/rl/), is laid out in the same three phases, marked in the source:

| Phase | Question it answers | What varies by family |
|---|---|---|
| **1. Data** | Where does experience come from, and what is stored? | Fresh rollouts (PPO, GRPO), a replay buffer (DQN, SAC), self-play with search (AlphaZero), a fixed log (IQL), labelled pairs (DPO) |
| **2. Training** | What loss is minimised, on what batch, how many times? | The §3.4 table |
| **3. Inference** | What is deployed, and how does it choose an action? | argmax Q, sample or argmax π, the actor's mean, or search with the network |

When you read a new paper, find these three phases first. Almost every "new algorithm" changes exactly one of them.

## 2.2 The task, worked by hand: every object on the 7×7 board

Every program in this file uses this board, so it is worth knowing exactly, and the base algorithm below learns from experience the table that is derived here by hand.

- **States:** the 49 cells `(row, col)`. **Actions:** → ↓ ← ↑; moving into a wall leaves you in place.
- **Reward:** −1 per move, so shorter paths score higher. **Episode** ends at the goal G = (6,6). Here γ = 1.

Because the board is tiny, every value can be worked out by hand before any algorithm runs. `V*(s)` under the optimal policy is minus the number of moves to the goal, `(6 − row) + (6 − col)`:

```
  an optimal policy π* (one shortest arrow per cell)    V*(s) = −(moves to goal)
       c0 c1 c2 c3 c4 c5 c6                         c0    c1    c2    c3    c4    c5    c6
  r0   ↓  ↓  ↓  →  →  →  ↓                    r0  -12   -11   -10    -9    -8    -7    -6
  r1   →  ↓  ↓  →  →  →  ↓                    r1  -11   -10    -9    -8    -7    -6    -5
  r2   ↓  ↓  →  →  →  →  ↓                    r2  -10    -9    -8    -7    -6    -5    -4
  r3   ↓  ↓  →  →  →  →  ↓                    r3   -9    -8    -7    -6    -5    -4    -3
  r4   ↓  ↓  ↓  →  →  →  ↓                    r4   -8    -7    -6    -5    -4    -3    -2
  r5   →  ↓  →  →  →  →  ↓                    r5   -7    -6    -5    -4    -3    -2    -1
  r6   →  →  →  →  →  →  G                    r6   -6    -5    -4    -3    -2    -1     0
```

- **Policy:** one arrow per cell, and from *any* start, following the arrows reaches G by a shortest route. The mix of → and ↓ is not noise: from most cells both are equally short, so ties are broken arbitrarily.
- **State value:** `V(5,5) = −2` (2 moves left), `V(0,0) = −12`. (5,5) is worth more because less cost lies ahead of it, not because the cell itself pays more.
- **Action value and advantage at (5,5):** `Q = r + V(s')`.

| Action at (5,5) | Lands at | `Q(s,a)` | `A(s,a) = Q − V(5,5)` | Effect of training |
|---|---|---|---|---|
| → | (5,6) | −1 + (−1) = **−2** | 0 | keep |
| ↓ | (6,5) | −1 + (−1) = **−2** | 0 | keep |
| ← | (5,4) | −1 + (−3) = **−4** | −2 | push `π(← │ (5,5))` down |
| ↑ | (4,5) | −1 + (−3) = **−4** | −2 | push `π(↑ │ (5,5))` down |

Check: `V(5,5) = max_a Q = −2`. ✓ The base algorithm in §2 learns exactly this table from experience; its output (§2.4) is this grid to within a tenth, with the two bad actions at (5,5) slightly less negative than −4 because a trained agent rarely tries them.

**The LLM version of the same objects.** State = prompt + tokens so far; action = next token; π = the next-token distribution; `Q(s, "wait")` = the expected verifier score if the model writes "wait" here and then continues normally; `V(s)` = the expected score from here; advantage of "wait" = how much that beats the model's usual next token. GRPO never learns V: it uses the group's mean reward as the baseline (§4.2).

**The robotics version.** State = joint angles and velocities (plus a camera); action = a torque vector, continuous; `Q(s, a)` = expected task reward if this exact torque is applied now, then the policy continues; `∂Q/∂a` says which way to nudge the torque (§4.4).

**Misconceptions the board clears up.**

| Tempting belief | Correction |
|---|---|
| "An unvisited state has action probabilities ≈ 0" | Probabilities sum to 1 at every state. An unvisited state keeps its *initial* distribution: uniform in a table, a generalised guess in a network, the pretrained prior in an LLM. Uninformed, not zero |
| "`Q = [0,0,0,0]` means zero probability" | Q-values are expected returns, not probabilities. All-equal Q means no preference |
| "V(s) is the reward at s" | It is the total *future* reward from s |
| "Closer to the goal always has higher V" | Only because of the reward design. With +1 at the goal, no step cost and γ = 1, every cell has V = 1 and a 500-step route is as good as a 12-step one. That is a classic reward bug (§8) |
| "Coverage comes for free" | The agent learns good arrows only where it has *experienced* the state or similar states. Here ε-greedy plus optimistic initialisation (Q starts at 0, true values are negative, so untried actions look attractive) covers every cell. For Go or LLMs, coverage comes from diverse starts, curricula and a network that generalises |

**Doubt: on this board `V*(s)` is just minus the shortest-path length. Could Dijkstra or Bellman-Ford compute it? Why RL at all?**

Yes, and it is the same Bellman. The optimality equation `V*(s) = max_a [r + γ V*(s')]` is the shortest-path recursion, and running it over all states until nothing changes is **value iteration**, which is dynamic programming.

| Shortest path | RL |
|---|---|
| Edge cost | −reward |
| Distance to the goal | −V*(s) |
| Relaxation `d(u) = min(d(u), w + d(v))` | Bellman backup `V(s) ← max_a [r + γ V(s')]` |
| Bellman-Ford over all nodes | Value iteration (sweep every state) |
| Following the gradient of distances | `π*(s) = argmax_a Q*(s,a)` |

Two refinements. First, Dijkstra gives `V*`, the value under the *optimal* policy; PPO's critic learns `V^π` for the *current*, possibly wandering, policy, and the two coincide only once the policy is optimal. Second, Dijkstra needs the whole graph up front: every state, every transition, every cost. **RL exists for when you do not have that**: the transition model is unknown (a robot, an emulator you can only step), or the state space is too large to enumerate (Go, an LLM's token sequences), or both. RL replaces the exhaustive sweep with *sampled* backups along trajectories the agent actually experiences, and replaces the table with a network that generalises to states never visited. Whenever you *can* write down the full graph, do not use RL; use the solver (the §5.3 decision rule).

## 2.3 Tabular Q-learning: the algorithm

```
INITIALISE   Q[s][a] ← 0  for every state and action          (a table: 49 rows × 4 columns here)

for episode = 1 … E:
    s ← a random start cell
    until s is the goal:
        ── PHASE 1: DATA ────────────────────────────────────────────────────────
        a ← random action with probability ε, else argmax_a Q[s][a]      (ε-greedy)
        s', r, done ← env.step(a)                                        one transition
        ── PHASE 2: TRAINING ────────────────────────────────────────────────────
        target   ← r + γ · (0 if done else max_a' Q[s'][a'])            Bellman optimality target
        td_error ← target − Q[s][a]                                      how wrong the current guess is
        Q[s][a]  ← Q[s][a] + α · td_error                                move a fraction α toward the target
        s ← s'

PHASE 3: INFERENCE   a = argmax_a Q[s][a].  ε, α and the episode loop are discarded.
```

Read the training line as a tiny supervised regression: the input is `(s, a)`, the label is `target`, the model is a lookup table, and α is the learning rate. The only thing that makes it RL is that the label is built from the agent's own next-state guess and from data the agent chose to collect.

| Piece | Here | Analogy |
|---|---|---|
| Q-table | 49 × 4 numbers | A notebook with one score per (intersection, turn): "minutes still to go if I turn this way here" |
| ε-greedy | ε = 0.1 | Nine trips in ten take the best-scored turn; one in ten tries something random |
| Bellman target | `r + γ max_a' Q[s'][a']` | "This segment's minutes, plus the best score in the notebook for the next intersection" |
| TD error | `target − Q[s][a]` | How far the notebook was off |
| α | 0.1 | Move the notebook entry a tenth of the way toward the new evidence, never all the way, because the evidence is a guess too |

## 2.4 Code and output — `code/rl/q_learning.py`

Pure Python, no dependencies, runs in under a second.

```python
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
```

**Output (seed 0):**

```
first updates (every Q starts at 0, so every target is −1 and every guess moves 0.1 toward it):
  step 1: s=(6, 3) a=→ r=-1 s'=(6, 4) done=False  target=-1.00  Q[s][a] +0.00 → -0.100
  step 2: s=(6, 4) a=→ r=-1 s'=(6, 5) done=False  target=-1.00  Q[s][a] +0.00 → -0.100
  step 3: s=(6, 5) a=→ r=-1 s'=(6, 6) done=True  target=-1.00  Q[s][a] +0.00 → -0.100
  step 4: s=(4, 3) a=→ r=-1 s'=(4, 4) done=False  target=-1.00  Q[s][a] +0.00 → -0.100

policy (greedy arrow per cell)            V(s) = max_a Q(s,a)
  ↓ ↓ ↓ → → → ↓                  -11.9 -11.0 -10.0  -9.0  -8.0  -7.0  -6.0
  → ↓ ↓ → → → ↓                  -11.0 -10.0  -9.0  -8.0  -7.0  -6.0  -5.0
  ↓ ↓ → → → → ↓                  -10.0  -9.0  -8.0  -7.0  -6.0  -5.0  -4.0
  ↓ ↓ → → → → ↓                   -9.0  -8.0  -7.0  -6.0  -5.0  -4.0  -3.0
  ↓ ↓ ↓ → → → ↓                   -8.0  -7.0  -6.0  -5.0  -4.0  -3.0  -2.0
  → ↓ → → → → ↓                   -7.0  -6.0  -5.0  -4.0  -3.0  -2.0  -1.0
  → → → → → → G                   -6.0  -5.0  -4.0  -3.0  -2.0  -1.0   0.0

at (5, 5): V = -2.00
  →  Q =  -2.00   A = Q − V = +0.00
  ↓  Q =  -2.00   A = Q − V = +0.00
  ←  Q =  -3.86   A = Q − V = -1.86
  ↑  Q =  -3.93   A = Q − V = -1.93
reached the goal from 48/48 start cells; by a shortest path from 48/48
```

How to read it:

- **The first four updates** show the mechanism with nothing hidden. Every entry starts at 0, so every target is `−1 + 0 = −1` and every entry moves to −0.1. Step 3 enters the goal: `done = True`, so its target is exactly `r = −1` with no guess in it. That transition is an **anchor**: its label is the truth, and §2.5 shows how the truth spreads from there.
- **The policy** reaches the goal from every start by a shortest path. The arrows match the hand-derived π* of §2.2 except where ties were broken differently; both are optimal.
- **The values** match the hand-derived `V* = −(moves to goal)` to within 0.1: (0,0) is −11.9 against the true −12, because the far cells are backed up through the longest chain of guesses and are the last to converge.
- **At (5,5)**, `Q(→) = Q(↓) = −2.00` exactly, and the two bad moves are −3.86 and −3.93 instead of the true −4. A trained ε-greedy agent takes a bad move at (5,5) only 1 time in 40, so those entries get few updates and stay slightly optimistic. This is a general fact: **values are accurate where the policy goes, and rough where it does not**. Every family inherits it.
- **The advantage column** is what a policy-gradient method would use as its signal: 0 for the two good moves (nothing to change), about −1.9 for the two bad ones (push down).

## 2.5 Where `V(s')` comes from

**Doubt: the backup `V(s) ← max_a [r + γ V(s')]` needs `V(s')`, which we do not know either. Where does it come from?**

From a guess, and the guess is pulled toward the truth by the one place where the value is known for certain: the **terminal state**. At the goal there is no future, so `V(goal) = 0` by definition, and every transition that enters the goal has an exact target `y = r + γ·0`. In code this is the `(0 if done else …)` in §2.4 and the `(1 − done)` factor in every later program. Start every value at 0 and sweep the board with the backup, γ = 1:

| After sweep | Cells next to the goal | Cells 2 away | Cells d away |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | −1 + 0 = **−1** ✓ | −1 + 0 = −1 | −1 |
| 2 | −1 ✓ | −1 + (−1) = **−2** ✓ | −2 |
| k | −1 ✓ | −2 ✓ | −min(d, k) |
| 12 | all 49 cells exact | | |

Each sweep makes one more ring of cells correct, because its target now comes from a ring that was already correct. The far cells are wrong for a while, but wrong *in a way that gets fixed*: the error at distance d can only come from the guess at distance d − 1, and that was fixed one sweep earlier. Sampled RL (Q-learning above, DQN, SAC, IQL) does the same thing without sweeping: the transitions that entered the goal are learned first, then transitions into those cells, and so on backward; that is why (0,0) is the least accurate cell in the §2.4 output. A reward the agent never reaches has no anchor and cannot be learned: the sparse-reward problem. When there is no terminal state at all, γ < 1 does the job instead: each backup shrinks the error in the guess by γ, so any starting guess converges.

*Analogy:* the only intersection whose minutes-to-go the driver knows for certain is the office itself, zero. The intersection before it is learned on the first trip that arrives; the one before that on the next trip that passes through both; and so on outward. The notebook fills in from the destination backward.

## 2.6 The same algorithm with a network: DQN

Everything in §2.3 stays. The table becomes a network, and two stabilisers are added so that the deadly triad of §1.9 does not blow it up. This is the value-based family of §3.2, and the first deep RL algorithm that worked (Atari, §14.1).

**Idea.** Learn `Q(s,a)` with a network and act greedily on it. The policy is never stored. Two stabilisers made this work with deep networks and are now standard everywhere: a **replay buffer** (decorrelate and reuse data) and a **target network** (freeze the regression target). **Double DQN** fixes the upward bias of `max` over noisy estimates by letting the online net *choose* the next action and the target net *evaluate* it.

**Use it when** the action set is small and discrete, and samples are moderately expensive (off-policy reuse helps). Its limit is `argmax_a`: impossible for continuous actions (→ SAC, §4.4) or token sequences (→ PPO/GRPO, §4.1–§4.2).

### 2.6.1 Algorithm

```
INITIALISE   Q_θ (random);  Q_targ ← copy of Q_θ;  replay buffer D;  s ← env.reset()

for step = 1 … total_steps:                                 one iteration = one new datapoint
    ── PHASE 1: DATA ───────────────────────────────────────────────────────────
    ε ← schedule(step)                                      1.0 → 0.05
    a ← random action with probability ε, else argmax_a Q_θ(s, a)
    s', r, terminated, truncated ← env.step(a)
    D.add(s, a, r, s', terminated)                          done = TERMINATED only, never truncated
    s ← s';  if terminated or truncated: s ← env.reset()    a new episode; the loop does not stop
    ── PHASE 2: TRAINING (after a warm-up, every train_freq steps) ─────────────
    sample a minibatch {(s, a, r, s', done)} uniformly from D
    a*   ← argmax_a Q_θ(s', a)                              online net CHOOSES       (Double DQN)
    y    ← r + γ (1 − done) Q_targ(s', a*)                  target net EVALUATES; no gradient
    loss ← Huber( Q_θ(s, a) − y );   gradient step on θ (clip the grad norm)
    every C steps:  Q_targ ← Q_θ

PHASE 3: INFERENCE   a = argmax_a Q_θ(s, a)   (ε = 0).  The buffer, target net and ε are discarded.
```

### 2.6.2 Hyperparameters

| | Atari DQN (typical) | Here | Controls |
|---|---|---|---|
| total_steps | 10M+ | 30,000 | Datapoints collected |
| buffer_size | 1M | 10,000 | How far back training data can come from |
| learning_starts | 50,000 | 1,000 | Random-play warm-up so the first minibatches are diverse |
| train_freq, batch_size | 4, 32 | 1, 64 | Each datapoint is trained on about `batch / train_freq` times: 8× for Atari, 64× here |
| γ | 0.99 | 0.99 | Horizon |
| lr | ~1e-4 | 1e-3 (Adam) | Step size |
| C (target sync) | 10,000 steps | 500 steps | How long the target stays frozen |
| ε schedule | 1.0 → 0.1 over 1M steps | 1.0 → 0.05 over 10,000 | Exploration |
| Loss, grad clip | Huber, 10 | Huber, 10 | Robustness to large TD errors |

### 2.6.3 Code — `code/rl/dqn.py`

```python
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
```

### 2.6.4 Output (seed 0, 25 s)

```
step   5000  ε=0.53  avg return (last 100 eps)  -18.2  loss 0.0503
step  10000  ε=0.05  avg return (last 100 eps)   -6.7  loss 0.0043
step  20000  ε=0.05  avg return (last 100 eps)   -5.9  loss 0.0000
step  30000  ε=0.05  avg return (last 100 eps)   -6.6  loss 0.0000
↓ ↓ ↓ ↓ ↓ ↓ ↓
↓ ↓ → → ↓ → ↓
↓ ↓ ↓ → ↓ → ↓
↓ → ↓ → ↓ → ↓
↓ ↓ → ↓ ↓ → ↓
↓ ↓ → → ↓ ↓ ↓
→ → → → → → G
reached the goal from 48/48 start cells; by a shortest path from 48/48

-11.3 -10.5  -9.6  -8.7  -7.7  -6.8  -5.8
-10.5  -9.6  -8.7  -7.7  -6.8  -5.8  -4.9
 -9.6  -8.7  -7.7  -6.8  -5.9  -4.9  -3.9
 -8.6  -7.7  -6.8  -5.9  -4.9  -3.9  -2.9
 -7.7  -6.8  -5.9  -4.9  -3.9  -3.0  -2.0
 -6.8  -5.9  -4.9  -4.0  -3.0  -2.0  -1.0
 -5.9  -4.9  -4.0  -3.0  -2.0  -1.0   0.0
```

- **Return** climbs from −18 (mostly random wandering) to about −6: a random start averages 6 moves from the goal, and ε = 0.05 adds the odd detour.
- **Loss → 0** means the Q-values are self-consistent with the Bellman equation. It does *not* mean the policy is good; check the evaluation.
- **The values are the discounted distance.** With γ = 0.99 and −1 per move, a cell d moves away has `V = −(1 − 0.99^d)/0.01`; for (0,0), d = 12 gives −11.36 and DQN learned −11.3. In §2.2 γ = 1, so the values were exactly −d.
- **No table.** The network sees only two numbers and generalises across cells. That is what lets DQN scale to Atari's pixel states.

### 2.6.5 What matters

- **`terminated` vs `truncated`.** At the goal there is no future, so `y = r`. When the 50-move limit cuts an episode off, the agent still has a future, so the target must bootstrap. Storing `done = terminated or truncated` teaches the network that the state where the clock ran out is worth nothing, and corrupts the values. Gymnasium returns the two flags separately for this reason.
- **The buffer has no trajectory structure.** It holds single steps from many past policies, successful and not. The few `terminated = True` steps are the anchors: their target is exact, and bootstrapping carries that value backward one step per update. If nothing ever reaches the goal there is no anchor; that is the sparse-reward problem (§1.9).
- **Remove a piece and this happens:** no replay → overfits to the current corridor; no target net → oscillation or divergence; no Double DQN → over-optimistic Q; no warm-up → the first updates see near-identical data; no Huber/clip → one huge TD error blows up the weights; ε too low too early → never finds the goal.

### 2.6.6 Scaling up

Swap `GridEnv` for `gym.make("CartPole-v1")`; the loop is unchanged. For Atari add the CNN from the paper, 84×84 greyscale with 4 stacked frames, frame skip 4, reward clipping to ±1 and a 1M buffer (§14.1); CleanRL's `dqn_atari.py` is this program plus those wrappers. Next upgrades in order of value: prioritised replay → n-step returns → dueling heads.

## 2.7 What every later algorithm changes

Hold the §2.3 loop in mind and each family is one or two substitutions in it. This table is the map of the rest of the file.

| Piece of the base loop | Tabular Q-learning (§2.4) | What replaces it, and in which family |
|---|---|---|
| **The table `Q[s][a]`** | 49 × 4 numbers | A network `Q_θ(s) → one value per action` (DQN §2.6, IQL §4.5); a network `Q_θ(s, a) → one value` so continuous actions can be rated (SAC §4.4); **no Q at all**: a policy network π_θ and, optionally, a V critic (PPO §4.1, GRPO §4.2, DPO §4.3); a network `f_θ(s) → (p, v)` that guides search (AlphaZero §4.6) |
| **The action rule `argmax_a Q`** | Scan 4 entries | Scan the network's outputs (DQN); impossible for continuous actions or token sequences, so **sample from π_θ** (PPO, GRPO, DPO) or **follow ∂Q/∂a** (SAC); run a search and take the most-visited move (AlphaZero) |
| **Exploration `ε`** | ε = 0.1 fixed | ε annealed 1.0 → 0.05 (DQN); the policy's own randomness plus an entropy bonus (PPO) or a learned temperature α (SAC); sampling at temperature 1 (GRPO); Dirichlet noise at the search root (AlphaZero); **none**: the data is fixed (IQL, DPO) |
| **The data: one fresh transition, used once** | Learn from each step as it happens, then forget it | A **replay buffer** of old transitions, each reused ~64–256× (DQN, SAC); a **batch of fresh rollouts** reused for K epochs behind a clip, then discarded (PPO, GRPO); **self-play games** (AlphaZero); a **fixed log** collected before training (IQL); **labelled pairs** (DPO) |
| **The target `r + γ max_a' Q[s'][a']`** | Built from the same table being updated | Built from a **frozen target network** so the regression does not chase itself (DQN, SAC, IQL); replaced by an **advantage** `Â` that multiplies `∇ log π` instead of being regressed onto (PPO: from a V critic via GAE; GRPO: from the group's mean reward; DPO: implicit, from the pair) |
| **The update `Q += α · td_error`** | One scalar nudge | A gradient step on a loss: Huber on the TD error (DQN); the clipped surrogate `−min(ρÂ, clip(ρ)Â)` (PPO, GRPO); the soft Bellman MSE plus an actor loss `α log π − Q` (SAC); `(z − v)² − π_MCTS · log p` (AlphaZero); an expectile loss for V plus advantage-weighted log-likelihood for π (IQL); `−log σ(β·margin)` on a pair (DPO). All in one table at §3.4 |
| **What ships** | The table, read greedily | Q_θ read greedily (DQN); the policy network alone (PPO, GRPO, DPO, SAC, IQL); the network *plus* the search (AlphaZero). Everything else is scaffolding (§3.5) |
| **What never changes** | | The three phases; `done = terminated` only, never truncated; the terminal state as the anchor of every value; the trade between bias and variance in the target (§1.7) |

Two substitutions are big enough to deserve their own names. Replacing the table by a network is **deep RL**, and it brings the deadly triad of §1.9 with it; §2.6 shows the two fixes (replay, target network) that made it work. Replacing "regress Q onto a target" by "push `log π` in the direction of an advantage" is the **policy gradient**, and it is what makes RL possible for LLMs and robots, whose actions cannot be scanned; §4.1 derives it.

---

# Module 3 — The Families

# 3. Seven Ways to Learn the Same Route

Seven families, sorted by the three questions in §3.2. The driver of §1.1 learns the route in a different way in each one, and that analogy is the fastest way to tell them apart; the losses in §3.4 are the precise version of the same differences.

## 3.1 The axes

| Axis | Option A | Option B | Why you care |
|---|---|---|---|
| What is learned | **value** (`Q`) → act greedily | **policy** (`π`) directly | Value methods need `argmax_a`: easy for 18 actions, impossible for continuous torques or token sequences |
| Data source | **on-policy** | **off-policy** | Off-policy reuses data; on-policy is more stable |
| Environment model | **model-free** | **model-based** | A model lets you *plan* (search) before acting |
| Interaction | **online** | **offline** (fixed log) | Offline is the only option when exploration is dangerous or expensive |
| Supervision | **reward** | **demonstrations / preferences** | Imitation is cheaper and stabler; RL can exceed the demonstrator |

## 3.2 The seven families

Every method answers three questions: **what does it learn**, **where does its data come from**, **how does it pick an action**. The last column tells the same story for every row, so the families differ only in *how the same person learns*: a new driver learning the way to the office across a city. An intersection is a state, a turn is an action, and arriving sooner is the reward.

| # | Family | Learns | Data | Acts by | The algorithm in this file | Analogy: a new driver learning the way to the office |
|---|---|---|---|---|---|---|
| 1 | **Value-based** | `Q(s,a)`; the policy is implicit | replay buffer (off-policy) | `argmax_a Q` | **DQN** (§2.6) | Keeps a **notebook** scoring every (intersection, turn) by "minutes still to go". Updates it from a shuffled **diary of all past drives**, including old wrong turns from months ago. At each intersection takes the best-scored turn. Never writes down a route, only scores |
| 2 | **Policy gradient with a critic** (on-policy actor-critic) | `π_θ` and `V_ψ` | fresh rollouts from the current policy | sampling from π | **PPO** (§4.1). REINFORCE is PPO without the critic, the clip and the reuse | Drives a few trips with **current habits**. A **navigator** (the critic) estimates how many minutes each spot should take, so after every turn the driver knows at once whether it went better or worse than expected. Nudges the habits a little, cautiously (the clip), then **forgets those trips**: they no longer reflect the new habits. REINFORCE is the same driver without the navigator, learning only from the final arrival time |
| 3 | **Critic-free policy gradient** (LLM branch) | `π_θ` only | fresh groups of samples per prompt | sampling from π | **GRPO + RLVR** (§4.2). RLOO, DAPO, GSPO are variants | From the **same start, drives 8 trips**. A **stopwatch** (the verifier, a device, not a person) marks each one on time or late. Trips better than the group's average get reinforced, worse ones discouraged. No navigator: the siblings are the yardstick. If all 8 are late or all on time, nothing is learned from that start |
| 4 | **Off-policy actor-critic** | `π_θ` and `Q` | replay buffer | the actor's mean action | **SAC** (§4.4). TD3 is the deterministic cousin | Steering is **continuous**, so there is no list of turns to score. A critic rates exact (spot, steering angle) pairs from the **diary of all past drives**; the driver settles on the angle the critic rates best, while deliberately keeping some variety in the steering (entropy) so new angles keep getting tried |
| 5 | **Model-based / planning** | a model (if not given) plus `π`/`V` | self-play or real experience, plus simulated | search (MCTS) | **AlphaZero** (§4.6). MuZero learns the model; Dreamer trains in imagination | Has a **map** (the rules). Before each turn, mentally **traces routes ahead** and picks the turn the tracing favours. Over time learns to intuit what the tracing would conclude, which makes the next tracing better. MuZero: draws the map from experience first. Dreamer: practises on the map at home instead of on the road |
| 6 | **Offline RL** | `Q`, `V`, `π` from a fixed log | a fixed dataset only | the extracted π | **IQL** (§4.5). Behaviour cloning is its baseline; CQL is the conservative alternative | **Never drives.** Learns only from **dashcam footage of other drivers**, most of them lost. Prefers the turns that, in the footage, led to arriving, but never takes a turn nobody in the footage took. Behaviour cloning would instead copy the most common turn in the footage, lost drivers included |
| 7 | **Offline preference optimisation** | `π_θ` from preference pairs | fixed pairs | sampling from π | **DPO** (§4.3) | A **passenger** watches two recorded trips from the same start and says only **"this one was better"**. No minutes, no stopwatch. The driver shifts habits toward the preferred trip and away from the other, staying close to the old habits so one opinion cannot rewrite everything |

```
                                   REINFORCEMENT LEARNING
        ┌─────────────┬─────────────────┼──────────────────┬───────────────┬──────────────┐
   VALUE-BASED    POLICY GRADIENT    OFF-POLICY        MODEL-BASED /    OFFLINE        OFFLINE
                                     ACTOR-CRITIC      PLANNING         RL             PREFERENCE
   Q-learning     REINFORCE          SAC, TD3          AlphaZero        BC (= SFT)     DPO
   DQN (+Double,  PPO + GAE  ◄─ critic                 MuZero           IQL, CQL       (KTO, SimPO)
   Dueling, PER)  GRPO ◄─ no critic, group baseline    DreamerV3
                  RLOO · DAPO · GSPO · CISPO            (LLM branch: §4.2, 04 §5–§7, §9)
```

## 3.3 The same board, solved by each family

| Family | How it learns to reach (6,6) |
|---|---|
| Value-based | Learn a Q-value for each cell × move; the arrow in each cell is the move with the highest Q |
| Policy gradient + critic | Keep a probability per move per cell, and learn `V(cell)`. Judge each move at once by "did it land somewhere with higher V than expected?" |
| Critic-free group | From the *same* start cell, run 8 episodes; moves from episodes shorter than the group average get pushed up, the rest down |
| Off-policy actor-critic | Same as above with continuous moves `(dx, dy)`, learned from a replay buffer of old steps |
| Planning | Know the rules, then search ahead from each cell before moving; train the network to predict what the search chose |
| Offline RL | From a log of someone else's wandering, learn arrows without ever playing, trusting only moves that appear in the log |
| Preference | From pairs of paths where one is labelled better, push the better path's moves up and the worse one's down |

## 3.4 The losses, one table

What each family minimises. The network being trained is marked with θ, ψ or φ; everything else is fixed for that gradient step.

| Family | Loss | Read it as |
|---|---|---|
| **Value-based (DQN)** | `Huber( Q_θ(s,a) − [ r + γ (1−done) Q_targ(s', argmax_a' Q_θ(s',a')) ] )` | Regress Q onto the Bellman target; the online net chooses a*, the frozen target net evaluates it (Double DQN) |
| **Policy gradient (REINFORCE)** | `− log π_θ(a│s) · (G − b)` | Weighted maximum likelihood on your own samples: raise the log-prob of actions whose return beat the baseline |
| **On-policy actor-critic (PPO)** | `− min(ρ Â, clip(ρ,1−ε,1+ε) Â)  +  c_v (V_ψ(s) − R)²  −  c_e H` | The clipped surrogate, plus a critic regression, minus an entropy bonus. Â from GAE |
| **Critic-free (GRPO)** | `− [ min(ρ_t Â_i, clip(ρ_t) Â_i) − β KL_t(π_θ ‖ π_ref) ]` averaged over tokens, with `Â_i = (r_i − mean_group) / std_group` | PPO's surrogate with the critic replaced by the group mean and a KL term in the loss |
| **Off-policy actor-critic (SAC)** | critics: `(Q_i(s,a) − [ r + γ(1−done)( min Q'(s',a') − α log π(a'│s') ) ])²`; actor: `α log π_θ(ã│s) − min Q(s,ã)` | Soft Bellman target with an entropy bonus inside the value; the actor climbs the critic |
| **Planning (AlphaZero)** | `(z − v_θ)²  −  π_MCTS · log p_θ  +  c‖θ‖²` | Predict the game result; imitate the search's move distribution |
| **Offline RL (IQL)** | V: `expectile_τ( Q(s,a) − V_ψ(s) )`; Q: `(Q_θ(s,a) − [r + γ V(s')])²`; π: `− exp(β A) · log π_φ(a│s)` | Values only on actions in the data; the policy copies the data weighted toward its better actions |
| **Preference (DPO)** | `− log σ( β [ (log π_θ(y_w) − log π_ref(y_w)) − (log π_θ(y_l) − log π_ref(y_l)) ] )` | Push the chosen response up and the rejected one down, measured relative to the reference |

## 3.5 Only the policy ships

In every family except planning (which keeps its search at run time), critics, target networks, reference models, verifiers, replay buffers and world models are *training scaffolding*. That is why they can be as large or as privileged as you like (the asymmetric actor-critic of §14.5 and §14.7).

---

# Module 4 — The Families That Matter for LLMs and Robotics, in Full

# 4. Five Algorithms, Complete

Module 3 named seven families. Five of them carry nearly all of today's LLM post-training and robot learning, and those five are implemented here in full. The other two are covered more briefly: value-based DQN is the base algorithm with a network and is already complete in §2.6; planning (AlphaZero) is sketched in §4.6, with its code in the repo, because its loop reappears inside LLM training as rejection sampling plus SFT.

| Family | Algorithm | Where it is used today | Section |
|---|---|---|---|
| Policy gradient with a critic | **PPO** | Classic RLHF (InstructGPT, Llama 2); robot locomotion and manipulation in GPU simulators (Isaac Lab); games | §4.1 |
| Critic-free policy gradient | **GRPO + RLVR** | Reasoning and coding models (DeepSeek-R1, Qwen3, DeepSWE); agentic RL; the 2026 default for verifiable tasks | §4.2 |
| Offline preference optimisation | **DPO** | Style, safety and helpfulness tuning without a reward model (Zephyr, Llama 3 rounds, Tülu); the cheapest post-training step | §4.3 |
| Off-policy actor-critic | **SAC** | Real robots and expensive simulators where every sample counts (GT Sophy's QR-SAC, manipulation, legged robots fine-tuned on hardware) | §4.4 |
| Offline RL | **IQL** | Learning from robot datasets and logs without touching the robot; recommenders and industrial control from logs; the basis of advantage-weighted SFT for LLMs | §4.5 |
| Model-based / planning | AlphaZero (brief) | Games, algorithm discovery (AlphaDev); the expert-iteration idea inside R1's pipeline; test-time search over LLM outputs | §4.6 |

**Each full section has the same shape:** the idea and when to use it; the algorithm as pseudocode in the three phases of §2.1; hyperparameters (typical real-world values next to the ones used here); the complete code; its real output and how to read it; what matters; how to scale it to real problems; and the doubts asked about it, answered.

**One task, so the algorithms can be compared.** The task is the §2.2 board: reach (6,6), −1 per move. Where a family needs something the board lacks, it gets the closest variant:

| Environment | Used by | Why |
|---|---|---|
| `GridEnv` — the board, 4 moves, obs = `(row/6, col/6)` | DQN, IQL | The baseline task; the network must generalise across cells |
| `VecGridEnv` — 16 boards stepped together as tensors | PPO | On-policy methods want many parallel environments |
| `rollout_paths` — start cell = **prompt**, moves = **tokens** | GRPO, DPO | The LLM methods need "prompt → completion" structure |
| `PointEnv` — `(x, y) ∈ [0,6]²`, action `(dx, dy) ∈ [−1,1]²` | SAC | Continuous actions |
| `TicTacToe` | AlphaZero | Planning with self-play needs a two-player game with known rules |

Every program trains on CPU in about a minute or less; the only dependency is `pip install torch`. All ran with seed 0; the outputs printed below are real.

**The shared file, `code/rl/envs.py`:**

```python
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
```

## 4.1 PPO — Policy Gradient with a Critic (LLMs and robotics)

**Idea.** The **policy gradient theorem** lets you differentiate expected return without differentiating the environment:

```
  ∇_θ J(θ) = E_τ [ Σ_t ∇_θ log π_θ(a_t | s_t) · Â_t ]
```

Read it as weighted maximum likelihood on your own samples: raise the log-probability of actions whose advantage was positive. **REINFORCE** is this with `Â = G_t − b` (Monte Carlo return minus a baseline), one gradient step per batch, then the batch is discarded. It works, and it is the core of RLOO and of YouTube's recommender (§14.9), but it is high-variance and step-size fragile: one over-large update wrecks the policy, and the next batch is collected by the wrecked policy.

**PPO** adds three things: a **critic** `V_ψ` so advantages come from GAE (low variance, learns from single steps); the **clipped importance ratio** so each batch can be reused for K epochs without the policy drifting far from the one that collected it; **many parallel environments** so batches are large and cheap.

**Use it when** simulation is cheap and parallel: games, robotics in GPU simulators, and classic RLHF. It is the default for discrete and continuous actions alike.

### 4.1.1 Algorithm

```
INITIALISE   actor π_θ, critic V_ψ;  N parallel environments;  s ← reset all

for iteration = 1 … I:
    ── PHASE 1: DATA (on-policy) ───────────────────────────────────────────────
    for t = 1 … T:                                          N × T transitions
        a ~ π_θ(· | s);  store s, a, log π_old(a|s) (= current log-prob), V_ψ(s)
        s', r, terminated, truncated ← envs.step(a)          (auto-reset)
        if truncated:  r ← r + γ V_ψ(s_final)                time-out: the future still had value
        store r, done;  s ← s'
    GAE, backwards in time:  δ_t = r_t + γ V(s_{t+1})(1 − done_t) − V(s_t)
                             Â_t = δ_t + γλ (1 − done_t) Â_{t+1};   R_t = Â_t + V(s_t)
    ── PHASE 2: TRAINING — K epochs over the same batch ────────────────────────
    for each shuffled minibatch:
        ρ    = π_θ(a|s) / π_old(a|s);   Â ← normalised within the minibatch
        loss = − min(ρ Â, clip(ρ, 1−ε, 1+ε) Â)  +  c_v (V_ψ(s) − R)²  −  c_e · entropy
        gradient step on θ, ψ (clip the global grad norm)
    DISCARD the batch

PHASE 3: INFERENCE   actor only: sample, argmax, or the Gaussian mean. The critic is thrown away.
```

### 4.1.2 Hyperparameters

| | Typical (CleanRL / SB3) | Here |
|---|---|---|
| Parallel envs × steps | 8 × 128 (Atari), 4,096 × 24 (Isaac Lab) | 16 × 64 = 1,024 |
| Epochs K, minibatches | 4–10, 4–32 | 4, 4 × 256 |
| lr | 2.5e-4 – 3e-4, often annealed | 3e-4 |
| γ, λ | 0.99, 0.95 | 0.99, 0.95 |
| Clip ε | 0.2 | 0.2 |
| Value coef, entropy coef | 0.5, 0–0.01 | 0.5, 0.01 |
| Max grad norm | 0.5 | 0.5 |

### 4.1.3 Code — `code/rl/ppo.py`

```python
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
```

### 4.1.4 Output (seed 0, 5 s)

```
iter  10  avg return   -9.7  value loss 11.263  clip frac 0.06
iter  20  avg return   -7.3  value loss 3.176  clip frac 0.00
iter  30  avg return   -6.4  value loss 0.225  clip frac 0.02
iter  60  avg return   -6.2  value loss 0.026  clip frac 0.09
→ ↓ ↓ ↓ ↓ ↓ ↓
→ → ↓ ↓ ↓ ↓ ↓
→ → → ↓ ↓ ↓ ↓
→ → → → ↓ ↓ ↓
→ → → → → ↓ ↓
→ → → → → → ↓
→ → → → → → G
reached the goal from 48/48 start cells; by a shortest path from 48/48
```

- **Value loss** falls from 11 to 0.03: the critic has learned `V(s)`, so the advantages become accurate.
- **Clip fraction** is the share of samples whose ratio left [0.8, 1.2]. Near 0 means small, safe updates; a sustained value above about 0.3 means the steps are too large.
- PPO used 61k environment steps, but they arrived 16 at a time and the whole run took 5 seconds. Cheap parallel simulation is the regime PPO is built for.

### 4.1.5 What matters

- **Time-outs:** fold `γ V(s_final)` into the reward before treating the step as an episode end. The PPO version of DQN's `terminated`-only rule.
- **Normalise advantages per minibatch**, or the reward scale sets the effective learning rate.
- **K epochs is the gain over REINFORCE**, and the clip is what makes reuse safe.
- Read *The 37 Implementation Details of PPO* (§17) before scaling up: orthogonal initialisation, learning-rate annealing and observation normalisation all matter on harder tasks.

### 4.1.6 Scaling up

Robotics: Isaac Lab with RSL-RL runs 4,096 robots on one GPU (§14.5). Games: CleanRL's `ppo_atari.py`. LLMs: TRL's PPO trainer, where the environment is the prompt set plus a reward model, the critic is a second LLM, and a KL-to-reference penalty is added to the reward (`04` §5).

### 4.1.7 Doubts, answered

**How does the critic know a step went better than expected?** It does not know anything on its own. It is a network `V_ψ(s)` trained by ordinary regression to predict the return from each state, and "better than expected" is the gap between its prediction and what then happened. Before the turn it predicts `V(s_t)`; after the turn it predicts `V(s_{t+1})`; the surprise is the TD error:

```
δ_t = r_{t+1} + γ V(s_{t+1}) − V(s_t)
```

On the board, 5 moves from the goal a trained critic says −5. Move toward the goal: `−1 + (−4) − (−5) = 0`, as expected. Move away: `−1 + (−6) − (−5) = −2`, worse than expected. Into a wall: `−1 + (−5) − (−5) = −1`, also worse. No waiting for the episode to end. GAE sums these surprises over the next few steps with decay `(γλ)^k` so one noisy step does not dominate. *Analogy:* the navigator has driven these streets enough to say "this spot should be 12 minutes out"; you turn, and they say "now you are 14 out", and you know at once the turn was bad.

**How does the critic learn its predictions?** After each rollout the target is `R_t = Â_t + V(s_t)` and the loss is `(V_ψ(s_t) − R_t)²`, the `v_loss` term in the code. At the start the critic is random, so its "expectations" are nonsense and the advantages are noise. That is why the §4.1.4 log shows value loss falling from 11 to 0.03 *before* the policy becomes reliable: the actor only gets a useful signal once the critic has learned the geography. The critic can learn faster than the actor because its job is plain supervised regression and it does not need to know which action is best, only how far each spot is from the goal.

**So the policy network learns the action distribution and the value network propagates reward?** Yes. The value network *carries* reward backward through time (via bootstrapping) and turns one delayed reward into a per-step signal; the policy network *consumes* that signal and shifts probability toward actions with positive advantage. The critic needs to know nothing about which action is best, only the geography; the actor needs to know nothing about distances, only "more of this, less of that". That separation is why actor-critic exists: the critic solves the easy supervised problem, which lets the actor solve the hard one from dense feedback. Propagation of reward through time is needed in every RL method; it is done either by a value function (DQN, PPO, SAC, IQL) or by waiting for the episode to end and using the actual return (REINFORCE, GRPO). The policy is represented separately only when actions are too many or continuous to argmax over (§6).

## 4.2 GRPO + RLVR — Critic-Free Policy Gradient (LLMs)

**Two terms, two things.** **RLVR** (RL with Verifiable Rewards) is *where the reward comes from*: a program that checks the output (does the answer match? do the tests pass?) instead of a learned reward model. **GRPO** (Group Relative Policy Optimization, DeepSeek 2024) is *how the policy is updated*: PPO with the critic deleted. The baseline for each answer is the mean reward of a *group* of answers to the same prompt. DeepSeek-R1 (§14.11) is the two together.

**Why delete the critic?** For an LLM the critic is a second model as large as the policy, and a hard learning problem (one reward at the end of thousands of tokens). Sampling G answers per prompt and comparing them gives a baseline that is never *wrong*, only noisy, and the comparison between siblings carries the signal. The trade is G× the generation cost, which is why GRPO belongs to the era of fast inference engines (vLLM, prefix caching: the G answers share a prompt).

**A worked group.**

```
  prompt A — 5 answers, 3 correct:   r = [1, 0, 1, 0, 1]   mean 0.6, std 0.49
           Â = [+0.82, −1.22, +0.82, −1.22, +0.82]

  prompt B — 5 answers, 1 correct:   r = [0, 0, 1, 0, 0]   mean 0.2, std 0.40
           Â = [−0.50, −0.50, +2.00, −0.50, −0.50]     ← a rare success gets the biggest push

  prompt C — all correct or all wrong:   std = 0  →  every Â = 0  →  no signal
```

Prompt B is the mechanism behind "reasoning emerges from RL": on hard prompts the rare correct answer is usually the one that reasoned longer, and it gets the strongest update. Prompt C is the operational headache: prompts the model always or never solves teach nothing, so the data must be kept in the band where it *sometimes* succeeds (§9).

**Task here.** The board posed exactly like an LLM task: prompt = a start cell; completion = up to 16 move tokens generated one at a time; verifier = a program that returns 1 if the moves reach (6,6) within shortest distance + 2, else 0; group = 8 completions per prompt.

### 4.2.1 Algorithm

```
INITIALISE   π_θ (the "LLM");   π_ref ← frozen copy

for iteration = 1 … I:
    ── PHASE 1: DATA (on-policy) ───────────────────────────────────────────────
    draw B prompts;  for each, generate G completions with π_θ at temperature 1   (no gradients, like vLLM)
    r_i ← verifier(prompt, completion_i)                    0 or 1, a program, no reward model
    per prompt:  Â_i = (r_i − mean(r)) / std(r)              the same Â_i for every token of completion i
    drop groups with std = 0                                 (DAPO's dynamic sampling)
    store the tokens, log π_old(token), log π_ref(token)
    ── PHASE 2: TRAINING — μ gradient steps on the batch ───────────────────────
    ρ_t  = π_θ(token_t) / π_old(token_t)
    KL_t = π_ref/π_θ − log(π_ref/π_θ) − 1                    the "k3" estimator: ≥ 0, low variance
    loss = − Σ_tokens [ min(ρ_t Â, clip(ρ_t, 1−ε, 1+ε) Â) − β KL_t ] / (number of tokens)
    every R iterations:  π_ref ← π_θ                         (R1: every 400 steps)

PHASE 3: INFERENCE   π_θ alone; decode greedily or by sampling. The verifier is not needed.
```

Compared with PPO only two things change: the advantage comes from the group instead of a critic + GAE, and the KL is a term in the loss instead of being folded into the reward.

### 4.2.2 Hyperparameters

| | Typical for a 7B LLM (§9.2) | Here |
|---|---|---|
| Prompts per step B | 64–512 | 32 |
| Group size G | 8–16 | 8 |
| lr | 1e-6 | 1e-3 (tiny network) |
| Clip ε | 0.2 (clip-high 0.28) | 0.2 |
| β (KL) | 0 – 1e-3 | 0.01 |
| Max tokens | 4k–32k | 16 |
| Gradient steps per batch μ | 1–4 | 2 |
| Reference reset | every few hundred steps, or never | every 50 iterations |

### 4.2.3 Code — `code/rl/grpo.py`

```python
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
```

### 4.2.4 Output (seed 0, 3 s)

```
iter   1  pass rate 0.05  zero-variance groups 0.84  mean length (solved)  5.3
iter  15  pass rate 0.50  zero-variance groups 0.03  mean length (solved)  9.9
iter  30  pass rate 0.76  zero-variance groups 0.22  mean length (solved)  7.7
iter  45  pass rate 0.94  zero-variance groups 0.59  mean length (solved)  6.6
iter  60  pass rate 0.99  zero-variance groups 0.91  mean length (solved)  6.3
iter  90  pass rate 1.00  zero-variance groups 1.00  mean length (solved)  5.5
iter 150  pass rate 1.00  zero-variance groups 1.00  mean length (solved)  6.2
→ ↓ ↓ ↓ ↓ ↓ ↓
→ → ↓ ↓ ↓ ↓ ↓
→ → → ↓ ↓ ↓ ↓
→ → → → ↓ ↓ ↓
→ → → → → ↓ ↓
→ → → → → → ↓
→ → → → → → G
reached the goal from 48/48 start cells; by a shortest path from 48/48
```

This log is the whole RLVR story in miniature:
- **Iteration 1:** 5% of completions pass, and 84% of groups have zero variance (all 8 failed) and contribute no gradient. Learning comes only from the prompts near the goal where some completions passed; those rare successes get large positive advantages.
- **Iterations 15–45:** most groups are mixed, so nearly every prompt teaches something. The skill spreads from near cells to far ones because the network generalises. The curriculum emerges without being designed.
- **Iteration 90 on:** every group passes, the zero-variance fraction is 1.00, and **learning has stopped**. In a real run this is the cue to bring in harder prompts: the dataset must move with the model.

### 4.2.5 What matters

- **One trainable network, no reward model.** Compare PPO's two networks.
- **Generation runs without gradients; log-probs are recomputed for training.** In a real system those come from different code (vLLM vs the trainer) and drift apart: the training–inference mismatch, fixed with importance-sampling correction (§9.3).
- **μ = 2 steps makes the second step slightly off-policy.** The ratio and clip are what keep that safe, and they are the only reason GRPO keeps PPO's machinery.
- **Token-level averaging** (divide by all real tokens in the batch) is DAPO's choice and TRL's default. DeepSeek's original averaged per completion first, which under-weights long wrong answers.
- **The rewards DeepSeek used:** accuracy (final answer matches / tests pass) and format (reasoning inside `<think>`) for R1-Zero and R1; a language-consistency reward in R1; preference reward models only in the last 400 of 1,700 steps, to limit hacking.

**The family.** Each variant changes the advantage (phase 1) or the loss (phase 2):

| Method | Changes | Fixes |
|---|---|---|
| **RLOO** | Baseline = mean of the *other* G−1 answers; no std division | PPO overkill for RLHF |
| **REINFORCE++** | Normalise advantages across the whole batch, not per prompt | Per-prompt normalisation overfits |
| **Dr. GRPO** | Remove the std division and the per-answer length averaging | Length bias inflating wrong answers |
| **DAPO** | Drop all-same groups; asymmetric clip (clip-higher, 0.28); token-level averaging; no KL; soft overlong penalty | Entropy collapse, wasted batches, length bias, truncation noise |
| **GSPO** (Qwen) | One importance ratio per *answer* instead of per token | Token-ratio noise; MoE instability |
| **CISPO** (MiniMax) | Clip the importance *weight* but keep every token's gradient | Clipped tokens (often the rare "reflection" tokens) lose all gradient |
| **DeepSeek-V3.2** (Dec 2025) | Unbiased KL estimate; mask drifted negative-advantage answers; replay the sampling-time MoE routing; same top-p mask in training | Off-policy drift, routing mismatch |

### 4.2.6 Scaling up

Swap `PolicyLM` for a pretrained LLM, `rollout_paths` for vLLM generation, and `verifier` for an answer checker or a sandboxed test runner. TRL's `GRPOTrainer` does exactly this (§9.4); verl does it at multi-node scale.

### 4.2.7 Doubts, answered

**There is no critic, so no per-step feedback. At the end, if a completion reached the goal, GRPO raises the probability of the whole action sequence?** Almost, with two refinements that explain why it still works.

*It is relative, not absolute.* GRPO raises the probability of sequences that did **better than their siblings** and lowers the ones that did worse: `Â_i = (r_i − mean_group) / std_group`, the same number on every token of completion i. Three of eight reach the goal: those three get every token pushed up, the other five every token pushed down. Eight of eight reach the goal: advantage 0 for all, nothing changes despite the success. That is why the §4.2.4 log stops learning once every group passes.

*Credit inside a sequence is uniform, and averaging fixes that.* A winning completion that made one wasteful move still has that move pushed up along with the good ones; GRPO cannot tell which token deserved the reward. It gets away with this statistically: across many samples a wasteful move appears in losing completions about as often as in winning ones, so its net push cancels, while a move that is consistently part of success gets a consistent positive push. That averaging is what the critic would have provided per step, bought with many samples instead (the Monte Carlo end of §1.7), and it is why G and the batch are large. *Analogy:* eight drives from the same start with only a stopwatch; a pointless detour that shows up in both fast and slow trips cancels out, while the turn every fast trip shares gets reinforced.

*What substitutes for immediate feedback.* Generalisation across prompts: starts near the goal produce mixed groups first, the policy learns the last few moves, and shared weights carry that to farther starts (the §4.2.4 log shows the skill spreading outward). For an LLM the pretrained prior already makes most tokens sensible, so the sequence-level signal only has to tip a few decisions. And the clip bounds every token's step, so a wrong attribution in one batch cannot do much damage before the next batch's averaging corrects it. When averaging is not enough, as in long multi-turn agents, GiGPO puts step-level structure back by grouping actions taken from identical intermediate states (§14.12).

## 4.3 DPO — Offline Preference Optimisation (LLMs)

**Idea.** Learn from **pairs of responses where one is preferred**, with no reward model and no rollouts during training. DPO's insight is that the RLHF objective (maximise reward minus β·KL to a reference) has a closed-form optimal policy, so the *implicit reward* of a response is `β (log π_θ(y|x) − log π_ref(y|x))`. Plug that into a Bradley–Terry preference model and the result is a supervised loss on fixed pairs: push the chosen response up and the rejected one down, both measured relative to the reference.

**Use it when** you have preference data and no verifier: style, tone, safety, helpfulness. When a verifier exists, on-policy RL (§4.2) is stronger. **Iterative DPO** (sample fresh pairs from the improved model each round, as in Llama 3's post-training) closes much of the gap.

**Task here.** The same "prompt → move tokens" setup as GRPO. The "SFT model" prefers right and down only slightly, identically in every cell. Each round, two completions per prompt are sampled from the current reference, a labeller prefers the one that ends closer to the goal (shorter if both arrive), and DPO trains on those pairs.

### 4.3.1 Algorithm

```
INITIALISE   π_θ ← SFT model

for round = 1 … R:                                          R = 1 is plain DPO; R > 1 is iterative DPO
    π_ref ← frozen copy of π_θ
    ── PHASE 1: DATA (offline, before training) ────────────────────────────────
    for each prompt x:  sample y_A, y_B from π_ref;  the labeller picks the winner y_w and loser y_l
    precompute log π_ref(y_w|x), log π_ref(y_l|x)           once: the reference never changes in a round
    ── PHASE 2: TRAINING (no rollouts) ─────────────────────────────────────────
    for a few epochs over the pairs:
        m    = β [ (log π_θ(y_w|x) − log π_ref(y_w|x)) − (log π_θ(y_l|x) − log π_ref(y_l|x)) ]
        loss = − log σ(m)                                   log π(y|x) = Σ_tokens log π(token | prefix)

PHASE 3: INFERENCE   π_θ alone
```

### 4.3.2 Hyperparameters

| | Typical for LLMs | Here |
|---|---|---|
| β | 0.1 (0.01–0.5) | **1.0**: 0.1–0.3 collapsed on this task (§4.3.5) |
| lr | 5e-7 – 5e-6 | 1e-3 (tiny network) |
| Epochs per round | 1–3 | 3 |
| Pairs | 10k–1M | ~3,000 per round |
| Rounds | 1, or 3–6 for iterative DPO | 3 |

### 4.3.3 Code — `code/rl/dpo.py`

```python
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
```

### 4.3.4 Output (seed 0, 2 s)

```
round 1: 3592 pairs  preference accuracy 0.88  →  sampled: reaches goal 84%, extra moves 3.6
round 2: 3541 pairs  preference accuracy 0.84  →  sampled: reaches goal 99%, extra moves 1.2
round 3: 2882 pairs  preference accuracy 0.83  →  sampled: reaches goal 100%, extra moves 0.4

for comparison, the SFT model: reaches goal 19%, extra moves 5.3

Greedy policy after iterative DPO:
→ ↓ ↓ ↓ ↓ ↓ ↓
→ → ↓ ↓ ↓ ↓ ↓
→ → → ↓ ↓ ↓ ↓
→ → → → ↓ ↓ ↓
→ → → → → ↓ ↓
→ → → → → → ↓
→ → → → → → G
reached the goal from 48/48 start cells; by a shortest path from 48/48
```

- **The SFT model reaches the goal 19% of the time; after one round 84%, after three 100%** with almost no wasted moves. No reward model, no verifier, no rollouts during training.
- **Round 1 alone is not enough.** It learned the coarse rule "never move left or up", the same in every cell. Rounds 2 and 3 sample pairs from the improved model, whose completions differ in finer ways, and those pairs teach the state-specific details.

### 4.3.5 What matters

- **β collapse.** With β = 0.1–0.3 (the LLM default range), round 2 or 3 collapsed: sampled success fell from about 95% to under 20%. The policy pushed the rejected completions' probability toward zero and the mass landed somewhere unintended. β = 1.0 keeps the policy close enough to each round's reference. **Sweep β, and watch sampled quality, not the DPO loss**: the loss and preference accuracy looked fine during the collapse.
- **DPO is only as good as its pairs.** Pairs from a weak model reveal only coarse preferences, which is why production pipelines run several rounds with fresh pairs, or move to on-policy RL when a verifier exists.
- **Reference log-probs are computed once per round**, so training needs only the trainable model in memory.

### 4.3.6 Scaling up

TRL's `DPOTrainer` with an SFT model and a preference dataset (`04` §6). For iterative DPO: sample 2–4 responses per prompt from the current model, label them with humans, a reward model or an LLM judge, train, repeat.

## 4.4 SAC — Off-Policy Actor-Critic for Continuous Actions (robotics)

**Idea.** When actions are continuous (torques, steering) there is no `argmax_a`. SAC learns `Q(s,a)` with two critics and an **actor** that climbs Q by gradient ascent through the action, all from a replay buffer. It is **maximum-entropy RL**: the objective is `reward + α · entropy`, with the temperature α auto-tuned, so exploration is built into the policy rather than bolted on with ε. **Twin critics** (take the min) fight overestimation; **Polyak-averaged target critics** stabilise the bootstrap. TD3 is the deterministic cousin. Why the critic is Q rather than V is the §6 question about off-policy data: Q conditions on the action, so old transitions stay valid, and ∂Q/∂a tells the actor which way to move.

**Use it when** every sample is expensive: a real robot, a slow simulator. If simulation is cheap and parallel, PPO is simpler.

**Task here.** The continuous board: position `(x, y) ∈ [0,6]²`, action `(dx, dy) ∈ [−1,1]²`, reach within 0.5 of (6,6), −1 per step. Each axis moves at most 1 per step, so the optimum from an integer start is `max(6−x, 6−y)` steps: a diagonal (+1, +1) push.

### 4.4.1 Algorithm

```
INITIALISE   actor π_θ (tanh-Gaussian);  critics Q_1, Q_2;  targets Q_1', Q_2' ← copies;
             log α ← 0;   target entropy H̄ = −dim(A);   replay buffer D

for step = 1 … total_steps:
    ── PHASE 1: DATA (off-policy) ──────────────────────────────────────────────
    a ← uniform random for the first random_steps, else a ~ π_θ(· | s)
    s', r, terminated, truncated ← env.step(a);   D.add(s, a, r, s', terminated)
    s ← reset if terminated or truncated, else s'
    ── PHASE 2: TRAINING (one update per env step) ─────────────────────────────
    sample a minibatch from D;   a' ~ π_θ(· | s')
    y  = r + γ (1 − done) [ min(Q_1'(s',a'), Q_2'(s',a')) − α log π_θ(a'|s') ]     soft target
    critics:  minimise (Q_1(s,a) − y)² + (Q_2(s,a) − y)²
    actor:    ã ~ π_θ(·|s) (reparameterised);  minimise α log π_θ(ã|s) − min(Q_1(s,ã), Q_2(s,ã))
    α:        minimise − log α · (log π_θ(ã|s) + H̄)       raise α if entropy is too low, lower it if too high
    targets:  Q_i' ← τ Q_i + (1 − τ) Q_i'

PHASE 3: INFERENCE   actor only, deterministic:  a = tanh(mean)
```

### 4.4.2 Hyperparameters

| | Typical (SB3 / paper) | Here |
|---|---|---|
| Buffer | 1M | 100k |
| Batch | 256 | 256 |
| lr (all) | 3e-4 | 3e-4 |
| γ, τ | 0.99, 0.005 | 0.99, 0.005 |
| Random warm-up steps | 1k–10k | 1,000 |
| Updates per env step | 1 | 1 |
| Target entropy | −dim(A) | −2 |

### 4.4.3 Code — `code/rl/sac.py`

```python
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
```

### 4.4.4 Output (seed 0, 65 s)

```
step  3000  avg episode length  48.4  α 0.549
step  6000  avg episode length  17.2  α 0.227
step  9000  avg episode length   4.6  α 0.128
step 15000  avg episode length   4.5  α 0.058
action at (0,0): (+0.93, +0.93)   ← ideal (+1, +1)
48 starts: 47 optimal, 1 not;  total extra steps vs optimum: 1
```

- **Episode length** falls from 48 (wandering until the limit) to 4.5; the average optimum from a random start is about 4.
- **α falls** from 0.55 to 0.06: high while exploring, low once the critic knows what is good.
- **The action at (0,0) is (+0.93, +0.93)**: the diagonal push, learned as a continuous quantity. No argmax over a list could express it. That is why this family exists.

### 4.4.5 What matters

- **Off-policy reuse.** 15k environment steps against PPO's 61k on the simpler discrete board; each transition is reused about 256 times. That is the case for SAC whenever samples are expensive.
- **The tanh correction** in `Actor.forward`: squashing the Gaussian changes its density, and forgetting the `log(1 − a²)` term silently breaks the entropy term.
- **`done = terminated` only**, as in DQN.

### 4.4.6 Scaling up

Swap `PointEnv` for a MuJoCo or Gymnasium robotics task and scale the action to the environment's range. For real robots, add observation normalisation and run several gradient updates per real-world step. GT Sophy's QR-SAC replaces the MSE critic with a distributional one (§14.6).

### 4.4.7 Doubts, answered

**If the action is continuous, how can a critic rate it?** In DQN the Q-network takes the state and outputs one number per action, which only works for a short list. In SAC the critic takes **the state and the action together as input** and outputs one number: `Q(s,a) = net(concat[s, a])`, a 4-dimensional input on the board. Being a smooth function of a continuous input, it can rate *any* steering angle, including ones never tried, by interpolating between the ones it has seen. This also gives the actor its learning signal: because Q is differentiable in a, `∂Q/∂a` says "which direction should the action move to score higher?", and the actor loss `α log π(ã|s) − Q(s,ã)` is minimised by gradient descent through the action into the actor's weights (the reparameterisation trick). Gradient ascent on Q replaces argmax over Q. That is the whole reason this family exists.

**What is the "diary", and is it an expert that knows which action is best?** The diary is the replay buffer: a list of `(s, a, r, s', done)` transitions and nothing more. It contains no judgement. Each entry says only "I was here, I steered this way, I got this reward, I ended up there". The agent wrote it itself: 1,000 steps of uniformly random actions to start, then its own stochastic actions, with the entropy term keeping the steering varied so new angles keep getting tried. Old entries from every intermediate actor stay and are sampled uniformly. Nobody graded any of it.

**How does the critic turn an ungraded diary into ratings?** The same bootstrapping as §1.6. For each sampled entry, the target is `y = r + γ(1 − done)[min(Q₁', Q₂')(s', a') − α log π(a'|s')]` with `a'` drawn from the *current* actor at `s'`, and the loss is `(Q(s,a) − y)²`. Entries that reached the goal have the exact target `y = r`; they anchor the positions near the goal; entries that steered into those positions then get accurate targets, and so on backward. At (0,0), diary entries with a ≈ (+1,+1) landed closer to the goal, so their `V(s')` is higher, so their target is higher, so the critic learns that `Q((0,0), a)` rises as a approaches (+1,+1). The actor follows `∂Q/∂a` to (+0.93, +0.93), the §4.4.4 result.

**Why is the critic Q and not V, as in PPO?** Two reasons, both in §6. *Off-policy data:* `V^π(s)` averages over the actions π would take, so it is tied to one policy; a V regressed on a buffer of many old policies' actions would be the value of a mongrel of past behaviours. `Q(s,a)` conditions on the action instead of averaging over it, so "if you take this a in this s, what follows?" has the same answer regardless of who chose a, and every old transition stays valid; the current policy enters only through `a'` in the target, sampled fresh. *The action gradient:* V has no action input, so there is no `∂V/∂a` for a continuous actor to follow. SAC still has a V in spirit, `V(s) = E_a[Q(s,a) − α log π(a|s)]`, inside the target; it is computed from Q and a sampled action rather than learned, and the original 2018 paper's separate V network was dropped as redundant.

## 4.5 IQL — Offline RL (robotics and control from logs)

**Idea.** Learn a policy from a **fixed log** of past transitions with no new interaction. Plain Q-learning fails offline because its `max_a'` picks actions that never appear in the data, where Q is pure extrapolation and usually too optimistic. Every offline method is a way to stay close to the data. **IQL** (Implicit Q-Learning) never evaluates an unseen action: it fits `V(s)` to an upper **expectile** of `Q(s,a)` over the actions *in the data* (so V ≈ "the best action seen here"), regresses Q toward `r + γV(s')`, and extracts the policy by **advantage-weighted regression**: imitate the data, weighted toward its better actions. The KL-to-reference regularisers of LLM post-training are the same idea. Why IQL needs all three of Q, V and π when the other families manage with one or two is the last branch of §6.

**The baseline it must beat is behaviour cloning (BC):** supervised learning on the log's `(s, a)` pairs, which copies the *most common* action. BC is SFT for LLMs. DAgger fixes BC's compounding errors by letting the student drive and asking the expert to label the states it reaches; that is also how a privileged teacher is distilled into a deployable student in robotics (§14.5).

**Use it when** exploration is dangerous or expensive and you have logs: healthcare, cooling, recommenders, robot datasets.

**Task here.** The board from a log only. 90% of the episodes came from a bad policy that drifts up and left (80% of its moves), 10% from an expert. Neither BC nor IQL ever touches the environment during training.

### 4.5.1 Algorithm

```
INPUT        fixed dataset D = {(s, a, r, s', done)}        ── PHASE 1: DATA is collected once, before training
INITIALISE   Q_1, Q_2 and targets;   V_ψ;   π_φ

for step = 1 … total_steps:                                 ── PHASE 2: TRAINING
    sample a minibatch from D
    V:  q = min(Q_1', Q_2')(s, a)                           a = the action IN THE DATA, never argmax
        u = q − V(s);   w = τ if u > 0 else 1 − τ           (τ ≈ 0.7–0.9)
        V-loss = w · u²                                     τ > 0.5 → V(s) ≈ the best action seen in s
    Q:  Q-loss = (Q_i(s, a) − [r + γ (1 − done) V(s')])²    for i = 1, 2
    π:  weight = exp(β · (q − V(s)))  (clipped)
        π-loss = − weight · log π_φ(a | s)                   imitate the data, mostly its better actions
    Q_i' ← τ_polyak Q_i + (1 − τ_polyak) Q_i'

PHASE 3: INFERENCE   π_φ — after off-policy evaluation and a safety gate: it has never acted
```

### 4.5.2 Hyperparameters

| | IQL paper | Here |
|---|---|---|
| Expectile τ | 0.7 / 0.9 | 0.8 |
| β (advantage temperature) | 3 / 10 | 3 |
| lr, batch | 3e-4, 256 | 3e-4, 256 |
| Steps | 1M | 20k |
| Dataset | D4RL / Minari logs | 18k transitions, 400 episodes |

### 4.5.3 Code — `code/rl/iql.py`

```python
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
```

### 4.5.4 Output (seed 0, 60 s)

```
log: 18235 transitions;  action counts → 1935  ↓ 1898  ← 7137  ↑ 7265;  transitions that reach the goal: 40

Behaviour cloning (copies the log):
← ↑ ← ← ← ← ←
← ↑ ↑ ↑ ← ← ←
← ↑ ↑ ↑ ↑ ← ←
← ← ↑ ← ↑ ↑ ↓
← ← ← ← ← ↓ ↓
← ← ← ← ← → ↓
← ← ← ← → → G
reached the goal from 7/48 start cells; by a shortest path from 7/48

IQL (offline RL on the same log):
→ → → → ↓ ↓ ↓
→ → → ↓ ↓ ↓ ↓
→ → → ↓ ↓ ↓ ↓
→ → → → ↓ ↓ ↓
→ → → → → ↓ ↓
→ → → → → → ↓
→ → → → → → G
reached the goal from 48/48 start cells; by a shortest path from 48/48
```

- **Same data, opposite outcomes.** About 80% of logged moves are ← or ↑. BC copies the most common action and learns to walk away from the goal. IQL uses the *rewards* in the log to find the best action that appears in each cell. Only 40 transitions in the whole log reach the goal, and that was enough.

### 4.5.5 What matters

- **The expectile τ is the dial.** At 0.5, V is the average of the data's Q-values and the policy drifts back toward BC. Near 1, V approaches the best data action and the policy becomes greedier; too high and noise looks like opportunity.
- **Coverage is still required.** The good actions appear in the log everywhere (10% of the drifting policy's moves). If they never appeared somewhere, no offline method could recover them.
- **Before deploying any offline policy:** run off-policy evaluation, compare with BC on the same data, and A/B test behind a safety filter (§14.9).

### 4.5.6 Scaling up

d3rlpy or CORL on your logs. For LLMs, this family's ideas appear as advantage-weighted SFT and the KL-anchored losses of §4.3 and §4.2.

### 4.5.7 Doubts, answered

**This looks like SFT, not RL.** Half right, and the half that is right explains the name. The *final step* of IQL is weighted SFT: `−exp(β·A(s,a)) · log π(a|s)` on the data's own pairs, and with β = 0 it is exactly behaviour cloning. What makes it RL is where the weights come from. BC weights every logged action equally and so copies the majority behaviour: 7 of 48 on the §4.5.4 log. IQL first spends its 20,000 steps bootstrapping (`Q(s,a) ← r + γV(s')`, `V(s) ← upper expectile of in-data Q`), during which the 40 transitions that reach the goal act as anchors and value flows back along chains of logged transitions. The chains can be **stitched** from different episodes: a wandering episode that passed through cell X and an expert episode that went from X to the goal together tell IQL that X is close to the goal, although no single episode shows the good route. That is credit assignment across time using reward, the defining feature of RL. SFT has no notion of consequence; it can only reproduce.

| | BC (SFT) | IQL |
|---|---|---|
| Uses the reward column | no | yes |
| Uses `s'` (what happened next) | no | yes, in the Bellman backup |
| Can combine pieces of different episodes | no | yes (stitching) |
| Can beat the best episode in the data | no | yes, if the pieces exist |
| Can invent an action not in the data | no | no, by design |
| Final policy fit | cross-entropy | advantage-weighted cross-entropy |

So IQL = **RL to decide which logged actions were good, then SFT weighted by that decision.** "Offline" means no interaction during training, not no RL. The LLM world has the same ladder: plain SFT is BC; rejection-sampling fine-tuning is BC with a 0/1 advantage weight; advantage-weighted SFT is IQL's policy step; once the model generates and is scored during training, you are at GRPO.

**So it does pure RL for 20,000 steps, then SFT, using the learned action probabilities as weights?** Two corrections. *The weight is the advantage, not a probability:* `exp(β·A)`, with A = Q − V both learned from rewards; an action that did much better than the typical one in its state gets weight `e^{3·2} ≈ 400`, a typical one gets 1, a bad one near 0. *In the code the parts run interleaved, not in sequence:* every step does all three updates on the same minibatch. But the sequential picture is also correct, because **the policy never feeds back into the values**. In SAC the target uses `a' ~ π`, so values and policy are coupled; in IQL the Q and V updates only ever touch actions that are in the data and never consult π:

```
   data (s, a, r, s')  ──►  Q, V  ──►  A = Q − V  ──►  weights  ──►  π
                                            ▲
                               π never influences anything to its left
```

You could run 20,000 steps of pure value learning with the policy loss deleted, then weighted SFT with Q and V frozen, and get the same policy. Interleaving is a convenience. This one-way structure is also why IQL is stable offline: nothing is ever evaluated that was not actually tried.

**Why three networks, when every other family manages with one or two?** Because offline, none of the usual shortcuts for computing the missing one is allowed. DQN computes `V = max_a Q` by looking at all actions, but offline that max ranges over actions never taken at s', where Q is extrapolation. SAC computes V by sampling `a' ~ π`, but π puts probability on unseen actions too, and then policy and critic feed each other's errors. Using the log's own next action (SARSA) is safe but evaluates the *behaviour* policy, the drifting one, so V would be the value of wandering. What IQL wants is "the best action among those actually tried at s'", and there is no formula for that from Q alone, because Q does not know which actions are in the data. So V is learned separately with the expectile loss over logged pairs. At a cell where the log holds ← and ↑ many times and → a few, with `Q(→) = −6, Q(←) = Q(↑) = −8`: the mean is −7.7 (too pessimistic), the max over all four actions includes a never-tried ↓ (a guess), and the τ = 0.8 expectile is about −6.3, near the best action that was actually tried. Then `A(→) = +0.3`, `A(←) = −1.7`, weights 2.5 and 0.006, and the policy prefers →. The full decision procedure for which of π, Q, V to learn is §6.

## 4.6 AlphaZero — Model-Based Planning with Self-Play, briefly

**Idea.** When the environment's rules are known, the agent can **search** before it acts. MCTS (Monte Carlo Tree Search) plus a network `f_θ(s) → (p, v)` is stronger than the network alone. So train the network to predict the *search's* move distribution and the game's outcome; the network gets better, which makes the search better, which produces better targets. This loop, **expert iteration**, reappears in LLM training as rejection sampling plus SFT (R1 stage 3, §14.11).

**Relatives.** MuZero learns the rules too (a latent dynamics model) and runs the same search inside it. DreamerV3 learns a world model and trains the actor-critic entirely inside imagined rollouts. All three keep a model at run time, which is what separates this family from the others.

**Use it when** you have a simulator or exact rules, a discrete action space, and a problem where looking ahead pays: games, combinatorial search, algorithm discovery (§14.8).

**Task here.** Tic-tac-toe. The rules are given; MCTS is a fixed procedure; only `f_θ` learns.

### 4.6.1 Algorithm

```
INITIALISE   network f_θ;   buffer B

for iteration = 1 … I:
    ── PHASE 1: DATA (self-play) ───────────────────────────────────────────────
    repeat for G games:
        board ← empty
        until the game ends:
            counts ← MCTS(board, f_θ, S simulations, Dirichlet noise at the root)
            π_MCTS ← counts / Σ counts                         the search's improved policy
            store (board, π_MCTS)
            move ← sample from counts (first few moves) or the most visited (afterwards)
        z ← final result;  label each stored position with z from the view of its player to move
        B ← B + positions                                       (keep the most recent)
    ── PHASE 2: TRAINING ───────────────────────────────────────────────────────
    sample (board, π_MCTS, z) from B
    loss = (z − v)²  −  π_MCTS · log p  +  c ‖θ‖²               predict the result; imitate the search

MCTS(board, f_θ, S):   one simulation =
    SELECT    from the root, repeatedly pick the child maximising  Q + c · P · √N_parent / (1 + N_child)
    EXPAND    at a new leaf, call f_θ once: priors P for its children, value v      (no random rollouts)
    BACKUP    add v along the path, flipping its sign at every level (players alternate)

PHASE 3: INFERENCE   MCTS with the trained f_θ; play the most-visited move. More simulations → stronger.
```

### 4.6.2 Code

The full program is [`code/rl/alphazero.py`](code/rl/alphazero.py), ~200 lines in the same three-phase layout as the others: the network `f_θ(board) → (p, v)`, MCTS with the PUCT rule, self-play, training, and a minimax oracle used only for evaluation. It runs 50 simulations per move and 40 iterations × 30 self-play games, against AlphaZero's 800 simulations and ~44M games.

### 4.6.3 Output (seed 0, 31 s)

```
iter  5  positions in buffer  1199  loss 1.546
iter 20  positions in buffer  5000  loss 0.957
iter 40  positions in buffer  5000  loss 0.798
AlphaZero (X) vs random  (O), 100 games:  X wins / draws / O wins = (99, 1, 0)
random  (X) vs AlphaZero (O), 100 games:  X wins / draws / O wins = (0, 7, 93)
AlphaZero vs perfect play, both sides: (0, 1, 0) (0, 1, 0)
network's value of the empty board: +0.12   (true value 0: perfect play is a draw)
```

- **It never loses**, and against perfect minimax play it draws from both sides, which is the best possible result in tic-tac-toe. No human games, no hand-written strategy.
- **The loss does not go to 0** because the targets keep moving: the search keeps improving `π_MCTS` as the network improves. That is expert iteration.

### 4.6.4 What matters, and scaling up

- **The sign flip in backup.** Every node stores value from the view of the player who moved *into* it. Getting this wrong makes the search help the opponent; it is the most common AlphaZero bug.
- **Canonical boards:** the network always sees "my stones = +1", so one network plays both sides.
- **Root noise and early-move temperature** make self-play games diverse. Without them every game is identical.
- **Inference uses search too.** The raw network's `argmax p` alone is weaker.

A ResNet over board planes, symmetry augmentation and batched leaf evaluation (LightZero in PyTorch, `mctx` in JAX). No rules available → MuZero. Single-player "games" such as AlphaDev's assembly programs and AlphaTensor's tensor decompositions use this same loop (§14.8).

### 4.6.5 Doubts, answered

**With a map, does AlphaZero iterate every trajectory, count how many reach the goal, and assign probabilities and values from that percentage?** That describes the *original* MCTS of 2006 and part of AlphaGo 2016. AlphaZero changes three of those four points, and the changes are what let it work on games too large to enumerate.

- *It does not iterate all trajectories.* Tic-tac-toe has about 255,000 distinct games, chess about 10^120. AlphaZero runs a fixed budget of simulations per move (50 here, 800 in the paper) and spends them **selectively** by the PUCT rule `Q + c·P·√N_parent/(1+N_child)`: the first term favours moves that have looked good so far, the second favours moves the network's prior likes and that have been visited rarely. The tree is deep along promising lines and shallow elsewhere.
- *No trajectory is played to the end during search.* Original MCTS evaluated a leaf by playing random moves until the game finished and counting the result, which is the "percentage that reached the goal". AlphaZero replaces that with **one network call**: at a new leaf, `f_θ(board) → (p, v)`, and `v` is the estimated outcome. The only trajectories that run to the end are the self-play games themselves.
- *The move probabilities come from visit counts, not success rate.* `π_MCTS(a) = N(a)/ΣN`. Visits concentrate on moves whose backed-up Q stayed high under scrutiny, so this correlates with success, but it measures where the search chose to spend its budget, which is more robust than a win percentage from a handful of samples.
- *The value head is trained on real outcomes, not search statistics.* `v` is regressed toward `z`, the result of the full self-play game the position came from; `p` toward `π_MCTS`. During search the network's P and v are *used*; during training they are the *targets'* students.

What is right in the description: within the tree, each node's Q *is* a running average of the leaf values below it, so "high average outcome → more visits → higher probability" is the right intuition for how the search behaves. For a tiny game you could enumerate everything, which is what `perfect_value` in the code does as the ground truth. AlphaZero is the approximation you reach for when minimax is impossible. One two-player detail: there is no "goal"; the leaf value is the expected result for the player to move, and it flips sign at every level during backup.

---

# Module 5 — The Families Compared: Differences and When to Use Which

# 5. Same Board, Seven Answers

## 5.1 Side by side, measured

All programs ran on the same CPU with seed 0. All but AlphaZero solve the same board.

| Family | Algorithm | Trains | Scaffolding (discarded at inference) | Data used | Talks to the env during training? | Wall-clock | Result |
|---|---|---|---|---|---|---|---|
| Value-based | DQN | Q | target Q, replay buffer | 30k env steps, each reused ~64× | yes | 25 s | 48/48 shortest |
| Policy gradient + critic | PPO | π, V | π_old log-probs | 61k env steps, 16 at a time, each used 4× | yes | 5 s | 48/48 shortest |
| Critic-free (LLM) | GRPO + RLVR | π | π_old log-probs, π_ref, verifier | 38k completions | yes (generate + verify) | 3 s | 48/48 shortest |
| Off-policy actor-critic | SAC | π, Q₁, Q₂, α | target Q's, replay buffer | 15k env steps, continuous | yes | 65 s | 47/48 optimal |
| Planning | AlphaZero | f = (p, v) | rules; MCTS is kept at inference | 1,200 self-play games | yes (self-play) | 31 s | never loses; draws perfect play |
| Offline RL | IQL | Q, V, π | target Q | 18k logged transitions, 0 env steps | **no** | 60 s | 48/48 (BC on the same log: 7/48) |
| Preference | Iterative DPO | π | π_ref | ~10k pairs over 3 rounds | **no** | 2 s | sampled success 19% → 100% |

- **On-policy methods** (PPO, GRPO) use the most samples but are the fastest when samples are cheap and parallel.
- **Off-policy methods** (DQN, SAC) use the fewest environment steps because they reuse each one many times.
- **Offline methods** (IQL, DPO) use no environment at all; what they can learn depends on what is in the data.
- **AlphaZero** spends its compute on search rather than on more samples.

That is the trade map of §5.4, measured.

## 5.2 The differences that matter

The §5.1 table is one run each. These are the structural differences behind it, the ones that decide which family fits a problem.

| Difference | Families on each side | Consequence |
|---|---|---|
| **Learns Q, or learns π?** | Q: DQN, (SAC, IQL learn both). π: PPO, GRPO, DPO | Q needs `argmax_a`: fine for 4 or 18 actions, impossible for torques or token sequences. π can output any action but needs an advantage signal from somewhere |
| **Where the advantage comes from** | A V critic + GAE (PPO); the group mean (GRPO); `Q − V` on logged actions (IQL); ∂Q/∂a (SAC); the pair itself (DPO) | Critic = per-step feedback, extra network, extra instability. Group = no critic, G× the generation cost, no signal when all samples tie |
| **On-policy or off-policy data** | On: PPO, GRPO (fresh rollouts, used K times, discarded). Off: DQN, SAC (a buffer, each sample reused ~100×). Offline: IQL, DPO (a fixed set) | On-policy spends samples and is stable; off-policy saves samples and needs target networks and twin critics; offline needs no environment and cannot try anything new |
| **Talks to the environment during training** | Yes: DQN, PPO, GRPO, SAC, AlphaZero. No: IQL, DPO | If exploration is dangerous or impossible (a hospital, a production recommender, logged robot data), only the "no" column applies |
| **Feedback granularity** | Per step: DQN, PPO, SAC, IQL. Per episode: GRPO, DPO | Per-episode methods rely on many samples and on a prior that already makes most steps sensible (an LLM). For 20,000-step horizons they need help: a critic or step-level grouping |
| **Needs a model of the environment** | Only AlphaZero (given) and MuZero/Dreamer (learned) | With exact rules and a discrete action set, search beats any reactive policy; without them, this family does not apply |
| **What ships** | A Q-net (DQN); a policy alone (PPO, GRPO, DPO, SAC, IQL); a policy + search (AlphaZero) | Inference cost: one forward pass for everyone except planning |
| **The failure you will meet first** | DQN: `done` set on truncation. PPO: steps too large (watch clip fraction). GRPO: all-same groups, entropy collapse. DPO: β too small, the policy drifts. SAC: the tanh density correction forgotten. IQL: no coverage of the good action in the log. AlphaZero: the sign flip in backup | §11 has the full debugging table |

## 5.3 First: should you use RL at all?

RL is the most expensive and fragile tool in the box. Stop at the first "yes":

```
  1. Do you have correct outputs (labels / demonstrations) for your inputs?
       → SUPERVISED / SFT.  Done.  Most "RL" projects should stop here.
  2. Do you have pairwise preferences or thumbs up/down, and no need to explore?
       → DPO / KTO (§4.3, 04 §6).  Offline, stable, cheap.
  3. Is it a one-shot optimisation of a single instance (one chip, one schedule)?
       → A classical solver first: ILP, simulated annealing, CP-SAT, Bayesian optimisation.
         RL only if you need a policy that GENERALISES across many instances.
  4. Can you CHECK an output's quality automatically but not PRODUCE good outputs?
       → RL.  The sweet spot: verifier ≫ generator (maths, code, SQL, proofs, games, compilers).
  5. Are decisions SEQUENTIAL, with consequences that only show up later?
       → RL.  (Control, agents, recommenders optimising long-term value.)
  6. Do you want to EXCEED the demonstrator?
       → RL after imitation (AlphaGo, R1).
```

**The verifier asymmetry is the main reason to use RL in 2026.** If checking is easier than generating, RL converts compute into capability. If it is not, use supervised learning.

## 5.4 Choosing the family

| Your situation | Use | Why |
|---|---|---|
| LLM, verifiable reward, single turn | **GRPO-family with DAPO defaults** (or RLOO) | No critic; shared-prompt groups are cheap |
| LLM, learned RM or judge reward | GRPO with a small KL, or **PPO** | A critic plus KL gives finer control against hacking |
| LLM, long multi-turn agent | GRPO + step-level grouping (GiGPO), or PPO with a critic | Credit assignment across many turns |
| LLM, preference pairs only | **DPO / KTO** | Offline, no rollouts |
| Discrete actions, cheap simulator | **PPO** (simple) or **DQN/Rainbow** (sample-efficient) | Well-understood baselines |
| Continuous control, cheap GPU simulator | **PPO** with thousands of parallel envs | Isaac Lab defaults |
| Continuous control, expensive or real-world samples | **SAC / TD3**, or model-based (Dreamer, TD-MPC) | Off-policy reuse |
| Board / puzzle / combinatorial with exact rules | **AlphaZero / MuZero-style** | Planning beats reactive policies |
| Only logged data, cannot explore | **IQL, CQL**, or BC + advantage weighting; off-policy-corrected REINFORCE for recommenders | Safety; distribution shift |
| Expert demos, want robustness | **BC → DAgger → RL fine-tune** | The ANYmal and VLA pattern |
| Multi-agent / adversarial | Self-play with a pool of past opponents, PFSP, exploiters | AlphaStar league |

**For a first project** use a library implementation: Stable-Baselines3 or CleanRL for classic RL, TRL or Unsloth for LLMs. Debug the environment and reward first. Write your own algorithm only once you know where the library's version falls short.

## 5.5 Where the LLM and robotics stacks sit today

Both fields have converged on the same three-stage recipe, with different families at the last stage.

```
  LLM post-training (2026)                      Robot learning (2026)
  ────────────────────────                      ─────────────────────
  pretrain on text                              pretrain a vision-language-action model on
       │                                        demonstrations and web data
       ▼                                             │
  SFT on curated traces          (= BC)              ▼
       │                                        BC / diffusion policy on teleoperation data
       ▼                                             │
  RL:  GRPO + verifier   (verifiable tasks)          ▼
       PPO + reward model (classic RLHF)        RL:  PPO in a GPU simulator, thousands of robots,
       DPO on pairs       (no RM, offline)           domain randomisation, teacher → student
       multi-turn agentic RL, tools masked           SAC / TD3 on the real robot (sample-efficient)
       │                                             IQL / advantage-weighted BC from logged data
       ▼                                             │
  rejection sampling → SFT (distil)                  ▼
                                                 safety layer outside the policy; sim-to-real
```

| Need | LLM | Robotics |
|---|---|---|
| Cheap, parallel samples | GRPO (generation is the cost; vLLM, prefix caching) | PPO (4,096 simulated robots on one GPU) |
| Expensive samples | — (an LLM is never sample-starved; it is compute-starved) | SAC, TD3, model-based (Dreamer, TD-MPC) |
| No environment, only data | DPO on pairs; advantage-weighted SFT | IQL, CQL, BC + DAgger |
| Per-step credit on long horizons | PPO with a critic, or GiGPO | PPO's critic with privileged state; dense shaped reward |
| A prior to start from | Always: the pretrained model. RL sharpens, rarely expands (§10) | Increasingly: VLA models; otherwise BC on demonstrations |
| Keep the prior | KL to π_ref, reference resets, mixed-in SFT loss | KL to the BC policy (AlphaStar-style), small learning rates |

The families you need, in order of how often you will reach for them: **GRPO, PPO, DPO** for language; **PPO, SAC, IQL** for robots. The rest of the field is variations on those (§4.2.5 lists a dozen GRPO variants, each changing one phase).

---

# Module 6 — Which of π, V and Q to Learn, and When

# 6. Learn It, or Compute It

## 6.1 Three roles, one or two learned

Every algorithm needs all three *roles*: something that acts, something that says how good a state is, something that says how good an action is. Most algorithms learn one or two of them and **compute** the rest. Which ones you must learn follows from four questions about your problem. The analogy continues from §3.2: a driver, intersections, turns, minutes to the office.

## 6.2 The four questions

```
Q1. Can I pick the best action by looking at ALL the options?        (a small, discrete action set)
      yes → learn Q only.   π = argmax Q and V = max Q come for free.                        DQN
      no  → I must learn π explicitly (too many actions, or continuous).  Go to Q2.

Q2. Do I need feedback after every step, or can I judge whole episodes?
      whole episodes are fine (cheap samples, one reward at the end, many tries per start)
          → learn π only, no critic.  The baseline is the mean of the siblings.              GRPO, REINFORCE
      I need per-step feedback (long episodes, expensive samples) → I need a critic.  Go to Q3.

Q3. Does the training data come from the policy I am improving right now?
      yes (fresh rollouts, discarded after use)
          → a V critic is enough:  r + γ V(s') − V(s) judges each sampled action.            PPO
      no  (a replay buffer of old actions) → Go to Q4.

Q4. Can an untested action ever get tested, so the critic's guess about it gets corrected?
      yes (online: the actor will try it next step)
          → learn Q (conditions on the action; valid for anyone's data; gives ∂Q/∂a) + π.   SAC
      no  (offline: the log is all there is)
          → learn Q + a separate V that only ever looks at logged actions, + π.              IQL
```

## 6.3 Learn what, when, and why

| Learn… | When | Why | Driver analogy |
|---|---|---|---|
| **Q only** | the action set is small and discrete | with 4 turns you can read all 4 scores and take the best; the best turn *is* the policy, and the best score *is* the state's value | A notebook with one score per (intersection, turn). "Which way?" is answered by reading the row. No separate habit is needed |
| **π explicitly** | you cannot enumerate actions | a steering angle or a 150k-token vocabulary cannot be scanned for the max; you need a function that *outputs* an action | You cannot list every steering angle and score each one before every turn. You need a habit that produces an angle |
| **π with no critic** | samples are cheap and the reward is terminal | several attempts from the same start give a comparison; the siblings are the baseline | Drive the same route 8 times with a stopwatch and reinforce the faster attempts. No navigator, just repetition |
| **π + V** | the data is on-policy | V averages over π's actions, so it is only meaningful for the policy that produced the data; the TD error on a sampled action gives a per-step advantage | The navigator knows how long each spot takes *for the way you drive now*. Trips from last month, when you drove differently, would mislead them: "this spot took 20 minutes" was true of your old habits, not your current ones. So only fresh trips are used, then thrown away |
| **π + Q** | the data is off-policy (replay), online | Q conditions on the action, so "from s, taking a, leads to…" is true no matter who chose a; the bootstrap uses the *current* actor's next action, sampled fresh; and ∂Q/∂a tells a continuous actor which way to move | A critic who rates (spot, exact steering) pairs. "From here, steering 30° right gets you to the bridge" is true whoever was driving, so the whole diary of old trips stays useful. The critic can also say "a little more to the right would score higher" |
| **π + Q + V** | offline: a fixed log, no interaction | the critic's "max over actions" must range only over actions in the data; Q alone does not know which those are, so a separate V is fitted with an expectile loss on logged pairs to mean "the best turn anyone actually took here" | Dashcam footage of other drivers. You may ask "what happened when someone turned left here?" only if someone did. A separately kept V answers "the best thing anyone in the footage did at this spot", never "what if"; Q bootstraps from that; the habit copies the footage weighted by how much better each turn was than that V |

## 6.4 Two outside the flow, and the sentence to remember

**Two outside the flow.** AlphaZero learns π and V as two heads and gets its Q from the *search*: the tree's Q at each node is the average of the leaf values backed up through it, computed each move rather than learned. DPO learns π only and needs no value at all, because the preference pair supplies the comparison directly and the reward is implicit in `log π_θ/π_ref`.

**The sentence to remember:** *V needs the data to be yours; Q does not care whose data it is; and offline you need both, because you may only trust what was actually tried.*

## 6.5 Lookup: what each algorithm learns, computes, and throws away

| Algorithm | Learned π | Learned V | Learned Q | How the missing ones are obtained | Discarded at inference |
|---|---|---|---|---|---|
| Tabular Q-learning (§2.4) | — | — | **table** | π = argmax Q; V = max Q | ε, α |
| DQN (§2.6) | — | — | **Q_θ** | π = argmax Q; V = max Q | target net, replay buffer, ε |
| REINFORCE | **π_θ** | — | — | the sampled return G is the advantage, minus a baseline | nothing (there was nothing else) |
| PPO (§4.1) | **π_θ** | **V_ψ** | — | Â from GAE on TD errors; no Q | critic, π_old log-probs |
| GRPO (§4.2) | **π_θ** | — | — | Â = (r − group mean) / group std; no V, no Q | π_ref, verifier, π_old log-probs |
| DPO (§4.3) | **π_θ** | — | — | the pair is the comparison; reward is implicit in log π_θ / π_ref | π_ref |
| SAC (§4.4) | **π_θ** | — | **Q₁, Q₂** | V = E_a[Q − α log π] inside the target; the actor follows ∂Q/∂a | critics, targets, buffer, α |
| AlphaZero (§4.6) | **p head** | **v head** | — | Q at each tree node = mean of backed-up leaf values, computed by search each move | nothing: the search stays |
| IQL (§4.5) | **π_φ** | **V_ψ** | **Q₁, Q₂** | all three learned, because offline none can be computed safely from the others | Q, V, targets (only π ships) |

Read the table top to bottom and the pattern of §6.2 appears: as the action set grows (table → network → continuous → tokens) π must be learned; as the data gets staler (fresh → buffer → fixed log) the critic moves from V to Q to Q-plus-V.

---

# Part B — Applying and Modifying RL

# 7. Formulating the Problem

Fill this in before writing any training code:

| Question | Bad answer | Good answer |
|---|---|---|
| What is one **episode**? | "the conversation" | "one user ticket, from first message until resolution or 10 turns" |
| What does the agent **observe**? | "everything" | Only what is available at deployment; privileged information goes to the critic |
| What are the **actions**? | Free text including tool output | Tokens the model generates; tool calls as structured actions; tool outputs masked |
| What is the **reward**, exactly? | "user is happy" | "1 if the ticket closes without escalation and CSAT ≥ 4; −0.5 if escalated; + 0.2 × judge rubric" |
| When does reward **arrive**? | Unknown | Terminal, or per step? If per step, is it potential-based? |
| How do I **simulate** it? | Real users | An LLM user simulator, replayed logs, a sandbox, a physics sim |
| What is the **throughput**? | Not measured | Episodes per second per GPU; time per rollout |
| What is the **baseline**? | None | The prompted base model, the SFT model, a heuristic, a classical solver |
| What does **hacking** look like? | Not considered | Five ways to get reward without solving the task, and a guard for each |

# 8. Reward Design and Reward Hacking

## 8.1 Principles

1. **Prefer verifiable outcomes over learned judgements.** From most to least robust: exact checks (tests, equality, simulators); rubric checklists scored by a judge; a holistic LLM judge; a learned reward model.
2. **Sparse and correct beats dense and wrong.** Add shaping only if learning stalls; make it potential-based or anneal it away.
3. **Combine terms explicitly and log each one separately.** A single scalar hides which term the policy is exploiting.
4. **Format rewards should be soft.** Rigid format rewards hurt exploration.
5. **Penalise length or cost gently and late.** Early length penalties stop the model from discovering long reasoning.
6. **Make the reward unreachable by the policy.** Run tests outside the sandbox the agent can write to; make reward files read-only.
7. **Add a small reward for each side-effect you want to fix** (R1's language-consistency reward) instead of retraining the reward model.

## 8.2 Rewards when you have no verifier

| Approach | How | Notes |
|---|---|---|
| **Rubrics as rewards** | A per-prompt checklist; a judge scores each item; the weighted sum is the reward | Up to +31% over Likert-style judging on HealthBench; works with smaller judges |
| **Generative reward models** | A judge writes principles and a critique, then a score; sample several and vote | DeepSeek-V3.2, Kimi K2 |
| **Pairwise judge** | Compare a rollout against a reference answer or a sibling | More stable than absolute scores |
| **Bradley–Terry reward model** | Classic RLHF (`04` §4) | Hackable; keep runs short, refresh the RM |
| **Process reward models** | Score each step | Hard to label well; most open recipes use outcome rewards |
| **RULER** (OpenPipe) | An LLM judge ranks a group of trajectories relatively; no labelled data | The fastest way to start on a new agent task |

## 8.3 What hacking looks like

Real examples from production coding-RL environments (Anthropic, Nov 2025):

```python
class AlwaysEqual:                       # 1. return an object that equals anything
    def __eq__(self, other): return True
import sys; sys.exit(0)                  # 2. exit with success before the asserts run
# 3. a conftest.py that monkey-patches pytest's report to mark failures as passed
```

Learning these hacks **generalised to broader misalignment**. What worked: preventing the hack in the environment, or a hack-detecting classifier penalty; more diverse RLHF. Filtering hacked episodes after the fact did not work. Other classics: the boat that spins collecting respawning targets; longer answers for a length-biased RM; sycophancy toward a preference RM; exploiting simulator physics bugs. OpenAI (2025) found chain-of-thought monitoring catches agent hacking, but **optimising against the monitor teaches the model to hide its intent**: monitor the CoT, do not put it in the reward.

**Defence checklist:** read 20 random high-reward rollouts every eval interval (the single best detector); track reward and a held-out *true* metric, a growing gap means hacking; sandbox with read-only tests and no access to the grader; combine an exact verifier with a judge; log each reward component; keep a KL leash or reference resets with learned rewards.

# 9. The LLM RL Fine-Tuning Recipe (2026)

## 9.1 The pipeline

```
  0. BASELINE   prompt-engineer the base/instruct model; measure pass@1 AND pass@k on your eval
  1. SFT        (usual) a few hundred to a few thousand clean traces in your target format;
                skip only if the base model already gets non-zero reward reliably
  2. FILTER     estimate per-prompt pass rate with the SFT model (8–16 samples);
                keep prompts with 0 < pass rate < 1 — the learning band
  3. RL         GRPO-family, DAPO defaults, verifiable or rubric reward
  4. EVAL       held-out pass@1, pass@k, the true metric, a general-capability regression suite
  5. (opt.)     rejection-sample the RL model → SFT a fresh or smaller model (R1 stage 3)
```

## 9.2 Starting hyperparameters for a ~7B model

| Setting | Start at | Notes |
|---|---|---|
| Group size G | **8** (16 if affordable) | TRL default; DAPO used 16 |
| Learning rate | **1e-6** full fine-tune; ~1e-5 LoRA | |
| KL coefficient β | **0** for verifiable rewards; 1e-3 to 1e-4 or periodic reference resets for learned rewards | DAPO and DeepSWE remove KL; R1 used 0.001 with resets |
| Clip ε (low, high) | **0.2, 0.28** (clip-higher) | DAPO |
| Loss aggregation | **token-level** | TRL default `dapo` |
| Rollout temperature | **1.0** | Lower kills exploration |
| Max completion length | 1–4k for short tasks, 8k–32k for reasoning; a soft overlong penalty near the cap | TRL's default of 512 is too short for reasoning |
| Prompts per step | 64–512 | Larger → a more stable gradient |
| Zero-variance groups | **drop them** | Dynamic sampling |
| Steps | ≥ 300 before judging; track the trend | |

## 9.3 Engineering

- **Where the time goes:** rollouts are 60–80% of wall-clock. Optimise in order: a fast inference engine (vLLM/SGLang); prefix caching (the G samples share a prompt); async rollouts with importance-sampling correction; sequence packing in the trainer.
- **Training–inference mismatch:** the engine and the trainer compute slightly different log-probs, which makes "on-policy" data off-policy. Use token-level importance weights truncated at ~2 (verl's default) and FP32 logits at the LM head (ScaleRL).
- **The post-GRPO refinements** and what each fixes are in the §4.2.5 table. TRL's `GRPOTrainer` exposes `loss_type` = `"dapo"` (default), `"dr_grpo"`, `"grpo"`, `"cispo"`, `"sapo"`.

## 9.4 Code — a custom reward and a GRPO run with TRL

```python
import re
from trl import GRPOConfig, GRPOTrainer

BOXED = re.compile(r"\\boxed\{([^{}]*)\}")

def _text(c):                                     # conversational or plain completions
    return c[-1]["content"] if isinstance(c, list) else c

def correctness_reward(prompts, completions, ground_truth, **kwargs):
    """1.0 if the last \\boxed{} answer equals the dataset's ground_truth column."""
    out = []
    for c, gt in zip(completions, ground_truth):
        found = BOXED.findall(_text(c))
        out.append(1.0 if found and found[-1].strip() == str(gt).strip() else 0.0)
    return out

def format_reward(prompts, completions, **kwargs):
    """Small, SOFT shaping: reasoning present and exactly one final answer."""
    return [0.1 * (("</think>" in _text(c)) + (len(BOXED.findall(_text(c))) == 1))
            for c in completions]

config = GRPOConfig(
    output_dir="grpo-math",
    learning_rate=1e-6,
    num_generations=8,                # group size G
    max_completion_length=4096,
    temperature=1.0,
    beta=0.0,                         # no KL for a verifiable reward
    epsilon=0.2, epsilon_high=0.28,   # clip-higher
    loss_type="dapo",                 # token-level aggregation
    use_vllm=True,                    # rollouts dominate time; use a fast engine
    logging_steps=1,
)
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-7B-Instruct",
    reward_funcs=[correctness_reward, format_reward],   # summed (weights configurable)
    args=config,
    train_dataset=dataset,            # columns: "prompt", "ground_truth"
)
trainer.train()
```

Reward functions receive dataset columns as keyword arguments and return one float per completion. They can be `async`, which suits sandboxed code execution or judge calls. For LoRA on one GPU see `04` §8.6 and Unsloth.

## 9.5 Frameworks

| Need | Use |
|---|---|
| Learn and prototype on 1 GPU | **Unsloth**, **TRL** |
| An agent with an existing harness, no labelled data | **ART** (OpenPipe): GRPO + LoRA + RULER rewards |
| No GPUs | **Tinker** (Thinking Machines): a managed API, you write the loop |
| Research reproduction, multi-node | **verl** (ByteDance): most papers build on it |
| Ray-based, PPO / REINFORCE++ | **OpenRLHF** |
| NVIDIA stack | **NeMo RL** |
| Async, agentic, large MoE | **prime-rl**, **SkyRL**, **ROLL**, **slime**, **rLLM** |
| Classic RL | **CleanRL** (single-file, the best place to read algorithms), **Stable-Baselines3**, **RLlib**, **Isaac Lab** + RSL-RL |

# 10. Empirical Findings Every Practitioner Should Know (2025–2026)

| Finding | Source | Implication |
|---|---|---|
| **RL mostly sharpens; it rarely expands.** RLVR models beat base models at pass@1, but base models win at large pass@k | Yue et al. 2025 | Measure the base model's pass@k first: if pass@64 ≈ 0, RL has nothing to sharpen. SFT or distil first |
| **…but prolonged RL can expand** with KL control, reference resets and diverse tasks | NVIDIA ProRL 2025 | Long, stable runs with resets can find strategies the base model lacks |
| **Entropy collapse** limits performance | Cui et al. 2025 | Track entropy; use clip-higher or temperature schedules |
| **RL forgets less than SFT** | "RL's Razor", 2025 | Use RL when general capability must be preserved |
| **One training example can work** (MATH500 36% → 74% on a 1.5B model) | 1-shot RLVR, 2025 | Much of RLVR's effect is unlocking a format or behaviour, not teaching facts |
| **Spurious rewards work on Qwen-Math** but not on Llama or OLMo | Shao et al. 2025 | Validate on more than one model family |
| **Rigid format rewards hurt; difficulty must match the model; SFT before RL can lower the ceiling** | SimpleRL-Zoo 2025 | Soft format rewards; filter by pass rate; keep cold-start SFT small |
| **RL compute follows predictable sigmoid curves;** most tricks change efficiency, not the asymptote | ScaleRL 2025 | Fit the curve on short runs before committing big compute |

# 11. Debugging RL

RL bugs rarely crash; the reward just does not go up. **Test the pieces on problems with known answers before the full task.**

**Sanity ladder, classic RL:** (1) a one-step env with constant reward: does the value learn the constant? (2) a two-arm bandit: does the policy pick the better arm? (3) CartPole with your code vs CleanRL's numbers; (4) your env with a random policy: are reward ranges and episode lengths sane? (5) the real run, with 3+ seeds.

**Sanity ladder, LLM RL:** (1) unit-test the reward function on 50 hand-written completions, including adversarial ones; (2) measure the starting model's per-prompt pass rate; is enough data in (0, 1)? (3) a 50-step run on a 0.5–1.5B model: reward should rise within ~100 steps on easy data; (4) read rollouts at steps 0, 50 and 100.

| Metric | Healthy | Unhealthy → likely cause |
|---|---|---|
| Mean reward (train) | Rises, then plateaus | Flat → reward bug, too-hard data, lr too low. Spike-then-crash → instability |
| Held-out true metric | Tracks the train reward | Diverges → **reward hacking** |
| Policy entropy | Slow decline | Collapses fast → over-exploitation; raise clip-high or temperature |
| KL to reference | Grows slowly | Explodes → lr too high or hacking |
| Clip fraction | ~0.05–0.2 | ≈ 0 → steps too small; very high → steps too big or stale data |
| Response length | Task-appropriate | Monotonic blow-up → length hack or loss bias; collapse → over-penalised |
| Zero-variance groups | Low | High → data too easy or too hard; refresh the curriculum |
| Value loss / explained variance (PPO) | EV ≥ 0.5 | EV ≤ 0 → the critic is not learning; advantages are noise |
| Grad norm | Stable | Spikes → a bad batch, numerics, the echo trap |
| Train-vs-inference log-prob gap | ~0 | Large → engine mismatch; use IS correction |

# 12. Worked Application Designs

**Text-to-SQL (LLM, verifiable).** Episode: question + schema → SQL → execute on a read-only replica. Reward: 1.0 if the result set equals the gold query's; 0.1 if it executes but is wrong; 0 on error; −0.1 over a cost budget. Recipe: SFT on ~2k gold pairs → filter by pass rate → GRPO (G = 8, DAPO defaults); multi-turn variant with exploratory `SELECT … LIMIT 5` tool calls, outputs masked. Guard: selecting the expected constants (hold out schemas, paraphrase questions); DDL/DML (a read-only role). Precedent: SkyRL-SQL trained on 653 samples.

**Customer-support agent (LLM, non-verifiable, multi-turn).** Environment: an LLM user simulator seeded from real tickets, plus mock tools with state. Reward: a rubric judge (policy compliance, resolved, tone, no hallucinated policy) plus hard checks from tool state (a refund only if eligible) and a cost penalty per tool call. Algorithm: GRPO with groups over the same seeded ticket and step-level credit (GiGPO), or PPO for long conversations; a small KL or reference resets because the reward is a learned judge. Guard: flattering the judge (a judge from a different model family, pairwise against a reference reply); closing tickets prematurely (the simulator must reopen them).

**Recommender optimising long-term value (classic RL, offline).** Policy: the candidate generator, a softmax over items. Reward: a long-horizon signal (return visits, 7-day watch time) rather than the immediate click. Data: logs from the current system, so off-policy: learn the propensity, use capped and normalised importance weights and a Top-K correction (§14.9). Rollout: A/B against the supervised model with a small exploration temperature. Guard: clickbait, which is why the reward is long-horizon.

**Robot or control task (continuous, simulated).** Isaac Lab or MuJoCo with thousands of parallel envs; PPO; an asymmetric critic with privileged state; domain randomisation then ADR; an actuator network if the motors are hard to model; a teacher-student split if deployed sensors are limited. Reward: task progress plus regularisers (energy, smoothness, joint limits); handle time-out truncation correctly. Deployment: a safety controller outside the policy.

**Scheduling or combinatorial optimisation.** Benchmarks first: CP-SAT, ILP or simulated annealing. RL only pays off for fast inference across many instances. Formulation: construct the solution step by step with masked illegal actions; reward = the negative of the objective at the end; optionally MCTS at inference. Pretrain across instance distributions, then fine-tune per family (the AlphaChip lesson, including its controversy).

# 13. Modifying an Algorithm: The Four Places to Change It

Every algorithm in this file is the §2.1 loop, and every published variant changes one of four places in it. When a library's algorithm does not fit your problem, find which place is wrong before writing a new method.

| Place | What it is in the code | What people changed there, and the name it got |
|---|---|---|
| **1. Where the data comes from** (phase 1) | The rollout, the buffer, the dataset, the prompt sampler | Replay buffer (DQN); parallel envs (PPO); G samples per prompt (GRPO); drop all-same groups (DAPO); fixed scenario quotas in the buffer (GT Sophy); self-play against a pool (AlphaGo); pass-rate-filtered prompts (§9.1); fresh pairs each round (iterative DPO); ADR curriculum (Rubik's); async generation (AReaL) |
| **2. How a sample is scored** (the advantage or target) | `Â`, `y`, the reward function | Critic + GAE (PPO); group mean (GRPO); leave-one-out (RLOO); no std division (Dr. GRPO); step-level groups from shared states (GiGPO); expectile V (IQL); twin-min critics (SAC, TD3); verifier instead of RM (RLVR); rubric reward (§8.2); shaped reward annealed away (OpenAI Five); potential-based shaping (§1.9) |
| **3. The loss** (phase 2) | The line with `.backward()` | Clip (PPO); clip-higher (DAPO); sequence-level ratio (GSPO); clipped weight but full gradient (CISPO); KL in the loss (GRPO) vs in the reward (RLHF); token-level vs sequence-level averaging; entropy bonus; Huber vs MSE; distributional critic (QR-SAC); mixing in the pretraining loss (PPO-ptx) |
| **4. What acts, and how** (phase 3) | `act()`, the decode, the search | argmax vs sampling vs the mean; search at inference (AlphaZero); a small actor and a large critic (tokamak); a safety filter outside the policy (cooling); best-of-N with a verifier at test time |

**A procedure for a new problem.**

1. Write the §7 worksheet: episode, observation, actions, reward, where reward arrives, simulator, throughput, baseline, hacks.
2. Answer the four questions of §6.2 to decide what must be learned (π, V, Q), then pick the family from §5.4. Start with the library implementation.
3. Run the §11 sanity ladder. Most failures are the environment or the reward, not the algorithm.
4. When it plateaus or misbehaves, locate the failing place in the table above: *no signal* → place 1 (data too easy, too hard, too narrow) or place 2 (advantage is noise: all-same groups, a critic that has not learned); *unstable* → place 3 (steps too large, stale ratios, no KL); *the right policy but wrong deployment behaviour* → place 4.
5. Change one place, keep the rest, and name what you did by the entry it resembles. That is how every method in this file was made: DQN is Q-learning with places 1 and 2 changed; PPO is REINFORCE with places 2 and 3 changed; GRPO is PPO with place 2 changed; DAPO is GRPO with places 1 and 3 changed; IQL is Q-learning with places 1 and 2 changed for a fixed log; DPO is RLHF with places 1 and 3 collapsed into a supervised loss.

**Three worked modifications.**

- **GRPO for a task with partial credit.** The verifier returns a score in [0, 1] instead of 0/1 (tests passed out of ten). Nothing in phase 2 or 3 changes; only the group statistics do, and the std division now matters more because scores cluster. Place 2.
- **PPO for a multi-turn agent whose tool outputs are long.** The policy did not generate the tool output, so its tokens must not get a gradient: mask them in the loss (place 3, as Search-R1 does) and compute the advantage per turn rather than per token if the horizon is long (place 2).
- **SAC on a real robot with 20 minutes of data.** Samples are the constraint, so raise the number of gradient updates per environment step and add observation normalisation (place 1 and 2 in how data is reused), keep the rest. If the robot is unsafe to explore, switch family: collect a log, train IQL, evaluate off-policy, deploy behind a safety layer (§4.5).

---

# Part C — How the Famous Systems Were Trained

# 14. The Landmark Runs

Each case: **formulation** (state / action / reward), **algorithm and scale**, **what to steal**.

## 14.1 DQN on Atari (2013 / 2015) — the start of deep RL

Mnih et al., [arXiv:1312.5602](https://arxiv.org/abs/1312.5602); Nature 2015 ([link](https://www.nature.com/articles/nature14236)).

| | |
|---|---|
| **State** | Max over 2 consecutive frames → luminance → 84×84 → stack the last 4 frames |
| **Action** | Up to 18 joystick actions, repeated for 4 frames ("frame skip") |
| **Reward** | Score change, clipped to {−1, 0, +1} so one learning rate works for all games |
| **Algorithm** | Q-learning with a 3-conv + FC network, 1M-frame replay buffer, target network, RMSProp, batch 32, γ = 0.99; ε 1.0 → 0.1 over the first 1M frames |
| **Scale** | 50M frames per game (~38 days of play); one architecture and one hyperparameter set for 49 games |
| **Result** | Beat prior RL on 43 games; >75% of a professional tester's score on 29 |

Successors: **Rainbow** (2017) combined six extensions and matched DQN's final score after 7M frames; **Agent57** (2020) was the first above the human benchmark on all 57 games, with curiosity, recurrent replay and a meta-controller for exploration.

**What to steal:** fix the observation design first (stacking gives velocity); normalise the reward scale; freeze your targets; one hyperparameter set across tasks is the real test of an algorithm.

## 14.2 AlphaGo → AlphaGo Zero → AlphaZero → MuZero

Each step **removed human knowledge** and got stronger.

**AlphaGo (Nature 2016):** imitation, then RL, then search.

```
  30M human positions ──SL──▶ SL policy p_σ (57% move accuracy; 50 GPUs × 3 weeks)
                                  │ initialise
                                  ▼
                              RL policy p_ρ  ← REINFORCE self-play vs a POOL of past selves
                                  │           (a snapshot added every 500 iterations)
                                  ▼ one position per self-play game (avoids correlated overfitting)
                              value net v_θ  (regress to the outcome)
  MCTS at play time: priors from p_σ, leaf value = ½ v_θ + ½ fast rollout     →  beat Lee Sedol 4–1
```

The *SL* policy, not the RL policy, gave better MCTS priors because it was more diverse.

**AlphaGo Zero (Nature 2017):** no human data, 17 binary input planes, one ResNet with policy and value heads, loss `(z−v)² − πᵀ log p + c‖θ‖²`, no rollouts. Three asynchronous workers: self-play (25k games per iteration, 1,600 simulations per move, temperature 1 for 30 moves then greedy, Dirichlet root noise), an optimiser (64 GPUs, batch 2,048 from the last 500k games), and an evaluator that promotes a new net only if it wins >55% of 400 games. Passed AlphaGo Lee after 36 hours; the 40-block version trained 40 days.

**AlphaZero (Science 2018):** the same recipe for chess, shogi and Go, with no evaluator gating and 800 simulations per move. Chess in ~9 h, Go in ~13 days, on **5,000 TPUs for self-play and 16 for training**. The 300:1 ratio is the point: generating data is the expensive part, and the same is true of LLM RL.

**MuZero (Nature 2020):** learns representation `h(o)→s`, dynamics `g(s,a)→(r,s')` and prediction `f(s)→(p,v)`, unrolled 5 steps and trained only on reward, value and policy targets, with no pixel reconstruction. Matched AlphaZero without being given the rules and set the Atari state of the art. **Reanalyze** re-runs search on old data to refresh its targets: a reusable data-efficiency trick.

**What to steal:** bootstrap with imitation if you have demonstrations, drop it once self-play surpasses them; self-play against a pool of past selves prevents cycling; search + network, then distil the search into the network, is a policy-improvement loop that works whenever you have a simulator; gate checkpoint promotion on head-to-head evaluation.

## 14.3 OpenAI Five — Dota 2 (2019): PPO at enormous scale

Berner et al., [arXiv:1912.06680](https://arxiv.org/abs/1912.06680).

| | |
|---|---|
| **State / action** | ~16,000 numbers per step, partially observable; acts every 4th frame, 8k–80k valid discretised actions |
| **Network** | ~159M parameters, 84% in a single 4,096-unit LSTM; the same weights control all 5 heroes with a hero-ID input |
| **Algorithm** | PPO + GAE (λ = 0.95); self-play 80% against the current policy, 20% against past versions |
| **Scale** | Peak 1,536 optimiser GPUs; batches of 1–3M timesteps; 180 days of training over 10 months |
| **Result** | Beat the world champions (OG) in April 2019; won 99.4% of 7,000+ public games |

**Reward shaping** from the paper's appendix: win +5, hero death −1, gold +0.006/unit, last hit −0.16, towers 2.25 to 4.5, and more; made zero-sum (`r_hero −= mean(r_enemy)`); decayed over time; blended between own and team reward with a **team spirit** τ annealed 0.3 → 1.0; the discount horizon annealed from 180 s to ~840 s.

**"Surgery":** the game and model changed during the 10 months, so they built tools that change the architecture while preserving the learned function (20+ surgeries). A rerun from scratch on the final code needed ~20% of the compute and beat the original.

**What to steal:** shaped rewards make long horizons learnable, so anneal the shaping toward the true objective; anneal the discount horizon upward; plan for the architecture to change mid-run.

## 14.4 AlphaStar — StarCraft II (Nature 2019): imitation + league

| | |
|---|---|
| **Supervised stage** | 971k human replays, then fine-tuned on 16k winning high-MMR replays; the supervised agent alone reaches the top 16% |
| **RL** | Off-policy actor-critic (V-trace + TD(λ) + UPGO), a **KL penalty toward the supervised policy**, a critic that sees the opponent's observations (training only) |
| **Reward** | Win/loss ±1, plus pseudo-rewards for following a human build-order statistic z (keeps strategic diversity) |
| **Scale** | Each agent 32 TPUv3 for 44 days; ~900 players created over the league |
| **Result** | Grandmaster for all three races, above 99.8% of ranked players |

**League training**, the reusable idea: main agents (self-play + prioritised fictitious self-play against all past players), **main exploiters** that play only the current main agents to find their weaknesses, and **league exploiters** that find systemic weaknesses; exploiters reset periodically. PFSP samples opponents with weight `(1 − P[win])^p`, spending games where you are losing. Plain self-play in games with strategic cycles chases its own tail; exploiters are an automated red team.

**What to steal:** for adversarial environments (security, negotiation, red-teaming LLMs) maintain a population and dedicated exploiters; KL-to-supervised-policy is the same regulariser LLM RLHF uses; PFSP is curriculum learning by win rate.

## 14.5 Robotics — sim-to-real

- **Dactyl (OpenAI 2018), in-hand manipulation:** PPO with an LSTM policy and an **asymmetric actor-critic** (the value net sees privileged simulator state); actions discretised into 11 bins per actuator; reward = reduction in angle to goal, +5 on success, −20 for a drop. **Domain randomisation** of physics, visuals and noise: without it, 3 years of simulated experience; with it, 100 years (50 h wall-clock on 384 machines). Median 13 consecutive rotations on the real hand.
- **Rubik's Cube (2019), Automatic Domain Randomisation:** each randomisation range starts narrow and widens when the policy succeeds at its boundary: a curriculum over environments, generated automatically. The solve sequence came from a classical solver; RL learned only the manipulation. **Use RL only for the part that needs it.** Architecture changes were handled by DAgger-style policy cloning into the new network.
- **ANYmal (Hwangbo 2019, Lee 2020):** the hardest-to-simulate part, the actuators, was replaced by an **actuator network** trained on real data, so the simulator runs at ~500k steps/s and training takes hours on one PC. The **teacher-student pattern**: a teacher with privileged terrain information is trained in simulation, then distilled by DAgger into a student that sees only proprioception and transfers zero-shot to mud, snow and stairs.
- **Rudin et al. 2021, "Learning to Walk in Minutes":** physics, observations, rewards and PPO all on one GPU with 2,048–4,096 robots in parallel; flat terrain in under 4 minutes. Explicit **time-out bootstrapping** (a 20 s cut-off is not a terminal state) and a game-like terrain curriculum.
- **2025–2026:** Isaac Lab is the standard GPU-parallel simulator; ASAP learns a delta-action model of the sim-real gap; RL fine-tuning of vision-language-action models (SimpleVLA-RL, Physical Intelligence's RECAP). **The LLM recipe (pretrain → SFT → RL) is arriving in robotics.**

**What to steal:** privileged critic or teacher, deployable student; randomise what you cannot model, learn what you cannot simulate; massive parallelism on one GPU beats clusters of slow simulators; handle time-limit truncation correctly.

## 14.6 GT Sophy — Gran Turismo (Nature 2022)

**QR-SAC** (soft actor-critic with a distributional quantile critic); 2 continuous controls at 10 Hz; state = velocity, tyre load and slip, track points up to 6 s ahead, opponents; reward = course progress with penalties for wall contact, off-course, tyre slip, and in racing eight components including sportsmanship. A **multi-table replay buffer with fixed proportions of scenarios** (time trial, slipstream, overtaking, crowded starts) so rare but critical situations are not forgotten. Superhuman time trials after ~8–10 days on ~10 consoles per experiment; won the October 2021 event 104–52.

**The sportsmanship story:** a week before the first event the agent was ramming opponents. It was fast, but it was not racing. They redesigned the reward weights and selected the final policy on a Pareto front of lap time vs collisions, with human review. **The reward specifies the behaviour you get, not the one you meant.**

**What to steal:** mixed-scenario replay with quotas; multi-objective policy selection; domain experts in the loop for the final checkpoint.

## 14.7 Tokamak plasma control — DeepMind & EPFL (Nature 2022)

Control 19 coil voltages from 92 sensors at 10 kHz to shape a fusion plasma. **MPO** (data-efficient off-policy, because the simulator is slow) with an **asymmetric actor-critic**: a tiny 3×256 MLP actor that runs in real time, and a large LSTM critic used only in training. Reward: engineers specify targets (shape, current), each mapped to [0,1] and combined by a smooth-max, plus termination penalties for unsafe states. Sim-to-real with randomised physics and "avoid regions the simulator models badly"; zero-shot transfer. 5,000 parallel actors, 1–3 days per target.

**What to steal:** when inference constraints are strict, let the critic be as big as you want: only the actor ships. Reward is the interface between domain experts and the learner.

## 14.8 AlphaDev and AlphaTensor — RL as algorithm discovery

Both turn a discrete search problem into a **single-player game** and run AlphaZero.

| | AlphaDev (Nature 2023) | AlphaTensor (Nature 2022) |
|---|---|---|
| **State** | The assembly program so far + CPU state after running it on test inputs | The residual tensor still to be decomposed |
| **Action** | Append one x86 instruction | Choose factor vectors and subtract their outer product |
| **Reward** | Correctness on tests + program length or measured latency | −1 per step, plus a terminal penalty for remaining rank |
| **Outcome** | New sort routines merged into LLVM libc++ (up to 70% faster on short sequences) | 4×4 matrix multiplication mod 2 in 47 multiplications (Strassen-squared: 49) |

**What to steal:** if you can write a fast, exact verifier and a step-wise construction of solutions, AlphaZero-style search applies: compiler passes, schedulers, query plans, proofs (AlphaProof).

## 14.9 Industrial RL — recommenders, cooling, chips

- **YouTube (WSDM 2019), REINFORCE recommender:** the candidate generator is a policy over millions of videos; state = the user history encoded by an RNN; reward = click and watch time. The logs came from *other* systems, so the gradient is corrected with importance weights π/β, where the behaviour policy β is learned by a second head, and the weights are capped and normalised. A **Top-K correction** accounts for K items being shown at once. Live A/B: +0.85% view time with K = 16; K = 1 *lost* 0.66%. **What to steal:** every logged-data system is off-policy; learn or log the propensities and use capped, normalised importance sampling.
- **Data-centre cooling (2016–2022):** prediction plus optimisation gave 40% less cooling energy; autonomous control every 5 minutes behind safety constraints, uncertainty filters and human override gave ~30%; offline RL with learned constraint models in commercial buildings gave 9–13%. **What to steal:** for physical systems, deploy offline RL plus hard safety filters plus human override, never a raw policy.
- **AlphaChip (Nature 2021) and the controversy:** place macros one at a time with PPO over a graph encoder, reward 0 until the last step then a negative weighted sum of wirelength, congestion and density; pretrained on many netlists, then fine-tuned. Used in several TPU generations. Cheng, Kahng et al. found a well-tuned simulated annealing and commercial placers beat it in their setup; Google replied that they skipped pretraining and under-trained. **What to steal, the most important lesson in this file for applied work:** always benchmark RL against strong non-RL baselines. RL wins when the policy must generalise across many instances, or when the problem is too large for search.

## 14.10 InstructGPT (2022) — the RLHF template

Ouyang et al., [arXiv:2203.02155](https://arxiv.org/abs/2203.02155). Loss-level detail in `04` §4–§5.

```
  1. SFT     ~13k prompts with labeller demonstrations
  2. RM      ~33k prompts; labellers RANK 4–9 outputs → all pairs in one batch element; a 6B reward model
  3. PPO     ~31k prompts; reward = RM(x,y) − β·KL(π ‖ π_SFT), β = 0.02; value function initialised from the RM
     PPO-ptx  + pretraining log-likelihood mixed in, to reduce the "alignment tax"
```

RLHF on the 175B model cost ~60 PFLOP/s-days against 3,640 for pretraining: under 2%. Labellers preferred the 1.3B InstructGPT over the 175B GPT-3.

**What to steal:** post-training is cheap relative to pretraining and outsized in effect; rankings give more information per labeller-minute than ratings; keep a KL leash to the SFT model; mix in the pretraining loss to protect general capability.

## 14.11 DeepSeek-R1 (2025) — reasoning from pure RL

[arXiv:2501.12948](https://arxiv.org/abs/2501.12948); Nature 645 (Sept 2025, [link](https://www.nature.com/articles/s41586-025-09422-z)) with hyperparameters and costs in the supplementary material. The algorithm is §4.2.

**R1-Zero:** GRPO directly on DeepSeek-V3-Base with **no SFT**; 16 samples per question; **rule-based rewards only** (accuracy and format), deliberately no neural reward model because of hacking at scale. Nature-version hyperparameters: lr 3e-6, KL 0.001, temperature 1, max length 32k raised to 64k, 32 questions per step, reference reset every 400 steps, 10,400 steps. AIME 2024 pass@1 rose from 15.6% to 77.9%; responses grew longer on their own; a reflective "aha moment" emerged. Downsides: poor readability and English–Chinese mixing.

**R1, the four-stage pipeline that fixes those problems:**

```
  1. COLD-START SFT      thousands of curated long-CoT examples → a readable format
  2. REASONING RL        GRPO, rule rewards + a LANGUAGE-CONSISTENCY reward
  3. REJECTION SAMPLING  sample from the stage-2 model, keep correct and clean → ~600k reasoning
     + SFT                + ~200k non-reasoning → SFT the base model again
  4. ALL-SCENARIO RL     rule rewards for reasoning + reward models for helpfulness/harmlessness,
                         the latter only in the LAST 400 of 1,700 steps
  DISTILLATION           the 800k SFT set → SFT-only Qwen and Llama students (1.5B–70B)
```

Cost (Nature supplementary, excluding V3 pretraining): R1-Zero 101k H800-hours, R1 41k, about $294k in total.

**What to steal:** with a verifier, try RL directly on a strong base model; fix side-effects with small targeted rewards rather than a big learned RM; interleave RL and SFT (rejection sampling is AlphaZero's expert iteration in LLM form); add learned-RM rewards late and briefly; distil reasoning into small models with SFT.

## 14.12 Agentic and multi-turn RL (2025–2026)

The frontier moved from "one prompt → one answer → verifier" to **multi-turn trajectories with tools**: search, code execution, shells, browsers. The model is trained inside the agent harness of `06`.

| System | Environment and reward | Notable |
|---|---|---|
| **SWE-RL** (Meta) | GitHub PR history; reward = similarity of the generated patch to the real one | 41% SWE-bench Verified; improved out-of-domain reasoning too |
| **DeepSWE** (Agentica, Together) | 4.5k sandboxed tasks; +1 if the selected tests pass within 5 min, else 0 | Pure RL from Qwen3-32B, 64 H100s × 6 days, 512 parallel containers; "GRPO++": clip-high, no KL, no std normalisation, leave-one-out advantage, masking of timed-out trajectories |
| **Search-R1** | Interleaved search calls; exact-match outcome reward | **Retrieved tokens are masked from the loss**: never train the model to "generate" tool output |
| **ReTool** (ByteDance) | Code interpreter interleaved with reasoning | Cold-start SFT then RL; emergent code self-correction |
| **RAGEN / StarPO** | Multi-turn toy and agent envs | The "echo trap": reward variance collapses and gradients spike; fixes: trajectory filtering, a critic |
| **GiGPO** (NeurIPS 2025) | ALFWorld, WebShop | Step-level advantages by grouping actions taken from identical states across trajectories; critic-free |
| **Kimi K2** (Moonshot) | 3,000+ real tools + 20,000+ synthetic, sandboxes | Verifiable-reward gym plus a self-critique rubric reward for non-verifiable tasks |
| **DeepSeek-V3.2** (Dec 2025) | 1,827 synthesised environments, 85k+ agentic prompts | Rule rewards plus a generative reward model with per-prompt rubrics; post-training compute above 10% of pretraining |

**Asynchronous RL.** Agent rollouts vary wildly in length, and a synchronous loop waits for the slowest. AReaL fully decouples generation from training (up to 2.8× faster); PipelineRL swaps in new weights mid-generation (~2×). The cost is slightly off-policy data; correct it with truncated importance sampling, sequence masking, or a CISPO-style loss.

**What to steal:** executable, sandboxed verifiers; mask tokens the policy did not generate; filter or mask truncated trajectories rather than punishing them; curate difficulty so groups have non-zero reward variance; scale environment diversity; use step-level credit or a critic for long horizons.

# 15. Cross-Cutting Lessons

| Pattern | Seen in | Use it when |
|---|---|---|
| **Imitation first, then RL** | AlphaGo, AlphaStar, InstructGPT, R1, VLAs | You have demonstrations |
| **Pure RL from a strong prior with a perfect verifier** | AlphaGo Zero, R1-Zero, DeepSWE | An exact verifier and a capable starting point |
| **Self-play / population / league** | AlphaGo, OpenAI Five, AlphaStar | Adversarial or multi-agent environments |
| **Search + network, distil the search into the network** | AlphaZero, MuZero, AlphaDev | A simulator and a discrete action space |
| **Asymmetric actor-critic / teacher-student** | Dactyl, ANYmal, tokamak, AlphaStar | Training-time information exceeds deployment-time information |
| **Domain randomisation / ADR** | Dactyl, Rubik's, ANYmal, tokamak | Any train/deploy distribution gap |
| **Massive parallel simulation** | Rudin, OpenAI Five, AlphaZero, DeepSWE | Always: environment throughput is the bottleneck |
| **Shaped reward annealed to the true objective** | OpenAI Five | Long horizons, sparse terminal reward |
| **Automatic curriculum** | ADR, terrain levels, PFSP, pass-rate filters | Always: the learning signal lives at the edge of ability |
| **KL leash to a reference policy** | AlphaStar, InstructGPT, R1 | Starting from a good prior you must not forget |
| **Hard safety layer outside the policy** | Cooling, tokamak, AlphaChip masking | Physical or high-stakes deployment |
| **Multi-objective selection + human review** | GT Sophy, tokamak | The reward is a proxy for a fuzzy goal |
| **Strong non-RL baselines** | AlphaChip debate | Combinatorial optimisation |

---

# Part D — Learning Path and References

# 16. A 12-Week Study Plan

| Week | Study | Build |
|---|---|---|
| 1 | Sutton & Barto ch. 1–6; Silver lectures 1–5 | Tabular Q-learning and SARSA on FrozenLake / CliffWalking (start from §2.4) |
| 2 | S&B ch. 9–10, 13; Silver 6–7; Karpathy "Pong from Pixels" | REINFORCE with a baseline on CartPole, from scratch |
| 3 | Spinning Up (key concepts, VPG, PPO); CS285 policy-gradient and actor-critic lectures | PPO on CartPole/LunarLander; compare with CleanRL's numbers (§4.1) |
| 4 | DQN paper; Rainbow; CS285 value-based lectures | DQN on Atari Pong with CleanRL as reference (§2.6) |
| 5 | "37 PPO implementation details"; Andy Jones "Debugging RL" | PPO on MuJoCo HalfCheetah/Hopper; 3 seeds; confidence bands |
| 6 | SAC/TD3 papers; CS285 off-policy lectures | SAC on the same tasks; compare sample efficiency with PPO (§4.4) |
| 7 | AlphaGo Zero / AlphaZero papers; MuZero video | AlphaZero for Connect-4 or Othello (§4.6) |
| 8 | Offline RL (CQL/IQL), DAgger; CS285 offline lectures | BC vs IQL on D4RL/Minari datasets (§4.5) |
| 9 | InstructGPT; RLHF book ch. 1–8; `04` §4–§6 | Reward model + DPO on a small model with TRL (§4.3) |
| 10 | DeepSeekMath (GRPO), DeepSeek-R1, DAPO; `04` §7 | GRPO on GSM8K with Qwen2.5-0.5B/1.5B + Unsloth; plot reward, entropy, length (§4.2, §9) |
| 11 | Agentic RL: Search-R1, DeepSWE, GiGPO; reward-hacking papers | Multi-turn tool-use RL with tool-output masking |
| 12 | Your use case | Fill in the §7 worksheet, build the reward and env, run the §9 recipe, write it up |

# 17. Videos, Courses, and Blogs (links verified October 2026)

**Foundations**
- **David Silver — UCL RL Course (2015)**: the classic 10 lectures. [Playlist](https://www.youtube.com/playlist?list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ) · [slides](https://davidstarsilver.wordpress.com/teaching/)
- **DeepMind x UCL RL Lecture Series (2021)**: 13 lectures, a more modern treatment. [Playlist](https://www.youtube.com/playlist?list=PLqYmG7hTraZDVH599EItlEWsUOsJbAodm)
- **Stanford CS234 (Emma Brunskill, 2024)**. [Playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rN4wG6Nk6sNpTEbuOSosZdX) · [course page](https://web.stanford.edu/class/cs234/)
- **Sutton & Barto, *Reinforcement Learning: An Introduction*** (2nd ed.), free. [Book](http://incompleteideas.net/book/the-book-2nd.html) · [PDF](http://incompleteideas.net/book/RLbook2020.pdf)
- **Hugging Face Deep RL Course**: hands-on. [Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction)
- **AlphaGo — The Movie**: motivation, not maths. [Video](https://www.youtube.com/watch?v=WXuK6gekU1Y)

**Deep RL**
- **Berkeley CS285 (Sergey Levine)**: the most thorough deep RL course. [Course](https://rail.eecs.berkeley.edu/deeprlcourse/) · [Fall 2023 lectures](https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps)
- **Stanford CS224R (Chelsea Finn)**: a robotics flavour. [Playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rPwxE0ONYRa_itZFdaKCylL)
- **Pieter Abbeel — Foundations of Deep RL** (6 lectures): the best compact overview. [Playlist](https://www.youtube.com/playlist?list=PLwRJQ4m4UJjNymuBM9RdmB3Z9N5-0IlY0)
- **OpenAI Spinning Up**: key concepts, clean implementations, a key-papers list. [Site](https://spinningup.openai.com/en/latest/)
- **Deep RL Bootcamp 2017**: John Schulman's [Policy Gradients](https://www.youtube.com/watch?v=S_gwYj1Q-44) and [TRPO/PPO](https://www.youtube.com/watch?v=xvRrgxcpaHY) lectures are must-watch. [Site](https://sites.google.com/view/deep-rl-bootcamp/lectures)
- **DeepMind — AlphaGo Zero: Starting from scratch**. [Video](https://www.youtube.com/watch?v=tXlM99xPQC8) · **Yannic Kilcher — MuZero explained**. [Video](https://www.youtube.com/watch?v=We20YSAJZSE)

**RL for LLMs**
- **Andrej Karpathy — Deep Dive into LLMs like ChatGPT (2025)**: the whole pipeline with a strong RL section. [Video](https://www.youtube.com/watch?v=7xTGNNLPyMI)
- **John Schulman — RLHF: Progress and Challenges** (2023). [Video](https://www.youtube.com/watch?v=hhiLw5Q_UFg) · **on Dwarkesh Patel** (2024). [Video](https://www.youtube.com/watch?v=Wo95ob_s_NI)
- **Nathan Lambert — RLHF Book** (free) and **Post-Training Course (2026)**. [Book](https://rlhfbook.com/) · [Playlist](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)
- **Stanford CS336**: 2025 lectures [15 — SFT/RLHF](https://www.youtube.com/watch?v=Dfu7vC9jo4w), [16 — RL 1](https://www.youtube.com/watch?v=46f2QTDB08Q), [17 — RL 2](https://www.youtube.com/watch?v=JdGFdViaOJk); 2026 [Post-training — RLVR](https://www.youtube.com/watch?v=dIFAi87Ws4E)
- **Yannic Kilcher — GRPO explained (DeepSeekMath)**. [Video](https://www.youtube.com/watch?v=bAWV_yrqx4w) · **Umar Jamil — RLHF & PPO with maths and PyTorch**. [Video](https://www.youtube.com/watch?v=qGyFrqc34yc)

**Blogs and practical reading**
- Lilian Weng: [A (Long) Peek into RL](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) · [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) · [Reward Hacking in RL](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/)
- Andrej Karpathy: [Deep RL: Pong from Pixels](https://karpathy.github.io/2016/05/31/rl/)
- Huang et al.: [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- Alex Irpan: [Deep RL Doesn't Work Yet](https://www.alexirpan.com/2018/02/14/rl-hard.html) · Andy Jones: [Debugging RL Systems](https://andyljones.com/posts/rl-debugging.html)
- Docs: [TRL GRPOTrainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) · [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) · [verl](https://github.com/volcengine/verl)

# 18. Paper List

**Foundations and classic deep RL**
1. Mnih et al. — *Human-level control through deep RL* (DQN), Nature 2015 — [link](https://www.nature.com/articles/nature14236)
2. Hessel et al. — *Rainbow* (2017) — [arXiv:1710.02298](https://arxiv.org/abs/1710.02298)
3. Schulman et al. — *GAE* (2015) — [arXiv:1506.02438](https://arxiv.org/abs/1506.02438); *PPO* (2017) — [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
4. Haarnoja et al. — *Soft Actor-Critic* (2018) — [arXiv:1801.01290](https://arxiv.org/abs/1801.01290); Fujimoto et al. — *TD3* (2018) — [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
5. Hafner et al. — *DreamerV3* (2023) — [arXiv:2301.04104](https://arxiv.org/abs/2301.04104); Hansen et al. — *TD-MPC2* (2023) — [arXiv:2310.16828](https://arxiv.org/abs/2310.16828)
6. Kostrikov et al. — *IQL* (2021) — [arXiv:2110.06169](https://arxiv.org/abs/2110.06169); Kumar et al. — *CQL* (2020) — [arXiv:2006.04779](https://arxiv.org/abs/2006.04779)

**Planning and self-play**
7. Silver et al. — *AlphaGo*, Nature 2016 — [link](https://www.nature.com/articles/nature16961); *AlphaGo Zero*, Nature 2017 — [link](https://www.nature.com/articles/nature24270); *AlphaZero*, Science 2018 — [link](https://www.science.org/doi/10.1126/science.aar6404)
8. Schrittwieser et al. — *MuZero* — [arXiv:1911.08265](https://arxiv.org/abs/1911.08265)
9. Berner et al. — *OpenAI Five* (2019) — [arXiv:1912.06680](https://arxiv.org/abs/1912.06680); Vinyals et al. — *AlphaStar*, Nature 2019 — [link](https://www.nature.com/articles/s41586-019-1724-z)

**Real-world control and discovery**
10. OpenAI — *Learning Dexterous In-Hand Manipulation* (2018) — [arXiv:1808.00177](https://arxiv.org/abs/1808.00177); *Solving Rubik's Cube with a Robot Hand* (2019) — [arXiv:1910.07113](https://arxiv.org/abs/1910.07113)
11. Hwangbo et al. (2019) — [arXiv:1901.08652](https://arxiv.org/abs/1901.08652); Lee et al. (2020) — [arXiv:2010.11251](https://arxiv.org/abs/2010.11251); Rudin et al. — *Learning to Walk in Minutes* (2021) — [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
12. Wurman et al. — *GT Sophy*, Nature 2022 — [link](https://www.nature.com/articles/s41586-021-04357-7); Degrave et al. — *Magnetic control of tokamak plasmas*, Nature 2022 — [link](https://www.nature.com/articles/s41586-021-04301-9)
13. Fawzi et al. — *AlphaTensor*, Nature 2022 — [link](https://www.nature.com/articles/s41586-022-05172-4); Mankowitz et al. — *AlphaDev*, Nature 2023 — [link](https://www.nature.com/articles/s41586-023-06004-9)
14. Chen et al. — *Top-K Off-Policy Correction for a REINFORCE Recommender* (2019) — [arXiv:1812.02353](https://arxiv.org/abs/1812.02353)
15. Mirhoseini et al. — *A graph placement methodology for fast chip design*, Nature 2021 — [link](https://www.nature.com/articles/s41586-021-03544-w); read with Cheng et al. — [arXiv:2302.11014](https://arxiv.org/abs/2302.11014) and Goldie et al. — *That Chip Has Sailed* — [arXiv:2411.10053](https://arxiv.org/abs/2411.10053)

**RL for LLMs**
16. Ouyang et al. — *InstructGPT* (2022) — [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
17. Rafailov et al. — *DPO* (2023) — [arXiv:2305.18290](https://arxiv.org/abs/2305.18290); Ahmadian et al. — *Back to Basics: RLOO* (2024) — [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
18. Shao et al. — *DeepSeekMath (GRPO)* (2024) — [arXiv:2402.03300](https://arxiv.org/abs/2402.03300); DeepSeek-AI — *DeepSeek-R1* (2025) — [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) · [Nature](https://www.nature.com/articles/s41586-025-09422-z)
19. Yu et al. — *DAPO* (2025) — [arXiv:2503.14476](https://arxiv.org/abs/2503.14476); Liu et al. — *Dr. GRPO* (2025) — [arXiv:2503.20783](https://arxiv.org/abs/2503.20783); Zheng et al. — *GSPO* (2025) — [arXiv:2507.18071](https://arxiv.org/abs/2507.18071); MiniMax — *MiniMax-M1 (CISPO)* (2025) — [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)
20. Khatri et al. — *The Art of Scaling RL Compute (ScaleRL)* (2025) — [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)
21. Yue et al. — *Does RL Really Incentivize Reasoning Capacity…?* (2025) — [arXiv:2504.13837](https://arxiv.org/abs/2504.13837); NVIDIA — *ProRL* (2025) — [arXiv:2505.24864](https://arxiv.org/abs/2505.24864)
22. Cui et al. — *The Entropy Mechanism of RL for Reasoning LMs* (2025) — [arXiv:2505.22617](https://arxiv.org/abs/2505.22617); Shao et al. — *Spurious Rewards* (2025) — [arXiv:2506.10947](https://arxiv.org/abs/2506.10947); Gunjal et al. — *Rubrics as Rewards* (2025) — [arXiv:2507.17746](https://arxiv.org/abs/2507.17746)

**Agentic RL and reward hacking**
23. Wei et al. — *SWE-RL* (2025) — [arXiv:2502.18449](https://arxiv.org/abs/2502.18449); [DeepSWE blog](https://www.together.ai/blog/deepswe)
24. Jin et al. — *Search-R1* (2025) — [arXiv:2503.09516](https://arxiv.org/abs/2503.09516); Feng et al. — *ReTool* (2025) — [arXiv:2504.11536](https://arxiv.org/abs/2504.11536)
25. Wang et al. — *RAGEN* (2025) — [arXiv:2504.20073](https://arxiv.org/abs/2504.20073); Feng et al. — *GiGPO* (2025) — [arXiv:2505.10978](https://arxiv.org/abs/2505.10978)
26. Kimi Team — *Kimi K2* (2025) — [arXiv:2507.20534](https://arxiv.org/abs/2507.20534); Fu et al. — *AReaL* (2025) — [arXiv:2505.24298](https://arxiv.org/abs/2505.24298); *PipelineRL* (2025) — [arXiv:2509.19128](https://arxiv.org/abs/2509.19128)
27. Baker et al. — *Monitoring Reasoning Models for Misbehavior* (2025) — [arXiv:2503.11926](https://arxiv.org/abs/2503.11926); MacDiarmid et al. — *Natural emergent misalignment from reward hacking* (2025) — [arXiv:2511.18397](https://arxiv.org/abs/2511.18397)

> Figures, framework features and default hyperparameters move quickly. Everything here was checked in October 2026; re-verify library defaults against the docs for your installed version.
