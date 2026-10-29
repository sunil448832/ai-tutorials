# 12 · Scaled Dot-Product Attention & Multi-Head Self-Attention

## Definition
**Attention** lets each token build its output as a **weighted average of the values of all tokens**. The weights come from how well its **query** matches each token's **key**.

In **self-attention**, Q, K and V are all linear projections of the same input sequence. It is the core building block of Transformers (BERT, GPT), and senior DS interviews increasingly ask candidates to code it.

## Formulas

| Item | Formula | Shape |
|---|---|---|
| Input | $X$ | (n, d_model) |
| Projections | $Q = XW_Q,\; K = XW_K,\; V = XW_V$ | (n, d_k) |
| Scores | $S = \frac{QK^\top}{\sqrt{d_k}}$ | (n, n) |
| Causal mask | $S_{ij} = -\infty$ for $j > i$ | (n, n) |
| Weights | $A = \text{softmax}(S)$ row-wise | (n, n) |
| Output | $\text{Attention}(Q,K,V) = AV$ | (n, d_k) |
| Multi-head | $\text{head}_i = \text{Attention}(XW_Q^i, XW_K^i, XW_V^i)$ | (n, d_k) each |
| | $\text{MHA}(X) = \text{Concat}(\text{head}_1..\text{head}_h)W_O$ | (n, d_model) |
| Head dimension | $d_k = d_{model} / h$ | |

**Why divide by $\sqrt{d_k}$?** If the entries of q and k have zero mean and unit variance, then $q\cdot k$ has variance $d_k$. Large dot products push softmax into saturation (almost one-hot), where gradients are tiny. Scaling brings the variance back to 1.

**Why multiple heads?** Each head can attend to a different kind of relationship (syntax, position, semantics) in its own subspace, for the same total compute.

**Positional encoding:** attention is permutation-invariant, so order must be injected. The sinusoidal version is $PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d})$ and $PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d})$.

## Pseudo-algorithm (multi-head)
```
Q = X @ Wq; K = X @ Wk; V = X @ Wv                    # (n, d_model)
split each into h heads -> (h, n, d_k)
for each head (vectorised as a batched matmul):
    S = Q_h @ K_h.T / sqrt(d_k)                         # (n, n)
    if causal: S[upper triangle] = -inf
    A = softmax(S, axis=-1)
    O_h = A @ V_h                                       # (n, d_k)
concat heads -> (n, d_model)
return concat @ Wo
```

## Complexity
- Time: $O(n^2 d)$.
- Memory: $O(n^2)$ for the attention matrix. This quadratic cost is why long-context models use FlashAttention, sparse attention or linear attention.

## Interview follow-ups
- **Self vs cross attention:** in cross-attention, Q comes from the decoder while K and V come from the encoder output.
- **Causal mask:** used in decoders (GPT) so a token can't see future tokens. Padding masks hide pad tokens.
- **KV cache:** during autoregressive generation, cache past K and V so each new token costs $O(n)$ instead of recomputing everything.
- **Transformer block:** `x = x + MHA(LN(x)); x = x + FFN(LN(x))` (pre-norm), with residuals and LayerNorm.
