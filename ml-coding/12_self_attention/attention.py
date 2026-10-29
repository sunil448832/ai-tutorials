"""Scaled dot-product attention and multi-head self-attention in NumPy (forward pass)."""
import numpy as np


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q: (..., n_q, d_k), K: (..., n_k, d_k), V: (..., n_k, d_v). mask: True = blocked."""
    d_k = Q.shape[-1]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, -1e9, scores)
    weights = softmax(scores, axis=-1)
    return weights @ V, weights


def causal_mask(n):
    return np.triu(np.ones((n, n), dtype=bool), k=1)  # block j > i


def positional_encoding(n, d_model):
    pos = np.arange(n)[:, None]
    i = np.arange(d_model // 2)[None, :]
    angles = pos / (10000 ** (2 * i / d_model))
    pe = np.zeros((n, d_model))
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


class MultiHeadSelfAttention:
    def __init__(self, d_model, n_heads, seed=0):
        assert d_model % n_heads == 0
        rng = np.random.default_rng(seed)
        self.h = n_heads
        self.d_k = d_model // n_heads
        scale = 1 / np.sqrt(d_model)
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, scale, (d_model, d_model)) for _ in range(4))

    def _split(self, x):
        n = x.shape[0]
        return x.reshape(n, self.h, self.d_k).transpose(1, 0, 2)  # (h, n, d_k)

    def __call__(self, X, causal=False):
        n = X.shape[0]
        Q, K, V = self._split(X @ self.Wq), self._split(X @ self.Wk), self._split(X @ self.Wv)
        mask = causal_mask(n) if causal else None
        out, weights = scaled_dot_product_attention(Q, K, V, mask)  # (h, n, d_k)
        concat = out.transpose(1, 0, 2).reshape(n, self.h * self.d_k)
        return concat @ self.Wo, weights


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, d_model, heads = 5, 16, 4
    X = rng.normal(size=(n, d_model)) + positional_encoding(n, d_model)

    mha = MultiHeadSelfAttention(d_model, heads)
    out, w = mha(X, causal=True)
    print("output shape:", out.shape, "| weights shape:", w.shape)
    print("each attention row sums to 1:", np.allclose(w.sum(-1), 1))
    print("head 0 causal weights (upper triangle should be 0):\n", w[0].round(3))
