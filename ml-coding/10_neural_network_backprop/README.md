# 10 · Neural Network (MLP) with Backpropagation

## Definition
A **Multi-Layer Perceptron (MLP)** stacks linear layers with **non-linear activations** between them. **Backpropagation** applies the **chain rule** layer by layer, from the loss back to the inputs, to get the gradient of the loss with respect to every weight. **Gradient descent** then updates the weights.

Without the non-linearity, any stack of linear layers collapses into a single linear layer.

## Architecture used here
`X (n×d) → Linear(W1, b1) → ReLU → Linear(W2, b2) → Softmax → Cross-Entropy`

## Forward pass

| Step | Formula | Shape |
|---|---|---|
| Hidden pre-activation | $Z_1 = X W_1 + b_1$ | n × h |
| Hidden activation | $A_1 = \text{ReLU}(Z_1) = \max(0, Z_1)$ | n × h |
| Output logits | $Z_2 = A_1 W_2 + b_2$ | n × K |
| Probabilities | $P = \text{softmax}(Z_2)$ | n × K |
| Loss | $L = -\frac{1}{n}\sum_i \log P_{i, y_i}$ | scalar |

## Backward pass (chain rule)

| Gradient | Formula |
|---|---|
| $\frac{\partial L}{\partial Z_2}$ | $dZ_2 = \frac{1}{n}(P - Y)$ |
| $\frac{\partial L}{\partial W_2}$ | $dW_2 = A_1^\top dZ_2$ |
| $\frac{\partial L}{\partial b_2}$ | $db_2 = \sum_i dZ_2$ |
| $\frac{\partial L}{\partial A_1}$ | $dA_1 = dZ_2 W_2^\top$ |
| $\frac{\partial L}{\partial Z_1}$ | $dZ_1 = dA_1 \odot \mathbb{1}[Z_1 > 0]$ (ReLU derivative) |
| $\frac{\partial L}{\partial W_1}$ | $dW_1 = X^\top dZ_1$ |
| $\frac{\partial L}{\partial b_1}$ | $db_1 = \sum_i dZ_1$ |

**Shape rule to remember:** a weight's gradient always has the same shape as the weight. For $Z = AW$, the gradients are $dW = A^\top dZ$ and $dA = dZ\, W^\top$.

## Activations and their derivatives

| Activation | f(z) | f'(z) |
|---|---|---|
| Sigmoid | $\frac{1}{1+e^{-z}}$ | $f(1-f)$ |
| Tanh | $\tanh z$ | $1 - f^2$ |
| ReLU | $\max(0,z)$ | $\mathbb{1}[z>0]$ |
| Leaky ReLU | $\max(\alpha z, z)$ | $1$ if $z>0$, else $\alpha$ |

## Weight initialisation
- **Xavier/Glorot** (tanh, sigmoid): $W \sim \mathcal{N}(0, \frac{2}{d_{in}+d_{out}})$.
- **He** (ReLU): $W \sim \mathcal{N}(0, \frac{2}{d_{in}})$.
- Never initialise every weight to zero: all neurons would stay identical (no symmetry breaking).

## Pseudo-algorithm (mini-batch SGD)
```
init W1, W2 with He init; b1, b2 = 0
for epoch in 1..E:
    shuffle data
    for each mini-batch (Xb, yb):
        # forward
        Z1 = Xb @ W1 + b1;  A1 = relu(Z1)
        Z2 = A1 @ W2 + b2;  P  = softmax(Z2)
        # backward
        dZ2 = (P - onehot(yb)) / batch_size
        dW2 = A1.T @ dZ2;   db2 = dZ2.sum(0)
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = Xb.T @ dZ1;   db1 = dZ1.sum(0)
        # update
        W -= lr * dW  for every parameter
```

## Complexity
$O(n(dh + hK))$ per epoch, for both the forward and the backward pass.

## Interview follow-ups
- **Vanishing gradients:** sigmoid and tanh saturate, so their derivatives approach 0 and deep nets stop learning. Fixes: ReLU, residual connections, BatchNorm or LayerNorm, careful init.
- **Exploding gradients:** gradient clipping, smaller learning rate, normalisation.
- **Dead ReLU:** if a neuron's input is always negative, its gradient is always 0. Use Leaky ReLU or a lower learning rate.
- **Regularisation:** L2 (weight decay), dropout (randomly zero activations with probability p during training and scale the rest by 1/(1−p)), early stopping, data augmentation.
- **Verify backprop with a gradient check** (see [09_softmax_regression](../09_softmax_regression/)).
