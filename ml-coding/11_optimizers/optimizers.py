"""SGD, Momentum, RMSProp and Adam from scratch, compared on an ill-conditioned quadratic."""
import numpy as np


class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, theta, g):
        return theta - self.lr * g


class Momentum:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta, self.v = lr, beta, None

    def step(self, theta, g):
        self.v = g if self.v is None else self.beta * self.v + g
        return theta - self.lr * self.v


class RMSProp:
    def __init__(self, lr=0.01, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps, self.s = lr, rho, eps, None

    def step(self, theta, g):
        if self.s is None:
            self.s = np.zeros_like(g)
        self.s = self.rho * self.s + (1 - self.rho) * g ** 2
        return theta - self.lr * g / (np.sqrt(self.s) + self.eps)


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.weight_decay = weight_decay  # decoupled (AdamW)
        self.m = self.v = None
        self.t = 0

    def step(self, theta, g):
        if self.m is None:
            self.m, self.v = np.zeros_like(g), np.zeros_like(g)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)
        v_hat = self.v / (1 - self.b2 ** self.t)
        theta = theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return theta - self.lr * self.weight_decay * theta


if __name__ == "__main__":
    # f(x, y) = 0.5 * (x^2 + 50 y^2): elongated bowl, plain GD zig-zags along y
    A = np.diag([1.0, 50.0])
    loss = lambda th: 0.5 * th @ A @ th
    grad = lambda th: A @ th

    optimizers = {
        "SGD": SGD(lr=0.035),
        "Momentum": Momentum(lr=0.01, beta=0.9),
        "RMSProp": RMSProp(lr=0.05),
        "Adam": Adam(lr=0.1),
    }
    for name, opt in optimizers.items():
        theta = np.array([5.0, 2.0])
        for _ in range(200):
            theta = opt.step(theta, grad(theta))
        print(f"{name:9s} after 200 steps: theta={theta.round(5)}, loss={loss(theta):.2e}")
