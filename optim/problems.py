"""Objective functions with analytic gradients."""
from __future__ import annotations

import numpy as np


def ill_conditioned_quadratic(scale: float = 50.0):
    """f(x) = 0.5 * (x0^2 + scale * x1^2): a long thin valley along x0."""
    A = np.diag([1.0, scale])

    def loss(x):
        return 0.5 * float(x @ A @ x)

    def grad(x):
        return A @ x

    return loss, grad


def rosenbrock(x):
    """Classic non-convex test function. Returns (loss, grad)."""
    loss = (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2
    grad = np.array([
        -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2),
        200.0 * (x[1] - x[0] ** 2),
    ])
    return float(loss), grad


def logistic_loss_grad(X, y, l2: float = 1e-3):
    """Binary logistic regression loss and gradient (mean log-loss + l2)."""
    y = np.asarray(y, dtype=float)

    def loss(w):
        z = X @ w
        # numerically stable log(1 + exp(-y z))
        ll = np.logaddexp(0.0, -y * z).mean()
        return float(ll + 0.5 * l2 * float(w @ w))

    def grad(w):
        z = X @ w
        s = 1.0 / (1.0 + np.exp(-np.clip(y * z, -30, 30)))
        g = -(X * (y * (1.0 - s))[:, None]).mean(axis=0)
        return g + l2 * w

    return loss, grad
