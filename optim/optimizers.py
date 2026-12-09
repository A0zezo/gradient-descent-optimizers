"""SGD, momentum, RMSProp and Adam, written as plain state machines.

Each optimizer keeps its own state and returns the updated parameters, so the
update rules can be checked against hand-computed values in the tests.
"""
from __future__ import annotations

import numpy as np


class Optimizer:
    name = "base"

    def __init__(self, lr: float = 0.01):
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr
        self.steps = 0

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class SGD(Optimizer):
    name = "sgd"

    def step(self, params, grads):
        self.steps += 1
        return params - self.lr * grads


class Momentum(Optimizer):
    name = "momentum"

    def __init__(self, lr: float = 0.01, beta: float = 0.9):
        super().__init__(lr)
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in [0, 1)")
        self.beta = beta
        self.velocity = None

    def step(self, params, grads):
        self.steps += 1
        if self.velocity is None:
            self.velocity = np.zeros_like(params)
        self.velocity = self.beta * self.velocity + grads
        return params - self.lr * self.velocity


class RMSProp(Optimizer):
    name = "rmsprop"

    def __init__(self, lr: float = 0.01, beta: float = 0.9, eps: float = 1e-8):
        super().__init__(lr)
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta must be in [0, 1)")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.beta = beta
        self.eps = eps
        self.sq = None

    def step(self, params, grads):
        self.steps += 1
        if self.sq is None:
            self.sq = np.zeros_like(params)
        self.sq = self.beta * self.sq + (1.0 - self.beta) * grads ** 2
        return params - self.lr * grads / (np.sqrt(self.sq) + self.eps)


class Adam(Optimizer):
    name = "adam"

    def __init__(self, lr: float = 0.01, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        super().__init__(lr)
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("betas must be in [0, 1)")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = None
        self.v = None

    def step(self, params, grads):
        self.steps += 1
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * grads ** 2
        m_hat = self.m / (1.0 - self.beta1 ** self.steps)
        v_hat = self.v / (1.0 - self.beta2 ** self.steps)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
