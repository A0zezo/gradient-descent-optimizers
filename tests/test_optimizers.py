import numpy as np
import pytest

from optim import SGD, Adam, Momentum, RMSProp, ill_conditioned_quadratic


def test_sgd_update_is_hand_computable():
    opt = SGD(lr=0.1)
    p = np.array([1.0, 2.0])
    out = opt.step(p, np.array([1.0, -1.0]))
    assert np.allclose(out, [0.9, 2.1])


def test_momentum_accumulates_velocity():
    opt = Momentum(lr=0.1, beta=0.9)
    p = np.zeros(1)
    p = opt.step(p, np.array([1.0]))        # v=1, p=-0.1
    p = opt.step(p, np.array([1.0]))        # v=1.9, p=-0.29
    assert np.allclose(p, [-0.29])
    assert np.allclose(opt.velocity, [1.9])


def test_rmsprop_first_step_is_sign_like():
    opt = RMSProp(lr=0.1)
    p = np.zeros(1)
    out = opt.step(p, np.array([4.0]))
    # sq = 0.1 * 16 = 1.6, sqrt = 1.2649, step = 0.1 * 4 / 1.2649
    assert np.allclose(out, [-0.1 * 4.0 / np.sqrt(1.6)], atol=1e-6)


def test_adam_first_step_takes_about_the_learning_rate():
    opt = Adam(lr=0.05)
    out = opt.step(np.zeros(2), np.array([3.0, -0.1]))
    # bias correction makes the first step ~lr * sign(g) for large |g|
    assert out[0] < 0 and abs(out[0]) < 0.05
    assert out[1] > 0 and abs(out[1]) < 0.05


def test_all_optimizers_reduce_a_quadratic():
    loss, grad = ill_conditioned_quadratic(50.0)
    for cls in (SGD, Momentum, RMSProp, Adam):
        opt = cls(lr=0.01) if cls is not SGD else cls(lr=0.01)
        x = np.array([10.0, 10.0])
        start = loss(x)
        for _ in range(2000):
            x = opt.step(x, grad(x))
        assert loss(x) < start * 1e-3, cls.__name__


def test_adam_needs_fewer_steps_than_sgd_on_a_badly_scaled_valley():
    # scale=5000 forces SGD to a tiny step size (lr * 5000 < 2 for stability),
    # so its progress along the x0 direction is glacial; Adam adapts per coordinate.
    loss, grad = ill_conditioned_quadratic(5000.0)

    def steps_to(opt, target=1e-2, max_steps=20000):
        x = np.array([10.0, 10.0])
        for i in range(max_steps):
            if loss(x) < target:
                return i
            x = opt.step(x, grad(x))
        return max_steps

    sgd = steps_to(SGD(lr=1e-4))
    adam = steps_to(Adam(lr=0.05))
    assert adam < sgd, (adam, sgd)


def test_state_persists_between_steps():
    opt = Adam(lr=0.01)
    x = np.zeros(3)
    opt.step(x, np.ones(3))
    assert opt.steps == 1
    assert opt.m is not None and opt.v is not None
    opt.step(x, np.ones(3))
    assert opt.steps == 2


def test_validation():
    for cls in (SGD, Momentum, RMSProp, Adam):
        with pytest.raises(ValueError):
            cls(lr=0.0)
    with pytest.raises(ValueError):
        Momentum(beta=1.0)
    with pytest.raises(ValueError):
        RMSProp(eps=0.0)
    with pytest.raises(ValueError):
        Adam(beta2=-0.1)
