"""How many steps each optimizer needs, and how well it fits a logistic model."""
import numpy as np

from optim import SGD, Adam, Momentum, RMSProp, ill_conditioned_quadratic, logistic_loss_grad, rosenbrock


def steps_to(opt, grad, x0, loss, target, max_steps=20000):
    x = np.array(x0, dtype=float)
    for i in range(max_steps):
        if loss(x) < target:
            return i, x
        x = opt.step(x, grad(x))
    return max_steps, x


print("== ill-conditioned quadratic, f = 0.5*(x0^2 + 5000*x1^2), start (10, 10)")
loss, grad = ill_conditioned_quadratic(5000.0)
print(f"start loss {loss(np.array([10.0, 10.0])):.1f}, target 1e-2")
for name, opt in [("SGD lr=1e-4", SGD(lr=1e-4)),
                  ("momentum lr=1e-4 b=0.9", Momentum(lr=1e-4, beta=0.9)),
                  ("rmsprop lr=0.01", RMSProp(lr=0.01)),
                  ("adam lr=0.05", Adam(lr=0.05))]:
    steps, x = steps_to(opt, grad, [10.0, 10.0], loss, 1e-2)
    print(f"  {name:<26} steps={steps:<6} final loss={loss(x):.3e}")

print()
print("== Rosenbrock from (-1.2, 1.0), 5000 steps")
for name, opt in [("SGD lr=1e-4", SGD(lr=1e-4)),
                  ("momentum lr=1e-4 b=0.9", Momentum(lr=1e-4, beta=0.9)),
                  ("rmsprop lr=0.01", RMSProp(lr=0.01)),
                  ("adam lr=0.05", Adam(lr=0.05))]:
    x = np.array([-1.2, 1.0])
    for _ in range(5000):
        _, g = rosenbrock(x)
        x = opt.step(x, g)
    print(f"  {name:<26} final loss={rosenbrock(x)[0]:.6f}  x={x.round(4)}")

print()
print("== logistic regression on synthetic 2-class data (4000 x 12), 300 passes")
rng = np.random.default_rng(0)
X = rng.normal(size=(4000, 12))
w_true = rng.normal(size=12) * 0.8
p = 1.0 / (1.0 + np.exp(-X @ w_true))
y = (rng.random(4000) < p).astype(float)
Xtr, ytr, Xte, yte = X[:3000], y[:3000], X[3000:], y[3000:]
loss_fn, grad_fn = logistic_loss_grad(Xtr, ytr, l2=1e-3)
for name, opt in [("SGD lr=0.5", SGD(lr=0.5)),
                  ("momentum lr=0.1", Momentum(lr=0.1, beta=0.9)),
                  ("rmsprop lr=0.01", RMSProp(lr=0.01)),
                  ("adam lr=0.05", Adam(lr=0.05))]:
    w = np.zeros(X.shape[1])
    for _ in range(300):
        w = opt.step(w, grad_fn(w))
    test_acc = (((1.0 / (1.0 + np.exp(-Xte @ w))) > 0.5).astype(float) == yte).mean()
    print(f"  {name:<26} train loss={loss_fn(w):.4f}  test acc={test_acc:.4f}")
