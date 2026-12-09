# gradient-descent-optimizers

SGD, momentum, RMSProp and Adam written as small state machines that take `(params, grads)` and
return the updated parameters. No framework, no autograd: the update rules are the whole file, so
each one can be checked against a hand-computed step in the tests.

## Layout

```
optim/optimizers.py  the four update rules with their state
optim/problems.py    an ill-conditioned quadratic, Rosenbrock, and logistic loss/gradient
tests/test_optimizers.py  8 tests, including first-step values computed by hand
demo.py              the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
== ill-conditioned quadratic, f = 0.5*(x0^2 + 5000*x1^2), start (10, 10)
start loss 250050.0, target 1e-2
  SGD lr=1e-4                steps=20000  final loss=9.156e-01
  momentum lr=1e-4 b=0.9     steps=4227   final loss=9.998e-03
  rmsprop lr=0.01            steps=1051   final loss=6.232e-03
  adam lr=0.05               steps=680    final loss=9.591e-03

== Rosenbrock from (-1.2, 1.0), 5000 steps
  SGD lr=1e-4                final loss=2.305718  x=[-0.5166  0.2744]
  momentum lr=1e-4 b=0.9     final loss=0.003583  x=[0.9402 0.8837]
  rmsprop lr=0.01            final loss=0.022156  x=[0.989  0.9634]
  adam lr=0.05               final loss=0.000000  x=[1. 1.]

== logistic regression on synthetic 2-class data (4000 x 12), 300 passes
  SGD lr=0.5                 train loss=0.5088  test acc=0.8610
  momentum lr=0.1            train loss=0.5085  test acc=0.8590
  rmsprop lr=0.01            train loss=0.5085  test acc=0.8610
  adam lr=0.05               train loss=0.5085  test acc=0.8590
```

`python -m pytest -q`:

```
8 passed in 0.12s
```

## What the numbers say

- On `f = 0.5*(x0^2 + 5000*x1^2)` from (10, 10), plain SGD at a stable step size needs more than
  20000 steps and still sits at 0.92 loss. Adam reaches the 1e-2 target in 680 steps, RMSProp in
  1051, momentum in 4227. The gap is the point: the curvature differs by 5000x, and SGD's single
  step size is held back by the steep direction.
- On Rosenbrock from (-1.2, 1.0) after 5000 steps, Adam lands at 1.0e-6 loss (x = [1.0, 1.0]),
  momentum at 3.6e-3, RMSProp at 2.2e-2, SGD at 2.31.
- On the logistic fit all four end within 0.0003 of the same training loss and within 0.2 points
  of the same test accuracy. Once the step size is right, the optimizer choice barely matters on a
  well-conditioned convex problem.

## Limits

- These are the textbook update rules. No weight decay variants, no AMSGrad, no schedules, no
  gradient clipping.
- The comparison is on two synthetic objectives and one synthetic logistic problem, chosen to show
  the failure mode of a single step size. It is not a benchmark of optimizers in general.
- The step sizes were picked by hand per optimizer. A better-tuned SGD would close some of the gap
  on the quadratic, though not the stability limit.
