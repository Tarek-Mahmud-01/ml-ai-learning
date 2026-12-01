"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_diabetes

spec = importlib.util.spec_from_file_location("day6_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# The 10 delivery orders (made for practice).
X = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9], dtype=float)
Y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44], dtype=float)


def diabetes_train():
    data = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(len(data))
    train = data.iloc[order[:309]]
    return train["bmi"].to_numpy(), train["target"].to_numpy()


def torch_sgd(x, y, alpha, steps, momentum=0.0):
    """The trusted answer: torch.optim.SGD on all rows, in float64."""
    xt, yt = torch.tensor(x), torch.tensor(y)
    p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.SGD([p], lr=alpha, momentum=momentum)
    for _ in range(steps):
        optimizer.zero_grad()
        (((p[0] * xt + p[1] - yt) ** 2).mean() / 2).backward()
        optimizer.step()
    return p.detach().numpy()


def test_gd_one_variable():
    path = practice.gd_one_variable(lambda v: 2 * (v - 3), 0.0, 0.1, 4)
    assert np.allclose(path, [0.0, 0.6, 1.08, 1.464, 1.7712])
    assert np.allclose(practice.gd_one_variable(lambda v: 2 * (v - 3), 0.0, 0.5, 2), [0.0, 3.0, 3.0])


def test_gradient_step():
    w, b = practice.gradient_step([1, 2, 3], [5, 7, 9], 1.0, 2.0, 0.1)
    assert np.isclose(w, 1 + 2 / 3) and np.isclose(b, 2.3)       # both from the OLD w and b
    w, b = practice.gradient_step(X, Y, 0.0, 0.0, 0.05)
    assert np.allclose([w, b], torch_sgd(X, Y, 0.05, 1))


def test_gradient_descent():
    w, b, steps = practice.gradient_descent(X, Y, 0.05)
    assert round(float(w), 4) == 3.0 and round(float(b), 4) == 15.0
    assert np.allclose([w, b], torch_sgd(X, Y, 0.05, steps))      # same path as the library
    short_w, short_b, short_steps = practice.gradient_descent(X, Y, 0.05, max_steps=3)
    assert short_steps == 3
    assert np.allclose([short_w, short_b], torch_sgd(X, Y, 0.05, 3))

    x, y = diabetes_train()
    z = (x - x.mean()) / x.std()
    w, b, steps = practice.gradient_descent(z, y, 0.1)
    assert np.allclose([w, b], np.polyfit(z, y, 1), atol=1e-5)
    assert steps < 1000


def test_max_learning_rate():
    limit = practice.max_learning_rate(X)
    assert np.isclose(limit, 2 / (16 + np.sqrt(250)))
    assert np.isclose(practice.max_learning_rate((X - X.mean()) / X.std()), 2.0)

    def gap_after(alpha, steps=3000):
        w = b = 0.0
        for _ in range(steps):
            d = w * X + b - Y
            w, b = w - alpha * np.mean(d * X), b - alpha * np.mean(d)
            if abs(w) > 1e9:
                return np.inf
        return np.mean((w * X + b - Y) ** 2) / 2 - 1.9

    assert gap_after(0.98 * limit) < 1e-3          # just below the limit: converges
    assert gap_after(1.02 * limit) > 1e3           # just above the limit: diverges


def test_unscale():
    z = (X - X.mean()) / X.std()
    w_z, b_z = np.polyfit(z, Y, 1)
    w, b = practice.unscale(w_z, b_z, X.mean(), X.std())
    assert np.isclose(w, 3.0) and np.isclose(b, 15.0)


def test_minibatches():
    batches = practice.minibatches(10, 3, np.random.default_rng(0))
    assert [len(part) for part in batches] == [3, 3, 3, 1]
    joined = np.concatenate(batches)
    assert sorted(joined.tolist()) == list(range(10))
    assert joined.tolist() != list(range(10))                    # shuffled
    again = np.concatenate(practice.minibatches(10, 3, np.random.default_rng(0)))
    assert again.tolist() == joined.tolist()                     # same seed, same order
    rng = np.random.default_rng(5)
    first = np.concatenate(practice.minibatches(100, 10, rng))
    second = np.concatenate(practice.minibatches(100, 10, rng))
    assert first.tolist() != second.tolist()                     # a new shuffle each epoch


def test_momentum_step():
    p, v = practice.momentum_step(0.0, 0.0, -6.0, 0.1, 0.9)
    assert np.isclose(p, 0.6) and np.isclose(v, -6.0)

    p, v = np.zeros(2), np.zeros(2)
    for _ in range(20):
        d = p[0] * X + p[1] - Y
        grad = np.array([np.mean(d * X), np.mean(d)])
        old_p = p.copy()
        new_p, v = practice.momentum_step(p, v, grad, 0.02, 0.9)
        assert np.allclose(p, old_p)                             # the input must not change
        p = new_p
    assert np.allclose(p, torch_sgd(X, Y, 0.02, 20, momentum=0.9))
