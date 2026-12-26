import numpy as np
import pytest

from src.models.huber_mf import HuberMF, huber_loss
from src.models.mf import MF
from tests.test_models import ratings


def test_huber_loss_values_on_both_sides_of_delta():
    assert huber_loss(np.array([0.5, -0.5, 1.0, 4.0, -4.0]), 1.0) == pytest.approx(
        [0.125, 0.125, 0.5, 3.5, 3.5])
    # no jump at delta
    assert huber_loss(np.array(2 - 1e-9), 2.0) == pytest.approx(huber_loss(np.array(2 + 1e-9), 2.0))


def test_psi_is_the_derivative_of_the_loss():
    model, eps = HuberMF(delta=1.0), 1e-6
    e = np.array([-4.0, -1.2, -0.5, 0.0, 0.3, 0.9, 1.1, 4.0])
    numerical = (huber_loss(e + eps, 1.0) - huber_loss(e - eps, 1.0)) / (2 * eps)
    assert model._psi(e, None) == pytest.approx(numerical, abs=1e-6)
    assert model._psi(np.array([0.5, 4.0, -4.0]), None) == pytest.approx([0.5, 1.0, -1.0])


def test_full_gradient_matches_numerical_gradient():
    df = ratings()
    u, i, r = df["u"].to_numpy(), df["i"].to_numpy(), df["rating"].to_numpy()
    model = HuberMF(delta=0.8, k=4, reg=0.1)
    model._init_params(r, 30, 12, np.random.default_rng(1))

    def loss():
        e = r - (model.mu + model.bu[u] + model.bi[i] + (model.P[u] * model.Q[i]).sum(1))
        assert (np.abs(e) > 0.8).any() and (np.abs(e) < 0.8).any()
        l2 = model.bu[u] ** 2 + model.bi[i] ** 2 + (model.P[u] ** 2 + model.Q[i] ** 2).sum(1)
        return np.mean(huber_loss(e, 0.8) + 0.5 * model.reg * l2)

    grads = model._gradients(u, i, r)
    for name, where in [("P", (3, 1)), ("Q", (5, 2)), ("bu", (7,)), ("bi", (2,))]:
        param, eps = getattr(model, name), 1e-6
        param[where] += eps
        up = loss()
        param[where] -= 2 * eps
        down = loss()
        param[where] += eps
        assert grads[name][where] == pytest.approx((up - down) / (2 * eps), abs=1e-6)


def test_huge_delta_gives_exactly_the_squared_loss_model():
    df = ratings()
    a = MF(k=4, epochs=5, seed=1).fit(df, 30, 12)
    b = HuberMF(delta=1e9, k=4, epochs=5, seed=1).fit(df, 30, 12)
    for name in ("P", "Q", "bu", "bi"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_delta_must_be_positive():
    with pytest.raises(ValueError):
        HuberMF(delta=0)
