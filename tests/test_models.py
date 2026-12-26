import numpy as np
import pandas as pd
import pytest

from src.models.item_knn import ItemKNN
from src.models.mf import MF


def ratings(n_users=30, n_items=12, density=0.6, seed=0):
    rng = np.random.default_rng(seed)
    u, i = np.nonzero(rng.random((n_users, n_items)) < density)
    return pd.DataFrame({"u": u, "i": i, "rating": rng.integers(1, 6, len(u)).astype(float)})


@pytest.mark.parametrize("centered", [False, True])
def test_item_knn_matches_the_formula_written_with_loops(centered):
    df = ratings()
    k, min_common, shrink = 3, 4, 10
    model = ItemKNN(k, min_common, shrink, centered, "mean", (1, 5)).fit(df, 30, 12)
    r = {(u, i): x for u, i, x in df.itertuples(index=False)}
    mean = df.groupby("i")["rating"].mean()

    def sim(i, j):
        common = [u for u in range(30) if (u, i) in r and (u, j) in r]
        if i == j or len(common) < min_common:
            return 0.0
        a = np.array([r[u, i] - (mean[i] if centered else 0) for u in common])
        b = np.array([r[u, j] - (mean[j] if centered else 0) for u in common])
        n = len(common)
        return a @ b / np.sqrt((a @ a) * (b @ b)) * n / (n + shrink)

    for u in range(5):
        for i in range(12):
            assert model.sim[i, (i + 1) % 12] == pytest.approx(sim(i, (i + 1) % 12), abs=1e-5)
            near = sorted(((sim(i, j), r[u, j]) for j in range(12) if (u, j) in r), reverse=True)
            near = [(s, x) for s, x in near[:k] if s > 0]
            expected = sum(s * x for s, x in near) / sum(s for s, _ in near) if near else mean[i]
            assert model.predict([u], [i])[0] == pytest.approx(expected, abs=1e-4)
            assert model.score(np.array([u]))[0, i] == pytest.approx(expected, abs=1e-4)


def test_mf_gradient_matches_numerical_gradient():
    df = ratings()
    u, i, r = df["u"].to_numpy(), df["i"].to_numpy(), df["rating"].to_numpy()
    model = MF(k=4, reg=0.1)
    model._init_params(r, 30, 12, np.random.default_rng(1))
    model.bu += 0.1
    model.bi -= 0.2

    def loss():
        e = r - (model.mu + model.bu[u] + model.bi[i] + (model.P[u] * model.Q[i]).sum(1))
        l2 = model.bu[u] ** 2 + model.bi[i] ** 2 + (model.P[u] ** 2 + model.Q[i] ** 2).sum(1)
        return np.mean(0.5 * e**2 + 0.5 * model.reg * l2)

    grads = model._gradients(u, i, r)
    for name, where in [("P", (3, 1)), ("Q", (5, 2)), ("bu", (7,)), ("bi", (2,))]:
        param, eps = getattr(model, name), 1e-6
        param[where] += eps
        up = loss()
        param[where] -= 2 * eps
        down = loss()
        param[where] += eps
        assert grads[name][where] == pytest.approx((up - down) / (2 * eps), abs=1e-6)


def test_mf_learns_and_is_reproducible():
    df = ratings()
    a = MF(k=4, epochs=200, lr=0.02, seed=3, rating_range=(1, 5)).fit(df, 30, 12)
    b = MF(k=4, epochs=200, lr=0.02, seed=3, rating_range=(1, 5)).fit(df, 30, 12)
    assert np.array_equal(a.P, b.P)
    err = df["rating"] - a.predict(df["u"].to_numpy(), df["i"].to_numpy())
    assert np.sqrt((err**2).mean()) < 0.7 * df["rating"].std()
