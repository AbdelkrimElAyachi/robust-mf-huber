import numpy as np
import pytest

from src.models.adaptive_huber_mf import AdaptiveHuberMF, grouped_median
from src.models.huber_mf import HuberMF
from tests.test_models import ratings


def test_grouped_median_matches_numpy():
    rng = np.random.default_rng(0)
    group, x = rng.integers(0, 9, 200), rng.normal(size=200)
    group[group == 4] = 5  # group 4 is empty
    got = grouped_median(x, group, 9)
    for g in range(9):
        assert np.isnan(got[4]) if g == 4 else got[g] == pytest.approx(np.median(x[group == g]))


def test_user_deltas_by_hand():
    # user 0: median 0, distances 0.2 0.1 0 0.1 3 -> MAD 0.1 (the 3 does not matter)
    # user 1: median 0, distances 2 1 0 1 2       -> MAD 1
    # user 2: only 2 ratings -> global delta
    e = np.array([-0.2, -0.1, 0, 0.1, 3, -2, -1, 0, 1, 2, 5, -5], dtype=float)
    u = np.array([0] * 5 + [1] * 5 + [2] * 2)
    m = AdaptiveHuberMF(delta=0.5, c=1.0, delta_min=0.01, delta_max=9, n_min=5)
    assert m.user_deltas(e, u, 4) == pytest.approx([0.14826, 1.4826, 0.5, 0.5])
    m.delta_min, m.delta_max = 0.3, 1.0
    assert m.user_deltas(e, u, 4) == pytest.approx([0.3, 1.0, 0.5, 0.5])


def test_each_rating_uses_the_limit_of_its_user():
    m = AdaptiveHuberMF()
    m.delta_u = np.array([0.5, 2.0])
    got = m._psi(np.array([3.0, 3.0, -3.0, 0.1]), np.array([0, 1, 0, 1]))
    assert got == pytest.approx([0.5, 2.0, -0.5, 0.1])


@pytest.mark.parametrize("same", [{"n_min": 10**9}, {"delta_min": 0.7, "delta_max": 0.7}])
def test_without_adaptation_it_is_exactly_global_huber(same):
    df = ratings()
    a = HuberMF(delta=0.7, k=4, epochs=5, seed=1).fit(df, 30, 12)
    b = AdaptiveHuberMF(delta=0.7, k=4, epochs=5, seed=1, **same).fit(df, 30, 12)
    for name in ("P", "Q", "bu", "bi"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_deltas_differ_between_users_after_warmup():
    df = ratings()
    seen = []
    AdaptiveHuberMF(k=4, epochs=3, n_min=2, warmup=1).fit(
        df, 30, 12, on_epoch=lambda m, _: seen.append(np.ptp(m.delta_u)))
    assert seen[0] == 0 and seen[1] > 0 and seen[2] > 0
