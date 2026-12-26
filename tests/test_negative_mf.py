import numpy as np

from src.models.adaptive_huber_mf import AdaptiveHuberMF
from src.models.huber_mf import HuberMF
from src.models.mf import MF
from src.models.negative_mf import NegativeAdaptiveHuberMF, NegativeHuberMF, NegativeMF
from tests.test_models import ratings


def test_negatives_are_unrated_items_with_target_zero():
    df = ratings()
    u, i, r = df["u"].to_numpy(), df["i"].to_numpy(), df["rating"].to_numpy()
    model = NegativeMF(negatives=3, k=4)
    rng = np.random.default_rng(0)
    model._init_params(r, 30, 12, rng)
    eu, ei, er = model._epoch_ratings(u, i, r, rng)
    n = len(r)
    assert np.array_equal(eu[:n], u) and np.array_equal(ei[:n], i) and np.array_equal(er[:n], r)
    assert (er[n:] == 0).all() and n < len(er) <= 4 * n
    assert not set(zip(u, i)) & set(zip(eu[n:], ei[n:]))


def test_a_user_who_rated_everything_does_not_block_the_draw():
    df = ratings(n_users=5, n_items=6, density=1.1)
    NegativeMF(negatives=2, k=2, epochs=1).fit(df, 5, 6)


def test_without_negatives_it_is_exactly_mf():
    df = ratings()
    a = MF(k=4, epochs=5, seed=1).fit(df, 30, 12)
    b = NegativeMF(negatives=0, k=4, epochs=5, seed=1).fit(df, 30, 12)
    assert np.array_equal(a.P, b.P) and np.array_equal(a.bi, b.bi)


def test_the_three_losses_without_negatives_are_the_original_models():
    df = ratings()
    pairs = [(HuberMF, NegativeHuberMF), (AdaptiveHuberMF, NegativeAdaptiveHuberMF)]
    for original, extended in pairs:
        a = original(delta=0.5, k=4, epochs=5, seed=1).fit(df, 30, 12)
        b = extended(negatives=0, delta=0.5, k=4, epochs=5, seed=1).fit(df, 30, 12)
        assert np.array_equal(a.P, b.P) and np.array_equal(a.bi, b.bi)
        c = extended(negatives=2, delta=0.5, k=4, epochs=5, seed=1).fit(df, 30, 12)
        assert not np.array_equal(a.P, c.P)
