import numpy as np
import pandas as pd
import pytest

from src.config import make_model
from src.data import rating_scale
from src.noise import apply_noise, draw_noise, noisy_train


def make_train(dataset, n=20000):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"u": rng.integers(0, 50, n), "i": rng.integers(0, 40, n),
                         "rating": rng.choice(rating_scale(dataset), n)})


@pytest.mark.parametrize("dataset", ["ml-1m", "ml-latest-small"])
def test_noise_changes_the_right_number_to_another_valid_rating(dataset, tmp_path):
    train = make_train(dataset)
    before = train.copy()
    for rate in (0.0, 0.05, 0.1, 0.2):
        noisy = noisy_train(train, dataset, rate, seed=1, folder=tmp_path)
        changed = noisy["rating"] != train["rating"]
        assert changed.sum() == round(rate * len(train))
        assert (changed == noisy["corrupted"]).all()
        assert noisy["rating"].isin(rating_scale(dataset)).all()
        assert noisy[["u", "i"]].equals(train[["u", "i"]])
    assert train.equals(before)  # the clean ratings are never modified


def test_same_seed_same_noise_and_rates_are_nested(tmp_path):
    train = make_train("ml-1m")
    drawn = noisy_train(train, "ml-1m", 0.2, seed=2, folder=tmp_path)
    reloaded = noisy_train(train, "ml-1m", 0.2, seed=2, folder=tmp_path)
    assert drawn.equals(reloaded)
    small = noisy_train(train, "ml-1m", 0.05, seed=2, folder=tmp_path)
    c = small["corrupted"]
    assert drawn["corrupted"][c].all()
    assert (drawn["rating"][c] == small["rating"][c]).all()
    other = noisy_train(train, "ml-1m", 0.2, seed=3, folder=tmp_path)
    assert not drawn["corrupted"].equals(other["corrupted"])


def test_wrong_ratings_are_equally_likely():
    _, values = draw_noise(np.full(100_000, 4.0), rating_scale("ml-1m"), seed=0, max_rate=1.0)
    share = pd.Series(values).value_counts(normalize=True)
    assert set(share.index) == {1.0, 2.0, 3.0, 5.0}
    assert share.to_numpy() == pytest.approx(0.25, abs=0.01)


def test_errors(tmp_path):
    train = make_train("ml-1m")
    noisy_train(train, "ml-1m", 0.1, seed=0, folder=tmp_path)
    with pytest.raises(ValueError):  # saved noise must not be used on other data
        noisy_train(train.iloc[1:], "ml-1m", 0.1, seed=0, folder=tmp_path)
    with pytest.raises(ValueError):
        apply_noise(train, np.arange(10), np.ones(10), rate=0.5)


def test_saved_settings_build_every_model():
    for name in ("popularity-count", "popularity-positive", "item_knn", "mf", "huber_mf",
                 "adaptive_huber_mf"):
        make_model(name, "ml-1m", seed=1)
    mf, huber = vars(make_model("mf", "ml-1m")), vars(make_model("huber_mf", "ml-1m"))
    adaptive = vars(make_model("adaptive_huber_mf", "ml-1m"))
    assert huber.items() <= adaptive.items()
    assert {k: v for k, v in huber.items() if k != "delta"} == mf  # only the loss differs


def test_item_noise_hits_only_some_items_with_the_same_total(tmp_path):
    train = make_train("ml-1m")
    noisy = noisy_train(train, "ml-1m", 0.2, seed=0, folder=tmp_path, kind="items")
    assert noisy["corrupted"].sum() == round(0.2 * len(train))
    assert ((noisy["rating"] != train["rating"]) == noisy["corrupted"]).all()
    hit = noisy.groupby("i")["corrupted"].transform("any")
    assert 0.4 <= hit.mean() < 0.45
    assert noisy["corrupted"][hit].mean() == pytest.approx(0.5, abs=0.06)
    small = noisy_train(train, "ml-1m", 0.05, seed=0, folder=tmp_path, kind="items")
    assert noisy["corrupted"][small["corrupted"]].all()
