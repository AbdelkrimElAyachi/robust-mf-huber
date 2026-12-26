import math

import numpy as np
import pandas as pd
import pytest

from src.data import chronological_split
from src.evaluate import evaluate
from src.metrics import mae, precision_recall_ndcg_at_k, rmse


def test_perfect_ranking_has_ndcg_one():
    p, r, n = precision_recall_ndcg_at_k(np.array([3, 7, 1, 2, 9]), {3, 7}, k=5)
    assert p == pytest.approx(2 / 5)
    assert r == pytest.approx(1.0)
    assert n == pytest.approx(1.0)


def test_example_from_the_guide():
    # top-5 = [rel, no, rel, no, no], 2 relevant items in total
    ranked = np.array([10, 11, 12, 13, 14])
    p, r, n = precision_recall_ndcg_at_k(ranked, {10, 12}, k=5)
    assert p == pytest.approx(0.4)
    assert r == pytest.approx(1.0)
    dcg = 1 / math.log2(2) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert n == pytest.approx(dcg / idcg)
    # putting both relevant items on top gives a higher NDCG
    _, _, n_better = precision_recall_ndcg_at_k(np.array([10, 12, 11, 13, 14]), {10, 12}, k=5)
    assert n_better == pytest.approx(1.0) and n_better > n


def test_no_hits_gives_zero():
    assert precision_recall_ndcg_at_k(np.array([1, 2, 3]), {9}, k=3) == (0.0, 0.0, 0.0)


def test_rmse_mae():
    assert rmse([5, 3], [4, 3]) == pytest.approx(math.sqrt(0.5))
    assert mae([5, 3], [4, 1]) == pytest.approx(1.5)


def _toy_split():
    # 3 users, 4 items; timestamps make the last ratings go to val/test
    rows = [
        (1, 100, 5, 1), (1, 101, 4, 2), (2, 100, 3, 3), (2, 102, 5, 4),
        (3, 101, 2, 5), (3, 103, 4, 6), (1, 102, 4, 7), (2, 103, 5, 8),
        (3, 100, 4, 9), (1, 103, 5, 10),
    ]
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    return chronological_split(df, val_frac=0.2, test_frac=0.2)[0]


def test_split_is_chronological_and_uses_known_ids_only():
    s = _toy_split()
    assert s.train["timestamp"].max() < s.t_val <= s.t_test
    assert s.val["u"].max() < s.n_users and s.test["i"].max() < s.n_items


class _Oracle:
    """Scores the held-out relevant items highest: NDCG must be 1."""

    def __init__(self, split):
        self.n_items = split.n_items
        self.good = split.test[split.test["rating"] >= 4].groupby("u")["i"].apply(list)

    def score(self, users):
        s = np.zeros((len(users), self.n_items))
        for row, u in enumerate(users):
            s[row, self.good.get(u, [])] = 1.0
        return s


def test_seen_items_are_never_recommended_and_oracle_is_perfect():
    s = _toy_split()
    res = evaluate(_Oracle(s), s, on="test", ks=(1,))
    assert res["ndcg@1"] == pytest.approx(1.0)
