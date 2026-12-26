"""Top-K ranking metrics and rating-error metrics.

Ranking metrics use binary relevance: an item is relevant for a user if its
held-out rating is >= the relevance threshold (4 in this project).
"""
from __future__ import annotations

import numpy as np


def precision_recall_ndcg_at_k(
    ranked: np.ndarray, relevant: set, k: int
) -> tuple[float, float, float]:
    """Metrics for ONE user.

    ranked: item indices, best first (at least k long).
    relevant: set of relevant item indices (must be non-empty).
    """
    top = ranked[:k]
    hits = np.array([1.0 if it in relevant else 0.0 for it in top])
    n_hits = hits.sum()
    precision = n_hits / k
    recall = n_hits / len(relevant)
    # DCG: position 1 has discount log2(2)=1, position 2 log2(3), ...
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((hits * discounts).sum())
    idcg = float(discounts[: min(len(relevant), k)].sum())
    ndcg = dcg / idcg
    return float(precision), float(recall), ndcg


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
