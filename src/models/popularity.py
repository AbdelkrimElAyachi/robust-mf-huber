"""Popularity baseline: the same ranking for everybody, computed on TRAIN only.

mode="count":    popularity = number of ratings the item received.
                 Note: rating-value noise cannot change this (a noisy rating is
                 still a rating), so it is a flat line on degradation curves.
mode="positive": popularity = number of ratings >= 4. This one IS affected by
                 noise, because noise can turn a 5 into a 2 and vice versa.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Popularity:
    def __init__(self, mode: str = "count", relevance_threshold: float = 4.0):
        if mode not in ("count", "positive"):
            raise ValueError(mode)
        self.mode = mode
        self.threshold = relevance_threshold

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "Popularity":
        rows = train if self.mode == "count" else train[train["rating"] >= self.threshold]
        self.pop = np.bincount(rows["i"].to_numpy(), minlength=n_items).astype(np.float64)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.tile(self.pop, (len(users), 1))
