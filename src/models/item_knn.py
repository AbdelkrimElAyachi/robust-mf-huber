"""Item-Based collaborative filtering, following the course (TP5).

Similarity between items i and j, using only the users who rated BOTH:
    sim(i,j) = sum(x_ui * x_uj) / (sqrt(sum(x_ui^2)) * sqrt(sum(x_uj^2)))
    centered=False: x_ui = r_ui                    (plain cosine)
    centered=True:  x_ui = r_ui - mean rating of i (centred cosine)
Pairs with fewer than min_common common users get 0. Shrinkage multiplies the
similarity by n/(n + shrinkage), n = number of common users.

For a user u and an item i, the neighbours are the k items rated by u that are
most similar to i (positive similarity only):
    predict = sum(sim * r_uj) / sum(sim)   estimated rating
    score   = the same value        if ranking="mean"
              sum(sim * r_uj)       if ranking="sum" (rewards items that have
                                    many strong neighbours, not only one)
Without any neighbour, predict falls back to the item's mean rating.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


class ItemKNN:
    def __init__(
        self,
        k: int = 20,
        min_common: int = 5,
        shrinkage: float = 10.0,
        centered: bool = False,
        ranking: str = "sum",
        rating_range: tuple[float, float] = (0.5, 5.0),
    ):
        if ranking not in ("mean", "sum"):
            raise ValueError(ranking)
        self.k = k
        self.min_common = min_common
        self.shrinkage = shrinkage
        self.centered = centered
        self.ranking = ranking
        self.rating_range = rating_range

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int) -> "ItemKNN":
        u, i = train["u"].to_numpy(), train["i"].to_numpy()
        r = train["rating"].to_numpy(np.float64)
        counts = np.bincount(i, minlength=n_items)
        sums = np.bincount(i, weights=r, minlength=n_items)
        self.item_mean = np.where(counts > 0, sums / np.maximum(counts, 1), r.mean())

        x = r - self.item_mean[i] if self.centered else r
        shape = (n_users, n_items)
        X = sparse.csr_matrix((x, (u, i)), shape=shape)
        X2 = sparse.csr_matrix((x**2, (u, i)), shape=shape)
        B = sparse.csr_matrix((np.ones(len(r)), (u, i)), shape=shape)
        self.R = sparse.csr_matrix((r, (u, i)), shape=shape)

        # Built block by block, to keep the memory use low.
        self.sim = np.zeros((n_items, n_items), dtype=np.float32)
        Xt, X2t, Bt = X.T.tocsr(), X2.T.tocsr(), B.T.tocsr()
        for start in range(0, n_items, 512):
            rows = slice(start, start + 512)
            common = (Bt[rows] @ B).toarray()
            num = (Xt[rows] @ X).toarray()
            den = np.sqrt((X2t[rows] @ B).toarray() * (Bt[rows] @ X2).toarray())
            sim = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
            sim[common < self.min_common] = 0.0
            if self.shrinkage > 0:
                sim *= common / (common + self.shrinkage)
            self.sim[rows] = sim
        np.fill_diagonal(self.sim, 0.0)
        return self

    def _neighbour_sums(self, user: int, items) -> tuple[np.ndarray, np.ndarray]:
        """sum(sim * rating) and sum(sim) over the k nearest rated neighbours."""
        lo, hi = self.R.indptr[user], self.R.indptr[user + 1]
        rated, ratings = self.R.indices[lo:hi], self.R.data[lo:hi]
        # sim is symmetric: reading rows of `rated` is faster than columns
        sims = np.maximum(self.sim[rated][:, items].T, 0.0)
        if len(rated) > self.k:
            nearest = np.argpartition(-sims, self.k - 1, axis=1)[:, : self.k]
            sims = np.take_along_axis(sims, nearest, axis=1)
            ratings = ratings[nearest]
        return (sims * ratings).sum(axis=1), sims.sum(axis=1)

    def _estimate(self, num, den, items) -> np.ndarray:
        est = np.divide(num, den, out=self.item_mean[items].copy(), where=den > 0)
        return np.clip(est, *self.rating_range)

    def score(self, users: np.ndarray) -> np.ndarray:
        everything = slice(None)
        out = np.empty((len(users), len(self.item_mean)))
        for row, u in enumerate(users):
            num, den = self._neighbour_sums(u, everything)
            out[row] = num if self.ranking == "sum" else self._estimate(num, den, everything)
        return out

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        users, items = np.asarray(users), np.asarray(items)
        out = np.empty(len(users))
        covered = np.zeros(len(users), dtype=bool)
        for u in np.unique(users):
            idx = np.flatnonzero(users == u)
            num, den = self._neighbour_sums(u, items[idx])
            out[idx] = self._estimate(num, den, items[idx])
            covered[idx] = den > 0
        self.coverage = float(covered.mean())  # share predicted without fallback
        return out
