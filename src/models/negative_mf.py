"""MF models that also learn from items the user did NOT rate.

Extra experiment, not asked by the project sheet; the idea of sampling unrated
items as negative examples is used e.g. by Xue et al., IJCAI 2017 (DMF).

At each epoch, for each training rating we draw `negatives` random items that the
same user has not rated in train, and give them the target value 0. The model then
also sees who ignored an item, not only who rated it. Its output is a preference
score, no longer an estimated rating, so RMSE / MAE are not computed.

The same change is applied to the three losses: squared, Huber with one delta, and
Huber with one delta per user (still computed from the errors on real ratings).
"""
from __future__ import annotations

import numpy as np

from .adaptive_huber_mf import AdaptiveHuberMF
from .huber_mf import HuberMF
from .mf import MF


class WithNegatives:
    predict = None  # scores are not ratings

    def __init__(self, negatives: int = 4, **settings):
        super().__init__(**settings)
        self.negatives = negatives

    def _init_params(self, r, n_users, n_items, rng) -> None:
        super()._init_params(r, n_users, n_items, rng)
        self.mu /= 1 + self.negatives  # average target once the zeros are added

    def _epoch_ratings(self, u, i, r, rng):
        if self.negatives == 0:
            return u, i, r
        n_items = len(self.Q)
        rated = np.unique(u.astype(np.int64) * n_items + i)
        nu = np.repeat(u, self.negatives)
        ni = rng.integers(0, n_items, len(nu))
        for _ in range(100):  # draw again the items that the user has rated
            key = nu.astype(np.int64) * n_items + ni
            pos = np.minimum(np.searchsorted(rated, key), len(rated) - 1)
            bad = np.flatnonzero(rated[pos] == key)
            if len(bad) == 0:
                break
            ni[bad] = rng.integers(0, n_items, len(bad))
        else:  # users who rated almost everything: drop what is left
            keep = np.ones(len(nu), dtype=bool)
            keep[bad] = False
            nu, ni = nu[keep], ni[keep]
        return np.concatenate([u, nu]), np.concatenate([i, ni]), np.concatenate([r, np.zeros(len(nu))])


class NegativeMF(WithNegatives, MF):
    pass


class NegativeHuberMF(WithNegatives, HuberMF):
    pass


class NegativeAdaptiveHuberMF(WithNegatives, AdaptiveHuberMF):
    pass
