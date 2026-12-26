"""Huber Matrix Factorization with one threshold delta_u PER USER.

    delta_u = clip(c * 1.4826 * MAD_u, delta_min, delta_max)

MAD_u = median(|e - median(e)|) over the training errors e of user u. It measures
how spread out the user's errors are, and a few extreme errors hardly change it.
1.4826 makes it comparable to a standard deviation for normally distributed errors.

- Users with fewer than n_min training ratings use the global `delta`.
- The first `warmup` epochs use the global `delta` for everyone, because the
  errors mean nothing before the model has learned. Then every delta_u is
  recomputed at the start of each epoch.
Only the (possibly noisy) training ratings are used: the model never knows
which ratings were corrupted.
"""
from __future__ import annotations

import numpy as np

from .huber_mf import HuberMF


def grouped_median(x: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Median of x in each group (nan for an empty group)."""
    x = x[np.lexsort((x, group))]
    count = np.bincount(group, minlength=n_groups)
    start = np.cumsum(count) - count
    out = np.full(n_groups, np.nan)
    ok = count > 0
    low, high = start[ok] + (count[ok] - 1) // 2, start[ok] + count[ok] // 2
    out[ok] = (x[low] + x[high]) / 2
    return out


class AdaptiveHuberMF(HuberMF):
    def __init__(
        self,
        delta: float = 0.5,
        c: float = 0.6,
        delta_min: float = 0.1,
        delta_max: float = 2.0,
        n_min: int = 20,
        warmup: int = 1,
        **mf_settings,
    ):
        super().__init__(delta=delta, **mf_settings)
        if not 0 < delta_min <= delta_max:
            raise ValueError("need 0 < delta_min <= delta_max")
        self.c = c
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.n_min = n_min
        self.warmup = warmup

    def user_deltas(self, e: np.ndarray, u: np.ndarray, n_users: int) -> np.ndarray:
        center = grouped_median(e, u, n_users)
        mad = grouped_median(np.abs(e - center[u]), u, n_users)
        delta_u = np.clip(self.c * 1.4826 * mad, self.delta_min, self.delta_max)
        enough = np.bincount(u, minlength=n_users) >= self.n_min
        return np.where(enough, delta_u, self.delta)

    def _start_epoch(self, epoch: int, u, i, r) -> None:
        if epoch <= self.warmup:
            self.delta_u = np.full(len(self.P), float(self.delta))
        else:
            dot = np.einsum("ij,ij->i", self.P[u], self.Q[i])
            e = r - (self.mu + self.bu[u] + self.bi[i] + dot)
            self.delta_u = self.user_deltas(e, u, len(self.P))

    def _psi(self, e: np.ndarray, u: np.ndarray) -> np.ndarray:
        limit = self.delta_u[u]
        return np.clip(e, -limit, limit)
