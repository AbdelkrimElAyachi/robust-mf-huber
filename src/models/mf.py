"""Matrix Factorization with biases, trained by mini-batch Adam.

    prediction(u, i) = mu + b_u + b_i + p_u . q_i
    loss = mean over ratings of  0.5 * e^2 + 0.5 * reg * (b_u^2 + b_i^2 + |p_u|^2 + |q_i|^2)
    with e = rating - prediction

The data term enters the gradient only through `_psi(e, u)`, the derivative of
the loss with respect to e. For the squared loss it is e itself, so one huge
error pulls the model without any limit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


class MF:
    def __init__(
        self,
        k: int = 32,
        reg: float = 0.05,
        lr: float = 0.005,
        epochs: int = 20,
        batch_size: int = 4096,
        seed: int = 0,
        rating_range: tuple[float, float] = (0.5, 5.0),
    ):
        self.k = k
        self.reg = reg
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.rating_range = rating_range

    def _psi(self, e: np.ndarray, u: np.ndarray) -> np.ndarray:
        return e

    def _epoch_ratings(self, u, i, r, rng):
        """The examples used in one epoch: here, simply the training ratings."""
        return u, i, r

    def _start_epoch(self, epoch: int, u, i, r) -> None:
        """Called before each epoch; adaptive models update their thresholds here."""

    def _gradients(self, u, i, r) -> dict[str, np.ndarray]:
        n = len(r)
        pu, qi = self.P[u], self.Q[i]
        e = r - (self.mu + self.bu[u] + self.bi[i] + np.einsum("ij,ij->i", pu, qi))
        g = self._psi(e, u)
        # S @ x adds up the rows of x that belong to the same user (or item)
        ones, pos = np.ones(n), np.arange(n)
        Su = sparse.csr_matrix((ones, (u, pos)), shape=(len(self.P), n))
        Si = sparse.csr_matrix((ones, (i, pos)), shape=(len(self.Q), n))
        return {
            "P": Su @ (self.reg * pu - g[:, None] * qi) / n,
            "Q": Si @ (self.reg * qi - g[:, None] * pu) / n,
            "bu": Su @ (self.reg * self.bu[u] - g) / n,
            "bi": Si @ (self.reg * self.bi[i] - g) / n,
        }

    def _init_params(self, r, n_users, n_items, rng) -> None:
        self.mu = float(r.mean())
        self.P = rng.normal(0, 0.05, (n_users, self.k))
        self.Q = rng.normal(0, 0.05, (n_items, self.k))
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)

    def fit(self, train: pd.DataFrame, n_users: int, n_items: int, on_epoch=None) -> "MF":
        """on_epoch(model, epoch) is called after each epoch (used for tuning)."""
        u, i = train["u"].to_numpy(), train["i"].to_numpy()
        r = train["rating"].to_numpy(np.float64)
        rng = np.random.default_rng(self.seed)
        self._init_params(r, n_users, n_items, rng)

        names = ("P", "Q", "bu", "bi")
        m = {x: np.zeros_like(getattr(self, x)) for x in names}
        v = {x: np.zeros_like(getattr(self, x)) for x in names}
        b1, b2, step = 0.9, 0.999, 0
        for epoch in range(1, self.epochs + 1):
            self._start_epoch(epoch, u, i, r)
            eu, ei, er = self._epoch_ratings(u, i, r, rng)
            order = rng.permutation(len(er))
            for start in range(0, len(er), self.batch_size):
                b = order[start : start + self.batch_size]
                grads = self._gradients(eu[b], ei[b], er[b])
                step += 1
                for x in names:
                    # Adam, written in place because it runs on every batch
                    g = grads[x]
                    m[x] *= b1
                    m[x] += (1 - b1) * g
                    g *= g
                    g *= 1 - b2
                    v[x] *= b2
                    v[x] += g
                    size = np.sqrt(v[x], out=g)
                    size /= np.sqrt(1 - b2**step)
                    size += 1e-8
                    np.divide(m[x], size, out=size)
                    size *= self.lr / (1 - b1**step)
                    getattr(self, x)[...] -= size
            if on_epoch is not None:
                on_epoch(self, epoch)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.mu + self.bu[users][:, None] + self.bi + self.P[users] @ self.Q.T

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        dot = np.einsum("ij,ij->i", self.P[users], self.Q[items])
        return np.clip(self.mu + self.bu[users] + self.bi[items] + dot, *self.rating_range)
