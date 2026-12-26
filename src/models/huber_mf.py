"""Matrix Factorization with the Huber loss and one threshold delta for everyone.

    loss(e) = 0.5 * e^2                  if |e| <= delta
              delta * (|e| - delta / 2)  otherwise

Its derivative is e, limited to [-delta, +delta]: small errors count as with the
squared loss, but a huge error cannot pull the model harder than delta.
Everything else (biases, L2, Adam, random start) is the same as in MF, so the
loss is the only difference between the two models.
"""
from __future__ import annotations

import numpy as np

from .mf import MF


def huber_loss(e: np.ndarray, delta) -> np.ndarray:
    a = np.abs(e)
    return np.where(a <= delta, 0.5 * e**2, delta * (a - 0.5 * delta))


class HuberMF(MF):
    def __init__(self, delta: float = 1.0, **mf_settings):
        if not delta > 0:
            raise ValueError("delta must be positive")
        super().__init__(**mf_settings)
        self.delta = delta

    def _psi(self, e: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.clip(e, -self.delta, self.delta)
