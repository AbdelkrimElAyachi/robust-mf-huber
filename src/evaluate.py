"""Evaluate any model on validation or test, following the project protocol.

- Candidates = every item known in train (full ranking, no negative sampling).
- Items the user has already seen are excluded from the candidates:
  train items always; when evaluating on test, validation items too.
- A test item is relevant if rating >= 4. Users without any relevant
  held-out item are skipped for ranking metrics (no NDCG is defined for them).

A model must provide:
    score(users: np.ndarray) -> np.ndarray of shape (len(users), n_items)
and, optionally (for RMSE / MAE):
    predict(users: np.ndarray, items: np.ndarray) -> np.ndarray
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Split
from .metrics import mae, precision_recall_ndcg_at_k, rmse

KS = (5, 10, 20)
RELEVANCE_THRESHOLD = 4.0


def _seen_items(split: Split, on: str) -> dict[int, np.ndarray]:
    parts = [split.train] if on == "val" else [split.train, split.val]
    seen = pd.concat(parts)[["u", "i"]]
    return {u: g.to_numpy() for u, g in seen.groupby("u")["i"]}


def evaluate(
    model,
    split: Split,
    on: str = "test",
    ks: tuple[int, ...] = KS,
    batch_size: int = 512,
    return_per_user: bool = False,
):
    """Return a dict of averaged metrics (and optionally a per-user DataFrame,
    needed later for the paired bootstrap)."""
    held_out = split.val if on == "val" else split.test
    relevant = (
        held_out[held_out["rating"] >= RELEVANCE_THRESHOLD].groupby("u")["i"].apply(set)
    )
    users = relevant.index.to_numpy()
    seen = _seen_items(split, on)
    kmax = max(ks)

    rows = []
    for start in range(0, len(users), batch_size):
        batch = users[start : start + batch_size]
        scores = np.asarray(model.score(batch), dtype=np.float64).copy()
        for row, u in enumerate(batch):
            if u in seen:
                scores[row, seen[u]] = -np.inf
        # top-kmax per row, then sort those kmax by score (descending)
        top = np.argpartition(-scores, kmax, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        for row, u in enumerate(batch):
            rec = {"u": int(u), "n_relevant": len(relevant[u])}
            for k in ks:
                p, r, n = precision_recall_ndcg_at_k(top[row], relevant[u], k)
                rec[f"precision@{k}"], rec[f"recall@{k}"], rec[f"ndcg@{k}"] = p, r, n
            rows.append(rec)

    per_user = pd.DataFrame(rows)
    result = {"n_users_ranked": len(per_user)}
    for col in per_user.columns:
        if "@" in col:
            result[col] = float(per_user[col].mean())

    if getattr(model, "predict", None) is not None:
        pred = model.predict(held_out["u"].to_numpy(), held_out["i"].to_numpy())
        result["rmse"] = rmse(held_out["rating"].to_numpy(), pred)
        result["mae"] = mae(held_out["rating"].to_numpy(), pred)

    return (result, per_user) if return_per_user else result
