"""Data loading and the global chronological train / validation / test split.

Protocol (project sheet, section 06):
- one global time cutoff for everybody (no per-user split), so the model never
  trains on ratings that happen after the ratings it is evaluated on;
- validation and test are kept intact (noise is only ever added to train);
- validation and test keep only users and items that are known in train.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_ratings(dataset: str = "ml-latest-small") -> pd.DataFrame:
    """Return a DataFrame with columns user, item, rating, timestamp."""
    if dataset == "ml-latest-small":
        df = pd.read_csv(RAW_DIR / "ml-latest-small" / "ratings.csv")
        df = df.rename(columns={"userId": "user", "movieId": "item"})
    elif dataset == "ml-1m":
        df = pd.read_csv(
            RAW_DIR / "ml-1m" / "ratings.dat",
            sep="::",
            engine="python",
            names=["user", "item", "rating", "timestamp"],
        )
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    return df[["user", "item", "rating", "timestamp"]]


def rating_scale(dataset: str) -> np.ndarray:
    """All valid rating values (used by the noise injection)."""
    if dataset == "ml-latest-small":
        return np.arange(0.5, 5.01, 0.5)  # half stars: 0.5, 1.0, ..., 5.0
    if dataset == "ml-1m":
        return np.arange(1.0, 5.01, 1.0)  # whole stars: 1..5
    raise ValueError(f"unknown dataset: {dataset}")


@dataclass
class Split:
    """Ratings re-indexed with contiguous ids 0..n-1, built from train only."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    n_users: int
    n_items: int
    user_ids: np.ndarray  # user_ids[u] = original userId of index u
    item_ids: np.ndarray  # item_ids[i] = original movieId of index i
    t_val: int  # first timestamp of validation
    t_test: int  # first timestamp of test

    def summary(self) -> pd.DataFrame:
        rows = []
        for name, df in [("train", self.train), ("val", self.val), ("test", self.test)]:
            rows.append(
                {
                    "part": name,
                    "ratings": len(df),
                    "users": df["u"].nunique(),
                    "items": df["i"].nunique(),
                    "relevant (r>=4)": int((df["rating"] >= 4).sum()),
                }
            )
        return pd.DataFrame(rows)


def chronological_split(
    df: pd.DataFrame, val_frac: float = 0.1, test_frac: float = 0.1
) -> tuple[Split, dict]:
    """Global time split: oldest ratings -> train, then validation, then test.

    Returns the split and a dict of counts describing what the
    "known users/items" filter removed (to report in the paper).
    """
    df = df.sort_values(["timestamp", "user", "item"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    n_train = int(round(n * (1 - val_frac - test_frac)))
    n_val = int(round(n * val_frac))
    train = df.iloc[:n_train]
    val = df.iloc[n_train : n_train + n_val]
    test = df.iloc[n_train + n_val :]

    t_val = int(val["timestamp"].min())
    t_test = int(test["timestamp"].min())

    # Index users and items from TRAIN only.
    user_ids = np.sort(train["user"].unique())
    item_ids = np.sort(train["item"].unique())
    u_map = pd.Series(np.arange(len(user_ids)), index=user_ids)
    i_map = pd.Series(np.arange(len(item_ids)), index=item_ids)

    def reindex(part: pd.DataFrame) -> pd.DataFrame:
        known = part["user"].isin(u_map.index) & part["item"].isin(i_map.index)
        part = part[known].copy()
        part["u"] = u_map.loc[part["user"]].to_numpy()
        part["i"] = i_map.loc[part["item"]].to_numpy()
        return part.reset_index(drop=True)

    info = {
        "val_before_filter": len(val),
        "test_before_filter": len(test),
        "val_users_before_filter": val["user"].nunique(),
        "test_users_before_filter": test["user"].nunique(),
    }
    split = Split(
        train=reindex(train),
        val=reindex(val),
        test=reindex(test),
        n_users=len(user_ids),
        n_items=len(item_ids),
        user_ids=user_ids,
        item_ids=item_ids,
        t_val=t_val,
        t_test=t_test,
    )
    info["val_after_filter"] = len(split.val)
    info["test_after_filter"] = len(split.test)
    return split, info
