"""Write every average of the saved experiment to reports/Results_{dataset}_{on}.md.

Usage: python -m scripts.export_results --dataset ml-1m
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.analyze_experiment import PAIRS, bootstrap, load

REPORTS = Path(__file__).resolve().parents[1] / "reports"
NAMES = {
    "popularity-count": "Popularity (count)",
    "popularity-positive": "Popularity (positive)",
    "item_knn": "Item-Based",
    "mf": "MF, squared loss",
    "huber_mf": "Huber MF, one δ",
    "adaptive_huber_mf": "Adaptive Huber MF",
}
KINDS = {"uniform": "Uniform noise", "items": "Noise concentrated on some movies"}
METRICS = [(f"{m}@{k}", "higher is better", 4) for m in ("ndcg", "recall", "precision") for k in (5, 10, 20)]
METRICS += [("rmse", "lower is better", 3), ("mae", "lower is better", 3)]


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ml-latest-small", choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--on", default="val", choices=["val", "test"])
    args = ap.parse_args()
    runs, users = load(args.dataset, args.on)
    rates = sorted(runs["rate"].unique())
    where = {"val": "validation", "test": "test"}[args.on]
    header = ["Model", *(f"{r:.0%}" for r in rates)]
    out = [f"# Results on {args.dataset} ({where})",
           f"{users['u'].nunique()} users, averages over {runs['seed'].nunique()} seeds. "
           "Columns: share of training ratings replaced by a wrong one."]

    for kind, title in KINDS.items():
        out.append(f"## {title}")
        part = runs[runs["kind"] == kind]
        for metric, direction, digits in METRICS:
            table = part.pivot_table(index="model", columns="rate", values=metric)
            rows = [[name, *(f"{x:.{digits}f}" for x in table.loc[m])] for m, name in NAMES.items() if m in table.index]
            out += [f"### {metric.replace('ndcg', 'NDCG').replace('recall', 'Recall').replace('precision', 'Precision') if '@' in metric else metric.upper()} ({direction})", markdown(header, rows)]
        table = part.pivot_table(index="model", columns="rate", values="ndcg@10")
        loss = 100 * (1 - table.div(table[0.0], axis=0))
        out += ["### Relative loss of NDCG@10 (lower is better)",
                markdown(header, [[name, *(f"{abs(x):.1f}%" if abs(x) < 0.05 else f"{x:.1f}%" for x in loss.loc[m])]
                                  for m, name in NAMES.items()])]

    out.append("## Paired bootstrap on NDCG@10 (95% interval)\nIf the interval contains 0, we cannot tell which model is better.")
    per_user = users.groupby(["kind", "rate", "model", "u"])["ndcg@10"].mean().unstack("model")
    rows = []
    for kind, title in KINDS.items():
        for rate in rates:
            if rate == 0 and kind == "items":
                continue
            for a, b in PAIRS:
                t = per_user.loc[(kind, rate)]
                mean, low, high = bootstrap((t[a] - t[b]).to_numpy())
                verdict = "first is better" if low > 0 else "second is better" if high < 0 else "cannot tell"
                rows.append([title if rate else "No noise", f"{rate:.0%}", f"{NAMES[a]} − {NAMES[b]}",
                             f"{mean:+.4f}", f"{low:+.4f} to {high:+.4f}", verdict])
    out.append(markdown(["Noise", "Rate", "Comparison", "Difference", "95% interval", "Conclusion"], rows))

    path = REPORTS / f"Results_{args.dataset}_{args.on}.md"
    path.write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
