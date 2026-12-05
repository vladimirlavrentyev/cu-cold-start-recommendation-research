#!/usr/bin/env python3
"""Plot predeclared LastFM protocol variants from the saved summary CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty summary: {args.summary}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [row["label"] for row in rows]
    positions = list(range(len(rows)))
    figure, axes = plt.subplots(1, 2, figsize=(13.5, max(5, 0.65 * len(rows) + 2)), sharey=True)
    for ax, key, title, paper in (
        (axes[0], "precision5", "Test P@5", 76.36),
        (axes[1], "ndcg10", "Test NDCG@10", 82.10),
    ):
        values = [100 * float(row[key]) for row in rows]
        ax.barh(positions, values, color="#7061a8", height=.65)
        ax.axvline(paper, color="#df6f3c", linewidth=1.8, linestyle="--",
                   label=f"Статья: {paper:.2f}%")
        ax.set_title(title)
        ax.set_xlabel("%")
        ax.set_yticks(positions, labels)
        ax.grid(axis="x", alpha=.2)
        ax.legend(frameon=False)
        ax.set_xlim(min(values + [paper]) - 4, max(values + [paper]) + 2)
    axes[0].invert_yaxis()
    axes[1].tick_params(labelleft=False)
    figure.suptitle("TaNP LastFM: заранее заданные варианты, один split и seed 2020")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(args.output.with_suffix(".png"))
    print(args.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
