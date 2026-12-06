#!/usr/bin/env python3
"""Evaluate item popularity on the exact saved TaNP test episodes."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "TaNP"))
from utils.scorer import AP, nDCG, precision


def read_part(folder: Path, name: str, index: int):
    with (folder / f"{name}_{index}.pkl").open("rb") as stream:
        return pickle.load(stream)


def episode_count(folder: Path) -> int:
    count = len(list(folder.glob("supp_x_*.pkl")))
    if not (folder / ".complete").is_file() or count == 0:
        raise RuntimeError(f"Эпизоды не готовы: {folder}")
    return count


def evaluate(data_dir: Path, episode_dir: str) -> dict:
    training = data_dir / "training" / episode_dir
    testing = data_dir / "testing" / episode_dir
    popularity = Counter()
    training_users = set()
    for index in range(episode_count(training)):
        for part in ("supp", "query"):
            xs = read_part(training, part + "_x", index)
            ys = read_part(training, part + "_y", index)
            if len(xs) != len(ys):
                raise ValueError(f"Неверная длина training episode {index}")
            for row, label in zip(xs, ys):
                training_users.add(int(row[1]))
                if float(label) > 0:
                    popularity[int(row[0])] += 1

    metrics = {key: [] for key in (
        "precision5", "ndcg5", "map5",
        "precision7", "ndcg7", "map7",
        "precision10", "ndcg10", "map10",
    )}
    positive_popularity = []
    negative_popularity = []
    test_users = set()
    for index in range(episode_count(testing)):
        support_x = read_part(testing, "supp_x", index)
        query_x = read_part(testing, "query_x", index)
        labels = read_part(testing, "query_y", index).tolist()
        test_users.update(int(row[1]) for row in support_x)
        test_users.update(int(row[1]) for row in query_x)
        if len(query_x) != len(labels) or len(labels) < 10:
            raise ValueError(f"Некорректный test episode {index}")
        scores = [popularity[int(row[0])] for row in query_x]
        ranking = sorted(range(len(scores)), key=lambda i: (-scores[i], int(query_x[i][0])))
        for k in (5, 7, 10):
            metrics[f"precision{k}"].append(precision(ranking, labels, k))
            metrics[f"ndcg{k}"].append(nDCG(ranking, labels, k))
            metrics[f"map{k}"].append(AP(ranking, labels, k))
        for score, label in zip(scores, labels):
            (positive_popularity if label > 0 else negative_popularity).append(score)

    if training_users & test_users:
        raise ValueError("Обнаружено пересечение training/test пользователей")
    return {
        "method": "training-positive-item-popularity",
        "training_episodes": episode_count(training),
        "test_episodes": episode_count(testing),
        "training_users": len(training_users),
        "test_users": len(test_users),
        "median_popularity_positive_query": median(positive_popularity),
        "median_popularity_negative_query": median(negative_popularity),
        "mean": {key: mean(values) for key, values in metrics.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.data_dir, args.episode_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
