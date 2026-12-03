#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
TANP_ROOT = PROJECT_ROOT / "third_party" / "TaNP"
sys.path.insert(0, str(TANP_ROOT))

from TaNP import Trainer
from eval import testing
from utils.loader import Preprocess


METRIC_NAMES = (
    "precision5",
    "ndcg5",
    "map5",
    "precision7",
    "ndcg7",
    "map7",
    "precision10",
    "ndcg10",
    "map10",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_episode_dataset(data_dir: Path, split: str, episode_dir: str):
    split_dir = data_dir / split / episode_dir
    size = len(list(split_dir.glob("supp_x_*.pkl")))
    if size == 0:
        raise RuntimeError(f"Не найдены эпизоды: {split_dir}")

    parts: Sequence[List[object]] = ([], [], [], [])
    names = ("supp_x", "supp_y", "query_x", "query_y")
    for index in range(size):
        for values, name in zip(parts, names):
            with (split_dir / f"{name}_{index}.pkl").open("rb") as stream:
                values.append(pickle.load(stream))
    return list(zip(*parts))


def summarize_metrics(rows: Iterable[Sequence[float]]) -> Dict[str, Dict[str, float]]:
    values = np.asarray(list(rows), dtype=float)
    if values.ndim != 2 or values.shape[1] != len(METRIC_NAMES):
        raise ValueError("Ожидалась таблица из девяти ranking-метрик.")
    return {
        "mean": dict(zip(METRIC_NAMES, values.mean(axis=0).tolist())),
        "std": dict(zip(METRIC_NAMES, values.std(axis=0).tolist())),
    }


def load_state_dict(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Повторная test-оценка произвольного checkpoint TaNP."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats должен быть положительным.")

    run_dir = args.run_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    config_path = args.config.resolve() if args.config else None
    if config_path is None:
        configs = sorted(run_dir.glob("*.config"))
        if len(configs) != 1:
            raise RuntimeError(
                f"Ожидался один .config в {run_dir}, найдено {len(configs)}."
            )
        config_path = configs[0]

    with config_path.open(encoding="utf-8") as stream:
        opt = json.load(stream)
    if args.data_dir is not None:
        opt["data_dir"] = str(args.data_dir.resolve())
    data_dir = Path(opt["data_dir"])
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Не найдены данные {data_dir}. Передайте актуальный путь через --data-dir."
        )

    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    )
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("Запрошена CUDA, но GPU недоступен.")
    opt["use_cuda"] = use_cuda
    opt["device"] = "cuda" if use_cuda else "cpu"

    seed_everything(int(opt.get("seed", 2020)))
    preprocess = Preprocess(opt)
    opt["uf_dim"] = preprocess.uf_dim
    opt["if_dim"] = preprocess.if_dim

    trainer = Trainer(opt)
    device = torch.device("cuda" if use_cuda else "cpu")
    trainer.to(device)
    trainer.load_state_dict(load_state_dict(checkpoint, device))

    test_dataset = load_episode_dataset(
        data_dir,
        "testing",
        preprocess.episode_dir,
    )
    rows = [testing(trainer, opt, test_dataset) for _ in range(args.repeats)]
    summary = {
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "seed": int(opt.get("seed", 2020)),
        "evaluation_repeats": args.repeats,
        **summarize_metrics(rows),
    }

    output_path = args.output
    if output_path is None:
        output_path = run_dir / f"{checkpoint.stem}_test_metrics.json"
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Сохранено: {output_path}")


if __name__ == "__main__":
    main()
