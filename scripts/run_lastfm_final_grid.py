#!/usr/bin/env python3
"""Train the preregistered LastFM grid and compare validation-selected checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs/tanp_lastfm_final_grid.json"
PAPER = {"precision5": 0.7636, "ndcg10": 0.8210, "map10": 0.8594}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_once(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Конфигурация существующего запуска изменилась: {path}")
        return
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")


def selection_for(run_dir: Path, name: str, metric: str, primary: str) -> tuple[dict, Path]:
    if metric == primary:
        selection = read_json(run_dir / f"{name}.selection.json")
        if selection["selection_metric"] != metric:
            raise ValueError(f"Неверная основная метрика выбора: {name}")
        checkpoint = run_dir / f"{name}.best.pt"
    else:
        selections = read_json(run_dir / f"{name}.extra_selection.json")
        selection = selections[metric]
        checkpoint = run_dir / f"{name}.best.{metric}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Не найден checkpoint: {checkpoint}")
    return selection, checkpoint


def evaluate_selected(
    run_dir: Path, name: str, metric: str, checkpoint: Path, data_dir: Path,
    repeats: int,
) -> dict:
    output = run_dir / f"{name}.{metric}.test_metrics.json"
    if output.exists():
        result = read_json(output)
        if result.get("evaluation_repeats") == repeats and result.get("checkpoint") == str(checkpoint.resolve()):
            return result
        raise ValueError(f"Существующая test-оценка не соответствует запуску: {output}")
    subprocess.run(
        [sys.executable, "-u", "evaluate_checkpoint.py", "--run-dir", str(run_dir),
         "--checkpoint", str(checkpoint), "--data-dir", str(data_dir),
         "--output", str(output), "--repeats", str(repeats), "--device", "cuda"],
        cwd=ROOT, check=True,
    )
    return read_json(output)


def save_summary(rows: list[dict], path: Path) -> None:
    columns = (
        "variant", "training_split", "embedding_dim", "num_epoch", "selection_metric",
        "selected_epoch", "validation_score", "test_precision5", "test_ndcg10",
        "test_map10", "paper_score", "gap_pp", "checkpoint",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec = read_json(args.spec)
    base = read_json(ROOT / spec["base_config"])
    data_dir = (ROOT / base["data_dir"]).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError("Сначала подготовьте LastFM из авторского data.zip.")
    drive_root = args.drive_root.resolve()
    primary = spec["common_parameters"]["selection_metric"]
    metrics = spec["selection_metrics"]
    if len(set(metrics)) != len(metrics) or set(metrics) != {"precision5", "ndcg10", "map10"}:
        raise ValueError("Ожидались три заранее заданные метрики выбора.")
    repeats = spec["common_parameters"]["final_eval_repeats"]
    rows = []
    summary_path = drive_root / "results" / spec.get("summary_filename", "tanp_lastfm_final_grid.csv")

    for variant in spec["variants"]:
        key = variant["key"]
        name = f"tanp_lastfm_paper_protocol_{key}_seed2020"
        parameters = {
            **base["parameters"], **spec["common_parameters"],
            "second_embedding_dim": variant["embedding_dim"],
            "num_epoch": variant["num_epoch"],
            "training_split": variant.get("training_split", spec["common_parameters"]["training_split"]),
        }
        if parameters["seed"] != 2020 or parameters["support_size"] != 20:
            raise ValueError("Изменён фиксированный split или размер support.")
        config = {
            "run_name": name,
            "data_dir": str(data_dir),
            "output_dir": str(drive_root / "artifacts/runs"),
            "results_dir": str(drive_root / "results"),
            "figures_dir": str(drive_root / "figures"),
            "device": "cuda",
            "parameters": parameters,
        }
        config_path = drive_root / "configs" / f"{name}.json"
        run_dir = drive_root / "artifacts/runs" / name
        if args.dry_run:
            print(f"{key}: split={parameters['training_split']}, "
                  f"embedding={variant['embedding_dim']}, epochs={variant['num_epoch']}, "
                  f"validation={','.join(metrics)}, output={run_dir}", flush=True)
            continue

        write_json_once(config_path, config)
        print(f"\n=== {key}: обучение или возобновление ===", flush=True)
        subprocess.run(
            [sys.executable, "-u", "run_experiment.py", "--config", str(config_path),
             "--resume", "--skip-existing", "--skip-plots"],
            cwd=ROOT, check=True,
        )
        saved = read_json(run_dir / f"{name}.config")
        for field in ("prediction_loss", "cluster_distance", "group_representation",
                      "training_split", "support_size", "second_embedding_dim", "num_epoch",
                      "extra_selection_metrics"):
            if saved[field] != parameters[field]:
                raise ValueError(f"Несовпадение сохранённой конфигурации {name}: {field}")
        validation_log = run_dir / f"{name}.validation.log"
        epochs = [line for line in validation_log.read_text(encoding="utf-8").splitlines()
                  if line and not line.startswith("#")]
        if len(epochs) != variant["num_epoch"]:
            raise ValueError(f"Для {name} найдено {len(epochs)} эпох вместо {variant['num_epoch']}.")

        for metric in metrics:
            selection, checkpoint = selection_for(run_dir, name, metric, primary)
            if metric == primary:
                training_test = read_json(run_dir / f"{name}.test_metrics.json")
                if training_test["selection_split"] != "validation" or training_test["evaluation_repeats"] != repeats:
                    raise ValueError(f"Неверный протокол test-оценки: {name}")
            test = evaluate_selected(run_dir, name, metric, checkpoint, data_dir, repeats)
            value = test["mean"][metric]
            rows.append({
                "variant": key,
                "training_split": parameters["training_split"],
                "embedding_dim": variant["embedding_dim"],
                "num_epoch": variant["num_epoch"],
                "selection_metric": metric,
                "selected_epoch": selection["best_epoch"],
                "validation_score": selection["best_value"],
                "test_precision5": test["mean"]["precision5"],
                "test_ndcg10": test["mean"]["ndcg10"],
                "test_map10": test["mean"]["map10"],
                "paper_score": PAPER[metric],
                "gap_pp": 100 * (value - PAPER[metric]),
                "checkpoint": str(checkpoint),
            })
            save_summary(rows, summary_path)
            print(f"{key}, выбор по {metric}: эпоха {selection['best_epoch']}, "
                  f"validation={selection['best_value']:.4f}, test={value:.4f}", flush=True)

    if not args.dry_run:
        print(f"\nТаблица: {summary_path}", flush=True)
        print("Строки статьи приведены для сравнения, не для выбора checkpoint.", flush=True)


if __name__ == "__main__":
    main()
