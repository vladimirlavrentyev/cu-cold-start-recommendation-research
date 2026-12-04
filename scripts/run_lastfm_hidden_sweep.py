#!/usr/bin/env python3
"""Train predefined LastFM architectures and select only on validation."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cold_start_research.config import ExperimentConfig
from cold_start_research.experiment import build_training_command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--existing-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with (ROOT / "configs/tanp_lastfm_hidden_sweep.json").open(encoding="utf-8") as stream:
        sweep = json.load(stream)
    with (ROOT / sweep["base_config"]).open(encoding="utf-8") as stream:
        base = json.load(stream)

    existing = args.existing_root / "artifacts/runs" / sweep["existing_run"]
    existing_selection = existing / f"{sweep['existing_run']}.selection.json"
    if not existing_selection.is_file():
        raise FileNotFoundError(f"Не найден исходный validation-запуск: {existing_selection}")

    rows = []
    with existing_selection.open(encoding="utf-8") as stream:
        selected = json.load(stream)
    rows.append({"run_name": sweep["existing_run"], "source": "existing", **selected})

    output_dir = args.drive_root / "artifacts/runs"
    for candidate in sweep["candidates"]:
        name = candidate["run_name"]
        run_dir = output_dir / name
        selection_path = run_dir / f"{name}.selection.json"
        model_path = run_dir / f"{name}.pt"
        log_path = run_dir / f"{name}.validation.log"
        if model_path.is_file() and selection_path.is_file() and log_path.is_file():
            print(f"Готовый запуск пропущен: {name}", flush=True)
        else:
            if model_path.exists():
                raise RuntimeError(f"Неполный завершённый запуск: {run_dir}")
            parameters = dict(base["parameters"])
            parameters.update(candidate["parameters"])
            config = ExperimentConfig(
                run_name=name,
                data_dir=(ROOT / base["data_dir"]).resolve(),
                output_dir=output_dir,
                results_dir=args.drive_root / "results",
                figures_dir=args.drive_root / "figures",
                device="cuda",
                parameters=parameters,
            )
            config.validate()
            command = build_training_command(config, ROOT, resume=True) + ["--defer_test"]
            print(f"Запуск: {name}", flush=True)
            if args.dry_run:
                print(" ".join(command), flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(command, cwd=ROOT / "third_party/TaNP", check=True)
        with selection_path.open(encoding="utf-8") as stream:
            selected = json.load(stream)
        epochs = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                  if line and not line.startswith("#")]
        if len(epochs) != int(base["parameters"]["num_epoch"]):
            raise RuntimeError(f"{name}: найдено {len(epochs)} эпох validation")
        rows.append({"run_name": name, "source": "new", **selected})

    if args.dry_run:
        return
    metric = sweep["selection_metric"]
    if any(row["selection_metric"] != metric for row in rows):
        raise RuntimeError("Кандидаты выбраны по разным validation-метрикам")
    winner = max(rows, key=lambda row: row["best_value"])
    summary = {"selection_split": "validation", "selection_metric": metric,
               "candidates": rows, "winner": winner["run_name"],
               "new_candidates_test_evaluated": False}
    path = args.drive_root / "results/hidden_sweep_selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(f"{row['run_name']}: эпоха {row['best_epoch']}, validation {metric}={row['best_value']:.6f}")
    print(f"Выбран по validation: {winner['run_name']}")
    print(f"Итог сохранён: {path}")


if __name__ == "__main__":
    main()
