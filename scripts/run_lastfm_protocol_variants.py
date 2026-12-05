#!/usr/bin/env python3
"""Run predeclared TaNP protocol variants on one LastFM split, then summarize test."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cold_start_research.config import ExperimentConfig
from cold_start_research.experiment import build_training_command

METRICS = ("precision5", "ndcg5", "map5", "precision7", "ndcg7", "map7",
           "precision10", "ndcg10", "map10")
PAPER = {"precision5": .7636, "ndcg5": .7718, "map5": .7012,
         "precision7": .7900, "ndcg7": .7730, "map7": .7392,
         "precision10": .8864, "ndcg10": .8210, "map10": .8594}
DEFAULTS = {"prediction_loss": "mse", "cluster_distance": "l2",
            "group_representation": "sum", "training_split": "random"}


def artifact_paths(run_dir: Path, run_name: str) -> dict[str, Path]:
    return {suffix: run_dir / f"{run_name}.{suffix}" for suffix in
            ("pt", "best.pt", "final.pt", "config", "validation.log",
             "selection.json", "test_metrics.json", "log")}


def completed_run(run_dir: Path, run_name: str) -> bool:
    return all(path.is_file() for path in artifact_paths(run_dir, run_name).values())


def verify_run(run_dir: Path, run_name: str, parameters: dict) -> tuple[dict, dict]:
    paths = artifact_paths(run_dir, run_name)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{run_name}: incomplete run: {missing}")
    saved = json.loads(paths["config"].read_text(encoding="utf-8"))
    for key, expected in parameters.items():
        actual = saved.get(key, DEFAULTS.get(key))
        if actual != expected:
            raise ValueError(f"{run_name}: saved {key}={actual!r}, expected {expected!r}")
    epochs = [line for line in paths["validation.log"].read_text(encoding="utf-8").splitlines()
              if line and not line.startswith("#")]
    if len(epochs) != parameters["num_epoch"]:
        raise ValueError(f"{run_name}: validation log has {len(epochs)} epochs")
    selection = json.loads(paths["selection.json"].read_text(encoding="utf-8"))
    test = json.loads(paths["test_metrics.json"].read_text(encoding="utf-8"))
    if selection.get("selection_metric") != parameters["selection_metric"]:
        raise ValueError(f"{run_name}: selection metric differs")
    if test.get("selection_split") != "validation":
        raise ValueError(f"{run_name}: test checkpoint was not selected on validation")
    if int(test.get("selected_epoch", -1)) != int(selection["best_epoch"]):
        raise ValueError(f"{run_name}: test and validation select different epochs")
    if int(test.get("evaluation_repeats", 0)) != parameters["final_eval_repeats"]:
        raise ValueError(f"{run_name}: test evaluation repeat count differs")
    return selection, test


def save_progress(rows: list[dict], manifest: list[dict], drive_root: Path,
                  selection_metric: str) -> Path:
    results_dir = drive_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ("variant", "label", "run_name", "source", "selected_epoch",
                  "validation_ndcg10", *METRICS, "precision5_gap_pp", "ndcg10_gap_pp")
    summary_path = results_dir / "tanp_lastfm_protocol_variants.csv"
    temporary = summary_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(summary_path)
    (results_dir / "tanp_lastfm_protocol_variants_manifest.json").write_text(
        json.dumps({"paper": PAPER, "selection_metric": selection_metric,
                    "variants": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--existing-mse-root", type=Path)
    parser.add_argument("--existing-bce-root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    spec = json.loads((ROOT / "configs/tanp_lastfm_protocol_variants.json").read_text(encoding="utf-8"))
    base = json.loads((ROOT / spec["base_config"]).read_text(encoding="utf-8"))
    data_dir = (ROOT / base["data_dir"]).resolve()
    drive_root = args.drive_root.resolve()
    existing_roots = {"code_mse": args.existing_mse_root,
                      "code_bce": args.existing_bce_root}
    rows = []
    manifest = []
    seen_names = set()
    for variant in spec["variants"]:
        key, name = variant["key"], variant["run_name"]
        if name in seen_names:
            raise ValueError(f"Duplicate run name: {name}")
        seen_names.add(name)
        parameters = {**base["parameters"], **variant["parameters"]}
        parameters.setdefault("prediction_loss", "mse")
        parameters.setdefault("cluster_distance", "l2")
        parameters.setdefault("group_representation", "sum")
        parameters.setdefault("training_split", "random")
        if parameters["seed"] != 2020 or parameters["selection_metric"] != spec["selection_metric"]:
            raise ValueError("All variants must share the fixed data split and selection metric")
        if parameters["evaluation_split"] != "validation":
            raise ValueError("Test must not be used for checkpoint selection")
        source_root = existing_roots.get(key)
        source_dir = (source_root / "artifacts/runs" / name) if source_root else None
        if source_dir and completed_run(source_dir, name):
            run_dir = source_dir
            origin = "existing"
        else:
            run_dir = drive_root / "artifacts/runs" / name
            origin = "suite"
        config = ExperimentConfig(name, data_dir,
                                  drive_root / "artifacts/runs",
                                  drive_root / "results", drive_root / "figures",
                                  "cuda", parameters)
        config.validate()
        if args.dry_run:
            if completed_run(run_dir, name):
                verify_run(run_dir, name, parameters)
                print(f"REUSE {key}: {run_dir}", flush=True)
            else:
                command = build_training_command(config, ROOT, resume=True)
                print(f"TRAIN {key}: {' '.join(command)}", flush=True)
            continue
        if origin == "suite":
            config_path = drive_root / "configs" / f"{name}.json"
            config_path.parent.mkdir(parents=True, exist_ok=True)
            runtime_config = {"run_name": name, "data_dir": str(data_dir),
                              "output_dir": str(config.output_dir),
                              "results_dir": str(config.results_dir),
                              "figures_dir": str(config.figures_dir),
                              "device": "cuda", "parameters": parameters}
            if config_path.exists():
                previous = json.loads(config_path.read_text(encoding="utf-8"))
                if previous != runtime_config:
                    raise ValueError(f"Existing run config changed: {config_path}")
            else:
                config_path.write_text(json.dumps(runtime_config, ensure_ascii=False, indent=2), encoding="utf-8")
            if not completed_run(run_dir, name):
                print(f"\nTRAIN {key}: {variant['label']}", flush=True)
                subprocess.run([sys.executable, "run_experiment.py", "--config", str(config_path),
                                "--resume", "--skip-existing", "--skip-plots"],
                               cwd=ROOT, check=True)
            else:
                print(f"REUSE {key}: {run_dir}", flush=True)
        else:
            print(f"REUSE {key}: {run_dir}", flush=True)
        selection, test = verify_run(run_dir, name, parameters)
        row = {"variant": key, "label": variant["label"], "run_name": name,
               "source": origin, "selected_epoch": selection["best_epoch"],
               "validation_ndcg10": selection["best_value"],
               **{metric: test["mean"][metric] for metric in METRICS},
               "precision5_gap_pp": 100 * (test["mean"]["precision5"] - PAPER["precision5"]),
               "ndcg10_gap_pp": 100 * (test["mean"]["ndcg10"] - PAPER["ndcg10"])}
        rows.append(row)
        manifest.append({"variant": key, "run_name": name, "run_dir": str(run_dir),
                         "source": origin, "parameters": parameters})
        summary_path = save_progress(rows, manifest, drive_root, spec["selection_metric"])
        print(f"Progress: {len(rows)}/{len(spec['variants'])}; {summary_path}", flush=True)

    if args.dry_run:
        return
    print(f"\nSummary: {summary_path}")
    for row in rows:
        print(f"{row['variant']:20s} val NDCG@10={row['validation_ndcg10']:.4f} "
              f"test NDCG@10={row['ndcg10']:.4f} P@5={row['precision5']:.4f}")
    print("Paper row is a reference, not a test-based selection criterion.")


if __name__ == "__main__":
    main()
