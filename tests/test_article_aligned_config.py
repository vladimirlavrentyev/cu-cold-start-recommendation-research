import json
from pathlib import Path
from unittest import TestCase

from src.cold_start_research.config import ExperimentConfig
from src.cold_start_research.experiment import build_training_command


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ArticleAlignedConfigTest(TestCase):
    def test_reports_article_settings_and_validation_selection(self) -> None:
        config_path = (
            PROJECT_ROOT
            / "configs"
            / "tanp_gating_film_article_lastfm.json"
        )
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        parameters = raw["parameters"]

        self.assertEqual(parameters["num_epoch"], 150)
        self.assertEqual(parameters["lr"], 5e-5)
        self.assertEqual(parameters["second_embedding_dim"], 32)
        self.assertEqual(parameters["clusters_k"], 20)
        self.assertEqual(parameters["lambda"], 0.1)
        self.assertEqual(parameters["evaluation_split"], "validation")
        self.assertEqual(parameters["selection_metric"], "ndcg10")
        self.assertEqual(parameters["final_eval_repeats"], 10)

    def test_command_forwards_reproduction_protocol(self) -> None:
        config = ExperimentConfig.from_json(
            PROJECT_ROOT
            / "configs"
            / "tanp_gating_film_article_lastfm.json",
            PROJECT_ROOT,
        )
        command = build_training_command(
            config,
            PROJECT_ROOT,
            python_executable="python",
        )

        for expected in (
            "--evaluation_split",
            "validation",
            "--selection_metric",
            "ndcg10",
            "--final_eval_repeats",
            "10",
        ):
            self.assertIn(expected, command)

    def test_colab_notebook_runs_separate_drive_config(self) -> None:
        notebook = json.loads(
            (
                PROJECT_ROOT
                / "notebooks"
                / "tanp_article_lastfm_colab.ipynb"
            ).read_text(encoding="utf-8")
        )
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )

        for expected in (
            "tanp_gating_film_article_lastfm.json",
            "tanp_article_lastfm_seed2020",
            "--skip-existing --resume",
            ".validation.log",
            ".test_metrics.json",
            ".final_test_metrics.json",
            "evaluate_checkpoint.py",
            "len(validation_epochs) == 150",
        ):
            self.assertIn(expected, source)

    def test_controlled_suite_changes_one_group_at_a_time(self) -> None:
        suite = json.loads(
            (
                PROJECT_ROOT
                / "configs"
                / "tanp_gating_film_lastfm_controlled_suite.json"
            ).read_text(encoding="utf-8")
        )
        common = suite["common"]["parameters"]
        first, second, third = suite["datasets"][:3]

        self.assertEqual(common["num_epoch"], 150)
        self.assertEqual(common["lr"], 1e-4)
        self.assertEqual(common["second_embedding_dim"], 16)
        self.assertEqual(common["clusters_k"], 10)
        self.assertEqual(common["lambda"], 1.0)
        self.assertNotIn("parameters", first)
        self.assertEqual(second["parameters"], {"lr": 5e-5})
        self.assertEqual(
            third["parameters"],
            {"lr": 5e-5, "clusters_k": 20, "lambda": 0.1},
        )

    def test_controlled_colab_notebook_runs_suite(self) -> None:
        notebook = json.loads(
            (
                PROJECT_ROOT
                / "notebooks"
                / "tanp_lastfm_controlled_colab.ipynb"
            ).read_text(encoding="utf-8")
        )
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
        )

        for expected in (
            "tanp_gating_film_lastfm_controlled_suite.json",
            "tanp_lastfm_control_150_seed2020",
            "tanp_lastfm_control_lr5e5_seed2020",
            "tanp_lastfm_control_lr5e5_cluster_seed2020",
            "--suite {DRIVE_CONFIG} --skip-existing --resume",
            "len(epochs) == 150",
        ):
            self.assertIn(expected, source)
