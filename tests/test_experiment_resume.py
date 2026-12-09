from pathlib import Path
from unittest import TestCase
from tempfile import TemporaryDirectory

from src.cold_start_research.config import ExperimentConfig
from src.cold_start_research.experiment import build_training_command, archive_unstarted_run


class ExperimentResumeCommandTest(TestCase):
    def test_resume_flag_is_forwarded_to_tanp(self) -> None:
        project_root = Path("/project")
        config = ExperimentConfig(
            run_name="run",
            data_dir=project_root / "data",
            output_dir=project_root / "artifacts",
            results_dir=project_root / "results",
            figures_dir=project_root / "figures",
            device="cuda",
            parameters={"num_epoch": 100, "checkpoint_every": 5},
        )

        command = build_training_command(
            config,
            project_root,
            python_executable="python",
            resume=True,
        )

        self.assertEqual(command.count("--resume"), 1)
        self.assertIn("--checkpoint_every", command)
        self.assertIn("5", command)


class UnstartedRunRecoveryTest(TestCase):
    def test_preserves_metadata_before_restarting(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'run'
            folder.mkdir()
            (folder / 'run.config').write_text('{}')
            (folder / 'run.validation.log').write_text('# epoch loss\n')
            backup = archive_unstarted_run(folder)
            self.assertFalse(folder.exists())
            self.assertTrue((backup / 'run.config').is_file())

    def test_never_restarts_logged_epochs_or_partial_weights(self):
        for filename, content in (('run.validation.log', '0 1.0 0.7\n'), ('run.best.pt', 'weights')):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp) / 'run'
                folder.mkdir()
                (folder / filename).write_text(content)
                with self.assertRaises(FileNotFoundError):
                    archive_unstarted_run(folder)
                self.assertTrue((folder / filename).is_file())
