import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "TaNP"))

import TaNP_training
from utils.helper import FileLogger


class TinyTrainer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.0]))
        self.optimizer = torch.optim.Adam(self.parameters(), lr=0.01)

    def global_update(self, *_args):
        with torch.no_grad():
            self.weight.add_(1.0)
        return float(self.weight.item()), np.zeros((1, 2))


class ValidationSelectionTest(TestCase):
    def test_saves_best_validation_and_final_epoch_separately(self) -> None:
        metrics = []
        for ndcg10 in (0.2, 0.5, 0.4):
            row = [0.0] * 9
            row[7] = ndcg10
            metrics.append(tuple(row))

        sample = torch.tensor([0.0])
        dataset = [(sample, sample, sample, sample)]
        trainer = TinyTrainer()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            best_path = root / "best.pt"
            final_path = root / "final.pt"
            selection_path = root / "selection.json"
            logger = FileLogger(str(root / "validation.log"), header="header")

            with patch.object(TaNP_training, "testing", side_effect=metrics):
                result = TaNP_training.training(
                    trainer,
                    {},
                    dataset,
                    dataset,
                    batch_size=1,
                    num_epoch=3,
                    model_save=True,
                    model_filename=str(root / "selected.pt"),
                    logger=logger,
                    evaluation_dataset=dataset,
                    selection_metric="ndcg10",
                    best_model_filename=str(best_path),
                    selection_state_filename=str(selection_path),
                    final_model_filename=str(final_path),
                )

            best_state = torch.load(best_path, weights_only=True)
            final_state = torch.load(final_path, weights_only=True)
            selection = json.loads(selection_path.read_text(encoding="utf-8"))

        self.assertEqual(result["best_epoch"], 1)
        self.assertEqual(selection["best_epoch"], 1)
        self.assertAlmostEqual(selection["best_value"], 0.5)
        self.assertEqual(best_state["weight"].item(), 2.0)
        self.assertEqual(final_state["weight"].item(), 3.0)
