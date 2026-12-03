from unittest import TestCase

from evaluate_checkpoint import summarize_metrics


class CheckpointEvaluationTest(TestCase):
    def test_summarizes_repeated_stochastic_metrics(self) -> None:
        first = [float(index) for index in range(9)]
        second = [float(index + 2) for index in range(9)]

        summary = summarize_metrics([first, second])

        self.assertEqual(summary["mean"]["precision5"], 1.0)
        self.assertEqual(summary["std"]["precision5"], 1.0)
        self.assertEqual(summary["mean"]["map10"], 9.0)

    def test_rejects_incomplete_metric_rows(self) -> None:
        with self.assertRaises(ValueError):
            summarize_metrics([[1.0, 2.0]])
