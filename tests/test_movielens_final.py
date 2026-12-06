import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/TaNP'))
sys.path.insert(0, str(ROOT / 'scripts'))
import torch
from TaNP import NP
from evaluate_movielens_final import binary_metrics


class MovieLensFinalTest(TestCase):
    def test_year_embedding_and_existing_content_are_compatible(self):
        base = json.loads((ROOT / 'configs/tanp_gating_film_movielens_final.json').read_text())['parameters']
        features = {
            'vocab_sizes': {name: 2 for name in ('rate', 'genre', 'director', 'actor', 'gender', 'age', 'occupation', 'zipcode')},
            'users': [[0, 0, 0, 0], [1, 1, 1, 1]],
            'items': [{'rate': 0, 'genre': [0], 'director': [0], 'actor': [0]},
                      {'rate': 1, 'genre': [1], 'director': [1], 'actor': [1]}],
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'content.json'
            for year in (False, True):
                if year:
                    features['vocab_sizes']['year'] = 2
                    for i, item in enumerate(features['items']):
                        item['year'] = i
                path.write_text(json.dumps(features))
                opt = {**base, 'content_features_path': str(path), 'second_embedding_dim': 2}
                model = NP(opt)
                x = torch.tensor([[0, 0], [1, 1]])
                y = torch.tensor([3., 5.])
                embedded = model.embedding(x)
                self.assertEqual(embedded.shape, (2, 18 if year else 16))
                pred, *_ = model(x, y, x, y)
                self.assertTrue(torch.isfinite(pred).all())
                pred.sum().backward()
                if year:
                    grad = model.item_emb.year.weight.grad
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    without_year = NP({**opt, 'content_include_year': 0})
                    self.assertEqual(without_year.embedding(x).shape, (2, 16))
                    self.assertFalse(without_year.item_emb.has_year)

    def test_standard_metrics_do_not_count_low_ratings_as_relevant(self):
        labels = [5, 3, 2, 1, 1]
        p, ap = binary_metrics(list(range(5)), labels, 5)
        self.assertAlmostEqual(p, .2)
        self.assertAlmostEqual(ap, 1.)
        p, ap = binary_metrics(list(range(5)), [1, 2, 3, 1, 2], 5)
        self.assertEqual((p, ap), (0., 0.))
