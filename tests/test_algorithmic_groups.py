"""Small mathematical controls for the non-neural group recommender.

No dataset download, Google Drive, GPU, or research-scale sweep is required.
"""
from copy import deepcopy
from pathlib import Path
import sys
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cold_start_research.algorithmic_groups import TrainingContext


def toy_episodes(binary=False):
    histories = [
        ([0, 1, 2, 3, 4, 5], [5, 5, 4, 1, 2, 3]),
        ([0, 1, 2, 3, 6, 7], [4, 5, 5, 2, 1, 2]),
        ([4, 5, 6, 7, 8, 9], [5, 4, 5, 4, 2, 1]),
        ([4, 5, 6, 7, 10, 11], [4, 5, 4, 5, 1, 2]),
        ([0, 2, 4, 6, 8, 10], [3, 4, 3, 4, 1, 2]),
        ([1, 3, 5, 7, 9, 11], [4, 1, 4, 2, 5, 4]),
    ]
    result = []
    for uid, (items, labels) in enumerate(histories):
        x = np.array([[item, uid] for item in items], dtype=np.int64)
        y = np.array(labels, dtype=np.float64)
        if binary:
            y = (y >= 4).astype(np.float64)
        result.append((x[:4], y[:4], x[4:], y[4:]))
    return result


def toy_content():
    return {'vocab_sizes': {'genre': 3},
            'items': [{'genre': [i % 3]} for i in range(13)]}


def group_spec(**changes):
    result = {'method': 'group', 'profile': 'svd_residual', 'n_groups': 2,
              'distance': 'euclidean', 'assignment': 'soft', 'temperature': 1.0,
              'smoothing': 10.0, 'alpha': 1.0, 'adaptive': False,
              'random_groups': False, 'base_smoothing': 10.0}
    result.update(changes)
    return result


class AlgorithmicGroupsTest(TestCase):
    def context(self, binary=False):
        return TrainingContext('lastfm' if binary else 'movielens',
                               toy_episodes(binary), 13, content=toy_content(),
                               seed=2020, svd_dim=3)

    def test_mean_rating_is_train_item_mean_and_unknown_is_global_mean(self):
        ctx = self.context()
        model = ctx.fit({'method': 'mean_rating'})
        scores, _ = model.predict(np.array([0]), np.array([5.0]),
                                  np.array([0, 3, 12]))
        labels = np.concatenate([np.concatenate((r[1], r[3])) for r in toy_episodes()])
        np.testing.assert_allclose(scores, [(5 + 4 + 3) / 3, (1 + 2 + 1) / 3,
                                            labels.mean()], atol=1e-10)

    def test_popularity_uses_train_positive_events_only_on_lastfm(self):
        ctx = self.context(binary=True)
        model = ctx.fit({'method': 'popularity'})
        scores, _ = model.predict(np.array([3]), np.array([0.0]),
                                  np.array([0, 3, 4, 12]))
        # Item 3 is observed three times, but is never positive. Item 4 has two
        # positives, item 0 has two positives, and item 12 is not in train.
        self.assertEqual(scores[0], scores[2])
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[1], scores[3])

    def test_mean_does_not_change_with_heldout_support_or_query_order(self):
        model = self.context().fit({'method': 'mean_rating'})
        candidates = np.array([0, 4, 8, 12])
        first, _ = model.predict(np.array([1, 2]), np.array([1.0, 5.0]), candidates)
        second, _ = model.predict(np.array([9, 10]), np.array([5.0, 1.0]), candidates[::-1])
        np.testing.assert_allclose(first, second[::-1], atol=0, rtol=0)

    def test_alpha_zero_is_same_global_shrunk_predictor(self):
        ctx = self.context()
        query = np.array([0, 4, 8, 12])
        support, labels = np.array([1, 2, 6]), np.array([5.0, 4.0, 1.0])
        baseline = ctx.fit({'method': 'shrunk_mean', 'smoothing': 10.0,
                            'base_smoothing': 10.0})
        group = ctx.fit(group_spec(alpha=0.0))
        expected, _ = baseline.predict(support, labels, query)
        actual, _ = group.predict(support, labels, query)
        np.testing.assert_allclose(actual, expected, atol=1e-10)

    def test_assignments_are_finite_on_both_datasets_and_unknown_candidate(self):
        for binary in (False, True):
            ctx = self.context(binary)
            sy = np.array([1.0, 0.0]) if binary else np.array([5.0, 1.0])
            for assignment in ('hard', 'soft', 'top2', 'support_fit'):
                for distance in ('euclidean', 'cosine'):
                    with self.subTest(binary=binary, assignment=assignment, distance=distance):
                        model = ctx.fit(group_spec(assignment=assignment, distance=distance))
                        scores, diag = model.predict(np.array([0, 3]), sy,
                                                     np.array([2, 4, 8, 12]))
                        self.assertEqual(scores.shape, (4,))
                        self.assertTrue(np.isfinite(scores).all())
                        self.assertIsInstance(diag, dict)

    def test_no_support_evidence_does_not_create_nonfinite_group_predictions(self):
        # A sampled negative is not converted into a positive preference. A
        # user with only sampled-zero support still needs a defined fallback.
        ctx = self.context(binary=True)
        for profile in ('svd', 'svd_residual'):
            model = ctx.fit(group_spec(profile=profile, distance='cosine', adaptive=True))
            scores, _ = model.predict(np.array([3, 8, 12]), np.zeros(3),
                                      np.array([0, 4, 12]))
            self.assertTrue(np.isfinite(scores).all())

    def test_genre_profiles_and_explicit_negative_residuals_are_supported(self):
        ctx = self.context()
        for profile in ('genre', 'genre_residual'):
            model = ctx.fit(group_spec(profile=profile))
            first, _ = model.predict(np.array([0, 3]), np.array([5.0, 1.0]), np.array([2, 4, 12]))
            self.assertTrue(np.isfinite(first).all())

    def test_fitting_and_prediction_do_not_mutate_episode_inputs(self):
        rows = toy_episodes()
        saved = deepcopy(rows)
        ctx = TrainingContext('movielens', rows, 13, content=toy_content(), svd_dim=3)
        model = ctx.fit(group_spec())
        sx, sy, qx, qy = rows[0]
        model.predict(sx[:, 0], sy, qx[:, 0])
        for before, after in zip(saved, rows):
            for lhs, rhs in zip(before, after):
                np.testing.assert_array_equal(lhs, rhs)

    def test_fit_and_predict_are_reproducible_for_fixed_seed(self):
        spec = group_spec(random_groups=True)
        inputs = (np.array([0, 3]), np.array([5.0, 1.0]), np.array([2, 4, 8, 12]))
        first = self.context().fit(spec, seed=2021)
        second = self.context().fit(spec, seed=2021)
        a, _ = first.predict(*inputs)
        b, _ = second.predict(*inputs)
        c, _ = first.predict(*inputs)
        np.testing.assert_allclose(a, b, atol=0, rtol=0)
        np.testing.assert_allclose(a, c, atol=0, rtol=0)

    def test_one_group_has_no_personalization_and_matches_global_base(self):
        for binary in (False, True):
            ctx = self.context(binary)
            model = ctx.fit(group_spec(n_groups=1, smoothing=0.0))
            query = np.array([0, 4, 8, 12])
            sy = np.array([1.0, 0.0]) if binary else np.array([5.0, 1.0])
            actual, _ = model.predict(np.array([0, 3]), sy, query)
            np.testing.assert_array_equal(actual, ctx.base(10.0)[query])

    def test_support_order_does_not_change_group_or_random_control_predictions(self):
        for random_groups in (False, True):
            model = self.context().fit(group_spec(random_groups=random_groups))
            items, labels = np.array([0, 3, 6]), np.array([5.0, 1.0, 4.0])
            candidates = np.array([2, 4, 8, 12])
            first, _ = model.predict(items, labels, candidates)
            second, _ = model.predict(items[::-1], labels[::-1], candidates[::-1])
            np.testing.assert_allclose(first, second[::-1], atol=1e-10)

    def test_random_groups_preserve_meaningful_cluster_sizes(self):
        ctx = self.context()
        ordinary = ctx.fit(group_spec(random_groups=False), seed=2022)
        random = ctx.fit(group_spec(random_groups=True), seed=2022)
        np.testing.assert_array_equal(ordinary.group_sizes, random.group_sizes)


class AlgorithmicProtocolTest(TestCase):
    def test_support_subsets_are_nested_and_keep_item_label_pairs(self):
        from cold_start_research.algorithmic_experiment import nested_support
        sx = np.array([[i, 77] for i in range(20)])
        sy = np.arange(20) + 100.0
        previous = set()
        for size in (1, 3, 5, 10, 20):
            items, labels = nested_support(sx, sy, size)
            self.assertTrue(previous.issubset(set(items)))
            np.testing.assert_array_equal(labels, items + 100.0)
            again, _ = nested_support(sx, sy, size)
            np.testing.assert_array_equal(items, again)
            previous = set(items)
        np.testing.assert_array_equal(sx[:, 0], np.arange(20))

    def test_metric_ties_use_item_ids_and_do_not_depend_on_input_order(self):
        from cold_start_research.algorithmic_experiment import metric_values
        labels = np.array([1.0, 0.0] * 5)
        items = np.arange(10)
        scores = np.ones(10)
        first = metric_values(labels, scores, items, 'lastfm')
        second = metric_values(labels[::-1], scores[::-1], items[::-1], 'lastfm')
        self.assertEqual(first, second)
        self.assertLess(first['ndcg10'], 1.0)
        self.assertNotIn('mse', first)

    def test_perfect_order_has_perfect_paper_metrics(self):
        from cold_start_research.algorithmic_experiment import metric_values
        labels = np.array([5, 5, 4, 4, 3, 3, 2, 2, 1, 1], dtype=float)
        values = metric_values(labels, labels, np.arange(10), 'movielens')
        for key in ('precision5', 'precision7', 'precision10', 'map5', 'map7', 'map10',
                    'ndcg5', 'ndcg7', 'ndcg10'):
            self.assertAlmostEqual(values[key], 1.0)
        self.assertEqual(values['mse'], 0.0)

    def test_constant_paired_effect_has_degenerate_bootstrap_interval(self):
        from cold_start_research.algorithmic_experiment import bootstrap_ci
        low, high = bootstrap_ci(np.full(12, 0.02), repeats=100, seed=2020)
        self.assertAlmostEqual(low, 0.02)
        self.assertAlmostEqual(high, 0.02)
