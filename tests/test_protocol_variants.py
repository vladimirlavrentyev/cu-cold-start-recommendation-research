"""Focused checks for the article/code differences used in the LastFM suite."""

import math
import sys
from pathlib import Path
from unittest import TestCase

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'third_party/TaNP'))
from TaNP import Trainer
from embeddings_TaNP import MemoryUnit


def tiny_config():
    return {
        'if_dim': 5, 'uf_dim': 3, 'first_embedding_dim': 4,
        'second_embedding_dim': 2, 'z1_dim': 2, 'z2_dim': 2, 'z_dim': 2,
        'enc_h1_dim': 3, 'enc_h2_dim': 3,
        'taskenc_h1_dim': 3, 'taskenc_h2_dim': 3, 'taskenc_final_dim': 2,
        'clusters_k': 2, 'temperature': 1.0, 'dropout_rate': 0.0,
        'dec_h1_dim': 3, 'dec_h2_dim': 3, 'dec_h3_dim': 3,
        'decoder': 'gating_film', 'use_cuda': False, 'lambda': 0.1,
        'lr': 0.001, 'prediction_loss': 'bce_logits',
        'cluster_distance': 'squared_l2',
        'group_representation': 'linear_sigmoid',
        'training_split': 'episode',
    }


class ProtocolVariantsTest(TestCase):
    def test_squared_distance_changes_soft_assignments(self):
        plain = MemoryUnit(2, 2, 1.0, distance_mode='l2')
        squared = MemoryUnit(2, 2, 1.0, distance_mode='squared_l2')
        with torch.no_grad():
            centroids = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
            plain.array.copy_(centroids)
            squared.array.copy_(centroids)
        task = torch.zeros(2)
        c_plain, _ = plain(task)
        c_squared, _ = squared(task)
        self.assertAlmostEqual(c_plain[0, 0].item(), 2 / 3, places=6)
        self.assertAlmostEqual(c_squared[0, 0].item(), 5 / 6, places=6)

    def test_article_group_projection_applies_sigmoid(self):
        unit = MemoryUnit(2, 2, 1.0, group_representation='linear_sigmoid')
        with torch.no_grad():
            unit.array.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
            unit.group_projection.weight.copy_(torch.eye(2))
        task = torch.tensor([0.5, -0.5])
        c, output = unit(task)
        expected = torch.sigmoid(task + torch.mm(c, unit.array))
        torch.testing.assert_close(output, expected)
        self.assertTrue(torch.all((output > 0) & (output < 1)))

    def test_episode_training_uses_fixed_support_and_query(self):
        trainer = Trainer(tiny_config())
        support_x = torch.tensor([[0, 0], [1, 0], [2, 0]])
        support_y = torch.tensor([1.0, 0.0, 1.0])
        query_x = torch.tensor([[3, 0], [4, 0]])
        query_y = torch.tensor([0.0, 1.0])
        split = trainer.training_task_split(support_x, support_y, query_x, query_y)
        for actual, expected in zip(split, (support_x, support_y, query_x, query_y)):
            self.assertIs(actual, expected)
        loss, assignments = trainer.global_update(
            [support_x, support_x], [support_y, support_y],
            [query_x, query_x], [query_y, query_y]
        )
        self.assertTrue(math.isfinite(loss))
        self.assertEqual(assignments.shape[0], 2)
