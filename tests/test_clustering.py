from unittest import TestCase
import torch
from torch.nn import functional as F
from src.cold_start_research.clustering import cluster_target


class ClusterTargetTest(TestCase):
    def test_normalizes_over_clusters_and_matches_formula(self):
        c=torch.tensor([[.8,.2],[.1,.9]],dtype=torch.double,requires_grad=True)
        d=cluster_target(c)
        temp=c.square()/c.sum(dim=0)
        expected=torch.stack([row/row.sum() for row in temp])
        torch.testing.assert_close(d,expected)
        torch.testing.assert_close(d.sum(dim=1),torch.ones(2,dtype=torch.double))
        loss=F.kl_div(c.log(),d,reduction='batchmean')
        self.assertGreaterEqual(loss.item(),0)
        loss.backward()
        self.assertTrue(torch.isfinite(c.grad).all())

    def test_uniform_assignments_have_zero_penalty(self):
        c=torch.full((4,10),.1,dtype=torch.double)
        d=cluster_target(c)
        torch.testing.assert_close(c,d)
        self.assertAlmostEqual(F.kl_div(c.log(),d,reduction='batchmean').item(),0.,places=12)

    def test_rejects_reference_three_dimensional_layout(self):
        with self.assertRaises(ValueError): cluster_target(torch.full((4,1,10),.1))
