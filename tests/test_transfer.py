from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/TaNP'),str(ROOT/'scripts')]
import torch
import numpy as np
from TaNP import Trainer
from cold_start_research.packed_tanp import packed_objective,packed_predictions
from cold_start_research.transfer import transfer_objective,predict_variants
from evaluate_group_transfer import nested_indices
from report_group_transfer import bootstrap_ci


class TransferTest(TestCase):
    def fixture(self,path):
        cfg=json.loads((ROOT/'configs/tanp_gating_film_movielens_final.json').read_text())['parameters']
        features={'vocab_sizes':{name:3 for name in ('rate','genre','director','actor','gender','age','occupation','zipcode')},
                  'users':[[0,1,2,0],[1,2,0,1]],
                  'items':[{'rate':i,'genre':[i],'director':[i],'actor':[i]} for i in range(3)]}
        path.write_text(json.dumps(features))
        cfg.update(use_cuda=False,second_embedding_dim=2,content_features_path=str(path),content_include_year=0)
        torch.manual_seed(20);model=Trainer(cfg).double();model.transfer_mode='group'
        sx=[torch.tensor([[0,0],[1,0]]),torch.tensor([[2,1]])]
        qx=[torch.tensor([[1,0],[2,0],[0,0]]),torch.tensor([[0,1],[1,1]])]
        sy=[torch.tensor([3.,5.],dtype=torch.double),torch.tensor([4.],dtype=torch.double)]
        qy=[torch.tensor([4.,2.,5.],dtype=torch.double),torch.tensor([2.,4.],dtype=torch.double)]
        noise=torch.randn(2,cfg['z_dim'],dtype=torch.double)
        return model,(sx,sy,qx,qy),noise

    def test_group_matches_frozen_corrected_objective_and_gradients(self):
        with TemporaryDirectory() as tmp:
            model,parts,noise=self.fixture(Path(tmp)/'f.json');copy=deepcopy(model)
            a,c,p=packed_objective(model,*parts,noise=noise,corrected_clustering=True)
            b,d,q=transfer_objective(copy,*parts,noise=noise)
            torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-9);torch.testing.assert_close(p,q)
            a.backward();b.backward()
            for x,y in zip(model.parameters(),copy.parameters()):
                if x.grad is None:self.assertIsNone(y.grad)
                else:torch.testing.assert_close(x.grad,y.grad,rtol=1e-7,atol=1e-9)
            model.eval();copy.eval()
            with torch.no_grad():
                expected=packed_predictions(model,*parts[:3],noise=noise)
                variants,diag=predict_variants(copy,*parts[:3],(0.,.5,1.),noise)
                torch.testing.assert_close(expected,variants[1.],rtol=1e-9,atol=1e-9)
                torch.testing.assert_close(diag['assignments'].sum(dim=1),torch.ones(2,dtype=torch.double))
                again,_=predict_variants(copy,*parts[:3],(1.,),noise)
                torch.testing.assert_close(variants[1.],again[1.])

    def test_personal_has_no_centroid_gradients_but_keeps_personal_projection(self):
        with TemporaryDirectory() as tmp:
            model,parts,noise=self.fixture(Path(tmp)/'f.json')
            model.transfer_mode='personal';model._lambda=0
            loss,_,_=transfer_objective(model,*parts,noise=noise);loss.backward()
            self.assertIsNone(model.np.memoryunit.array.grad)
            self.assertIsNotNone(model.np.memoryunit.group_projection.weight.grad)
            model.eval()
            with torch.no_grad():
                before,_=predict_variants(model,*parts[:3],(0.,),noise)
                model.np.memoryunit.array.add_(100)
                after,_=predict_variants(model,*parts[:3],(0.,),noise)
                torch.testing.assert_close(before[0.],after[0.],rtol=0,atol=0)
            with self.assertRaises(ValueError):predict_variants(model,*parts[:3],(1.,),noise)

    def test_support_sampling_and_bootstrap_are_paired_and_reproducible(self):
        a=nested_indices(33,2);b=nested_indices(33,2)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(set(a[:3]).issubset(set(a[:10])),True)
        lo,hi=bootstrap_ci([.1]*10,100)
        self.assertAlmostEqual(lo,.1);self.assertAlmostEqual(hi,.1)
