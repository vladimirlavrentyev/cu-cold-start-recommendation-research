from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'third_party/TaNP'))
import torch
from torch.nn import functional as F
from TaNP import Trainer
from cold_start_research.packed_tanp import packed_objective, enable_packed_training, packed_predictions, packed_testing
from cold_start_research.clustering import cluster_target
from eval import testing


def reference(trainer, parts, noise, corrected=False):
    losses, cs, predictions = [], [], []
    for i, (sx, sy, qx, qy) in enumerate(zip(*parts)):
        with patch('torch.randn_like', side_effect=[noise[i], torch.zeros_like(noise[i])]):
            p, mt, vt, mc, vc, c = trainer.np(sx, sy, qx, qy)
        losses.append(trainer.loss(p, qy, mt, vt, mc, vc))
        cs.append(c); predictions.append(p)
    cs = torch.cat(cs, dim=0) if corrected else torch.stack(cs)
    if corrected:
        target = cluster_target(cs)
    else:
        temp = cs.square() / cs.sum(dim=0, keepdim=True)
        target = temp / temp.sum(dim=1, keepdim=True)
    loss = torch.stack(losses).mean() + trainer._lambda * F.kl_div(cs.log(), target, reduction='batchmean')
    return loss, cs.unsqueeze(1) if corrected else cs, torch.cat(predictions)


class PackedTaNPTest(TestCase):
    def test_predictions_gradients_and_adam_step_match_reference(self):
        torch.manual_seed(31)
        base = json.loads((ROOT / 'configs/tanp_gating_film_movielens_final.json').read_text())['parameters']
        features = {
            'vocab_sizes': {name: 3 for name in ('rate','genre','director','actor','gender','age','occupation','zipcode','year')},
            'users': [[0,1,2,0], [1,2,0,1], [2,0,1,2]],
            'items': [{'rate': i, 'genre': [i, (i+1)%3], 'director': [i], 'actor': [i], 'year': i} for i in range(3)],
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'content.json'; path.write_text(json.dumps(features))
            for decoder, loss_type, year, group in (
                ('gating_film','mse',0,'linear_sigmoid'),
                ('gating_film','mse',1,'linear_sigmoid'),
                ('film','bce_logits',0,'sum'),
            ):
                with self.subTest(decoder=decoder, loss=loss_type, year=year):
                    cfg = {**base, 'content_features_path': str(path), 'use_cuda': False,
                           'content_include_year': year, 'second_embedding_dim': 2,
                           'decoder': decoder, 'prediction_loss': loss_type, 'group_representation': group}
                    serial = Trainer(cfg).double(); packed = deepcopy(serial)
                    sx, sy, qx, qy = [], [], [], []
                    for i, (ns,nq) in enumerate(((2,3),(3,2),(1,4))):
                        sx.append(torch.tensor([[j%3,i] for j in range(ns)]))
                        qx.append(torch.tensor([[(j+1)%3,i] for j in range(nq)]))
                        sy.append(torch.tensor([float(j%2) for j in range(ns)], dtype=torch.double))
                        qy.append(torch.tensor([float(j%2) for j in range(nq)], dtype=torch.double))
                    parts=(sx,sy,qx,qy)
                    noise=torch.randn(3, cfg['z_dim'], dtype=torch.double)
                    l1,c1,p1=reference(serial,parts,noise)
                    l2,c2,p2=packed_objective(packed,*parts,noise=noise)
                    torch.testing.assert_close(p1,p2,rtol=1e-8,atol=1e-9)
                    torch.testing.assert_close(l1,l2,rtol=1e-8,atol=1e-9)
                    torch.testing.assert_close(c1,c2,rtol=1e-8,atol=1e-9)
                    l1.backward();l2.backward()
                    for (name,a),(name2,b) in zip(serial.named_parameters(),packed.named_parameters()):
                        self.assertEqual(name,name2)
                        if a.grad is None:
                            self.assertIsNone(b.grad)
                        else:
                            torch.testing.assert_close(a.grad,b.grad,rtol=1e-7,atol=1e-9,msg=name)
                    serial.optimizer.step();packed.optimizer.step()
                    for a,b in zip(serial.parameters(),packed.parameters()):
                        torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-8)
                    self.assertEqual(set(serial.state_dict()),set(packed.state_dict()))
                    enable_packed_training(packed)
                    value,c=packed.global_update(*parts)
                    self.assertTrue(torch.isfinite(torch.tensor(value)))
                    self.assertEqual(c.shape,(3,1,cfg['clusters_k']))

    def test_corrected_training_and_inference_match_serial(self):
        torch.manual_seed(31)
        base = json.loads((ROOT / 'configs/tanp_gating_film_movielens_final.json').read_text())['parameters']
        features = {
            'vocab_sizes': {name: 3 for name in ('rate','genre','director','actor','gender','age','occupation','zipcode','year')},
            'users': [[0,1,2,0], [1,2,0,1], [2,0,1,2]],
            'items': [{'rate': i, 'genre': [i, (i+1)%3], 'director': [i], 'actor': [i], 'year': i} for i in range(3)],
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'content.json'; path.write_text(json.dumps(features))
            for decoder, loss_type, year, group in (
                ('gating_film','mse',0,'linear_sigmoid'),
                ('gating_film','mse',1,'linear_sigmoid'),
                ('film','bce_logits',0,'sum'),
            ):
                with self.subTest(decoder=decoder, loss=loss_type, year=year):
                    cfg = {**base, 'content_features_path': str(path), 'use_cuda': False,
                           'content_include_year': year, 'second_embedding_dim': 2,
                           'decoder': decoder, 'prediction_loss': loss_type, 'group_representation': group}
                    serial = Trainer(cfg).double(); packed = deepcopy(serial)
                    sx, sy, qx, qy = [], [], [], []
                    for i, (ns,nq) in enumerate(((2,3),(3,2),(1,4))):
                        sx.append(torch.tensor([[j%3,i] for j in range(ns)]))
                        qx.append(torch.tensor([[(j+1)%3,i] for j in range(nq)]))
                        sy.append(torch.tensor([float(j%2) for j in range(ns)], dtype=torch.double))
                        qy.append(torch.tensor([float(j%2) for j in range(nq)], dtype=torch.double))
                    parts=(sx,sy,qx,qy)
                    noise=torch.randn(3, cfg['z_dim'], dtype=torch.double)
                    l1,c1,p1=reference(serial,parts,noise,corrected=True)
                    l2,c2,p2=packed_objective(packed,*parts,noise=noise,corrected_clustering=True)
                    torch.testing.assert_close(p1,p2,rtol=1e-8,atol=1e-9)
                    torch.testing.assert_close(l1,l2,rtol=1e-8,atol=1e-9)
                    torch.testing.assert_close(c1,c2,rtol=1e-8,atol=1e-9)
                    l1.backward();l2.backward()
                    for (name,a),(name2,b) in zip(serial.named_parameters(),packed.named_parameters()):
                        self.assertEqual(name,name2)
                        if a.grad is None:
                            self.assertIsNone(b.grad)
                        else:
                            torch.testing.assert_close(a.grad,b.grad,rtol=1e-7,atol=1e-9,msg=name)
                    serial.optimizer.step();packed.optimizer.step()
                    for a,b in zip(serial.parameters(),packed.parameters()):
                        torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-8)
                    self.assertEqual(set(serial.state_dict()),set(packed.state_dict()))
                    serial.eval(); packed.eval()
                    expected=[]
                    with torch.no_grad():
                        for i in range(3):
                            with patch('torch.randn_like',return_value=noise[i]):
                                expected.append(serial.np(sx[i],sy[i],qx[i],None).flatten())
                        actual=packed_predictions(packed,sx,sy,qx,noise=noise)
                    torch.testing.assert_close(torch.cat(expected),actual,rtol=1e-8,atol=1e-9)
                    eqx=[x.repeat((10+len(x)-1)//len(x),1) for x in qx]
                    eqy=[y.repeat((10+len(y)-1)//len(y)) for y in qy]
                    dataset=list(zip(sx,sy,eqx,eqy))
                    with patch('torch.randn_like',side_effect=[noise[i] for i in range(3)]):
                        reference_metrics=testing(serial,cfg,dataset)
                    with patch('torch.randn_like',side_effect=[noise[:2],noise[2:]]):
                        fast_metrics=packed_testing(packed,{**cfg,'batch_size':2},dataset)
                    torch.testing.assert_close(torch.tensor(reference_metrics),torch.tensor(fast_metrics))
                    packed.train()

                    enable_packed_training(packed)
                    value,c=packed.global_update(*parts)
                    self.assertTrue(torch.isfinite(torch.tensor(value)))
                    self.assertEqual(c.shape,(3,1,cfg['clusters_k']))

    def test_unsupported_training_is_rejected(self):
        from types import SimpleNamespace
        for split,dropout in (('random',0),('episode',.2)):
            trainer=SimpleNamespace(training_split=split,np=SimpleNamespace(dropout_rate=dropout))
            with self.assertRaises(ValueError): enable_packed_training(trainer)
