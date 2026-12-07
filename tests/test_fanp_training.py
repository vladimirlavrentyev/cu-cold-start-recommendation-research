"""Numerical resume and immutable-completion integration tests for FANP."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
import cold_start_research.fanp_experiment as experiment


class FANPTrainingIntegrationTest(TestCase):
    def suite(self):
        return {
            'protocol':'synthetic integration test; no external data',
            'model':{'embedding_mode':'ids','embedding_dim':2,'id_hidden_dim':3,
                     'latent_dim':2,'task_dim':3,'flow_condition_dim':3,
                     'flow_layers':1,'flow_hidden':[4],'flow_max_log_scale':.5,
                     'hidden_dims':[4],'decoder_dims':[4],'hyper_hidden':[4],
                     'centroids':2,'pool_count':1,'cluster_lambda':.1,
                     'regularizer':'kl','kl_samples':2,'mmd_samples':2},
            'datasets':{'movielens':{'prediction_loss':'mse'}},
            'variants':{'fanp':{}},
            'training':{'epochs':2,'batch_size':2,'learning_rate':.001,
                        'drop_last':False,'gradient_clip':1.,'validation_samples':1,'selection_metric':'ndcg10'},
        }

    def synthetic_dataset(self):
        def task(uid,shift=0):
            x=torch.tensor([[item,uid] for item in range(30)],dtype=torch.long)
            y=torch.tensor([float((item+uid+shift)%5+1) for item in range(30)])
            return x[:20],y[:20],x[20:],y[20:]
        # Distinct user sets; real ranking evaluation still runs on ten query items.
        parts={'training':[task(u) for u in range(4)],
               'validation':[task(4)],'testing':[task(5)]}
        contract={'dataset':'movielens','num_users':6,'num_items':30,
                  'episode_dir':'synthetic_fixed_episodes','support':20}
        return contract,parts

    def patches(self):
        return patch.multiple(experiment,
            dataset=lambda _:self.synthetic_dataset(),
            codes=lambda:{'synthetic_test':'fixed'})

    def train(self,root):
        return experiment.train_one(root,Path(root)/'data',self.suite(),
                                    'movielens','fanp',2020,device='cpu')

    def load(self,path):
        return torch.load(path,map_location='cpu',weights_only=False)

    def assert_tree_equal(self,a,b):
        if torch.is_tensor(a):
            self.assertTrue(torch.is_tensor(b));torch.testing.assert_close(a,b,rtol=0,atol=0)
        elif isinstance(a,dict):
            self.assertEqual(set(a),set(b))
            for key in a:self.assert_tree_equal(a[key],b[key])
        elif isinstance(a,(tuple,list)):
            self.assertEqual(type(a),type(b));self.assertEqual(len(a),len(b))
            for x,y in zip(a,b):self.assert_tree_equal(x,y)
        else:self.assertEqual(a,b)

    def numerical_history(self,path):
        return [{k:v for k,v in row.items() if not k.endswith('_seconds')}
                for row in json.loads(Path(path).read_text())]

    def test_interruption_resume_matches_uninterrupted_weights_optimizer_and_selection(self):
        with TemporaryDirectory() as temp,self.patches():
            root=Path(temp)
            continuous=self.train(root/'continuous')
            original_atomic=experiment.atomic_torch
            def stop_after_checkpoint(path,value):
                original_atomic(path,value)
                if Path(path).name=='checkpoint.pt' and value['epoch']==0:
                    raise KeyboardInterrupt('Simulated disconnect after epoch-0 checkpoint is committed')
            with patch.object(experiment,'atomic_torch',side_effect=stop_after_checkpoint):
                with self.assertRaises(KeyboardInterrupt):self.train(root/'interrupted')
            interrupted=root/'interrupted/artifacts/runs/fanp_movielens_seed2020'
            self.assertFalse((interrupted/'complete.json').exists())
            self.assertEqual(self.load(interrupted/'checkpoint.pt')['epoch'],0)
            # Only the optimizer checkpoint is authoritative after a disconnect.
            # Exercise repair of missing/stale best and history sidecars on resume.
            (interrupted/'best.pt').unlink()
            (interrupted/'selection.json').write_text('{"epoch":999,"validation_ndcg10":999}')
            (interrupted/'history.json').write_text('[]')
            resumed=self.train(root/'interrupted')
            self.assertTrue((resumed/'complete.json').is_file())
            for filename in ('best.pt','final.pt'):
                self.assert_tree_equal(self.load(continuous/filename),self.load(resumed/filename))
            cp1=self.load(continuous/'checkpoint.pt');cp2=self.load(resumed/'checkpoint.pt')
            for key in ('model','optimizer','best','best_model','epoch','torch_rng','python_rng'):
                self.assert_tree_equal(cp1[key],cp2[key])
            self.assertEqual(self.numerical_history(continuous/'history.json'),self.numerical_history(resumed/'history.json'))
            self.assertEqual(json.loads((continuous/'selection.json').read_text()),json.loads((resumed/'selection.json').read_text()))
            self.assertEqual([r['epoch'] for r in json.loads((resumed/'history.json').read_text())],[0,1])

    def test_completed_run_skips_without_constructing_another_model_or_rewriting_artifacts(self):
        with TemporaryDirectory() as temp,self.patches():
            run=self.train(Path(temp)/'finished')
            snapshots={name:(run/name).read_bytes() for name in
                       ('best.pt','final.pt','checkpoint.pt','history.json','selection.json','complete.json')}
            # A completed run must return before creating a model/optimizer or changing RNG.
            rng=torch.get_rng_state().clone()
            with patch.object(experiment,'model_for',side_effect=AssertionError('Must skip model construction')):
                self.assertEqual(self.train(Path(temp)/'finished'),run)
            torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
            self.assertEqual(snapshots,{name:(run/name).read_bytes() for name in snapshots})

    def test_completed_run_rejects_corrupt_weights_selection_and_history(self):
        with TemporaryDirectory() as temp,self.patches():
            run=self.train(Path(temp)/'finished')
            for filename in ('best.pt','selection.json','history.json'):
                with self.subTest(artifact=filename):
                    path=run/filename;original=path.read_bytes()
                    if filename.endswith('.pt'):path.write_bytes(original+b'corrupt')
                    elif filename=='selection.json':path.write_text('{"epoch":999,"validation_ndcg10":999}')
                    else:path.write_text('[]')
                    try:
                        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
                            self.train(Path(temp)/'finished')
                    finally:path.write_bytes(original)

    def test_binary_rating_error_uses_probabilities_while_ranking_uses_logits(self):
        labels=[0.,1.]*5
        scores=[-2.,2.]*5
        values=experiment.metric_values(labels,scores,.5)
        probability=float(torch.sigmoid(torch.tensor(-2.,dtype=torch.double)))
        self.assertAlmostEqual(values['mse'],probability**2,places=12)
        self.assertEqual(values['standard_precision5'],1.)
        self.assertAlmostEqual(values['ndcg10'],1.,places=12)
        # Explicit feedback must continue to use raw rating estimates, without sigmoid.
        ratings=[1.,5.]*5
        continuous=experiment.metric_values(ratings,ratings,4.)
        self.assertEqual(continuous['mse'],0.)
