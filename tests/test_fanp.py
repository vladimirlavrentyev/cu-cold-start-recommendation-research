import sys
from pathlib import Path
from unittest import TestCase
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.fanp import FANP,ConditionalFlow,AffineAutoregressiveFlow,rbf_mmd,ModulatedHyperDecoder


class FlowTest(TestCase):
    def test_autoregressive_jacobian_and_inverse_density(self):
        torch.manual_seed(13)
        flow=AffineAutoregressiveFlow(4,3,[8,7],1.).double()
        x=torch.randn(4,dtype=torch.double,requires_grad=True);c=torch.randn(3,dtype=torch.double)
        y,logdet=flow(x,c)
        jac=torch.autograd.functional.jacobian(lambda t:flow(t,c)[0],x)
        torch.testing.assert_close(torch.triu(jac,diagonal=1),torch.zeros_like(jac),atol=1e-12,rtol=0)
        torch.testing.assert_close(logdet,torch.linalg.slogdet(jac).logabsdet,atol=1e-9,rtol=1e-9)
        restored,inverse_ld=flow.inverse(y,c)
        torch.testing.assert_close(restored,x,rtol=1e-9,atol=1e-9)
        torch.testing.assert_close(inverse_ld,-logdet,rtol=1e-9,atol=1e-9)
        (restored.square().sum()+inverse_ld).backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_chained_flow_conditioned_batch_roundtrip(self):
        torch.manual_seed(20)
        f=ConditionalFlow(3,5,3,[9,8],.5,True).double()
        x=torch.randn(2,7,3,dtype=torch.double);c=torch.randn(2,1,5,dtype=torch.double)
        y,ld=f(x,c);restored,ild=f.inverse(y,c)
        torch.testing.assert_close(x,restored,rtol=1e-8,atol=1e-8)
        torch.testing.assert_close(ld+ild,torch.zeros_like(ld),rtol=0,atol=1e-8)
        single=ConditionalFlow(1,2,2,[3],.5,True).double()
        x=torch.randn(2,4,1,dtype=torch.double);c=torch.randn(2,1,2,dtype=torch.double)
        y,_=single(x,c);torch.testing.assert_close(single.inverse(y,c)[0],x,rtol=1e-9,atol=1e-9)

    def test_mmd_compares_distributions_within_each_task(self):
        x=torch.tensor([[[0.],[0.]],[[10.],[10.]]],dtype=torch.double)
        y=x.flip(0)
        value=rbf_mmd(x,y,bandwidth=1.)
        self.assertEqual(tuple(value.shape),(2,))
        self.assertTrue((value>1).all()) # Would vanish if tasks were mixed into one batch distribution.
        torch.testing.assert_close(rbf_mmd(x,x),torch.zeros(2,dtype=torch.double),atol=1e-9,rtol=0)


class FANPTest(TestCase):
    def config(self,regularizer='kl'):
        return {'embedding_mode':'ids','embedding_dim':3,'id_hidden_dim':4,'latent_dim':3,'task_dim':4,
                'flow_condition_dim':5,'flow_layers':2,'flow_hidden':[7,6],'flow_max_log_scale':.5,
                'hidden_dims':[6],'decoder_dims':[7,5],'hyper_hidden':[6],
                'centroids':3,'pool_count':1,'cluster_lambda':.1,'regularizer':regularizer,
                'mmd_samples':5,'kl_samples':4,'prediction_loss':'mse'}
    def data(self):
        sx=[torch.tensor([[0,0],[1,0],[2,0]]),torch.tensor([[2,1],[3,1]])]
        sy=[torch.tensor([1.,4.,5.],dtype=torch.double),torch.tensor([2.,5.],dtype=torch.double)]
        qx=[torch.tensor([[3,0],[4,0]]),torch.tensor([[0,1],[1,1],[4,1]])]
        qy=[torch.tensor([3.,2.],dtype=torch.double),torch.tensor([4.,1.,5.],dtype=torch.double)]
        return sx,sy,qx,qy
    def test_both_paper_objectives_train_end_to_end(self):
        for reg in ('kl','mmd'):
            torch.manual_seed(2020);model=FANP(self.config(reg),2,5).double()
            loss,parts=model.loss_batch(*self.data());self.assertEqual(set(parts),{'prediction','regularization','clustering'})
            self.assertTrue(torch.isfinite(loss));loss.backward()
            for prefix in ('embedding','base_hidden','flow','task_network','relevance','decoder'):
                grads=[p.grad for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
                self.assertTrue(grads,prefix)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads),prefix)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.relevance.parameters()))
    def test_support_permutation_and_ragged_batch_invariance(self):
        torch.manual_seed(12);model=FANP(self.config(),2,5).double().eval()
        sx,sy,qx,qy=self.data();noise=torch.randn(2,3,dtype=torch.double)
        expected=model.predict_batch(sx,sy,qx,noise)
        perm=[torch.tensor([2,0,1]),torch.tensor([1,0])]
        shuffled=model.predict_batch([x[p] for x,p in zip(sx,perm)],[y[p] for y,p in zip(sy,perm)],qx,noise)
        torch.testing.assert_close(expected,shuffled,rtol=1e-8,atol=1e-9)
        pieces=[model.predict_batch([sx[i]],[sy[i]],[qx[i]],noise[i:i+1]) for i in range(2)]
        torch.testing.assert_close(expected,torch.cat(pieces),rtol=1e-8,atol=1e-9)
        self.assertEqual(tuple(expected.shape),(5,))
        with self.assertRaises(TypeError):model.predict_batch(sx,sy,qx,noise=noise,query_labels=qy)
        diag=model.assignment_diagnostics(sx,sy,qx)
        torch.testing.assert_close(diag['assignments'].sum(-1),torch.ones(2,1,dtype=torch.double))
    def test_content_side_information_and_bce(self):
        cfg=self.config('mmd');cfg.update(embedding_mode='content',prediction_loss='bce_logits',content_include_year=False)
        content={'vocab_sizes':{n:3 for n in ('gender','age','occupation','zipcode','rate','genre','director','actor')},
                 'users':[[0,1,2,0],[1,0,2,1]],
                 'items':[{'rate':i%3,'genre':[i%3,(i+1)%3],'director':[i%3],'actor':[i%3]} for i in range(5)]}
        model=FANP(cfg,2,5,content).double();sx,sy,qx,qy=self.data()
        sy=[(y>=4).double() for y in sy];qy=[(y>=4).double() for y in qy]
        loss,_=model.loss_batch(sx,sy,qx,qy);self.assertTrue(torch.isfinite(loss));loss.backward()
    def test_poolset_requires_honest_pretrained_initialization(self):
        cfg=self.config();cfg['pool_count']=3
        model=FANP(cfg,2,5).double()
        with self.assertRaises(RuntimeError):model.predict_batch(*self.data()[:3])
        model.relevance.initialize_pretrained_pool(torch.randn(3,4,dtype=torch.double))
        self.assertEqual(model.predict_batch(*self.data()[:3]).numel(),5)


class PoolPretrainTest(TestCase):
    def test_pretraining_selects_only_most_frequent_train_entities(self):
        from cold_start_research.fanp_pretrain import pretrain_pool,tower_vectors
        cfg={'embedding_mode':'ids','embedding_dim':3,'latent_dim':3,'task_dim':3,
             'flow_condition_dim':4,'flow_layers':1,'flow_hidden':[4],
             'hidden_dims':[4],'decoder_dims':[4],'hyper_hidden':[4],
             'pool_count':3,'centroids':4,'prediction_loss':'bce_logits'}
        torch.manual_seed(2020);model=FANP(cfg,5,7).double()
        # Users 3/4 and items 4/5/6 are heldout-like and never passed to warmup.
        sx=[torch.tensor([[0,0],[1,0],[0,0]]),torch.tensor([[0,1],[2,1]])]
        sy=[torch.tensor([1.,0.,1.],dtype=torch.double),torch.tensor([1.,0.],dtype=torch.double)]
        qx=[torch.tensor([[1,0],[2,0]]),torch.tensor([[0,1]])]
        qy=[torch.tensor([1.,0.],dtype=torch.double),torch.tensor([1.],dtype=torch.double)]
        data=list(zip(sx,sy,qx,qy));before=model.embedding.user.first.weight.detach().clone()
        info=pretrain_pool(model,data,{'pretrain_epochs':2,'pretrain_batch_size':3,'pretrain_lr':1e-3})
        self.assertEqual(info['selected_user_ids'],[0,1])
        self.assertEqual(info['selected_item_ids'],[0,1]) # item1/item2 tie -> smaller ID
        self.assertEqual(info['selected_user_frequencies'],[5,3])
        self.assertEqual(info['selected_item_frequencies'],[4,2])
        self.assertEqual(info['examples'],8);self.assertEqual(len(info['epoch_losses']),2)
        self.assertTrue(bool(model.relevance.pretrained_ready))
        self.assertFalse(torch.equal(before[:2],model.embedding.user.first.weight[:2]))
        torch.testing.assert_close(before[3:],model.embedding.user.first.weight[3:],rtol=0,atol=0)
        with torch.no_grad():
            us=tower_vectors(model,torch.tensor([[0,0],[0,1]]))[0]
            it=tower_vectors(model,torch.tensor([[0,0],[1,0]]))[1]
            torch.testing.assert_close(model.relevance.pools[2],torch.cat((us,it)),rtol=0,atol=0)
            self.assertTrue(torch.isfinite(model.predict_batch(sx,sy,qx)).all())

    def test_content_pretraining_explicit_dimension_rule(self):
        from cold_start_research.fanp_pretrain import tower_vectors
        cfg={'embedding_mode':'content','embedding_dim':2,'task_dim':3,'latent_dim':2,
             'flow_condition_dim':3,'flow_layers':1,'flow_hidden':[3],
             'hidden_dims':[3],'decoder_dims':[3],'hyper_hidden':[3],'pool_count':3,'centroids':2}
        content={'vocab_sizes':{n:2 for n in ('gender','age','occupation','zipcode','rate','genre','director','actor')},
                 'users':[[0,1,0,1]],'items':[{'rate':0,'genre':[0],'director':[0],'actor':[1]}]}
        model=FANP(cfg,1,1,content)
        with self.assertRaises(ValueError):tower_vectors(model,torch.tensor([[0,0]]))
