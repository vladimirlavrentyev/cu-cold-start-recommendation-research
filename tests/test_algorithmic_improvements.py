import unittest
import numpy as np
from cold_start_research.algorithmic_improvements import fuse,score,group_weight,repartition

def row(scores,labels=None,uid=1,size=20):
    n=len(scores)
    return dict(seed=2020,user_id=uid,support_size=size,items=np.arange(n),
                labels=np.asarray(labels if labels is not None else [1,0,1,0],dtype=float),
                scores=np.asarray(scores,dtype=float),diagnostics={},rating_scores=False)

class MixturesTest(unittest.TestCase):
    def test_endpoints_preserve_ranking_and_ties(self):
        a=[row([3,3,1,0])];b=[row([0,1,3,3])]
        self.assertEqual(score(a),score(fuse(a,b,dict(mode='constant',weight=1))))
        self.assertEqual(score(b),score(fuse(a,b,dict(mode='constant',weight=0))))
    def test_separate_score_scales_do_not_change_rank_fusion(self):
        a=[row([3,2,1,0])];b=[row([0,1,2,3])]
        first=fuse(a,b,dict(mode='constant',weight=.25))
        b[0]['scores']=b[0]['scores']*1000+400
        np.testing.assert_array_equal(first[0]['scores'],fuse(a,b,dict(mode='constant',weight=.25))[0]['scores'])
    def test_query_labels_do_not_change_mixed_predictions(self):
        a=[row([3,2,1,0])];b=[row([0,1,2,3])]
        first=fuse(a,b,dict(mode='constant',weight=.5))[0]['scores']
        a[0]['labels']=np.array([0,1,0,1]);b[0]['labels']=a[0]['labels'].copy()
        np.testing.assert_array_equal(first,fuse(a,b,dict(mode='constant',weight=.5))[0]['scores'])
    def test_candidate_mismatch_is_rejected(self):
        a=[row([3,2,1,0])];b=[row([0,1,2,3])];b[0]['items']=b[0]['items'][::-1]
        with self.assertRaises(ValueError):fuse(a,b,dict(mode='constant',weight=.5))
    def test_schedule_uses_only_support_length(self):
        self.assertGreater(group_weight(dict(mode='short_group',scale=5),1),group_weight(dict(mode='short_group',scale=5),20))
        self.assertLess(group_weight(dict(mode='long_group',scale=5),1),group_weight(dict(mode='long_group',scale=5),20))
    def test_repartition_is_disjoint_and_preserves_entire_episodes(self):
        pool=[]
        for uid in range(30):
            x=np.column_stack([np.arange(30),np.full(30,uid)]);y=np.ones(30)
            pool.append((x[:20],y[:20],x[20:],y[20:]))
        old=dict(training=pool[:20],validation=pool[20:25],testing=pool[25:])
        split=repartition(old,2030);again=repartition(old,2030)
        ids=lambda p:[int(r[0][0,1]) for r in p]
        allids=sum([ids(p) for p in split.values()],[])
        self.assertEqual(sorted(allids),list(range(30)))
        self.assertEqual(len(set(allids)),30)
        self.assertEqual({k:ids(v) for k,v in split.items()},{k:ids(v) for k,v in again.items()})

if __name__=='__main__':unittest.main()
