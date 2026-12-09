import unittest
import numpy as np
import pandas as pd
from cold_start_research.algorithmic_final_checks import choose_mixes,effects,PAIRS,CONTRASTS
from cold_start_research.algorithmic_improvements import score,fuse

def bank(scores):
    return [dict(seed=2020,user_id=1,support_size=20,items=np.arange(10),
        labels=np.array([1]*5+[0]*5,dtype=float),scores=np.asarray(scores,dtype=float),
        diagnostics={},rating_scores=False)]

class FinalChecksTest(unittest.TestCase):
    def test_equal_grid_size_for_all_ablation_pairs(self):
        c=dict(group_weights=[0,.5,1],schedule_scales=[1,5])
        a=bank(range(10));b=bank(range(10,0,-1))
        for pair in PAIRS:
            selected,trials=choose_mixes(a,b,c)
            self.assertEqual(len(trials),7)
            self.assertEqual(set(selected),{'fixed','schedule'})
    def test_fixed_selection_is_at_least_as_good_as_either_endpoint_on_validation(self):
        a=bank(range(10));b=bank(range(10,0,-1));c=dict(group_weights=[0,.5,1],schedule_scales=[1])
        chosen,_=choose_mixes(a,b,c)
        self.assertGreaterEqual(chosen['fixed']['validation_score'],max(score(a),score(b)))
    def test_swapping_components_and_complementing_weight_preserves_mixture(self):
        a=bank(range(10));b=bank(range(10,0,-1))
        x=fuse(a,b,dict(mode='constant',weight=.25))
        y=fuse(b,a,dict(mode='constant',weight=.75))
        np.testing.assert_array_equal(x[0]['scores'],y[0]['scores'])
    def test_direct_schedule_fixed_contrast_averages_seed_effects_per_user(self):
        rows=[]
        for seed,d in [(2020,.01),(2021,.03)]:
            for uid in [1,2]:
                for name,value in [('v2_fixed',.7),('v2_schedule',.7+d)]:
                    rows.append(dict(dataset='movielens',support_size=20,user_id=uid,seed=seed,method=name,ndcg10=value))
        result=effects(pd.DataFrame(rows),dict(bootstrap_repeats=50,practical_delta=.01),CONTRASTS)
        self.assertAlmostEqual(result.iloc[0].delta_pp,2.)
        self.assertAlmostEqual(result.iloc[0].ci95_low_pp,2.)
        self.assertEqual(result.iloc[0].users,2)
    def test_missing_user_pair_is_rejected(self):
        rows=pd.DataFrame([dict(dataset='lastfm',support_size=20,user_id=1,seed=2020,method='v2_fixed',ndcg10=.7),
                           dict(dataset='lastfm',support_size=20,user_id=2,seed=2020,method='v2_schedule',ndcg10=.8)])
        with self.assertRaises(ValueError):effects(rows,dict(bootstrap_repeats=50,practical_delta=.01),CONTRASTS)

if __name__=='__main__':unittest.main()
