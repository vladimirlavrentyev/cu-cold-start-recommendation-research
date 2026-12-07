"""Dataset contract regressions; no network or external Drive access."""
import json
import pickle
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import torch
from cold_start_research.fanp_data import audit, load_episodes, prepare_lastfm, safe_extract, LASTFM_HASHES

PARTS=('supp_x','supp_y','query_x','query_y')


class FanpDataTest(TestCase):
    def fixture(self,directory,binary=False):
        data=Path(directory);episode='fixed_test_episodes'
        payloads={
            'episode_audit.json':{'episode_dir':episode},
            'user_list.json':[0,1,2], 'item_list.json':list(range(40)),
            'interaction_dict_x.json':{str(u):list(range(40)) for u in range(3)},
            'interaction_dict_y.json':{str(u):[0 if binary else 4]*40 for u in range(3)},
        }
        for name,value in payloads.items():(data/name).write_text(json.dumps(value))
        for uid,split in enumerate(('training','validation','testing')):
            folder=data/split/episode;folder.mkdir(parents=True);(folder/'.complete').write_text('complete\n')
            x=torch.tensor([[i,uid] for i in range(40)],dtype=torch.long)
            y=torch.full((40,),0. if binary else 4.,dtype=torch.float32)
            for name,value in zip(PARTS,(x[:20],y[:20],x[20:],y[20:])):
                with (folder/f'{name}_0.pkl').open('wb') as stream:pickle.dump(value,stream)
        return data,episode

    def change(self,data,episode,split,part,mutate):
        path=data/split/episode/f'{part}_0.pkl'
        with path.open('rb') as stream:value=pickle.load(stream)
        mutate(value)
        with path.open('wb') as stream:pickle.dump(value,stream)

    def test_valid_contract_is_stable_and_rejects_changed_frozen_inputs(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            result=audit(data,'movielens',[1,1,1])
            self.assertEqual(result['num_users'],3)
            self.assertEqual(result['splits']['testing']['query_min'],20)
            self.assertEqual(result,audit(data,'movielens',[1,1,1]))
            self.change(data,episode,'testing','query_y',lambda v:v.fill_(5.))
            with self.assertRaises(ValueError):audit(data,'movielens',[1,1,1])

    def test_out_of_range_items_and_users_are_rejected(self):
        for part,column,value in [('query_x',0,40),('query_x',0,-1),('supp_x',1,3)]:
            with self.subTest(part=part,column=column,value=value),TemporaryDirectory() as temp:
                data,episode=self.fixture(temp)
                # Keep within-task user IDs consistent for the explicit out-of-range check.
                if column==1:
                    for p in ('supp_x','query_x'):
                        self.change(data,episode,'testing',p,lambda v:v[:,1].fill_(value))
                else:self.change(data,episode,'testing',part,lambda v:v[0,column].fill_(value))
                with self.assertRaises(AssertionError):audit(data,'movielens')

    def test_invalid_feedback_is_rejected(self):
        for dataset,label in [('movielens',0.),('movielens',5.5),('movielens',float('nan')),('lastfm',2.)]:
            with self.subTest(dataset=dataset,label=label),TemporaryDirectory() as temp:
                data,episode=self.fixture(temp,binary=dataset=='lastfm')
                self.change(data,episode,'training','supp_y',lambda v:v[0].fill_(label))
                with self.assertRaises(AssertionError):audit(data,dataset)

    def test_support_query_item_overlap_is_rejected(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            self.change(data,episode,'testing','query_x',lambda v:v[0,0].fill_(0))
            with self.assertRaises(AssertionError):audit(data,'movielens')

    def test_shared_users_across_splits_are_rejected(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            for part in ('supp_x','query_x'):
                self.change(data,episode,'testing',part,lambda v:v[:,1].fill_(0))
            with self.assertRaises(AssertionError):audit(data,'movielens')

    def test_incomplete_episode_cache_is_rejected(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            (data/'validation'/episode/'.complete').unlink()
            with self.assertRaises(ValueError):load_episodes(data,'validation',episode)

    def test_movie_query_minimum_is_twenty(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            for part in ('query_x','query_y'):
                path=data/'testing'/episode/f'{part}_0.pkl'
                with path.open('rb') as f:values=pickle.load(f)
                with path.open('wb') as f:pickle.dump(values[:10],f)
            with self.assertRaises(AssertionError):audit(data,'movielens')

    def test_audit_can_read_source_without_adding_metadata(self):
        with TemporaryDirectory() as temp:
            data,episode=self.fixture(temp)
            contract=audit(data,'movielens',record_contract=False)
            self.assertEqual(contract['support'],20)
            self.assertFalse((data/'fanp_data.json').exists())

    def test_zip_traversal_is_rejected_before_extraction(self):
        import zipfile
        with TemporaryDirectory() as temp:
            root=Path(temp);path=root/'unsafe.zip'
            with zipfile.ZipFile(path,'w') as archive:archive.writestr('../escape.txt','bad')
            with self.assertRaises(ValueError):safe_extract(path,root/'destination')
            self.assertFalse((root/'escape.txt').exists())

    @skipUnless((ROOT/'third_party/TaNP/data.zip').is_file(),'Pinned author archive not checked out')
    def test_pinned_lastfm_archive_recreates_previous_tanp_episodes(self):
        with TemporaryDirectory() as temp:
            result=prepare_lastfm(ROOT/'third_party/TaNP/data.zip',Path(temp)/'lastfm')
            self.assertEqual([result['splits'][s]['tasks'] for s in ('training','validation','testing')],[248,35,66])
            self.assertEqual({s:result['splits'][s]['semantic_sha256'] for s in LASTFM_HASHES},LASTFM_HASHES)
            self.assertEqual(result,prepare_lastfm(ROOT/'third_party/TaNP/data.zip',Path(temp)/'lastfm'))
