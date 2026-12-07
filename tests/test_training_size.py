import json,pickle,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import torch
from cold_start_research.training_size import prepare,verify,folder_sha,load

class TrainingSizeTest(TestCase):
    def fixture(self,source):
        source.mkdir();old='original'
        lengths={0:40,1:200,2:30,3:39,4:29,5:201,6:40,7:40}
        tx={str(u):list(range(n)) for u,n in lengths.items()}
        ty={u:[float(i%5+1) for i in v] for u,v in tx.items()}
        for name,obj in [('interaction_dict_x.json',tx),('interaction_dict_y.json',ty),('manifest.json',{}),
             ('content_features.json',{}),('user_list.json',list(lengths)),('item_list.json',list(range(202))),
             ('episode_audit.json',{'episode_dir':old,'splits':{'training':{'episodes':2,'users':2},'validation':{'episodes':1,'users':1},'testing':{'episodes':1,'users':1}}})]:
            (source/name).write_text(json.dumps(obj))
        for name,obj in [('training_dict_x_0.700000.pkl',{u:v for u,v in tx.items() if int(u)<6}),
                         ('training_dict_y_0.700000.pkl',{u:v for u,v in ty.items() if int(u)<6}),
                         ('valid_dict_x_0.100000.pkl',{'6':tx['6']}),('test_dict_x_0.200000.pkl',{'7':tx['7']})]:
            with (source/name).open('wb') as f:pickle.dump(obj,f)
        for split,uids in [('training',[0,1]),('validation',[6]),('testing',[7])]:
            folder=source/split/old;folder.mkdir(parents=True);(folder/'.complete').write_text('complete\n')
            for i,uid in enumerate(uids):
                x=torch.tensor([[m,uid] for m in tx[str(uid)]]);y=torch.tensor(ty[str(uid)])
                for name,obj in [('supp_x',x[:20]),('supp_y',y[:20]),('query_x',x[20:]),('query_y',y[20:])]:
                    with (folder/f'{name}_{i}.pkl').open('wb') as f:pickle.dump(obj,f)

    def test_only_original_train_short_users_are_appended(self):
        with TemporaryDirectory() as temp:
            s=Path(temp)/'source';d=Path(temp)/'expanded';self.fixture(s)
            before={split:folder_sha(s/split/'original') for split in ('training','validation','testing')}
            result=prepare(s,d);audit=json.loads((d/'episode_audit.json').read_text());new=audit['episode_dir']
            self.assertEqual(result['source_train_users'],2);self.assertEqual(result['new_train_users'],4)
            self.assertEqual([r['internal_user_id'] for r in result['added_users']],[2,3])
            self.assertEqual([r['query'] for r in result['added_users']],[10,19])
            for split in ('validation','testing'):self.assertEqual(before[split],folder_sha(d/split/new))
            self.assertEqual(before['training'],folder_sha(s/'training/original'))
            self.assertEqual(len(load(d/'training'/new/'supp_x_2.pkl')),20)
            self.assertEqual(verify(s,d),result)
            self.assertEqual(prepare(s,d),result)

    def test_a_modified_heldout_file_is_rejected(self):
        with TemporaryDirectory() as temp:
            s=Path(temp)/'source';d=Path(temp)/'expanded';self.fixture(s);prepare(s,d)
            new=json.loads((d/'episode_audit.json').read_text())['episode_dir']
            with (d/'testing'/new/'query_y_0.pkl').open('ab') as f:f.write(b'changed')
            with self.assertRaises(AssertionError):verify(s,d)

    def test_incomplete_source_train_is_rejected(self):
        with TemporaryDirectory() as temp:
            s=Path(temp)/'source';d=Path(temp)/'expanded';self.fixture(s)
            (s/'training/original/supp_x_1.pkl').unlink()
            with self.assertRaises(AssertionError):prepare(s,d)
