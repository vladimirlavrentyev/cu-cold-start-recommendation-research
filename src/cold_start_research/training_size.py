"""Append short-history TRAIN users without rebuilding existing episodes."""
from pathlib import Path
import hashlib
import json
import pickle
import random
import shutil
import torch

PARTS=('supp_x','supp_y','query_x','query_y')

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def folder_sha(path):
    h=hashlib.sha256()
    for p in sorted(Path(path).iterdir()):
        if p.is_file():h.update(p.name.encode());h.update(p.read_bytes())
    return h.hexdigest()
def load(p):
    with Path(p).open('rb') as f:return pickle.load(f)
def users(folder):
    result=[]
    for i in range(len(list(folder.glob('supp_x_*.pkl')))):
        x=load(folder/f'supp_x_{i}.pkl');q=load(folder/f'query_x_{i}.pkl')
        uid=int(x[0,1]);assert (x[:,1]==uid).all() and (q[:,1]==uid).all()
        result.append(uid)
    assert len(set(result))==len(result)
    return result

def source_contract(source):
    audit=read(source/'episode_audit.json');old=audit['episode_dir']
    files=['episode_audit.json','content_features.json','user_list.json','item_list.json',
           'interaction_dict_x.json','interaction_dict_y.json','manifest.json',
           'training_dict_x_0.700000.pkl','training_dict_y_0.700000.pkl']
    return {'files':{p:sha(source/p) for p in files},
            'episodes':{s:folder_sha(source/s/old) for s in ('training','validation','testing')}}

def prepare(source,destination):
    source,destination=Path(source),Path(destination)
    assert source.resolve()!=destination.resolve()
    contract=source_contract(source)
    if destination.exists():
        result=verify(source,destination);print('Используется готовая расширенная выборка',flush=True);return result
    audit=read(source/'episode_audit.json');old=audit['episode_dir']
    old_train=source/'training'/old
    tx=load(source/'training_dict_x_0.700000.pkl');ty=load(source/'training_dict_y_0.700000.pkl')
    # This pickle stores all users in the ORIGINAL train partition, before filtering.
    allx=read(source/'interaction_dict_x.json');ally=read(source/'interaction_dict_y.json')
    for uid in tx:
        assert tx[uid]==allx[uid] and ty[uid]==ally[uid]
    original=users(old_train)
    eligible={int(u) for u,v in tx.items() if 40<=len(v)<=200}
    assert set(original)==eligible,'Source train cache does not match complete 40-200 train histories'
    heldout=set()
    for split,prefix,ratio in [('validation','valid',.1),('testing','test',.2)]:
        heldout.update(users(source/split/old))
        path=source/f'{prefix}_dict_x_{ratio:.6f}.pkl'
        if path.exists():heldout.update(int(u) for u in load(path))
    assert not heldout.intersection(map(int,tx)),'Train/heldout partition overlap'
    additions=[int(u) for u,v in tx.items() if 30<=len(v)<40]
    assert additions,'No additional train users with histories 30-39'
    stage=destination.with_name(destination.name+'.building')
    if stage.exists():shutil.rmtree(stage)
    stage.mkdir(parents=True)
    new='frozen_train30_eval40_seed2020_support20'
    for name in ('content_features.json','manifest.json','user_list.json','item_list.json',
                 'interaction_dict_x.json','interaction_dict_y.json'):
        shutil.copyfile(source/name,stage/name)
    for split in ('training','validation','testing'):
        shutil.copytree(source/split/old,stage/split/new)
    added_records=[]
    for i,uid in enumerate(additions,start=len(original)):
        x,y=tx[str(uid)],ty[str(uid)];assert len(x)==len(y) and len(set(x))==len(x)
        indices=list(range(len(x)));random.Random(2020*100000+uid).shuffle(indices)
        parts=[torch.tensor([[x[j],uid] for j in indices[:20]],dtype=torch.long),
               torch.tensor([y[j] for j in indices[:20]],dtype=torch.float32),
               torch.tensor([[x[j],uid] for j in indices[20:]],dtype=torch.long),
               torch.tensor([y[j] for j in indices[20:]],dtype=torch.float32)]
        assert len(parts[0])==20 and 10<=len(parts[2])<=19
        for name,value in zip(PARTS,parts):
            with (stage/'training'/new/f'{name}_{i}.pkl').open('wb') as f:pickle.dump(value,f)
        added_records.append({'episode':i,'internal_user_id':uid,'history':len(x),'query':len(parts[2])})
    # Fingerprint copied files individually: the original users keep exact support/query bytes.
    for file in old_train.iterdir():
        if file.is_file():assert sha(file)==sha(stage/'training'/new/file.name)
    for split in ('validation','testing'):
        assert folder_sha(source/split/old)==folder_sha(stage/split/new)
    audit={**audit,'episode_dir':new,'splits':{k:dict(v) for k,v in audit['splits'].items()}}
    train=audit['splits']['training'];train.update(episodes=len(original)+len(additions),users=len(original)+len(additions),query_min=10)
    train.pop('semantic_sha256',None) # old train fingerprint no longer applies
    for split in ('validation','testing'):
        audit['splits'][split].pop('items_absent_from_training_episodes',None)
    audit['coverage_note']='Source missing-item counts removed: expanded training has different item coverage.'
    audit.update(training_history_range=[30,200],heldout_history_range=[40,200],
                 training_expansion_only=True,source_episode_dir=old)
    (stage/'episode_audit.json').write_text(json.dumps(audit,indent=2))
    lock={'source_contract':contract,'source_train_users':len(original),'added_users':added_records,
          'new_train_users':len(original)+len(additions),'unchanged_heldout':True,
          'output_episodes':{s:folder_sha(stage/s/new) for s in ('training','validation','testing')}}
    (stage/'training_expansion.json').write_text(json.dumps(lock,indent=2))
    stage.rename(destination)
    return verify(source,destination)

def verify(source,destination):
    source,destination=Path(source),Path(destination)
    lock=read(destination/'training_expansion.json')
    assert source_contract(source)==lock['source_contract'],'Source changed'
    old=read(source/'episode_audit.json')['episode_dir'];new=read(destination/'episode_audit.json')['episode_dir']
    for split in ('training','validation','testing'):
        assert folder_sha(destination/split/new)==lock['output_episodes'][split],'Expanded episodes changed'
    for split in ('validation','testing'):
        assert folder_sha(source/split/old)==folder_sha(destination/split/new),'Heldout episodes changed'
    for name in ('content_features.json','user_list.json','item_list.json'):
        assert sha(source/name)==sha(destination/name)
    original=users(source/'training'/old);expanded=users(destination/'training'/new)
    assert expanded[:len(original)]==original
    for f in (source/'training'/old).iterdir():
        if f.is_file():assert sha(f)==sha(destination/'training'/new/f.name)
    assert len(expanded)==lock['new_train_users']
    assert not set(expanded)&(set(users(source/'validation'/old))|set(users(source/'testing'/old)))
    return lock
