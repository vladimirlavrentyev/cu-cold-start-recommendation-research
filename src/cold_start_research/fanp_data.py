"""Freeze the same user episodes used by the project's TaNP baseline."""
from pathlib import Path
import hashlib,json,pickle,random,shutil,sys,zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
PARTS=('supp_x','supp_y','query_x','query_y')
LASTFM_ARCHIVE_SHA='fb8c36484f96bfd926c4a3d8a3ae1bc04c8be57a8971cf9d6bce90ebe5ca9c3c'
LASTFM_HASHES={'training':'e6f0be028a2c279e8971599390e8cceeed4e9b27430c1e4e6da20de743e5d0dc',
 'validation':'a8f2491d497117b97e7c74aeba4be0953deb9d22ea37bc8197a16eebfa34b8fa',
 'testing':'f1f6eb098d72201cb6ad8ab6a11df4670691ddfed2a04c82bfc5886738743b66'}

def read(path):return json.loads(Path(path).read_text())
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def write_once(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if read(path)!=data:raise ValueError('Frozen protocol changed: '+str(path))
 else:
  tmp=path.with_name(path.name+'.writing')
  tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)
def safe_extract(archive,destination):
 destination=Path(destination)
 with zipfile.ZipFile(archive) as z:
  for member in z.infolist():
   if (destination/member.filename).resolve()!=destination.resolve() and destination.resolve() not in (destination/member.filename).resolve().parents:raise ValueError('Unsafe archive path')
  z.extractall(destination)
def load_episodes(data,split,episode_dir):
 folder=Path(data)/split/episode_dir
 if not (folder/'.complete').is_file():raise ValueError('Incomplete episodes: '+str(folder))
 n=len(list(folder.glob('supp_x_*.pkl')));result=[]
 for i in range(n):
  parts=[]
  for name in PARTS:
   with (folder/f'{name}_{i}.pkl').open('rb') as f:parts.append(pickle.load(f))
  result.append(tuple(parts))
 if not n:raise ValueError('No tasks in '+str(folder))
 return result

def audit(data,dataset,expected=None,record_contract=True):
 data=Path(data);old=read(data/'episode_audit.json');episode_dir=old['episode_dir']
 content_path=data/'content_features.json'
 basefiles=['user_list.json','item_list.json','interaction_dict_x.json','interaction_dict_y.json']
 nus=len(read(data/'user_list.json'));nis=len(read(data/'item_list.json'))
 seen={};splits={}
 for split in ('training','validation','testing'):
  h=hashlib.sha256();users=set();queries=[]
  rows=load_episodes(data,split,episode_dir)
  for sx,sy,qx,qy in rows:
   assert sx.ndim==qx.ndim==2 and sx.shape[1]==qx.shape[1]==2
   assert sx.dtype==qx.dtype==torch.long,'IDs must be integer tensors'
   assert len(sx)==len(sy)==20 and len(qx)==len(qy)>=(10 if dataset=='lastfm' else 20)
   assert len(sx)+len(qx)<=200,'History exceeds the declared 200-interaction maximum'
   uid=int(sx[0,1]);assert uid not in users and (sx[:,1]==uid).all() and (qx[:,1]==uid).all()
   assert 0<=uid<nus
   items=torch.cat((sx[:,0],qx[:,0]));assert int(items.min())>=0 and int(items.max())<nis
   assert len(items.unique())==len(items),'Repeated item / support-query overlap'
   labels=torch.cat((sy,qy));assert torch.isfinite(labels).all()
   if dataset=='lastfm':assert ((labels==0)|(labels==1)).all()
   else:assert ((labels>=1)&(labels<=5)&(labels==labels.round())).all()
   for t in (sx,sy,qx,qy):h.update(json.dumps(t.tolist(),separators=(',',':')).encode())
   users.add(uid);queries.append(len(qx))
  seen[split]=users;splits[split]={'tasks':len(rows),'semantic_sha256':h.hexdigest(),'query_min':min(queries),'query_max':max(queries)}
 for a,b in [('training','validation'),('training','testing'),('validation','testing')]:assert seen[a].isdisjoint(seen[b])
 if expected is not None:
  assert [splits[s]['tasks'] for s in splits]==expected
 if dataset=='lastfm':assert {s:x['semantic_sha256'] for s,x in splits.items()}==LASTFM_HASHES,'LastFM differs from prior TaNP tasks'
 contract={'dataset':dataset,'episode_dir':episode_dir,'splits':splits,'num_users':nus,'num_items':nis,
           'files':{p:sha(data/p) for p in basefiles},'features_sha256':sha(content_path) if content_path.exists() else None,
           'split_seed':2020,'support':20,'history_range':[30,200] if dataset=='lastfm' else [40,200],
           'negative_support':'present in author archive' if dataset=='lastfm' else 'not applicable',
           'scope':'Matched project TaNP episodes, not exact FANP table reproduction.'}
 if record_contract:write_once(data/'fanp_data.json',contract)
 return contract

def prepare_movie(source,destination):
 source,destination=Path(source),Path(destination)
 if not destination.exists():
  old=read(source/'episode_audit.json')['episode_dir'];destination.mkdir(parents=True)
  for p in ('user_list.json','item_list.json','interaction_dict_x.json','interaction_dict_y.json','content_features.json','episode_audit.json','manifest.json'):
   shutil.copyfile(source/p,destination/p)
  for s in ('training','validation','testing'):shutil.copytree(source/s/old,destination/s/old)
 result=audit(destination,'movielens',[2190,313,656])
 # Check copied tensors semantically against source, independent of pickle versions.
 source_result=audit(source,'movielens',[2190,313,656],record_contract=False)
 assert result==source_result
 return result

def prepare_lastfm(archive,destination):
 archive,destination=Path(archive),Path(destination)
 assert sha(archive)==LASTFM_ARCHIVE_SHA,'Unexpected author archive'
 if not (destination/'episode_audit.json').exists():
  if destination.exists():shutil.rmtree(destination)
  destination.mkdir(parents=True)
  with zipfile.ZipFile(archive) as z:
   for name in ('interaction_dict_x.json','interaction_dict_y.json','user_list.json','item_list.json'):
    matches=[p for p in z.namelist() if p.endswith('/lastfm_20/'+name)]
    assert len(matches)==1
    (destination/name).write_bytes(z.read(matches[0]))
  sys.path.insert(0,str(ROOT/'third_party/TaNP'))
  from utils.loader import Preprocess
  random.seed(2020);np.random.seed(2020);torch.manual_seed(2020)
  opt=dict(seed=2020,batch_size=32,episode_format='ids',data_dir=str(destination),train_ratio=.7,valid_ratio=.1,
           support_size=20,query_size=10,max_len=200)
  prep=Preprocess(opt)
  (destination/'episode_audit.json').write_text(json.dumps({'episode_dir':prep.episode_dir}))
 return audit(destination,'lastfm',[248,35,66])
