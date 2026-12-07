#!/usr/bin/env python3
"""Paired per-user transfer evaluation with common support subsets and latent noise."""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/TaNP'),str(ROOT/'scripts')]
import numpy as np
import torch
from TaNP import Trainer
from evaluate_checkpoint import load_episode_dataset,load_state_dict,seed_everything
from cold_start_research.transfer import predict_variants
from utils.scorer import precision,nDCG,AP
from evaluate_movielens_final import binary_metrics
from run_group_transfer import read,sha,write_once

METRICS=[f'{prefix}{k}' for k in (5,7,10) for prefix in ('precision','ndcg','map','standard_precision','standard_ap')]
FIELDS=['seed','support_size','repeat','user_id','arm',*METRICS,'mse','query_size',
        'entropy','max_weight','min_distance','group_to_personal_norm']
ARMS={0.:'group_off',.5:'group_half',1.:'group_full'}


def nested_indices(user_id,repeat,maximum=20):
    # Independent of model seed/backend; same permutation shared across arms.
    rng=np.random.default_rng(np.random.SeedSequence([2020,int(user_id),int(repeat)]))
    return rng.permutation(maximum)


def load_model(record,data,device):
    opt=read(record['config']);opt.update(use_cuda=device=='cuda',device=device,
        content_features_path=str(data/'content_features.json'),
        uf_dim=len(read(data/'user_list.json')),if_dim=len(read(data/'item_list.json')))
    trainer=Trainer(opt).to(device)
    trainer.load_state_dict(load_state_dict(Path(record['checkpoint']),torch.device(device)))
    trainer.transfer_mode=record['mode'];trainer.eval()
    return trainer


def metric_row(labels,scores):
    ranking=np.argsort(-np.asarray(scores)).tolist()
    values={}
    for k in (5,7,10):
        values.update({f'precision{k}':precision(ranking,labels,k),f'ndcg{k}':nDCG(ranking,labels,k),f'map{k}':AP(ranking,labels,k)})
        p,ap=binary_metrics(ranking,labels,k)
        values.update({f'standard_precision{k}':p,f'standard_ap{k}':ap})
    values['mse']=float(np.mean((np.asarray(scores)-labels)**2))
    return values


def evaluate_seed(models,data,output,spec,seed,device='cuda'):
    group=next(m for m in models if m['seed']==seed and m['mode']=='group')
    personal=next(m for m in models if m['seed']==seed and m['mode']=='personal')
    target=output/'results'/f'transfer_seed{seed}.csv.gz'
    predictions=output/'results'/f'predictions_support20_seed{seed}.jsonl.gz'
    marker=output/'results'/f'transfer_seed{seed}.complete.json'
    code=['scripts/evaluate_group_transfer.py','src/cold_start_research/transfer.py',
          'src/cold_start_research/packed_tanp.py','scripts/evaluate_movielens_final.py',
          'third_party/TaNP/TaNP.py','third_party/TaNP/embeddings_TaNP.py','third_party/TaNP/utils/scorer.py']
    contract={'spec':spec,'group_checkpoint':sha(group['checkpoint']),'personal_checkpoint':sha(personal['checkpoint']),
              'group_config':sha(group['config']),'personal_config':sha(personal['config']),
              'audit':sha(data/'episode_audit.json'),'features':sha(data/'content_features.json'),
              'code':{p:sha(ROOT/p) for p in code},'noise':'CPU generator; same epsilon in paired arms; distinct means for separately trained models',
              'supports':'Per-user nested permutations of saved support; repeat varies subset, query remains fixed'}
    if marker.exists():
        assert read(marker)['contract']==contract,'Evaluation protocol changed'
        assert sha(target)==read(marker)['metrics_sha256'] and sha(predictions)==read(marker)['predictions_sha256']
        print('Используется готовая оценка seed',seed,flush=True);return
    dataset=load_episode_dataset(data,'testing',read(data/'episode_audit.json')['episode_dir'])
    content=read(data/'content_features.json')
    user_ids=[content['source_user_ids'][int(sx[0,1])] for sx,sy,qx,qy in dataset]
    assert len(set(user_ids))==len(dataset)
    group_model=load_model(group,data,device);personal_model=load_model(personal,data,device)
    output.joinpath('results').mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='tanp-transfer-') as temp:
        metrics_local=Path(temp)/target.name;predictions_local=Path(temp)/predictions.name
        with gzip.open(metrics_local,'wt',encoding='utf-8',newline='') as stream,gzip.open(predictions_local,'wt',encoding='utf-8') as pred_file,torch.no_grad():
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
            for support in spec['support_sizes']:
                for repeat in range(spec['inference_repeats']):
                    # Identical epsilon across support sizes as well, to reduce MC noise in curves.
                    generator=torch.Generator(device='cpu').manual_seed(10000+repeat)
                    for start in range(0,len(dataset),32):
                        records=dataset[start:start+32];ids=user_ids[start:start+32]
                        sx,sy,qx,qy=[],[],[],[]
                        for uid,(x,y,a,b) in zip(ids,records):
                            assert len(x)==20
                            take=np.arange(20) if support==20 else nested_indices(uid,repeat)[:support]
                            sx.append(x[take]);sy.append(y[take]);qx.append(a);qy.append(b)
                        noise=torch.randn(len(records),group_model.np.z_dim,generator=generator).to(device)
                        group_predictions,diag=predict_variants(group_model,sx,sy,qx,tuple(spec['alphas_on_frozen_group']),noise)
                        personal_predictions,_=predict_variants(personal_model,sx,sy,qx,(0.,),noise)
                        weights=diag.pop('assignments').cpu().tolist()
                        diag={key:value.cpu().tolist() for key,value in diag.items()}
                        arms={ARMS[alpha]:pred.cpu().split([len(x) for x in qx]) for alpha,pred in group_predictions.items()}
                        arms['personal']=personal_predictions[0.].cpu().split([len(x) for x in qx])
                        for i,(uid,labels) in enumerate(zip(ids,qy)):
                            labels=labels.numpy()
                            for arm,values in arms.items():
                                scores=values[i].tolist()
                                writer.writerow({'seed':seed,'support_size':support,'repeat':repeat,'user_id':uid,'arm':arm,
                                    **metric_row(labels,scores),'query_size':len(labels),**{key:values[i] for key,values in diag.items()}})
                            if support==20:
                                pred_file.write(json.dumps({'seed':seed,'repeat':repeat,'user_id':uid,
                                    'movie_ids':[content['source_item_ids'][int(mid)] for mid in qx[i][:,0]],
                                    'ratings':labels.tolist(),'cluster_weights':weights[i],'scores':{arm:values[i].tolist() for arm,values in arms.items()}})+'\n')
                    print(f'seed {seed}, support {support}, repeat {repeat+1}/{spec["inference_repeats"]}',flush=True)
        # Upload completed files only. Completion marker is written last.
        for local,remote in ((metrics_local,target),(predictions_local,predictions)):
            temporary=remote.with_name(remote.name+'.uploading')
            shutil.copyfile(local,temporary)
            assert sha(local)==sha(temporary);temporary.replace(remote)
    write_once(marker,{'contract':contract,'metrics_sha256':sha(target),'predictions_sha256':sha(predictions)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True);p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    a=p.parse_args();spec=read(a.spec);models=read(a.output_root/'models.json')['models']
    for seed in spec['training_seeds']:evaluate_seed(models,a.data_dir,a.output_root,spec,seed,a.device)
    print('Все индивидуальные оценки и предсказания сохранены.',flush=True)
if __name__=='__main__':main()
