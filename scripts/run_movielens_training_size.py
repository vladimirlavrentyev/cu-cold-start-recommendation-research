#!/usr/bin/env python3
"""Train-size diagnostic: append train30-39; freeze the complete original heldout."""
from pathlib import Path
import argparse,json,sys,subprocess,math,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'scripts')]
from cold_start_research.training_size import prepare,verify,read,sha
from run_group_transfer import freeze_baseline,write_once
from cold_start_research.config import ExperimentConfig
from cold_start_research.experiment import build_training_command,collect_runtime_info

NAME='tanp_movielens_train30_fixed_eval40_seed2020'

def train(a):
    lock=verify(a.source_data,a.expanded_data)
    spec=read(ROOT/'configs/transfer_baseline_v1.json')
    opt,baseline=freeze_baseline(a.baseline_root,a.output_root,spec,a.source_data)
    template=read(ROOT/'configs/tanp_gating_film_movielens_final.json')
    keys=set(template['parameters'])|{'content_include_year','defer_test','extra_selection_metrics'}
    params={k:opt[k] for k in sorted(keys)}
    params.update(query_size=10,content_features_path=str(a.expanded_data/'content_features.json'),defer_test=True)
    cfg={**template,'run_name':NAME,'data_dir':str(a.expanded_data),'device':a.device,
         'output_dir':str(a.output_root/'artifacts/runs'),'results_dir':str(a.output_root/'results'),
         'figures_dir':str(a.output_root/'figures'),'parameters':params}
    run=a.output_root/'artifacts/runs'/NAME;config=a.output_root/'configs'/(NAME+'.json')
    write_once(config,cfg)
    code=['scripts/run_movielens_training_size.py','scripts/train_tanp_transfer.py',
          'src/cold_start_research/training_size.py','src/cold_start_research/transfer.py',
          'src/cold_start_research/packed_tanp.py','src/cold_start_research/clustering.py']
    budget={'epochs':params['num_epoch'],'old_steps_per_epoch':lock['source_train_users']//params['batch_size'],
            'new_steps_per_epoch':lock['new_train_users']//params['batch_size'],
            'drop_last':True,'interpretation':'Same epochs, more optimization steps. One model seed; diagnostic, not proof of a data-only causal effect.'}
    write_once(a.output_root/'protocol.json',{'source':lock,'budget':budget,'code':{p:sha(ROOT/p) for p in code}})
    print('Training budget:',budget,flush=True)
    command=build_training_command(ExperimentConfig.from_json(config,ROOT),ROOT,resume=True)
    command[1]=str(ROOT/'scripts/train_tanp_transfer.py');command+=['--transfer-mode','group']
    if not a.dry_run:
        import torch
        complete=all((run/(NAME+s)).is_file() for s in ('.best.pt','.final.pt','.pt','.checkpoint.pt','.selection.json'))
        if complete:
            cp=torch.load(run/(NAME+'.checkpoint.pt'),map_location='cpu',weights_only=False)
            assert cp['epoch']==params['num_epoch']-1
            print('Используется готовая модель:',run,flush=True)
        else:
            if run.exists() and not (run/(NAME+'.checkpoint.pt')).exists():
                backup=run.with_name(run.name+'.uncheckpointed')
                if backup.exists():raise RuntimeError('Inspect previous preserved attempt: '+str(backup))
                run.rename(backup);print('Сохранена незавершённая попытка:',backup,flush=True)
            run.mkdir(parents=True,exist_ok=True)
            (run/'runtime.json').write_text(json.dumps(collect_runtime_info(),indent=2))
            subprocess.run(command,cwd=ROOT,check=True)
        assert read(run/'initialisation.json')['parameter_sha256']==read(a.output_root/'baseline/reconstructed_initialisation.json')['parameter_sha256'],'Initialization differs from reconstructed baseline seed 2020'
        saved=read(run/(NAME+'.config'))
        assert all(saved[k]==v for k,v in params.items())
        assert read(run/(NAME+'.selection.json'))['selection_metric']=='ndcg10'
        models=[{**baseline,'label':'train40'}, {'label':'train30','mode':'group','seed':2020,'run_name':NAME,
            'config':str(run/(NAME+'.config')),'checkpoint':str(run/(NAME+'.best.pt')),
            'selection':str(run/(NAME+'.selection.json'))}]
        write_once(a.output_root/'models.json',{'models':models})
    else:print(command,flush=True)


def evaluate(a):
    import csv,gzip,tempfile
    import numpy as np
    import torch
    from evaluate_checkpoint import load_episode_dataset
    from evaluate_group_transfer import load_model,metric_row
    from cold_start_research.transfer import predict_variants
    verify(a.source_data,a.expanded_data)
    models=read(a.output_root/'models.json')['models']
    out=a.output_root/'results';out.mkdir(parents=True,exist_ok=True)
    target=out/'paired_test.csv.gz';pred=out/'predictions.jsonl.gz';marker=out/'test.complete.json'
    code=['scripts/run_movielens_training_size.py','scripts/evaluate_group_transfer.py',
          'scripts/evaluate_movielens_final.py','src/cold_start_research/transfer.py',
          'src/cold_start_research/packed_tanp.py','third_party/TaNP/TaNP.py',
          'third_party/TaNP/embeddings_TaNP.py','third_party/TaNP/utils/scorer.py']
    contract={'repeats':a.repeats,'weights':{m['label']:sha(m['checkpoint']) for m in models},
              'configs':{m['label']:sha(m['config']) for m in models},
              'heldout':read(a.expanded_data/'training_expansion.json')['source_contract']['episodes'],
              'code':{p:sha(ROOT/p) for p in code}}
    if marker.exists():
        old=read(marker);assert old['contract']==contract
        assert old['metrics']==sha(target) and old['predictions']==sha(pred)
        print('Используется сохранённая парная оценка',flush=True);return
    data=load_episode_dataset(a.source_data,'testing',read(a.source_data/'episode_audit.json')['episode_dir'])
    content=read(a.source_data/'content_features.json')
    trainers=[load_model(m,a.source_data,a.device) for m in models]
    for model in trainers:model.transfer_mode='group'
    fields=['arm','repeat','user_id','query_size','mse']+[f'{p}{k}' for k in (5,7,10) for p in ('precision','ndcg','map','standard_precision','standard_ap')]
    with tempfile.TemporaryDirectory() as temp:
        t=Path(temp)/target.name;p=Path(temp)/pred.name
        with gzip.open(t,'wt',newline='') as f,gzip.open(p,'wt') as g,torch.no_grad():
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for repeat in range(a.repeats):
                rng=torch.Generator().manual_seed(10000+repeat)
                for start in range(0,len(data),32):
                    sx,sy,qx,qy=zip(*data[start:start+32]);noise=torch.randn(len(sx),trainers[0].np.z_dim,generator=rng).to(a.device)
                    scores={m['label']:predict_variants(model,sx,sy,qx,(1.,),noise)[0][1.].cpu().split([len(x) for x in qx]) for m,model in zip(models,trainers)}
                    for i,labels in enumerate(qy):
                        uid=content['source_user_ids'][int(sx[i][0,1])]
                        for arm,values in scores.items():
                            writer.writerow({'arm':arm,'repeat':repeat,'user_id':uid,'query_size':len(labels),**metric_row(labels.numpy(),values[i].tolist())})
                        g.write(json.dumps({'repeat':repeat,'user_id':uid,'ratings':labels.tolist(),
                           'movie_ids':[content['source_item_ids'][int(x)] for x in qx[i][:,0]],
                           'scores':{arm:v[i].tolist() for arm,v in scores.items()}})+'\n')
                print(f'Парная test-оценка {repeat+1}/{a.repeats}: {len(data)} пользователей',flush=True)
        for src,dst in [(t,target),(p,pred)]:
            upload=dst.with_name(dst.name+'.uploading');shutil.copyfile(src,upload);assert sha(src)==sha(upload);upload.replace(dst)
    write_once(marker,{'contract':contract,'metrics':sha(target),'predictions':sha(pred)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('prepare','train','evaluate'),required=True)
    for key in ('source-data','expanded-data','output-root','baseline-root'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--repeats',type=int,default=10);a=p.parse_args();assert a.repeats>0
    if a.stage=='prepare':
        r=prepare(a.source_data,a.expanded_data)
        print(json.dumps({k:r[k] for k in ('source_train_users','new_train_users','unchanged_heldout')},indent=2),flush=True)
        print('Добавлено пользователей:',len(r['added_users']),flush=True)
    elif a.stage=='train':train(a)
    else:evaluate(a)
if __name__=='__main__':main()
