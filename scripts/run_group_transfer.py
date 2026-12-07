#!/usr/bin/env python3
"""Freeze an accepted Group baseline and train paired controls on frozen episodes."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cold_start_research.config import ExperimentConfig
from cold_start_research.experiment import build_training_command,collect_runtime_info


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def write_once(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read(path)!=value:raise ValueError(f'Frozen artifact changed: {path}')
    else:path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def baseline_backend_path(source_root,name):
    # run_tanp_cluster_fixed writes next to output_dir.parent / 'configs':
    # output_dir=<root>/artifacts/runs therefore means <root>/artifacts/configs.
    # Also accept historical exports that copied configs directly under root.
    candidates=[Path(source_root)/'artifacts/configs'/(name+'.backend.json'),
                Path(source_root)/'configs'/(name+'.backend.json')]
    for path in candidates:
        if path.is_file():return path
    searched='\n'.join(str(path) for path in candidates)
    raise FileNotFoundError('Не найден исходный backend-файл baseline. Проверены пути:\n'+searched)


def freeze_baseline(source_root,output,spec,data):
    name=spec['source_run_name'];run=source_root/'artifacts/runs'/name
    summary_path=source_root/'results'/(name+'_summary.json')
    summary=read(summary_path);opt=read(run/(name+'.config'));selection=read(run/(name+'.selection.json'))
    assert selection['best_epoch']==spec['selected_epoch']
    assert abs(selection['best_value']-spec['validation_ndcg10'])<1e-8
    assert sha(run/(name+'.best.pt'))==summary['contract']['checkpoint_sha256']
    assert sha(run/(name+'.config'))==summary['contract']['config_sha256']
    assert sha(data/'episode_audit.json')==summary['contract']['audit_sha256']
    assert sha(data/'content_features.json')==summary['contract']['features_sha256']
    for key,value in spec['reported_test_pct'].items():
        assert abs(100*summary['paper_compatible']['mean'][key]-value)<.0006,(key,'Unexpected baseline result')
    assert opt['content_include_year']==0 and opt['second_embedding_dim']==32
    assert opt['support_size']==20 and opt['training_split']=='episode' and opt['dropout_rate']==0
    assert opt['seed']==2020 and opt['num_epoch']==spec.get('epochs',150)
    assert opt['evaluation_split']=='validation' and opt['selection_metric']=='ndcg10'
    backend_path=baseline_backend_path(source_root,name)
    print('Baseline backend:',backend_path,flush=True)
    backend=read(backend_path)
    assert backend['backend']=='cluster_fixed_packed'
    # Check exactly the numerical implementation that produced the accepted model.
    for filename,digest in backend['code_sha256'].items():
        assert sha(ROOT/filename)==digest, f'Baseline implementation changed: {filename}'
    frozen=output/'baseline';frozen.mkdir(parents=True,exist_ok=True)
    # Original initialization was not saved. Reconstruct under current PyTorch,
    # label it explicitly, and verify the Personal pair uses this same state.
    sys.path[:0]=[str(ROOT),str(ROOT/'third_party/TaNP')]
    from evaluate_checkpoint import seed_everything
    from TaNP import Trainer
    from cold_start_research.transfer import parameter_digest
    seed_everything(2020)
    init_opt={**opt,'use_cuda':False,'content_features_path':str(data/'content_features.json'),
              'uf_dim':len(read(data/'user_list.json')),'if_dim':len(read(data/'item_list.json'))}
    initial_model=Trainer(init_opt)
    write_once(frozen/'reconstructed_initialisation.json',{'parameter_sha256':parameter_digest(initial_model),
        'model_seed':2020,'status':'reconstructed; original initial weights were not saved'})
    del initial_model
    files={'group2020.best.pt':run/(name+'.best.pt'),'group2020.config':run/(name+'.config'),
           'group2020.selection.json':run/(name+'.selection.json'),'group2020.summary.json':summary_path,
           'group2020.backend.json':backend_path,
           'group2020.validation.log':run/(name+'.validation.log')}
    hashes={}
    for dest,source in files.items():
        digest=sha(source);hashes[dest]=digest
        if (frozen/dest).exists():assert sha(frozen/dest)==digest
        else:shutil.copyfile(source,frozen/dest)
    logged={int(line.split()[0]) for line in (run/(name+'.validation.log')).read_text().splitlines() if line.strip() and not line.startswith('#')}
    write_once(frozen/'lock.json',{'missing_log_epochs':sorted(set(range(opt['num_epoch']))-logged),'baseline_id':spec['baseline_id'],'files':hashes,
                                  'data_audit_sha256':sha(data/'episode_audit.json'),
                                  'features_sha256':sha(data/'content_features.json')})
    return opt,{'seed':2020,'mode':'group','run_name':name,'checkpoint':str(frozen/'group2020.best.pt'),
                'config':str(frozen/'group2020.config'),'selection':str(frozen/'group2020.selection.json'),
                'reused_baseline':True}


def train_controls(source_root,output,data,spec,device='cuda',dry_run=False):
    opt,group2020=freeze_baseline(source_root,output,spec,data)
    template=read(ROOT/'configs/tanp_gating_film_movielens_final.json')
    fields=set(template['parameters'])|{'content_include_year','defer_test','extra_selection_metrics'}
    parameters={key:opt[key] for key in sorted(fields)}
    parameters.update(content_features_path=str(data/'content_features.json'),defer_test=True)
    files=['src/cold_start_research/transfer.py','src/cold_start_research/packed_tanp.py',
           'src/cold_start_research/clustering.py','scripts/train_tanp_transfer.py',
           'third_party/TaNP/TaNP.py','third_party/TaNP/embeddings_TaNP.py',
           'third_party/TaNP/train_TaNP.py','third_party/TaNP/TaNP_training.py',
           'third_party/TaNP/eval.py','third_party/TaNP/utils/scorer.py','scripts/run_group_transfer.py']
    write_once(output/'experiment_lock.json',{'spec':spec,'code_sha256':{p:sha(ROOT/p) for p in files},
                'data_audit_sha256':sha(data/'episode_audit.json'),'features_sha256':sha(data/'content_features.json')})
    models=[group2020]
    for seed in spec['training_seeds']:
        for mode in ('group','personal'):
            if seed==2020 and mode=='group':continue
            name=f'transfer_v1_{mode}_seed{seed}'
            p={**parameters,'seed':seed,'lambda':0. if mode=='personal' else opt['lambda']}
            config={**template,'run_name':name,'data_dir':str(data),'device':device,
                    'output_dir':str(output/'artifacts/runs'),'results_dir':str(output/'results'),
                    'figures_dir':str(output/'figures'),'parameters':p}
            config_path=output/'configs'/(name+'.json');write_once(config_path,config)
            run=output/'artifacts/runs'/name
            metadata={'seed':seed,'mode':mode,'run_name':name,'checkpoint':str(run/(name+'.best.pt')),
                      'config':str(run/(name+'.config')),'selection':str(run/(name+'.selection.json')),
                      'reused_baseline':False}
            command=build_training_command(ExperimentConfig.from_json(config_path,ROOT),ROOT,resume=True)
            command[1]=str(ROOT/'scripts/train_tanp_transfer.py')
            command+=['--transfer-mode',mode]
            print('\n===',name,'===',flush=True)
            if dry_run:print(command,flush=True);continue
            runtime_path=output/'runtime_history.jsonl'
            with runtime_path.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'run_name':name,'at_utc':datetime.now(timezone.utc).isoformat(),
                    'runtime':collect_runtime_info(),'command':command})+'\n')
            complete=all((run/(name+suffix)).is_file() for suffix in ('.pt','.best.pt','.final.pt','.selection.json','.checkpoint.pt'))
            if not complete:
                if run.exists() and not (run/(name+'.checkpoint.pt')).is_file():
                    # Preserve every byte of a failed attempt before explicitly starting anew.
                    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                    backup=run.with_name(run.name+'.before_restart_'+stamp);run.rename(backup)
                    print('No resumable optimizer checkpoint; preserved attempt:',backup,flush=True)
                run.mkdir(parents=True,exist_ok=True)
                write_once(run/'transfer_protocol.json',{'mode':mode,'seed':seed,'command':command,
                            'episode_source':str(data/'episode_audit.json')})
                subprocess.run(command,cwd=ROOT,check=True)
            else:print('Используется готовая модель:',run,flush=True)
            import torch
            cp=torch.load(run/(name+'.checkpoint.pt'),map_location='cpu',weights_only=False)
            assert int(cp['epoch'])==p['num_epoch']-1;del cp
            saved=read(run/(name+'.config'))
            assert all(saved[k]==v for k,v in p.items())
            assert read(run/(name+'.selection.json'))['selection_metric']=='ndcg10'
            models.append(metadata)
            write_once(output/'models'/f'{mode}_{seed}.json',metadata)
    if not dry_run:
        for seed in spec['training_seeds']:
            group_init=read(output/'baseline/reconstructed_initialisation.json') if seed==2020 else read(output/'artifacts/runs'/f'transfer_v1_group_seed{seed}'/'initialisation.json')
            personal_init=read(output/'artifacts/runs'/f'transfer_v1_personal_seed{seed}'/'initialisation.json')
            assert group_init['parameter_sha256']==personal_init['parameter_sha256'],'Paired initializations differ'
        write_once(output/'models.json',{'models':sorted(models,key=lambda m:(m['seed'],m['mode']))})
    print('Готово. Group baseline 2020 используется без переобучения.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    train_controls(a.source_root,a.output_root,a.data_dir,read(a.spec),a.device,a.dry_run)
if __name__=='__main__':main()
