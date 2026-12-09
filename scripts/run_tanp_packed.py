#!/usr/bin/env python3
"""Run an opt-in packed variant with a new name and unchanged baseline files."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cold_start_research import experiment


def write_once(path,value):
    if path.is_file():
        if json.loads(path.read_text())!=value: raise ValueError(f'Frozen configuration changed: {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args,remaining=parser.parse_known_args()
    source=args.config.resolve()
    raw=json.loads(source.read_text())
    if not raw['run_name'].endswith('_packed'): raw['run_name']+='_packed'
    for field in ('data_dir','output_dir','results_dir','figures_dir'):
        raw[field]=str((ROOT/raw[field]).resolve())
    if raw['parameters'].get('content_features_path'):
        raw['parameters']['content_features_path']=str((ROOT/raw['parameters']['content_features_path']).resolve())
    if raw['parameters'].get('training_split')!='episode' or raw['parameters'].get('dropout_rate',0)!=0:
        parser.error('Packed mode requires training_split=episode and dropout_rate=0')
    target=Path(raw['output_dir']).parent/'configs'/(raw['run_name']+'.json')
    write_once(target,raw)
    files=['src/cold_start_research/packed_tanp.py','scripts/train_tanp_packed.py',
           'third_party/TaNP/TaNP.py','third_party/TaNP/embeddings_TaNP.py',
           'third_party/TaNP/train_TaNP.py','third_party/TaNP/TaNP_training.py',
           'third_party/TaNP/utils/loader.py','third_party/TaNP/utils/scorer.py']
    write_once(target.with_suffix('.backend.json'),{
        'backend':'packed','reference_config':str(source),
        'code_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        'note':'Same objective/weights; different floating-point and RNG order. Start a separate run.'})
    original=experiment.build_training_command
    def command(*positional,**kwargs):
        result=original(*positional,**kwargs)
        result[1]=str(ROOT/'scripts/train_tanp_packed.py')
        return result
    experiment.build_training_command=command
    sys.argv=[str(ROOT/'run_experiment.py'),'--config',str(target),*remaining]
    runpy.run_path(str(ROOT/'run_experiment.py'),run_name='__main__')

if __name__=='__main__': main()
