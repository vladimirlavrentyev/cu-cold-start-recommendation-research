#!/usr/bin/env python3
"""Training on frozen episodes; seed controls initialization, not user splitting."""
import argparse
import json
from pathlib import Path
import random
import runpy
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'third_party/TaNP')]


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--transfer-mode',choices=('group','personal'),required=True)
    args,remaining=parser.parse_known_args()
    import TaNP
    import utils.loader as loader
    import eval as evaluation
    from cold_start_research.transfer import transfer_update,transfer_testing,parameter_digest
    original_init=TaNP.Trainer.__init__
    def transfer_init(self,opt):
        original_init(self,opt)
        self.transfer_mode=args.transfer_mode
        self._transfer_seconds=0.
        initial={'parameter_sha256':parameter_digest(self),'model_seed':opt['seed']}
        path=Path(opt['model_save_dir'])/'initialisation.json'
        if path.exists():assert json.loads(path.read_text())==initial,'Initialization changed'
        else:path.write_text(json.dumps(initial,indent=2))
    def global_update(self,*parts):
        start=time.perf_counter();result=transfer_update(self,*parts)
        self._transfer_seconds+=time.perf_counter()-start
        return result
    class FrozenPreprocess:
        def __init__(self,opt):
            data=Path(opt['data_dir'])
            audit=json.loads((data/'episode_audit.json').read_text())
            self.episode_dir=audit['episode_dir']
            users=json.loads((data/'user_list.json').read_text())
            self.uf_dim=len(users)
            self.if_dim=len(json.loads((data/'item_list.json').read_text()))
            # Match the reference cache-hit preprocessing RNG consumption so that
            # the baseline seed and paired Personal model start with same batch order.
            random.shuffle(users)
            for split in ('training','validation','testing'):
                if not (data/split/self.episode_dir/'.complete').is_file():
                    raise RuntimeError('Frozen episode archive is incomplete')
            print('Frozen episodes:',self.episode_dir,'; model seed:',opt['seed'],flush=True)
    def timed_testing(trainer,opt,dataset):
        start=time.perf_counter();result=transfer_testing(trainer,opt,dataset)
        print('Timing: training {:.2f}s | validation {:.2f}s'.format(trainer._transfer_seconds,time.perf_counter()-start),flush=True)
        trainer._transfer_seconds=0.
        return result
    TaNP.Trainer.__init__=transfer_init
    TaNP.Trainer.global_update=global_update
    loader.Preprocess=FrozenPreprocess
    evaluation.testing=timed_testing
    sys.argv=[sys.argv[0],*remaining]
    runpy.run_path(str(ROOT/'third_party/TaNP/train_TaNP.py'),run_name='__main__')

if __name__=='__main__':main()
