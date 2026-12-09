from pathlib import Path
import sys
from unittest import TestCase
from copy import deepcopy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_tanp_auto import prepare_launch, select_backend


class AutomaticGPUSelectionTest(TestCase):
    def test_a100_variants_select_packed(self):
        parameters={'training_split':'episode','dropout_rate':0}
        for name in ('NVIDIA A100-SXM4-40GB','NVIDIA A100 80GB PCIe','NVIDIA A100-SXM4-80GB MIG 1g.10gb'):
            self.assertEqual(select_backend({'device':'cuda','gpu':name},parameters)[0],'packed')

    def test_other_devices_and_unsupported_options_use_reference(self):
        for name in ('Tesla T4','NVIDIA L4','NVIDIA H100','NVIDIA RTX PRO 6000','NVIDIA A1000'):
            self.assertEqual(select_backend({'device':'cuda','gpu':name},{'training_split':'episode'})[0],'serial')
        self.assertEqual(select_backend({'device':'cpu','gpu':None},{})[0],'serial')
        for parameters in ({'training_split':'random'}, {'training_split':'episode','dropout_rate':.1}):
            self.assertEqual(select_backend({'device':'cuda','gpu':'NVIDIA A100'},parameters)[0],'serial')

    def test_dispatch_preserves_hyperparameters_and_separates_run_names(self):
        raw={'run_name':'baseline','data_dir':'data','output_dir':'artifacts/runs',
             'results_dir':'results','figures_dir':'figures','device':'cuda',
             'parameters':{'training_split':'episode','dropout_rate':0,'batch_size':32,
                           'content_features_path':'data/content_features.json'}}
        original=deepcopy(raw)
        configurations=[]
        for device,gpu in (('cuda','NVIDIA A100'),('cuda','Tesla T4'),('cpu',None)):
            config,path,cmd,backend,_=prepare_launch(raw,{'device':device,'gpu':gpu},['--resume'],ROOT)
            configurations.append(config)
            self.assertEqual(config['parameters']['batch_size'],32)
            self.assertIn('--resume',cmd)
            self.assertEqual(config['device'],device)
            self.assertNotEqual(config['run_name'],raw['run_name'])
            if backend=='packed':
                self.assertTrue(config['run_name'].endswith('_packed'))
                self.assertEqual(Path(cmd[2]).name,'run_tanp_packed.py')
            else:
                self.assertEqual(Path(cmd[2]).name,'run_experiment.py')
        self.assertEqual(len({c['run_name'] for c in configurations}),3)
        self.assertEqual(raw,original)
