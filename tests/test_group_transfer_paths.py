from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_group_transfer import baseline_backend_path


class BaselineBackendPathTest(TestCase):
    def test_accepts_actual_cluster_runner_output_layout(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);name='group_seed2020'
            # Reproduce the earlier runner's public path rule from output_dir.
            output_dir=root/'artifacts/runs'
            expected=output_dir.parent/'configs'/(name+'.backend.json')
            expected.parent.mkdir(parents=True);expected.write_text('{}')
            self.assertEqual(baseline_backend_path(root,name),expected)

    def test_accepts_legacy_root_configs_export(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);name='group_seed2020'
            expected=root/'configs'/(name+'.backend.json')
            expected.parent.mkdir();expected.write_text('{}')
            self.assertEqual(baseline_backend_path(root,name),expected)

    def test_missing_metadata_reports_both_paths_without_creating_a_substitute(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);name='group_seed2020'
            with self.assertRaises(FileNotFoundError) as error:
                baseline_backend_path(root,name)
            self.assertIn(str(root/'artifacts/configs'/(name+'.backend.json')),str(error.exception))
            self.assertIn(str(root/'configs'/(name+'.backend.json')),str(error.exception))
            self.assertEqual(list(root.iterdir()),[])
