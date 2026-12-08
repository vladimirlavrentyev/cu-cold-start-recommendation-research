"""Behavioral checks for FANP diagnostics; frozen baseline implementation stays untouched."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import pandas as pd
import torch
from torch.nn import functional as F
from cold_start_research.fanp import FANP
from cold_start_research.fanp_diagnostics import (
    intervention, permuted_support, inspect_checkpoint, identity_decoder,
    state_digest, tiny_fit, numeric_predictions)


def model():
    torch.manual_seed(2020)
    return FANP({'embedding_mode': 'ids', 'embedding_dim': 3, 'id_hidden_dim': 3,
        'latent_dim': 3, 'task_dim': 3, 'flow_condition_dim': 4,
        'flow_layers': 1, 'flow_hidden': [5], 'hidden_dims': [5],
        'decoder_dims': [5], 'hyper_hidden': [5], 'centroids': 3,
        'pool_count': 1, 'regularizer': 'mmd', 'mmd_samples': 3,
        'prediction_loss': 'mse'}, 3, 30).double().eval()


def tasks():
    result = []
    for uid in range(3):
        x = torch.tensor([[i, uid] for i in range(30)])
        y = torch.tensor([(i + uid) % 5 + 1. for i in range(30)], dtype=torch.double)
        result.append((x[:20], y[:20], x[20:], y[20:]))
    return result


class FANPDiagnosticsTest(TestCase):
    def test_identity_decoder_equals_manual_generated_network_and_ignores_group(self):
        net = model(); sx, sy, qx, _ = zip(*tasks())
        se, qe, labels, sm, qm, sn, qn, owners = net._pack(sx, sy, qx)
        task = torch.randn(3, 3, dtype=torch.double); z = torch.randn(3, 3, dtype=torch.double)
        group = torch.randn(3, 3, dtype=torch.double)
        result = identity_decoder(net.decoder, qe, z, task, group, owners)
        expected = torch.cat((qe, z[owners]), dim=-1)
        generated = net.decoder.hyper(task)
        for i, (a, b) in enumerate(zip(net.decoder.dims[:-1], net.decoder.dims[1:])):
            w = net.decoder.weight_heads[i](generated).reshape(3, b, a)
            bias = net.decoder.bias_heads[i](generated)
            expected = torch.einsum('nij,nj->ni', w[owners], expected) + bias[owners]
            if i < len(net.decoder.dims)-2: expected = F.relu(expected)
        torch.testing.assert_close(result, expected.flatten())
        torch.testing.assert_close(result, identity_decoder(net.decoder, qe, z, task, group * 100, owners))

    def test_temporary_interventions_restore_on_error_and_do_not_change_weights(self):
        net = model(); sx, sy, qx, _ = zip(*tasks()); noise = torch.zeros(3, 3, dtype=torch.double)
        before = net.predict_batch(sx, sy, qx, noise); digest = state_digest(net)
        for mode in ('group_neutral', 'group_shuffled'):
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                with intervention(net, mode, torch.zeros(3, 3, dtype=torch.double)):
                    _ = net.predict_batch(sx, sy, qx, noise)
                    raise RuntimeError('intentional')
            torch.testing.assert_close(before, net.predict_batch(sx, sy, qx, noise), rtol=0, atol=0)
            self.assertEqual(digest, state_digest(net))
            self.assertFalse(net.relevance._forward_hooks)

    def test_support_transformations_preserve_pairs_or_label_multiset_as_intended(self):
        sx, sy, qx, _ = zip(*tasks()); original = [x.clone() for x in sx + sy]
        rx, ry = permuted_support(sx, sy, 'support_reordered')
        for x, y, a, b in zip(sx, sy, rx, ry):
            self.assertEqual(sorted(zip(x[:,0].tolist(), y.tolist())), sorted(zip(a[:,0].tolist(), b.tolist())))
        lx, ly = permuted_support(sx, sy, 'support_labels_shuffled')
        for x, y, a, b in zip(sx, sy, lx, ly):
            torch.testing.assert_close(x, a, rtol=0, atol=0)
            self.assertEqual(sorted(y.tolist()), sorted(b.tolist()))
            self.assertFalse(torch.equal(y, b))
        for a, b in zip(original, sx + sy): torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_inspection_uses_global_nonself_donors_and_paired_noise(self):
        with TemporaryDirectory() as temp:
            net = model(); before = state_digest(net)
            stats = inspect_checkpoint(net, tasks(), 'movielens', temp, repeats=2, batch_size=2)
            frame = pd.read_csv(Path(temp) / 'sensitivity.csv').set_index('mode')
            self.assertLess(frame.loc['support_reordered', 'max_abs_score_delta'], 1e-10)
            donors = pd.read_csv(Path(temp) / 'assignments.csv')
            self.assertTrue((donors.user_id != donors.group_donor_user_id).all())
            self.assertEqual(stats['users'], 3); self.assertEqual(before, state_digest(net))
            self.assertEqual(len(pd.read_csv(Path(temp) / 'validation_predictions.csv.gz')), 60)

    def test_tiny_resume_matches_continuous_and_completed_run_is_skipped(self):
        import cold_start_research.fanp_diagnostics as diag
        with TemporaryDirectory() as temp:
            root = Path(temp); one = model(); two = model()
            tiny_fit(one, tasks(), 'movielens', root/'continuous', 'prediction_only', steps=4, every=2, lr=.001)
            original = diag.atomic_torch
            def stop(path, value):
                original(path, value)
                if Path(path).name == 'checkpoint.pt' and value['step'] == 2:
                    raise KeyboardInterrupt('disconnect')
            with patch.object(diag, 'atomic_torch', side_effect=stop):
                with self.assertRaises(KeyboardInterrupt):
                    tiny_fit(two, tasks(), 'movielens', root/'resume', 'prediction_only', steps=4, every=2, lr=.001)
            tiny_fit(two, tasks(), 'movielens', root/'resume', 'prediction_only', steps=4, every=2, lr=.001)
            self.assertEqual(state_digest(one), state_digest(two))
            a = pd.read_csv(root/'continuous/history.csv'); b = pd.read_csv(root/'resume/history.csv')
            pd.testing.assert_frame_equal(a, b)
            before = state_digest(two)
            tiny_fit(two, tasks(), 'movielens', root/'resume', 'prediction_only', steps=4, every=2, lr=.001)
            self.assertEqual(before, state_digest(two))

    def test_probability_transform_keeps_rating_scale_separate(self):
        self.assertAlmostEqual(numeric_predictions([0.], 'lastfm')[0], .5)
        self.assertEqual(numeric_predictions([4.], 'movielens')[0], 4.)
