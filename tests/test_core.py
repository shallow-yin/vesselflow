import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace
import torch
from torch import nn
from v8c.model import V8CBackbone
from v8c.flow import VesselFlow, region_loss, loss_schedule
from v8c.attention import MultiScaleRotarySplitKVAttention, make_3d_positions
from v8c.data import read_manifest
from v8c.demo import ToyDecoder
from v8c.metrics import binary_metrics


class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_decoder_frozen_but_endpoint_has_gradient(self):
        backbone = V8CBackbone(token_dim=32, model_dim=48, depth=4,
                               grid_size=(2, 2, 2), spatial_size=(16, 16, 16))
        flow = VesselFlow(backbone, ToyDecoder()).train()
        image, target = torch.randn(2, 8, 32), torch.randn(2, 8, 32)
        mask = torch.zeros(2, 1, 16, 16, 16)
        mask[:, :, 6:9, 6:9, :] = 1
        terms = flow.objective(image, target, mask, time=torch.tensor([.2, .8]),
                               decoder_config=replace(loss_schedule(0), occupancy_weight=0))
        terms["decoder_loss"].backward()
        self.assertGreater(float(backbone.out.weight.grad.norm()), 0)
        self.assertTrue(all(p.grad is None for p in flow.decoder.parameters()))
        self.assertFalse(flow.decoder.training)

    def test_euler_constant_velocity_and_nfe(self):
        class Constant(nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
            def forward(self, state, image, time):
                self.calls += 1
                return torch.full_like(state, 2.0)
        backbone = Constant()
        flow = VesselFlow(backbone, nn.Identity())
        image, noise = torch.zeros(1, 8, 4), torch.ones(1, 8, 4)
        result = flow.sample(image, steps=2, noise=noise, jump=.75)
        self.assertTrue(torch.equal(result, torch.full_like(result, 3)))
        self.assertEqual(backbone.calls, 2)
        self.assertTrue(torch.equal(noise, torch.ones_like(noise)))

    def test_regions_are_normalized_separately(self):
        presence = torch.tensor([[[1.], [0.], [0.], [0.]]])
        prediction = torch.tensor([[[2.], [1.], [1.], [1.]]])
        self.assertAlmostEqual(float(region_loss(prediction, torch.zeros_like(prediction), presence)), 3.4, places=5)
        empty = torch.zeros_like(presence)
        self.assertTrue(torch.isfinite(region_loss(prediction, prediction, empty)))

    def test_spatial_bias_locality_and_global_heads(self):
        attention = MultiScaleRotarySplitKVAttention(48, 8)
        positions = make_3d_positions((2, 2, 2), (2, 2, 2), device="cpu", dtype=torch.float32)
        bias = attention.spatial_attention_bias(positions, positions)
        self.assertEqual(tuple(bias.shape), (1, 8, 8, 8))
        self.assertEqual(float(bias[0, 0, 0, 0]), 0)
        self.assertLess(float(bias[0, 0, 0, 7]), float(bias[0, 4, 0, 7]))
        self.assertTrue(torch.equal(bias[:, 6:], torch.zeros_like(bias[:, 6:])))

    def test_schedule_and_augmented_parent_leakage(self):
        self.assertAlmostEqual(loss_schedule(0).occupancy_weight, 1)
        self.assertAlmostEqual(loss_schedule(8000).occupancy_weight, .55)
        self.assertAlmostEqual(loss_schedule(13000).occupancy_weight, .1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.jsonl"
            rows = [{"id": "raw", "split": "val"}, {"id": "aug", "split": "train", "parent": "raw"}]
            path.write_text('\n'.join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_manifest(path)

    def test_topology_score_is_independent_of_skeleton_value_encoding(self):
        import numpy as np
        from types import ModuleType, SimpleNamespace
        from unittest.mock import patch
        mask = np.zeros((5, 5, 5), dtype=bool)
        mask[2, 2, :] = True
        morphology = SimpleNamespace(skeletonize=lambda x: x.astype('uint8') * 255)
        with patch.dict('sys.modules', {'skimage': ModuleType('skimage'), 'skimage.morphology': morphology}):
            metrics = binary_metrics(mask, mask)
        self.assertEqual(metrics, {"dice": 1.0, "cldice": 1.0})


if __name__ == "__main__":
    unittest.main()
