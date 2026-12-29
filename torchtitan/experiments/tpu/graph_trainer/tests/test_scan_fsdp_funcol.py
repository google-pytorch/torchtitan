"""Unit tests for scan_fsdp's funcol monkey-patch."""

import unittest
from unittest import mock
from absl.testing import absltest
import torch
import torch.distributed._functional_collectives as funcol
from torchtitan.experiments.tpu.graph_trainer import scan_fsdp


class TestFuncolMovedim(unittest.TestCase):

    def test_patch_installed(self):
        self.assertIs(funcol.all_gather_single, scan_fsdp._movedim_all_gather_tensor)
        self.assertIs(funcol.all_gather_tensor, scan_fsdp._movedim_all_gather_tensor)
        self.assertIs(
            funcol.reduce_scatter_single, scan_fsdp._movedim_reduce_scatter_tensor
        )
        self.assertIs(
            funcol.reduce_scatter_tensor, scan_fsdp._movedim_reduce_scatter_tensor
        )

    def test_all_gather_transposes_onto_dim_zero(self):
        # 4 ranks, gather along dim 1 of a (2, 3, 4) tensor
        t = torch.arange(24).reshape(2, 3, 4).float()
        with mock.patch.object(scan_fsdp, "_orig_all_gather_single") as mock_ag:
            mock_ag.side_effect = lambda x, gather_dim, group, tag="": torch.cat([x] * 4, dim=0)
            out = funcol.all_gather_single(t, gather_dim=1, group="mesh")
            self.assertEqual(mock_ag.call_args.kwargs["gather_dim"], 0)
            self.assertEqual(out.shape, (2, 12, 4))
            self.assertTrue(torch.equal(out, torch.cat([t] * 4, dim=1)))

    def test_reduce_scatter_transposes_onto_dim_zero(self):
        # 4 ranks, scatter along dim 1 of a (2, 12, 4) tensor
        t = torch.arange(96).reshape(2, 12, 4).float()
        with mock.patch.object(scan_fsdp, "_orig_reduce_scatter_single") as mock_rs:
            mock_rs.side_effect = lambda x, reduceOp, scatter_dim, group, tag="": x[: x.shape[0] // 4]
            out = funcol.reduce_scatter_single(t, reduceOp="sum", scatter_dim=1, group="mesh")
            self.assertEqual(mock_rs.call_args.kwargs["scatter_dim"], 0)
            self.assertEqual(out.shape, (2, 3, 4))

    def test_dim_zero_passes_through_without_transpose(self):
        t = torch.arange(12).reshape(3, 4).float()
        with mock.patch.object(scan_fsdp, "_orig_all_gather_single") as mock_ag:
            mock_ag.return_value = t
            out = funcol.all_gather_single(t, gather_dim=0, group="mesh")
            self.assertIs(mock_ag.call_args.args[0], t)
            self.assertIs(out, t)

    def test_native_tpu_ag_dim_alignment(self):
        # Qwen3.8 w13 [32, 128, 4096] and w2 [32, 32, 8192] on 512c (FSDP=64)
        self.assertTrue(scan_fsdp._is_native_tpu_ag_dim_aligned((32, 128, 4096), 1))
        self.assertTrue(scan_fsdp._is_native_tpu_ag_dim_aligned((32, 32, 8192), 1))
        # Unaligned dim-1 or minor-dim, 2D, 4D conv1d, or tiny (<1M elems) tensors must fall back
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((32, 4, 4096), 1))
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((32, 128, 64), 1))
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((128, 4096), 1))
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((32, 128, 4096), 0))
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((1, 2, 1, 4), 1))
        self.assertFalse(scan_fsdp._is_native_tpu_ag_dim_aligned((4, 8, 128), 1))


if __name__ == "__main__":
    absltest.main()
