"""Unit tests for scan_fsdp's funcol monkey-patch."""

import os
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

    def _reduce_scatter_wkv_a_grad(self, rank, pad):
        """Scatters a DeepSeek-V3 ``wkv_a`` gradient [576, 7168] on dim 1 over 512 ranks.

        14 rows per rank, and 576 columns are too few to fold. Returns the
        tensor handed to the collective and ``rank``'s output, for a
        collective where no other rank adds anything.
        """
        group_size, shard_rows, cols = 512, 14, 576
        grad = torch.randn(cols, group_size * shard_rows)
        sent = []

        def own_block(x, reduceOp, scatter_dim, group, tag=""):
            sent.append(x)
            return x.view(group_size, -1, cols)[rank]

        env = {"TT_SCAN_PAD_UNALIGNED_RS": "1" if pad else "0"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(funcol, "_resolve_group", return_value="fsdp"),
            mock.patch.object(
                funcol.c10d, "_get_group_size_by_name", return_value=group_size
            ),
            mock.patch.object(
                scan_fsdp, "_orig_reduce_scatter_single", side_effect=own_block
            ),
        ):
            out = funcol.reduce_scatter_tensor(
                grad, reduceOp="sum", scatter_dim=1, group="fsdp"
            )
        expected = grad[:, rank * shard_rows : (rank + 1) * shard_rows]
        return grad, sent[0], out, expected

    def test_reduce_scatter_pads_unaligned_rank_blocks(self):
        for rank in (0, 1, 511):
            grad, sent, out, expected = self._reduce_scatter_wkv_a_grad(rank, pad=True)
            # Every rank's block grows from 14 to 16 rows: its own rows, then zeros.
            blocks = sent.view(512, 16, 576)
            self.assertTrue(torch.equal(blocks[:, :14], grad.t().reshape(512, 14, 576)))
            self.assertTrue(torch.equal(blocks[:, 14:], torch.zeros(512, 2, 576)))
            self.assertTrue(torch.equal(out, expected))

    def test_reduce_scatter_unaligned_without_pad_flag_is_unchanged(self):
        _, sent, out, expected = self._reduce_scatter_wkv_a_grad(3, pad=False)
        self.assertEqual(sent.shape, (7168, 576))
        self.assertTrue(torch.equal(out, expected))

    def _all_gather_norm_shard(self, pad):
        """Gathers a 14-element norm shard over 512 ranks that all hold ``shard``.

        Returns the tensor handed to the collective, the result, and the
        expected 7168-element norm weight.
        """
        shard = torch.randn(14)
        sent = []

        def gather(x, gather_dim, group, tag=""):
            sent.append(x)
            return torch.cat([x] * 512)

        env = {"TT_SCAN_PAD_UNALIGNED_AG": "1" if pad else "0"}
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(scan_fsdp, "_orig_all_gather_single", side_effect=gather),
        ):
            out = funcol.all_gather_tensor(shard, gather_dim=0, group="fsdp")
        return shard, sent[0], out, torch.cat([shard] * 512)

    def test_all_gather_pads_short_1d_shards(self):
        shard, sent, out, expected = self._all_gather_norm_shard(pad=True)
        # The shard grows from 14 to 128 elements: its own values, then zeros.
        self.assertEqual(sent.shape, (128,))
        self.assertTrue(torch.equal(sent[:14], shard))
        self.assertTrue(torch.equal(sent[14:], torch.zeros(114)))
        self.assertTrue(torch.equal(out, expected))

    def test_all_gather_short_1d_shard_without_pad_flag_is_unchanged(self):
        shard, sent, out, expected = self._all_gather_norm_shard(pad=False)
        self.assertIs(sent, shard)
        self.assertTrue(torch.equal(out, expected))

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
