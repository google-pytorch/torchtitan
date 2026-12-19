"""Accelerator tests for the FP8 expert grouped matmuls."""

import contextlib
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from tokamax._src.ops.gmm_v2 import gmm_v2 as tokamax_gmm_v2
import torch
import torch.nn.functional as F
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8_esm

_TILING = (128, 0, 0)
_TILINGS = dict(fwd_tiling=_TILING, dlhs_tiling=_TILING, drhs_tiling=_TILING)
_GROUP_SIZES = (0, 103, 17, 136, 0, 256)


def _dequantized(x: torch.Tensor, dims, qdtype=torch.float8_e4m3fn):
    """``x`` through absmax FP8 quantization over ``dims``, in FP32 on CPU."""
    x = x.detach().float().cpu()
    amax = x.abs().amax(dim=dims, keepdim=True)
    scale = (
        torch.where(amax > 0, amax, torch.ones_like(amax))
        / torch.finfo(qdtype).max
    )
    return (x / scale).to(qdtype).float() * scale


def _grouped_reference(lhs, rhs, group_sizes):
    """FP32 ``lhs[rows of g] @ rhs[g]`` for every group ``g``."""
    out, start = [], 0
    for g, size in enumerate(group_sizes):
        out.append(lhs[start : start + size] @ rhs[g])
        start += size
    return torch.cat(out)


@contextlib.contextmanager
def _skip_if_no_fp8_mxu(test: absltest.TestCase):
    """Skips ``test`` where tokamax GMM v2 cannot quantize lhs to e4m3.

    In-kernel FP8 lhs quantization needs an FP8 x FP8 MXU (v7x).
    """
    try:
        yield
    except ValueError as e:
        if "not a supported combination" not in str(e):
            raise
        test.skipTest(f"No FP8 x FP8 matmul on this TPU: {e}")


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.detach().float().cpu(), want.detach().float().cpu()
    return ((got - want).norm() / want.norm()).item()


def _to_torch(x: jax.Array) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x.astype(jnp.float32)))


class Fp8GmmTest(base_device_test.BaseAcceleratorDeviceTest):
    """The JAX-level GEMMs, run by JAX directly."""

    def _operands(self, k=256, n=256):
        keys = jax.random.split(jax.random.key(0), 3)
        m = sum(_GROUP_SIZES)
        lhs = jax.random.normal(keys[0], (m, k), jnp.bfloat16)
        rhs = jax.random.normal(
            keys[1], (len(_GROUP_SIZES), k, n), jnp.bfloat16
        ) * jnp.bfloat16(0.05)
        dout = jax.random.normal(keys[2], (m, n), jnp.bfloat16)
        sizes = jnp.array(_GROUP_SIZES, jnp.int32)
        return lhs, rhs, dout, sizes

    def test_fwd_matches_dequantized_reference(self):
        lhs, rhs, _, sizes = self._operands()
        out = fp8_esm.fp8_gmm_fwd(lhs, rhs, sizes, _TILING)

        want = _grouped_reference(
            _dequantized(_to_torch(lhs), dims=1),
            _dequantized(_to_torch(rhs), dims=(0, 1)),
            _GROUP_SIZES,
        )
        self.assertEqual(out.dtype, jnp.bfloat16)
        # As in the torch-op test below: rounding differences, not the FP8
        # quantization error (about 0.04 against exact FP32).
        self.assertLess(_rel_err(_to_torch(out), want), 1e-2)

    def test_bwd_is_close_to_f32(self):
        lhs, rhs, dout, sizes = self._operands()
        dlhs, drhs = fp8_esm.fp8_gmm_bwd(
            dout, lhs, rhs, sizes, _TILING, _TILING
        )

        lhs_r = _to_torch(lhs).requires_grad_()
        rhs_r = _to_torch(rhs).requires_grad_()
        want = _grouped_reference(lhs_r, rhs_r, _GROUP_SIZES)
        want_dlhs, want_drhs = torch.autograd.grad(
            want, (lhs_r, rhs_r), _to_torch(dout)
        )
        self.assertEqual(drhs.dtype, jnp.bfloat16)
        self.assertLess(_rel_err(_to_torch(dlhs), want_dlhs), 0.1)
        self.assertLess(_rel_err(_to_torch(drhs), want_drhs), 0.1)
        # Experts that received no rows get exactly zero weight gradient.
        for g, size in enumerate(_GROUP_SIZES):
            if size == 0:
                self.assertEqual(float(jnp.abs(drhs[g]).max()), 0.0)


def _bf16_ulp_distance(a, b):
    """Elementwise distance in BF16 ulps (ordered sign-magnitude bits)."""
    def ordered(x):
        bits = np.asarray(x).view(np.uint16).astype(np.int32)
        return np.where(bits & 0x8000, -(bits & 0x7FFF), bits)
    return np.abs(ordered(a) - ordered(b))


class Fp8SwigluKernelTest(base_device_test.BaseAcceleratorDeviceTest):
    """The SwiGLU Pallas kernels, run by JAX directly."""

    # Not a multiple of the 256-row tile, so the last tile is partial.
    _ROWS, _HIDDEN = 600, 256

    def _gate_up(self):
        key = jax.random.key(2)
        return jax.random.normal(
            key, (self._ROWS, 2 * self._HIDDEN), jnp.bfloat16
        )

    def test_swiglu_quantize_matches_xla(self):
        gate_up = self._gate_up()
        q, scale = fp8_esm.swiglu_quantize(gate_up, fused=True)
        want_q, want_scale = fp8_esm.swiglu_quantize(gate_up, fused=False)
        self.assertEqual(q.dtype, jnp.float8_e4m3fn)
        self.assertEqual(scale.shape, (self._ROWS, 1))
        np.testing.assert_allclose(
            np.asarray(scale), np.asarray(want_scale), rtol=1e-6
        )
        # The FP32 -> FP8 rounding may differ by one FP8 ulp per element.
        got = _to_torch(q) * _to_torch(scale)
        want = _to_torch(want_q) * _to_torch(want_scale)
        self.assertLess(_rel_err(got, want), 1e-2)

        gate, up = _to_torch(gate_up).chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        self.assertLess(_rel_err(got, _dequantized(hidden, dims=1)), 1e-2)

    def test_swiglu_grad_matches_autodiff(self):
        gate_up = self._gate_up()
        d_hidden = jax.random.normal(
            jax.random.key(3), (self._ROWS, self._HIDDEN), jnp.bfloat16
        )
        got = fp8_esm.swiglu_grad(gate_up, d_hidden, fused=True)
        unfused = fp8_esm.swiglu_grad(gate_up, d_hidden, fused=False)
        self.assertEqual(got.dtype, jnp.bfloat16)
        self.assertEqual(got.shape, gate_up.shape)
        # Mosaic and XLA lower sigmoid differently (equal on JAX 0.11.1, up to
        # 3 FP32 ulp apart on 0.12), so a result on a BF16 rounding tie can
        # land on the neighboring value.
        self.assertLessEqual(_bf16_ulp_distance(got, unfused).max(), 1)

        gu_r = _to_torch(gate_up).requires_grad_()
        g_r, u_r = gu_r.chunk(2, dim=-1)
        (want,) = torch.autograd.grad(
            F.silu(g_r) * u_r, (gu_r,), _to_torch(d_hidden)
        )
        self.assertLess(_rel_err(_to_torch(got), want), 1e-2)

    @parameterized.parameters(True, False)
    def test_swiglu_rs_grad_dynamic_grid_matches_autodiff(self, fused):
        gate_up = self._gate_up()
        d_hidden = jax.random.normal(
            jax.random.key(4), (self._ROWS, self._HIDDEN), jnp.bfloat16
        )
        row_scale = jax.random.normal(
            jax.random.key(5), (self._ROWS,), jnp.float32
        )
        valid_count = 432
        group_sizes = jnp.array([100, 0, 200, 132], jnp.int32)
        gate_up_dirty = gate_up.at[valid_count:].set(jnp.nan)
        d_hidden_dirty = d_hidden.at[valid_count:].set(jnp.nan)

        got_dgu, got_drs = fp8_esm.swiglu_rs_grad(
            gate_up_dirty,
            d_hidden_dirty,
            row_scale,
            fused=fused,
            group_sizes=group_sizes,
        )
        self.assertEqual(got_dgu.dtype, jnp.bfloat16)
        self.assertEqual(got_dgu.shape, gate_up.shape)
        self.assertEqual(got_drs.dtype, jnp.float32)
        self.assertEqual(got_drs.shape, (self._ROWS, 1))

        gu_r = _to_torch(gate_up[:valid_count]).requires_grad_()
        rs_r = _to_torch(row_scale[:valid_count]).requires_grad_()
        g_r, u_r = gu_r.chunk(2, dim=-1)
        out = (F.silu(g_r) * u_r) * rs_r.reshape(-1, 1)
        want_dgu, want_drs = torch.autograd.grad(
            out, (gu_r, rs_r), _to_torch(d_hidden[:valid_count])
        )
        self.assertLess(_rel_err(_to_torch(got_dgu[:valid_count]), want_dgu), 1e-2)
        self.assertLess(
            _rel_err(_to_torch(got_drs[:valid_count, 0]), want_drs), 1e-4
        )


class Fp8ExpertSegmentMatmulTest(base_device_test.BaseAcceleratorDeviceTest):

    def _operands(self, k=256, n=256, group_sizes=_GROUP_SIZES):
        torch.manual_seed(0)
        m = sum(group_sizes)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        rhs = torch.randn(len(group_sizes), k, n, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, n, dtype=torch.bfloat16)
        sizes = torch.tensor(group_sizes, dtype=torch.int32)
        return lhs, rhs, dout, sizes

    def _to_dev(self, *tensors, grad=False):
        return [
            t.to(self.accelerator_device).requires_grad_(grad) for t in tensors
        ]

    def test_forward_matches_dequantized_reference(self):
        lhs, rhs, _, sizes = self._operands()
        lhs_d, rhs_d, sizes_d = self._to_dev(lhs, rhs, sizes)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d, rhs_d, sizes_d, **_TILINGS
        ).cpu()

        # lhs is scaled per row; rhs per output column, shared by all experts.
        want = _grouped_reference(
            _dequantized(lhs, dims=1),
            _dequantized(rhs, dims=(0, 1)),
            _GROUP_SIZES,
        )
        self.assertEqual(out.dtype, torch.bfloat16)
        # XLA's FP32 -> FP8 convert may round a few elements one FP8 ulp
        # differently from torch's, so compare in norm. How many differ
        # varies across TPU generations, so use the 1e-2 bound of the other
        # forward checks here.
        self.assertLess(_rel_err(out, want), 1e-2)

    def test_backward_is_close_to_bf16(self):
        lhs, rhs, dout, sizes = self._operands()
        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        (sizes_d,) = self._to_dev(sizes)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d, rhs_d, sizes_d, **_TILINGS
        )
        dlhs, drhs = torch.autograd.grad(
            out, (lhs_d, rhs_d), dout.to(self.accelerator_device)
        )

        lhs_r, rhs_r = (
            lhs.float().requires_grad_(),
            rhs.float().requires_grad_(),
        )
        want = _grouped_reference(lhs_r, rhs_r, _GROUP_SIZES)
        want_dlhs, want_drhs = torch.autograd.grad(
            want, (lhs_r, rhs_r), dout.float()
        )

        self.assertEqual(drhs.dtype, torch.bfloat16)
        self.assertLess(_rel_err(dlhs, want_dlhs), 0.1)
        self.assertLess(_rel_err(drhs, want_drhs), 0.1)
        # Experts that received no rows get exactly zero weight gradient.
        drhs = drhs.cpu()
        for g, size in enumerate(_GROUP_SIZES):
            if size == 0:
                torch.testing.assert_close(drhs[g], torch.zeros_like(drhs[g]))

    def test_tiny_gradient_rows_stay_finite(self):
        # A dout row whose (dout * rhs_scale) amax / 57344 is subnormal in FP32
        # gets a zero scale on TPU (flush-to-zero) unless the scale is floored;
        # the row then quantizes to inf/NaN and, through dW's per-column
        # scales, poisons every expert's weight gradient.
        lhs, rhs, dout, sizes = self._operands()
        dout[5] = dout[5] * 1e-32
        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        (sizes_d,) = self._to_dev(sizes)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d, rhs_d, sizes_d, **_TILINGS
        )
        dlhs, drhs = torch.autograd.grad(
            out, (lhs_d, rhs_d), dout.to(self.accelerator_device)
        )
        self.assertTrue(torch.isfinite(dlhs.float()).all())
        self.assertTrue(torch.isfinite(drhs.float()).all())

        lhs_r, rhs_r = (
            lhs.float().requires_grad_(),
            rhs.float().requires_grad_(),
        )
        want = _grouped_reference(lhs_r, rhs_r, _GROUP_SIZES)
        want_drhs = torch.autograd.grad(want, (rhs_r,), dout.float())[0]
        self.assertLess(_rel_err(drhs, want_drhs), 0.1)

    def test_paired_matches_unpaired(self):
        lhs, rhs_a, dout_a, sizes = self._operands()
        _, rhs_b, dout_b, _ = self._operands(n=256)
        rhs_b = rhs_b.flip(0) * 0.5
        dout_b = dout_b.flip(0)
        dev = self.accelerator_device

        def unpaired():
            x, a, b = self._to_dev(lhs, rhs_a, rhs_b, grad=True)
            out_a = fp8_esm.fp8_segment_matmul_pallas_2d(
                x, a, sizes.to(dev), **_TILINGS
            )
            out_b = fp8_esm.fp8_segment_matmul_pallas_2d(
                x, b, sizes.to(dev), **_TILINGS
            )
            grads = torch.autograd.grad(
                (out_a, out_b), (x, a, b), (dout_a.to(dev), dout_b.to(dev))
            )
            return (out_a, out_b), grads

        def paired():
            x, a, b = self._to_dev(lhs, rhs_a, rhs_b, grad=True)
            out_a, out_b = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x, a, b, sizes.to(dev), **_TILINGS
            )
            grads = torch.autograd.grad(
                (out_a, out_b), (x, a, b), (dout_a.to(dev), dout_b.to(dev))
            )
            return (out_a, out_b), grads

        # Column scales are per column, so concatenating [a | b] leaves every
        # forward operand unchanged. dInput is one GEMM over 2N instead of two
        # GEMMs and a sum, so it only matches to rounding.
        (pa, pb), (pdx, pda, pdb) = paired()
        (ua, ub), (udx, uda, udb) = unpaired()
        torch.testing.assert_close(pa.cpu(), ua.cpu())
        torch.testing.assert_close(pb.cpu(), ub.cpu())
        torch.testing.assert_close(pda.cpu(), uda.cpu())
        torch.testing.assert_close(pdb.cpu(), udb.cpu())
        # dY is quantized per row over [a | b] instead of per half.
        self.assertLess(_rel_err(pdx, udx), 0.06)

    def test_paired_unsplit_is_concatenation(self):
        lhs, rhs, _, sizes = self._operands()
        dev = self.accelerator_device
        x, a, b = self._to_dev(lhs, rhs, rhs.flip(0))
        split = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
            x, a, b, sizes.to(dev), **_TILINGS
        )
        joint = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
            x, a, b, sizes.to(dev), split=False, **_TILINGS
        )
        torch.testing.assert_close(
            joint.cpu(), torch.cat(split, dim=-1).cpu(), rtol=0, atol=0
        )


    def test_fused_lhs_quant_is_close(self):
        # GMM v2 scales lhs per row and 512-wide K block instead of per row.
        lhs, rhs, dout, sizes = self._operands(k=1024)
        dev = self.accelerator_device

        def run(fused):
            x, a, b = self._to_dev(lhs, rhs, rhs.flip(0), grad=True)
            out = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x,
                a,
                b,
                sizes.to(dev),
                split=False,
                fused_lhs_quant=fused,
                fwd_tiling=_TILING,
                dlhs_tiling=_TILING,
                # tokamax's TGMM gives dY one scale per column over all rows
                # and supports a dWeight K tile of at most that many rows
                # (512 here), so do not take the full K = 1024.
                drhs_tiling=(128, 256, 0),
            )
            grads = torch.autograd.grad(
                out, (x, a, b), torch.cat([dout, dout], -1).to(dev)
            )
            return out, grads

        with _skip_if_no_fp8_mxu(self):
            out, grads = run(fused=True)
        want, want_grads = run(fused=False)
        # The two runs round lhs to e4m3 under different scales, so they differ
        # by FP8 quantization error (about 0.03 here; each is about 0.04 from
        # exact FP32), not by rounding differences alone.
        self.assertLess(_rel_err(out, want), 0.05)
        # The backward is the same op either way.
        for got, ref in zip(grads, want_grads):
            torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=0, atol=0)

    @parameterized.parameters(True, False)
    def test_swiglu_matches_separate_ops(self, fused_quant):
        torch.manual_seed(1)
        group_sizes = _GROUP_SIZES
        m, f, n = sum(group_sizes), 256, 256
        gate_up = torch.randn(m, 2 * f, dtype=torch.bfloat16)
        w2 = torch.randn(len(group_sizes), f, n, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, n, dtype=torch.bfloat16)
        sizes = torch.tensor(group_sizes, dtype=torch.int32)
        dev = self.accelerator_device

        gu, w = self._to_dev(gate_up, w2, grad=True)
        out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            gu, w, sizes.to(dev), fused_quant=fused_quant, **_TILINGS
        )
        d_gu, d_w = torch.autograd.grad(out, (gu, w), dout.to(dev))

        # The op quantizes silu(gate) * up from FP32 instead of from BF16, so
        # compare against an FP32 reference of the hidden.
        gate, up = gate_up.float().chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        want = _grouped_reference(
            _dequantized(hidden, dims=1),
            _dequantized(w2, dims=(0, 1)),
            group_sizes,
        )
        self.assertLess(_rel_err(out, want), 1e-2)

        gu_r = gate_up.float().requires_grad_()
        w_r = w2.float().requires_grad_()
        g_r, u_r = gu_r.chunk(2, dim=-1)
        want_out = _grouped_reference(F.silu(g_r) * u_r, w_r, group_sizes)
        want_dgu, want_dw = torch.autograd.grad(
            want_out, (gu_r, w_r), dout.float()
        )
        self.assertLess(_rel_err(d_gu, want_dgu), 0.1)
        self.assertLess(_rel_err(d_w, want_dw), 0.1)

    def test_prequantize_weight_shard(self):
        torch.manual_seed(2)
        w = torch.randn(6, 256, 128, dtype=torch.bfloat16) * 0.05
        w[:, :, 7] = 0  # an all-zero column gets the floored scale
        (w_d,) = self._to_dev(w)

        # One rank: the "all-gather" is the identity.
        q, scale = fp8_esm.prequantize_weight_shard(w_d, lambda t: t)
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(q.shape), tuple(w.shape))
        self.assertEqual(tuple(scale.shape), (1, 128))
        # One scale per output column, shared by all experts.
        want_scale = torch.clamp(
            w.float().abs().amax(dim=(0, 1)).reshape(1, -1)
            / torch.finfo(torch.float8_e4m3fn).max,
            min=torch.finfo(torch.float32).tiny,
        )
        # TPU division may differ from CPU's in the last bit.
        torch.testing.assert_close(scale.cpu(), want_scale, rtol=1e-6, atol=0)
        self.assertLess(
            _rel_err(q.cpu().float() * scale.cpu(), _dequantized(w, (0, 1))),
            5e-3,
        )

        # Two ranks holding the same shard: the column absmax is reduced over
        # the gathered shards and the FP8 shards are gathered on dim 0.
        half = w_d[:3]
        q2, scale2 = fp8_esm.prequantize_weight_shard(
            half, lambda t: torch.cat([t, t])
        )
        want_q2, want_scale2 = fp8_esm.prequantize_weight_shard(
            torch.cat([half, half]), lambda t: t
        )
        torch.testing.assert_close(
            scale2.cpu(), want_scale2.cpu(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            q2.cpu().float(), want_q2.cpu().float(), rtol=0, atol=0
        )

    @parameterized.product(
        fused_lhs_quant=(False, True), with_row_scale=(False, True)
    )
    def test_prequantized_weights_match(self, fused_lhs_quant, with_row_scale):
        # with_row_scale covers the scale_before_down_proj path, where the
        # prequantized W2 goes through `_fp8_swiglu_rs_pre_fwd`.
        lhs, rhs_a, dout, sizes = self._operands(k=512)
        rhs_b = rhs_a.flip(0) * 0.5
        w2 = rhs_a.transpose(1, 2).contiguous()[:, :256] * 0.5
        dev = self.accelerator_device
        dout2 = torch.randn(lhs.shape[0], w2.shape[-1], dtype=torch.bfloat16)
        scores = torch.rand(lhs.shape[0], dtype=torch.float32) + 0.25

        def run(prequantize):
            x, a, b, w = self._to_dev(lhs, rhs_a, rhs_b, w2, grad=True)
            inputs = [x, a, b, w]
            kwargs13, kwargs2 = {}, {}
            if with_row_scale:
                (rs,) = self._to_dev(scores, grad=True)
                inputs.append(rs)
                kwargs2["row_scale"] = rs
            if prequantize:
                # One rank: the "all-gather" is the identity.
                q13, s13 = fp8_esm.prequantize_weight_shard(
                    torch.cat([a, b], dim=-1), lambda t: t
                )
                q2, s2 = fp8_esm.prequantize_weight_shard(w, lambda t: t)
                self.assertEqual(q13.dtype, torch.float8_e4m3fn)
                kwargs13 = dict(rhs_q=q13, rhs_scale=s13)
                kwargs2.update(rhs_q=q2, rhs_scale=s2)
            gate_up = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x,
                a,
                b,
                sizes.to(dev),
                split=False,
                fused_lhs_quant=fused_lhs_quant,
                **kwargs13,
                **_TILINGS,
            )
            out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
                gate_up, w, sizes.to(dev), **kwargs2, **_TILINGS
            )
            grads = torch.autograd.grad(out, inputs, dout2.to(dev))
            return out, grads

        with _skip_if_no_fp8_mxu(self):
            out, grads = run(prequantize=True)
        want, want_grads = run(prequantize=False)
        # Quantizing the shard with the gathered column scale gives the same
        # FP8 weight as quantizing the gathered weight.
        torch.testing.assert_close(out.cpu(), want.cpu(), rtol=0, atol=0)
        for got, ref in zip(grads, want_grads):
            torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=0, atol=0)

    @parameterized.parameters(False, True)
    def test_float8_token_rows_match_quantizing_in_op(self, prequantize_weights):
        """``float8_e4m3fn`` rows quantized before the token all-gather.

        `quantize_tokens_rowwise` gives e4m3 rows that stay e4m3, also through
        `pad_fp8_rows` (the experts pad them to the M tiles), and the paired
        GEMM on them matches quantizing the BF16 rows in the op bit for bit,
        with and without pre-quantized weights.
        """
        lhs, rhs_a, _, sizes = self._operands(k=512)
        rhs_b = rhs_a.flip(0) * 0.5
        m, pad = lhs.shape[0], 128
        dev = self.accelerator_device
        dout = torch.randn(m + pad, 2 * rhs_a.shape[-1], dtype=torch.bfloat16)

        def run(pre_lhs):
            x, a, b = self._to_dev(
                F.pad(lhs, (0, 0, 0, pad)), rhs_a, rhs_b, grad=True
            )
            kwargs = {}
            if prequantize_weights:
                # One rank: the "all-gather" is the identity.
                q, scale = fp8_esm.prequantize_weight_shard(
                    torch.cat([a, b], dim=-1), lambda t: t
                )
                kwargs.update(rhs_q=q, rhs_scale=scale)
            if pre_lhs:
                x_q, x_scale = fp8_esm.quantize_tokens_rowwise(x[:m])
                self.assertEqual(x_q.dtype, torch.float8_e4m3fn)
                x_q = fp8_esm.pad_fp8_rows(x_q, pad)
                self.assertEqual(x_q.dtype, torch.float8_e4m3fn)
                self.assertEqual(tuple(x_q.shape), (m + pad, lhs.shape[1]))
                x_scale = F.pad(x_scale.reshape(-1, 1), (0, 0, 0, pad))
                kwargs.update(lhs_q=x_q, lhs_scale=x_scale)
            out = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x, a, b, sizes.to(dev), split=False, **kwargs, **_TILINGS
            )
            grads = torch.autograd.grad(out, (x, a, b), dout.to(dev))
            return out, grads

        out, grads = run(pre_lhs=True)
        want, want_grads = run(pre_lhs=False)
        # Rows past sum(sizes) are undefined in the output and dInput.
        torch.testing.assert_close(out.cpu()[:m], want.cpu()[:m], rtol=0, atol=0)
        torch.testing.assert_close(
            grads[0].cpu()[:m], want_grads[0].cpu()[:m], rtol=0, atol=0
        )
        for got, ref in zip(grads[1:], want_grads[1:]):
            torch.testing.assert_close(got.cpu(), ref.cpu(), rtol=0, atol=0)

    def test_stale_nan_tail_rows_do_not_poison_grads(self):
        # Real-TPU end-to-end autograd companion to CPU interpret
        # `test_fp8_expert_segment_matmul_tail.py` (CPU max skips NaN, so only
        # TPU catches a missing tail mask through the full GEMM). Under EP or
        # M-tile padding, rows past sum(group_sizes) can hold stale garbage
        # (NaN/Inf/huge floats); neither valid outputs nor weight grads may
        # change.
        torch.manual_seed(11)
        valid_sizes = (0, 73, 41, 98, 0, 44)  # sum = 256, padded M = 512
        valid_count = sum(valid_sizes)
        m, k, f, d = 512, 256, 256, 256
        sizes = torch.tensor(valid_sizes, dtype=torch.int32)
        dev = self.accelerator_device

        lhs_clean = torch.randn(m, k, dtype=torch.bfloat16)
        lhs_clean[valid_count:] = 0.0
        w1 = torch.randn(len(valid_sizes), k, f, dtype=torch.bfloat16) * 0.05
        w3 = torch.randn(len(valid_sizes), k, f, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(len(valid_sizes), f, d, dtype=torch.bfloat16) * 0.05
        dout_clean = torch.randn(m, d, dtype=torch.bfloat16)
        dout_clean[valid_count:] = 0.0

        lhs_dirty = lhs_clean.clone()
        lhs_dirty[valid_count : valid_count + 64] = float("nan")
        lhs_dirty[valid_count + 64 : valid_count + 128] = float("inf")
        lhs_dirty[valid_count + 128 :] = 1e30
        dout_dirty = dout_clean.clone()
        dout_dirty[valid_count : valid_count + 64] = float("nan")
        dout_dirty[valid_count + 64 : valid_count + 128] = -float("inf")
        dout_dirty[valid_count + 128 :] = 1e30

        def run(x_in, dy_in):
            x, a, b, c = self._to_dev(x_in, w1, w3, w2, grad=True)
            s = sizes.to(dev)
            gu = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x, a, b, s, split=False, **_TILINGS
            )
            out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
                gu, c, s, **_TILINGS
            )
            grads = torch.autograd.grad(out, (x, a, b, c), dy_in.to(dev))
            return out, grads

        clean_out, clean_grads = run(lhs_clean, dout_clean)
        dirty_out, dirty_grads = run(lhs_dirty, dout_dirty)

        torch.testing.assert_close(
            dirty_out[:valid_count].cpu(),
            clean_out[:valid_count].cpu(),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            dirty_grads[0][:valid_count].cpu(),
            clean_grads[0][:valid_count].cpu(),
            rtol=0,
            atol=0,
        )
        for got_dw, ref_dw in zip(dirty_grads[1:], clean_grads[1:]):
            self.assertTrue(torch.isfinite(got_dw.float()).all())
            torch.testing.assert_close(got_dw.cpu(), ref_dw.cpu(), rtol=0, atol=0)

        # Direct deterministic NaN gate_up tail on the non-row-scale SwiGLU op
        # (e.g. padding_mask_T with zero dout tail and uninitialized v1 GMM tail).
        gu_clean = torch.randn(m, 2 * f, dtype=torch.bfloat16)
        gu_clean[valid_count:] = 0.0
        gu_dirty = gu_clean.clone()
        gu_dirty[valid_count:] = float("nan")
        for gu_in, ref_check in ((gu_clean, None), (gu_dirty, True)):
            gu_d, w2_d = self._to_dev(gu_in, w2, grad=True)
            out_sw = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
                gu_d, w2_d, sizes.to(dev), **_TILINGS
            )
            d_gu, d_w2 = torch.autograd.grad(
                out_sw, (gu_d, w2_d), dout_clean.to(dev)
            )
            if ref_check is None:
                ref_sw = (out_sw, d_gu, d_w2)
            else:
                torch.testing.assert_close(
                    out_sw[:valid_count].cpu(),
                    ref_sw[0][:valid_count].cpu(),
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    d_gu[:valid_count].cpu(),
                    ref_sw[1][:valid_count].cpu(),
                    rtol=0,
                    atol=0,
                )
                self.assertTrue(torch.isfinite(d_w2.float()).all())
                torch.testing.assert_close(
                    d_w2.cpu(), ref_sw[2].cpu(), rtol=0, atol=0
                )

    def test_all_zero_group_sizes_stays_finite(self):
        # An EP rank that receives zero tokens for every local expert must
        # produce exact all-zero, finite weight gradients even with NaN inputs.
        torch.manual_seed(13)
        m, k, n = 256, 256, 256
        lhs = torch.full((m, k), float("nan"), dtype=torch.bfloat16)
        rhs = torch.randn(4, k, n, dtype=torch.bfloat16) * 0.05
        dout = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
        sizes = torch.zeros(4, dtype=torch.int32)
        dev = self.accelerator_device

        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d, rhs_d, sizes.to(dev), **_TILINGS
        )
        _, drhs = torch.autograd.grad(out, (lhs_d, rhs_d), dout.to(dev))
        self.assertTrue(torch.isfinite(drhs.float()).all())
        torch.testing.assert_close(
            drhs.cpu(), torch.zeros_like(rhs), rtol=0, atol=0
        )

    def test_small_m_with_large_drhs_tk_clamps_cleanly(self):
        # Small chunks or tests can have drhs_tk >= 2 * M, which would otherwise
        # trip tokamax v1 tgmm's subchannel_iters != 1 check. With M=256 and
        # K=1024, drhs_tk=1024 clamps to 256, so gradients must match an
        # unclamped drhs_tiling=(128, 256, 0) run bit-exactly.
        lhs, rhs, dout, sizes = self._operands(
            k=1024, n=256, group_sizes=(0, 64, 64, 128)
        )
        dev = self.accelerator_device
        sizes_d = sizes.to(dev)
        dout_d = dout.to(dev)

        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d,
            rhs_d,
            sizes_d,
            fwd_tiling=(128, 0, 0),
            dlhs_tiling=(128, 0, 0),
            drhs_tiling=(128, 1024, 0),
        )
        dlhs, drhs = torch.autograd.grad(out, (lhs_d, rhs_d), dout_d)
        self.assertTrue(torch.isfinite(dlhs.float()).all())
        self.assertTrue(torch.isfinite(drhs.float()).all())

        lhs_ref, rhs_ref = self._to_dev(lhs, rhs, grad=True)
        out_ref = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_ref,
            rhs_ref,
            sizes_d,
            fwd_tiling=(128, 0, 0),
            dlhs_tiling=(128, 0, 0),
            drhs_tiling=(128, 256, 0),
        )
        dlhs_ref, drhs_ref = torch.autograd.grad(
            out_ref, (lhs_ref, rhs_ref), dout_d
        )
        torch.testing.assert_close(dlhs.cpu(), dlhs_ref.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(drhs.cpu(), drhs_ref.cpu(), rtol=0, atol=0)

    def test_prequantize_weight_shard_with_gather_dim_1_and_flattened(self):
        # Case B (EP > 1 at 512 ranks): sharded along K (gather_dim=1), where
        # column amax must be reduced across ranks separately from gathering K.
        torch.manual_seed(14)
        w = torch.randn(4, 256, 128, dtype=torch.bfloat16) * 0.05
        (w_d,) = self._to_dev(w)
        want_q, want_scale = fp8_esm.prequantize_weight_shard(w_d, lambda t: t)

        shard0, shard1 = w_d[:, :128, :].contiguous(), w_d[:, 128:, :].contiguous()
        # Simulate two ranks holding distinct K halves (dim=1) of the weight.
        amax_full = torch.maximum(
            fp8_esm._weight_col_amax(shard0), fp8_esm._weight_col_amax(shard1)
        )
        peer_q = fp8_esm._weight_quant_fp8(shard1, amax_full)
        q_dim1, s_dim1 = fp8_esm.prequantize_weight_shard(
            shard0,
            lambda t: torch.cat([t, peer_q], dim=1),
            reduce_amax=lambda a: torch.maximum(
                a, fp8_esm._weight_col_amax(shard1)
            ),
        )
        torch.testing.assert_close(s_dim1.cpu(), want_scale.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            q_dim1.cpu().float(), want_q.cpu().float(), rtol=0, atol=0
        )

        # Case A (EP=1 flattened 2D): [E*K, N] sharded along dim=0, then viewed.
        w_flat = w_d.reshape(-1, 128)
        f0, f1 = w_flat[:512].contiguous(), w_flat[512:].contiguous()
        peer_flat_q = fp8_esm._weight_quant_fp8(f1, amax_full)
        q_flat, s_flat = fp8_esm.prequantize_weight_shard(
            f0,
            lambda t: torch.cat([t, peer_flat_q], dim=0),
            reduce_amax=lambda a: torch.maximum(
                a, fp8_esm._weight_col_amax(f1)
            ),
        )
        torch.testing.assert_close(s_flat.cpu(), want_scale.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            q_flat.view(4, 256, 128).cpu().float(),
            want_q.cpu().float(),
            rtol=0,
            atol=0,
        )

    @parameterized.product(fused_quant=(True, False), prequantize=(False, True))
    def test_swiglu_with_row_scale_matches_reference(
        self, fused_quant, prequantize
    ):
        # Fused scale_before_down_proj folds row_scale into h_scale_eff on the
        # forward pass and computes d_row_scale in the SwiGLU grad kernel while
        # zero-masking stale NaN tail rows past sum(group_sizes).
        torch.manual_seed(21)
        valid_sizes = (0, 73, 41, 98, 0, 44)  # sum = 256, M = 512
        valid_count = sum(valid_sizes)
        m, f, n = 512, 256, 256
        gate_up = torch.randn(m, 2 * f, dtype=torch.bfloat16)
        w2 = torch.randn(len(valid_sizes), f, n, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, n, dtype=torch.bfloat16)
        # Mix positive, negative, and zero routing weights.
        row_scale = torch.randn(m, dtype=torch.float32) * 0.5
        row_scale[10:20] = 0.0
        row_scale[valid_count:] = 0.0
        sizes = torch.tensor(valid_sizes, dtype=torch.int32)
        dev = self.accelerator_device

        gate_up_dirty = gate_up.clone()
        gate_up_dirty[valid_count:] = float("nan")
        dout_dirty = dout.clone()
        dout_dirty[valid_count:] = float("nan")

        gu_d, w2_d, rs_d = self._to_dev(
            gate_up_dirty, w2, row_scale, grad=True
        )
        kwargs = {}
        if prequantize:
            w2_q, w2_s = fp8_esm.prequantize_weight_shard(w2_d, lambda t: t)
            kwargs = dict(rhs_q=w2_q, rhs_scale=w2_s)
        out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            gu_d,
            w2_d,
            sizes.to(dev),
            fused_quant=fused_quant,
            row_scale=rs_d,
            **kwargs,
            **_TILINGS,
        )
        d_gu, d_w2, d_rs = torch.autograd.grad(
            out, (gu_d, w2_d, rs_d), dout_dirty.to(dev)
        )

        self.assertTrue(torch.isfinite(out[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(d_gu[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(d_w2.float()).all())
        self.assertTrue(torch.isfinite(d_rs.float()).all())
        torch.testing.assert_close(
            d_rs[valid_count:].cpu(),
            torch.zeros(m - valid_count, dtype=torch.float32),
            rtol=0,
            atol=0,
        )

        # FP32 reference over the valid prefix.
        gu_r = gate_up[:valid_count].float().requires_grad_()
        w_r = w2.float().requires_grad_()
        rs_r = row_scale[:valid_count].float().requires_grad_()
        g_r, u_r = gu_r.chunk(2, dim=-1)
        scaled_hidden = (F.silu(g_r) * u_r) * rs_r.reshape(-1, 1)
        want_out = _grouped_reference(scaled_hidden, w_r, valid_sizes)
        want_dgu, want_dw2, want_drs = torch.autograd.grad(
            want_out, (gu_r, w_r, rs_r), dout[:valid_count].float()
        )
        self.assertLess(_rel_err(out[:valid_count], want_out), 0.08)
        self.assertLess(_rel_err(d_gu[:valid_count], want_dgu), 0.1)
        self.assertLess(_rel_err(d_w2, want_dw2), 0.1)
        self.assertLess(_rel_err(d_rs[:valid_count], want_drs), 0.1)

    @parameterized.named_parameters(
        dict(
            testcase_name="auto_tiling",
            with_row_scale=False,
            explicit_tiling=False,
            fused_lhs_quant=False,
        ),
        dict(
            testcase_name="auto_tiling_row_scale",
            with_row_scale=True,
            explicit_tiling=False,
            fused_lhs_quant=False,
        ),
        dict(
            testcase_name="explicit_tiling",
            with_row_scale=False,
            explicit_tiling=True,
            fused_lhs_quant=False,
        ),
        dict(
            testcase_name="explicit_tiling_fused_lhs_row_scale",
            with_row_scale=True,
            explicit_tiling=True,
            fused_lhs_quant=True,
        ),
    )
    def test_fp8_gmm_v2_matches_v1_and_reference(
        self, with_row_scale, explicit_tiling, fused_lhs_quant
    ):
        # Full gmm_v2 / tgmm_v2 FP8 path covering auto-tiling (0, 0, 0),
        # explicit TileSizes (128, 0, 0), fused in-kernel lhs quantization,
        # prequantized weights, optional row_scale, and stale NaN tail rows.
        torch.manual_seed(31)
        valid_sizes = (0, 73, 41, 98, 0, 44)  # sum = 256, M = 512
        valid_count = sum(valid_sizes)
        # K = 512 matches gmm_v2's 512-wide in-kernel lhs quantization block.
        m, k, f, d = 512, 512, 256, 256
        sizes = torch.tensor(valid_sizes, dtype=torch.int32)
        dev = self.accelerator_device

        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        lhs[valid_count:] = float("nan")
        w1 = torch.randn(len(valid_sizes), k, f, dtype=torch.bfloat16) * 0.05
        w3 = torch.randn(len(valid_sizes), k, f, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(len(valid_sizes), f, d, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, d, dtype=torch.bfloat16)
        dout[valid_count:] = float("nan")
        row_scale = (
            torch.randn(m, dtype=torch.float32) * 0.5
            if with_row_scale
            else None
        )
        if row_scale is not None:
            row_scale[valid_count:] = 0.0

        def run(use_gmm_v2):
            tensors = [lhs, w1, w3, w2]
            if row_scale is not None:
                tensors.append(row_scale)
            dev_tensors = self._to_dev(*tensors, grad=True)
            x, a, b, c = dev_tensors[:4]
            rs = dev_tensors[4] if row_scale is not None else None
            s = sizes.to(dev)
            q13, s13 = fp8_esm.prequantize_weight_shard(
                torch.cat([a, b], dim=-1), lambda t: t
            )
            q2, s2 = fp8_esm.prequantize_weight_shard(c, lambda t: t)
            tilings = (
                _TILINGS
                if (explicit_tiling or not use_gmm_v2)
                else dict(
                    fwd_tiling=(0, 0, 0),
                    dlhs_tiling=(0, 0, 0),
                    drhs_tiling=(0, 0, 0),
                )
            )
            gu = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x,
                a,
                b,
                s,
                split=False,
                fused_lhs_quant=fused_lhs_quant,
                rhs_q=q13,
                rhs_scale=s13,
                use_gmm_v2=use_gmm_v2,
                **tilings,
            )
            out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
                gu,
                c,
                s,
                rhs_q=q2,
                rhs_scale=s2,
                row_scale=rs,
                use_gmm_v2=use_gmm_v2,
                **tilings,
            )
            grad_targets = (x, a, b, c, rs) if rs is not None else (x, a, b, c)
            grads = torch.autograd.grad(out, grad_targets, dout.to(dev))
            return out, grads

        ctx = _skip_if_no_fp8_mxu(self) if fused_lhs_quant else contextlib.nullcontext()
        with ctx:
            out_v2, grads_v2 = run(use_gmm_v2=True)
            out_v1, grads_v1 = run(use_gmm_v2=False)

        self.assertTrue(torch.isfinite(out_v2[:valid_count].float()).all())
        self.assertLess(_rel_err(out_v2[:valid_count], out_v1[:valid_count]), 2e-2)
        # dx
        self.assertTrue(torch.isfinite(grads_v2[0][:valid_count].float()).all())
        self.assertLess(
            _rel_err(grads_v2[0][:valid_count], grads_v1[0][:valid_count]), 2e-2
        )
        # dw1, dw3, dw2
        for g_v2, g_v1 in zip(grads_v2[1:4], grads_v1[1:4]):
            self.assertTrue(torch.isfinite(g_v2.float()).all())
            self.assertLess(_rel_err(g_v2, g_v1), 2e-2)
            for idx, sz in enumerate(valid_sizes):
                if sz == 0:
                    torch.testing.assert_close(
                        g_v2[idx].cpu(),
                        torch.zeros_like(g_v2[idx].cpu()),
                        rtol=0,
                        atol=0,
                    )
        if with_row_scale:
            self.assertTrue(torch.isfinite(grads_v2[4].float()).all())
            torch.testing.assert_close(
                grads_v2[4][valid_count:].cpu(),
                torch.zeros(m - valid_count, dtype=torch.float32),
                rtol=0,
                atol=0,
            )
            self.assertLess(
                _rel_err(grads_v2[4][:valid_count], grads_v1[4][:valid_count]),
                2e-2,
            )

    def test_fp8_gmm_v2_all_zero_group_sizes_stays_finite(self):
        torch.manual_seed(32)
        m, k, n = 256, 256, 256
        lhs = torch.full((m, k), float("nan"), dtype=torch.bfloat16)
        rhs = torch.randn(4, k, n, dtype=torch.bfloat16) * 0.05
        dout = torch.full((m, n), float("nan"), dtype=torch.bfloat16)
        sizes = torch.zeros(4, dtype=torch.int32)
        dev = self.accelerator_device

        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d,
            rhs_d,
            sizes.to(dev),
            fwd_tiling=(0, 0, 0),
            dlhs_tiling=(0, 0, 0),
            drhs_tiling=(0, 0, 0),
            use_gmm_v2=True,
        )
        _, drhs = torch.autograd.grad(out, (lhs_d, rhs_d), dout.to(dev))
        self.assertTrue(torch.isfinite(drhs.float()).all())
        torch.testing.assert_close(
            drhs.cpu(), torch.zeros_like(rhs), rtol=0, atol=0
        )


    @parameterized.parameters(torch.float8_e4m3fn, torch.float8_e5m2)
    def test_quantize_tokens_rowwise_on_device_matches_cpu(self, fp8_dtype):
        """The device quantizer (a JAX op on TPU) matches the CPU formula.

        Rows come back in ``fp8_dtype``: e4m3 for tokens, e5m2 for gradients
        (e.g. an all-gathered dY). Scales match to an FP32 ulp and every FP8
        code to one step, in case the device rounds ``amax / fmax`` or
        ``x / scale`` differently; off TPU both sides run the same code.
        """
        torch.manual_seed(5)
        decades = torch.logspace(-3, 3, 64).unsqueeze(-1)
        x = (torch.randn(64, 512) * decades).to(torch.bfloat16)
        x[3] = 0  # An all-zero row gets the floored scale.
        want_q, want_scale = fp8_esm.quantize_tokens_rowwise(x, fp8_dtype)
        got_q, got_scale = fp8_esm.quantize_tokens_rowwise(
            x.to(self.accelerator_device), fp8_dtype
        )
        self.assertEqual(got_q.dtype, fp8_dtype)
        self.assertEqual(tuple(got_q.shape), (64, 512))
        self.assertEqual(tuple(got_scale.shape), (64,))
        torch.testing.assert_close(
            got_scale.cpu(), want_scale, rtol=2.4e-7, atol=0
        )
        got_codes = got_q.cpu().view(torch.uint8).int()
        want_codes = want_q.view(torch.uint8).int()
        self.assertLessEqual(int((got_codes - want_codes).abs().max()), 1)
        self.assertTrue(bool((got_codes[3] == 0).all()))



class Fp8FusedLhsTileInfoTest(absltest.TestCase):
    """Pure-logic tests for `_fused_lhs_tile_info` VMEM headroom planning."""

    def test_fused_lhs_tile_info_leaves_vmem_headroom(self):
        fake_tpu7x = types.SimpleNamespace(
            generation=7,
            vmem_capacity_bytes=64 << 20,
            num_lanes=128,
            mxu_column_size=256,
            is_matmul_supported=lambda a, b: True,
        )
        req = tokamax_gmm_v2.TilingRequest(
            dims=tokamax_gmm_v2.Dimensions(
                size_m=262144,
                size_k=7168,
                size_n=4096,
                size_group=8,
                size_lhs_group=1,
                size_lhs_sublane=8,
            ),
            lhs_cfgs=tokamax_gmm_v2.InputConfigs(
                dtype=jnp.dtype(jnp.bfloat16),
                quant_dtype=jnp.dtype(jnp.float8_e4m3fn),
                quant_block_size=512,
                has_bias=False,
                has_scale=False,
                is_transposed=False,
            ),
            rhs_cfgs=tokamax_gmm_v2.InputConfigs(
                dtype=jnp.dtype(jnp.float8_e4m3fn),
                quant_dtype=None,
                quant_block_size=7168,
                has_bias=False,
                has_scale=True,
                is_transposed=False,
            ),
            vmem_limit_bytes=int(0.9 * (64 << 20)),
        )
        with mock.patch.object(
            tokamax_gmm_v2.pltpu, "get_tpu_info", return_value=fake_tpu7x
        ):
            tiles = fp8_esm._fused_lhs_tile_info(req)
        self.assertEqual((tiles.tile_m, tiles.tile_k, tiles.tile_n), (256, 7168, 2048))
        self.assertEqual(tiles.lhs_buffer_count, 2)

if __name__ == "__main__":
    absltest.main()
