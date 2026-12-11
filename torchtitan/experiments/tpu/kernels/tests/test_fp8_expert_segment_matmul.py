"""Accelerator tests for the FP8 expert grouped matmuls."""

import contextlib

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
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

    def test_stale_nan_tail_rows_do_not_poison_grads(self):
        # Under EP (Ring-of-Experts with roe_zero_pad_tail=False, capped/drop
        # buffers) or M-tile padding, rows past sum(group_sizes) can hold stale
        # garbage (including NaN/Inf/huge floats). Neither the valid outputs nor
        # any weight gradient may be affected.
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

    def test_padding_mask_tail_stays_finite(self):
        # At EP=1 with padding_mask_T, padded tokens route to a sentinel expert
        # leaving sum(group_sizes) < M and zero dout on tail rows while v1 GMM
        # leaves gate_up[valid_count:] uninitialized.
        torch.manual_seed(12)
        valid_sizes = (64, 0, 128, 64)  # sum = 256 < M = 512
        valid_count = sum(valid_sizes)
        m, f, d = 512, 256, 256
        gu = torch.randn(m, 2 * f, dtype=torch.bfloat16)
        gu[valid_count:] = float("nan")
        w2 = torch.randn(len(valid_sizes), f, d, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, d, dtype=torch.bfloat16)
        dout[valid_count:] = 0.0
        sizes = torch.tensor(valid_sizes, dtype=torch.int32)
        dev = self.accelerator_device

        gu_d, w2_d = self._to_dev(gu, w2, grad=True)
        out = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            gu_d, w2_d, sizes.to(dev), **_TILINGS
        )
        d_gu, d_w2 = torch.autograd.grad(out, (gu_d, w2_d), dout.to(dev))
        self.assertTrue(torch.isfinite(out[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(d_gu[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(d_w2.float()).all())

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
        # trip tokamax v1 tgmm's subchannel_iters != 1 check.
        lhs, rhs, dout, sizes = self._operands(
            k=1024, n=256, group_sizes=(0, 64, 64, 128)
        )
        lhs_d, rhs_d = self._to_dev(lhs, rhs, grad=True)
        dev = self.accelerator_device
        out = fp8_esm.fp8_segment_matmul_pallas_2d(
            lhs_d,
            rhs_d,
            sizes.to(dev),
            fwd_tiling=(128, 0, 0),
            dlhs_tiling=(128, 0, 0),
            drhs_tiling=(128, 1024, 0),
        )
        dlhs, drhs = torch.autograd.grad(out, (lhs_d, rhs_d), dout.to(dev))
        self.assertTrue(torch.isfinite(dlhs.float()).all())
        self.assertTrue(torch.isfinite(drhs.float()).all())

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

    @parameterized.parameters(False, True)
    def test_fp8_gmm_v2_matches_v1_and_reference(self, with_row_scale):
        # Full gmm_v2 / tgmm_v2 FP8 path with auto-tiling (0, 0, 0), prequantized
        # weights, optional row_scale, and stale NaN tail rows.
        torch.manual_seed(31)
        valid_sizes = (0, 73, 41, 98, 0, 44)  # sum = 256, M = 512
        valid_count = sum(valid_sizes)
        m, k, f, d = 512, 256, 256, 256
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
                dict(
                    fwd_tiling=(0, 0, 0),
                    dlhs_tiling=(0, 0, 0),
                    drhs_tiling=(0, 0, 0),
                )
                if use_gmm_v2
                else _TILINGS
            )
            gu = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
                x,
                a,
                b,
                s,
                split=False,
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

    @parameterized.parameters(False, True)
    def test_fused_w13_single_weight_matches_paired(self, use_gmm_v2):
        # Single-weight fused W13 (`fp8_segment_matmul_pallas_2d` with
        # pre-quantized rhs_q/rhs_scale) must match the paired W1/W3 op
        # identically on forward and gradients without jnp.split on dWeight.
        torch.manual_seed(41)
        lhs, w1, _, sizes = self._operands(k=256, n=256)
        _, w3, _, _ = self._operands(k=256, n=256)
        w3 = w3.flip(0) * 0.7
        dout = torch.randn(lhs.shape[0], 512, dtype=torch.bfloat16)
        dev = self.accelerator_device
        tilings = (
            dict(
                fwd_tiling=(0, 0, 0),
                dlhs_tiling=(0, 0, 0),
                drhs_tiling=(0, 0, 0),
            )
            if use_gmm_v2
            else _TILINGS
        )

        # Paired reference.
        x_p, a_p, b_p = self._to_dev(lhs, w1, w3, grad=True)
        s = sizes.to(dev)
        q13_p, s13_p = fp8_esm.prequantize_weight_shard(
            torch.cat([a_p, b_p], dim=-1), lambda t: t
        )
        out_p = fp8_esm.fp8_paired_segment_matmul_pallas_2d(
            x_p,
            a_p,
            b_p,
            s,
            split=False,
            rhs_q=q13_p,
            rhs_scale=s13_p,
            use_gmm_v2=use_gmm_v2,
            **tilings,
        )
        dx_p, da_p, db_p = torch.autograd.grad(
            out_p, (x_p, a_p, b_p), dout.to(dev)
        )

        # Fused single-weight W13.
        w13 = torch.cat([w1, w3], dim=-1)
        x_f, w13_f = self._to_dev(lhs, w13, grad=True)
        q13_f, s13_f = fp8_esm.prequantize_weight_shard(w13_f, lambda t: t)
        out_f = fp8_esm.fp8_segment_matmul_pallas_2d(
            x_f,
            w13_f,
            s,
            rhs_q=q13_f,
            rhs_scale=s13_f,
            use_gmm_v2=use_gmm_v2,
            **tilings,
        )
        dx_f, dw13_f = torch.autograd.grad(out_f, (x_f, w13_f), dout.to(dev))

        torch.testing.assert_close(out_f.cpu(), out_p.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(dx_f.cpu(), dx_p.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(
            dw13_f.cpu(),
            torch.cat([da_p.cpu(), db_p.cpu()], dim=-1),
            rtol=0,
            atol=0,
        )

    def test_fp8_moe_mlp_matches_separate_ops_with_nan_tail(self):
        # Merged `fp8_moe_mlp_pallas_2d` (using dynamic-grid Pallas backward
        # quantization and fused `swiglu_grad_scaled_and_quant`) must match the
        # separate W13 + SwiGLU-W2 path on valid rows and keep all outputs and
        # gradients finite when padding tail rows contain NaNs.
        torch.manual_seed(47)
        m, k, f = 512, 256, 256
        valid_sizes = (90, 0, 140, 117)  # 347 active rows (unaligned partial tile)
        valid_count = sum(valid_sizes)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        w13 = torch.randn(4, k, 2 * f, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(4, f, k, dtype=torch.bfloat16) * 0.05
        dout = torch.randn(m, k, dtype=torch.bfloat16)
        row_scale = torch.randn(m, dtype=torch.float32) * 0.5
        # Poison tail rows past sum(group_sizes) with NaNs.
        lhs_dirty = lhs.clone()
        lhs_dirty[valid_count:] = float("nan")
        dout_dirty = dout.clone()
        dout_dirty[valid_count:] = float("nan")
        row_scale[valid_count:] = 0.0
        sizes = torch.tensor(valid_sizes, dtype=torch.int32)
        dev = self.accelerator_device
        auto_tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0))

        # Reference: separate v1 ops (XLA backward quant path, clean tail zeros).
        lhs_clean = lhs.clone()
        lhs_clean[valid_count:] = 0.0
        dout_clean = dout.clone()
        dout_clean[valid_count:] = 0.0
        x_r, w13_r, w2_r, rs_r = self._to_dev(
            lhs_clean, w13, w2, row_scale, grad=True
        )
        s = sizes.to(dev)
        q13_r, s13_r = fp8_esm.prequantize_weight_shard(w13_r, lambda t: t)
        q2_r, s2_r = fp8_esm.prequantize_weight_shard(w2_r, lambda t: t)
        gu_r = fp8_esm.fp8_segment_matmul_pallas_2d(
            x_r,
            w13_r,
            s,
            rhs_q=q13_r,
            rhs_scale=s13_r,
            use_gmm_v2=False,
            **_TILINGS,
        )
        out_r = fp8_esm.fp8_swiglu_segment_matmul_pallas_2d(
            gu_r,
            w2_r,
            s,
            rhs_q=q2_r,
            rhs_scale=s2_r,
            row_scale=rs_r,
            use_gmm_v2=False,
            **_TILINGS,
        )
        dx_r, dw13_r, dw2_r, drs_r = torch.autograd.grad(
            out_r, (x_r, w13_r, w2_r, rs_r), dout_clean.to(dev)
        )

        # Merged fp8_moe_mlp_pallas_2d on NaN-tail inputs.
        x_m, w13_m, w2_m, rs_m = self._to_dev(
            lhs_dirty, w13, w2, row_scale, grad=True
        )
        q13_m, s13_m = fp8_esm.prequantize_weight_shard(w13_m, lambda t: t)
        q2_m, s2_m = fp8_esm.prequantize_weight_shard(w2_m, lambda t: t)
        out_m = fp8_esm.fp8_moe_mlp_pallas_2d(
            x_m,
            w13_m,
            w2_m,
            s,
            rs_m,
            w13_tilings=auto_tilings,
            w2_tilings=auto_tilings,
            w13_q=q13_m,
            w13_scale=s13_m,
            w2_q=q2_m,
            w2_scale=s2_m,
            fused_lhs_quant=False,
        )
        dx_m, dw13_m, dw2_m, drs_m = torch.autograd.grad(
            out_m, (x_m, w13_m, w2_m, rs_m), dout_dirty.to(dev)
        )

        self.assertTrue(torch.isfinite(out_m[:valid_count].float()).all())
        self.assertLess(_rel_err(out_m[:valid_count], out_r[:valid_count]), 2e-2)
        self.assertTrue(torch.isfinite(dx_m[:valid_count].float()).all())
        self.assertLess(_rel_err(dx_m[:valid_count], dx_r[:valid_count]), 2e-2)
        self.assertTrue(torch.isfinite(dw13_m.float()).all())
        self.assertLess(_rel_err(dw13_m, dw13_r), 2e-2)
        self.assertTrue(torch.isfinite(dw2_m.float()).all())
        self.assertLess(_rel_err(dw2_m, dw2_r), 2e-2)
        self.assertTrue(torch.isfinite(drs_m.float()).all())
        torch.testing.assert_close(
            drs_m[valid_count:].cpu(),
            torch.zeros(m - valid_count, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        self.assertLess(_rel_err(drs_m[:valid_count], drs_r[:valid_count]), 2e-2)
        # Zero-token expert receives exact zero weight gradients.
        torch.testing.assert_close(
            dw13_m[1].cpu(), torch.zeros_like(dw13_m[1].cpu()), rtol=0, atol=0
        )
        torch.testing.assert_close(
            dw2_m[1].cpu(), torch.zeros_like(dw2_m[1].cpu()), rtol=0, atol=0
        )

    def test_fp8_moe_mlp_dsv3_production_shapes_vmem_and_nan_tail(self):
        # Verify dynamic-grid Pallas backward quantization (_quantize_bwd_operands_pallas
        # at D=7168 and swiglu_grad_scaled_and_quant at 2F=4096) compiles within
        # TPU VMEM and produces finite, accurate gradients at DeepSeek-V3 671B dims.
        torch.manual_seed(53)
        m, k, f = 4096, 7168, 2048
        valid_sizes = (913, 0, 1125, 709)  # 2747 active rows across partial tiles
        valid_count = sum(valid_sizes)
        dev = self.accelerator_device
        lhs = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        w13 = (
            torch.randn(4, k, 2 * f, dtype=torch.bfloat16, device=dev) * 0.02
        ).requires_grad_(True)
        w2 = (
            torch.randn(4, f, k, dtype=torch.bfloat16, device=dev) * 0.02
        ).requires_grad_(True)
        dout = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        row_scale = torch.randn(m, dtype=torch.float32, device=dev) * 0.5
        lhs[valid_count:] = float("nan")
        dout[valid_count:] = float("nan")
        row_scale[valid_count:] = 0.0
        lhs = lhs.detach().requires_grad_(True)
        row_scale = row_scale.detach().requires_grad_(True)
        sizes = torch.tensor(valid_sizes, dtype=torch.int32, device=dev)
        auto_tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0))

        q13, s13 = fp8_esm.prequantize_weight_shard(w13, lambda t: t)
        q2, s2 = fp8_esm.prequantize_weight_shard(w2, lambda t: t)
        out = fp8_esm.fp8_moe_mlp_pallas_2d(
            lhs,
            w13,
            w2,
            sizes,
            row_scale,
            w13_tilings=auto_tilings,
            w2_tilings=auto_tilings,
            w13_q=q13,
            w13_scale=s13,
            w2_q=q2,
            w2_scale=s2,
            fused_lhs_quant=False,
        )
        dx, dw13, dw2, drs = torch.autograd.grad(out, (lhs, w13, w2, row_scale), dout)

        self.assertTrue(torch.isfinite(out[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(dx[:valid_count].float()).all())
        self.assertTrue(torch.isfinite(dw13.float()).all())
        self.assertTrue(torch.isfinite(dw2.float()).all())
        self.assertTrue(torch.isfinite(drs.float()).all())
        self.assertGreater(out[:valid_count].float().norm().item(), 0.0)
        self.assertGreater(dw13[0].float().norm().item(), 0.0)
        self.assertGreater(dw2[0].float().norm().item(), 0.0)
        torch.testing.assert_close(
            drs[valid_count:].cpu(),
            torch.zeros(m - valid_count, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            dw13[1].cpu(), torch.zeros_like(dw13[1].cpu()), rtol=0, atol=0
        )
        torch.testing.assert_close(
            dw2[1].cpu(), torch.zeros_like(dw2[1].cpu()), rtol=0, atol=0
        )

    def test_fp8_moe_mlp_bwd_orders_grad_x_before_weight_tgmms(self):
        # `_fp8_moe_mlp_bwd_impl` must gate both weight-gradient `tgmm_v2`s
        # behind `grad_x` via `optimization_barrier` so EP backward combine
        # `reduce_scatter(grad_x)` launches immediately instead of stalling
        # behind W2/W13 weight-gradient GEMMs.
        m, k, f, g = 512, 256, 256, 4
        tiling = (0, 0, 0)
        args = (
            jax.ShapeDtypeStruct((m, k), jnp.bfloat16),
            jax.ShapeDtypeStruct((m, k), jnp.int8),
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
            jax.ShapeDtypeStruct((m, 2 * f), jnp.bfloat16),
            jax.ShapeDtypeStruct((m,), jnp.float32),
            jax.ShapeDtypeStruct((m, f), jnp.int8),
            jax.ShapeDtypeStruct((m, 1), jnp.float32),
            jax.ShapeDtypeStruct((g, k, 2 * f), jnp.int8),
            jax.ShapeDtypeStruct((1, 2 * f), jnp.float32),
            jax.ShapeDtypeStruct((g, f, k), jnp.int8),
            jax.ShapeDtypeStruct((1, k), jnp.float32),
            jax.ShapeDtypeStruct((g,), jnp.int32),
        )
        jaxpr = jax.make_jaxpr(
            lambda *xs: fp8_esm._fp8_moe_mlp_bwd_impl(
                *xs, tiling, tiling, tiling, tiling, dx_first_barrier=True
            )
        )(*args).jaxpr

        barrier_idxs = [
            i
            for i, eqn in enumerate(jaxpr.eqns)
            if eqn.primitive.name == "optimization_barrier"
        ]
        dlhs_idxs = [
            i
            for i, eqn in enumerate(jaxpr.eqns)
            if "fp8_moe_gmm_v2_dlhs" in str(eqn.source_info.name_stack)
        ]
        drhs_idxs = [
            i
            for i, eqn in enumerate(jaxpr.eqns)
            if "fp8_moe_tgmm_v2_drhs" in str(eqn.source_info.name_stack)
        ]
        self.assertLen(barrier_idxs, 1)
        self.assertNotEmpty(dlhs_idxs)
        self.assertNotEmpty(drhs_idxs)
        barrier_idx = barrier_idxs[0]
        self.assertLess(max(dlhs_idxs), barrier_idx)
        self.assertGreater(min(drhs_idxs), barrier_idx)

        # When disabled (EP=1), omit the barrier so FSDP dW RS is not delayed.
        jaxpr_ep1 = jax.make_jaxpr(
            lambda *xs: fp8_esm._fp8_moe_mlp_bwd_impl(
                *xs, tiling, tiling, tiling, tiling, dx_first_barrier=False
            )
        )(*args).jaxpr
        self.assertEmpty(
            [
                eqn
                for eqn in jaxpr_ep1.eqns
                if eqn.primitive.name == "optimization_barrier"
            ]
        )

    @parameterized.named_parameters(
        ("zero_valid", (0, 0, 0, 0)),
        ("sub_tile", (7, 0, 0, 0)),
        ("exact_tile", (128, 0, 0, 0)),
        ("cross_tile", (91, 0, 145, 37)),
        ("all_valid", (128, 128, 128, 128)),
    )
    def test_quantize_rows_and_vmem_scratch_bwd_quant_nan_tail(
        self, valid_sizes
    ):
        # Verify `_quantize_rows_pallas` and the VMEM-scratch `col_amax`
        # backward quantizers (`_quantize_bwd_operands_pallas` and
        # `swiglu_grad_scaled_and_quant`) match XLA references across edge
        # valid counts including valid==0 and NaN-poisoned stale tails.
        m, d, f = 512, 256, 256
        valid = sum(valid_sizes)
        key = jax.random.PRNGKey(61)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        x = jax.random.normal(k1, (m, d), dtype=jnp.bfloat16)
        dout = jax.random.normal(k2, (m, d), dtype=jnp.bfloat16)
        gate_up = jax.random.normal(k3, (m, 2 * f), dtype=jnp.bfloat16)
        d_hidden = jax.random.normal(k4, (m, f), dtype=jnp.bfloat16)
        row_scale = jax.random.uniform(k5, (m,), dtype=jnp.float32) + 0.1
        w2_scale = jnp.ones((1, d), dtype=jnp.float32) * 0.25
        w13_scale = jnp.ones((1, 2 * f), dtype=jnp.float32) * 0.25
        gs = jnp.array(valid_sizes, dtype=jnp.int32)

        mask_m = jnp.arange(m) < valid
        x_dirty = jnp.where(mask_m[:, None], x, jnp.nan)
        dout_dirty = jnp.where(mask_m[:, None], dout, jnp.nan)
        gu_dirty = jnp.where(mask_m[:, None], gate_up, jnp.nan)
        dh_dirty = jnp.where(mask_m[:, None], d_hidden, jnp.nan)
        rs_dirty = jnp.where(mask_m, row_scale, jnp.nan)

        x_q, x_s = jax.jit(fp8_esm._quantize_rows_pallas)(x_dirty, gs)
        x_clean = jnp.where(mask_m[:, None], x.astype(jnp.float32), 0.0)
        x_q_ref, x_s_ref = jax.jit(
            lambda t: fp8_esm._quantize(t, fp8_esm.FWD_DTYPE, axis=1)
        )(x_clean)
        if valid > 0:
            self.assertTrue(bool(jnp.isfinite(x_q[:valid].astype(jnp.float32)).all()))
            self.assertTrue(bool(jnp.isfinite(x_s[:valid]).all()))
            np.testing.assert_allclose(
                np.asarray(x_s[:valid]),
                np.asarray(x_s_ref[:valid]),
                rtol=1e-5,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(x_q[:valid].astype(jnp.float32)),
                np.asarray(x_q_ref[:valid].astype(jnp.float32)),
                rtol=0,
                atol=0,
            )

        x_s_dirty = jnp.where(mask_m[:, None], x_s_ref, jnp.nan)
        dlhs_q, dlhs_s, drhs_q, drhs_s = jax.jit(
            fp8_esm._quantize_bwd_operands_pallas
        )(dout_dirty, x_s_dirty, w2_scale, gs)
        dlhs_q_r, dlhs_s_r, drhs_q_r, drhs_s_r = jax.jit(
            lambda d_, ls_, rs_, g_: fp8_esm._quantize_bwd_dout(
                d_, ls_, rs_, g_, use_gmm_v2=False, interpret=False
            )
        )(dout_dirty, x_s_dirty, w2_scale, gs)
        self.assertTrue(bool(jnp.isfinite(drhs_s).all()))
        np.testing.assert_allclose(
            np.asarray(drhs_s), np.asarray(drhs_s_r), rtol=1e-4, atol=1e-5
        )
        if valid > 0:
            np.testing.assert_allclose(
                np.asarray(dlhs_s[:valid]),
                np.asarray(dlhs_s_r[:valid]),
                rtol=1e-4,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(drhs_q[:valid].astype(jnp.float32)),
                np.asarray(drhs_q_r[:valid].astype(jnp.float32)),
                rtol=1e-2,
                atol=1e-2,
            )

        d_rs, w13_dlhs_q, w13_dlhs_s, w13_drhs_q, w13_drhs_s = jax.jit(
            fp8_esm.swiglu_grad_scaled_and_quant
        )(gu_dirty, dh_dirty, rs_dirty, w13_scale, x_s_dirty, gs)
        self.assertTrue(bool(jnp.isfinite(d_rs).all()))
        self.assertTrue(bool(jnp.isfinite(w13_drhs_s).all()))
        if valid < m:
            np.testing.assert_array_equal(
                np.asarray(d_rs[valid:]),
                np.zeros(m - valid, dtype=np.float32),
            )
        if valid > 0:
            self.assertTrue(
                bool(jnp.isfinite(w13_dlhs_q[:valid].astype(jnp.float32)).all())
            )
            self.assertTrue(
                bool(jnp.isfinite(w13_drhs_q[:valid].astype(jnp.float32)).all())
            )
            self.assertTrue(bool(jnp.isfinite(w13_dlhs_s[:valid]).all()))

    def test_fp8_moe_mlp_fused_w13_fwd_parity_and_nan_tail(self):
        # Verify opt-in `fused_w13_fwd=True` (`gmm_v2_fusible` W13 + SiLU +
        # row_scale on pre-quantized 1-byte `x_q` + fused-lhs W2) matches the
        # unfused FP8 MLP within FP8 tolerance and handles NaN stale tails.
        torch.manual_seed(62)
        m, k, f = 512, 256, 256
        valid_sizes = (117, 0, 189, 82)  # 388 active rows, 124 stale tail
        valid_count = sum(valid_sizes)
        lhs = torch.randn(m, k, dtype=torch.bfloat16)
        w13 = torch.randn(4, k, 2 * f, dtype=torch.bfloat16) * 0.05
        w2 = torch.randn(4, f, k, dtype=torch.bfloat16) * 0.05
        row_scale = torch.rand(m, dtype=torch.float32) + 0.1
        dout = torch.randn(m, k, dtype=torch.bfloat16)
        lhs_dirty = lhs.clone()
        dout_dirty = dout.clone()
        lhs_dirty[valid_count:] = float("nan")
        dout_dirty[valid_count:] = float("nan")
        dev = self.accelerator_device
        sizes = torch.tensor(valid_sizes, dtype=torch.int32, device=dev)
        auto_tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0))

        x_ref, w13_ref, w2_ref, rs_ref = self._to_dev(
            lhs, w13, w2, row_scale, grad=True
        )
        q13_r, s13_r = fp8_esm.prequantize_weight_shard(w13_ref, lambda t: t)
        q2_r, s2_r = fp8_esm.prequantize_weight_shard(w2_ref, lambda t: t)
        out_r = fp8_esm.fp8_moe_mlp_pallas_2d(
            x_ref,
            w13_ref,
            w2_ref,
            sizes,
            rs_ref,
            w13_tilings=auto_tilings,
            w2_tilings=auto_tilings,
            w13_q=q13_r,
            w13_scale=s13_r,
            w2_q=q2_r,
            w2_scale=s2_r,
            fused_lhs_quant=False,
            fused_w13_fwd=False,
        )
        dx_r, dw13_r, dw2_r, drs_r = torch.autograd.grad(
            out_r, (x_ref, w13_ref, w2_ref, rs_ref), dout.to(dev)
        )

        x_f, w13_f, w2_f, rs_f = self._to_dev(
            lhs_dirty, w13, w2, row_scale, grad=True
        )
        q13_f, s13_f = fp8_esm.prequantize_weight_shard(w13_f, lambda t: t)
        q2_f, s2_f = fp8_esm.prequantize_weight_shard(w2_f, lambda t: t)
        out_f = fp8_esm.fp8_moe_mlp_pallas_2d(
            x_f,
            w13_f,
            w2_f,
            sizes,
            rs_f,
            w13_tilings=auto_tilings,
            w2_tilings=auto_tilings,
            w13_q=q13_f,
            w13_scale=s13_f,
            w2_q=q2_f,
            w2_scale=s2_f,
            fused_lhs_quant=False,
            fused_w13_fwd=True,
        )
        dx_f, dw13_f, dw2_f, drs_f = torch.autograd.grad(
            out_f, (x_f, w13_f, w2_f, rs_f), dout_dirty.to(dev)
        )

        for name, got, want in (
            ("out", out_f[:valid_count], out_r[:valid_count]),
            ("dx", dx_f[:valid_count], dx_r[:valid_count]),
            ("dw13", dw13_f, dw13_r),
            ("dw2", dw2_f, dw2_r),
            ("drs", drs_f[:valid_count], drs_r[:valid_count]),
        ):
            self.assertTrue(torch.isfinite(got.float()).all(), name)
            self.assertLess(_rel_err(got, want), 3e-2, name)
        torch.testing.assert_close(
            drs_f[valid_count:].cpu(),
            torch.zeros(m - valid_count, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            dw13_f[1].cpu(), torch.zeros_like(dw13_f[1].cpu()), rtol=0, atol=0
        )
        torch.testing.assert_close(
            dw2_f[1].cpu(), torch.zeros_like(dw2_f[1].cpu()), rtol=0, atol=0
        )

    @parameterized.parameters(2, 4, 8)
    def test_fp8_moe_mlp_bwd_partial_sum_multi_chunk_parity(self, num_chunks):
        # Verify `tgmm_v2(..., partial_sum=...)` chained across 2/4/8 chunks
        # (including empty experts) matches separate per-chunk FP32 accumulation.
        m, k, f, g = 256, 256, 256, 4
        tiling = (0, 0, 0)
        key = jax.random.PRNGKey(70 + num_chunks)
        k_w13, k_w2, key = jax.random.split(key, 3)
        w13 = jax.random.normal(k_w13, (g, k, 2 * f), jnp.bfloat16) * 0.04
        w2 = jax.random.normal(k_w2, (g, f, k), jnp.bfloat16) * 0.04
        w13_q, w13_s = fp8_esm._quantize(w13, fp8_esm.FWD_DTYPE, axis=(0, 1))
        w2_q, w2_s = fp8_esm._quantize(w2, fp8_esm.FWD_DTYPE, axis=(0, 1))
        w13_q_i8, w13_s = fp8_esm._to_i8(w13_q), w13_s.reshape(1, -1)
        w2_q_i8, w2_s = fp8_esm._to_i8(w2_q), w2_s.reshape(1, -1)

        dw13_fp32 = jnp.zeros((g, k, 2 * f), jnp.float32)
        dw2_fp32 = jnp.zeros((g, f, k), jnp.float32)
        dw13_psum = None
        dw2_psum = None

        run_fused_bwd = jax.jit(
            lambda dout_, xq_, xs_, rs_, gs_, acc13_, acc2_: (
                fp8_esm._fp8_moe_mlp_fused_bwd_impl(
                    dout_,
                    xq_,
                    xs_,
                    rs_,
                    w13_q_i8,
                    w13_s,
                    w2_q_i8,
                    w2_s,
                    gs_,
                    tiling,
                    tiling,
                    tiling,
                    tiling,
                    tiling,
                    dw13_accum=acc13_,
                    dw2_accum=acc2_,
                )
            )
        )

        for c in range(num_chunks):
            key, k1, k2, k3 = jax.random.split(key, 4)
            x = jax.random.normal(k1, (m, k), jnp.bfloat16)
            dout = jax.random.normal(k2, (m, k), jnp.bfloat16)
            rs = jax.random.uniform(k3, (m,), jnp.float32) + 0.1
            # Alternate empty experts across chunks so partial_sum must preserve
            # prior chunks' values for zero-row experts.
            gs = (
                jnp.array([64, 0, 96, 32], dtype=jnp.int32)
                if c % 2 == 0
                else jnp.array([0, 80, 48, 0], dtype=jnp.int32)
            )
            xq, xs = jax.jit(fp8_esm._quantize_rows_pallas)(x, gs)
            xq_i8 = fp8_esm._to_i8(xq)

            _, dw13_c, dw2_c, _ = run_fused_bwd(
                dout, xq_i8, xs, rs, gs, None, None
            )
            dw13_fp32 = dw13_fp32 + dw13_c.astype(jnp.float32)
            dw2_fp32 = dw2_fp32 + dw2_c.astype(jnp.float32)

            _, dw13_psum, dw2_psum, _ = run_fused_bwd(
                dout, xq_i8, xs, rs, gs, dw13_psum, dw2_psum
            )

        assert dw13_psum is not None and dw2_psum is not None
        dw13_ref = dw13_fp32.astype(jnp.bfloat16)
        dw2_ref = dw2_fp32.astype(jnp.bfloat16)
        err13 = float(
            jnp.linalg.norm((dw13_psum - dw13_ref).astype(jnp.float32))
            / jnp.linalg.norm(dw13_ref.astype(jnp.float32))
        )
        err2 = float(
            jnp.linalg.norm((dw2_psum - dw2_ref).astype(jnp.float32))
            / jnp.linalg.norm(dw2_ref.astype(jnp.float32))
        )
        self.assertLess(err13, 2e-2)
        self.assertLess(err2, 2e-2)

    def test_fp8_moe_mlp_dsv3_tuned_tiles_and_partial_sum_vmem(self):
        # Verify production DeepSeek-V3 671B (D=7168, F=2048) tuned TPU7x tiles
        # (`tm=768, bucket_base=256` on gmm_v2; `tm=512, bucket_base=256` on
        # tgmm_v2 WITH in-place `partial_sum`) compile within TPU VMEM and
        # produce finite, accurate outputs/gradients.
        m, k, f, g = 2048, 7168, 2048, 4
        w13_tilings = (
            (768, 3584, 2048),
            (768, 2048, 3584),
            (512, 1792, 2048),
        )
        w2_tilings = (
            (768, 2048, 3584),
            (768, 3584, 2048),
            (512, 1024, 3584),
        )
        # Verify tile resolution (`bucket_base=256` on tm=768 gmm_v2 + half-N
        # `fuse_act`, `bucket_base=128` on tm=512 tgmm_v2).
        t_fwd_fused = fp8_esm._v2_tile_info(
            w13_tilings[0], m, k, 2 * f, fuse_act=True
        )
        self.assertIsNotNone(t_fwd_fused)
        self.assertEqual(
            (
                t_fwd_fused.tile_m,
                t_fwd_fused.tile_k,
                t_fwd_fused.tile_n,
                t_fwd_fused.bucket_base,
            ),
            (768, 3584, 1024, 256),
        )
        t_drhs = fp8_esm._v2_tile_info(w13_tilings[2], m, k, 2 * f)
        self.assertIsNotNone(t_drhs)
        self.assertEqual(t_drhs.bucket_base, 128)

        key = jax.random.PRNGKey(81)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        x = jax.random.normal(k1, (m, k), jnp.bfloat16)
        w13 = jax.random.normal(k2, (g, k, 2 * f), jnp.bfloat16) * 0.02
        w2 = jax.random.normal(k3, (g, f, k), jnp.bfloat16) * 0.02
        dout = jax.random.normal(k4, (m, k), jnp.bfloat16)
        rs = jax.random.uniform(k5, (m,), jnp.float32) + 0.1
        gs = jnp.array([513, 0, 641, 297], dtype=jnp.int32)
        valid = int(jnp.sum(gs))
        w13_q, w13_s = fp8_esm._quantize(w13, fp8_esm.FWD_DTYPE, axis=(0, 1))
        w2_q, w2_s = fp8_esm._quantize(w2, fp8_esm.FWD_DTYPE, axis=(0, 1))
        w13_q_i8, w13_s = fp8_esm._to_i8(w13_q), w13_s.reshape(1, -1)
        w2_q_i8, w2_s = fp8_esm._to_i8(w2_q), w2_s.reshape(1, -1)

        # Only run the 57.6 MiB TPU7x tiles on TPU7x+; on v6e (32 MiB VMEM),
        # fall back to auto-tiling while still exercising fused fwd + partial_sum.
        tpu_gen = getattr(pltpu.get_tpu_info(), "generation", 0)
        if not (isinstance(tpu_gen, int) and tpu_gen >= 7):
            w13_tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0))
            w2_tilings = ((0, 0, 0), (0, 0, 0), (0, 0, 0))

        @jax.jit
        def fwd_and_accum_bwd(x_in, dout_in, rs_in, gs_in, acc13_in, acc2_in):
            xq, xs = fp8_esm._quantize_rows_pallas(x_in, gs_in)
            hidden = fp8_esm._fp8_w13_silu_scaled_fused(
                xq,
                xs,
                w13_q,
                w13_s,
                gs_in,
                rs_in,
                w13_tilings[0],
                x_in.dtype,
            )
            if fp8_esm.has_fp8_mxu():
                out = fp8_esm.fp8_gmm_fwd_fused_lhs(
                    hidden,
                    w2_q,
                    w2_s,
                    gs_in,
                    x_in.dtype,
                    tiling=w2_tilings[0],
                )
            else:
                hq, hs = fp8_esm._quantize_rows_pallas(hidden, gs_in)
                out = fp8_esm.fp8_gmm_fwd_quantized(
                    hq,
                    hs,
                    w2_q,
                    w2_s,
                    gs_in,
                    w2_tilings[0],
                    x_in.dtype,
                    use_gmm_v2=True,
                )
            dx, dw13, dw2, drs = fp8_esm._fp8_moe_mlp_fused_bwd_impl(
                dout_in,
                fp8_esm._to_i8(xq),
                xs,
                rs_in,
                w13_q_i8,
                w13_s,
                w2_q_i8,
                w2_s,
                gs_in,
                w13_tilings[0],
                w13_tilings[1],
                w13_tilings[2],
                w2_tilings[1],
                w2_tilings[2],
                dw13_accum=acc13_in,
                dw2_accum=acc2_in,
            )
            return out, dx, dw13, dw2, drs

        acc13 = jnp.ones((g, k, 2 * f), jnp.bfloat16) * 0.5
        acc2 = jnp.ones((g, f, k), jnp.bfloat16) * 0.5
        out, dx, dw13, dw2, drs = fwd_and_accum_bwd(
            x, dout, rs, gs, acc13, acc2
        )
        self.assertTrue(bool(jnp.isfinite(out[:valid].astype(jnp.float32)).all()))
        self.assertTrue(bool(jnp.isfinite(dx[:valid].astype(jnp.float32)).all()))
        self.assertTrue(bool(jnp.isfinite(dw13.astype(jnp.float32)).all()))
        self.assertTrue(bool(jnp.isfinite(dw2.astype(jnp.float32)).all()))
        self.assertTrue(bool(jnp.isfinite(drs).all()))
        # Empty expert 1 must preserve its partial_sum (0.5) unchanged.
        np.testing.assert_allclose(
            np.asarray(dw13[1].astype(jnp.float32)),
            np.full((k, 2 * f), 0.5, dtype=np.float32),
            rtol=0,
            atol=0,
        )
        np.testing.assert_allclose(
            np.asarray(dw2[1].astype(jnp.float32)),
            np.full((f, k), 0.5, dtype=np.float32),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    absltest.main()
