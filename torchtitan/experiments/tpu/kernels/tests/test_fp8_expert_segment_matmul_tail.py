"""CPU (Pallas interpret) tests: FP8 expert GEMMs with rows past the routed count.

Under expert parallelism the expert buffer has a static row count, and its
rows past ``sum(group_sizes)`` hold stale data (or NaN, as torch_tpu fills
``new_empty``). These tests put NaN there and check that no routed row's
output, no dInput row inside the groups, no weight gradient and no routing
weight gradient sees it. The reference is the layout the FP8 experts used
before: zero rows, given to the last group. Zero rows add exactly nothing, so
most comparisons are bit-exact.
"""

import contextlib

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul as fp8

_SIZES = [37, 0, 200, 63]  # 300 routed rows: a partly routed tile, empty tiles.
_ROWS = 512
_TILE = (128, 0, 0)


def _data(k=128, n=256, seed=0):
  keys = jax.random.split(jax.random.key(seed), 4)
  valid = sum(_SIZES)
  lhs = jax.random.normal(keys[0], (valid, k), jnp.float32).astype(jnp.bfloat16)
  dout = jax.random.normal(keys[1], (valid, n), jnp.float32).astype(jnp.bfloat16)
  rhs = jax.random.normal(keys[2], (len(_SIZES), k, n), jnp.float32).astype(
      jnp.bfloat16
  )
  scale = jax.random.uniform(keys[3], (valid,), jnp.float32, 0.05, 1.0)
  return lhs, dout, rhs, scale


def _with_tail(rows, value):
  tail = jnp.full((_ROWS - rows.shape[0], *rows.shape[1:]), value, rows.dtype)
  return jnp.concatenate([rows, tail])


def _grown_sizes():
  return jnp.array(_SIZES[:-1] + [_SIZES[-1] + _ROWS - sum(_SIZES)], jnp.int32)


@contextlib.contextmanager
def _tpu_target():
  """Lets the Mosaic TPU kernels lower for interpret mode off TPU."""
  if jax.default_backend() == "tpu":
    yield
    return
  device = jax.sharding.AbstractDevice(
      device_kind="TPU7x", num_cores=1, platform="tpu"
  )
  with jax.sharding.use_abstract_mesh(
      jax.sharding.AbstractMesh((), (), abstract_device=device)
  ):
    yield


def _bits(x):
  return np.asarray(jax.lax.bitcast_convert_type(x, jnp.uint16 if x.dtype.itemsize == 2 else jnp.uint32))


class Fp8RowsPastRoutedCountTest(parameterized.TestCase):

  def assert_bit_exact(self, actual, expected, name):
    self.assertTrue(bool(jnp.isfinite(actual).all()), f"{name} has non-finite values")
    np.testing.assert_array_equal(_bits(actual), _bits(expected), err_msg=name)

  def _gmm(self, lhs, dout, rhs, sizes):
    with _tpu_target():
      return self._gmm_impl(lhs, dout, rhs, sizes)

  def _gmm_impl(self, lhs, dout, rhs, sizes):
    lhs_q, lhs_scale, rhs_q, rhs_scale = fp8.quantize_operands(lhs, rhs)
    out = fp8.fp8_gmm_fwd_quantized(
        lhs_q, lhs_scale, rhs_q, rhs_scale, sizes, _TILE, lhs.dtype,
        interpret=True,
    )
    dlhs, drhs = fp8.fp8_gmm_bwd_quantized(
        dout, lhs_q, lhs_scale, rhs_q, rhs_scale, sizes, _TILE, _TILE,
        rhs.dtype, interpret=True,
    )
    return out, dlhs, drhs

  def test_gmm_ignores_a_nan_tail(self):
    lhs, dout, rhs, _ = _data()
    valid = sum(_SIZES)
    got = self._gmm(
        _with_tail(lhs, jnp.nan), _with_tail(dout, jnp.nan), rhs,
        jnp.array(_SIZES, jnp.int32),
    )
    want = self._gmm(
        _with_tail(lhs, 0), _with_tail(dout, 0), rhs, _grown_sizes()
    )
    self.assert_bit_exact(got[0][:valid], want[0][:valid], "out")
    self.assert_bit_exact(got[1][:valid], want[1][:valid], "dlhs")
    self.assert_bit_exact(got[2], want[2], "drhs")

  def test_a_large_stale_row_leaves_every_dweight_unchanged(self):
    # Without the mask, dW's per-column scale over tokens would include the
    # tail: one large stale row changes every expert's dW, not just its own.
    lhs, dout, rhs, _ = _data()
    big = _with_tail(lhs, 0).at[-1].set(1e4)
    clean = self._gmm(_with_tail(lhs, 0), _with_tail(dout, 1.0), rhs,
                      jnp.array(_SIZES, jnp.int32))
    stale = self._gmm(big, _with_tail(dout, 1.0), rhs,
                      jnp.array(_SIZES, jnp.int32))
    self.assert_bit_exact(stale[2], clean[2], "drhs")

  @parameterized.parameters(jnp.nan, jnp.inf)
  def test_dweight_dout_masks_a_bad_tail_scale(self, bad):
    # Checks the masked dY directly: through the whole GEMM a NaN tail is also
    # hidden on CPU by max skipping NaN and by the TGMM masking rows outside
    # the groups, so only TPU would catch a missing mask there.
    _, dout, _, _ = _data()
    valid = sum(_SIZES)
    routed = fp8._routed_rows(_ROWS, jnp.array(_SIZES, jnp.int32))
    dout_f32 = _with_tail(dout.astype(jnp.float32), 0.0)
    good_scale = jax.random.uniform(
        jax.random.key(5), (_ROWS, 1), jnp.float32, 0.05, 1.0
    )
    bad_scale = good_scale.at[valid:].set(bad)
    q, scale = fp8._quantize_dweight_dout(dout_f32, bad_scale, routed)
    want_q, want_scale = fp8._quantize_dweight_dout(
        dout_f32, good_scale, routed
    )
    q32 = q.astype(jnp.float32)
    self.assertTrue(bool(jnp.isfinite(q32).all()), "dY has non-finite rows")
    self.assertTrue(bool(jnp.isfinite(scale).all()), "dY scale is non-finite")
    self.assertEqual(float(jnp.abs(q32[valid:]).max()), 0.0)
    np.testing.assert_array_equal(
        np.asarray(q32), np.asarray(want_q.astype(jnp.float32))
    )
    np.testing.assert_array_equal(np.asarray(scale), np.asarray(want_scale))

  @parameterized.parameters(False, True)
  def test_swiglu_w2_with_row_scale_ignores_a_nan_tail(self, fused):
    k, f = 128, 128
    keys = jax.random.split(jax.random.key(1), 3)
    valid = sum(_SIZES)
    gate_up = jax.random.normal(keys[0], (valid, 2 * f), jnp.float32).astype(
        jnp.bfloat16
    )
    w2 = jax.random.normal(keys[1], (len(_SIZES), f, k), jnp.float32).astype(
        jnp.bfloat16
    )
    dout = jax.random.normal(keys[2], (valid, k), jnp.float32).astype(
        jnp.bfloat16
    )
    _, _, _, scale = _data()
    rhs_q, rhs_scale = fp8._quantize(w2, fp8.FWD_DTYPE, axis=(0, 1))
    rhs_scale = rhs_scale.reshape(1, -1)

    def run(tail, sizes):
      with _tpu_target():
        return run_impl(tail, sizes)

    def run_impl(tail, sizes):
      gu, s, dy = _with_tail(gate_up, tail), _with_tail(scale, tail), _with_tail(dout, tail)
      out, h_q, h_scale = fp8.swiglu_rs_w2_fwd(
          gu, s, rhs_q, rhs_scale, sizes, _TILE, fused, interpret=True
      )
      d_gu, ds, dw = fp8.swiglu_rs_w2_bwd(
          dy, gu, s, h_q, h_scale, fp8._to_i8(rhs_q), rhs_scale, sizes,
          _TILE, _TILE, fused, interpret=True,
      )
      return out, d_gu, ds, dw

    got = run(jnp.nan, jnp.array(_SIZES, jnp.int32))
    want = run(0.0, _grown_sizes())
    self.assert_bit_exact(got[0][:valid], want[0][:valid], "out")
    self.assert_bit_exact(got[1][:valid], want[1][:valid], "d_gate_up")
    self.assert_bit_exact(got[2][:valid], want[2][:valid], "d_row_scale")
    self.assertEqual(float(jnp.abs(got[2][valid:]).max()), 0.0)
    self.assert_bit_exact(got[3], want[3], "dw2")

  @parameterized.parameters(False, True)
  def test_row_scale_math(self, fused):
    f = 128
    gate_up = jax.random.normal(jax.random.key(2), (256, 2 * f), jnp.float32)
    gate_up = gate_up.astype(jnp.bfloat16)
    d_hidden = jax.random.normal(jax.random.key(3), (256, f), jnp.float32)
    d_hidden = d_hidden.astype(jnp.bfloat16)
    s = jax.random.uniform(jax.random.key(4), (256,), jnp.float32, 0.05, 1.0)

    # A unit scale is the plain SwiGLU quantization, bit for bit.
    q1, sc1 = fp8.swiglu_rs_quantize(gate_up, jnp.ones_like(s), fused, interpret=True)
    q0, sc0 = fp8.swiglu_quantize(gate_up, fused, interpret=True)
    np.testing.assert_array_equal(np.asarray(q1.astype(jnp.float32)), np.asarray(q0.astype(jnp.float32)))
    np.testing.assert_array_equal(np.asarray(sc1), np.asarray(sc0), err_msg="unit scale")

    # Dequantized hidden is silu(gate) * up * s to e4m3 precision.
    q, sc = fp8.swiglu_rs_quantize(gate_up, s, fused, interpret=True)
    want = fp8._swiglu_f32(gate_up) * s[:, None]
    deq = np.asarray(q.astype(jnp.float32) * sc)
    want = np.asarray(want)
    row_amax = np.abs(want).max(axis=1, keepdims=True)
    # e4m3 keeps 3 mantissa bits (2^-4 relative); values far below the row's
    # amax may flush toward its smallest step.
    bound = 2.0**-4 * np.abs(want) + 2.0**-9 * row_amax
    self.assertTrue(
        bool((np.abs(deq - want) <= bound).all()),
        f"dequantized hidden off by up to {np.max(np.abs(deq - want) - bound)}",
    )

    # Gradients against autodiff of the FP32 math.
    def ref(gu, ss):
      return jnp.sum(fp8._swiglu_f32(gu) * ss[:, None] * d_hidden.astype(jnp.float32))

    want_dgu, want_ds = jax.grad(ref, argnums=(0, 1))(gate_up.astype(jnp.float32), s)
    d_gu, ds = fp8.swiglu_rs_grad(gate_up, d_hidden, s, fused, interpret=True)
    np.testing.assert_allclose(
        np.asarray(ds[:, 0]), np.asarray(want_ds), rtol=1e-4, atol=1e-3,
        err_msg="d_row_scale",
    )
    np.testing.assert_allclose(
        np.asarray(d_gu.astype(jnp.float32)), np.asarray(want_dgu), rtol=2e-2,
        atol=2e-2, err_msg="d_gate_up",
    )

  def test_pre_lhs_matches_plain_bit_identically(self):
    """Quantizing tokens before gather + paired_gmm_fwd_pre_lhs is 0-ULP identical."""
    valid = sum(_SIZES)
    k_dim, n_dim = 128, 128
    lhs = jax.random.normal(jax.random.key(10), (_ROWS, k_dim), jnp.float32).astype(
        jnp.bfloat16
    )
    w1 = (
        jax.random.normal(jax.random.key(11), (len(_SIZES), k_dim, n_dim), jnp.float32).astype(
            jnp.bfloat16
        )
        * 0.1
    )
    w3 = (
        jax.random.normal(jax.random.key(12), (len(_SIZES), k_dim, n_dim), jnp.float32).astype(
            jnp.bfloat16
        )
        * 0.1
    )
    dy = jax.random.normal(jax.random.key(13), (_ROWS, 2 * n_dim), jnp.float32).astype(
        jnp.bfloat16
    )
    sizes = jnp.array(_SIZES, jnp.int32)

    # Pre-quantize tokens row-wise (as before RoE AG), with stale NaNs in tail.
    lhs_dirty = lhs.at[valid:].set(jnp.nan)
    lhs_q, lhs_scale = fp8._quantize(lhs_dirty, fp8.FWD_DTYPE, axis=1)
    dy_dirty = dy.at[valid:].set(jnp.nan)

    with _tpu_target():
      out_pre, rhs_q_i8, rhs_scale = fp8.paired_gmm_fwd_pre_lhs(
          lhs_q, lhs_scale.reshape(-1), w1, w3, sizes, _TILE, jnp.bfloat16,
          interpret=True,
      )
      dlhs_pre, drhs_pre = fp8.fp8_gmm_bwd_quantized(
          dy_dirty, lhs_q, lhs_scale, fp8._from_i8(rhs_q_i8), rhs_scale,
          sizes, _TILE, _TILE, jnp.bfloat16, interpret=True,
      )
      rhs = jnp.concatenate([w1, w3], axis=-1)
      out_ref = fp8.fp8_gmm_fwd(lhs_dirty, rhs, sizes, _TILE, interpret=True)
      dlhs_ref, drhs_ref = fp8.fp8_gmm_bwd(
          dy_dirty, lhs_dirty, rhs, sizes, _TILE, _TILE, interpret=True
      )

    self.assert_bit_exact(out_pre[:valid], out_ref[:valid], "out_pre")
    self.assert_bit_exact(dlhs_pre[:valid], dlhs_ref[:valid], "dlhs_pre")
    self.assert_bit_exact(drhs_pre, drhs_ref, "drhs_pre")


class ClampV1DrhsTkTest(absltest.TestCase):
  """CPU tests for `_clamp_v1_drhs_tk` subchannel_iters clamping."""

  def test_no_clamp_when_below_2m(self):
    self.assertEqual(fp8._clamp_v1_drhs_tk(256, 1024, 256), 256)
    self.assertEqual(fp8._clamp_v1_drhs_tk(511, 1024, 256), 511)

  def test_clamps_to_largest_128_divisor_below_2m(self):
    # M=256 -> limit=511 -> candidates 384 (skip), 256 (divides 1024).
    self.assertEqual(fp8._clamp_v1_drhs_tk(1024, 1024, 256), 256)
    # M=512 -> limit=1023 -> 896 = 7 * 128 divides D=7168.
    self.assertEqual(fp8._clamp_v1_drhs_tk(2048, 7168, 512), 896)

  def test_fallback_when_no_128_divisor_fits(self):
    # K=300 has no 128-multiple divisor -> falls back to 128-aligned <= limit.
    self.assertEqual(fp8._clamp_v1_drhs_tk(512, 300, 200), 384)

  def test_fallback_when_limit_below_128(self):
    # M <= 64 -> limit < 128 -> aligned == 0 -> returns max(1, m_rows).
    self.assertEqual(fp8._clamp_v1_drhs_tk(256, 1024, 32), 32)
    self.assertEqual(fp8._clamp_v1_drhs_tk(256, 1024, 64), 64)
    self.assertEqual(fp8._clamp_v1_drhs_tk(128, 1024, 0), 1)


if __name__ == "__main__":
  absltest.main()
