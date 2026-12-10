"""CPU (Pallas interpret) tests: FP8 expert GEMMs with rows past the routed count.

Under expert parallelism the expert buffer has a static row count, and its
rows past ``sum(group_sizes)`` hold stale data (or NaN, as torch_tpu fills
``new_empty``). These tests put NaN there and check that no routed row's
output, no dInput row inside the groups, and no weight gradient sees it. The reference is the layout the FP8 experts used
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


if __name__ == "__main__":
  absltest.main()
