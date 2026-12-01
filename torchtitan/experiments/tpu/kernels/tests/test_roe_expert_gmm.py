# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Parity tests for the 3D-layout Ring-of-Experts expert GMMs.

The kernels (``roe_expert_gmm``) must match the 2D path the experts run today:
``ragged_gather_tc`` into a sorted ``[cap, D]`` buffer, the paired W1/W3 GMM,
SwiGLU x row weight in XLA, the W2 GMM and the combine gather-reduce, and in
backward MegaBlox's W2 dInput and TGMM, XLA's fused SwiGLU backward, the
paired dInput and the paired dWeight. On TPU they must match bit for bit; in
interpret mode (CPU) they are checked against FP32 references.
"""

import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm as megablox_gmm
from jax.experimental.pallas.ops.tpu.megablox.gmm import tgmm as megablox_tgmm
import ml_dtypes
import numpy as np
from torchtitan.experiments.tpu.kernels import paired_segment_matmul as psm
from torchtitan.experiments.tpu.kernels import ragged_gather_tc as rgt
from torchtitan.experiments.tpu.kernels import roe_expert_gmm as reg
from torchtitan.experiments.tpu.kernels import swiglu_numerics as sn

_BF16 = ml_dtypes.bfloat16


def _on_tpu() -> bool:
  try:
    return jax.devices()[0].platform == "tpu"
  except RuntimeError:
    return False


def _routing(rng, *, g_tokens, top_k, num_experts, ep_size, rank, mode):
  """This rank's Ring-of-Experts routing for ``g_tokens`` all-gathered tokens."""
  local_e = num_experts // ep_size
  if mode == "skewed":
    probs = rng.dirichlet(np.full(num_experts, 0.2))
  else:
    probs = np.full(num_experts, 1.0 / num_experts)
  if mode == "empty":
    probs[rank * local_e : rank * local_e + local_e : 3] = 0.0
    probs /= probs.sum()
  ids = np.stack([
      rng.choice(num_experts, top_k, replace=False, p=probs)
      for _ in range(g_tokens)
  ]).astype(np.int32)
  flat = ids.reshape(-1)
  slot_order = np.argsort(flat, kind="stable").astype(np.int32)
  sorted_e = flat[slot_order]
  offsets = np.searchsorted(sorted_e, np.arange(num_experts + 1), side="left")
  start = int(offsets[rank * local_e])
  end = int(offsets[(rank + 1) * local_e])
  group_sizes = np.diff(offsets[rank * local_e : (rank + 1) * local_e + 1])
  token_ids_sorted = (slot_order // top_k).astype(np.int32)
  return dict(
      token_ids_sorted=token_ids_sorted,
      start=start,
      count=end - start,
      group_sizes=group_sizes.astype(np.int32),
      local_e=local_e,
  )


def _problem(mode, *, g_tokens, d_dim, f_dim, num_experts, ep_size, top_k,
             tile_m, seed=0):
  rng = np.random.default_rng(seed)
  rt = _routing(
      rng,
      g_tokens=g_tokens,
      top_k=top_k,
      num_experts=num_experts,
      ep_size=ep_size,
      rank=0,
      mode=mode,
  )
  cap = -(-(g_tokens * top_k) // tile_m) * tile_m
  count, local_e = rt["count"], rt["local_e"]
  k = jax.random.split(jax.random.key(seed), 6)
  bf = jnp.bfloat16
  x2d = (jax.random.normal(k[0], (g_tokens, d_dim)) * 0.5).astype(bf)
  w1 = (jax.random.normal(k[1], (local_e, d_dim, f_dim)) / np.sqrt(d_dim)).astype(bf)
  w3 = (jax.random.normal(k[2], (local_e, d_dim, f_dim)) / np.sqrt(d_dim)).astype(bf)
  w2 = (jax.random.normal(k[3], (local_e, f_dim, d_dim)) / np.sqrt(f_dim)).astype(bf)
  row_scale = jnp.where(
      jnp.arange(cap) < count,
      jax.random.uniform(k[4], (cap,), jnp.float32, 0.05, 1.0),
      0.0,
  )
  grad2d = (jax.random.normal(k[5], (g_tokens, d_dim)) * 0.5).astype(bf)
  start = rt["start"]
  toks = rt["token_ids_sorted"][start : start + count]
  return dict(
      rt=rt,
      cap=cap,
      count=count,
      toks=toks,
      x2d=x2d,
      x3d=x2d.reshape(g_tokens, d_dim // 128, 128),
      grad2d=grad2d,
      grad3d=grad2d.reshape(g_tokens, d_dim // 128, 128),
      w1=w1,
      w2=w2,
      w3=w3,
      row_scale=row_scale,
      token_ids=jnp.asarray(rt["token_ids_sorted"]),
      start_count=jnp.asarray([start, count], jnp.int32),
      group_sizes=jnp.asarray(rt["group_sizes"]),
  )


def _sorted_rows(x2d, toks, cap):
  """The 2D path's expert-sorted ``[cap, D]`` buffer (zero past ``count``)."""
  return jnp.zeros((cap, x2d.shape[1]), x2d.dtype).at[: len(toks)].set(x2d[toks])


# --- The 2D path's SwiGLU, op for op as the compiled PyTorch graph has it ---


def _swiglu_fwd_2d(gate, up, row_scale):
  g = gate.astype(jnp.float32)
  silu = (g / (jnp.exp(-g) + 1.0)).astype(jnp.bfloat16)
  return ((silu * up).astype(jnp.float32) * row_scale[:, None]).astype(
      jnp.bfloat16
  )


def _swiglu_bwd_2d(dh, gate, up, row_scale):
  """XLA's fused SwiGLU backward (dgate, d_row_scale, hidden) and dup."""
  dh32 = dh.astype(jnp.float32)
  w = row_scale[:, None]
  t = (dh32 * w).astype(jnp.bfloat16)
  g = gate.astype(jnp.float32)
  den = jnp.exp(-g) + 1.0
  sig = 1.0 / den
  dgate = ((t * up).astype(jnp.float32) * (sig * (g * (1.0 - sig) + 1.0))).astype(
      jnp.bfloat16
  )
  silu = (g / den).astype(jnp.bfloat16)
  p = (silu * up).astype(jnp.float32)
  d_row_scale = jnp.sum(dh32 * p, axis=1)
  hidden = (p * w).astype(jnp.bfloat16)
  dup = t * silu
  return dgate, dup, d_row_scale, hidden


@functools.cache
def _xla_rounds_per_op() -> bool:
  """Whether this device's XLA keeps the 2D-path SwiGLU's bf16 roundings."""
  k1, k2 = jax.random.split(jax.random.key(1))
  g = (jax.random.normal(k1, (512, 1024)) * 2.0).astype(jnp.bfloat16)
  u = (jax.random.normal(k2, (512, 1024)) * 2.0).astype(jnp.bfloat16)
  w = jnp.full((512,), 0.37, jnp.float32)
  compiled = np.asarray(jax.jit(_swiglu_fwd_2d)(g, u, w), np.float32)
  # Eager dispatch runs op by op, so every rounding happens.
  per_op = np.asarray(
      sn.swiglu_scaled_reference(g, u, w, per_op_rounding=True), np.float32
  )
  once = np.asarray(
      jax.jit(
          functools.partial(sn.swiglu_scaled_reference, per_op_rounding=False)
      )(g, u, w),
      np.float32,
  )
  if np.array_equal(compiled, once):
    return False
  if np.array_equal(compiled, per_op):
    return True
  raise AssertionError("XLA's fused SwiGLU matches neither rounding mode")


def _host_rb(x):
  return np.asarray(x, np.float32).astype(_BF16).astype(np.float32)


def _host_swiglu(dh, gate, up, row_scale, per_op_rounding):
  """Host (NumPy) SwiGLU forward and backward with explicit roundings.

  The FP32 ``exp``-based pieces come from the device so that only the
  roundings are under test.
  """
  silu32, dsilu = jax.jit(
      lambda g: (
          g / (jnp.exp(-g) + 1.0),
          (1.0 / (jnp.exp(-g) + 1.0))
          * (g * (1.0 - 1.0 / (jnp.exp(-g) + 1.0)) + 1.0),
      )
  )(jnp.asarray(gate, jnp.float32))
  silu32, dsilu = np.asarray(silu32), np.asarray(dsilu)
  u = np.asarray(up, np.float32)
  d = np.asarray(dh, np.float32)
  w = np.asarray(row_scale, np.float32)[:, None]
  if per_op_rounding:
    t = _host_rb(d * w)
    dgate = _host_rb(_host_rb(t * u) * dsilu)
    silu = _host_rb(silu32)
    p = _host_rb(silu * u)
  else:
    t = d * w
    dgate = _host_rb(t * u * dsilu)
    silu = silu32
    p = silu * u
  return dict(
      hidden=_host_rb(p * w),
      dgate=dgate,
      dup=_host_rb(t * silu),
      d_row_scale=np.sum(d.astype(np.float64) * p, axis=1),
  )


def _assert_close_bf16(actual, desired):
  """Close to bf16 precision: CPU matmuls round differently than the reference.

  Within 3 bf16 ulps, or 2^-6 of the largest value (outputs near zero carry
  the inputs' few-ulp differences through the dot). An indexing, relayout or
  masking error shows up as an O(1) difference.
  """
  a = np.asarray(actual, np.float32)
  d = np.asarray(desired, np.float32)
  np.testing.assert_allclose(
      a, d, rtol=3 * 2.0**-7, atol=2.0**-6 * float(np.abs(d).max())
  )


def _bits_equal(test, name, actual, desired):
  a = np.asarray(actual, np.float32)
  d = np.asarray(desired, np.float32)
  bad = int(np.sum(a != d))
  test.assertEqual(
      bad,
      0,
      f"{name}: {bad} of {a.size} elements differ, max abs diff"
      f" {float(np.max(np.abs(a - d))) if bad else 0.0}",
  )


_TPU_CASE = dict(
    g_tokens=1024, d_dim=2048, f_dim=256, num_experts=32, ep_size=4, top_k=4,
    tile_m=256,
)
_INTERPRET_CASE = dict(
    g_tokens=128, d_dim=1024, f_dim=128, num_experts=8, ep_size=2, top_k=2,
    tile_m=128,
)


class RoeExpertGmmTest(parameterized.TestCase):

  def _forward(self, pb, *, tile_m, interpret, per_op_rounding):
    hidden = reg.w13_gather_swiglu(
        pb["x3d"], pb["token_ids"], pb["start_count"], pb["group_sizes"],
        pb["w1"], pb["w3"], pb["row_scale"], cap=pb["cap"], tile_m=tile_m,
        per_op_rounding=per_op_rounding, interpret=interpret,
    )
    out3d = reg.w2_gmm_out3d(
        hidden, pb["w2"], pb["group_sizes"], tile_m=tile_m, interpret=interpret
    )
    return hidden, out3d

  def _backward(self, pb, *, tile_m, tile_k, interpret, per_op_rounding):
    gate, up = reg.w13_gather_swiglu(
        pb["x3d"], pb["token_ids"], pb["start_count"], pb["group_sizes"],
        pb["w1"], pb["w3"], pb["row_scale"], cap=pb["cap"], tile_m=tile_m,
        emit_hidden=False, emit_gate_up=True, interpret=interpret,
    )
    dgate, dup, hidden, d_rs = reg.w2_dgrad_swiglu_bwd(
        pb["grad3d"], pb["token_ids"], pb["start_count"], pb["group_sizes"],
        pb["w2"], gate, up, pb["row_scale"], tile_m=tile_m,
        per_op_rounding=per_op_rounding, interpret=interpret,
    )
    dw2 = reg.w2_tgmm_gather(
        hidden, pb["grad3d"], pb["token_ids"], pb["start_count"],
        pb["group_sizes"], tile_m=tile_m, interpret=interpret,
    )
    dx3d = reg.dinput_out3d(
        dgate, dup, pb["w1"], pb["w3"], pb["group_sizes"], tile_m=tile_m,
        interpret=interpret,
    )
    dw1, dw3 = reg.w13_tgmm_gather(
        pb["x3d"], pb["token_ids"], pb["start_count"], pb["group_sizes"],
        dgate, dup, tile_m=tile_m, tile_k=tile_k, interpret=interpret,
    )
    return dict(
        gate=gate, up=up, dgate=dgate, dup=dup, hidden=hidden,
        d_row_scale=d_rs[:, 0], dw1=dw1, dw2=dw2, dw3=dw3, dx3d=dx3d,
    )

  # --- TPU: bit for bit against the 2D path's own kernels ----------------

  @parameterized.parameters("random", "skewed", "empty")
  def test_tpu_forward_matches_2d_path(self, mode):
    if not _on_tpu():
      self.skipTest("Runs the TPU kernels.")
    tile_m = _TPU_CASE["tile_m"]
    pb = _problem(mode, **_TPU_CASE)
    cap, count, gs = pb["cap"], pb["count"], pb["group_sizes"]
    hidden, out3d = self._forward(
        pb, tile_m=tile_m, interpret=False,
        per_op_rounding=_xla_rounds_per_op(),
    )
    rows = _sorted_rows(pb["x2d"], pb["toks"], cap)
    gate, up = psm._paired_forward(rows, pb["w1"], pb["w3"], gs, tile_m=tile_m)  # pylint: disable=protected-access
    ref_hidden = jax.jit(_swiglu_fwd_2d)(gate, up, pb["row_scale"])
    ref_out = megablox_gmm(
        jnp.zeros_like(gate).at[:count].set(ref_hidden[:count]),
        pb["w2"],
        gs,
        preferred_element_type=jnp.bfloat16,
        tiling=(tile_m, pb["w2"].shape[1], pb["w2"].shape[2]),
    )
    d_dim = pb["x2d"].shape[1]
    _bits_equal(self, "hidden", hidden[:count], ref_hidden[:count])
    _bits_equal(
        self, "W2 out", out3d[:count].reshape(count, d_dim), ref_out[:count]
    )
    # The combine gather-reduce reads the 3D W2 output directly.
    top_k = _TPU_CASE["top_k"]
    g_tokens = pb["x2d"].shape[0]
    meta = rgt.ragged_gather_reduce_tc_metadata(
        pb["token_ids"],
        jnp.int32(pb["rt"]["start"]),
        jnp.int32(count),
        top_k=top_k,
        block_size=rgt.safe_reduce_block_size(d_dim, 2, top_k, 896),
        num_out_tokens=g_tokens,
        packed_sort=True,
    )
    combined = rgt.ragged_gather_reduce_tc(
        out3d, meta, num_out_tokens=g_tokens, top_k=top_k, weights=None
    )
    ref_combined = rgt.ragged_gather_reduce_tc(
        rgt._repack_2d_to_3d_valid_tc(ref_out, jnp.int32(count)),  # pylint: disable=protected-access
        meta,
        num_out_tokens=g_tokens,
        top_k=top_k,
        weights=None,
    )
    _bits_equal(self, "combine", combined, ref_combined)

  @parameterized.parameters(("random", 2048), ("skewed", 1024), ("empty", 2048))
  def test_tpu_backward_matches_2d_path(self, mode, tile_k):
    if not _on_tpu():
      self.skipTest("Runs the TPU kernels.")
    tile_m = _TPU_CASE["tile_m"]
    pb = _problem(mode, **_TPU_CASE)
    cap, count, gs = pb["cap"], pb["count"], pb["group_sizes"]
    d_dim, f_dim = pb["w1"].shape[1:]
    got = self._backward(
        pb, tile_m=tile_m, tile_k=tile_k, interpret=False,
        per_op_rounding=_xla_rounds_per_op(),
    )
    # The 2D path: sorted token and gradient rows, MegaBlox W2 dInput, XLA's
    # fused SwiGLU backward, MegaBlox dW2, the paired dInput and dWeight
    # (its K tile at 1024, as in the recipes).
    rows = _sorted_rows(pb["x2d"], pb["toks"], cap)
    grad_rows = _sorted_rows(pb["grad2d"], pb["toks"], cap)
    gate, up = psm._paired_forward(rows, pb["w1"], pb["w3"], gs, tile_m=tile_m)  # pylint: disable=protected-access
    dh = megablox_gmm(
        grad_rows, pb["w2"], gs, preferred_element_type=jnp.bfloat16,
        tiling=(tile_m, d_dim, f_dim), transpose_rhs=True,
    )
    dgate, dup, d_rs, hidden = jax.jit(_swiglu_bwd_2d)(
        dh, gate, up, pb["row_scale"]
    )
    dw2 = megablox_tgmm(
        jnp.swapaxes(hidden, 0, 1), grad_rows, gs,
        preferred_element_type=jnp.bfloat16, tiling=(tile_m, f_dim, d_dim),
    )
    dx = psm._dinput(dgate, dup, pb["w1"], pb["w3"], gs, tile_m=tile_m)  # pylint: disable=protected-access
    dw1, dw3 = psm._paired_dweight(  # pylint: disable=protected-access
        rows, dgate, dup, gs, tile_m=tile_m, tile_k=1024
    )
    v = slice(0, count)
    for name, a, d in (
        ("gate", got["gate"][v], gate[v]),
        ("up", got["up"][v], up[v]),
        ("dgate", got["dgate"][v], dgate[v]),
        ("dup", got["dup"][v], dup[v]),
        ("hidden", got["hidden"][v], hidden[v]),
        ("dW2", got["dw2"], dw2),
        ("dInput", got["dx3d"][v].reshape(count, d_dim), dx[v]),
        ("dW1", got["dw1"], dw1),
        ("dW3", got["dw3"], dw3),
        ("d_row_scale", got["d_row_scale"][v], d_rs[v]),
    ):
      with self.subTest(name):
        _bits_equal(self, name, a, d)

  @parameterized.parameters(False, True)
  def test_tpu_swiglu_epilogues_round_as_specified(self, per_op_rounding):
    """Both rounding modes against host evaluations with explicit roundings."""
    if not _on_tpu():
      self.skipTest("Runs the TPU kernels.")
    tile_m = _TPU_CASE["tile_m"]
    pb = _problem("random", **_TPU_CASE)
    cap, count = pb["cap"], pb["count"]
    d_dim, f_dim = pb["w1"].shape[1:]
    hidden, _ = self._forward(
        pb, tile_m=tile_m, interpret=False, per_op_rounding=per_op_rounding
    )
    got = self._backward(
        pb, tile_m=tile_m, tile_k=2048, interpret=False,
        per_op_rounding=per_op_rounding,
    )
    v = slice(0, count)
    fwd = _host_swiglu(
        np.zeros((count, f_dim), np.float32), got["gate"][v], got["up"][v],
        pb["row_scale"][v], per_op_rounding,
    )
    _bits_equal(self, "forward hidden", hidden[v], fwd["hidden"])
    # The epilogue's dInput rows, as the 2D path's W2 dInput computes them.
    grad_rows = _sorted_rows(pb["grad2d"], pb["toks"], cap)
    dh = megablox_gmm(
        grad_rows, pb["w2"], pb["group_sizes"],
        preferred_element_type=jnp.bfloat16, tiling=(tile_m, d_dim, f_dim),
        transpose_rhs=True,
    )
    bwd = _host_swiglu(
        dh[v], got["gate"][v], got["up"][v], pb["row_scale"][v],
        per_op_rounding,
    )
    for name in ("dgate", "dup", "hidden"):
      with self.subTest(name):
        _bits_equal(self, name, got[name][v], bwd[name])
    np.testing.assert_allclose(
        np.asarray(got["d_row_scale"][v], np.float64),
        bwd["d_row_scale"],
        rtol=1e-5,
        atol=1e-5 * float(np.abs(bwd["d_row_scale"]).max()),
    )

  # --- Interpret mode (CPU): against FP32 references ---------------------

  @parameterized.parameters("random", "empty")
  def test_interpret_forward(self, mode):
    tile_m = _INTERPRET_CASE["tile_m"]
    pb = _problem(mode, **_INTERPRET_CASE)
    count, toks = pb["count"], pb["toks"]
    hidden, out3d = self._forward(
        pb, tile_m=tile_m, interpret=True, per_op_rounding=False
    )
    e_of_row = np.repeat(np.arange(pb["rt"]["local_e"]), pb["rt"]["group_sizes"])
    hi, f32 = jax.lax.Precision.HIGHEST, jnp.float32
    r32 = pb["x2d"][toks].astype(f32)
    gate = jnp.einsum("rd,rdf->rf", r32, pb["w1"][e_of_row].astype(f32),
                      precision=hi).astype(jnp.bfloat16)
    up = jnp.einsum("rd,rdf->rf", r32, pb["w3"][e_of_row].astype(f32),
                    precision=hi).astype(jnp.bfloat16)
    ref_hidden = sn.swiglu_scaled_reference(gate, up, pb["row_scale"][:count])
    ref_out = jnp.einsum("rf,rfd->rd", ref_hidden.astype(f32),
                         pb["w2"][e_of_row].astype(f32), precision=hi)
    self.assertEqual(hidden.shape, (pb["cap"], gate.shape[1]))
    _assert_close_bf16(hidden[:count], ref_hidden)
    _assert_close_bf16(
        out3d[:count].reshape(count, -1), ref_out.astype(jnp.bfloat16)
    )

  @parameterized.parameters("random", "empty")
  def test_interpret_backward(self, mode):
    tile_m = _INTERPRET_CASE["tile_m"]
    pb = _problem(mode, **_INTERPRET_CASE)
    count, toks = pb["count"], pb["toks"]
    got = self._backward(
        pb, tile_m=tile_m, tile_k=1024, interpret=True, per_op_rounding=False
    )
    local_e = pb["rt"]["local_e"]
    e_of_row = np.repeat(np.arange(local_e), pb["rt"]["group_sizes"])
    hi, f32 = jax.lax.Precision.HIGHEST, jnp.float32
    x = pb["x2d"][toks].astype(f32)
    dy = pb["grad2d"][toks].astype(f32)
    w1, w2, w3 = (pb[n][e_of_row].astype(f32) for n in ("w1", "w2", "w3"))
    v = slice(0, count)
    _assert_close_bf16(
        got["gate"][v], jnp.einsum("rd,rdf->rf", x, w1, precision=hi)
    )
    dh = jnp.einsum("rd,rfd->rf", dy, w2, precision=hi).astype(jnp.bfloat16)
    dgate, dup, d_rs, hidden = sn.swiglu_scaled_bwd_reference(
        dh, got["gate"][v], got["up"][v], pb["row_scale"][v]
    )
    _assert_close_bf16(got["dgate"][v], dgate)
    _assert_close_bf16(got["dup"][v], dup)
    _assert_close_bf16(got["hidden"][v], hidden)
    np.testing.assert_allclose(
        np.asarray(got["d_row_scale"][v]), np.asarray(d_rs),
        rtol=2e-2, atol=2e-2 * float(np.abs(d_rs).max()),
    )
    seg = jnp.asarray(e_of_row)
    ref_dw2 = jax.ops.segment_sum(
        jnp.einsum("rf,rd->rfd", got["hidden"][v].astype(f32), dy, precision=hi),
        seg, num_segments=local_e,
    )
    _assert_close_bf16(got["dw2"], ref_dw2)
    dg32, du32 = got["dgate"][v].astype(f32), got["dup"][v].astype(f32)
    ref_dx = (
        jnp.einsum("rf,rdf->rd", dg32, w1, precision=hi)
        .astype(jnp.bfloat16).astype(f32)
        + jnp.einsum("rf,rdf->rd", du32, w3, precision=hi)
        .astype(jnp.bfloat16).astype(f32)
    )
    _assert_close_bf16(got["dx3d"][v].reshape(count, -1), ref_dx)
    for name, dout in (("dw1", dg32), ("dw3", du32)):
      ref = jax.ops.segment_sum(
          jnp.einsum("rd,rf->rdf", x, dout, precision=hi), seg,
          num_segments=local_e,
      )
      _assert_close_bf16(got[name], ref)


if __name__ == "__main__":
  absltest.main()
