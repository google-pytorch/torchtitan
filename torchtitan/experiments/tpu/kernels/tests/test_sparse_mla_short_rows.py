"""CPU interpret tests: SparseMLA for queries with fewer than top-k valid keys.

A query at position t < K - 1 keeps every causal key and fills its other top-k slots with -1.
These tests check the three things that can go wrong in those slots:
  1. hot row: the dead slots of the union must not all stage one KV row (gathers serialize on it);
  2. parity: forward and backward against the dense reference with most rows short;
  3. 0 * inf: rows no query selects but a dead slot may stage are poisoned with 1e36; every
     output and gradient must equal the unpoisoned run bit for bit. (At 1e38 the dot product
     itself overflows to +inf and the additive -inf mask gives NaN; normed KV rows never get there.)
"""

from __future__ import annotations

import collections
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels import sparse_mla_pallas
from torchtitan.experiments.tpu.kernels._tokamax_sparse_mla import (
    training_meta,
    training_pallas_mosaic_tpu_kernel as fwd_k,
    training_reference as ref_k,
)

_H, _D_NOPE, _D_ROPE = 16, 128, 64
_SCALE = (_D_NOPE + _D_ROPE) ** -0.5


def _causal_topk(rng, t, s, k_top):
  """[1, T, K] sorted causal picks (all keys when t + 1 <= K), -1 suffix."""
  out = np.full((1, t, k_top), -1, dtype=np.int32)
  for qi in range(t):
    avail = min(qi + 1, s)
    take = min(k_top, avail)
    out[0, qi, :take] = np.sort(rng.choice(avail, size=take, replace=False))
  return out


def _inputs(rng, t, s):
  bf = lambda *shape: jnp.asarray(rng.standard_normal(shape) * 0.3, dtype=jnp.bfloat16)
  return (bf(1, t, _H, _D_NOPE), bf(1, t, _H, _D_ROPE), bf(1, s, _D_NOPE),
          bf(1, s, _D_ROPE), bf(1, t, _H, _D_NOPE))


def _kernel_fwd_bwd(qn, qr, ckv, kr, topk, do):
  o, lse = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
      qn, qr, ckv, kr, topk, scale=_SCALE, qb=4, seg=128,
      use_sparse_core=False, interpret=True)
  grads = sparse_mla_pallas.sparse_mla_absorbed_bwd_jax(
      qn, qr, ckv, kr, topk, o, lse, do, scale=_SCALE, qb=4, seg=128,
      use_sparse_core=False, interpret=True)
  return o, lse, grads


def _ref_fwd_bwd(qn, qr, ckv, kr, topk, do):
  def f(qn, qr, ckv, kr):
    o, (lse, _) = ref_k.sparse_mla_training_reference(
        qn, ckv, topk, q_rope=qr, k_rope=kr, sm_scale=_SCALE)
    return o, lse
  f32 = [x.astype(jnp.float32) for x in (qn, qr, ckv, kr)]
  (o, lse), vjp = jax.vjp(f, *f32)
  grads = vjp((do.astype(jnp.float32), jnp.zeros_like(lse)))
  return o, lse, grads


def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-6))


class SparseMlaShortRowsTest(unittest.TestCase):

  def test_dead_union_slots_do_not_share_a_row(self):
    """Most query blocks are short: the dead union slots spread over many KV rows."""
    rng = np.random.default_rng(3)
    t = s = 512
    k_top, qb, seg = 256, 4, 128
    topk = jnp.asarray(_causal_topk(rng, t, s, k_top)[0])
    meta = fwd_k.build_training_meta(
        topk, s, qb=qb, seg=seg, num_chunks=1, use_bitonic=False, interpret=True)
    self.assertFalse(bool(meta.overflow[0]))
    m = meta.metas[0]
    ukey = np.asarray(m.ukey).reshape(m.ukey.shape[0], -1)
    rows = np.asarray(m.x_rows).reshape(-1, seg)
    group, start = np.asarray(m.seg_group), np.asarray(m.seg_start)
    dead_rows = []
    for i in range(int(m.num_seg)):
      keys = ukey[group[i], start[i]:start[i] + seg]
      dead = keys >= s
      live = ~dead
      np.testing.assert_array_equal(rows[i][live], keys[live])  # live slots stage their key
      dead_rows.extend(rows[i][dead].tolist())
    self.assertGreater(len(dead_rows), 0)
    counts = collections.Counter(dead_rows)
    hottest = max(counts.values())
    # Spread: no row takes more than a few times its fair share (dead / S), far from "all dead".
    self.assertLessEqual(hottest, 4 * (len(dead_rows) // s + 1),
                         f"{len(dead_rows)} dead slots, row {counts.most_common(1)}")
    self.assertTrue(all(0 <= r < s for r in dead_rows))

  def test_forward_backward_parity_with_mostly_short_rows(self):
    """K = 96 over 128 causal keys: rows 0-94 are short; forward and 4 grads vs reference."""
    rng = np.random.default_rng(5)
    t = s = 128
    qn, qr, ckv, kr, do = _inputs(rng, t, s)
    topk = jnp.asarray(_causal_topk(rng, t, s, 96))
    o, lse, grads = _kernel_fwd_bwd(qn, qr, ckv, kr, topk, do)
    o_r, lse_r, grads_r = _ref_fwd_bwd(qn, qr, ckv, kr, topk, do)
    self.assertLess(_rel(o, o_r), 2e-2)
    np.testing.assert_allclose(np.asarray(lse, np.float32), np.asarray(lse_r, np.float32),
                               atol=2.5e-2, rtol=2.5e-2)
    for name, g, g_r in zip(("dq_nope", "dq_rope", "dc_kv", "dk_rope"), grads, grads_r):
      with self.subTest(grad=name):
        self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
        self.assertLess(_rel(g, g_r), 3e-2)

  def test_poisoned_unselected_rows_stay_finite_and_unchanged(self):
    """Keys 64-127 are never selected; set them to 1e36 (q.row ~ 1e37, still finite in f32).

    Dead slots may stage those rows. Masking must happen before any product with them, so
    nothing turns into 0 * inf = NaN, and every result equals the unpoisoned run.
    """
    rng = np.random.default_rng(7)
    t, s = 64, 128
    qn, qr, ckv, kr, do = _inputs(rng, t, s)
    topk = jnp.asarray(_causal_topk(rng, t, s, 48))
    clean = _kernel_fwd_bwd(qn, qr, ckv, kr, topk, do)
    poison = lambda x: x.at[:, t:].set(jnp.asarray(1e36, x.dtype))
    dirty = _kernel_fwd_bwd(qn, qr, poison(ckv), poison(kr), topk, do)
    (o_c, lse_c, g_c), (o_d, lse_d, g_d) = clean, dirty
    for name, a, b in (("o", o_c, o_d), ("lse", lse_c, lse_d),
                       ("dq_nope", g_c[0], g_d[0]), ("dq_rope", g_c[1], g_d[1]),
                       ("dc_kv[:T]", g_c[2][:, :t], g_d[2][:, :t]),
                       ("dk_rope[:T]", g_c[3][:, :t], g_d[3][:, :t])):
      with self.subTest(out=name):
        self.assertTrue(bool(jnp.all(jnp.isfinite(b))), f"{name} not finite")
        np.testing.assert_array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))
    for name, g in (("dc_kv[T:]", g_d[2][:, t:]), ("dk_rope[T:]", g_d[3][:, t:])):
      with self.subTest(out=name):
        np.testing.assert_array_equal(np.asarray(g, np.float32), 0.0)


  def test_joint_kl_poisoned_unselected_rows_stay_finite_and_unchanged(self):
    """Joint SparseMLA + indexer-KL backward: never-selected KV/indexer-key rows at 1e36 change nothing."""
    from torchtitan.experiments.tpu.kernels.tests import test_sparse_mla_joint_kl_pallas as jkl

    rng = np.random.default_rng(7)
    b, t, s, h, d_nope, d_rope, h_idx, d_idx, k_top = 1, 16, 64, 16, 128, 64, 16, 128, 16
    scale = (d_nope + d_rope) ** -0.5

    def arr(shape, sd):
      return jnp.asarray(rng.standard_normal(shape) * sd, dtype=jnp.bfloat16)

    qn, qr = arr((b, t, h, d_nope), 0.25), arr((b, t, h, d_rope), 0.25)
    ckv, kr = arr((b, s, d_nope), 0.25), arr((b, s, d_rope), 0.25)
    qi, ki = arr((b, t, h_idx, d_idx), 0.2), arr((b, s, d_idx), 0.2)
    wi = jnp.asarray(rng.uniform(0.1, 0.5, size=(b, t, h_idx)), dtype=jnp.float32)
    do = arr((b, t, h, d_nope), 0.25)
    # Causal top-k over keys [0, t): rows t.. of every key tensor are never selected.
    topk, lse_q = jkl._make_causal_topk_and_lse(rng, qi, ki, wi, k_top)

    def run(ckv_, kr_, ki_):
      o, lse = sparse_mla_pallas.sparse_mla_absorbed_fwd_jax(
          qn, qr, ckv_, kr_, topk, scale=scale, qb=4, seg=128,
          use_sparse_core=False, interpret=True,
      )
      grads = sparse_mla_pallas.sparse_mla_absorbed_joint_kl_bwd_jax(
          qn, qr, ckv_, kr_, qi, ki_, wi, topk, lse_q, o, lse, do,
          scale=scale, kl_scale=0.25, qb=4, seg=128,
          use_sparse_core=False, interpret=True,
      )
      return (o, lse) + tuple(grads)

    big = jnp.bfloat16(1e36)
    clean = run(ckv, kr, ki)
    poisoned = run(ckv.at[:, t:].set(big), kr.at[:, t:].set(big), ki.at[:, t:].set(big))
    names = ("o", "lse", "dq_nope", "dq_rope", "dc_kv", "dk_rope", "dq_idx", "dk_idx", "dw_idx")
    for name, c, p in zip(names, clean, poisoned, strict=True):
      p32 = np.asarray(p, dtype=np.float32)
      self.assertTrue(np.isfinite(p32).all(), name)
      np.testing.assert_array_equal(np.asarray(c, dtype=np.float32), p32, err_msg=name)
    for name, g in (("dc_kv", poisoned[4]), ("dk_rope", poisoned[5]), ("dk_idx", poisoned[7])):
      self.assertEqual(float(jnp.max(jnp.abs(g[:, t:].astype(jnp.float32)))), 0.0, name)

if __name__ == "__main__":
  unittest.main()
