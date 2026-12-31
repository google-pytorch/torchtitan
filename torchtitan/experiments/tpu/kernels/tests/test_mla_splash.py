"""Interpret-mode parity tests for the MLA Splash kernels (``mla_splash.py``)."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from torchtitan.experiments.tpu.kernels import mla_splash

_B, _S = 2, 512

# (documents per example, block_q, block_kv, heads, heads_per_step, Dr):
# partial and full documents, square and rectangular tiles, 1/2/4 heads per
# step, and the Dr range (DeepSeek's 64, plus 32 and the 128 maximum). The
# 512-row tiles give diagonal tiles several bands, at one and two kv offsets
# (512/256), with document boundaries inside them.
_CASES = (
    (((100, 300, 112), (512,)), 128, 128, 4, 2, 64),
    (((512,), (256, 256)), 128, 256, 4, 4, 64),
    (((512,), (512,)), 256, 128, 4, 2, 64),
    (((200, 312), (512,)), 128, 128, 4, 4, 32),
    (((512,), (64, 448)), 256, 256, 2, 1, 128),
    (((512,), (200, 312)), 512, 512, 4, 4, 64),
    (((100, 300, 112), (512,)), 512, 256, 4, 2, 64),
)
# Relative-error tolerance per dtype vs the f32 reference. Worst measured:
# test_matches_reference 7.2e-7 fp32, 3.3e-3 bf16; test_mask_matches_reference
# 7.7e-7 fp32, 3.4e-3 bf16 (interpret mode, CPU).
_DTYPE_TOL = ((jnp.float32, 1e-4), (jnp.bfloat16, 3e-2))


def _inputs(docs, dtype, heads=4, dr=64):
  keys = jax.random.split(jax.random.PRNGKey(3), 4)
  q = jax.random.normal(keys[0], (_B, _S, heads * (128 + dr)), dtype)
  kv = jax.random.normal(keys[1], (_B, _S, heads * 256), dtype)
  k_pe = jax.random.normal(keys[2], (_B, _S, dr), dtype)
  do = jax.random.normal(keys[3], (_B, _S, heads * 128), dtype)
  pos = jnp.stack([jnp.concatenate([jnp.arange(n) for n in d]) for d in docs])
  inv_freq = 10000.0 ** (-jnp.arange(dr // 2) / (dr // 2))
  theta = pos[..., None].astype(jnp.float32) * inv_freq
  cos = jnp.repeat(jnp.cos(theta), 2, -1)
  sin = jnp.stack([-jnp.sin(theta), jnp.sin(theta)], -1).reshape(_B, _S, dr)
  seg = jnp.stack([
      jnp.repeat(jnp.arange(len(d)), jnp.array(d), total_repeat_length=_S)
      for d in docs
  ]).astype(jnp.int32)
  return q, kv, k_pe, cos, sin, seg, do


def _runtime_mask(seg):
  """A random keep-mask ``[B, S, S]`` in which each query keeps its document's
  first key, plus edge cases, in quarters of S (128 at S 512). Example 0: no
  query keeps keys in quarter 1 (a kv block without kept keys), queries in
  quarter 2 keep only that first key. Example 1: queries in the second half
  keep every allowed key in the first half (tiles that keep every key), and
  queries in quarter 3 none in the second half (dropped tiles off the
  diagonal)."""
  s = seg.shape[1]
  q1, q2, q3 = s // 4, s // 2, 3 * s // 4
  pos = jnp.arange(s)
  allowed = (pos[:, None] >= pos[None, :]) & (seg[:, :, None] == seg[:, None, :])
  first_key = jnp.argmax(allowed, axis=-1)
  keep = jax.random.bernoulli(jax.random.PRNGKey(5), 0.5, allowed.shape)
  keep = keep.at[0, :, q1:q2].set(False).at[0, q2:q3].set(False)
  keep = keep.at[1, q2:, :q2].set(True).at[1, q3:, q2:].set(False)
  keep |= pos == first_key[..., None]
  return keep & allowed


def _rel_err(x, ref):
  x = x.astype(jnp.float32)
  return float(jnp.linalg.norm(x - ref) / jnp.linalg.norm(ref))


class MlaSplashTest(parameterized.TestCase):

  @parameterized.product(
      case=_CASES,
      dtype_tol=_DTYPE_TOL,
      split=(False, True),
      diag_skip=(True, False),
  )
  def test_matches_reference(self, case, dtype_tol, split, diag_skip):
    docs, block_q, block_kv, heads, heads_per_step, dr = case
    dtype, tol = dtype_tol
    q, kv, k_pe, cos, sin, seg, do = _inputs(docs, dtype, heads, dr)
    scale = 1.0 / math.sqrt(128 + dr)
    tiles = dict(block_q=block_q, block_kv=block_kv,
                 heads_per_step=heads_per_step, diag_skip=diag_skip,
                 interpret=True)

    def loss(q_, kv_, k_pe_):
      o_, _ = mla_splash.mla_reference(
          q_, kv_, k_pe_, cos, sin, seg, scale=scale)
      return jnp.sum(o_ * do.astype(jnp.float32))

    # On a TPU host, f32 dots default to one bf16 pass (~3e-3 relative error);
    # the f32 tolerance assumes true f32 dots, as on CPU.
    with jax.default_matmul_precision("highest"):
      o, lse = mla_splash.mla_splash_fwd(
          q, kv, k_pe, cos, sin, seg, scale=scale, **tiles)
      grads = mla_splash.mla_splash_bwd(
          q, kv, k_pe, cos, sin, seg, o, lse, do, scale=scale, split=split,
          **tiles)
      o_ref, lse_ref = mla_splash.mla_reference(
          q, kv, k_pe, cos, sin, seg, scale=scale)
      grads_ref = jax.grad(loss, argnums=(0, 1, 2))(
          q.astype(jnp.float32), kv.astype(jnp.float32),
          k_pe.astype(jnp.float32))

    self.assertLess(_rel_err(o, o_ref), tol)
    self.assertLess(_rel_err(lse, lse_ref), tol)
    for name, g, g_ref in zip(("dq", "dkv", "dk_pe"), grads, grads_ref):
      self.assertLess(_rel_err(g, g_ref), tol, msg=name)

  @parameterized.product(
      case=_CASES,
      dtype_tol=_DTYPE_TOL,
      split=(False, True),
      diag_skip=(True, False),
  )
  def test_mask_matches_reference(self, case, dtype_tol, split, diag_skip):
    docs, block_q, block_kv, heads, heads_per_step, dr = case
    dtype, tol = dtype_tol
    q, kv, k_pe, cos, sin, seg, do = _inputs(docs, dtype, heads, dr)
    keep = _runtime_mask(seg)
    scale = 1.0 / math.sqrt(128 + dr)
    tiles = dict(block_q=block_q, block_kv=block_kv,
                 heads_per_step=heads_per_step, diag_skip=diag_skip,
                 interpret=True, mask_bits=mla_splash.pack_mask_bits(keep))

    def loss(q_, kv_, k_pe_):
      o_, _ = mla_splash.mla_reference(
          q_, kv_, k_pe_, cos, sin, seg, scale=scale, mask=keep)
      return jnp.sum(o_ * do.astype(jnp.float32))

    # As in test_matches_reference: true f32 dots on a TPU host too.
    with jax.default_matmul_precision("highest"):
      o, lse = mla_splash.mla_splash_fwd(
          q, kv, k_pe, cos, sin, seg, scale=scale, **tiles)
      grads = mla_splash.mla_splash_bwd(
          q, kv, k_pe, cos, sin, seg, o, lse, do, scale=scale, split=split,
          **tiles)
      o_ref, lse_ref = mla_splash.mla_reference(
          q, kv, k_pe, cos, sin, seg, scale=scale, mask=keep)
      grads_ref = jax.grad(loss, argnums=(0, 1, 2))(
          q.astype(jnp.float32), kv.astype(jnp.float32),
          k_pe.astype(jnp.float32))

    self.assertLess(_rel_err(o, o_ref), tol)
    self.assertLess(_rel_err(lse, lse_ref), tol)
    for name, g, g_ref in zip(("dq", "dkv", "dk_pe"), grads, grads_ref):
      self.assertLess(_rel_err(g, g_ref), tol, msg=name)

  @parameterized.parameters(False, True)
  def test_all_kept_mask_matches_no_mask(self, split):
    # Keeping every key runs the same tiles and kinds as no mask (the compiled
    # kernel is bitwise equal; checked on the chip, not here).
    q, kv, k_pe, cos, sin, seg, do = _inputs(((100, 300, 112), (512,)),
                                             jnp.float32)
    tiles = dict(scale=0.1, block_q=128, block_kv=128, heads_per_step=2,
                 interpret=True)
    all_kept = mla_splash.pack_mask_bits(jnp.ones((_B, _S, _S), bool))
    outputs = []
    for mask_bits in (None, all_kept):
      o, lse = mla_splash.mla_splash_fwd(q, kv, k_pe, cos, sin, seg,
                                         mask_bits=mask_bits, **tiles)
      outputs.append((o, lse) + mla_splash.mla_splash_bwd(
          q, kv, k_pe, cos, sin, seg, o, lse, do, mask_bits=mask_bits,
          split=split, **tiles))
    # Interpret mode (CPU emulation) adds floats in another order: measured 9.5e-7.
    for name, x, y in zip(("o", "lse", "dq", "dkv", "dk_pe"), *outputs):
      np.testing.assert_allclose(x, y, rtol=0, atol=1e-6, err_msg=name)

  def test_pack_mask_bits_layout(self):
    # Key k of a row: bit (k // 128) % 32 of word (k // 4096) * 128 + k % 128.
    s = 8192 + 256  # three word blocks, the last one partial
    keep = jax.random.bernoulli(jax.random.PRNGKey(1), 0.5, (2, 4, s))
    words = np.asarray(mla_splash.pack_mask_bits(keep))
    self.assertEqual(words.shape, (2, 4, 3 * 128))
    k = np.arange(s)
    bits = (words[..., (k // 4096) * 128 + k % 128] >> ((k // 128) % 32)) & 1
    np.testing.assert_array_equal(bits.astype(bool), np.asarray(keep))

  @parameterized.product(
      tiles=((1024, 1024), (1024, 512), (512, 256), (256, 128)),
      kv_rows=(False, True),
  )
  def test_mask_bits_tile_reads_its_keys(self, tiles, kv_rows):
    # What a kernel tile reads, at S 8192 (two word blocks): the word block
    # picked by _mask_bits_spec's index map, unpacked by _mask_bits_tile at
    # the tile's bit offset in that block.
    block_q, block_kv = tiles
    b, s = 2, 8192
    keep = jax.random.bernoulli(
        jax.random.PRNGKey(4), 0.5, (b, 2 * block_q, s))
    words = mla_splash.pack_mask_bits(keep)
    index_map = mla_splash._mask_bits_spec(words, block_q, block_kv).index_map
    for ex in range(b):
      for i in range(2):
        for j in range(s // block_kv):
          ex_, i_, w = index_map(0, 0, jnp.array([ex]), jnp.array([i]),
                                 jnp.array([j]))
          tile_words = words[ex_, i_ * block_q:(i_ + 1) * block_q,
                             w * 128:(w + 1) * 128]
          got = mla_splash._mask_bits_tile(tile_words, j, block_kv,
                                           kv_rows=kv_rows)
          want = keep[ex, i * block_q:(i + 1) * block_q,
                      j * block_kv:(j + 1) * block_kv]
          np.testing.assert_array_equal(
              got, want.T if kv_rows else want, err_msg=f"{ex=} {i=} {j=}")

  @parameterized.parameters(
      dict(kv_major=False, block_q=128, block_kv=128, s=512),
      dict(kv_major=True, block_q=256, block_kv=128, s=512),
      dict(kv_major=True, block_q=128, block_kv=256, s=512),
      # Two word blocks: tiles past key 4096 read the second.
      dict(kv_major=False, block_q=1024, block_kv=1024, s=8192),
      dict(kv_major=True, block_q=1024, block_kv=512, s=8192),
  )
  def test_mask_schedule_lists_kept_tiles(self, kv_major, block_q, block_kv,
                                          s):
    docs = ((100, 300, 112), (512,))
    seg = jnp.stack([
        jnp.repeat(jnp.arange(len(d)), jnp.array(d) * (s // _S),
                   total_repeat_length=s)
        for d in docs
    ]).astype(jnp.int32)
    keep = _runtime_mask(seg)
    num_active, sched = mla_splash._schedule(
        seg, block_q, block_kv, kv_major=kv_major, diag_bands=False,
        mask_bits=mla_splash.pack_mask_bits(keep))
    num_active = int(num_active)

    # Brute force: live iff some causal, same-document pair and either a kept
    # key or the kv block's first query; no element mask iff every pair is
    # causal, same-document and kept.
    seg, keep = np.asarray(seg), np.asarray(keep)
    pos = np.arange(s)
    expected, dropped = [], 0
    for b in range(_B):
      allowed = (pos[:, None] >= pos[None, :]) & (seg[b][:, None] == seg[b][None, :])
      for i in range(s // block_q):
        for j in range(s // block_kv):
          rows = slice(i * block_q, (i + 1) * block_q)
          cols = slice(j * block_kv, (j + 1) * block_kv)
          first_query = i == j * block_kv // block_q
          if allowed[rows, cols].any() and (keep[b, rows, cols].any()
                                            or first_query):
            full = (allowed[rows, cols] & keep[b, rows, cols]).all()
            expected.append((b, i, j, 1 if full else 2))
          elif allowed[rows, cols].any():
            dropped += 1
    expected.sort(key=(lambda x: (x[0], x[2], x[1])) if kv_major else None)
    got = list(zip(*(np.asarray(sched[k][:num_active])
                     for k in ("b", "qi", "kj", "kind"))))
    self.assertEqual([tuple(map(int, t)) for t in got], expected)
    # The edge cases are present: a dropped tile, and a kept-everything tile.
    self.assertGreater(dropped, 0)
    self.assertIn(1, [kind for *_, kind in expected])

  def test_rejects_bad_mask_bits(self):
    q, kv, k_pe, cos, sin, seg, _ = _inputs(((512,), (512,)), jnp.float32)
    for mask_bits in (jnp.zeros((_B, _S, 16), jnp.int32),
                      jnp.zeros((_B, _S, 128), jnp.uint32)):
      with self.assertRaisesRegex(ValueError, "mask_bits must be int32"):
        mla_splash.mla_splash_fwd(q, kv, k_pe, cos, sin, seg, scale=1.0,
                                  mask_bits=mask_bits, block_q=128,
                                  block_kv=128, heads_per_step=2,
                                  interpret=True)

  @parameterized.parameters(
      dict(kv_major=False, block_q=128, block_kv=128, diag_bands=True),
      dict(kv_major=True, block_q=128, block_kv=128, diag_bands=True),
      dict(kv_major=False, block_q=256, block_kv=128, diag_bands=True),
      dict(kv_major=True, block_q=256, block_kv=128, diag_bands=True),
      dict(kv_major=True, block_q=128, block_kv=256, diag_bands=False),
      dict(kv_major=False, block_q=256, block_kv=128, diag_bands=False),
  )
  def test_schedule_lists_live_tiles_in_order(self, kv_major, block_q,
                                              block_kv, diag_bands):
    docs = ((100, 300, 112), (512,), (64, 64, 384), (200, 312))
    seg = jnp.stack([
        jnp.repeat(jnp.arange(len(d)), jnp.array(d), total_repeat_length=_S)
        for d in docs
    ]).astype(jnp.int32)
    num_active, sched = mla_splash._schedule(
        seg, block_q, block_kv, kv_major=kv_major, diag_bands=diag_bands)
    sched = {k: [int(x) for x in v] for k, v in sched.items()}
    num_active = int(num_active)

    # Brute force: a tile is live iff some causal pair in it shares a
    # document; it needs no mask iff every pair is causal and same-document;
    # with diag_bands, it is diagonal iff some pair is not causal.
    expected = []
    for b, row in enumerate(seg.tolist()):
      for i in range(_S // block_q):
        for j in range(_S // block_kv):
          pairs = [(row[q] == row[k], q >= k)
                   for q in range(i * block_q, (i + 1) * block_q)
                   for k in range(j * block_kv, (j + 1) * block_kv)]
          if any(same and causal for same, causal in pairs):
            if all(same and causal for same, causal in pairs):
              kind = 1
            elif diag_bands and not all(causal for _, causal in pairs):
              kind = 3
            else:
              kind = 2
            expected.append((b, i, j, kind))
    expected.sort(key=(lambda x: (x[0], x[2], x[1])) if kv_major else None)
    got = list(zip(*(sched[k][:num_active] for k in ("b", "qi", "kj", "kind"))))
    self.assertEqual(got, expected)
    self.assertTrue(all(k == 0 for k in sched["kind"][num_active:]))

    # Run flags: a run is a q block (q-major) or a kv block (kv-major).
    run = [(b, j if kv_major else i) for b, i, j, _ in expected]
    starts = [int(t == 0 or run[t] != run[t - 1]) for t in range(num_active)]
    ends = [int(t == num_active - 1 or run[t] != run[t + 1])
            for t in range(num_active)]
    self.assertEqual(sched["run_start"][:num_active], starts)
    self.assertEqual(sched["run_end"][:num_active], ends)
    # q_last marks each (example, q block)'s live tile with the largest j.
    last = {}
    for t, (b, i, j, _) in enumerate(expected):
      if (b, i) not in last or j > expected[last[(b, i)]][2]:
        last[(b, i)] = t
    self.assertEqual(
        sched["q_last"][:num_active],
        [int(last[(b, i)] == t) for t, (b, i, _, _) in enumerate(expected)])

  def test_tile_policy(self):
    # 64 MiB VMEM (TPU7x per core), whatever this host has: fused
    # 4 x 1024/512 up to S 4K, fused 2 x 1024/1024 at 8K, split beyond.
    with mock.patch.object(
        mla_splash, "_vmem_capacity_bytes", return_value=64 << 20):
      self.assertEqual(mla_splash.backward_tiles(4096, 128, 64),
                       (1024, 512, 4, False))
      self.assertEqual(mla_splash.backward_tiles(4096, 128, 64, max_block=512),
                       (512, 512, 4, False))
      with mock.patch.dict("os.environ", {"TT_MLA_SPLASH_BWD_BLOCK": "512"}):
        self.assertEqual(mla_splash.backward_tiles(4096, 128, 64),
                         (512, 512, 4, False))
      self.assertEqual(mla_splash.backward_tiles(8192, 128, 64),
                       (1024, 1024, 2, False))
      self.assertEqual(mla_splash.backward_tiles(16384, 128, 64),
                       (1024, 1024, 4, True))
      # Dr 32 / 96 cannot pack 2 heads per step: past fused 4 heads, split.
      for dr in (32, 96):
        self.assertEqual(mla_splash.backward_tiles(8192, 128, dr),
                         (1024, 1024, 4, True))
      # q rope pass: bf16 keeps 1024 rows x 16 heads; f32 q (62 MiB at 16
      # heads, over the 57.6 MiB limit) drops to 8 heads.
      self.assertEqual(mla_splash._rope_blocks(4096, 128, 64, 2), (1024, 16))
      self.assertEqual(mla_splash._rope_blocks(4096, 128, 64, 4), (1024, 8))
      self.assertEqual(mla_splash._delta_blocks(4096, 128, 2), (1024, 16))
      self.assertEqual(mla_splash._delta_blocks(4096, 128, 4), (1024, 16))
    # S not a multiple of 1024; H not a multiple of 4; Dr = 128 allows 1 head.
    self.assertEqual(mla_splash.forward_tiles(1536, 128, 64), (512, 512, 4))
    self.assertEqual(mla_splash.forward_tiles(4096, 6, 64), (1024, 1024, 2))
    self.assertEqual(mla_splash.forward_tiles(4096, 3, 128), (1024, 1024, 1))

  @parameterized.parameters(
      (2, 512, 4, jnp.float32),
      (2, 512, 4, jnp.bfloat16),
      (2, 512, 3, jnp.bfloat16),
      (1, 1024, 16, jnp.float32),
      (1, 1024, 16, jnp.bfloat16),
  )
  def test_delta_packed_parity_and_tpu_lowering(self, b, s, h, dtype):
    k0, k1 = jax.random.split(jax.random.PRNGKey(17))
    o = jax.random.normal(k0, (b, s, h * 128), dtype)
    do = jax.random.normal(k1, (b, s, h * 128), dtype)
    got = mla_splash._delta_packed(o, do, interpret=True)
    ref = jnp.swapaxes(
        jnp.sum(
            do.reshape(b, s, h, 128).astype(jnp.float32)
            * o.reshape(b, s, h, 128).astype(jnp.float32),
            axis=-1,
        ),
        1,
        2,
    )[:, :, None, :]
    self.assertEqual(got.dtype, jnp.float32)
    self.assertEqual(got.shape, (b, h, 1, s))
    atol = 0.0 if dtype == jnp.bfloat16 else 1e-5
    np.testing.assert_allclose(got, ref, rtol=0, atol=atol)

  def test_mla_splash_bwd_tpu_export_uses_pallas_delta(self):
    from jax import export as jax_export

    b, s, h, dr = 1, 4096, 128, 64
    q_s = jax.ShapeDtypeStruct((b, s, h * (128 + dr)), jnp.bfloat16)
    kv_s = jax.ShapeDtypeStruct((b, s, h * 256), jnp.bfloat16)
    kpe_s = jax.ShapeDtypeStruct((b, s, dr), jnp.bfloat16)
    cs_s = jax.ShapeDtypeStruct((b, s, dr), jnp.float32)
    seg_s = jax.ShapeDtypeStruct((b, s), jnp.int32)
    o_s = jax.ShapeDtypeStruct((b, s, h * 128), jnp.bfloat16)
    lse_s = jax.ShapeDtypeStruct((b, h, 1, s), jnp.float32)

    @jax.jit
    def bwd_fn(q, kv, k_pe, cos, sin, seg, o, lse, do):
      return mla_splash.mla_splash_bwd(
          q, kv, k_pe, cos, sin, seg, o, lse, do,
          scale=1.0 / math.sqrt(128 + dr),
          block_q=1024, block_kv=512, heads_per_step=4, split=False,
          interpret=False,
      )

    exp = jax_export.export(bwd_fn, platforms=("tpu",))(
        q_s, kv_s, kpe_s, cs_s, cs_s, seg_s, o_s, lse_s, o_s
    )
    mlir_txt = exp.mlir_module()
    self.assertIn("mla_delta_d", mlir_txt)
    self.assertNotIn("tensor<1x4096x128x128xf32>", mlir_txt)
    self.assertNotIn("tensor<4096x128x128xf32>", mlir_txt)

  def test_rejects_unsupported_shapes(self):
    q, kv, k_pe, cos, sin, seg, _ = _inputs(((512,), (512,)), jnp.float32)
    with self.assertRaisesRegex(ValueError, "heads_per_step"):
      mla_splash.mla_splash_fwd(q, kv, k_pe, cos, sin, seg, scale=1.0,
                                block_q=128, block_kv=128, heads_per_step=3,
                                interpret=True)
    with self.assertRaisesRegex(ValueError, "multiples of 128"):
      mla_splash.mla_splash_fwd(q, kv, k_pe, cos, sin, seg, scale=1.0,
                                block_q=96, block_kv=128, heads_per_step=2,
                                interpret=True)
    with self.assertRaisesRegex(ValueError, "no heads_per_step"):
      mla_splash.forward_tiles(4096, 128, 16)
    with self.assertRaisesRegex(ValueError, "must divide by"):
      mla_splash.mla_splash_fwd(q, kv, k_pe, cos, sin, seg, scale=1.0,
                                block_q=384, block_kv=128, heads_per_step=2,
                                interpret=True)


if __name__ == "__main__":
  absltest.main()
