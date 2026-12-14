"""Splash-style causal attention for DeepSeek MLA, in the layouts MLA produces.

Tokamax Splash wants q, k, v as ``[B, H, S, D]`` with one head dim for q and k,
so the stock MLA path pays for a q/k concat, a k_pe broadcast and several
transposes per layer. These kernels read MLA's projections as they are:

* ``q [B, S, H * (Dn + Dr)]``: ``wq_b``'s output; per head ``[q_nope | q_pe]``,
  q_pe not yet roped.
* ``kv [B, S, H * (Dn + Dv)]``: ``wkv_b``'s output; per head ``[k_nope | v]``.
* ``k_pe [B, S, Dr]``: roped, shared by every head, never broadcast.
* ``cos, sin [B, S, Dr]`` f32: per-token pair tables,
  ``cos = [c0, c0, c1, c1, ...]``, ``sin = [-s0, s0, -s1, s1, ...]``.

Logits are ``scale * (q_nope . k_nope + rope(q_pe) . k_pe)``, masked causally
and to the token's own document (``segment_ids``), and optionally by a runtime
mask (``mask_bits``, e.g. DeepSeek-V3.2's top-k keys; see ``pack_mask_bits``).

Supported shapes:

* dtype: bfloat16 or float32 (compiled float32 is tested only at the small
  shape in ``test_mla_attention_tpu.py``); cos/sin f32.
* Dn == Dv == 128.
* Dr: a multiple of 8, at most 128 (``[nope | pe]`` packs into 256 lanes),
  such that ``heads_per_step * (128 + Dr)`` is a multiple of 128 for some
  ``heads_per_step`` (see H below; in practice Dr 32, 64, 96 or 128).
* H: divisible by ``heads_per_step``, with ``heads_per_step * (128 + Dr)`` a
  multiple of 128.
* S: a multiple of ``block_q`` and ``block_kv``; both multiples of 128.
* segment_ids: any int32 ids. Tile skipping compares per-block [min, max]
  ranges, so it is exact for packed (contiguous) documents and conservative
  otherwise.
* mask_bits (optional): ``pack_mask_bits`` of a ``[B, S, S]`` keep-mask in
  which every query keeps at least one causal, same-document key; ``block_kv``
  must divide 4096.
* Schedule (SMEM): 8 int32 per causal tile slot, ``B * #causal tiles`` slots
  (33 KiB per example at S = 32K with 1024 x 512 tiles); at most
  ``_SMEM_BUDGET_BYTES``.

Kernel design:

* Each kernel walks a schedule of the live tiles only (causal, and q and kv
  blocks that can share a document), built on device from the segment ids:
  a dynamic grid on TPU, as Tokamax's. Tiles fully below the diagonal and
  inside one document skip the element mask. With ``mask_bits``, tiles with no
  kept key are skipped too, and only tiles that keep every key skip the mask.
* Diagonal tiles (``diag_skip``, when ``block_kv`` divides ``block_q``) skip
  their fully masked part in 256-row bands: the forward computes each q band
  against only the kv prefix it can see, in one softmax update per tile; the
  backward runs each kv band against only the q suffix that can see it.
* QK^T is one 256-lane dot per head: ``[q_nope | rope(q_pe) | 0]`` against
  ``[k_nope | k_pe | 0]``, assembled in VMEM scratch.
* Softmax runs in base 2, with ``log2(e)`` folded into q.
* The forward ropes q_pe in VMEM once per q block. The backward ropes and
  scales q once in a separate pass, rounded as the forward's, so both passes
  see the same q; it passes dq back through the rope as it stores it.
* Backward, fused (default when it fits): one kernel over kv-major tiles;
  dK/dV accumulate per kv block, dQ in a resident ``[heads, S, 256]`` f32
  scratch, stored at each q block's last tile.
* Backward, split (long S): a dK/dV kernel over kv-major tiles, then a dQ
  kernel over q-major tiles. It recomputes P (7 instead of 5 matmuls per
  tile) and has no S-sized VMEM.

VMEM per grid step (bf16 inputs, ``hp = heads_per_step``, lane-padded,
double-buffered blocks counted twice):

* forward: ``2 * (bq * hp * (128 + Dr) * 2 + 2 * bq * 128 * 4
  + bkv * hp * 256 * 2 + bq * hp * 128 * 2) + 3 * hp * bq * 128 * 4
  + hp * bq * 256 * 2 + bkv * 256 * 2``; about 20 MiB at bq = bkv = 1024,
  hp = 4, Dr = 64.
* fused backward: ``hp * S * 256 * 4`` (dq scratch)
  ``+ 2 * S * hp * (128 + Dr) * 2`` (dq output block) plus the tiles; see
  ``_fused_bwd_vmem_bytes``. About 43 MiB at S = 4096, hp = 4, 1024 / 512.
* split backward: tiles only, independent of S.

``forward_tiles`` / ``backward_tiles`` pick tiles for a shape: the fused
backward at 4 heads x 1024 / 512 while it fits in 80% of VMEM (S <= 4K at
H = 128 on TPU7x), then at 2 heads x 1024 / 1024 (S = 8K), then the split
backward.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torchtitan.experiments.tpu.kernels import fp8_scale

NUM_LANES = 128
_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453

# Scalar-prefetch order of the schedule arrays, matching every kernel's leading
# refs: example, q block, kv block, kind (0 padding, 1 unmasked, 2 masked,
# 3 diagonal: masked, in bands), first / last step of a run (a q block in
# q-major order, a kv block in kv-major order), first step of an example, last
# tile of a q block.
_SCHEDULE_KEYS = ("b", "qi", "kj", "kind", "run_start", "run_end", "b_start",
                  "q_last")
# TPU7x scalar memory is 1 MiB; leave room for compiler state.
_SMEM_BUDGET_BYTES = 960 << 10
# Rows (keys in the backward) per band of a diagonal tile, at most block_kv.
# On TPU7x at S 4096, 128-row bands made the forward 25% slower than no skip
# and 256-key bands made the fastest backward of 128 / 256 / 512.
_DIAG_BAND = 256
# ``mask_bits`` layout (``pack_mask_bits``): each run of 128 keys is one bit
# plane of a 128-lane int32 word block, so a block covers 32 * 128 keys.
_BITS_PER_WORD = 32
_KEYS_PER_WORD_BLOCK = _BITS_PER_WORD * NUM_LANES
KEYS_PER_WORD_BLOCK = _KEYS_PER_WORD_BLOCK


def _num_causal_tiles(s, block_q, block_kv):
  i = np.arange(s // block_q)[:, None]
  j = np.arange(s // block_kv)[None, :]
  return int(np.sum(j * block_kv <= i * block_q + block_q - 1))


def _find_bounds(row, valid):
  """First / last step of each run of equal ``row`` values among valid steps."""
  prev = jnp.concatenate([jnp.full((1,), -1, row.dtype), row[:-1]])
  nxt = jnp.concatenate([row[1:], jnp.full((1,), -1, row.dtype)])
  next_valid = jnp.concatenate([valid[1:], jnp.zeros((1,), bool)])
  start = valid & (row != prev)
  end = valid & ((row != nxt) | ~next_valid)
  return start.astype(jnp.int32), end.astype(jnp.int32)


def pack_mask_bits(mask):
  """Packs a keep-mask ``[B, S, S]`` (True = attend) into int32 ``mask_bits``.

  Returns ``[B, S, 128 * ceil(S / 4096)]``: key k of a query row is bit
  ``(k // 128) % 32`` of word ``(k // 4096) * 128 + k % 128``. Each 128-key run
  is one bit plane of a 128-lane word block, so a kernel tile unpacks its keys
  with whole-vreg shifts, no lane gather; 1/8 of a bool mask's HBM bytes.
  """
  b, s, s_kv = mask.shape
  groups = pl.cdiv(s_kv, _KEYS_PER_WORD_BLOCK)
  mask = jnp.pad(mask, ((0, 0), (0, 0), (0, groups * _KEYS_PER_WORD_BLOCK - s_kv)))
  planes = mask.reshape(b, s, groups, _BITS_PER_WORD, NUM_LANES)
  bit_values = jnp.left_shift(
      jnp.uint32(1), jnp.arange(_BITS_PER_WORD, dtype=jnp.uint32))[:, None]
  # A select, not a uint32 convert: XLA on TPU fuses it into the sum instead
  # of writing a 4-byte-per-key copy of the mask (512 MiB at S 8192).
  # Distinct bits, so the sum is their OR.
  words = jnp.sum(jnp.where(planes, bit_values, jnp.uint32(0)), axis=3,
                  dtype=jnp.uint32)
  return jax.lax.bitcast_convert_type(words, jnp.int32).reshape(
      b, s, groups * NUM_LANES)


def _mask_bits_blocks(mask_bits, block_q, block_kv):
  """Whether each tile keeps any / every key: two ``[B, nq, nk]`` bool arrays."""
  b, s, _ = mask_bits.shape
  nq, nk = s // block_q, s // block_kv
  words = mask_bits.reshape(b, nq, block_q, -1, NUM_LANES)
  bit = jnp.arange(_BITS_PER_WORD, dtype=jnp.int32)

  def per_tile(op, init, reduce):
    # One word per (q block, word block) whose bit c covers 128-key run c.
    w = jax.lax.reduce(words, np.int32(init), op, (2, 4))
    runs = ((w[..., None] >> bit) & 1).reshape(b, nq, -1)[:, :, :s // NUM_LANES]
    return reduce(runs.reshape(b, nq, nk, block_kv // NUM_LANES) != 0, axis=-1)

  return (per_tile(jax.lax.bitwise_or, 0, jnp.any),
          per_tile(jax.lax.bitwise_and, -1, jnp.all))


def _schedule(segment_ids, block_q, block_kv, *, kv_major, diag_bands,
              mask_bits=None):
  """Live-tile schedule from segment ids ``[B, S]`` and optional ``mask_bits``.

  A tile is live when it is causal, its q and kv blocks can share a document
  and, with ``mask_bits``, it keeps some key or holds its kv block's first
  query (so every kv block has a tile, and the backward writes its dK/dV even
  when no query keeps its keys). It needs no element mask (kind 1) when every
  pair in it is causal and same-document and it keeps every key.

  Returns ``(num_active, arrays)``: the number of live tiles (the grid's step
  count) and int32 ``[T]`` arrays keyed by ``_SCHEDULE_KEYS``, T being the
  data-independent bound ``B * #causal tiles``. Live tiles come first, in
  (b, qi, kj) order, or (b, kj, qi) when ``kv_major``; the rest are kind-0
  copies of the last live tile with every flag 0. With ``diag_bands``, tiles
  that cross the diagonal are kind 3 instead of 2. Uses reductions, compares
  and one sort (no gathers).
  """
  b, s = segment_ids.shape
  nq, nk = s // block_q, s // block_kv
  seg = segment_ids.astype(jnp.int32)
  qmin = seg.reshape(b, nq, block_q).min(-1)
  qmax = seg.reshape(b, nq, block_q).max(-1)
  kmin = seg.reshape(b, nk, block_kv).min(-1)
  kmax = seg.reshape(b, nk, block_kv).max(-1)
  i = jnp.arange(nq, dtype=jnp.int32)[None, :, None]
  j = jnp.arange(nk, dtype=jnp.int32)[None, None, :]
  causal = j * block_kv <= i * block_q + block_q - 1
  below = j * block_kv + block_kv - 1 <= i * block_q
  overlap = ((qmin[:, :, None] <= kmax[:, None, :])
             & (kmin[:, None, :] <= qmax[:, :, None]))
  active = causal & overlap
  full = (below & (qmin == qmax)[:, :, None] & (kmin == kmax)[:, None, :]
          & (qmin[:, :, None] == kmin[:, None, :]))
  if mask_bits is not None:
    any_kept, all_kept = _mask_bits_blocks(mask_bits, block_q, block_kv)
    active &= any_kept | (i == j * block_kv // block_q)
    full &= all_kept
  kind = jnp.where(full, 1, 2)
  if diag_bands:
    kind = jnp.where(below, kind, 3)
  last_j = jnp.max(jnp.where(active, j, -1), axis=-1, keepdims=True)
  q_last = (active & (j == last_j)).astype(jnp.int32)
  ex = jnp.arange(b, dtype=jnp.int32)[:, None, None]
  if kv_major:
    tile = (ex * nk + j) * nq + i
  else:
    tile = (ex * nq + i) * nk + j
  key = jnp.where(active, tile * 8 + kind * 2 + q_last,
                  jnp.iinfo(jnp.int32).max).reshape(-1)
  num_steps = b * _num_causal_tiles(s, block_q, block_kv)
  if num_steps * len(_SCHEDULE_KEYS) * 4 > _SMEM_BUDGET_BYTES:
    raise ValueError(
        f"B={b} x S={s} at {block_q} x {block_kv} tiles needs a "
        f"{num_steps * len(_SCHEDULE_KEYS) * 4 >> 10} KiB tile schedule; the "
        f"SMEM budget is {_SMEM_BUDGET_BYTES >> 10} KiB. Use larger tiles.")
  key = jnp.sort(key)[:num_steps]
  num_active = jnp.sum(active.astype(jnp.int32))
  valid = jnp.arange(num_steps, dtype=jnp.int32) < num_active
  key = jnp.where(valid, key, jnp.max(jnp.where(valid, key, -1)))
  low = key % 8
  tile = key // 8
  if kv_major:
    b_t, kj_t, qi_t = tile // (nk * nq), tile // nq % nk, tile % nq
    run = b_t * nk + kj_t
  else:
    b_t, qi_t, kj_t = tile // (nq * nk), tile // nk % nq, tile % nk
    run = b_t * nq + qi_t
  run_start, run_end = _find_bounds(run, valid)
  b_start, _ = _find_bounds(b_t, valid)
  arrays = dict(b=b_t, qi=qi_t, kj=kj_t, kind=jnp.where(valid, low // 2, 0),
                run_start=run_start, run_end=run_end, b_start=b_start,
                q_last=jnp.where(valid, low % 2, 0))
  return num_active, arrays


# Scoped VMEM limit of every kernel here, as a fraction of the core's VMEM:
# set explicitly so the kernels do not depend on the caller's
# xla_tpu_scoped_vmem_limit_kib (0.9 as in causal_conv1d.py, rms_norm_gated.py).
_VMEM_LIMIT_FRACTION = 0.9


def _vmem_capacity_bytes() -> int | None:
  """Per-core VMEM capacity, or None when no TPU is attached (interpret/CPU)."""
  try:
    return pltpu.get_tpu_info().vmem_capacity_bytes
  except (AttributeError, RuntimeError, ValueError):
    return None


def _pair_swap(x):
  """x[..., 2i] <-> x[..., 2i + 1], as a permutation matmul (exact)."""
  n = x.shape[-1]
  rows = jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
  cols = jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)
  perm = (cols == jnp.bitwise_xor(rows, 1)).astype(x.dtype)
  return jnp.dot(x, perm, preferred_element_type=jnp.float32)


def _rope(x, cos, sin):
  """Interleaved complex-pair rope: cos = [c, c, ...], sin = [-s, s, ...].

  The pair swap runs on x as given (exact: a permutation); the rest in f32.
  """
  return x.astype(jnp.float32) * cos + _pair_swap(x) * sin


def _store_unroped_dq(dq_ref, dq_scr, cos_ref, sin_ref, h, dn, dr, scale):
  """Head h's dq w.r.t. roped, scaled q (f32 ``[rows, 256]``) into packed
  ``dq_ref``: times the q scale, q_pe lanes passed back through the rope (its
  transpose: sin negated). dq_pe is rounded to dq's dtype first, as when the
  rope ran in a separate pass."""
  base = (dn + dr) * h
  c = scale * _LOG2E
  dq_ref[:, base:base + dn] = (dq_scr[:, :dn] * c).astype(dq_ref.dtype)
  dq_pe = (dq_scr[:, dn:dn + dr] * c).astype(dq_ref.dtype)
  dq_ref[:, base + dn:base + dn + dr] = _rope(
      dq_pe, cos_ref[...], -sin_ref[...]).astype(dq_ref.dtype)


def _zero_pad_lanes(ref, used, *index):
  """Zeroes lanes ``[used:]`` of ``ref[index]``: the tail after ``[nope | pe]``."""
  width = ref.shape[-1]
  if used < width:
    rows = ref.shape[len(index)]
    ref[(*index, slice(None), slice(used, None))] = jnp.zeros(
        (rows, width - used), ref.dtype)


def _mask_bits_tile(mask_ref, j, block_kv, *, kv_rows):
  """A tile's runtime keep-mask from its words ``[block_q, 128]``: bit plane
  ``first + r`` holds keys ``[128 r, 128 r + 128)`` of the tile. ``kv_rows``
  transposes the words, not the 4-8x larger mask."""
  runs = block_kv // NUM_LANES
  first = j * runs % _BITS_PER_WORD
  words = mask_ref[...]
  if kv_rows:
    words = words.T
  bits = jnp.concatenate(
      [jnp.right_shift(words, first + r) & 1 for r in range(runs)],
      axis=0 if kv_rows else 1)
  return bits != 0


def _causal_doc_mask(i, j, seg_q, seg_kv, mask_ref, block_q, block_kv, *,
                     kv_rows):
  """Keep-mask of a tile: causal, same document and, if ``mask_ref`` is not
  None, the runtime mask. ``kv_rows`` lays it out ``[block_kv, block_q]``
  (backward), else ``[block_q, block_kv]``."""
  shape = (block_kv, block_q) if kv_rows else (block_q, block_kv)
  q_axis, k_axis = (1, 0) if kv_rows else (0, 1)
  q_pos = i * block_q + jax.lax.broadcasted_iota(jnp.int32, shape, q_axis)
  k_pos = j * block_kv + jax.lax.broadcasted_iota(jnp.int32, shape, k_axis)
  keep = jnp.logical_and(q_pos >= k_pos, seg_q == seg_kv)
  if mask_ref is not None:
    keep = jnp.logical_and(
        keep, _mask_bits_tile(mask_ref, j, block_kv, kv_rows=kv_rows))
  return keep


def _diag_band(block_kv):
  return min(_DIAG_BAND, block_kv)


def _uses_diag_bands(diag_skip, block_q, block_kv):
  """Whether diagonal tiles run in bands (kind 3). Needs ``block_kv`` to divide
  ``block_q``, so a diagonal tile's kv block starts one of a few static offsets
  after its q block (``_when_diagonal``), and whole bands per kv block; other
  tiles stay kind 2."""
  return (diag_skip and block_q % block_kv == 0
          and block_kv % _diag_band(block_kv) == 0)


def _when_diagonal(i, j, kind, block_q, block_kv, body):
  """Runs ``body(d)`` on a kind-3 tile, ``d`` (static) being its kv block's
  start minus its q block's: one of 0, block_kv, ..., block_q - block_kv."""
  for d in range(0, block_q, block_kv):
    pl.when((kind == 3) & (j * block_kv - i * block_q == d))(
        functools.partial(body, d))


def _bwd_diag_bands(d, block_q, block_kv):
  """``(kv rows, q cols)`` of each band of a diagonal backward tile whose kv
  block starts ``d`` after its q block: each band of keys is seen by the q
  suffix from its first key on."""
  band = _diag_band(block_kv)
  return tuple((slice(c, c + band), slice(d + c, block_q))
               for c in range(0, block_kv, band))


def _fwd_kernel(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    o_ref, lse_ref, *refs,
    scale, block_q, block_kv, heads, dn, dr, diag_bands, quantize_output,
):
  """Forward over grid (head group, q-major live tile t).

  With ``quantize_output``, o is written as e4m3 with one FP32 scale per token
  and head (``oscale_ref``), the same math as ``mla_attention.quantize_output``
  applied to the BF16 o.
  """
  if quantize_output:
    oscale_ref, m_scr, l_scr, acc_scr, q_scr, k_scr = refs
  else:
    m_scr, l_scr, acc_scr, q_scr, k_scr = refs
  del b_ref, bs_ref, ql_ref
  t = pl.program_id(1)
  i, j, kind = qi_ref[t], kj_ref[t], kind_ref[t]
  pe = slice(NUM_LANES, NUM_LANES + dr)
  dq_head = dn + dr
  dims = (((1,), (1,)), ((), ()))

  @pl.when(rs_ref[t] == 1)
  def _init():
    m_scr[...] = jnp.full_like(m_scr, _MASK_VALUE)
    l_scr[...] = jnp.zeros_like(l_scr)
    acc_scr[...] = jnp.zeros_like(acc_scr)
    c = scale * _LOG2E
    cos, sin = cos_ref[...], sin_ref[...]
    for h in range(heads):
      base = dq_head * h
      q_scr[h, :, :NUM_LANES] = (
          q_ref[:, base:base + dn].astype(jnp.float32) * c).astype(q_scr.dtype)
      q_pe = _rope(q_ref[:, base + dn:base + dq_head], cos, sin)
      q_scr[h, :, pe] = (q_pe * c).astype(q_scr.dtype)
      _zero_pad_lanes(q_scr, NUM_LANES + dr, h)
    _zero_pad_lanes(k_scr, NUM_LANES + dr)

  def update(h, rows, s, pv):
    """Online-softmax step of head h's ``rows`` on scores s; ``pv(p)`` = P @ V."""
    m_prev = m_scr[h, rows]
    m_new = jnp.maximum(m_prev, jnp.max(s, axis=-1, keepdims=True))
    alpha = jnp.exp2(m_prev - m_new)
    p = jnp.exp2(s - m_new[:, :1])
    l_scr[h, rows] = alpha * l_scr[h, rows] + jnp.sum(p, axis=-1, keepdims=True)
    m_scr[h, rows] = m_new
    acc_scr[h, rows] = alpha * acc_scr[h, rows] + pv(p.astype(kv_ref.dtype))

  def body(masked):
    k_scr[:, pe] = k_pe_ref[...]
    if masked:
      keep = _causal_doc_mask(i, j, seg_q_ref[...], seg_kv_ref[...], mask_ref,
                              block_q, block_kv, kv_rows=False)
    for h in range(heads):
      base = 2 * NUM_LANES * h
      v = slice(base + NUM_LANES, base + 2 * NUM_LANES)
      k_scr[:, :NUM_LANES] = kv_ref[:, base:base + NUM_LANES]
      s = jax.lax.dot_general(
          q_scr[h], k_scr[...], dims, preferred_element_type=jnp.float32)
      if masked:
        s = jnp.where(keep, s, _MASK_VALUE)
      update(h, slice(None), s, lambda p, v=v: jnp.dot(
          p, kv_ref[:, v], preferred_element_type=jnp.float32))

  def body_diag(d):
    """Kind-3 tile whose kv block starts ``d`` after its q block, in the shape
    of Lineage's ``qk_diag_skip`` forward (MaxText
    experimental/lineage/splash_attention_kernel.py:937-1100).

    Rows before ``d`` see no key: their softmax state is left as is. Rows
    ``[d, d + block_kv)`` form the causal triangle: each band computes QK^T
    and PV on only its visible kv prefix, the rest of its scores filled with
    the mask value; rows below it see the whole block. One softmax update
    covers all of them, as for a whole tile.
    """
    band = _diag_band(block_kv)
    below = d + block_kv
    k_scr[:, pe] = k_pe_ref[...]
    keep = _causal_doc_mask(i, j, seg_q_ref[...], seg_kv_ref[...], mask_ref,
                            block_q, block_kv, kv_rows=False)[d:]
    for h in range(heads):
      base = 2 * NUM_LANES * h
      v = slice(base + NUM_LANES, base + 2 * NUM_LANES)
      k_scr[:, :NUM_LANES] = kv_ref[:, base:base + NUM_LANES]
      s_rows = []
      for r in range(0, block_kv, band):
        s_r = jax.lax.dot_general(q_scr[h, d + r:d + r + band],
                                  k_scr[:r + band], dims,
                                  preferred_element_type=jnp.float32)
        if r + band < block_kv:
          s_r = jnp.concatenate([s_r, jnp.full(
              (band, block_kv - r - band), _MASK_VALUE, jnp.float32)], axis=1)
        s_rows.append(s_r)
      if below < block_q:
        s_rows.append(jax.lax.dot_general(q_scr[h, below:], k_scr[...], dims,
                                          preferred_element_type=jnp.float32))
      s = jnp.where(keep, jnp.concatenate(s_rows, axis=0), _MASK_VALUE)

      def pv(p, v=v):
        o_rows = [jnp.dot(p[r:r + band, :r + band], kv_ref[:r + band, v],
                          preferred_element_type=jnp.float32)
                  for r in range(0, block_kv, band)]
        if below < block_q:
          o_rows.append(jnp.dot(p[block_kv:], kv_ref[:, v],
                                preferred_element_type=jnp.float32))
        return jnp.concatenate(o_rows, axis=0)

      update(h, slice(d, block_q), s, pv)

  pl.when(kind == 1)(lambda: body(False))
  pl.when(kind == 2)(lambda: body(True))
  if diag_bands:
    _when_diagonal(i, j, kind, block_q, block_kv, body_diag)

  @pl.when(re_ref[t] == 1)
  def _finalize():
    for h in range(heads):
      l = l_scr[h]
      o_h = acc_scr[h] / l
      if quantize_output:
        # Round to q's dtype first, as the unfused path quantizes the BF16 o.
        o_h = o_h.astype(q_ref.dtype).astype(jnp.float32)
        amax = jnp.max(jnp.abs(o_h), axis=-1, keepdims=True)
        o_scale = fp8_scale.scale_from_amax(amax, o_ref.dtype)
        o_ref[:, h * NUM_LANES:(h + 1) * NUM_LANES] = (
            o_h / o_scale).astype(o_ref.dtype)
        oscale_ref[h] = jnp.transpose(
            jnp.broadcast_to(o_scale, (o_scale.shape[0], NUM_LANES)))[:1, :]
      else:
        o_ref[:, h * NUM_LANES:(h + 1) * NUM_LANES] = o_h.astype(o_ref.dtype)
      lse_ref[h] = jnp.transpose((m_scr[h] + jnp.log2(l)) * _LN2)[:1, :]


def _tile_grads(i, j, q_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
                lse_ref, d_ref, do_ref, q_view, kpk_scr, *, masked, bands,
                block_q, block_kv, heads, dn, dr, on_head):
  """Shared backward tile body. For each head h and ``(kv rows, q cols)`` band
  of the tile: P, dS, then ``on_head(h, kv_rows, q_cols, p_t, ds_t, do_t,
  qpk_ref)`` accumulates the wanted gradients.

  ``q_view(h)`` returns the VMEM ref holding head h's packed, roped q times
  the softmax scale times log2(e) ``[block_q, 256]`` (filling it first if
  needed), so the scores are in the forward's base 2 and dS is the gradient
  w.r.t. them.
  Operands are read from refs at each use rather than held as values, which
  would spill. Scores are laid out ``[block_kv, block_q]``.
  """
  del dn
  dims = (((1,), (1,)), ((), ()))
  pe = slice(NUM_LANES, NUM_LANES + dr)
  kpk_scr[:, pe] = k_pe_ref[...]
  if masked:
    keep = _causal_doc_mask(i, j, seg_q_ref[...], seg_kv_ref[...], mask_ref,
                            block_q, block_kv, kv_rows=True)
  for h in range(heads):
    kb, ob = 2 * NUM_LANES * h, NUM_LANES * h
    kpk_scr[:, :NUM_LANES] = kv_ref[:, kb:kb + NUM_LANES]
    q_h = q_view(h)
    for rows, cols in bands:
      s_t = jax.lax.dot_general(kpk_scr[rows], q_h[cols], dims,
                                preferred_element_type=jnp.float32)
      p_t = jnp.exp2(s_t - lse_ref[h, :, cols] * _LOG2E)
      if masked:
        p_t = jnp.where(keep[rows, cols], p_t, 0.0)
      do_t = do_ref[cols, ob:ob + NUM_LANES]
      dp_t = jax.lax.dot_general(
          kv_ref[rows, kb + NUM_LANES:kb + 2 * NUM_LANES], do_t, dims,
          preferred_element_type=jnp.float32)
      ds_t = (p_t * (dp_t - d_ref[h, :, cols]) * _LN2).astype(kpk_scr.dtype)
      on_head(h, rows, cols, p_t, ds_t, do_t, q_h)


def _tile_grads_by_kind(i, j, kind, *args, diag_bands, block_q, block_kv,
                        **kwargs):
  """``_tile_grads`` on the whole tile (kinds 1, 2) or in diagonal bands
  (kind 3)."""
  grads = functools.partial(_tile_grads, i, j, *args, block_q=block_q,
                            block_kv=block_kv, **kwargs)
  whole = ((slice(0, block_kv), slice(0, block_q)),)
  pl.when(kind == 1)(lambda: grads(masked=False, bands=whole))
  pl.when(kind == 2)(lambda: grads(masked=True, bands=whole))
  if diag_bands:
    _when_diagonal(i, j, kind, block_q, block_kv, lambda d: grads(
        masked=True, bands=_bwd_diag_bands(d, block_q, block_kv)))


def _bwd_kernel_impl(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref, dq_ref,
    dk_scr, dv_scr, dq_scr, qpk_scr, kpk_scr,
    *, scale, block_q, block_kv, heads, dn, dr, diag_bands,
    teacher_in_ref=None, teacher_out_ref=None, teacher_scr=None,
    total_heads=None, aliased_teacher=False,
):
  """Fused backward over grid (head group, kv-major live tile t)."""
  del b_ref
  g = pl.program_id(0)
  t = pl.program_id(1)
  i, j, kind = qi_ref[t], kj_ref[t], kind_ref[t]
  q_rows = pl.ds(pl.multiple_of(i * block_q, block_q), block_q)
  pe = slice(NUM_LANES, NUM_LANES + dr)
  dq_head = dn + dr
  lhs_t = (((0,), (0,)), ((), ()))

  @pl.when(bs_ref[t] == 1)
  def _init_example():
    dq_scr[...] = jnp.zeros_like(dq_scr)
    _zero_pad_lanes(qpk_scr, NUM_LANES + dr)
    _zero_pad_lanes(kpk_scr, NUM_LANES + dr)

  @pl.when(rs_ref[t] == 1)
  def _init_kv_block():
    dk_scr[...] = jnp.zeros_like(dk_scr)
    dv_scr[...] = jnp.zeros_like(dv_scr)

  if teacher_out_ref is not None:
    inv_h = jnp.float32(1.0 / float(total_heads))
    if teacher_scr is not None:
      @pl.when(kind != 0)
      def _init_teacher_scr():
        teacher_scr[...] = jnp.zeros_like(teacher_scr)
    elif aliased_teacher:
      @pl.when((g == 0) & (kind != 0))
      def _init_teacher():
        teacher_out_ref[...] = jnp.zeros_like(teacher_out_ref)

      @pl.when((g > 0) & (kind != 0))
      def _keep_teacher():
        teacher_out_ref[...] = teacher_in_ref[...]
    else:
      @pl.when(kind != 0)
      def _init_teacher_na():
        teacher_out_ref[...] = jnp.zeros_like(teacher_out_ref)

  def q_view(h):
    qpk_scr[:, :dq_head] = q_ref[:, dq_head * h:dq_head * (h + 1)]
    return qpk_scr

  def on_head(h, rows, cols, p_t, ds_t, do_t, q_h):
    if teacher_scr is not None:
      teacher_scr[rows, cols] += p_t * inv_h
    elif teacher_out_ref is not None:
      teacher_out_ref[rows, cols] += p_t * inv_h
    dv_scr[h, rows] += jnp.dot(p_t.astype(do_t.dtype), do_t,
                               preferred_element_type=jnp.float32)
    dk_scr[h, rows] += jnp.dot(ds_t, q_h[cols],
                               preferred_element_type=jnp.float32)
    dq_cols = pl.ds(pl.multiple_of(i * block_q + cols.start, NUM_LANES),
                    cols.stop - cols.start)
    dq_scr[h, dq_cols, :] += jax.lax.dot_general(
        ds_t, kpk_scr[rows], lhs_t, preferred_element_type=jnp.float32)

  args = (q_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref, lse_ref,
          d_ref, do_ref, q_view, kpk_scr)
  _tile_grads_by_kind(i, j, kind, *args, diag_bands=diag_bands,
                      block_q=block_q, block_kv=block_kv, heads=heads, dn=dn,
                      dr=dr, on_head=on_head)

  if teacher_scr is not None:
    if aliased_teacher:
      @pl.when((g == 0) & (kind != 0))
      def _store_teacher_first():
        teacher_out_ref[...] = teacher_scr[...].astype(teacher_out_ref.dtype)

      @pl.when((g > 0) & (kind != 0))
      def _store_teacher_accum():
        teacher_out_ref[...] = (
            teacher_in_ref[...].astype(jnp.float32) + teacher_scr[...]
        ).astype(teacher_out_ref.dtype)
    else:
      @pl.when(kind != 0)
      def _store_teacher_na():
        teacher_out_ref[...] = teacher_scr[...].astype(teacher_out_ref.dtype)

  @pl.when(re_ref[t] == 1)
  def _store_dkv():
    for h in range(heads):
      kb = 2 * NUM_LANES * h
      dkv_ref[:, kb:kb + NUM_LANES] = dk_scr[h, :, :NUM_LANES].astype(dkv_ref.dtype)
      dkv_ref[:, kb + NUM_LANES:kb + 2 * NUM_LANES] = dv_scr[h].astype(dkv_ref.dtype)
    dk_pe_ref[...] = sum(dk_scr[h, :, pe] for h in range(heads))

  @pl.when(ql_ref[t] == 1)
  def _store_dq():
    for h in range(heads):
      _store_unroped_dq(dq_ref.at[q_rows], dq_scr.at[h, q_rows], cos_ref,
                        sin_ref, h, dn, dr, scale)


def _bwd_kernel(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref, dq_ref,
    dk_scr, dv_scr, dq_scr, qpk_scr, kpk_scr,
    **kwargs,
):
  _bwd_kernel_impl(
      b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
      q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref,
      mask_ref, lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref, dq_ref,
      dk_scr, dv_scr, dq_scr, qpk_scr, kpk_scr, **kwargs)


def _bwd_dkv_kernel_impl(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref,
    dk_scr, dv_scr, qpk_scr, kpk_scr,
    *, scale, block_q, block_kv, heads, dn, dr, diag_bands,
    teacher_in_ref=None, teacher_out_ref=None, teacher_scr=None,
    total_heads=None, aliased_teacher=False,
):
  """Split backward, dK/dV half: grid (head group, kv-major live tile t)."""
  del b_ref, bs_ref, ql_ref, cos_ref, sin_ref, scale
  g = pl.program_id(0)
  t = pl.program_id(1)
  i, j, kind = qi_ref[t], kj_ref[t], kind_ref[t]
  pe = slice(NUM_LANES, NUM_LANES + dr)
  dq_head = dn + dr

  @pl.when(rs_ref[t] == 1)
  def _init():
    dk_scr[...] = jnp.zeros_like(dk_scr)
    dv_scr[...] = jnp.zeros_like(dv_scr)
    _zero_pad_lanes(qpk_scr, NUM_LANES + dr)
    _zero_pad_lanes(kpk_scr, NUM_LANES + dr)

  if teacher_out_ref is not None:
    inv_h = jnp.float32(1.0 / float(total_heads))
    if teacher_scr is not None:
      @pl.when(kind != 0)
      def _init_teacher_scr():
        teacher_scr[...] = jnp.zeros_like(teacher_scr)
    elif aliased_teacher:
      @pl.when((g == 0) & (kind != 0))
      def _init_teacher():
        teacher_out_ref[...] = jnp.zeros_like(teacher_out_ref)

      @pl.when((g > 0) & (kind != 0))
      def _keep_teacher():
        teacher_out_ref[...] = teacher_in_ref[...]
    else:
      @pl.when(kind != 0)
      def _init_teacher_na():
        teacher_out_ref[...] = jnp.zeros_like(teacher_out_ref)

  def q_view(h):
    qpk_scr[:, :dq_head] = q_ref[:, dq_head * h:dq_head * (h + 1)]
    return qpk_scr

  def on_head(h, rows, cols, p_t, ds_t, do_t, q_h):
    if teacher_scr is not None:
      teacher_scr[rows, cols] += p_t * inv_h
    elif teacher_out_ref is not None:
      teacher_out_ref[rows, cols] += p_t * inv_h
    dv_scr[h, rows] += jnp.dot(p_t.astype(do_t.dtype), do_t,
                               preferred_element_type=jnp.float32)
    dk_scr[h, rows] += jnp.dot(ds_t, q_h[cols],
                               preferred_element_type=jnp.float32)

  args = (q_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref, lse_ref,
          d_ref, do_ref, q_view, kpk_scr)
  _tile_grads_by_kind(i, j, kind, *args, diag_bands=diag_bands,
                      block_q=block_q, block_kv=block_kv, heads=heads, dn=dn,
                      dr=dr, on_head=on_head)

  if teacher_scr is not None:
    if aliased_teacher:
      @pl.when((g == 0) & (kind != 0))
      def _store_teacher_first():
        teacher_out_ref[...] = teacher_scr[...].astype(teacher_out_ref.dtype)

      @pl.when((g > 0) & (kind != 0))
      def _store_teacher_accum():
        teacher_out_ref[...] = (
            teacher_in_ref[...].astype(jnp.float32) + teacher_scr[...]
        ).astype(teacher_out_ref.dtype)
    else:
      @pl.when(kind != 0)
      def _store_teacher_na():
        teacher_out_ref[...] = teacher_scr[...].astype(teacher_out_ref.dtype)

  @pl.when(re_ref[t] == 1)
  def _store():
    for h in range(heads):
      kb = 2 * NUM_LANES * h
      dkv_ref[:, kb:kb + NUM_LANES] = dk_scr[h, :, :NUM_LANES].astype(dkv_ref.dtype)
      dkv_ref[:, kb + NUM_LANES:kb + 2 * NUM_LANES] = dv_scr[h].astype(dkv_ref.dtype)
    dk_pe_ref[...] = sum(dk_scr[h, :, pe] for h in range(heads))


def _bwd_dkv_kernel(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref,
    dk_scr, dv_scr, qpk_scr, kpk_scr,
    **kwargs,
):
  _bwd_dkv_kernel_impl(
      b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
      q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref,
      mask_ref, lse_ref, d_ref, do_ref, dkv_ref, dk_pe_ref,
      dk_scr, dv_scr, qpk_scr, kpk_scr, **kwargs)


def _make_bwd_teacher_kernel(
    *, is_fused: bool, total_heads: int, aliased_teacher: bool,
    has_teacher_scr: bool, **kernel_args,
):
  """Wraps ``_bwd_kernel_impl`` / ``_bwd_dkv_kernel_impl`` with teacher refs."""
  n_pref = len(_SCHEDULE_KEYS)
  n_base_in = 11  # q, cos, sin, kv, k_pe, seg_q, seg_kv, mask_bits, lse, d, do
  n_out_base = 3 if is_fused else 2

  def _kern(*refs):
    pref = refs[:n_pref]
    idx = n_pref
    base_in = refs[idx:idx + n_base_in]
    idx += n_base_in
    teacher_in_ref = refs[idx]
    idx += 1
    base_out = refs[idx:idx + n_out_base]
    idx += n_out_base
    teacher_out_ref = refs[idx]
    idx += 1
    scratch = refs[idx:]
    if has_teacher_scr:
      teacher_scr = scratch[-1]
      scratch = scratch[:-1]
    else:
      teacher_scr = None
    impl = _bwd_kernel_impl if is_fused else _bwd_dkv_kernel_impl
    impl(
        *pref, *base_in, *base_out, *scratch,
        teacher_in_ref=teacher_in_ref, teacher_out_ref=teacher_out_ref,
        teacher_scr=teacher_scr, total_heads=total_heads,
        aliased_teacher=aliased_teacher, **kernel_args,
    )

  return _kern


def _bwd_dq_kernel(
    b_ref, qi_ref, kj_ref, kind_ref, rs_ref, re_ref, bs_ref, ql_ref,
    q_ref, cos_ref, sin_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref,
    lse_ref, d_ref, do_ref, dq_ref,
    dq_scr, qpk_scr, kpk_scr,
    *, scale, block_q, block_kv, heads, dn, dr, diag_bands,
):
  """Split backward, dQ half: grid (head group, q-major live tile t)."""
  del b_ref, bs_ref, ql_ref
  t = pl.program_id(1)
  i, j, kind = qi_ref[t], kj_ref[t], kind_ref[t]
  dq_head = dn + dr
  lhs_t = (((0,), (0,)), ((), ()))

  @pl.when(rs_ref[t] == 1)
  def _init():
    dq_scr[...] = jnp.zeros_like(dq_scr)
    _zero_pad_lanes(kpk_scr, NUM_LANES + dr)
    for h in range(heads):
      qpk_scr[h, :, :dq_head] = q_ref[:, dq_head * h:dq_head * (h + 1)]
      _zero_pad_lanes(qpk_scr, NUM_LANES + dr, h)

  def on_head(h, rows, cols, p_t, ds_t, do_t, q_h):
    del p_t, do_t, q_h
    dq_scr[h, cols] += jax.lax.dot_general(
        ds_t, kpk_scr[rows], lhs_t, preferred_element_type=jnp.float32)

  args = (q_ref, kv_ref, k_pe_ref, seg_q_ref, seg_kv_ref, mask_ref, lse_ref,
          d_ref, do_ref, lambda h: qpk_scr.at[h], kpk_scr)
  _tile_grads_by_kind(i, j, kind, *args, diag_bands=diag_bands,
                      block_q=block_q, block_kv=block_kv, heads=heads, dn=dn,
                      dr=dr, on_head=on_head)

  @pl.when(re_ref[t] == 1)
  def _store():
    for h in range(heads):
      _store_unroped_dq(dq_ref, dq_scr.at[h], cos_ref, sin_ref, h, dn, dr,
                        scale)


def _rope_kernel(q_ref, cos_ref, sin_ref, o_ref, *, heads, dn, dr, scale):
  """Pair rope on each head's q_pe lanes of one ``[rows, heads * (dn + dr)]``
  block, then times ``scale`` in f32 before the one cast to o's dtype."""
  cos, sin = cos_ref[...], sin_ref[...]
  o_ref[...] = (q_ref[...].astype(jnp.float32) * scale).astype(o_ref.dtype)
  for h in range(heads):
    pe = slice((dn + dr) * h + dn, (dn + dr) * (h + 1))
    o_ref[:, pe] = (_rope(q_ref[:, pe], cos, sin) * scale).astype(o_ref.dtype)


def _rope_packed(q, cos, sin, dr, *, scale, interpret):
  """The pair rope on every head's q_pe lanes of packed q ``[B, S, H*(128+Dr)]``,
  then all of q times ``scale``.

  A Pallas kernel rather than XLA: XLA's fusion of the pair swap on this
  layout runs several times slower than the HBM roofline. Large blocks: on
  TPU7x at B 8, S 4K, H 128, 1024 rows x 16 heads take 1.33 ms per pass,
  512 x 4 2.38 ms; a plain copy 1.24 ms.
  """
  b, s, width = q.shape
  dn = NUM_LANES
  h = width // (dn + dr)
  rows, hp = _rope_blocks(s, h, dr, q.dtype.itemsize)
  cap = _vmem_capacity_bytes()
  return pl.pallas_call(
      functools.partial(_rope_kernel, heads=hp, dn=dn, dr=dr, scale=scale),
      grid=(b, s // rows, h // hp),
      in_specs=[
          pl.BlockSpec((None, rows, hp * (dn + dr)), lambda b_, r, g: (b_, r, g)),
          pl.BlockSpec((None, rows, dr), lambda b_, r, g: (b_, r, 0)),
          pl.BlockSpec((None, rows, dr), lambda b_, r, g: (b_, r, 0)),
      ],
      out_specs=pl.BlockSpec((None, rows, hp * (dn + dr)), lambda b_, r, g: (b_, r, g)),
      out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel", "parallel"),
          vmem_limit_bytes=(None if cap is None
                            else int(_VMEM_LIMIT_FRACTION * cap))),
      interpret=interpret, name="mla_rope_q",
  )(q, cos, sin)


def _round_up(x, m):
  return -(-x // m) * m


def _fused_bwd_vmem_bytes(s, block_q, block_kv, heads, dr, itemsize,
                          *, has_teacher=False, teacher_itemsize=4):
  """VMEM of the fused backward: S-resident terms plus double-buffered tiles."""
  q_w = _round_up(heads * (NUM_LANES + dr), NUM_LANES)
  resident = (heads * s * 2 * NUM_LANES * 4      # dq scratch, f32
              + 2 * s * q_w * itemsize)          # dq output block
  tiles = 2 * (block_q * q_w * itemsize                         # q
               + 2 * block_kv * heads * 2 * NUM_LANES * itemsize  # kv, dkv
               + block_q * heads * NUM_LANES * itemsize         # do
               + block_kv * NUM_LANES * 4                       # dk_pe
               + 2 * block_q * NUM_LANES * 4)                   # cos, sin
  if has_teacher:
    # Double-buffered in + out teacher tiles for aliased in-place accumulation.
    tiles += 4 * block_q * block_kv * teacher_itemsize
  scratch = (heads * block_kv * 3 * NUM_LANES * 4                # dk, dv
             + (block_q + block_kv) * 2 * NUM_LANES * itemsize)  # packed q, k
  if has_teacher and teacher_itemsize < 4:
    # f32 per-step head accumulator scratch avoids per-head bf16 rounding bias.
    scratch += block_q * block_kv * 4
  return resident + tiles + scratch


# The fused backward runs when _fused_bwd_vmem_bytes is at most this fraction
# of VMEM: the estimate counts only the named buffers, not the kernel's live
# temporaries (the f32 scores, probabilities and their gradients), which need
# the room left below _VMEM_LIMIT_FRACTION.
_FUSED_BWD_VMEM_BUDGET = 0.8

# Used when no TPU is attached (interpret mode, or a host without a JAX TPU
# backend): TPU7x per-core VMEM.
_DEFAULT_VMEM_BYTES = 64 << 20


def _fit_block(s, block):
  """The largest of block, block / 2, ..., 128 that divides S."""
  while block > NUM_LANES and s % block:
    block //= 2
  return block


def _heads_per_step(heads, dr, most):
  """The largest of 16, 8, 4, 2, 1 (at most ``most``) that divides H and packs
  q."""
  for n in (16, 8, 4, 2, 1):
    if n <= most and heads % n == 0 and (n * (NUM_LANES + dr)) % NUM_LANES == 0:
      return n
  raise ValueError(
      f"no heads_per_step <= {most} in (16, 8, 4, 2, 1) divides H={heads} with "
      f"heads_per_step * {NUM_LANES + dr} a multiple of {NUM_LANES}; "
      "Dr = 32 or 96 needs H % 4 == 0, Dr = 64 needs H % 2 == 0")


def _rope_blocks(s, heads, dr, itemsize):
  """``(rows, heads_per_step)`` for ``_rope_packed``: the most rows, then the
  most heads, that fit the VMEM limit. A step holds q's block in and out (double
  buffered), its f32 copy in the kernel, and f32 cos / sin rows (double
  buffered, lane-padded)."""
  limit = _VMEM_LIMIT_FRACTION * (_vmem_capacity_bytes() or _DEFAULT_VMEM_BYTES)
  widest = _heads_per_step(heads, dr, 16)
  for rows in (r for r in (1024, 512, 256, 128) if s % r == 0):
    hp = widest
    while True:
      width = hp * (NUM_LANES + dr)
      # 16 = cos and sin, 2 buffers each, 4 bytes.
      if rows * (width * (4 * itemsize + 4)
                 + 16 * _round_up(dr, NUM_LANES)) <= limit:
        return rows, hp
      try:
        hp = _heads_per_step(heads, dr, hp - 1)
      except ValueError:  # No smaller head count packs q.
        break
  raise ValueError(
      f"no q rope block of 128 to 1024 rows fits {limit / 2**20:.0f} MiB of "
      f"VMEM at S={s}, H={heads}, Dr={dr}, {itemsize}-byte q")


def forward_tiles(s, heads, dr):
  """``(block_q, block_kv, heads_per_step)`` for ``mla_splash_fwd``."""
  return _fit_block(s, 1024), _fit_block(s, 1024), _heads_per_step(heads, dr, 4)


def backward_tiles(s, heads, dr, itemsize=2, *, has_teacher=False,
                   teacher_itemsize=4):
  """``(block_q, block_kv, heads_per_step, split)`` for ``mla_splash_bwd``.

  The fused backward at 4 heads x 1024 / 512 when it fits, else at 2 heads x
  1024 / 1024, else the split backward at 4 heads x 1024 / 1024 (with
  ``block_kv`` capped at 512 when ``has_teacher=True`` so double-buffered
  teacher tiles stay well within VMEM).
  """
  cap = _vmem_capacity_bytes() or _DEFAULT_VMEM_BYTES
  if has_teacher:
    for most, bq, bkv in (
        (4, 1024, 512),
        (4, 512, 512),
        (2, 1024, 512),
        (2, 512, 512),
    ):
      try:
        hp = _heads_per_step(heads, dr, most)
      except ValueError:  # Cannot pack q, e.g. 2 heads at Dr 32 / 96.
        continue
      bq, bkv = _fit_block(s, bq), _fit_block(s, bkv)
      est = (
          _fused_bwd_vmem_bytes(s, bq, bkv, hp, dr, itemsize,
                                has_teacher=True,
                                teacher_itemsize=teacher_itemsize)
          + 4 * bq * bkv * 4  # live f32 s/p/dp/ds + teacher RMW temporaries
      )
      if est <= _VMEM_LIMIT_FRACTION * cap:
        return bq, bkv, hp, False
    return (_fit_block(s, 1024), _fit_block(s, 512),
            _heads_per_step(heads, dr, 4), True)
  for most, bq, bkv in ((4, 1024, 512), (2, 1024, 1024)):
    try:
      hp = _heads_per_step(heads, dr, most)
    except ValueError:  # Cannot pack q, e.g. 2 heads at Dr 32 / 96.
      continue
    bq, bkv = _fit_block(s, bq), _fit_block(s, bkv)
    if (_fused_bwd_vmem_bytes(s, bq, bkv, hp, dr, itemsize)
        <= _FUSED_BWD_VMEM_BUDGET * cap):
      return bq, bkv, hp, False
  return (_fit_block(s, 1024), _fit_block(s, 1024),
          _heads_per_step(heads, dr, 4), True)


def _check(q, kv, block_q, block_kv, heads, dr, mask_bits):
  """Validates shapes; returns ``(B, S, H, Dn)``."""
  if dr % 8 or not 0 < dr <= NUM_LANES:
    raise ValueError(f"Dr={dr} must be a multiple of 8 in [8, {NUM_LANES}]")
  if block_q % NUM_LANES or block_kv % NUM_LANES:
    raise ValueError(
        f"block_q={block_q} and block_kv={block_kv} must be multiples of "
        f"{NUM_LANES}")
  b, s, hq = q.shape
  dn = NUM_LANES
  h = hq // (dn + dr)
  if hq != h * (dn + dr) or kv.shape != (b, s, h * 2 * NUM_LANES):
    raise ValueError(f"bad shapes: q {q.shape}, kv {kv.shape}, Dr {dr}")
  if heads < 1 or h % heads or (heads * (dn + dr)) % NUM_LANES:
    raise ValueError(
        f"heads_per_step={heads} must divide H={h} and make "
        f"heads * {dn + dr} a multiple of {NUM_LANES}")
  if s % block_q or s % block_kv:
    raise ValueError(f"S={s} must divide by block_q={block_q}, block_kv={block_kv}")
  if mask_bits is not None:
    words = pl.cdiv(s, _KEYS_PER_WORD_BLOCK) * NUM_LANES
    if mask_bits.shape != (b, s, words) or mask_bits.dtype != jnp.int32:
      raise ValueError(
          f"mask_bits must be int32 {(b, s, words)} (pack_mask_bits), got "
          f"{mask_bits.dtype} {mask_bits.shape}")
    if _KEYS_PER_WORD_BLOCK % block_kv:
      raise ValueError(
          f"block_kv={block_kv} must divide {_KEYS_PER_WORD_BLOCK} with "
          "mask_bits: a tile reads one word block")
  return b, s, h, dn


def _sched_spec(fn):
  """BlockSpec index map on grid (g, t) reading the schedule refs."""
  def index_map(g, t, b_ref, qi_ref, kj_ref, *_):
    return fn(g, b_ref[t], qi_ref[t], kj_ref[t])
  return index_map


def _mask_bits_spec(mask_bits, block_q, block_kv):
  """A tile's ``mask_bits`` block: its q rows x the word block of its keys."""
  if mask_bits is None:
    return None
  return pl.BlockSpec(
      (None, block_q, NUM_LANES),
      _sched_spec(lambda g, b_, i, j: (b_, i, j * block_kv // _KEYS_PER_WORD_BLOCK)))


def _bytes(arrays):
  return sum(x.size * x.dtype.itemsize for x in arrays if x is not None)


def _grid_steps(num_active, sched, interpret):
  # Interpret mode has no dynamic grid; it walks the padded schedule (kind-0
  # steps do nothing).
  return sched["b"].shape[0] if interpret else num_active


@functools.partial(
    jax.jit, static_argnames=("scale", "block_q", "block_kv", "heads_per_step",
                                "diag_skip", "interpret", "quantize_output"))
def mla_splash_fwd(q, kv, k_pe, cos, sin, segment_ids, *, scale,
                   mask_bits=None, block_q=1024, block_kv=1024,
                   heads_per_step=4, diag_skip=True, interpret=False,
                   quantize_output=False):
  """Causal, document-masked MLA attention on packed q (see module docstring).

  Args:
    q: ``[B, S, H * (128 + Dr)]`` from ``wq_b``; per head ``[q_nope | q_pe]``,
      q_pe before rope.
    kv: ``[B, S, H * 256]``, per head ``[k_nope | v]``.
    k_pe: ``[B, S, Dr]`` after rope.
    cos, sin: ``[B, S, Dr]`` f32 per-token rope tables in pair layout,
      ``cos = [c0, c0, c1, c1, ...]`` and ``sin = [-s0, s0, -s1, s1, ...]``.
    segment_ids: ``[B, S]`` document ids.
    scale: Softmax scale, usually ``1 / sqrt(128 + Dr)``.
    mask_bits: Optional runtime keep-mask, ``pack_mask_bits`` of ``[B, S, S]``;
      combined with the causal / document mask. None = no runtime mask.
    block_q, block_kv: Q and K/V tile lengths.
    heads_per_step: Heads processed per grid step.
    diag_skip: Skip the fully masked part of diagonal tiles, in bands of
      ``_DIAG_BAND`` rows, when ``block_kv`` divides ``block_q`` (else they run
      as other masked tiles). Same math up to summation order.
    interpret: Run in Pallas interpret mode (CPU).
    quantize_output: Write o in e4m3 plus scales in the kernel epilogue.

  Returns:
    ``(o, lse)``: o ``[B, S, H * 128]`` (feeds ``wo``) and the log-sum-exp
    ``[B, H, 1, S]`` f32 for the backward. With ``quantize_output``,
    ``(o_q, o_scale, lse)``: o_q e4m3 and o_scale ``[B, H, 1, S]`` f32, one
    scale per token and head.
  """
  dr = k_pe.shape[-1]
  heads = heads_per_step
  b, s, h, dn = _check(q, kv, block_q, block_kv, heads, dr, mask_bits)
  width = 2 * NUM_LANES
  segment_ids = segment_ids.astype(jnp.int32)
  diag_bands = _uses_diag_bands(diag_skip, block_q, block_kv)
  num_active, sched = _schedule(segment_ids, block_q, block_kv, kv_major=False,
                                diag_bands=diag_bands, mask_bits=mask_bits)

  in_specs = [
      pl.BlockSpec((None, block_q, heads * (dn + dr)), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
      pl.BlockSpec((None, block_q, dr), _sched_spec(lambda g, b_, i, j: (b_, i, 0))),
      pl.BlockSpec((None, block_q, dr), _sched_spec(lambda g, b_, i, j: (b_, i, 0))),
      pl.BlockSpec((None, block_kv, heads * width), _sched_spec(lambda g, b_, i, j: (b_, j, g))),
      pl.BlockSpec((None, block_kv, dr), _sched_spec(lambda g, b_, i, j: (b_, j, 0))),
      pl.BlockSpec((None, block_q, 1), _sched_spec(lambda g, b_, i, j: (b_, i, 0))),
      pl.BlockSpec((None, 1, block_kv), _sched_spec(lambda g, b_, i, j: (b_, 0, j))),
      _mask_bits_spec(mask_bits, block_q, block_kv),
  ]
  out_specs = [
      pl.BlockSpec((None, block_q, heads * NUM_LANES), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
      pl.BlockSpec((None, heads, 1, block_q), _sched_spec(lambda g, b_, i, j: (b_, g, 0, i))),
  ]
  out_shape = [jax.ShapeDtypeStruct((b, s, h * NUM_LANES), q.dtype),
               jax.ShapeDtypeStruct((b, h, 1, s), jnp.float32)]
  if quantize_output:
    out_specs.append(out_specs[1])
    out_shape = [jax.ShapeDtypeStruct((b, s, h * NUM_LANES), jnp.float8_e4m3fn),
                 out_shape[1], out_shape[1]]
  operands = (q, cos, sin, kv, k_pe, segment_ids[:, :, None],
              segment_ids[:, None, :], mask_bits)
  tile_heads = sched["b"].shape[0] * h
  cost = pl.CostEstimate(
      flops=tile_heads * 2 * block_q * block_kv * (width + NUM_LANES),
      transcendentals=tile_heads * block_q * block_kv,
      bytes_accessed=_bytes(operands)
      + sum(int(np.prod(o.shape)) * o.dtype.itemsize for o in out_shape))
  cap = _vmem_capacity_bytes()
  outs = pl.pallas_call(
      functools.partial(_fwd_kernel, scale=scale, block_q=block_q,
                        block_kv=block_kv, heads=heads, dn=dn, dr=dr,
                        diag_bands=diag_bands, quantize_output=quantize_output),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=len(_SCHEDULE_KEYS),
          grid=(h // heads, _grid_steps(num_active, sched, interpret)),
          in_specs=in_specs, out_specs=out_specs,
          scratch_shapes=[
              pltpu.VMEM((heads, block_q, NUM_LANES), jnp.float32),
              pltpu.VMEM((heads, block_q, NUM_LANES), jnp.float32),
              pltpu.VMEM((heads, block_q, NUM_LANES), jnp.float32),
              pltpu.VMEM((heads, block_q, width), q.dtype),
              pltpu.VMEM((block_kv, width), q.dtype),
          ]),
      out_shape=out_shape,
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          vmem_limit_bytes=(None if cap is None
                            else int(_VMEM_LIMIT_FRACTION * cap))),
      cost_estimate=cost, interpret=interpret, name="mla_splash_fwd",
  )(*(sched[k] for k in _SCHEDULE_KEYS), *operands)
  if quantize_output:
    o_q, lse, o_scale = outs  # kernel output order: o, lse, scale
    return o_q, o_scale, lse
  return outs


@functools.partial(
    jax.jit, static_argnames=("scale", "block_q", "block_kv", "heads_per_step",
                                "split", "diag_skip", "return_teacher",
                                "teacher_dtype", "_aliased_teacher",
                                "interpret"))
def mla_splash_bwd(q, kv, k_pe, cos, sin, segment_ids, o, lse, do, *,
                   scale, mask_bits=None, block_q=1024, block_kv=1024,
                   heads_per_step=2, split=None, diag_skip=True,
                   return_teacher=False, teacher_dtype=jnp.float32,
                   _aliased_teacher=None, interpret=False):
  """Backward of ``mla_splash_fwd``.

  Args:
    q, kv, k_pe, cos, sin, segment_ids, scale, mask_bits: As for
      ``mla_splash_fwd``.
    o, lse: ``mla_splash_fwd``'s outputs.
    do: ``[B, S, H * 128]``, the gradient of ``o``.
    block_q, block_kv, heads_per_step, diag_skip, interpret: As for the
      forward; with ``diag_skip``, kv bands of diagonal tiles run on only the
      q suffix that sees them.
    split: Use the two-kernel backward (dK/dV, then dQ) instead of the fused
      one. ``None`` picks the fused kernel when ``_fused_bwd_vmem_bytes`` fits
      the VMEM budget, and the split one otherwise.
    return_teacher: If True, also accumulates and returns the head-averaged
      attention distribution ``teacher_kv [B, S_kv, S_q]`` (kv-major) of dtype
      ``teacher_dtype`` with zero extra QK matmuls.
    teacher_dtype: Dtype of the returned ``teacher_kv`` buffer (default f32).

  Returns:
    ``(dq, dkv, dk_pe)`` when ``return_teacher=False``, or
    ``(dq, dkv, dk_pe, teacher_kv)`` when ``return_teacher=True``.
  """
  dr = k_pe.shape[-1]
  heads = heads_per_step
  b, s, h, dn = _check(q, kv, block_q, block_kv, heads, dr, mask_bits)
  width = 2 * NUM_LANES
  qw = heads * (dn + dr)
  segment_ids = segment_ids.astype(jnp.int32)
  d = jnp.einsum("bshd,bshd->bhs",
                 do.reshape(b, s, h, NUM_LANES).astype(jnp.float32),
                 o.reshape(b, s, h, NUM_LANES).astype(jnp.float32))[:, :, None, :]
  cap = _vmem_capacity_bytes()
  teacher_itemsize = jnp.dtype(teacher_dtype).itemsize
  if split is None:
    if return_teacher:
      est = (
          _fused_bwd_vmem_bytes(s, block_q, block_kv, heads, dr,
                                q.dtype.itemsize, has_teacher=True,
                                teacher_itemsize=teacher_itemsize)
          + 4 * block_q * block_kv * 4
      )
      split = cap is not None and est > _VMEM_LIMIT_FRACTION * cap
    else:
      split = cap is not None and _fused_bwd_vmem_bytes(
          s, block_q, block_kv, heads, dr,
          q.dtype.itemsize) > _FUSED_BWD_VMEM_BUDGET * cap
  params = pltpu.CompilerParams(
      dimension_semantics=("parallel", "arbitrary"),
      vmem_limit_bytes=(None if cap is None
                        else int(_VMEM_LIMIT_FRACTION * cap)))
  diag_bands = _uses_diag_bands(diag_skip, block_q, block_kv)
  kernel_args = dict(scale=scale, block_q=block_q, block_kv=block_kv,
                     heads=heads, dn=dn, dr=dr, diag_bands=diag_bands)
  # q is roped once here rather than in every tile, and scaled as the forward
  # scales it (one cast of the f32 product), so the scores see q rounded as
  # the forward rounds it. The kernels return dq passed back through the scale
  # and the rope (its transpose: the rope with sin negated).
  operands = (_rope_packed(q, cos, sin, dr, scale=scale * _LOG2E,
                           interpret=interpret),
              cos, sin, kv, k_pe, segment_ids[:, None, :],
              segment_ids[:, :, None], mask_bits, lse, d, do)
  in_specs = [
      pl.BlockSpec((None, block_q, qw), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
      pl.BlockSpec((None, block_q, dr), _sched_spec(lambda g, b_, i, j: (b_, i, 0))),
      pl.BlockSpec((None, block_q, dr), _sched_spec(lambda g, b_, i, j: (b_, i, 0))),
      pl.BlockSpec((None, block_kv, heads * width), _sched_spec(lambda g, b_, i, j: (b_, j, g))),
      pl.BlockSpec((None, block_kv, dr), _sched_spec(lambda g, b_, i, j: (b_, j, 0))),
      pl.BlockSpec((None, 1, block_q), _sched_spec(lambda g, b_, i, j: (b_, 0, i))),
      pl.BlockSpec((None, block_kv, 1), _sched_spec(lambda g, b_, i, j: (b_, j, 0))),
      _mask_bits_spec(mask_bits, block_q, block_kv),
      pl.BlockSpec((None, heads, 1, block_q), _sched_spec(lambda g, b_, i, j: (b_, g, 0, i))),
      pl.BlockSpec((None, heads, 1, block_q), _sched_spec(lambda g, b_, i, j: (b_, g, 0, i))),
      pl.BlockSpec((None, block_q, heads * NUM_LANES), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
  ]
  dkv_out_specs = [
      pl.BlockSpec((None, block_kv, heads * width), _sched_spec(lambda g, b_, i, j: (b_, j, g))),
      pl.BlockSpec((None, None, block_kv, dr), _sched_spec(lambda g, b_, i, j: (b_, g, j, 0))),
  ]
  dkv_shapes = [jax.ShapeDtypeStruct(kv.shape, kv.dtype),
                jax.ShapeDtypeStruct((b, h // heads, s, dr), jnp.float32)]
  dkv_scratch = [pltpu.VMEM((heads, block_kv, width), jnp.float32),
                 pltpu.VMEM((heads, block_kv, NUM_LANES), jnp.float32)]
  in_bytes = _bytes(operands)
  out_bytes = (kv.size + q.size) * q.dtype.itemsize + b * (h // heads) * s * dr * 4

  def cost(num_steps, matmuls):
    tile_heads = num_steps * h
    return pl.CostEstimate(
        flops=tile_heads * 2 * block_q * block_kv * matmuls * NUM_LANES,
        transcendentals=tile_heads * block_q * block_kv,
        bytes_accessed=in_bytes + out_bytes)

  num_kv_major, kv_sched = _schedule(segment_ids, block_q, block_kv,
                                     kv_major=True, diag_bands=diag_bands,
                                     mask_bits=mask_bits)
  kv_grid = (h // heads, _grid_steps(num_kv_major, kv_sched, interpret))
  kv_steps = kv_sched["b"].shape[0]
  kv_prefetch = tuple(kv_sched[k] for k in _SCHEDULE_KEYS)

  if return_teacher:
    # Strict lower bound on live tiles per head-group pass (always-kept diagonal
    # tiles >= max(nq, nk) per example). Require >= 4 so aliased HBM write->read
    # across head groups has sufficient pipeline separation; fall back to a
    # non-aliased [B, G, S, S] reduction for tiny shapes and interpret mode.
    use_aliased = (
        (not interpret) and (b * max(s // block_q, s // block_kv) >= 4)
        if _aliased_teacher is None
        else bool(_aliased_teacher)
    )
    if use_aliased:
      teacher_init = jnp.zeros((b, s, s), dtype=teacher_dtype)
      teacher_spec = pl.BlockSpec(
          (None, block_kv, block_q), _sched_spec(lambda g, b_, i, j: (b_, j, i)))
      teacher_shape = jax.ShapeDtypeStruct((b, s, s), teacher_dtype)
      teacher_params = pltpu.CompilerParams(
          dimension_semantics=("arbitrary", "arbitrary"),
          vmem_limit_bytes=(None if cap is None
                            else int(_VMEM_LIMIT_FRACTION * cap)))
    else:
      teacher_init = jnp.zeros((b, h // heads, s, s), dtype=teacher_dtype)
      teacher_spec = pl.BlockSpec(
          (None, None, block_kv, block_q),
          _sched_spec(lambda g, b_, i, j: (b_, g, j, i)))
      teacher_shape = jax.ShapeDtypeStruct((b, h // heads, s, s), teacher_dtype)
      teacher_params = params

    # Count only non-None operand leaves so input_output_aliases is exact for
    # both dense (mask_bits=None) and sparse (mask_bits=Array) calls.
    teacher_in_idx = len(jax.tree_util.tree_leaves((*kv_prefetch, *operands)))
    t_operands = operands + (teacher_init,)
    t_in_specs = in_specs + [teacher_spec]
    has_teacher_scr = jnp.dtype(teacher_dtype) != jnp.float32
    t_extra_scratch = (
        [pltpu.VMEM((block_kv, block_q), jnp.float32)] if has_teacher_scr else []
    )

    if not split:
      bwd_fn = _make_bwd_teacher_kernel(
          is_fused=True, total_heads=h, aliased_teacher=use_aliased,
          has_teacher_scr=has_teacher_scr, **kernel_args)
      dkv, dk_pe_h, dq, teacher_raw = pl.pallas_call(
          bwd_fn,
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=len(_SCHEDULE_KEYS), grid=kv_grid,
              in_specs=t_in_specs,
              out_specs=dkv_out_specs + [
                  pl.BlockSpec((None, s, qw), _sched_spec(lambda g, b_, i, j: (b_, 0, g))),
                  teacher_spec],
              scratch_shapes=dkv_scratch + [
                  pltpu.VMEM((heads, s, width), jnp.float32),
                  pltpu.VMEM((block_q, width), q.dtype),
                  pltpu.VMEM((block_kv, width), q.dtype)] + t_extra_scratch),
          out_shape=dkv_shapes + [jax.ShapeDtypeStruct(q.shape, q.dtype), teacher_shape],
          input_output_aliases={teacher_in_idx: 3},
          compiler_params=teacher_params, cost_estimate=cost(kv_steps, 8),
          interpret=interpret, name="mla_splash_bwd_teacher",
      )(*kv_prefetch, *t_operands)
    else:
      dkv_fn = _make_bwd_teacher_kernel(
          is_fused=False, total_heads=h, aliased_teacher=use_aliased,
          has_teacher_scr=has_teacher_scr, **kernel_args)
      dkv, dk_pe_h, teacher_raw = pl.pallas_call(
          dkv_fn,
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=len(_SCHEDULE_KEYS), grid=kv_grid,
              in_specs=t_in_specs, out_specs=dkv_out_specs + [teacher_spec],
              scratch_shapes=dkv_scratch + [
                  pltpu.VMEM((block_q, width), q.dtype),
                  pltpu.VMEM((block_kv, width), q.dtype)] + t_extra_scratch),
          out_shape=dkv_shapes + [teacher_shape],
          input_output_aliases={teacher_in_idx: 2},
          compiler_params=teacher_params, cost_estimate=cost(kv_steps, 6),
          interpret=interpret, name="mla_splash_bwd_dkv_teacher",
      )(*kv_prefetch, *t_operands)
      num_q_major, q_sched = _schedule(segment_ids, block_q, block_kv,
                                       kv_major=False, diag_bands=diag_bands,
                                       mask_bits=mask_bits)
      dq = pl.pallas_call(
          functools.partial(_bwd_dq_kernel, **kernel_args),
          grid_spec=pltpu.PrefetchScalarGridSpec(
              num_scalar_prefetch=len(_SCHEDULE_KEYS),
              grid=(h // heads, _grid_steps(num_q_major, q_sched, interpret)),
              in_specs=in_specs,
              out_specs=pl.BlockSpec((None, block_q, qw), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
              scratch_shapes=[pltpu.VMEM((heads, block_q, width), jnp.float32),
                              pltpu.VMEM((heads, block_q, width), q.dtype),
                              pltpu.VMEM((block_kv, width), q.dtype)]),
          out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
          compiler_params=params, cost_estimate=cost(q_sched["b"].shape[0], 5),
          interpret=interpret, name="mla_splash_bwd_dq",
      )(*(q_sched[k] for k in _SCHEDULE_KEYS), *operands)
    teacher_kv = (
        teacher_raw
        if use_aliased
        else jnp.sum(teacher_raw.astype(jnp.float32), axis=1).astype(teacher_dtype)
    )
    return dq, dkv, dk_pe_h.sum(axis=1).astype(k_pe.dtype), teacher_kv

  if not split:
    # Matmul lanes per tile and head: QK^T 256, dV 128, dP 128, dK 256, dQ 256.
    dkv, dk_pe_h, dq = pl.pallas_call(
        functools.partial(_bwd_kernel, **kernel_args),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(_SCHEDULE_KEYS), grid=kv_grid,
            in_specs=in_specs,
            out_specs=dkv_out_specs + [
                pl.BlockSpec((None, s, qw), _sched_spec(lambda g, b_, i, j: (b_, 0, g)))],
            scratch_shapes=dkv_scratch + [
                pltpu.VMEM((heads, s, width), jnp.float32),
                pltpu.VMEM((block_q, width), q.dtype),
                pltpu.VMEM((block_kv, width), q.dtype)]),
        out_shape=dkv_shapes + [jax.ShapeDtypeStruct(q.shape, q.dtype)],
        compiler_params=params, cost_estimate=cost(kv_steps, 8),
        interpret=interpret, name="mla_splash_bwd",
    )(*kv_prefetch, *operands)
  else:
    # dK/dV: QK^T 256, dV 128, dP 128, dK 256 lanes; dQ: QK^T, dP, dQ.
    dkv, dk_pe_h = pl.pallas_call(
        functools.partial(_bwd_dkv_kernel, **kernel_args),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(_SCHEDULE_KEYS), grid=kv_grid,
            in_specs=in_specs, out_specs=dkv_out_specs,
            scratch_shapes=dkv_scratch + [
                pltpu.VMEM((block_q, width), q.dtype),
                pltpu.VMEM((block_kv, width), q.dtype)]),
        out_shape=dkv_shapes, compiler_params=params,
        cost_estimate=cost(kv_steps, 6), interpret=interpret,
        name="mla_splash_bwd_dkv",
    )(*kv_prefetch, *operands)
    num_q_major, q_sched = _schedule(segment_ids, block_q, block_kv,
                                     kv_major=False, diag_bands=diag_bands,
                                     mask_bits=mask_bits)
    dq = pl.pallas_call(
        functools.partial(_bwd_dq_kernel, **kernel_args),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(_SCHEDULE_KEYS),
            grid=(h // heads, _grid_steps(num_q_major, q_sched, interpret)),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((None, block_q, qw), _sched_spec(lambda g, b_, i, j: (b_, i, g))),
            scratch_shapes=[pltpu.VMEM((heads, block_q, width), jnp.float32),
                            pltpu.VMEM((heads, block_q, width), q.dtype),
                            pltpu.VMEM((block_kv, width), q.dtype)]),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=params, cost_estimate=cost(q_sched["b"].shape[0], 5),
        interpret=interpret, name="mla_splash_bwd_dq",
    )(*(q_sched[k] for k in _SCHEDULE_KEYS), *operands)
  return dq, dkv, dk_pe_h.sum(axis=1).astype(k_pe.dtype)


def mla_reference(q, kv, k_pe, cos, sin, segment_ids, *, scale, mask=None):
  """Dense f32 reference for the packed-q entry. Returns ``(o, lse)``.

  ``mask``: optional ``[B, S, S]`` bool keep-mask, the unpacked ``mask_bits``.
  """
  b, s, hq = q.shape
  dr = k_pe.shape[-1]
  h = hq // (NUM_LANES + dr)
  qh = q.reshape(b, s, h, NUM_LANES + dr).astype(jnp.float32)
  q_nope, q_pe = qh[..., :NUM_LANES], qh[..., NUM_LANES:]
  q_pe = q_pe * cos[:, :, None] + (
      q_pe.reshape(b, s, h, dr // 2, 2)[..., ::-1].reshape(b, s, h, dr)
  ) * sin[:, :, None]
  return _reference_unpacked(
      q_nope.reshape(b, s, h * NUM_LANES), jnp.transpose(q_pe, (0, 2, 1, 3)),
      kv, k_pe, segment_ids, scale=scale, mask=mask)


def _reference_unpacked(q_nope, q_pe, kv, k_pe, segment_ids, *, scale,
                        mask=None):
  """Dense f32 reference on unpacked, roped q_pe ``[B, H, S, Dr]``."""
  b, s, hdn = q_nope.shape
  h = q_pe.shape[1]
  qn = q_nope.reshape(b, s, h, NUM_LANES).astype(jnp.float32)
  qp = q_pe.astype(jnp.float32)                               # [B, H, S, Dr]
  kvh = kv.reshape(b, s, h, 2, NUM_LANES).astype(jnp.float32)
  kn, v = kvh[:, :, :, 0], kvh[:, :, :, 1]                    # [B, S, H, 128]
  kp = k_pe.astype(jnp.float32)                               # [B, S, Dr]
  logits = jnp.einsum("bqhd,bkhd->bhqk", qn, kn)
  logits += jnp.einsum("bhqd,bkd->bhqk", qp, kp)
  logits *= scale
  pos = jnp.arange(s)
  keep = (pos[:, None] >= pos[None, :])[None, None] & (
      segment_ids[:, None, :, None] == segment_ids[:, None, None, :]
  )
  if mask is not None:
    keep = keep & mask[:, None]
  logits = jnp.where(keep, logits, -jnp.inf)
  lse = jax.nn.logsumexp(logits, axis=-1)                     # [B, H, S]
  p = jnp.exp(logits - lse[..., None])
  o = jnp.einsum("bhqk,bkhd->bqhd", p, v).reshape(b, s, h * NUM_LANES)
  return o, lse[:, :, None, :]


# Public aliases for downstream kernels reusing the tile scheduler and bit-mask
# unpackers without reaching into private helpers.
causal_doc_mask = _causal_doc_mask
find_bounds = _find_bounds
grid_steps = _grid_steps
mask_bits_tile = _mask_bits_tile
schedule = _schedule
vmem_capacity_bytes = _vmem_capacity_bytes
