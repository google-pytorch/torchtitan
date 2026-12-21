# Copyright 2026 Google LLC
#
# Wrapper-only Pallas bridge to optional external `lineage_gmmv2` fused MoE
# kernels (`gather_gate_gmm`, `linear_combine_fwd`, `linear_bwd_split`,
# `gate_bwd_fused`). No internal kernel source is vendored here; when enabled
# via `TT_LINEAGE_MOE_GMMV2=1`, the wrapper dynamically resolves `lineage_gmmv2`
# from `PYTHONPATH` or `TT_LINEAGE_GMMV2_DIR` (`/opt/lineage_gmmv2`).

"""Wrapper-only bridge for fused 3D-layout FP8 MoE Pallas kernels."""

from __future__ import annotations

import math
import os
import sys
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch.autograd.function import once_differentiable
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.kernels import fp8_scale
from torchtitan.experiments.tpu.kernels.pallas_naming import call_named
from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
    RaggedGatherReduceMetadata,
    ragged_gather_reduce_tc,
    ragged_gather_tc,
    safe_gather_block_size,
)

_LINEAGE_MODS: tuple[Any, Any, Any, Any] | None = None

_DEFAULT_SEARCH_DIRS = (
    "/opt/lineage_gmmv2",
    "/tmp/lineage_gmmv2",
)


def is_lineage_moe_enabled() -> bool:
  """Whether the opt-in fused Lineage MoE kernel bridge is enabled."""
  return os.environ.get("TT_LINEAGE_MOE_GMMV2", "0") == "1"


def _act_scale_log2() -> int:
  """Power-of-two exponent for static SwiGLU output FP8 scale.

  Default ``-4`` -> ``act_scale = 2^-4 = 0.0625``, representing ``silu(g0) * g1 * c``
  up to ``0.0625 * 448 = 28.0`` with 8x finer resolution than ``0.5`` and exact
  power-of-two scaling. Override via ``TT_LINEAGE_MOE_ACT_SCALE_LOG2`` (e.g.
  ``-1`` for ``0.5`` / ``[-224, 224]``).
  """
  return int(os.environ.get("TT_LINEAGE_MOE_ACT_SCALE_LOG2", "-4"))


def _load_lineage_gmmv2() -> tuple[Any, Any, Any, Any]:
  """Lazily imports ``(expert_mlp, linear_combine_fwd, linear_bwd_split, gate_bwd_fused)``."""
  global _LINEAGE_MODS
  if _LINEAGE_MODS is not None:
    return _LINEAGE_MODS

  extra_dir = os.environ.get("TT_LINEAGE_GMMV2_DIR", "").strip()
  candidates = ([extra_dir] if extra_dir else []) + list(_DEFAULT_SEARCH_DIRS)
  for d in candidates:
    if d and os.path.isdir(d) and d not in sys.path:
      sys.path.insert(0, d)

  try:
    from lineage_gmmv2 import expert_mlp  # type: ignore[import-not-found]
    from lineage_gmmv2 import gate_bwd_fused  # type: ignore[import-not-found]
    from lineage_gmmv2 import linear_bwd_split  # type: ignore[import-not-found]
    from lineage_gmmv2 import linear_combine_fwd  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError(
        "TT_LINEAGE_MOE_GMMV2=1 requires the external `lineage_gmmv2` package "
        "on PYTHONPATH or in TT_LINEAGE_GMMV2_DIR / /opt/lineage_gmmv2."
    ) from exc

  _LINEAGE_MODS = (
      expert_mlp,
      linear_combine_fwd,
      linear_bwd_split,
      gate_bwd_fused,
  )
  return _LINEAGE_MODS


def _pow2_le(n: int, cap: int, floor: int = 32) -> int:
  val = min(n, cap)
  if val < floor:
    return val
  p = 1 << (val.bit_length() - 1)
  while p > floor and n % p != 0:
    p //= 2
  return max(floor, p)


def _select_tiles(
    expert_mlp: Any,
    linear_combine_fwd: Any,
    linear_bwd_split: Any,
    gate_bwd_fused: Any,
    *,
    cap: int,
    size_d: int,
    size_f: int,
) -> tuple[Any, Any, Any, Any, Any]:
  """Selects v7x-tuned tiles, clamped cleanly for smaller test shapes."""
  if (
      os.environ.get("TT_LINEAGE_MOE_397B_TILES", "0") == "1"
      and size_d == 4096
      and size_f == 1024
      and cap >= 1024
  ):
    return (
        expert_mlp.TileSizes(
            tile_m=1024, tile_k=4096, tile_n=2048, bucket_base=256
        ),
        linear_combine_fwd.Tiles(tile_m=256, tile_n=1024, bucket_m=64),
        linear_bwd_split.DgradTiles(
            tile_rows=512, bucket_rows=256, tile_n=1024, tile_k=4096
        ),
        linear_bwd_split.WgradTiles(
            tile_rows=1024, bucket_rows=256, tile_d=4096
        ),
        gate_bwd_fused.FusedTiles(
            tile_rows=1024, bucket_rows=256, tile_d=1024
        ),
    )

  two_f = 2 * size_f
  # Gate fwd: Qwen3.8 v7x target TileSizes(512, 2048, 4096, 256)
  g_tm = min(512, cap)
  g_tk = min(2048, size_d)
  while g_tk > 128 and size_d % g_tk != 0:
    g_tk //= 2
  g_tn = min(4096, two_f)
  while g_tn > 128 and two_f % g_tn != 0:
    g_tn //= 2
  g_bb = min(256, g_tm)
  while g_bb > 32 and g_tm % g_bb != 0:
    g_bb //= 2
  gate_fwd_tiles = expert_mlp.TileSizes(
      tile_m=g_tm, tile_k=g_tk, tile_n=g_tn, bucket_base=g_bb
  )

  # Linear combine fwd: Qwen3.8 v7x target Tiles(256, 1024, 64)
  lc_tm = min(256, cap)
  lc_tn = min(1024, size_d)
  while lc_tn > 256 and size_d % lc_tn != 0:
    lc_tn //= 2
  lc_bm = _pow2_le(lc_tm, 64, floor=32)
  linear_combine_tiles = linear_combine_fwd.Tiles(
      tile_m=lc_tm, tile_n=lc_tn, bucket_m=lc_bm
  )

  # Linear bwd dgrad: Qwen3.8 v7x target DgradTiles(256, 128, 512, 1024)
  dg_tr = min(256, cap)
  dg_br = math.gcd(dg_tr, 128)
  if dg_br < 32:
    dg_br = 32
  dg_tn = min(512, size_f)
  while dg_tn > 128 and size_f % dg_tn != 0:
    dg_tn //= 2
  dg_tk = min(1024, size_d)
  while dg_tk > 128 and (size_d % dg_tk != 0 or ((dg_tk // 128) % 8 != 0 and dg_tk != size_d)):
    dg_tk //= 2
  dgrad_tiles = linear_bwd_split.DgradTiles(
      tile_rows=dg_tr, bucket_rows=dg_br, tile_n=dg_tn, tile_k=dg_tk
  )

  # Linear bwd wgrad: Qwen3.8 v7x target WgradTiles(1024, 256, 2048)
  wg_tr = min(1024, cap)
  wg_tr = max(dg_tr, (wg_tr // dg_tr) * dg_tr)
  wg_br = math.gcd(wg_tr, 256)
  if wg_br < 32:
    wg_br = 32
  wg_td = min(2048, size_d)
  while wg_td > 128 and size_d % wg_td != 0:
    wg_td //= 2
  wgrad_tiles = linear_bwd_split.WgradTiles(
      tile_rows=wg_tr, bucket_rows=wg_br, tile_d=wg_td
  )

  # Gate bwd fused: Qwen3.8 v7x target FusedTiles(1024, 256, 1024)
  gb_tr = min(1024, cap)
  gb_tr = max(dg_tr, (gb_tr // dg_tr) * dg_tr)
  gb_br = math.gcd(gb_tr, 256)
  if gb_br < 32:
    gb_br = 32
  gb_td = min(1024, size_d)
  while gb_td > 256 and size_d % gb_td != 0:
    gb_td //= 2
  gate_bwd_tiles = gate_bwd_fused.FusedTiles(
      tile_rows=gb_tr, bucket_rows=gb_br, tile_d=gb_td
  )

  return (
      gate_fwd_tiles,
      linear_combine_tiles,
      dgrad_tiles,
      wgrad_tiles,
      gate_bwd_tiles,
  )


def _lineage_gather_gate_glu_jax(
    x_all_q: jax.Array,       # e4m3fn [G, D0, 128]
    token_ids: jax.Array,     # int32 [cap]
    w13_q: jax.Array,         # e4m3fn [E, D, 2F]
    group_sizes: jax.Array,   # int32 [E]
    x_scale: jax.Array,       # f32 [1, 1]
    w13_scale: jax.Array,     # f32 [1, 2F] (uniform per-tensor)
    coeffs: jax.Array,        # f32 [cap]
    cap: int,
    act_scale_log2: int,
) -> tuple[jax.Array, jax.Array]:
  expert_mlp, linear_combine_fwd, linear_bwd_split, gate_bwd_fused = (
      _load_lineage_gmmv2()
  )
  size_d = w13_q.shape[1]
  size_f = w13_q.shape[2] // 2
  gate_fwd_tiles, _, _, _, _ = _select_tiles(
      expert_mlp,
      linear_combine_fwd,
      linear_bwd_split,
      gate_bwd_fused,
      cap=cap,
      size_d=size_d,
      size_f=size_f,
  )
  act_scale = float(2.0**act_scale_log2)
  w13_s = w13_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  x_s = x_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  out_scale = x_s * w13_s
  glu_out_scale = jnp.full((1, 1), act_scale, dtype=jnp.float32)

  bank = jax.lax.empty((cap, 2 * size_f), jnp.bfloat16)
  cfg = expert_mlp.ExpertMlpConfig(
      gate_fwd=gate_fwd_tiles,
      disable_multi_core_mode=True,
      zero_initialize=False,
      flat_weights=True,
  )
  bank_out, act_q = call_named(
      expert_mlp.gather_gate_gmm,
      "lineage_moe_gather_gate_glu",
      cfg,
      x_all_q,
      token_ids.astype(jnp.int32),
      0,
      w13_q,
      group_sizes.astype(jnp.int32),
      bank,
      0,
      out_scale=out_scale,
      size_m=cap,
      glu_coeffs=coeffs.reshape(cap, 1).astype(jnp.float32),
      glu_out_dtype=jnp.float8_e4m3fn,
      glu_out_scale=glu_out_scale,
  )
  return bank_out, act_q


def _lineage_linear_combine_jax(
    act_q: jax.Array,          # e4m3fn [cap, F]
    w2_q: jax.Array,           # e4m3fn [E, F, D]
    group_sizes: jax.Array,    # int32 [E]
    token_ids: jax.Array,      # int32 [cap]
    sorted_tokens: jax.Array,  # int32 [slots_len]
    w2_scale: jax.Array,       # f32 [1, D] (uniform per-tensor)
    num_out_tokens: int,
    act_scale_log2: int,
) -> jax.Array:
  expert_mlp, linear_combine_fwd, linear_bwd_split, gate_bwd_fused = (
      _load_lineage_gmmv2()
  )
  cap, size_f = act_q.shape
  size_d = w2_q.shape[2]
  _, lc_tiles, _, _, _ = _select_tiles(
      expert_mlp,
      linear_combine_fwd,
      linear_bwd_split,
      gate_bwd_fused,
      cap=cap,
      size_d=size_d,
      size_f=size_f,
  )
  act_scale = float(2.0**act_scale_log2)
  w2_s = w2_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  out_scale = w2_s * act_scale
  return call_named(
      linear_combine_fwd.linear_combine_fwd,
      "lineage_moe_linear_combine_fwd",
      act_q,
      w2_q,
      group_sizes.astype(jnp.int32),
      token_ids.astype(jnp.int32),
      0,
      sorted_tokens.astype(jnp.int32),
      out_scale=out_scale,
      num_out_tokens=num_out_tokens,
      tiles=lc_tiles,
  )


def _lineage_moe_bwd_jax(
    dy_all_q: jax.Array,       # e5m2 [G, D0, 128]
    dy_scale: jax.Array,       # f32 [1, 1]
    x_all_q: jax.Array,        # e4m3fn [G, D0, 128]
    x_scale: jax.Array,        # f32 [1, 1]
    w13_q: jax.Array,          # e4m3fn [E, D, 2F]
    w13_scale: jax.Array,      # f32 [1, 2F]
    w2_q: jax.Array,           # e4m3fn [E, F, D]
    w2_scale: jax.Array,       # f32 [1, D]
    bank: jax.Array,           # bf16 [cap, 2F]
    coeffs: jax.Array,         # f32 [cap]
    group_sizes: jax.Array,    # int32 [E]
    token_ids: jax.Array,      # int32 [cap]
    start_count_2: jax.Array,  # int32 [2]
    src_rows: jax.Array,       # int32 [slots_len]
    tokens: jax.Array,         # int32 [slots_len]
    blocks: jax.Array,         # int32 [1 + 4 * max_blocks]
    cap: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    act_scale_log2: int,
    dw13_acc: jax.Array | None = None,
    dw2_acc: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  expert_mlp, linear_combine_fwd, linear_bwd_split, gate_bwd_fused = (
      _load_lineage_gmmv2()
  )
  size_d = w13_q.shape[1]
  size_f = w2_q.shape[1]
  _, _, dgrad_tiles, wgrad_tiles, gate_bwd_tiles = _select_tiles(
      expert_mlp,
      linear_combine_fwd,
      linear_bwd_split,
      gate_bwd_fused,
      cap=cap,
      size_d=size_d,
      size_f=size_f,
  )
  act_scale = float(2.0**act_scale_log2)
  gs = group_sizes.astype(jnp.int32)
  tids = token_ids.astype(jnp.int32)
  dy_s = dy_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  x_s = x_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  w13_s = w13_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)
  w2_s = w2_scale.reshape(-1)[0:1].astype(jnp.float32).reshape(1, 1)

  # 1. Fused W2 dgrad + gather dy + SiLU bwd + per-tile e5m2 dgate quantization.
  # Fold dynamic w2_s into dy_scale with static w_scale=1.0 so dact_scale = dy_s * w2_s.
  dgrad = call_named(
      linear_bwd_split.linear_bwd_dgrad,
      "lineage_moe_linear_bwd_dgrad",
      dy_all_q,
      tids,
      0,
      w2_q,
      gs,
      bank,
      0,
      coeffs.reshape(cap, 1).astype(jnp.float32),
      act_scale=act_scale,
      w_scale=1.0,
      act_qtype=jnp.float8_e4m3fn,
      dy_qtype=jnp.float8_e5m2,
      dy_scale=dy_s * w2_s,
      grad_gate_qtype=jnp.float8_e5m2,
      tiles=dgrad_tiles,
  )

  # 2. W2 wgrad: consumes dgrad.act_q & dgrad.dy_q immediately to keep HBM low.
  dw2 = call_named(
      linear_bwd_split.linear_bwd_wgrad,
      "lineage_moe_linear_bwd_wgrad",
      dgrad.act_q,
      dgrad.dy_q,
      dgrad.tile_exps,
      gs,
      act_scale=act_scale,
      dy_scale=dy_s,
      dgrad_tile_rows=dgrad_tiles.tile_rows,
      dw_acc=dw2_acc,
      dw_dtype=jnp.bfloat16,
      tiles=wgrad_tiles,
  )

  # 3. 1-byte FP8 3D gather of routed input tokens for fused gate backward.
  gather_bs = min(
      safe_gather_block_size(hidden_dim=size_d, itemsize=1, out_2d=False),
      cap,
  )
  x3d = call_named(
      ragged_gather_tc,
      "lineage_moe_bwd_gather_x3d",
      x_all_q,
      tids,
      0,
      start_count_2[1],
      cap,
      block_size=gather_bs,
      out_2d=False,
  )

  # 4. Fused W13 dx + dW13 kernel (streams dgate_q once per D tile).
  dx3d, dw13 = call_named(
      gate_bwd_fused.gate_bwd_fused,
      "lineage_moe_gate_bwd_fused",
      x3d,
      w13_q,
      gs,
      dgrad.grad_gate,
      dx_scale=w13_s,
      dw_scale=x_s,
      dgate_tile_exps=dgrad.grad_gate_tile_exps,
      dgrad_tile_rows=dgrad_tiles.tile_rows,
      dw_acc=dw13_acc,
      dw_dtype=jnp.bfloat16,
      tiles=gate_bwd_tiles,
  )

  # 5. Reduce dx3d back to [G, D0, 128] for EP backward Reduce-Scatter.
  reduce_meta = RaggedGatherReduceMetadata(
      src_rows=src_rows.astype(jnp.int32),
      tokens=tokens.astype(jnp.int32),
      blocks=blocks.astype(jnp.int32),
      block_size=reduce_block_size,
      num_indices=cap,
  )
  grad_x_all = call_named(
      ragged_gather_reduce_tc,
      "lineage_moe_bwd_reduce_dx",
      dx3d,
      reduce_meta,
      num_out_tokens=num_out_tokens,
      top_k=top_k,
  )

  # Mask padded tail rows of dcoeffs past valid_count.
  valid = jnp.arange(cap, dtype=jnp.int32) < start_count_2[1]
  dcoeffs = jnp.where(valid, dgrad.grad_coeffs.reshape(cap), 0.0).astype(
      jnp.float32
  )
  return grad_x_all, dw13, dw2, dcoeffs


def _lineage_moe_bwd_accum_w13_jax(
    dy_all_q: jax.Array,
    dy_scale: jax.Array,
    x_all_q: jax.Array,
    x_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    bank: jax.Array,
    coeffs: jax.Array,
    group_sizes: jax.Array,
    token_ids: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    act_scale_log2: int,
    dw13_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return _lineage_moe_bwd_jax(
      dy_all_q, dy_scale, x_all_q, x_scale, w13_q, w13_scale, w2_q, w2_scale,
      bank, coeffs, group_sizes, token_ids, start_count_2, src_rows, tokens,
      blocks, cap, num_out_tokens, top_k, reduce_block_size, act_scale_log2,
      dw13_acc=dw13_acc,
  )


def _lineage_moe_bwd_accum_w2_jax(
    dy_all_q: jax.Array,
    dy_scale: jax.Array,
    x_all_q: jax.Array,
    x_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    bank: jax.Array,
    coeffs: jax.Array,
    group_sizes: jax.Array,
    token_ids: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    act_scale_log2: int,
    dw2_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return _lineage_moe_bwd_jax(
      dy_all_q, dy_scale, x_all_q, x_scale, w13_q, w13_scale, w2_q, w2_scale,
      bank, coeffs, group_sizes, token_ids, start_count_2, src_rows, tokens,
      blocks, cap, num_out_tokens, top_k, reduce_block_size, act_scale_log2,
      dw2_acc=dw2_acc,
  )


def _lineage_moe_bwd_accum_jax(
    dy_all_q: jax.Array,
    dy_scale: jax.Array,
    x_all_q: jax.Array,
    x_scale: jax.Array,
    w13_q: jax.Array,
    w13_scale: jax.Array,
    w2_q: jax.Array,
    w2_scale: jax.Array,
    bank: jax.Array,
    coeffs: jax.Array,
    group_sizes: jax.Array,
    token_ids: jax.Array,
    start_count_2: jax.Array,
    src_rows: jax.Array,
    tokens: jax.Array,
    blocks: jax.Array,
    cap: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
    act_scale_log2: int,
    dw13_acc: jax.Array,
    dw2_acc: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  return _lineage_moe_bwd_jax(
      dy_all_q, dy_scale, x_all_q, x_scale, w13_q, w13_scale, w2_q, w2_scale,
      bank, coeffs, group_sizes, token_ids, start_count_2, src_rows, tokens,
      blocks, cap, num_out_tokens, top_k, reduce_block_size, act_scale_log2,
      dw13_acc=dw13_acc, dw2_acc=dw2_acc,
  )


_lineage_gather_gate_glu_op = pallas.jax_op(
    "tt_moe::lineage_gather_gate_glu", _lineage_gather_gate_glu_jax
)
_lineage_linear_combine_op = pallas.jax_op(
    "tt_moe::lineage_linear_combine", _lineage_linear_combine_jax
)
_lineage_moe_bwd_op = pallas.jax_op(
    "tt_moe::lineage_moe_bwd", _lineage_moe_bwd_jax
)
_lineage_moe_bwd_accum_w13_op = pallas.jax_op(
    "tt_moe::lineage_moe_bwd_accum_w13", _lineage_moe_bwd_accum_w13_jax
)
_lineage_moe_bwd_accum_w2_op = pallas.jax_op(
    "tt_moe::lineage_moe_bwd_accum_w2", _lineage_moe_bwd_accum_w2_jax
)
_lineage_moe_bwd_accum_op = pallas.jax_op(
    "tt_moe::lineage_moe_bwd_accum", _lineage_moe_bwd_accum_jax
)


def _quantize_tokens_pertensor_jax(
    x: jax.Array, amax: jax.Array, is_bwd: int
) -> tuple[jax.Array, jax.Array]:
  qdtype = jnp.float8_e5m2 if is_bwd else jnp.float8_e4m3fn
  scale = fp8_scale.scale_from_amax(amax.reshape(1, 1).astype(jnp.float32), qdtype)
  inv_scale = (1.0 / scale).astype(jnp.float32)
  q = (x.astype(jnp.float32) * inv_scale).astype(qdtype)
  return q, scale


_quantize_tokens_pertensor_op = pallas.jax_op(
    "tt_moe::quantize_tokens_pertensor", _quantize_tokens_pertensor_jax
)


def quantize_tokens_pertensor(
    x: torch.Tensor, global_amax: torch.Tensor, *, is_bwd: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
  """Quantizes ``x`` with a single per-tensor FP8 scale derived from ``global_amax``."""
  x_det = x.detach().contiguous()
  amax_det = global_amax.detach().float().reshape(1, 1).contiguous()
  if x_det.device.type == "tpu":
    return _quantize_tokens_pertensor_op(x_det, amax_det, 1 if is_bwd else 0)
  qdtype = jnp.float8_e5m2 if is_bwd else jnp.float8_e4m3fn
  torch_qdtype = torch.float8_e5m2 if is_bwd else torch.float8_e4m3fn
  scale = torch.clamp(
      amax_det / float(jnp.finfo(qdtype).max), min=fp8_scale.MIN_SCALE
  )
  return (x_det.float() / scale).to(torch_qdtype), scale


class _LineageMoEStage(torch.autograd.Function):
  """Fused pure-TC RoE MoE stage backed by external ``lineage_gmmv2`` kernels.

  Forward runs ``gather_gate_gmm`` + ``linear_combine_fwd`` as two separate
  JAX ops so scan rematerialization DCEs ``linear_combine_fwd`` and only
  recomputes ``gather_gate_gmm`` to rebuild ``bank`` when not saved.
  Backward consumes 1-byte ``e5m2`` ``dy_all_q`` + per-tensor ``dy_scale``
  via the storage-free carrier pattern used by ``_EpReduceScatterFp8Bwd``.
  """

  @staticmethod
  def forward(
      ctx,
      x_grad_carrier: torch.Tensor,
      w13_EKN: torch.Tensor,
      w2_EKN: torch.Tensor,
      row_scale_R: torch.Tensor,
      x_all_q: torch.Tensor,
      x_scale: torch.Tensor,
      w13_q: torch.Tensor,
      w13_scale: torch.Tensor,
      w2_q: torch.Tensor,
      w2_scale: torch.Tensor,
      group_sizes: torch.Tensor,
      token_ids_sorted_cap: torch.Tensor,
      start_count_2: torch.Tensor,
      src_rows: torch.Tensor,
      tokens: torch.Tensor,
      blocks: torch.Tensor,
      cap: int,
      num_out_tokens: int,
      top_k: int,
      reduce_block_size: int,
      act_scale_log2: int,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del w13_EKN, w2_EKN  # Read via pre-quantized w13_q/w2_q; receive grads in bwd.
    bank, act_q = _lineage_gather_gate_glu_op(
        x_all_q.contiguous(),
        token_ids_sorted_cap.to(torch.int32).contiguous(),
        w13_q.contiguous(),
        group_sizes.to(torch.int32).contiguous(),
        x_scale.float().contiguous(),
        w13_scale.float().contiguous(),
        row_scale_R.detach().float().contiguous(),
        cap,
        act_scale_log2,
    )
    partial_GD = _lineage_linear_combine_op(
        act_q,
        w2_q.contiguous(),
        group_sizes.to(torch.int32).contiguous(),
        token_ids_sorted_cap.to(torch.int32).contiguous(),
        tokens.to(torch.int32).contiguous(),
        w2_scale.float().contiguous(),
        num_out_tokens,
        act_scale_log2,
    )
    ctx.mark_non_differentiable(partial_GD)
    ctx.save_for_backward(
        x_all_q,
        x_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        bank,
        row_scale_R.detach(),
        group_sizes,
        token_ids_sorted_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    )
    ctx.cap = cap
    ctx.num_out_tokens = num_out_tokens
    ctx.top_k = top_k
    ctx.reduce_block_size = reduce_block_size
    ctx.act_scale_log2 = act_scale_log2
    ctx.carrier_shape = x_grad_carrier.shape

    grad_q_carrier = x_grad_carrier.new_zeros(
        (), dtype=torch.float8_e5m2
    ).expand(partial_GD.shape)
    grad_s_carrier = x_grad_carrier.new_zeros(
        (), dtype=torch.float32
    ).expand((1, 1))
    return partial_GD, grad_q_carrier, grad_s_carrier

  @staticmethod
  @once_differentiable
  def backward(
      ctx,
      _grad_partial_GD: torch.Tensor | None,
      dy_all_q: torch.Tensor,
      dy_scale: torch.Tensor,
  ):
    (
        x_all_q,
        x_scale,
        w13_q,
        w13_scale,
        w2_q,
        w2_scale,
        bank,
        coeffs,
        group_sizes,
        token_ids_sorted_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = ctx.saved_tensors
    grad_x_all, dw13, dw2, dcoeffs = _lineage_moe_bwd_op(
        dy_all_q.contiguous(),
        dy_scale.float().contiguous(),
        x_all_q.contiguous(),
        x_scale.float().contiguous(),
        w13_q.contiguous(),
        w13_scale.float().contiguous(),
        w2_q.contiguous(),
        w2_scale.float().contiguous(),
        bank.contiguous(),
        coeffs.float().contiguous(),
        group_sizes.to(torch.int32).contiguous(),
        token_ids_sorted_cap.to(torch.int32).contiguous(),
        start_count_2.to(torch.int32).contiguous(),
        src_rows.to(torch.int32).contiguous(),
        tokens.to(torch.int32).contiguous(),
        blocks.to(torch.int32).contiguous(),
        ctx.cap,
        ctx.num_out_tokens,
        ctx.top_k,
        ctx.reduce_block_size,
        ctx.act_scale_log2,
    )
    return (
        grad_x_all.reshape(ctx.carrier_shape),
        dw13,
        dw2,
        dcoeffs,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


def lineage_moe_stage(
    x_grad_carrier: torch.Tensor,
    w13_EKN: torch.Tensor,
    w2_EKN: torch.Tensor,
    row_scale_R: torch.Tensor,
    *,
    x_all_q: torch.Tensor,
    x_scale: torch.Tensor,
    w13_q: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_q: torch.Tensor,
    w2_scale: torch.Tensor,
    group_sizes: torch.Tensor,
    token_ids_sorted_cap: torch.Tensor,
    start_count_2: torch.Tensor,
    src_rows: torch.Tensor,
    tokens: torch.Tensor,
    blocks: torch.Tensor,
    cap: int,
    num_out_tokens: int,
    top_k: int,
    reduce_block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Runs fused ``lineage_gmmv2`` MoE forward/backward returning ``(partial_GD, q_carrier, s_carrier)``."""
  return _LineageMoEStage.apply(
      x_grad_carrier,
      w13_EKN,
      w2_EKN,
      row_scale_R,
      x_all_q,
      x_scale,
      w13_q,
      w13_scale,
      w2_q,
      w2_scale,
      group_sizes,
      token_ids_sorted_cap,
      start_count_2,
      src_rows,
      tokens,
      blocks,
      cap,
      num_out_tokens,
      top_k,
      reduce_block_size,
      _act_scale_log2(),
  )
