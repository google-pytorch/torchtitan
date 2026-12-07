"""TorchTPU Pallas v2 GMM/TGMM fused SwiGLU MoE MLP bridge.

Wraps upstream ``tokamax._src.ops.gmm_v2`` (``gmm_v2`` / ``tgmm_v2`` Mosaic TPU
kernels with packed-group dynamic M tiling, fused ``fuse_act="silu"`` forward,
and fused ``w13`` weight ``[E, D, 2F]``) behind clean ``pallas.jax_op`` autograd
boundaries.

Forward runs 2 ``gmm_v2`` kernels (``w13+silu`` and ``w2``) without saving
``pre_act`` across layers. Backward runs 5 grouped matmul kernels (remat
``w13``, ``dgrad_w2``, ``dgrad_w13``, ``tgmm_v2(w13)``, ``tgmm_v2(w2)``) plus
FP32 elementwise SwiGLU backward and optional per-row scale gradient, reading
none of forward's intermediate outputs so under scan rematerialization XLA
dead-code-eliminates the replayed forward MLP.
"""

from __future__ import annotations

import dataclasses

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from tokamax._src.ops.gmm_v2 import gmm_v2 as tokamax_gmm_v2
from tokamax._src.ops.gmm_v2 import tgmm_v2 as tokamax_tgmm_v2
import torch
from torch_tpu._internal import pallas

_TILE_SIZES_HAS_RHS_BUFFER_COUNT = any(
    f.name == "rhs_buffer_count"
    for f in dataclasses.fields(tokamax_gmm_v2.TileSizes)
)


def _is_tpu7x_or_newer() -> bool:
  try:
    return pltpu.get_tpu_info().generation >= 7
  except Exception:  # pylint: disable=broad-exception-caught
    return False


def _make_tile_sizes(
    *,
    tile_m: int,
    tile_k: int,
    tile_n: int,
    bucket_base: int,
    rhs_buffer_count: int | None = None,
) -> tokamax_gmm_v2.TileSizes:
  kwargs: dict[str, int] = dict(
      tile_m=tile_m,
      tile_k=tile_k,
      tile_n=tile_n,
      bucket_base=bucket_base,
  )
  if rhs_buffer_count is not None and _TILE_SIZES_HAS_RHS_BUFFER_COUNT:
    kwargs["rhs_buffer_count"] = rhs_buffer_count
  return tokamax_gmm_v2.TileSizes(**kwargs)


def _resolve_tiles(
    size_m: int, d_model: int, f_dim: int
) -> tuple[
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
    tokamax_gmm_v2.TileSizes | None,
]:
  """Select tuned TPU7x tiles for Qwen3.8 shapes, else let Tokamax auto-tile."""
  if (
      _is_tpu7x_or_newer()
      and size_m >= 768
      and d_model >= 4096
      and f_dim >= 2048
      and f_dim % 512 == 0
      and d_model % 4096 == 0
  ):
    w13_fwd = _make_tile_sizes(
        tile_m=768,
        tile_k=4096,
        tile_n=512,
        bucket_base=256,
        rhs_buffer_count=2,
    )
    w13_remat = _make_tile_sizes(
        tile_m=768,
        tile_k=4096,
        tile_n=min(1024, 2 * f_dim),
        bucket_base=256,
        rhs_buffer_count=2,
    )
    w2_fwd = _make_tile_sizes(
        tile_m=768,
        tile_k=min(2048, f_dim),
        tile_n=min(2048, d_model),
        bucket_base=256,
    )
    w2_dgrad = _make_tile_sizes(
        tile_m=512,
        tile_k=min(2048, d_model),
        tile_n=min(1024, f_dim),
        bucket_base=256,
    )
    w13_dgrad = _make_tile_sizes(
        tile_m=768,
        tile_k=min(4096, 2 * f_dim),
        tile_n=1024,
        bucket_base=256,
    )
    tgmm = _make_tile_sizes(
        tile_m=768,
        tile_k=1024,
        tile_n=2048,
        bucket_base=256,
    )
    return w13_fwd, w13_remat, w2_fwd, w2_dgrad, w13_dgrad, tgmm
  # For smaller proxy/test shapes or earlier TPU generations, fall back to
  # Tokamax's built-in VMEM-aware tiling heuristic.
  return None, None, None, None, None, None


def _call_gmm_v2(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    tile_info: tokamax_gmm_v2.TileSizes | None,
    preferred_element_type: jnp.dtype,
    fuse_act: str | None = None,
    transpose_rhs: bool = False,
) -> jax.Array:
  kwargs: dict[str, object] = dict(
      preferred_element_type=preferred_element_type,
      fuse_act=fuse_act,
      transpose_rhs=transpose_rhs,
  )
  if tile_info is not None:
    kwargs["tile_info"] = tile_info
  return tokamax_gmm_v2.gmm_v2(lhs, rhs, group_sizes, **kwargs)


def _call_tgmm_v2(
    lhs: jax.Array,
    rhs: jax.Array,
    group_sizes: jax.Array,
    *,
    num_actual_groups: int,
    tile_info: tokamax_gmm_v2.TileSizes | None,
    preferred_element_type: jnp.dtype,
) -> jax.Array:
  kwargs: dict[str, object] = dict(
      preferred_element_type=preferred_element_type,
  )
  if tile_info is not None:
    kwargs["tile_info"] = tile_info
  return tokamax_tgmm_v2.tgmm_v2(
      lhs, rhs, group_sizes, num_actual_groups=num_actual_groups, **kwargs
  )


def _gmm_v2_swiglu_bwd_impl(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  _, w13_remat, _, w2_dgrad, w13_dgrad, tgmm_tile = _resolve_tiles(
      size_m, d_model, f_dim
  )

  # 1. Recompute w13 pre-activation [gate | up] (no w2 forward replay).
  pre_act_r2f = _call_gmm_v2(
      x,
      w13,
      group_sizes,
      tile_info=w13_remat,
      preferred_element_type=x.dtype,
  )
  gate_f32 = pre_act_r2f[:, :f_dim].astype(jnp.float32)
  up_f32 = pre_act_r2f[:, f_dim:].astype(jnp.float32)
  sig_gate = jax.nn.sigmoid(gate_f32)
  silu_gate = gate_f32 * sig_gate
  act_f32 = silu_gate * up_f32
  if row_scale is not None:
    scale_f32 = row_scale.astype(jnp.float32).reshape(-1, 1)
    hidden_rf = (act_f32 * scale_f32).astype(x.dtype)
  else:
    scale_f32 = None
    hidden_rf = act_f32.astype(x.dtype)

  # 2. dgrad_w2 followed by FP32 SwiGLU backward (+ optional row_scale grad).
  u_rf = _call_gmm_v2(
      dout,
      w2,
      group_sizes,
      transpose_rhs=True,
      tile_info=w2_dgrad,
      preferred_element_type=dout.dtype,
  )
  u_f32 = u_rf.astype(jnp.float32)
  if scale_f32 is not None:
    assert row_scale is not None
    d_row_scale: jax.Array | None = (
        jnp.sum(u_f32 * act_f32, axis=-1)
        .reshape(row_scale.shape)
        .astype(row_scale.dtype)
    )
    d_act = u_f32 * scale_f32
  else:
    d_row_scale = None
    d_act = u_f32
  dsilu_gate = sig_gate * (1.0 + gate_f32 * (1.0 - sig_gate))
  d_gate = d_act * up_f32 * dsilu_gate
  d_up = d_act * silu_gate
  dgate_up_r2f = jnp.concatenate([d_gate, d_up], axis=-1).astype(dout.dtype)

  # 3. Fused dgrad_w13 (single kernel for d_gate @ w1^T + d_up @ w3^T).
  dx = _call_gmm_v2(
      dgate_up_r2f,
      w13,
      group_sizes,
      transpose_rhs=True,
      tile_info=w13_dgrad,
      preferred_element_type=dout.dtype,
  )

  # 4. wgrad_w13 and wgrad_w2 via tgmm_v2.
  dw13 = _call_tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w13.dtype,
  )
  dw2 = _call_tgmm_v2(
      hidden_rf,
      dout,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w2.dtype,
  )
  return dx, dw13, dw2, d_row_scale


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_fwd")
def _gmm_v2_swiglu_scaled_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
) -> jax.Array:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, _, _, _ = _resolve_tiles(size_m, d_model, f_dim)
  act_rf = _call_gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      tile_info=w13_fwd,
      preferred_element_type=x.dtype,
  )
  hidden_rf = (
      act_rf.astype(jnp.float32) * row_scale.astype(jnp.float32).reshape(-1, 1)
  ).astype(x.dtype)
  return _call_gmm_v2(
      hidden_rf,
      w2,
      group_sizes,
      tile_info=w2_fwd,
      preferred_element_type=x.dtype,
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_bwd")
def _gmm_v2_swiglu_scaled_bwd(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_bwd_impl(
      dout, x, w13, w2, group_sizes, row_scale
  )
  assert d_row_scale is not None
  return dx, dw13, dw2, d_row_scale


def _setup_scaled_context(ctx, inputs, output):
  del output
  x, w13, w2, group_sizes, row_scale = inputs
  ctx.save_for_backward(x, w13, w2, group_sizes, row_scale)


def _scaled_backward(ctx, grad_output):
  x, w13, w2, group_sizes, row_scale = ctx.saved_tensors
  dx, dw13, dw2, d_row_scale = _gmm_v2_swiglu_scaled_bwd(
      grad_output, x, w13, w2, group_sizes, row_scale
  )
  return dx, dw13, dw2, None, d_row_scale


_gmm_v2_swiglu_scaled_fwd.register_autograd(
    _scaled_backward, setup_context=_setup_scaled_context
)


@pallas.jax_op("tt_experts::gmm_v2_swiglu_fwd")
def _gmm_v2_swiglu_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
) -> jax.Array:
  size_m, d_model = x.shape
  f_dim = w2.shape[1]
  w13_fwd, _, w2_fwd, _, _, _ = _resolve_tiles(size_m, d_model, f_dim)
  act_rf = _call_gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      tile_info=w13_fwd,
      preferred_element_type=x.dtype,
  )
  return _call_gmm_v2(
      act_rf,
      w2,
      group_sizes,
      tile_info=w2_fwd,
      preferred_element_type=x.dtype,
  )


@pallas.jax_op("tt_experts::gmm_v2_swiglu_bwd")
def _gmm_v2_swiglu_bwd(
    dout: jax.Array,
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  dx, dw13, dw2, _ = _gmm_v2_swiglu_bwd_impl(
      dout, x, w13, w2, group_sizes, row_scale=None
  )
  return dx, dw13, dw2


def _setup_unscaled_context(ctx, inputs, output):
  del output
  x, w13, w2, group_sizes = inputs
  ctx.save_for_backward(x, w13, w2, group_sizes)


def _unscaled_backward(ctx, grad_output):
  x, w13, w2, group_sizes = ctx.saved_tensors
  dx, dw13, dw2 = _gmm_v2_swiglu_bwd(grad_output, x, w13, w2, group_sizes)
  return dx, dw13, dw2, None


_gmm_v2_swiglu_fwd.register_autograd(
    _unscaled_backward, setup_context=_setup_unscaled_context
)


def gmm_v2_swiglu_mlp(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    group_sizes: torch.Tensor,
    row_scale: torch.Tensor | None = None,
) -> torch.Tensor:
  """Runs fused ``w13+silu -> (optional row_scale) -> w2`` via Tokamax ``gmm_v2``/``tgmm_v2``."""
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  if row_scale is not None:
    return _gmm_v2_swiglu_scaled_fwd(x, w13, w2, group_sizes, row_scale)
  return _gmm_v2_swiglu_fwd(x, w13, w2, group_sizes)


__all__ = ["gmm_v2_swiglu_mlp"]
