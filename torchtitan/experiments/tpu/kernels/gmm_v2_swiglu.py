"""TorchTPU Pallas v2 GMM/TGMM fused SwiGLU MoE MLP bridge.

Wraps the upstream ``gmm_v2`` / ``tgmm_v2`` Mosaic TPU kernels (packed-group
dynamic M tiling, fused ``act_silu`` forward with ``return_pre_act="concat"``,
fused ``dact_swiglu`` + ``d_row_scale`` epilogue in ``dgrad_w2``, and fused
``w13`` weight ``[E, D, 2F]``) behind clean ``pallas.jax_op`` autograd
boundaries.

Forward runs 2 ``gmm_v2`` kernels (``w13+silu`` and ``w2``) without saving
``pre_act`` across layers. Backward runs 5 kernels (remat ``w13+pre_act``,
``dgrad_w2+dact_swiglu+d_row_scale``, ``dgrad_w13``, ``tgmm_v2(w13)``,
``tgmm_v2(w2)``) and reads none of forward's intermediate outputs, so under
scan rematerialization XLA dead-code-eliminates the replayed forward MLP.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

try:
  from maxtext.kernels.megablox import (  # pytype: disable=import-error
      TileSizes,
      gmm_v2,
      tgmm_v2,
  )
except ImportError:
  try:
    from torchtitan.experiments.tpu.kernels.gmm_v2 import (  # pytype: disable=import-error
        TileSizes,
        gmm_v2,
        tgmm_v2,
    )
  except ImportError as _exc:
    raise ImportError(
        "TT_GMM_V2=1 requires upstream gmm_v2/tgmm_v2 Mosaic TPU Pallas kernels "
        "(with fused act_silu / dact_swiglu support) from maxtext.kernels.megablox "
        "or tokamax."
    ) from _exc


def _resolve_tiles(
    d_model: int, f_dim: int
) -> tuple[TileSizes, TileSizes, TileSizes, TileSizes, TileSizes]:
  """Select TPU v7x tiles matching Qwen3.8 (D=8192, F=2048), with safe fallbacks."""
  if d_model >= 4096 and f_dim >= 2048 and f_dim % 512 == 0 and d_model % 4096 == 0:
    w13_fwd = TileSizes(tile_m=768, tile_k=4096, tile_n=512)
    w2_fwd = TileSizes(tile_m=768, tile_k=min(2048, f_dim), tile_n=min(2048, d_model))
    w2_dgrad = TileSizes(tile_m=512, tile_k=min(2048, d_model), tile_n=f_dim)
    w13_dgrad = TileSizes(tile_m=768, tile_k=min(4096, 2 * f_dim), tile_n=1024)
    tgmm = TileSizes(tile_m=768, tile_k=1024, tile_n=2048)
    return w13_fwd, w2_fwd, w2_dgrad, w13_dgrad, tgmm
  # Fallback for smaller proxy/test dimensions.
  tn_half = 512 if f_dim % 512 == 0 else (256 if f_dim % 256 == 0 else 128)
  tk_d = min(d_model, 1024)
  tk_f = min(f_dim, 1024)
  w13_fwd = TileSizes(tile_m=512, tile_k=tk_d, tile_n=tn_half)
  w2_fwd = TileSizes(tile_m=512, tile_k=tk_f, tile_n=min(d_model, 1024))
  w2_dgrad = TileSizes(tile_m=512, tile_k=min(d_model, 1024), tile_n=f_dim)
  w13_dgrad = TileSizes(tile_m=512, tile_k=min(2 * f_dim, 1024), tile_n=min(d_model, 1024))
  tgmm = TileSizes(tile_m=512, tile_k=min(d_model, f_dim, 512), tile_n=min(d_model, 2 * f_dim, 1024))
  return w13_fwd, w2_fwd, w2_dgrad, w13_dgrad, tgmm


@pallas.jax_op("tt_experts::gmm_v2_swiglu_scaled_fwd")
def _gmm_v2_swiglu_scaled_fwd(
    x: jax.Array,
    w13: jax.Array,
    w2: jax.Array,
    group_sizes: jax.Array,
    row_scale: jax.Array,
) -> jax.Array:
  d_model = x.shape[1]
  f_dim = w2.shape[1]
  w13_fwd, w2_fwd, _, _, _ = _resolve_tiles(d_model, f_dim)
  act_rf = gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      return_pre_act=False,
      tile_info=w13_fwd,
      rhs_buffer_count=2,
      preferred_element_type=x.dtype,
  )
  hidden_rf = (
      act_rf.astype(jnp.float32) * row_scale.astype(jnp.float32).reshape(-1, 1)
  ).astype(x.dtype)
  return gmm_v2(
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
  d_model = x.shape[1]
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  w13_fwd, _, w2_dgrad, w13_dgrad, tgmm_tile = _resolve_tiles(d_model, f_dim)

  # 1. Recompute w13 forward with pre-activation concat (no w2 forward replay).
  act_rf, pre_act_r2f = gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      return_pre_act="concat",
      tile_info=w13_fwd,
      rhs_buffer_count=2,
      preferred_element_type=x.dtype,
  )
  hidden_rf = (
      act_rf.astype(jnp.float32) * row_scale.astype(jnp.float32).reshape(-1, 1)
  ).astype(x.dtype)

  # 2. Fused dgrad_w2 + SwiGLU backward + per-row scale gradient.
  dgate_up_r2f, d_row_scale = gmm_v2(
      dout,
      w2,
      group_sizes,
      transpose_rhs=True,
      fuse_dact="swiglu",
      dact_gate_up=pre_act_r2f,
      dact_row_scale=row_scale,
      return_dact_dot=True,
      dact_pre_act_tile_n=w13_fwd.tile_n,
      tile_info=w2_dgrad,
      preferred_element_type=dout.dtype,
  )

  # 3. Fused dgrad_w13 (single kernel for d_gate @ w1^T + d_up @ w3^T).
  dx = gmm_v2(
      dgate_up_r2f,
      w13,
      group_sizes,
      transpose_rhs=True,
      tile_info=w13_dgrad,
      preferred_element_type=dout.dtype,
  )

  # 4. wgrad_w13 and wgrad_w2 via tgmm_v2.
  dw13 = tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w13.dtype,
  )
  dw2 = tgmm_v2(
      hidden_rf,
      dout,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w2.dtype,
  )
  return dx, dw13, dw2, d_row_scale.reshape(row_scale.shape).astype(row_scale.dtype)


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
  d_model = x.shape[1]
  f_dim = w2.shape[1]
  w13_fwd, w2_fwd, _, _, _ = _resolve_tiles(d_model, f_dim)
  act_rf = gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      return_pre_act=False,
      tile_info=w13_fwd,
      rhs_buffer_count=2,
      preferred_element_type=x.dtype,
  )
  return gmm_v2(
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
  d_model = x.shape[1]
  f_dim = w2.shape[1]
  num_groups = w13.shape[0]
  w13_fwd, _, w2_dgrad, w13_dgrad, tgmm_tile = _resolve_tiles(d_model, f_dim)

  act_rf, pre_act_r2f = gmm_v2(
      x,
      w13,
      group_sizes,
      fuse_act="silu",
      return_pre_act="concat",
      tile_info=w13_fwd,
      rhs_buffer_count=2,
      preferred_element_type=x.dtype,
  )
  dgate_up_r2f = gmm_v2(
      dout,
      w2,
      group_sizes,
      transpose_rhs=True,
      fuse_dact="swiglu",
      dact_gate_up=pre_act_r2f,
      dact_pre_act_tile_n=w13_fwd.tile_n,
      tile_info=w2_dgrad,
      preferred_element_type=dout.dtype,
  )
  dx = gmm_v2(
      dgate_up_r2f,
      w13,
      group_sizes,
      transpose_rhs=True,
      tile_info=w13_dgrad,
      preferred_element_type=dout.dtype,
  )
  dw13 = tgmm_v2(
      x,
      dgate_up_r2f,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w13.dtype,
  )
  dw2 = tgmm_v2(
      act_rf,
      dout,
      group_sizes,
      num_actual_groups=num_groups,
      tile_info=tgmm_tile,
      preferred_element_type=w2.dtype,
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
  """Runs fused ``w13+silu -> (optional row_scale) -> w2`` via ``gmm_v2``/``tgmm_v2``."""
  if group_sizes.dtype != torch.int32:
    group_sizes = group_sizes.to(torch.int32)
  if row_scale is not None:
    return _gmm_v2_swiglu_scaled_fwd(x, w13, w2, group_sizes, row_scale)
  return _gmm_v2_swiglu_fwd(x, w13, w2, group_sizes)


__all__ = ["gmm_v2_swiglu_mlp"]
