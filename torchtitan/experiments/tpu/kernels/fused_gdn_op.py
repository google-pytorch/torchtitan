"""TorchTPU Pallas bridge for fused Causal Conv1D + Gated Delta Net (GDN).

Wraps the upstream ``gdn_decoupled_conv1d`` kernel (``fused_conv1d_gdn`` forward
with ``conv_natural_layout=True``, ``fwd_head_group_size=4`` and native Pallas
``gdn_bwd_kernel_nat`` backward with fused L2-norm backward and in-qkv-dtype
Conv1D backward) behind ``pallas.jax_op`` autograd boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
import functools
import os

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    GATED_DELTA_CORE,
)

try:
  from maxtext.kernels.gdn.gdn_bwd.api import (  # pytype: disable=import-error
      gdn_decoupled_conv1d,
  )
except ImportError:
  try:
    from torchtitan.experiments.tpu.kernels.fused_gdn.gdn_bwd.api import (  # pytype: disable=import-error
        gdn_decoupled_conv1d,
    )
  except ImportError as _exc:
    raise ImportError(
        "TT_FUSED_GDN=1 requires the upstream gdn_decoupled_conv1d Pallas kernel "
        "(fused_conv1d_gdn + gdn_bwd_kernel_nat) from maxtext.kernels.gdn."
    ) from _exc


def _run_fused_gdn_single(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_q_weight: jax.Array,
    conv_k_weight: jax.Array,
    conv_v_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    key_head_dim: int,
    value_head_dim: int,
) -> jax.Array:
  """Runs one fused Conv1D + GDN call (<=64 v-heads so it fits in 64 MiB VMEM)."""
  num_k_heads = q.shape[-1] // key_head_dim
  num_v_heads = v.shape[-1] // value_head_dim
  conv_kernel_size = conv_q_weight.shape[-1]

  qkv = jnp.concatenate([q, k, v], axis=-1)
  conv_weight = jnp.concatenate(
      [conv_q_weight, conv_k_weight, conv_v_weight],
      axis=0,
  ).transpose(2, 1, 0)  # [kernel_size, 1, C_q + C_k + C_v]

  req_hg = int(os.environ.get("TT_FUSED_GDN_HEAD_GROUP", "4"))
  if req_hg <= 0 or num_k_heads % req_hg != 0:
    req_hg = 4 if num_k_heads % 4 == 0 else (2 if num_k_heads % 2 == 0 else 1)
  out, _ = gdn_decoupled_conv1d(
      qkv=qkv,
      b=b,
      a=a,
      conv_weight=conv_weight,
      conv_bias=None,
      a_log=a_log,
      dt_bias=dt_bias,
      conv_state=None,
      recurrent_state=None,
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=key_head_dim,
      head_v_dim=value_head_dim,
      conv_kernel_size=conv_kernel_size,
      chunk_size=64,
      use_qk_norm_in_gdn=True,
      compute_dtype=jnp.float32,
      conv_input_in_qkv_dtype=True,
      pass1_states_and_bf16_qkv=True,
      bwd_natural_layout=os.environ.get("TT_FUSED_GDN_BWD_LAYOUT", "all"),
      conv_natural_layout=True,
      fwd_head_group_size=req_hg,
  )
  return out.astype(q.dtype)


def _run_fused_gdn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_q_weight: jax.Array,
    conv_k_weight: jax.Array,
    conv_v_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    key_head_dim: int,
    value_head_dim: int,
) -> jax.Array:
  """Runs fused Conv1D + SiLU + L2-norm + chunked GDN returning ``[B, S, H_v, D_v]``.

  At TP=1 with 128 value heads (20,480 QKV channels), the persistent recurrent
  state + DMA buffers exceed TPU v7x's 64 MiB VMEM limit (`~68 MiB`). Since
  depthwise Conv1D and GDN are completely independent across (k_head, v_heads)
  groups, splitting into <=64-v-head slices matches the exact 64-v-head kernel
  footprint (`~34 MiB` VMEM) with zero mathematical difference.
  """
  num_k_heads = q.shape[-1] // key_head_dim
  num_v_heads = v.shape[-1] // value_head_dim
  max_v_heads = int(os.environ.get("TT_FUSED_GDN_MAX_V_HEADS", "64"))
  if num_v_heads > max_v_heads and num_v_heads % max_v_heads == 0:
    n_splits = num_v_heads // max_v_heads
    if num_k_heads % n_splits == 0:
      q_s = jnp.split(q, n_splits, axis=-1)
      k_s = jnp.split(k, n_splits, axis=-1)
      v_s = jnp.split(v, n_splits, axis=-1)
      a_s = jnp.split(a, n_splits, axis=-1)
      b_s = jnp.split(b, n_splits, axis=-1)
      cq_s = jnp.split(conv_q_weight, n_splits, axis=0)
      ck_s = jnp.split(conv_k_weight, n_splits, axis=0)
      cv_s = jnp.split(conv_v_weight, n_splits, axis=0)
      al_s = jnp.split(a_log, n_splits, axis=0)
      dt_s = jnp.split(dt_bias, n_splits, axis=0)
      outs = [
          _run_fused_gdn_single(
              q_s[i],
              k_s[i],
              v_s[i],
              a_s[i],
              b_s[i],
              cq_s[i],
              ck_s[i],
              cv_s[i],
              al_s[i],
              dt_s[i],
              key_head_dim=key_head_dim,
              value_head_dim=value_head_dim,
          )
          for i in range(n_splits)
      ]
      return jnp.concatenate(outs, axis=2)
  return _run_fused_gdn_single(
      q,
      k,
      v,
      a,
      b,
      conv_q_weight,
      conv_k_weight,
      conv_v_weight,
      a_log,
      dt_bias,
      key_head_dim=key_head_dim,
      value_head_dim=value_head_dim,
  )


def _fused_gdn_vjp(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_q_weight: jax.Array,
    conv_k_weight: jax.Array,
    conv_v_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    key_head_dim: int,
    value_head_dim: int,
):
  return jax.vjp(
      functools.partial(
          _run_fused_gdn,
          key_head_dim=key_head_dim,
          value_head_dim=value_head_dim,
      ),
      q,
      k,
      v,
      a,
      b,
      conv_q_weight,
      conv_k_weight,
      conv_v_weight,
      a_log,
      dt_bias,
  )


def _input_spec(*tensors: torch.Tensor) -> str:
  return ";".join(
      ",".join(str(d) for d in t.shape) + ":" + str(t.dtype).split(".")[-1]
      for t in tensors
  )


def _parse_input_spec(spec: str) -> list[jax.ShapeDtypeStruct]:
  structs = []
  for item in spec.split(";"):
    shape, dtype = item.split(":")
    structs.append(
        jax.ShapeDtypeStruct(
            tuple(int(d) for d in shape.split(",") if d), jnp.dtype(dtype)
        )
    )
  return structs


def _rebuild_vjp(vjp_struct, residuals: Sequence[jax.Array]):
  leaves = jax.tree_util.tree_leaves(vjp_struct)
  expected = [(tuple(l.shape), l.dtype) for l in leaves]
  actual = [(tuple(r.shape), r.dtype) for r in residuals]
  if expected != actual:
    raise ValueError(
        "Fused GDN residuals do not match the VJP structure:"
        f" expected {expected}, got {actual}"
    )
  return jax.tree_util.tree_unflatten(
      jax.tree_util.tree_structure(vjp_struct), list(residuals)
  )


@pallas.jax_op("tt_qwen35::fused_conv1d_gdn_fwd")
def _fused_gdn_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_q_weight: jax.Array,
    conv_k_weight: jax.Array,
    conv_v_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    key_head_dim: int,
    value_head_dim: int,
) -> jax.Array:
  return _run_fused_gdn(
      q,
      k,
      v,
      a,
      b,
      conv_q_weight,
      conv_k_weight,
      conv_v_weight,
      a_log,
      dt_bias,
      key_head_dim=key_head_dim,
      value_head_dim=value_head_dim,
  )


@pallas.jax_op("tt_qwen35::fused_conv1d_gdn_fwd_res")
def _fused_gdn_fwd_res(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_q_weight: jax.Array,
    conv_k_weight: jax.Array,
    conv_v_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    key_head_dim: int,
    value_head_dim: int,
) -> list[jax.Array]:
  out, vjp = _fused_gdn_vjp(
      q,
      k,
      v,
      a,
      b,
      conv_q_weight,
      conv_k_weight,
      conv_v_weight,
      a_log,
      dt_bias,
      key_head_dim=key_head_dim,
      value_head_dim=value_head_dim,
  )
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_qwen35::fused_conv1d_gdn_bwd_res")
def _fused_gdn_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    key_head_dim: int,
    value_head_dim: int,
) -> tuple[jax.Array, ...]:
  structs = _parse_input_spec(input_spec)
  _, vjp_struct = jax.eval_shape(
      functools.partial(
          _fused_gdn_vjp,
          key_head_dim=key_head_dim,
          value_head_dim=value_head_dim,
      ),
      *structs,
  )
  vjp = _rebuild_vjp(vjp_struct, residuals)
  grads = vjp(grad_out.astype(structs[0].dtype))
  return tuple(g.astype(s.dtype) for g, s in zip(grads, structs))


def _setup_context_res(ctx, inputs, output):
  *tensors, key_head_dim, value_head_dim = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  ctx.input_spec = _input_spec(*tensors)
  ctx.key_head_dim = key_head_dim
  ctx.value_head_dim = value_head_dim


def _backward_res(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 12
  grads = _fused_gdn_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      ctx.key_head_dim,
      ctx.value_head_dim,
  )
  return (*grads, None, None)


_fused_gdn_fwd_res.register_autograd(
    _backward_res, setup_context=_setup_context_res
)


def fused_conv1d_gdn_torch(
    q_BSC: torch.Tensor,
    k_BSC: torch.Tensor,
    v_BSC: torch.Tensor,
    a_BSH: torch.Tensor,
    b_BSH: torch.Tensor,
    conv_q_weight_C1W: torch.Tensor,
    conv_k_weight_C1W: torch.Tensor,
    conv_v_weight_C1W: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
    *,
    key_head_dim: int,
    value_head_dim: int,
) -> torch.Tensor:
  """Runs fused Conv1D + GDN forward/backward via Pallas Mosaic TPU."""
  tensors = (
      q_BSC.contiguous(),
      k_BSC.contiguous(),
      v_BSC.contiguous(),
      a_BSH.contiguous(),
      b_BSH.contiguous(),
      conv_q_weight_C1W.contiguous(),
      conv_k_weight_C1W.contiguous(),
      conv_v_weight_C1W.contiguous(),
      A_log_H.contiguous(),
      dt_bias_H.contiguous(),
  )
  if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
    # The region lets a scan body's memory policy keep the output and residuals.
    with annotate_region(GATED_DELTA_CORE):
      outs = _fused_gdn_fwd_res(*tensors, key_head_dim, value_head_dim)
    return outs[0]
  return _fused_gdn_fwd(*tensors, key_head_dim, value_head_dim)


__all__ = ["fused_conv1d_gdn_torch"]
