"""Splash Attention integration for torch_tpu via Pallas and Tokamax.

Wraps Tokamax's splash_attention_kernel for use with PyTorch tensors on TPU.
Uses torch_tpu._internal.pallas.pallas.jax_op to bridge JAX -> PyTorch.
"""

import dataclasses
import functools
import logging
import math
from typing import Optional

# JAX imports
import jax
import jax.numpy as jnp
import numpy as np
import torch
# torch_tpu Pallas bridge
from torch_tpu._internal import pallas
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INNER_ATTENTION,
    annotate_region,
)
from torchtitan.experiments.tpu.distributed.headtail import (
    make_cp_segment_ids,
    make_headtail_splash_mask,
    slice_cp_mask_info,
)
from torchtitan.experiments.tpu.kernels import splash_tbwd

logger = logging.getLogger(__name__)

try:
  from tokamax._src.ops.splash_attention import splash_attention_kernel  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.splash_attention import splash_attention_mask  # pylint: disable=g-import-not-at-top
except ImportError:
  from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_kernel  # pylint: disable=g-import-not-at-top
  from tokamax._src.ops.experimental.tpu.splash_attention import splash_attention_mask  # pylint: disable=g-import-not-at-top


# Taken from tokamax._src.ops.splash_attention.base.DEFAULT_MASK_VALUE.
_DEFAULT_MASK_VALUE = -0.7 * float(
    np.finfo(np.dtype("float32")).max
)


_MASK_INFO_SLICE_AXES = (
    ("mask_next", 0),
    ("active_rows", 0),
    ("active_cols", 0),
    ("num_active_blocks", 0),
    ("block_mask", 0),
    ("q_sequence", 0),
)

_make_mask = functools.partial(make_headtail_splash_mask, splash_attention_mask)


def _slice_mask_info(mask_info, cp_size: int, cp_rank: jax.Array | None):
  """Slice a Tokamax MaskInfo crafted for q_seq_shards=cp_size to cp_rank's shard."""
  return slice_cp_mask_info(mask_info, cp_size, cp_rank, _MASK_INFO_SLICE_AXES)


class TokamaxConfig:
  """Global configuration container for hardware-static hyperparameters."""
  block_q: int = 512
  block_kv: int = 512
  block_kv_compute: int = 512
  block_q_dkv: int = 512
  block_kv_dkv: int = 512
  block_kv_dkv_compute: int = 512
  block_q_dq: Optional[int] = None
  block_kv_dq: Optional[int] = None
  use_fused_bwd_kernel: bool = True
  use_vmap_bwd: bool = False
  q_layout: str = "HEAD_DIM_MINOR"
  k_layout: str = "HEAD_DIM_MINOR"
  v_layout: str = "HEAD_DIM_MINOR"
  num_stacked_q_heads: int = 1
  use_batch_loop_fwd: bool = False
  use_transposed_bwd: bool = False
  # Tokamax SplashConfig knobs; None / False keeps the Tokamax default (the
  # field is then not passed to SplashConfig at all).
  dq_reduction_steps: Optional[int] = None
  use_experimental_scheduler: bool = False
  # Experimental scheduler for the forward only.
  fwd_use_experimental_scheduler: bool = False
  dkv_reuse_scaled_q: bool = False

  @classmethod
  def update(cls, **kwargs):
    for k, v in kwargs.items():
      if v is not None:
        setattr(cls, k, v)


def _make_splash_attention_fn(
    seq_len: int,
    n_heads: int,
    n_kv_heads: int,
    is_causal: bool = True,
    local_window_size: int | None = None,
    block_q: int = 512,
    block_kv: int = 512,
    block_kv_compute: int = 512,
    block_q_dkv: int = 512,
    block_kv_dkv: int = 512,
    block_kv_dkv_compute: int = 512,
    block_q_dq: int | None = None,
    block_kv_dq: int | None = None,
    use_fused_bwd_kernel: bool = True,
    q_layout: str = "HEAD_DIM_MINOR",
    k_layout: str = "HEAD_DIM_MINOR",
    v_layout: str = "HEAD_DIM_MINOR",
    use_vmap_bwd: bool = False,
    kv_seq_len: int | None = None,
    num_stacked_q_heads: int = 1,
    use_batch_loop_fwd: bool = False,
    dq_reduction_steps: int | None = None,
    use_experimental_scheduler: bool = False,
    fwd_use_experimental_scheduler: bool = False,
    dkv_reuse_scaled_q: bool = False,
):
  """Create JAX splash attention forward and backward functions using Tokamax.

  Returns:
    (splash_fn, splash_bwd_fn): forward function taking (q, k, v) returning
      (out, logsumexp), and backward function taking (q, k, v, out, logsumexp,
      grad_out) returning (grad_q, grad_k, grad_v) WITHOUT re-running the
      forward.
  """
  del n_heads
  q_seq_len = seq_len
  kv_seq_len = kv_seq_len if kv_seq_len is not None else q_seq_len
  if kv_seq_len % q_seq_len != 0:
    raise ValueError(
        f"kv_seq_len ({kv_seq_len}) must be a multiple of q_seq_len"
        f" ({q_seq_len})."
    )
  cp_size = kv_seq_len // q_seq_len

  def _get_layout(layout_str):
    if layout_str == "HEAD_DIM_MINOR":
      return splash_attention_kernel.QKVLayout.HEAD_DIM_MINOR
    elif layout_str == "SEQ_MINOR":
      return splash_attention_kernel.QKVLayout.SEQ_MINOR
    else:
      raise ValueError(f"Unknown layout: {layout_str}")

  # Passed to SplashConfig only when set, so the defaults keep Tokamax's.
  extra_cfg_kwargs = {}
  if dq_reduction_steps is not None:
    extra_cfg_kwargs["dq_reduction_steps"] = dq_reduction_steps
  if use_experimental_scheduler:
    extra_cfg_kwargs["use_experimental_scheduler"] = True
  if dkv_reuse_scaled_q:
    extra_cfg_kwargs["dkv_reuse_scaled_q"] = True

  config = splash_attention_kernel.SplashConfig(
      block_q=min(block_q, q_seq_len),
      block_kv=min(block_kv, kv_seq_len),
      block_kv_compute=min(block_kv_compute, kv_seq_len),
      block_q_dkv=min(block_q_dkv, q_seq_len),
      block_kv_dkv=min(block_kv_dkv, kv_seq_len),
      block_kv_dkv_compute=min(block_kv_dkv_compute, kv_seq_len),
      block_q_dq=min(block_q_dq, q_seq_len)
      if not use_fused_bwd_kernel and block_q_dq is not None
      else None,
      block_kv_dq=min(block_kv_dq, kv_seq_len)
      if not use_fused_bwd_kernel and block_kv_dq is not None
      else None,
      use_fused_bwd_kernel=use_fused_bwd_kernel,
      q_layout=_get_layout(q_layout),
      k_layout=_get_layout(k_layout),
      v_layout=_get_layout(v_layout),
      num_stacked_q_heads=num_stacked_q_heads,
      **extra_cfg_kwargs,
  )
  if cp_size > 1 and (
      getattr(config, "qk_diag_skip", False)
      or getattr(config, "sv_diag_skip", False)
  ):
    raise NotImplementedError(
        "Tokamax *_diag_skip assumes natural Q order; unsupported with"
        " head-tail CP."
    )

  mask_shape = (kv_seq_len, kv_seq_len)
  single_mask = _make_mask(mask_shape, is_causal, local_window_size, cp_size)

  is_mqa = n_kv_heads == 1

  if is_mqa:
    splash_kernel = splash_attention_kernel.make_splash_mqa_single_device(
        mask=single_mask,
        config=config,
        q_seq_shards=cp_size,
    )
  else:
    splash_kernel = splash_attention_kernel.make_splash_mha_single_device(
        mask=single_mask,
        config=config,
        q_seq_shards=cp_size,
    )

  # Static mask infos and kernel kwargs from creation time.
  # Packed documents are masked only by the runtime segment IDs below, over the
  # static causal/local block metadata (the batch-native masking mode of
  # splash_attention.py). TODO: document-aware block skipping. Tokamax's
  # MaskInfo is a compacted active-block list (active_rows/active_cols), not
  # the block_mask grid that splash_attention._document_aware_mask_info
  # rewrites, so skipping cross-document blocks needs a per-example recompaction.
  fwd_mask_info = splash_kernel.fwd_mask_info
  dkv_mask_info = splash_kernel.dkv_mask_info
  _mask_value = splash_kernel.kwargs.get("mask_value", _DEFAULT_MASK_VALUE)
  _mask_function = splash_kernel.kwargs.get("mask_function", None)
  _fwd_mask_sparsity = splash_kernel.kwargs.get("fwd_mask_sparsity", 1.0)
  _dkv_mask_sparsity = splash_kernel.kwargs.get("dkv_mask_sparsity", 1.0)

  def _segment_ids(segment_ids_b, cp_rank=None):
    return make_cp_segment_ids(
        splash_attention_kernel.SegmentIds,
        segment_ids_b,
        cp_size,
        q_seq_len,
        cp_rank,
    )

  fwd_config = config
  if fwd_use_experimental_scheduler:
    fwd_config = dataclasses.replace(config, use_experimental_scheduler=True)

  @jax.jit
  def splash_fn(q, k, v, segment_ids=None, cp_rank=None):
    """Forward: returns (out, logsumexp) for the whole batch."""
    head_dim = q.shape[-1]
    scale = jnp.array(1.0 / math.sqrt(head_dim), dtype=q.dtype)
    q_scaled = q * scale
    fwd_mask_info_sliced = _slice_mask_info(fwd_mask_info, cp_size, cp_rank)

    def _single_fwd_with_lse(q_b, k_b, v_b, segment_ids_b):
      """Forward for one batch element; returns (out_b, logsumexp_b)."""
      # q_b is already scaled (q * 1/sqrt(head_dim)) from the caller.
      # pylint: disable=protected-access
      out_b, stats_b = splash_attention_kernel._splash_attention_forward(
          fwd_mask_info_sliced,
          q_b,
          k_b,
          v_b,
          segment_ids=_segment_ids(segment_ids_b, cp_rank),
          sinks=None,
          mask_value=_mask_value,
          is_mqa=is_mqa,
          config=fwd_config,
          save_residuals=True,
          mask_function=_mask_function,
          fwd_mask_sparsity=_fwd_mask_sparsity,
      )
      # pylint: enable=protected-access
      return out_b, stats_b["logsumexp"]

    if use_batch_loop_fwd:
      per_example = [
          _single_fwd_with_lse(
              q_scaled[b],
              k[b],
              v[b],
              None if segment_ids is None else segment_ids[b],
          )
          for b in range(q.shape[0])
      ]
      return tuple(jnp.stack(xs) for xs in zip(*per_example))
    # in_axes=None broadcasts a None segment_ids to every batch element.
    seg_axis = None if segment_ids is None else 0
    out, logsumexp = jax.vmap(
        _single_fwd_with_lse, in_axes=(0, 0, 0, seg_axis)
    )(q_scaled, k, v, segment_ids)
    return out, logsumexp

  @jax.jit
  def splash_bwd_fn(q, k, v, out, logsumexp, g, segment_ids=None, cp_rank=None):
    """Backward: uses saved (out, logsumexp) — no extra forward pass."""
    head_dim = q.shape[-1]
    scale = jnp.array(1.0 / math.sqrt(head_dim), dtype=q.dtype)
    q_scaled = q * scale
    dkv_mask_info_sliced = _slice_mask_info(dkv_mask_info, cp_size, cp_rank)

    def _single_bwd(
        q_scaled_b, k_b, v_b, out_b, logsumexp_b, g_b, segment_ids_b
    ):
      """Backward for one batch element using precomputed residuals."""
      res = (
          q_scaled_b,
          k_b,
          v_b,
          _segment_ids(segment_ids_b, cp_rank),
          None,  # sinks
          out_b,
          logsumexp_b,
          dkv_mask_info_sliced,
          None,  # prng_key (added in upstream tokamax)
      )
      # pylint: disable=protected-access
      all_grads = splash_attention_kernel._splash_attention_bwd(
          False,  # save_residuals (nondiff)
          _mask_value,  # mask_value (nondiff)
          is_mqa,  # is_mqa (nondiff)
          config,  # config (nondiff)
          _mask_function,  # mask_function (nondiff)
          _fwd_mask_sparsity,  # fwd_mask_sparsity (nondiff)
          _dkv_mask_sparsity,  # dkv_mask_sparsity (nondiff)
          res,  # residuals
          g_b,  # do (output gradient)
      )
      # pylint: enable=protected-access
      return all_grads[2], all_grads[3], all_grads[4]  # dq_scaled, dk, dv

    def _scan_bwd_body(carry, args):
      """Single-element backward body for jax.lax.scan (sequential over batch)."""
      q_scaled_b, k_b, v_b, out_b, logsumexp_b, g_b = args[:6]
      segment_ids_b = args[6] if len(args) > 6 else None
      dq_scaled_b, dk_b, dv_b = _single_bwd(
          q_scaled_b, k_b, v_b, out_b, logsumexp_b, g_b, segment_ids_b
      )
      return carry, (dq_scaled_b, dk_b, dv_b)

    if use_vmap_bwd:
      seg_axis = None if segment_ids is None else 0
      dq_scaled, dk, dv = jax.vmap(
          _single_bwd, in_axes=(0, 0, 0, 0, 0, 0, seg_axis)
      )(q_scaled, k, v, out, logsumexp, g, segment_ids)
    else:
      scan_xs = (q_scaled, k, v, out, logsumexp, g)
      if segment_ids is not None:
        scan_xs += (segment_ids,)
      _, (dq_scaled, dk, dv) = jax.lax.scan(_scan_bwd_body, None, scan_xs)
    # Chain rule: q_scaled = q * scale  =>  dq = dq_scaled * scale
    dq = dq_scaled * scale
    return dq, dk, dv

  return splash_fn, splash_bwd_fn


def _scale_q_ratio(q_tr: jax.Array, ratio: float) -> jax.Array:
  """q_tr * bf16(ratio), rounded to q's dtype even if XLA keeps excess precision."""
  ratio = float(np.asarray(ratio, dtype=q_tr.dtype))
  finfo = jnp.finfo(q_tr.dtype)
  return jax.lax.reduce_precision(
      q_tr.astype(jnp.float32) * ratio,
      exponent_bits=finfo.nexp,
      mantissa_bits=finfo.nmant,
  ).astype(q_tr.dtype)


def jax_attention_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array | None,
    cp_rank: jax.Array | None,
    is_causal: bool,
    local_window_size: int,  # Sentinel int: -1 means None
    scale: float,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_q_dkv: int,
    block_kv_dkv: int,
    block_kv_dkv_compute: int,
    block_q_dq: int | None,
    block_kv_dq: int | None,
    use_fused_bwd_kernel: bool,
    use_vmap_bwd: bool,
    q_layout: str,
    k_layout: str,
    v_layout: str,
    num_stacked_q_heads: int,
    use_batch_loop_fwd: bool,
    use_transposed_bwd: bool,
    dq_reduction_steps: int | None,
    use_experimental_scheduler: bool,
    fwd_use_experimental_scheduler: bool,
    dkv_reuse_scaled_q: bool,
) -> tuple[jax.Array, jax.Array]:
  """Forward attention in JAX using Pallas.

  Accepts raw PyTorch layouts: (batch, seq_len, heads, head_dim), and
  optional int32 ``segment_ids`` of shape (batch, kv_seq_len) for packed
  documents. The tiling/layout fields arrive as arguments (see
  _kernel_config_args) so they are part of the jax_op compile-cache key.
  """
  del use_transposed_bwd  # backward only
  seq_len = q.shape[1]
  kv_seq_len = k.shape[1]
  n_heads = q.shape[2]
  n_kv_heads = k.shape[2]

  local_window_size_opt = local_window_size if local_window_size != -1 else None

  # 1. Transpose/Squeeze inside JAX so JIT fuses operations
  q_tr = jnp.transpose(q, (0, 2, 1, 3))

  if n_kv_heads == 1:
    k_tr = jnp.squeeze(k, axis=2)
    v_tr = jnp.squeeze(v, axis=2)
  else:
    k_tr = jnp.transpose(k, (0, 2, 1, 3))
    v_tr = jnp.transpose(v, (0, 2, 1, 3))

  splash_fn, _ = _make_splash_attention_fn(
      seq_len=seq_len,
      kv_seq_len=kv_seq_len,
      n_heads=n_heads,
      n_kv_heads=n_kv_heads,
      is_causal=is_causal,
      local_window_size=local_window_size_opt,
      block_q=block_q,
      block_kv=block_kv,
      block_kv_compute=block_kv_compute,
      block_q_dkv=block_q_dkv,
      block_kv_dkv=block_kv_dkv,
      block_kv_dkv_compute=block_kv_dkv_compute,
      block_q_dq=block_q_dq,
      block_kv_dq=block_kv_dq,
      use_fused_bwd_kernel=use_fused_bwd_kernel,
      use_vmap_bwd=use_vmap_bwd,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      num_stacked_q_heads=num_stacked_q_heads,
      use_batch_loop_fwd=use_batch_loop_fwd,
      dq_reduction_steps=dq_reduction_steps,
      use_experimental_scheduler=use_experimental_scheduler,
      fwd_use_experimental_scheduler=fwd_use_experimental_scheduler,
      dkv_reuse_scaled_q=dkv_reuse_scaled_q,
  )

  # Apply scaling inside the compiled JAX pipeline
  default_scale = 1.0 / math.sqrt(q.shape[-1])
  if abs(scale - default_scale) > 1e-6:
    q_tr = _scale_q_ratio(q_tr, scale / default_scale)

  out_tr, logsumexp = splash_fn(q_tr, k_tr, v_tr, segment_ids, cp_rank)

  # Transpose back: (B, H, S, d) -> (B, S, H, d)
  out = jnp.transpose(out_tr, (0, 2, 1, 3))
  return out, logsumexp


def _transposed_bwd_unsupported_reason(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    is_causal: bool,
    local_window_size: int | None,
) -> str | None:
  """Why splash_tbwd cannot compute this backward, or None if it can."""
  if not is_causal or local_window_size is not None:
    # Not fundamental (see "Other limitations" in splash_tbwd.py), but no
    # model needs it from splash_tbwd yet.
    return (
        "it implements causal attention without a window; got"
        f" is_causal={is_causal}, local_window_size={local_window_size}"
    )
  if k.shape[1] != q.shape[1]:
    # Not fundamental either, but splash_tbwd's VMEM / SMEM limits assume
    # kv_seq_len == seq_len (K / V / dK / dV stay resident along the kv
    # length) and the head-tail CP path is untested with it.
    return (
        "it does not support context parallelism (kv_seq_len"
        f" {k.shape[1]} != seq_len {q.shape[1]})"
    )
  hardware_reason = splash_tbwd.hardware_unsupported_reason()
  if hardware_reason is not None:
    return hardware_reason
  if q.shape[2] == k.shape[2]:
    # Supported, but slower: with one q head per step, the per-step work
    # (K / V tile loads, lse / di, step overhead) is not shared across heads.
    # TPU7x shape sweep: 0.51-0.90x Tokamax's best backward config.
    return "with one q head per kv head the Tokamax backward is faster"
  return splash_tbwd.unsupported_reason(q.shape, k.shape, v.shape, q.dtype)


def _forward_q_scale(q: jax.Array, scale: float) -> float:
  """The softmax scale as the forward applies it to q, before the Tokamax kernel.

  The product of the forward's constants, each rounded to q.dtype:
  bf16(1 / sqrt(head_dim)) (splash_fn; bf16(1/sqrt(128)) is 1.1e-4 below the
  exact value) times bf16(scale / default_scale) when the scale is not the
  default. The product is exact in f32, but the forward rounds q after each
  multiply; `_forward_q_ratio` lets splash_tbwd repeat both roundings.
  """
  default_scale = 1.0 / math.sqrt(q.shape[-1])
  q_scale = float(np.asarray(default_scale, dtype=q.dtype))
  if abs(scale - default_scale) > 1e-6:
    q_scale *= float(np.asarray(scale / default_scale, dtype=q.dtype))
  return q_scale


def _forward_q_ratio(q: jax.Array, scale: float) -> float:
  """bf16(scale / default_scale), the forward's first multiply of q; 1.0 at the default scale.

  The forward rounds q * ratio to q.dtype (`_scale_q_ratio`) before splash_fn
  multiplies by 1 / sqrt(head_dim) and rounds again. Rounding is not
  associative, so splash_tbwd repeats both roundings rather than one multiply
  by `_forward_q_scale`; at the default scale it compiles the one-multiply path.
  """
  default_scale = 1.0 / math.sqrt(q.shape[-1])
  if abs(scale - default_scale) <= 1e-6:
    return 1.0
  return float(np.asarray(scale / default_scale, dtype=q.dtype))


@functools.cache
def _warn_transposed_bwd_fallback(reason: str) -> None:
  logger.warning(
      "use_transposed_bwd: using the Tokamax backward instead of splash_tbwd:"
      f" {reason}."
  )


def jax_attention_bwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    logsumexp: jax.Array,
    grad_out: jax.Array,
    segment_ids: jax.Array | None,
    cp_rank: jax.Array | None,
    is_causal: bool,
    local_window_size: int,  # Sentinel int: -1 means None
    scale: float,
    block_q: int,
    block_kv: int,
    block_kv_compute: int,
    block_q_dkv: int,
    block_kv_dkv: int,
    block_kv_dkv_compute: int,
    block_q_dq: int | None,
    block_kv_dq: int | None,
    use_fused_bwd_kernel: bool,
    use_vmap_bwd: bool,
    q_layout: str,
    k_layout: str,
    v_layout: str,
    num_stacked_q_heads: int,
    use_batch_loop_fwd: bool,
    use_transposed_bwd: bool,
    dq_reduction_steps: int | None,
    use_experimental_scheduler: bool,
    fwd_use_experimental_scheduler: bool,
    dkv_reuse_scaled_q: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Backward attention in JAX calling direct Pallas kernel backward.

  With ``use_transposed_bwd`` the gradients come from splash_tbwd (one call
  for the whole batch, see splash_tbwd.py) instead of Tokamax's dkv kernel;
  the forward residuals are the same. Attention splash_tbwd does not support
  falls back to the Tokamax backward with a warning.
  """
  seq_len = q.shape[1]
  kv_seq_len = k.shape[1]
  n_heads = q.shape[2]
  n_kv_heads = k.shape[2]

  local_window_size_opt = local_window_size if local_window_size != -1 else None

  tbwd_reason = (
      _transposed_bwd_unsupported_reason(
          q, k, v, is_causal, local_window_size_opt
      )
      if use_transposed_bwd
      else None
  )
  if tbwd_reason is not None:
    _warn_transposed_bwd_fallback(tbwd_reason)
  if use_transposed_bwd and tbwd_reason is None:
    # Tokamax's logsumexp residual is in the log2 domain splash_tbwd takes
    # (SplashConfig.use_base2_exp, the default). splash_tbwd rounds q as the
    # forward does to rebuild P from it, so P matches the saved lse.
    return splash_tbwd.transposed_attention_bwd(
        q, k, v, out, logsumexp, grad_out, segment_ids,
        q_scale=_forward_q_scale(q, scale),
        q_ratio=_forward_q_ratio(q, scale),
    )

  # 1. Transpose/Squeeze inputs inside JAX
  q_tr = jnp.transpose(q, (0, 2, 1, 3))
  out_tr = jnp.transpose(out, (0, 2, 1, 3))
  grad_out_tr = jnp.transpose(grad_out, (0, 2, 1, 3))

  if n_kv_heads == 1:
    k_tr = jnp.squeeze(k, axis=2)
    v_tr = jnp.squeeze(v, axis=2)
  else:
    k_tr = jnp.transpose(k, (0, 2, 1, 3))
    v_tr = jnp.transpose(v, (0, 2, 1, 3))

  _, splash_bwd_fn = _make_splash_attention_fn(
      seq_len=seq_len,
      kv_seq_len=kv_seq_len,
      n_heads=n_heads,
      n_kv_heads=n_kv_heads,
      is_causal=is_causal,
      local_window_size=local_window_size_opt,
      block_q=block_q,
      block_kv=block_kv,
      block_kv_compute=block_kv_compute,
      block_q_dkv=block_q_dkv,
      block_kv_dkv=block_kv_dkv,
      block_kv_dkv_compute=block_kv_dkv_compute,
      block_q_dq=block_q_dq,
      block_kv_dq=block_kv_dq,
      use_fused_bwd_kernel=use_fused_bwd_kernel,
      use_vmap_bwd=use_vmap_bwd,
      q_layout=q_layout,
      k_layout=k_layout,
      v_layout=v_layout,
      num_stacked_q_heads=num_stacked_q_heads,
      use_batch_loop_fwd=use_batch_loop_fwd,
      dq_reduction_steps=dq_reduction_steps,
      use_experimental_scheduler=use_experimental_scheduler,
      fwd_use_experimental_scheduler=fwd_use_experimental_scheduler,
      dkv_reuse_scaled_q=dkv_reuse_scaled_q,
  )

  default_scale = 1.0 / math.sqrt(q.shape[-1])
  if abs(scale - default_scale) > 1e-6:
    q_tr = _scale_q_ratio(q_tr, scale / default_scale)

  dq_tr, dk_tr, dv_tr = splash_bwd_fn(
      q_tr, k_tr, v_tr, out_tr, logsumexp, grad_out_tr, segment_ids, cp_rank
  )

  # Chain rule for the q pre-scaling above: splash_bwd_fn returns the
  # gradient wrt the SCALED q, so a non-default scale needs the same
  # ratio applied to dq (without it, dq is off by default_scale/scale).
  if abs(scale - default_scale) > 1e-6:
    dq_tr = dq_tr * (scale / default_scale)

  # Transpose/Expand back to original PyTorch layouts
  dq = jnp.transpose(dq_tr, (0, 2, 1, 3))

  if n_kv_heads == 1:
    dk = jnp.expand_dims(dk_tr, axis=2)
    dv = jnp.expand_dims(dv_tr, axis=2)
  else:
    dk = jnp.transpose(dk_tr, (0, 2, 1, 3))
    dv = jnp.transpose(dv_tr, (0, 2, 1, 3))

  return dq, dk, dv


# Register standard top-level global Custom Operators exactly like call_kernel.py!
splash_op: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::tokamax_splash_attn_fwd", jax_attention_fwd
)

splash_op_backward: torch._library.custom_ops.CustomOpDef = pallas.jax_op(
    "pallas::tokamax_splash_attn_bwd", jax_attention_bwd
)


_KERNEL_CONFIG_FIELDS = (
    "block_q",
    "block_kv",
    "block_kv_compute",
    "block_q_dkv",
    "block_kv_dkv",
    "block_kv_dkv_compute",
    "block_q_dq",
    "block_kv_dq",
    "use_fused_bwd_kernel",
    "use_vmap_bwd",
    "q_layout",
    "k_layout",
    "v_layout",
    "num_stacked_q_heads",
    "use_batch_loop_fwd",
    "use_transposed_bwd",
    "dq_reduction_steps",
    "use_experimental_scheduler",
    "fwd_use_experimental_scheduler",
    "dkv_reuse_scaled_q",
)


def _kernel_config_args() -> tuple:
  """TokamaxConfig values, in jax_attention_fwd/bwd argument order.

  Passed as op arguments rather than read inside the JAX functions: jax_op
  caches compiled kernels by argument values, so a config read inside would be
  invisible to the cache and a changed config could reuse a stale kernel.
  """
  return tuple(getattr(TokamaxConfig, name) for name in _KERNEL_CONFIG_FIELDS)


def setup_context(ctx, inputs, output, **kwargs):
  del kwargs
  # inputs: q, k, v, segment_ids, cp_rank, is_causal, local_window_size,
  # scale, then the _KERNEL_CONFIG_FIELDS values.
  (
      q,
      k,
      v,
      segment_ids,
      cp_rank,
      is_causal,
      local_window_size,
      scale,
  ) = inputs[:8]
  out, logsumexp = output
  ctx.save_for_backward(q, k, v, out, logsumexp, segment_ids, cp_rank)

  ctx.is_causal = is_causal
  ctx.local_window_size = local_window_size
  ctx.scale = scale
  ctx.kernel_config = inputs[8:]


def backward(ctx, grad_out, grad_lse):
  del grad_lse  # Unused
  q, k, v, out, logsumexp, segment_ids, cp_rank = ctx.saved_tensors

  # Call our clean JAX backward global top-level custom operator!
  dq, dk, dv = splash_op_backward(
      q,
      k,
      v,
      out,
      logsumexp,
      grad_out,
      segment_ids,
      cp_rank,
      ctx.is_causal,
      ctx.local_window_size,
      ctx.scale,
      *ctx.kernel_config,
  )
  # One gradient per forward input; segment_ids, cp_rank, and the scalars get None.
  return (dq, dk, dv) + (None,) * (5 + len(ctx.kernel_config))


# Register the autograd!
splash_op.register_autograd(backward, setup_context=setup_context)


def splash_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segment_ids: Optional[torch.Tensor] = None,
    cp_rank: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    is_causal: bool = True,
    local_window_size: Optional[int] = None,
    enable_gqa: bool = False,
    block_q: Optional[int] = None,
    block_kv: Optional[int] = None,
    block_dkv: Optional[int] = None,
    block_kv_compute: Optional[int] = None,
    block_q_dkv: Optional[int] = None,
    block_kv_dkv: Optional[int] = None,
    block_kv_dkv_compute: Optional[int] = None,
    block_q_dq: Optional[int] = None,
    block_kv_dq: Optional[int] = None,
    use_fused_bwd_kernel: Optional[bool] = None,
    use_vmap_bwd: Optional[bool] = None,
    q_layout: Optional[str] = None,
    k_layout: Optional[str] = None,
    v_layout: Optional[str] = None,
) -> torch.Tensor:
  """Replacement for F.scaled_dot_product_attention using Tokamax splash attention.

  ``segment_ids`` is an optional (batch, kv_seq_len) int32 tensor of per-token
  document ids for packed sequences; tokens attend only within their own
  document, on top of the causal/local mask.
  """
  # These are accepted for signature compatibility with the JAX splash wrapper
  # but are NOT the channel that reaches the kernel: the kernel is configured
  # from the process-global TokamaxConfig, which the patch populates once at
  # setup.
  # Passing a value here that disagrees with TokamaxConfig would silently do
  # nothing, so refuse it rather than discard it -- a caller who tiles through
  # this path is wrong about how the kernel is configured.
  _passed = {
      "block_q": block_q, "block_kv": block_kv, "block_dkv": block_dkv,
      "block_kv_compute": block_kv_compute, "block_q_dkv": block_q_dkv,
      "block_kv_dkv": block_kv_dkv, "block_kv_dkv_compute": block_kv_dkv_compute,
      "block_q_dq": block_q_dq, "block_kv_dq": block_kv_dq,
      "use_fused_bwd_kernel": use_fused_bwd_kernel, "use_vmap_bwd": use_vmap_bwd,
      "q_layout": q_layout, "k_layout": k_layout, "v_layout": v_layout,
  }
  _conflicts = {
      k: (v, getattr(TokamaxConfig, k))
      for k, v in _passed.items()
      if v is not None and hasattr(TokamaxConfig, k) and v != getattr(TokamaxConfig, k)
  }
  if _conflicts:
    raise ValueError(
        "splash_sdpa received per-call tiling that disagrees with the active"
        " TokamaxConfig; this path cannot honor per-call tiles, so the values"
        " would be silently ignored. Set them on the SplashAttentionKernelConfig"
        f" instead. Conflicts (passed, active): {_conflicts}"
    )
  # Validate enable_gqa rather than ignore it. The stock splash_sdpa in
  # splash_attention.py enforces this same invariant, and the two functions are
  # meant to be interchangeable via a config flag -- so silently accepting a
  # wrong value here would make the two kernels disagree on identical input:
  # stock raises, tokamax runs on. That check catches a real mistake (passing
  # enable_gqa=False for a GQA shape); dropping it when the flag is flipped
  # would lose the assertion precisely when the kernel changes underneath you.
  n_heads, n_kv_heads = q.shape[2], k.shape[2]
  if enable_gqa != (n_heads != n_kv_heads):
    raise ValueError(
        f"enable_gqa ({enable_gqa}) does not match inputs: "
        f"n_heads={n_heads}, n_kv_heads={n_kv_heads}"
    )

  head_dim = q.shape[-1]
  if scale is None:
    scale = 1.0 / math.sqrt(head_dim)

  local_window_size_val = local_window_size if local_window_size is not None else -1

  # The region lets a scan body's memory policy keep the output and LSE.
  with annotate_region(ATTENTION_INNER_ATTENTION):
    out, _ = splash_op(
        q,
        k,
        v,
        segment_ids,
        cp_rank,
        is_causal,
        local_window_size_val,
        scale,
        *_kernel_config_args(),
    )
  return out
