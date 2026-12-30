"""Chunked gated delta rule on TPU with Tokamax's Pallas KDA kernels.

GatedDeltaNet's recurrence is Kimi Delta Attention (KDA) with one decay per
head instead of one per key channel: per token, ``S = exp(g) S``, then the delta
update ``S += beta k (v - k^T S)^T`` and ``o = scale * q^T S`` with
L2-normalized ``q`` and ``k``. ``tokamax_gated_delta`` broadcasts the per-head
log decay over the key channels and runs Tokamax's Mosaic TPU KDA forward and
backward kernels, which keep each 64-token chunk in VMEM, unlike the XLA
``chunked_gated_delta``, whose ``[chunk, chunk]`` intermediates round-trip
through HBM.

The JAX functions are bridged to PyTorch with ``torch_tpu``'s ``jax_op``. The
forward op also returns the backward kernel's residuals (the normalized
``q``/``k``, cumulative decays, chunk states, ...: the leaves of the
``jax.vjp`` closure), and the backward op runs only the backward kernels on
them instead of re-running the forward kernel. Without a gradient to compute
(``no_grad``, inference) the forward kernels run alone. Under full
rematerialization the residuals live from the recomputed forward to the
backward of the same layer.

Packed documents: given ``segment_ids``, the recurrence restarts at every
document through Tokamax's own ``segment_ids`` / ``max_num_segments`` API. The
kernels then lay every document out from a 64-token chunk boundary (always
``seq_len + 63 * max_num_segments`` tokens per row, however many documents the
row has) instead of masking within chunks, so ``max_num_segments`` bounds both
the documents per row and the extra work. Documents beyond it share the last
document id in the causal convolution too (``TokamaxGatedDeltaKernel.
document_ids``): they run as one sequence, as without document resets. Set
``max_num_segments`` (an override argument) to the most documents a row holds.

Decay clamp: the per-token log decay ``g`` is clamped to at least
``min_log_decay`` (-5 by default; see ``DEFAULT_MIN_LOG_DECAY``), so this
kernel computes a slightly different function from the unclamped XLA
``chunked_gated_delta`` wherever ``g < -5``. Such a token keeps
``exp(-5)`` = 0.7% of the state instead of less, and passes no gradient to
``A_log``, ``dt_bias`` and ``in_proj_a`` (the unclamped gradient there is
proportional to ``exp(g)`` < 0.7%). At initialization most gates are below -5:
on a 35B-A3B GatedDeltaNet layer after ``init_states`` (71.5% clamped), the
clamp moves the output and most gradients by about 1% and the A_log / dt_bias
/ in_proj_a gradients by 4.5-6.3% (relative L2; measured on TPU7x, see
``test_decay_clamp_deviation_at_init``). With bf16 inputs the kernels' own
rounding moves those three gradients further (65% / 55% / 12%, cosine 0.85 /
0.89 / 0.99, vs <= 5.5e-3 in fp32); a 10-step debug-model run stays within
4e-4 of the XLA losses (``test_debug_model_losses_match_xla``).
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
import functools
from typing import Any

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from torchtitan.config.override import derive, override
from torchtitan.experiments.tpu.kernels import pallas_vmem
from torchtitan.experiments.tpu.qwen3_5.gated_delta import causal_conv_silu
from torchtitan.experiments.tpu.qwen3_5.gated_delta import per_row_segment_ids
from torchtitan.experiments.tpu.qwen3_5.gated_delta import TpuGatedDeltaKernel

logger = logging.getLogger(__name__)

# The minimum Tokamax release with the Kimi Delta Attention op;
# `torchtitan/experiments/tpu/requirements.txt` pins a newer (nightly) release
# for `tokamax.ops.gated_delta_net` (`use_fused_gdn=True`).
MIN_TOKAMAX_VERSION = "0.0.17"
_KDA_REQUIREMENT = (
    f"TokamaxGatedDeltaKernel needs tokamax>={MIN_TOKAMAX_VERSION} (the Kimi"
    " Delta Attention op with the Mosaic TPU backend): pip install -r"
    " torchtitan/experiments/tpu/requirements.txt"
)
_GDN_REQUIREMENT = (
    "TokamaxGatedDeltaKernel(use_fused_gdn=True) needs a Tokamax build with"
    " tokamax.ops.gated_delta_net and the Mosaic TPU backend: pip install -r"
    " torchtitan/experiments/tpu/requirements.txt"
)
_GDN_VALID_CHUNK_SIZES = (16, 32, 64, 128, 256, 512)
_MAX_CONV_KERNEL_SIZE = 8

# Lower bound on the per-token log decay required by the per-channel Mosaic KDA
# backward kernel: it re-centers each 16-token sub-block on the sub-block's
# maximum cumulative decay, so intermediates grow over up to 15 steps like
# ``exp(-15 * g)`` and overflow fp32 (~3.4e38) below about ``-88.7 / 15 = -5.9``
# (the model's initialization reaches -70 and beyond, which gave NaN gradients).
# Tokamax's own tests and its sigmoid gate's ``lower_bound`` use ``[-5, 0)``.
# Faster decays are clamped: ``exp(-5)`` = 0.7% per token already discards the
# state within two tokens.
MIN_SUPPORTED_LOG_DECAY = -5.0
DEFAULT_MIN_LOG_DECAY = MIN_SUPPORTED_LOG_DECAY

# Default packed-document budget (``TokamaxGatedDeltaKernel.Config.
# max_num_segments``): one document per this many tokens of a row, with at
# least ``MIN_NUM_SEGMENTS`` per row.
# Tokamax pads each document to a 64-token chunk boundary, so at >= 2K context
# this costs 63 / 512 = 12% more kernel tokens (and ~20-31% longer step time
# end-to-end when resets are enabled), while short packed rows (< 2K, such as RL
# micro-batches) still keep multiple documents apart instead of collapsing to
# ``max_num_segments = 1`` (no resets).
TOKENS_PER_SEGMENT = 512
MIN_NUM_SEGMENTS = 4

# The Mosaic kernels' limits (tokamax/_src/ops/kda/pallas_mosaic_tpu.py).
_KERNEL_CHUNK = 64
_MAX_KERNEL_HEAD_DIM = 256
_MIN_TPU_GENERATION = 6
_KERNEL_DTYPES = (torch.bfloat16, torch.float32)

# The forward ops whose outputs (out + residuals) `TPUSelectiveAC` saves under
# `save_kda_residuals` (`components/activation_checkpoint.py` matches them by
# name, with its own copy of this tuple; a test keeps the two equal).
KDA_FWD_OPS = (
    "tt_qwen35::gated_delta_segments_fwd_res",
    "tt_qwen35::gated_delta_fwd_res",
)


@functools.lru_cache(maxsize=1)
def _import_gdn() -> tuple[Any, Exception | None]:
  """Imports Tokamax's natural-layout GDN op: ``(gated_delta_net, error)``."""
  try:
    # pylint: disable=g-import-not-at-top
    from tokamax import ops as tokamax_ops
    from tokamax._src.ops.kda import pallas_mosaic_tpu  # pylint: disable=unused-import
    # pylint: enable=g-import-not-at-top

    return tokamax_ops.gated_delta_net, None
  except (ImportError, AttributeError, SyntaxError) as e:
    return None, e


def has_tokamax_gdn() -> bool:
  """Whether Tokamax with Mosaic TPU ``gated_delta_net`` is installed."""
  return _import_gdn()[0] is not None


def _require_tokamax_gdn():
  """Returns Tokamax's ``gated_delta_net``, or raises ImportError."""
  gated_delta_net, error = _import_gdn()
  if gated_delta_net is None:
    raise ImportError(_GDN_REQUIREMENT) from error
  return gated_delta_net


@functools.lru_cache(maxsize=1)
def _import_kda() -> tuple[Any, Exception | None]:
  """Imports Tokamax's KDA op on first use: ``(kimi_delta_attention, error)``.

  Imported lazily, so config validation, override resolution and the XLA
  fallback work without Tokamax.
  """
  try:
    # pylint: disable=g-import-not-at-top
    from tokamax import ops as tokamax_ops
    # Check that the Mosaic TPU backend imports: the KDA op catches a missing
    # Pallas/Mosaic dependency at import time and leaves only `"xla"`.
    from tokamax._src.ops.kda import pallas_mosaic_tpu  # pylint: disable=unused-import
    # pylint: enable=g-import-not-at-top

    return tokamax_ops.kimi_delta_attention, None
  except (ImportError, AttributeError, SyntaxError) as e:
    # Tokamax releases before 0.0.17 have no KDA op, and some do not import
    # under typeguard >= 3 (SyntaxError, openxla/tokamax#240).
    return None, e


def has_tokamax_kda() -> bool:
  """Whether a Tokamax build with the Mosaic TPU KDA op is installed."""
  return _import_kda()[0] is not None


def tokamax_kda_import_error() -> str | None:
  """Reason the Mosaic TPU KDA op failed to import, or None."""
  error = _import_kda()[1]
  return None if error is None else str(error)


def _require_tokamax_kda():
  """Returns Tokamax's ``kimi_delta_attention``, or raises ImportError."""
  kimi_delta_attention, error = _import_kda()
  if kimi_delta_attention is None:
    raise ImportError(_KDA_REQUIREMENT) from error
  return kimi_delta_attention


def supports_current_tpu() -> bool:
  """Whether the attached TPU meets Mosaic KDA's generation >= 6 requirement."""
  gen = pallas_vmem.tpu_generation()
  return gen is not None and gen >= _MIN_TPU_GENERATION


def _heads_first(x: jax.Array) -> jax.Array:
  """``[B, T, H, ...]`` -> ``[H, B, T, ...]`` (Tokamax KDA's layout)."""
  return jnp.moveaxis(x, 2, 0)


def _gated_delta(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    min_log_decay: float,
    segment_ids: jax.Array | None = None,
    max_num_segments: int | None = None,
) -> jax.Array:
  """Gated delta rule via Mosaic KDA; ``[B, T, H, D]`` in and out.

  ``segment_ids`` (``[B, T]``, 1-based per row) restarts the recurrence at
  every document, with at most ``max_num_segments`` documents per row.
  """
  q_h, k_h, v_h = _heads_first(q), _heads_first(k), _heads_first(v)
  # NOTE: Post-0.0.17 Tokamax (`openxla/tokamax@eeb06e7`) adds scalar-gate
  # `per_channel_gate=False` (`gate` shape `[H, B, T, 1]`), bypassing the
  # per-channel backward `exp2(g_max - g_b)` re-centering. Revisit dropping
  # both the `-5` clamp and `[H, B, T, K]` broadcast on the next release.
  log_decay = jnp.maximum(_heads_first(g).astype(jnp.float32), min_log_decay)
  gate = jnp.broadcast_to(log_decay[..., None], q_h.shape)
  out, _ = _require_tokamax_kda()(
      q_h,
      k_h,
      v_h,
      gate,
      _heads_first(beta).astype(q.dtype),
      use_qk_l2norm=True,
      segment_ids=segment_ids,
      max_num_segments=max_num_segments,
      implementation="mosaic",
  )
  return jnp.moveaxis(out, 0, 2)


def _gated_delta_vjp(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    min_log_decay: float,
    segment_ids: jax.Array | None = None,
    max_num_segments: int | None = None,
):
  """Returns ``(out, vjp)``; ``vjp`` is a pytree of the backward's residuals."""
  return jax.vjp(
      functools.partial(
          _gated_delta,
          min_log_decay=min_log_decay,
          segment_ids=segment_ids,
          max_num_segments=max_num_segments,
      ),
      q,
      k,
      v,
      g,
      beta,
  )


def _input_spec(*tensors: torch.Tensor) -> str:
  """Encodes input shapes and dtypes as one static ``jax_op`` argument."""
  return ";".join(
      ",".join(str(d) for d in t.shape) + ":" + str(t.dtype).split(".")[-1]
      for t in tensors
  )


def _parse_input_spec(spec: str) -> list[jax.ShapeDtypeStruct]:
  """Inverse of `_input_spec`: the inputs' shapes and dtypes."""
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
  """Fills the VJP closure's structure with the saved residuals."""
  leaves = jax.tree_util.tree_leaves(vjp_struct)
  expected = [(tuple(l.shape), l.dtype) for l in leaves]
  actual = [(tuple(r.shape), r.dtype) for r in residuals]
  if expected != actual:
    raise ValueError(
        "Tokamax KDA residuals do not match the VJP's structure:"
        f" expected {expected}, got {actual}"
    )
  return jax.tree_util.tree_unflatten(
      jax.tree_util.tree_structure(vjp_struct), list(residuals)
  )


@pallas.jax_op("tt_qwen35::gated_delta_fwd")
def _gated_delta_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    min_log_decay: float,
) -> jax.Array:
  """Forward only (no residuals), for calls that need no gradient."""
  return _gated_delta(q, k, v, g, beta, min_log_decay)


@pallas.jax_op("tt_qwen35::gated_delta_fwd_res")
def _gated_delta_fwd_res(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    min_log_decay: float,
) -> list[jax.Array]:
  """Returns ``[out, *residuals]``."""
  out, vjp = _gated_delta_vjp(q, k, v, g, beta, min_log_decay)
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_qwen35::gated_delta_bwd_res")
def _gated_delta_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    min_log_decay: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs the backward kernels on ``_gated_delta_fwd_res``'s residuals."""
  structs = _parse_input_spec(input_spec)
  # The structure (and static backward jaxpr) of the forward's VJP closure,
  # traced abstractly from the same input shapes; its leaves are `residuals`.
  _, vjp_struct = jax.eval_shape(
      functools.partial(_gated_delta_vjp, min_log_decay=min_log_decay),
      *structs,
  )
  vjp = _rebuild_vjp(vjp_struct, residuals)
  return vjp(grad_out.astype(structs[0].dtype))


def _setup_context_res(ctx, inputs, output):
  *tensors, min_log_decay = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  ctx.input_spec = _input_spec(*tensors)
  ctx.min_log_decay = min_log_decay


def _backward_res(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 6
  grads = _gated_delta_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      ctx.min_log_decay,
  )
  return (*grads, None)


_gated_delta_fwd_res.register_autograd(
    _backward_res, setup_context=_setup_context_res
)


@pallas.jax_op("tt_qwen35::gated_delta_segments_fwd")
def _gated_delta_segments_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    segment_ids: jax.Array,
    min_log_decay: float,
    max_num_segments: int,
) -> jax.Array:
  """``_gated_delta_fwd``, restarting at every ``segment_ids`` document."""
  return _gated_delta(
      q,
      k,
      v,
      g,
      beta,
      min_log_decay,
      segment_ids=segment_ids,
      max_num_segments=max_num_segments,
  )


@pallas.jax_op("tt_qwen35::gated_delta_segments_fwd_res")
def _gated_delta_segments_fwd_res(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    segment_ids: jax.Array,
    min_log_decay: float,
    max_num_segments: int,
) -> list[jax.Array]:
  """``_gated_delta_fwd_res``, restarting at every ``segment_ids`` document."""
  out, vjp = _gated_delta_vjp(
      q,
      k,
      v,
      g,
      beta,
      min_log_decay,
      segment_ids=segment_ids,
      max_num_segments=max_num_segments,
  )
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_qwen35::gated_delta_segments_bwd_res")
def _gated_delta_segments_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    min_log_decay: float,
    max_num_segments: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs the backward on ``_gated_delta_segments_fwd_res``'s residuals."""
  structs = _parse_input_spec(input_spec)

  def vjp_of(q, k, v, g, beta, segment_ids):
    return _gated_delta_vjp(
        q,
        k,
        v,
        g,
        beta,
        min_log_decay,
        segment_ids=segment_ids,
        max_num_segments=max_num_segments,
    )

  _, vjp_struct = jax.eval_shape(vjp_of, *structs)
  vjp = _rebuild_vjp(vjp_struct, residuals)
  return vjp(grad_out.astype(structs[0].dtype))


def _setup_context_segments_res(ctx, inputs, output):
  *tensors, min_log_decay, max_num_segments = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  ctx.input_spec = _input_spec(*tensors)
  ctx.min_log_decay = min_log_decay
  ctx.max_num_segments = max_num_segments


def _backward_segments_res(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 8
  grads = _gated_delta_segments_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      ctx.min_log_decay,
      ctx.max_num_segments,
  )
  return (*grads, None, None, None)


_gated_delta_segments_fwd_res.register_autograd(
    _backward_segments_res, setup_context=_setup_context_segments_res
)


def tokamax_segment_ids(
    segment_ids_BS: torch.Tensor, max_num_segments: int
) -> torch.Tensor:
  """Converts ``segment_ids_from_positions`` ids to Tokamax's ``segment_ids``.

  Tokamax reserves 0 for padding (whose output it zeroes) and keeps only the
  first ``max_num_segments`` runs of ids per row apart, dropping the others:
  ``gated_delta.per_row_segment_ids`` starts every row at 1 and merges the
  documents beyond the budget into the last one instead.

  Args:
    segment_ids_BS: ``[B, S]`` document index of each token (see
      ``gated_delta.per_row_segment_ids``).
    max_num_segments: Documents per row that Tokamax keeps apart.

  Returns:
    ``[B, S]`` int32 ids in ``[1, max_num_segments]``.
  """
  return per_row_segment_ids(segment_ids_BS, max_num_segments)


def tokamax_gated_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    min_log_decay: float = DEFAULT_MIN_LOG_DECAY,
    segment_ids: torch.Tensor | None = None,
    max_num_segments: int | None = None,
) -> torch.Tensor:
  """Gated delta rule with Tokamax's Mosaic TPU KDA kernels.

  Args:
    q: ``(bs, seq_len, n_heads, key_head_dim)`` un-normalized queries.
    k: ``(bs, seq_len, n_heads, key_head_dim)`` un-normalized keys.
    v: ``(bs, seq_len, n_heads, value_head_dim)`` values.
    g: ``(bs, seq_len, n_heads)`` log-space decay (negative).
    beta: ``(bs, seq_len, n_heads)`` update gate in ``(0, 1)``.
    min_log_decay: ``g`` is clamped to at least this value (see
      ``DEFAULT_MIN_LOG_DECAY``).
    segment_ids: Optional ``(bs, seq_len)`` non-decreasing document ids (such as
      ``segment_ids_from_positions`` or ``tokamax_segment_ids``); normalized per
      row and capped at ``max_num_segments`` so the recurrence restarts at every
      document up to that budget.
    max_num_segments: Upper bound on the documents per row; required with
      ``segment_ids``.

  Returns:
    ``(bs, seq_len, n_heads, value_head_dim)`` output in ``q.dtype``. Applies
    Q/K L2 normalization and ``1 / sqrt(key_head_dim)`` query scaling, as
    ``gated_delta.chunked_gated_delta`` does. Without ``segment_ids``,
    ``seq_len`` must be a multiple of 64 (the kernel's chunk size).
  """
  _require_tokamax_kda()
  if not MIN_SUPPORTED_LOG_DECAY <= min_log_decay < 0:
    raise ValueError(
        f"min_log_decay must be in [{MIN_SUPPORTED_LOG_DECAY}, 0), got"
        f" {min_log_decay}: the kernels overflow below it."
    )
  # `jax_op` reads its operands by shape alone, so they must be dense.
  q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
  # Without a gradient to compute (no_grad, inference, validation), run the
  # forward kernels alone instead of materializing the backward's residuals.
  needs_grad = torch.is_grad_enabled() and any(
      x.requires_grad for x in (q, k, v, g, beta)
  )
  if segment_ids is None:
    if not needs_grad:
      return _gated_delta_fwd(q, k, v, g, beta, float(min_log_decay))
    return _gated_delta_fwd_res(q, k, v, g, beta, float(min_log_decay))[0]
  if max_num_segments is None or max_num_segments < 1:
    raise ValueError(
        "tokamax_gated_delta: segment_ids require max_num_segments >= 1,"
        f" got {max_num_segments}."
    )
  max_segments = min(int(max_num_segments), max(1, q.shape[1]))
  normalized_ids = tokamax_segment_ids(segment_ids, max_segments).contiguous()
  if not needs_grad:
    return _gated_delta_segments_fwd(
        q,
        k,
        v,
        g,
        beta,
        normalized_ids,
        float(min_log_decay),
        max_segments,
    )
  return _gated_delta_segments_fwd_res(
      q,
      k,
      v,
      g,
      beta,
      normalized_ids,
      float(min_log_decay),
      max_segments,
  )[0]


def _tokamax_gdn_jax(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    segment_ids: jax.Array | None = None,
    apply_conv: bool = True,
) -> jax.Array:
  """Fused conv1d + GDN via official ``tokamax.ops.gated_delta_net``."""
  out, _ = _require_tokamax_gdn()(
      qkv=qkv,
      gate=a,
      beta=b,
      conv_weight=conv_weight if apply_conv else None,
      a_log=a_log.astype(jnp.float32),
      delta_time_bias=dt_bias.astype(jnp.float32),
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=head_k_dim,
      head_v_dim=head_v_dim,
      use_qk_l2norm=True,
      use_gate_in_kernel=True,
      use_beta_sigmoid_in_kernel=True,
      chunk_size=chunk_size if chunk_size > 0 else None,
      segment_ids=segment_ids,
      implementation="mosaic",
  )
  return out


def _tokamax_gdn_vjp(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    segment_ids: jax.Array | None = None,
    apply_conv: bool = True,
):
  return jax.vjp(
      functools.partial(
          _tokamax_gdn_jax,
          num_k_heads=num_k_heads,
          num_v_heads=num_v_heads,
          head_k_dim=head_k_dim,
          head_v_dim=head_v_dim,
          chunk_size=chunk_size,
          apply_conv=apply_conv,
          segment_ids=segment_ids,
      ),
      qkv,
      a,
      b,
      conv_weight,
      a_log,
      dt_bias,
  )


@pallas.jax_op("tt_qwen35::tokamax_gdn_fwd")
def _tokamax_gdn_fwd(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> jax.Array:
  return _tokamax_gdn_jax(
      qkv,
      a,
      b,
      conv_weight,
      a_log,
      dt_bias,
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=head_k_dim,
      head_v_dim=head_v_dim,
      chunk_size=chunk_size,
      apply_conv=apply_conv,
  )


@pallas.jax_op("tt_qwen35::tokamax_gdn_fwd_res")
def _tokamax_gdn_fwd_res(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> list[jax.Array]:
  out, vjp = _tokamax_gdn_vjp(
      qkv,
      a,
      b,
      conv_weight,
      a_log,
      dt_bias,
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=head_k_dim,
      head_v_dim=head_v_dim,
      chunk_size=chunk_size,
      apply_conv=apply_conv,
  )
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_qwen35::tokamax_gdn_bwd_res")
def _tokamax_gdn_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  structs = _parse_input_spec(input_spec)

  def vjp_of(qkv, a, b, conv_weight, a_log, dt_bias):
    return _tokamax_gdn_vjp(
        qkv,
        a,
        b,
        conv_weight,
        a_log,
        dt_bias,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        chunk_size=chunk_size,
        apply_conv=apply_conv,
    )

  _, vjp_struct = jax.eval_shape(vjp_of, *structs)
  vjp = _rebuild_vjp(vjp_struct, residuals)
  return vjp(grad_out.astype(structs[0].dtype))


def _setup_context_gdn_res(ctx, inputs, output):
  qkv, a, b, conv_weight, a_log, dt_bias, *static_args = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  ctx.input_spec = _input_spec(qkv, a, b, conv_weight, a_log, dt_bias)
  ctx.static_args = tuple(static_args)


def _backward_gdn_res(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 12
  grads = _tokamax_gdn_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      *ctx.static_args,
  )
  return (*grads, *(None,) * 6)


_tokamax_gdn_fwd_res.register_autograd(
    _backward_gdn_res, setup_context=_setup_context_gdn_res
)


@pallas.jax_op("tt_qwen35::tokamax_gdn_segments_fwd")
def _tokamax_gdn_segments_fwd(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    segment_ids: jax.Array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> jax.Array:
  return _tokamax_gdn_jax(
      qkv,
      a,
      b,
      conv_weight,
      a_log,
      dt_bias,
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=head_k_dim,
      head_v_dim=head_v_dim,
      chunk_size=chunk_size,
      apply_conv=apply_conv,
      segment_ids=segment_ids,
  )


@pallas.jax_op("tt_qwen35::tokamax_gdn_segments_fwd_res")
def _tokamax_gdn_segments_fwd_res(
    qkv: jax.Array,
    a: jax.Array,
    b: jax.Array,
    conv_weight: jax.Array,
    a_log: jax.Array,
    dt_bias: jax.Array,
    segment_ids: jax.Array,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> list[jax.Array]:
  out, vjp = _tokamax_gdn_vjp(
      qkv,
      a,
      b,
      conv_weight,
      a_log,
      dt_bias,
      num_k_heads=num_k_heads,
      num_v_heads=num_v_heads,
      head_k_dim=head_k_dim,
      head_v_dim=head_v_dim,
      chunk_size=chunk_size,
      apply_conv=apply_conv,
      segment_ids=segment_ids,
  )
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_qwen35::tokamax_gdn_segments_bwd_res")
def _tokamax_gdn_segments_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int,
    apply_conv: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  structs = _parse_input_spec(input_spec)

  def vjp_of(qkv, a, b, conv_weight, a_log, dt_bias, segment_ids):
    return _tokamax_gdn_vjp(
        qkv,
        a,
        b,
        conv_weight,
        a_log,
        dt_bias,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        chunk_size=chunk_size,
        apply_conv=apply_conv,
        segment_ids=segment_ids,
    )

  _, vjp_struct = jax.eval_shape(vjp_of, *structs)
  vjp = _rebuild_vjp(vjp_struct, residuals)
  return vjp(grad_out.astype(structs[0].dtype))


def _setup_context_gdn_segments_res(ctx, inputs, output):
  qkv, a, b, conv_weight, a_log, dt_bias, seg_ids, *static_args = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  ctx.input_spec = _input_spec(
      qkv, a, b, conv_weight, a_log, dt_bias, seg_ids
  )
  ctx.static_args = tuple(static_args)


def _backward_gdn_segments_res(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 13
  grads = _tokamax_gdn_segments_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      *ctx.static_args,
  )
  return (*grads, *(None,) * 7)


_tokamax_gdn_segments_fwd_res.register_autograd(
    _backward_gdn_segments_res, setup_context=_setup_context_gdn_segments_res
)


def tokamax_conv_gated_delta(
    query_BSC: torch.Tensor,
    key_BSC: torch.Tensor,
    value_BSC: torch.Tensor,
    a_BSH: torch.Tensor,
    b_BSH: torch.Tensor,
    conv_q_weight_C1W: torch.Tensor,
    conv_k_weight_C1W: torch.Tensor,
    conv_v_weight_C1W: torch.Tensor,
    A_log_H: torch.Tensor,
    dt_bias_H: torch.Tensor,
    segment_ids_BS: torch.Tensor | None = None,
    *,
    key_head_dim: int,
    value_head_dim: int,
    chunk_size: int | None = None,
    pallas_conv: bool = True,
    allow_tiled: bool = True,
    allow_segmented: bool = True,
) -> torch.Tensor:
  """Causal conv1d + GatedDeltaNet via ``tokamax.ops.gated_delta_net``.

  With ``pallas_conv=True`` (the default, as for
  ``TokamaxGatedDeltaKernel.Config.fused_gdn_pallas_conv``), the causal conv1d
  + SiLU runs first with torchtitan's Pallas ``causal_conv1d`` kernels
  (``gated_delta.causal_conv_silu``, which handles packed documents), and
  ``tokamax.ops.gated_delta_net`` gets the convolved ``qkv`` without
  ``conv_weight``. Tokamax evaluates its own conv1d
  as XLA element-wise passes over the whole ``[B, T, C_QKV]`` tensor (forward,
  and a backward that also reduces the weight gradient), which costs more than
  the Pallas kernels and keeps a convolved copy of ``qkv`` among its residuals.
  With ``pallas_conv=False``, Tokamax applies the conv1d + SiLU itself.
  ``allow_tiled`` / ``allow_segmented`` select the Pallas conv kernel variants
  as in ``causal_conv_silu`` (``TpuInnerGatedDeltaNet`` passes them from its
  ``causal_conv1d`` config).
  """
  _require_tokamax_gdn()
  num_k_heads = query_BSC.shape[-1] // key_head_dim
  num_v_heads = value_BSC.shape[-1] // value_head_dim
  if pallas_conv:
    query_BSC, key_BSC, value_BSC = (
        causal_conv_silu(
            x_BSC,
            weight_C1W,
            segment_ids_BS,
            allow_tiled=allow_tiled,
            allow_segmented=allow_segmented,
        )
        for x_BSC, weight_C1W in (
            (query_BSC, conv_q_weight_C1W),
            (key_BSC, conv_k_weight_C1W),
            (value_BSC, conv_v_weight_C1W),
        )
    )
  qkv_BSC = torch.cat([query_BSC, key_BSC, value_BSC], dim=-1).contiguous()
  # PyTorch conv1d weights are [C, 1, W] (oldest tap at 0, current at W-1),
  # matching tokamax.ops.gated_delta_net's [W, C_QKV] layout.
  conv_weight_WC = (
      torch.cat(
          [conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W], dim=0
      )
      .squeeze(1)
      .transpose(0, 1)
      .contiguous()
  )
  if pallas_conv:
    # Unused by Tokamax (apply_conv=False) and differentiated above.
    conv_weight_WC = conv_weight_WC.detach()
  a_BSH = a_BSH.contiguous()
  b_BSH = b_BSH.contiguous()
  a_log_H = A_log_H.contiguous()
  dt_bias_H = dt_bias_H.contiguous()
  chunk_arg = 0 if chunk_size is None else int(chunk_size)
  static_args = (
      num_k_heads,
      num_v_heads,
      key_head_dim,
      value_head_dim,
      chunk_arg,
      not pallas_conv,
  )
  needs_grad = torch.is_grad_enabled() and any(
      x.requires_grad
      for x in (qkv_BSC, a_BSH, b_BSH, conv_weight_WC, a_log_H, dt_bias_H)
  )
  if segment_ids_BS is None:
    if not needs_grad:
      return _tokamax_gdn_fwd(
          qkv_BSC,
          a_BSH,
          b_BSH,
          conv_weight_WC,
          a_log_H,
          dt_bias_H,
          *static_args,
      )
    return _tokamax_gdn_fwd_res(
        qkv_BSC,
        a_BSH,
        b_BSH,
        conv_weight_WC,
        a_log_H,
        dt_bias_H,
        *static_args,
    )[0]
  # 1-based per-row document ids with no artificial segment cap.
  seg_ids = per_row_segment_ids(
      segment_ids_BS, max(1, segment_ids_BS.shape[1])
  ).contiguous()
  if not needs_grad:
    return _tokamax_gdn_segments_fwd(
        qkv_BSC,
        a_BSH,
        b_BSH,
        conv_weight_WC,
        a_log_H,
        dt_bias_H,
        seg_ids,
        *static_args,
    )
  return _tokamax_gdn_segments_fwd_res(
      qkv_BSC,
      a_BSH,
      b_BSH,
      conv_weight_WC,
      a_log_H,
      dt_bias_H,
      seg_ids,
      *static_args,
  )[0]


_FALLBACK_REASONS_LOGGED: set[str] = set()
_FUSED_GDN_FALLBACK_REASONS_LOGGED: set[str] = set()


def _log_fused_gdn_fallback_once(reason: str) -> None:
  if reason not in _FUSED_GDN_FALLBACK_REASONS_LOGGED:
    _FUSED_GDN_FALLBACK_REASONS_LOGGED.add(reason)
    logger.warning(
        "TokamaxGatedDeltaKernel(use_fused_gdn=True): cannot run"
        " tokamax.ops.gated_delta_net (%s); falling back to the unfused"
        " causal conv1d + recurrence path (Mosaic KDA with the min_log_decay"
        " clamp and max_num_segments cap, or XLA off TPU v6+).",
        reason,
    )


def _log_fallback_once(reason: str) -> None:
  if reason not in _FALLBACK_REASONS_LOGGED:
    _FALLBACK_REASONS_LOGGED.add(reason)
    logger.warning(
        "TokamaxGatedDeltaKernel: running the XLA chunked_gated_delta (%s).",
        reason,
    )


class TokamaxGatedDeltaKernel(TpuGatedDeltaKernel):
  """``TpuGatedDeltaKernel`` with Tokamax's Mosaic KDA kernels on TPU.

  The kernels keep each 64-token chunk in VMEM, so ``chunk_size`` does not
  apply. With packed documents (``segment_ids_BS``), the convolution and the
  recurrence restart at each of the first ``max_num_segments`` documents of
  every row (see ``document_ids``). Log decays are clamped to at least
  ``min_log_decay`` (see the module docstring). Inputs the Mosaic kernels do
  not take (not on TPU >= v6, empty dimensions, mixed or non-bf16/fp32 dtypes,
  K/V head dims above 256 or not multiples of 128, or rows without document ids
  that are not a multiple of 64 tokens) run the parent's XLA recurrence with
  the same ``min_log_decay`` clamp and ``document_ids`` segment budget so CPU,
  TPU < v6, and TPU v6+ evaluate the same function (use
  ``TpuGatedDeltaKernel`` directly for unclamped, uncapped XLA).

  With ``use_fused_gdn=True``, supported inputs instead run
  ``tokamax.ops.gated_delta_net`` (the recurrence, plus the conv1d unless
  ``fused_gdn_pallas_conv`` runs it with the Pallas ``causal_conv1d`` kernels)
  unclamped, with uncapped document resets and ``gdn_chunk_size`` chunks
  (``min_log_decay`` and ``max_num_segments`` are ignored); unsupported inputs
  fall back to the clamped, capped path above.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(TpuGatedDeltaKernel.Config):
    # Per-token log decays below this are clamped to it, in
    # [MIN_SUPPORTED_LOG_DECAY, 0) (see `MIN_SUPPORTED_LOG_DECAY`). Ignored by
    # the fused path.
    min_log_decay: float = DEFAULT_MIN_LOG_DECAY
    # Packed documents per row kept apart (Tokamax's `max_num_segments`);
    # later documents of a row share one sequence in the convolution and the
    # recurrence. Tokamax lays every document out from a 64-token chunk
    # boundary, so the kernels always run `seq_len + 63 * max_num_segments`
    # tokens per row. None: one document per `TOKENS_PER_SEGMENT` tokens of the
    # row, at least `MIN_NUM_SEGMENTS` (12% more kernel tokens at >= 2K; 16 per
    # 8K row covers every row of `c4_test` with the test tokenizer, at most 13
    # documents). Rows of many short documents (e.g. RL) need more. Ignored by
    # the fused path, which keeps every document apart.
    max_num_segments: int | None = None
    # Use Tokamax's natural-layout `tokamax.ops.gated_delta_net` with scalar
    # gate activation (no `-5` decay clamp) and native grouped Q/K heads; the
    # causal conv1d + SiLU runs per `fused_gdn_pallas_conv`.
    use_fused_gdn: bool = False
    # Chunk size for `use_fused_gdn=True` (power of 2 in [16, 512]; None: 64,
    # Tokamax's heuristic default, pinned so the support checks match).
    gdn_chunk_size: int | None = None
    # With `use_fused_gdn=True`, run the causal conv1d + SiLU with torchtitan's
    # Pallas `causal_conv1d` kernels instead of Tokamax's XLA conv1d (see
    # `tokamax_conv_gated_delta`).
    fused_gdn_pallas_conv: bool = True

  def __init__(self, config: Config):
    super().__init__(config)
    if not MIN_SUPPORTED_LOG_DECAY <= config.min_log_decay < 0:
      raise ValueError(
          f"min_log_decay must be in [{MIN_SUPPORTED_LOG_DECAY}, 0), got"
          f" {config.min_log_decay}: the kernels overflow below it."
      )
    if config.max_num_segments is not None and config.max_num_segments < 1:
      raise ValueError(
          f"max_num_segments must be positive, got {config.max_num_segments}"
      )
    if (
        config.gdn_chunk_size is not None
        and config.gdn_chunk_size not in _GDN_VALID_CHUNK_SIZES
    ):
      raise ValueError(
          f"gdn_chunk_size must be one of {_GDN_VALID_CHUNK_SIZES}, got"
          f" {config.gdn_chunk_size}"
      )
    # Fail at model construction, before initialization or checkpoint
    # loading, rather than at the first traced forward: on a TPU that runs the
    # Mosaic kernels, a missing op is a broken install, not a fallback.
    if supports_current_tpu():
      if config.use_fused_gdn and not has_tokamax_gdn():
        raise ImportError(_GDN_REQUIREMENT) from _import_gdn()[1]
      if not config.use_fused_gdn and not has_tokamax_kda():
        raise ImportError(_KDA_REQUIREMENT) from _import_kda()[1]
    self.min_log_decay = config.min_log_decay
    self.max_num_segments = config.max_num_segments
    self.use_fused_gdn = config.use_fused_gdn
    self.gdn_chunk_size = config.gdn_chunk_size
    self.fused_gdn_pallas_conv = config.fused_gdn_pallas_conv

  def _num_segments(self, seq_len: int) -> int:
    upper = max(1, seq_len)
    if self.max_num_segments is not None:
      return min(self.max_num_segments, upper)
    return min(max(MIN_NUM_SEGMENTS, seq_len // TOKENS_PER_SEGMENT), upper)

  def document_ids(self, segment_ids_BS: torch.Tensor) -> torch.Tensor:
    """Tokamax's per-row ids: documents beyond the budget share the last."""
    return tokamax_segment_ids(
        segment_ids_BS, self._num_segments(segment_ids_BS.shape[1])
    )

  def _unsupported(
      self,
      q_BSHK: torch.Tensor,
      k_BSHK: torch.Tensor,
      v_BSHV: torch.Tensor,
      segment_ids_BS: torch.Tensor | None,
  ) -> str | None:
    """Why the Mosaic kernels cannot run these inputs, or None."""
    if q_BSHK.device.type != "tpu":
      return f"device {q_BSHK.device.type}"
    gen = pallas_vmem.tpu_generation()
    if gen is not None and gen < _MIN_TPU_GENERATION:
      return f"TPU v{gen} (needs >= v{_MIN_TPU_GENERATION})"
    if 0 in q_BSHK.shape or 0 in v_BSHV.shape:
      return f"empty shape {tuple(q_BSHK.shape)}"
    if (
        q_BSHK.dtype not in _KERNEL_DTYPES
        or k_BSHK.dtype != q_BSHK.dtype
        or v_BSHV.dtype != q_BSHK.dtype
    ):
      return f"dtypes {(q_BSHK.dtype, k_BSHK.dtype, v_BSHV.dtype)}"
    d_k, d_v = q_BSHK.shape[-1], v_BSHV.shape[-1]
    if (
        d_k > _MAX_KERNEL_HEAD_DIM
        or d_v > _MAX_KERNEL_HEAD_DIM
        or d_k % 128 != 0
        or d_v % 128 != 0
    ):
      return f"head dims ({d_k}, {d_v})"
    if segment_ids_BS is None and q_BSHK.shape[1] % _KERNEL_CHUNK:
      return f"{q_BSHK.shape[1]}-token rows"
    return None

  def _unsupported_fused_gdn(
      self,
      query_BSC: torch.Tensor,
      key_BSC: torch.Tensor,
      value_BSC: torch.Tensor,
      a_BSH: torch.Tensor,
      b_BSH: torch.Tensor,
      A_log_H: torch.Tensor,
      dt_bias_H: torch.Tensor,
      conv_kernel_size: int,
      key_head_dim: int,
      value_head_dim: int,
      segment_ids_BS: torch.Tensor | None,
  ) -> str | None:
    """Why fused ``tokamax.ops.gated_delta_net`` cannot run these inputs."""
    if query_BSC.device.type != "tpu":
      return f"device {query_BSC.device.type}"
    gen = pallas_vmem.tpu_generation()
    if gen is not None and gen < _MIN_TPU_GENERATION:
      return f"TPU v{gen} (needs >= v{_MIN_TPU_GENERATION})"
    if 0 in query_BSC.shape or 0 in value_BSC.shape:
      return f"empty shape {tuple(query_BSC.shape)}"
    if (
        query_BSC.dtype not in _KERNEL_DTYPES
        or key_BSC.dtype != query_BSC.dtype
        or value_BSC.dtype != query_BSC.dtype
    ):
      return f"dtypes {(query_BSC.dtype, key_BSC.dtype, value_BSC.dtype)}"
    if (
        key_head_dim <= 0
        or value_head_dim <= 0
        or key_head_dim > _MAX_KERNEL_HEAD_DIM
        or value_head_dim > _MAX_KERNEL_HEAD_DIM
        or key_head_dim % 128 != 0
        or value_head_dim % 128 != 0
    ):
      return f"head dims ({key_head_dim}, {value_head_dim})"
    if (
        query_BSC.shape != key_BSC.shape
        or query_BSC.shape[:2] != value_BSC.shape[:2]
    ):
      shapes = (
          tuple(query_BSC.shape),
          tuple(key_BSC.shape),
          tuple(value_BSC.shape),
      )
      return f"mismatched shapes {shapes}"
    if (
        query_BSC.shape[-1] % key_head_dim != 0
        or value_BSC.shape[-1] % value_head_dim != 0
    ):
      return (
          f"channel dims {(query_BSC.shape[-1], value_BSC.shape[-1])} not"
          f" divisible by head dims {(key_head_dim, value_head_dim)}"
      )
    num_k_heads = query_BSC.shape[-1] // key_head_dim
    num_v_heads = value_BSC.shape[-1] // value_head_dim
    if num_k_heads <= 0 or num_v_heads % num_k_heads != 0:
      return f"head counts ({num_k_heads}, {num_v_heads})"
    gate_shape = (*query_BSC.shape[:2], num_v_heads)
    if a_BSH.shape != gate_shape or b_BSH.shape != gate_shape:
      return (
          f"gate/beta shapes {(tuple(a_BSH.shape), tuple(b_BSH.shape))},"
          f" expected {gate_shape}"
      )
    if A_log_H.shape != (num_v_heads,) or dt_bias_H.shape != (num_v_heads,):
      return (
          f"A_log/dt_bias shapes {tuple(A_log_H.shape)}/"
          f"{tuple(dt_bias_H.shape)}, expected ({num_v_heads},)"
      )
    if segment_ids_BS is not None and (
        segment_ids_BS.shape != query_BSC.shape[:2]
    ):
      return (
          f"segment_ids shape {tuple(segment_ids_BS.shape)}, expected"
          f" {tuple(query_BSC.shape[:2])}"
      )
    if conv_kernel_size < 1 or conv_kernel_size > _MAX_CONV_KERNEL_SIZE:
      return (
          f"conv kernel size {conv_kernel_size} not in"
          f" [1, {_MAX_CONV_KERNEL_SIZE}]"
      )
    chunk = self.gdn_chunk_size or _KERNEL_CHUNK
    if query_BSC.shape[1] % chunk:
      return f"{query_BSC.shape[1]}-token rows (not multiple of {chunk})"
    if segment_ids_BS is not None and chunk > 128:
      return f"packed segment_ids require chunk_size <= 128, got {chunk}"
    return None

  def conv_and_recurrence(
      self,
      query_BSC: torch.Tensor,
      key_BSC: torch.Tensor,
      value_BSC: torch.Tensor,
      a_BSH: torch.Tensor,
      b_BSH: torch.Tensor,
      conv_q_weight_C1W: torch.Tensor,
      conv_k_weight_C1W: torch.Tensor,
      conv_v_weight_C1W: torch.Tensor,
      A_log_H: torch.Tensor,
      dt_bias_H: torch.Tensor,
      segment_ids_BS: torch.Tensor | None = None,
      *,
      key_head_dim: int,
      value_head_dim: int,
      allow_tiled: bool = True,
      allow_segmented: bool = True,
  ) -> torch.Tensor | None:
    """Fused conv1d + GDN via ``tokamax.ops.gated_delta_net``, or None.

    ``allow_tiled`` / ``allow_segmented`` select the Pallas conv kernel
    variants when ``fused_gdn_pallas_conv`` (see ``causal_conv_silu``).
    """
    if not self.use_fused_gdn:  # Guards direct callers.
      return None
    width = conv_q_weight_C1W.shape[-1]
    for name, weight, channels in (
        ("q", conv_q_weight_C1W, query_BSC.shape[-1]),
        ("k", conv_k_weight_C1W, key_BSC.shape[-1]),
        ("v", conv_v_weight_C1W, value_BSC.shape[-1]),
    ):
      if tuple(weight.shape) != (channels, 1, width):
        _log_fused_gdn_fallback_once(
            f"conv_{name} weight shape {tuple(weight.shape)}, expected"
            f" ({channels}, 1, {width})"
        )
        return None
    reason = self._unsupported_fused_gdn(
        query_BSC,
        key_BSC,
        value_BSC,
        a_BSH,
        b_BSH,
        A_log_H,
        dt_bias_H,
        conv_q_weight_C1W.shape[-1],
        key_head_dim,
        value_head_dim,
        segment_ids_BS,
    )
    if reason is not None:
      _log_fused_gdn_fallback_once(reason)
      return None
    return tokamax_conv_gated_delta(
        query_BSC,
        key_BSC,
        value_BSC,
        a_BSH,
        b_BSH,
        conv_q_weight_C1W,
        conv_k_weight_C1W,
        conv_v_weight_C1W,
        A_log_H,
        dt_bias_H,
        segment_ids_BS,
        key_head_dim=key_head_dim,
        value_head_dim=value_head_dim,
        chunk_size=self.gdn_chunk_size or _KERNEL_CHUNK,
        pallas_conv=self.fused_gdn_pallas_conv,
        allow_tiled=allow_tiled,
        allow_segmented=allow_segmented,
    )

  def recurrence(
      self,
      q_BSHK: torch.Tensor,
      k_BSHK: torch.Tensor,
      v_BSHV: torch.Tensor,
      g_BSH: torch.Tensor,
      beta_BSH: torch.Tensor,
      segment_ids_BS: torch.Tensor | None = None,
  ) -> torch.Tensor:
    reason = self._unsupported(q_BSHK, k_BSHK, v_BSHV, segment_ids_BS)
    if reason is not None:
      _log_fallback_once(reason)
      if 0 in q_BSHK.shape or 0 in v_BSHV.shape:
        zero_touch = 0.0 * (
            q_BSHK.float().sum()
            + k_BSHK.float().sum()
            + g_BSH.float().sum()
            + beta_BSH.float().sum()
        )
        return v_BSHV.to(q_BSHK.dtype) * 0.0 + zero_touch.to(q_BSHK.dtype)
      return super().recurrence(
          q_BSHK,
          k_BSHK,
          v_BSHV,
          g_BSH.clamp(min=self.min_log_decay),
          beta_BSH,
          segment_ids_BS,
      )
    if segment_ids_BS is None:
      return tokamax_gated_delta(
          q_BSHK,
          k_BSHK,
          v_BSHV,
          g_BSH,
          beta_BSH,
          min_log_decay=self.min_log_decay,
      )
    max_num_segments = self._num_segments(q_BSHK.shape[1])
    return tokamax_gated_delta(
        q_BSHK,
        k_BSHK,
        v_BSHV,
        g_BSH,
        beta_BSH,
        min_log_decay=self.min_log_decay,
        segment_ids=segment_ids_BS,
        max_num_segments=max_num_segments,
    )


@override(
    target=TpuGatedDeltaKernel.Config,
    exact=True,
    description="Run the Qwen3.5 GatedDeltaNet with Tokamax's TPU kernels.",
)
def tokamax_gated_delta_kernel(
    cfg: TpuGatedDeltaKernel.Config,
    *,
    min_log_decay: float = DEFAULT_MIN_LOG_DECAY,
    max_num_segments: int | None = None,
    use_fused_gdn: bool = False,
    gdn_chunk_size: int | None = None,
) -> TokamaxGatedDeltaKernel.Config:
  """``TokamaxGatedDeltaKernel.Config`` with the override's arguments.

  For example ``(TOKAMAX_GATED_DELTA_OVERRIDE, {"max_num_segments": 32})`` in
  ``override.imports`` keeps up to 32 packed documents per row apart, or
  ``{"use_fused_gdn": True}`` selects Tokamax's natural-layout
  ``gated_delta_net`` op with fused causal conv1d.

  Args:
    cfg: The ``TpuGatedDeltaKernel.Config`` to replace.
    min_log_decay: See ``TokamaxGatedDeltaKernel.Config``.
    max_num_segments: See ``TokamaxGatedDeltaKernel.Config``.
    use_fused_gdn: See ``TokamaxGatedDeltaKernel.Config``.
    gdn_chunk_size: See ``TokamaxGatedDeltaKernel.Config``.

  Returns:
    The Tokamax kernel's config.
  """
  return derive(
      cfg,
      TokamaxGatedDeltaKernel.Config,
      min_log_decay=min_log_decay,
      max_num_segments=max_num_segments,
      use_fused_gdn=use_fused_gdn,
      gdn_chunk_size=gdn_chunk_size,
  )


@override(
    target=TpuGatedDeltaKernel.Config,
    exact=True,
    description="Use official tokamax.ops.gated_delta_net (chunk_size=64).",
)
def tokamax_fused_gdn_kernel(
    cfg: TpuGatedDeltaKernel.Config,
) -> TokamaxGatedDeltaKernel.Config:
  """Selects ``tokamax.ops.gated_delta_net`` with ``chunk_size=64``."""
  return derive(
      cfg,
      TokamaxGatedDeltaKernel.Config,
      use_fused_gdn=True,
      gdn_chunk_size=64,
  )


@override(
    target=TpuGatedDeltaKernel.Config,
    exact=True,
    description="Use official tokamax.ops.gated_delta_net (chunk_size=128).",
)
def tokamax_fused_gdn_kernel_128(
    cfg: TpuGatedDeltaKernel.Config,
) -> TokamaxGatedDeltaKernel.Config:
  """Selects ``tokamax.ops.gated_delta_net`` with ``chunk_size=128``."""
  return derive(
      cfg,
      TokamaxGatedDeltaKernel.Config,
      use_fused_gdn=True,
      gdn_chunk_size=128,
  )
