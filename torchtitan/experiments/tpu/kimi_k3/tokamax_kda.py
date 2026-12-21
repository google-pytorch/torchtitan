"""Kimi K3's Kimi Delta Attention (KDA) on TPU with Tokamax's Mosaic kernels.

The ``tokamax_kda_attention`` override swaps every ``KDA`` layer for ``TpuKDA``.
``TpuKDA`` / ``TpuInnerKDA`` copy upstream's forwards because upstream passes
documents as ``cu_seqlens``, whose shape is dynamic; here documents become
static ``[B, S]`` segment ids derived from ``positions``.
TODO: drop the copied forwards once upstream passes static segment ids.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import functools

import jax
import jax.numpy as jnp
import torch
from torch_tpu._internal import pallas
from torchtitan.config.override import derive, override

# Before `torchtitan.models.kimi_k3`, which imports the CUDA-only `attn_gym`.
from torchtitan.experiments.tpu import attn_gym_stub  # pylint: disable=unused-import
from torchtitan.experiments.tpu.components import unflatten_shim
from torchtitan.experiments.tpu.qwen3_5.gated_delta import causal_conv_silu, per_row_segment_ids
from torchtitan.experiments.tpu.qwen3_5.tokamax_gated_delta import (
    MIN_NUM_SEGMENTS,
    MIN_TOKAMAX_VERSION,
    TOKENS_PER_SEGMENT,
    has_tokamax_kda,
    supports_current_tpu,
    tokamax_kda_import_error,
)
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.kimi_k3.kda import InnerKDA, KDA, KDAKernel

# Shape suffixes:
# T = packed tokens, B = rows, S = tokens per row, D = model dimension,
# C = projection channels, H = heads, K = query/key head dimension,
# V = value head dimension, W = convolution kernel width.


def _kda(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    segment_ids: jax.Array,
    max_num_segments: int,
) -> jax.Array:
  """Mosaic KDA on ``[B, S, H, *]``; ``max_num_segments == 0``: no documents."""
  # pylint: disable-next=g-import-not-at-top
  from tokamax import ops as tokamax_ops

  # [B, S, H, ...] -> [H, B, S, ...], Tokamax KDA's layout.
  q, k, v, g, beta = (jnp.moveaxis(x, 2, 0) for x in (q, k, v, g, beta))
  out, _ = tokamax_ops.kimi_delta_attention(
      q,
      k,
      v,
      g,
      beta,
      use_qk_l2norm=True,
      segment_ids=segment_ids if max_num_segments else None,
      max_num_segments=max_num_segments or None,
      implementation="mosaic",
  )
  return jnp.moveaxis(out, 0, 2)


@pallas.jax_op("tt_kimi_k3::kda_fwd_res")
def _kda_fwd_res(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    g: jax.Array,
    beta: jax.Array,
    segment_ids: jax.Array,
    max_num_segments: int,
) -> list[jax.Array]:
  """Returns ``[out, *residuals]`` (the leaves of the ``jax.vjp`` closure)."""
  out, vjp = jax.vjp(
      functools.partial(
          _kda, segment_ids=segment_ids, max_num_segments=max_num_segments
      ),
      q,
      k,
      v,
      g,
      beta,
  )
  return [out, *jax.tree_util.tree_leaves(vjp)]


@pallas.jax_op("tt_kimi_k3::kda_bwd_res")
def _kda_bwd_res(
    residuals: Sequence[jax.Array],
    grad_out: jax.Array,
    input_spec: str,
    max_num_segments: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Runs the backward kernels on ``_kda_fwd_res``'s residuals."""
  structs = [
      jax.ShapeDtypeStruct(
          tuple(int(d) for d in shape.split(",") if d), jnp.dtype(dtype)
      )
      for shape, dtype in (item.split(":") for item in input_spec.split(";"))
  ]
  # The VJP closure's structure, traced abstractly from the same input shapes.
  _, vjp_struct = jax.eval_shape(
      lambda q, k, v, g, beta, segment_ids: jax.vjp(
          functools.partial(
              _kda, segment_ids=segment_ids, max_num_segments=max_num_segments
          ),
          q,
          k,
          v,
          g,
          beta,
      ),
      *structs,
  )
  leaves = jax.tree_util.tree_leaves(vjp_struct)
  expected = [(tuple(l.shape), l.dtype) for l in leaves]
  actual = [(tuple(r.shape), r.dtype) for r in residuals]
  if expected != actual:
    raise ValueError(
        "Tokamax KDA residuals do not match the VJP's structure:"
        f" expected {expected}, got {actual}"
    )
  vjp = jax.tree_util.tree_unflatten(
      jax.tree_util.tree_structure(vjp_struct), list(residuals)
  )
  return vjp(grad_out.astype(structs[0].dtype))


def _setup_context(ctx, inputs, output):
  *tensors, max_num_segments = inputs
  residuals = output[1:]
  ctx.mark_non_differentiable(*residuals)
  ctx.set_materialize_grads(False)
  ctx.save_for_backward(*residuals)
  # Input shapes and dtypes as one static `jax_op` argument.
  ctx.input_spec = ";".join(
      ",".join(str(d) for d in t.shape) + ":" + str(t.dtype).split(".")[-1]
      for t in tensors
  )
  ctx.max_num_segments = max_num_segments


def _backward(ctx, grad_outputs):
  grad_out = grad_outputs[0]
  if grad_out is None:
    return (None,) * 7
  grads = _kda_bwd_res(
      list(ctx.saved_tensors),
      grad_out.contiguous(),
      ctx.input_spec,
      ctx.max_num_segments,
  )
  return (*grads, None, None)


_kda_fwd_res.register_autograd(_backward, setup_context=_setup_context)


class TokamaxKDAKernel(KDAKernel):
  """``KDAKernel`` on TPU: K3's gate in PyTorch, then Tokamax's Mosaic KDA."""

  @dataclass(kw_only=True, slots=True)
  class Config(KDAKernel.Config):
    # Packed documents per row kept apart (Tokamax's `max_num_segments`; see
    # `num_segments`). The kernels start every document at a 64-token chunk
    # boundary, so each row costs `seq_len + 63 * max_num_segments` kernel
    # tokens. None: one document per `TOKENS_PER_SEGMENT` tokens of the row,
    # at least `MIN_NUM_SEGMENTS` (8 per 4K row: +12% kernel tokens).
    max_num_segments: int | None = None

    def __post_init__(self):
      KDAKernel.Config.__post_init__(self)
      if self.max_num_segments is not None and self.max_num_segments < 1:
        raise ValueError(
            f"max_num_segments must be positive, got {self.max_num_segments}"
        )

  def __init__(self, config: Config):
    super().__init__(config)
    # Fail at model construction rather than at the first traced forward.
    if supports_current_tpu() and not has_tokamax_kda():
      raise ImportError(
          f"TokamaxKDAKernel needs tokamax>={MIN_TOKAMAX_VERSION} (the Kimi"
          " Delta Attention op with the Mosaic TPU backend): pip install -r"
          " torchtitan/experiments/tpu/requirements.txt"
          f" ({tokamax_kda_import_error()})"
      )
    self.max_num_segments = config.max_num_segments

  # NOTE: both functions below (num_segments, document_ids) are copied from
  # Qwen3.5's Tokamax GDN (qwen3_5/tokamax_gated_delta.py). Documents past
  # `num_segments(seq_len)` in a row are merged into the last one.
  def num_segments(self, seq_len: int) -> int:
    """Documents per ``seq_len``-token row kept apart."""
    if self.max_num_segments is not None:
      return min(self.max_num_segments, max(1, seq_len))
    return min(
        max(MIN_NUM_SEGMENTS, seq_len // TOKENS_PER_SEGMENT), max(1, seq_len)
    )

  def document_ids(self, segment_ids_BS: torch.Tensor) -> torch.Tensor:
    """Per-row ids for the conv and the kernel; extra documents share the last."""
    return per_row_segment_ids(
        segment_ids_BS, self.num_segments(segment_ids_BS.shape[1])
    )

  def forward(  # pyrefly: ignore [bad-override]
      self,
      q_BSHK: torch.Tensor,
      k_BSHK: torch.Tensor,
      v_BSHV: torch.Tensor,
      raw_gate_BSHK: torch.Tensor,
      raw_beta_BSH: torch.Tensor,
      A_log_H: torch.Tensor,
      dt_bias_HK: torch.Tensor,
      *,
      segment_ids_BS: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """K3's KDA on ``[B, S]`` rows; ``segment_ids_BS`` from ``document_ids``.

    As ``attn_gym``'s ``chunk_kda(l2norm(q), l2norm(k), ...)``: the kernels
    L2-normalize Q/K in-kernel and scale queries by ``K ** -0.5``. Without
    ``segment_ids_BS``, ``S`` must be a multiple of 64.
    """
    if q_BSHK.device.type != "tpu":
      raise ValueError(
          f"TokamaxKDAKernel runs on TPU only, got device {q_BSHK.device.type}."
      )
    # `attn_gym.linear.kda.bound_gate`:
    # lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias)), in fp32. With
    # lower_bound in [-5, 0), every log decay is in [-5, 0], inside the Mosaic
    # backward's range (it overflows below about -5.9), so no clamp.
    gate_BSHK = self.lower_bound * torch.sigmoid(
        A_log_H.float().exp().unsqueeze(-1)
        * (raw_gate_BSHK.float() + dt_bias_HK.float())
    )
    if segment_ids_BS is None:
      max_num_segments = 0
      # `jax_op` takes tensors only; the kernels ignore this one.
      segment_ids_BS = q_BSHK.new_zeros((1,), dtype=torch.int32)
    else:
      max_num_segments = self.num_segments(q_BSHK.shape[1])
    # `jax_op` reads its operands by shape alone, so they must be dense.
    inputs = [
        x.contiguous()
        for x in (
            q_BSHK,
            k_BSHK,
            v_BSHV,
            gate_BSHK,
            raw_beta_BSH.float().sigmoid(),
            segment_ids_BS,
        )
    ]
    return _kda_fwd_res(*inputs, max_num_segments)[0]


class TpuInnerKDA(InnerKDA):
  """``InnerKDA`` on ``[B, S]`` rows; conv and recurrence restart per doc."""

  @dataclass(kw_only=True, slots=True)
  class Config(InnerKDA.Config):
    pass

  def forward(  # pyrefly: ignore [bad-override]
      self,
      query_TC: torch.Tensor,
      key_TC: torch.Tensor,
      value_TC: torch.Tensor,
      raw_gate_THK: torch.Tensor,
      raw_beta_TH: torch.Tensor,
      conv_q_weight_C1W: torch.Tensor,
      conv_k_weight_C1W: torch.Tensor,
      conv_v_weight_C1W: torch.Tensor,
      A_log_H: torch.Tensor,
      dt_bias_HK: torch.Tensor,
      *,
      positions: torch.Tensor | None,
  ) -> torch.Tensor:
    num_tokens = query_TC.shape[0]
    # TT-UNFLATTEN-SHIM: unflatten [T, ...] to [B, S, ...] for conv + kernel.
    rows = [
        unflatten_shim.unflatten_tensor(x, expected_flat_ndim=x.ndim)
        for x in (query_TC, key_TC, value_TC, raw_gate_THK, raw_beta_TH)
    ]
    if rows[0].ndim == query_TC.ndim:
      # Without set_unflatten_seq_len, the [T] token stream is one row.
      rows = [x.unsqueeze(0) for x in rows]
    query_BSC, key_BSC, value_BSC, raw_gate_BSHK, raw_beta_BSH = rows
    segment_ids_BS = None
    if positions is not None:
      if positions.numel() != num_tokens:
        raise ValueError(
            "TpuInnerKDA needs one position per token, got positions of shape"
            f" {tuple(positions.shape)} for {num_tokens} tokens."
        )
      segment_ids_BS = self.kernel.document_ids(
          segment_ids_from_positions(positions.reshape(-1)).reshape(
              query_BSC.shape[:2]
          )
      )
    q_BSHK, k_BSHK, v_BSHV = (
        causal_conv_silu(x_BSC, weight_C1W, segment_ids_BS).unflatten(
            -1, (-1, self.head_dim)
        )
        for x_BSC, weight_C1W in (
            (query_BSC, conv_q_weight_C1W),
            (key_BSC, conv_k_weight_C1W),
            (value_BSC, conv_v_weight_C1W),
        )
    )
    out_BSHV = self.kernel(
        q_BSHK,
        k_BSHK,
        v_BSHV,
        raw_gate_BSHK,
        raw_beta_BSH,
        A_log_H,
        dt_bias_HK,
        segment_ids_BS=segment_ids_BS,
    )
    # TT-UNFLATTEN-SHIM: fold [B, S, ...] back to [T, ...].
    return out_BSHV.reshape(num_tokens, *out_BSHV.shape[2:])


class TpuKDA(KDA):
  """Upstream ``KDA.forward`` with ``positions`` instead of ``cu_seqlens``."""

  @dataclass(kw_only=True, slots=True)
  class Config(KDA.Config):
    pass

  def forward(
      self,
      x_TD: torch.Tensor,
      attention_masks=None,
      positions: torch.Tensor | None = None,
  ) -> torch.Tensor:
    del attention_masks  # Documents come from `positions`.
    if x_TD.ndim != 2:
      raise ValueError(
          f"KDA input must have shape [T, D], got {tuple(x_TD.shape)}."
      )
    raw_beta_TH = self.beta(x_TD)
    num_tokens = x_TD.shape[0]
    raw_gate_THK = self.forget_b(self.forget_a(x_TD)).reshape(
        num_tokens, self.num_heads, self.head_dim
    )
    out_THV = self.inner_kda(
        self.q_proj(x_TD),
        self.k_proj(x_TD),
        self.v_proj(x_TD),
        raw_gate_THK,
        raw_beta_TH,
        self.q_conv.weight,
        self.k_conv.weight,
        self.v_conv.weight,
        self.A_log,
        self.dt_bias,
        positions=positions,
    )
    output_gate_THV = self.output_gate(x_TD).view_as(out_THV)
    return self.output_proj(
        self.output_norm(out_THV, output_gate_THV).flatten(-2)
    )


@override(
    target=KDA.Config,
    exact=True,
    description="Run Kimi K3's KDA layers with Tokamax's TPU kernels.",
)
def tokamax_kda_attention(
    cfg: KDA.Config, *, max_num_segments: int | None = None
) -> TpuKDA.Config:
  """``TpuKDA.Config`` with ``TokamaxKDAKernel`` for an upstream ``KDA.Config``.

  ``max_num_segments``: see ``TokamaxKDAKernel.Config``.
  """
  inner = cfg.inner_kda
  if not isinstance(inner, InnerKDA.Config) or not isinstance(
      inner.kernel, KDAKernel.Config
  ):
    raise ValueError(
        "tokamax_kda_attention expects upstream InnerKDA / KDAKernel configs,"
        f" got {type(inner).__name__}"
    )
  return derive(
      cfg,
      TpuKDA.Config,
      inner_kda=derive(
          inner,
          TpuInnerKDA.Config,
          kernel=derive(
              inner.kernel,
              TokamaxKDAKernel.Config,
              max_num_segments=max_num_segments,
          ),
      ),
  )
