"""DeepSeek-V3.2 sparse attention (DSA): the lightning indexer and the MLA that uses it.

V3.2 is V3 plus one small module per attention layer. The indexer scores
every (query, key) pair cheaply; each query then attends only to its
``topk`` best-scoring keys:

    x ---------------> MLA q, k, v -----------------> attention -> wo
    |                                                     ^
    +-> Indexer: score[b, t, s] -> top-k per query -> mask[b, t, s]

The spec is MaxText's implementation (``maxtext/layers/attention_mla.py``,
``Indexer`` and ``MLA.__call__``), itself a port of DeepSeek's reference
(https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py).
Paper: https://arxiv.org/abs/2512.02556.
"""

from dataclasses import dataclass
import logging
from typing import Any, Literal, get_args
import warnings

import spmd_types as spmd
import torch
from torch.distributed.tensor import DTensor

from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group

from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_INDEXER_MASK,
    annotate_region,
)
from torchtitan.experiments.tpu.components.unflatten_shim import (
    get_unflatten_seq_len,
    unflatten_tensor,
)
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import (
    check_mla_kernel_shapes,
    mla_kernel_inputs,
)
from torchtitan.experiments.tpu.distributed.cp_attention import (
    KVAllGatherCPInnerAttention,
    cp_all_gather_with_grad,
    get_cp_headtail_stripes,
    register_tpu_cp_validator,
    reorder_sequence,
)
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.common.aux_loss import AuxLoss, _AuxLossInjection
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.experiments.tpu.overrides.real_rope import (
    TpuRealArithmeticComplexRoPE,
)
from torchtitan.models.common.rope import ComplexRoPE, CosSinRoPE, RoPE
from torchtitan.models.deepseek_v3.model import Attention
from torchtitan.protocols.module import Module

logger = logging.getLogger(__name__)

# DeepSeek-V3.2's indexer sizes: MaxText configs/models/deepseek3.2-671b.yml:57-59
# (indexer_n_heads, indexer_head_dim, indexer_topk).
INDEXER_NUM_HEADS = 64
INDEXER_HEAD_DIM = 128
INDEXER_TOPK = 2048

SparseAttention = Literal["reference", "mla", "absorbed"]
ThresholdSearch = Literal["sort", "bits"]


def _use_tpu_pallas_ops(tensor: torch.Tensor) -> bool:
  return tensor.device.type == "tpu"


def _is_exact_cossin_rope(rope: RoPE) -> bool:
  """Matches ``CosSinRoPE`` (including ``SimpleFSDP`` dynamic subclasses).

  Checks method identity rather than ``type(rope) is CosSinRoPE`` because
  ``SimpleFSDP`` replaces ``module.__class__`` with a dynamic subclass
  (``SimpleFSDP<Class>_N``) that inherits ``apply_rotary_emb`` and
  ``_reshape_cache`` unchanged, while still excluding overrides with different
  numerical contracts such as ``TpuActivationDtypeCosSinRoPE``.
  """
  return (
      isinstance(rope, CosSinRoPE)
      and type(rope).apply_rotary_emb is CosSinRoPE.apply_rotary_emb
      and type(rope)._reshape_cache is CosSinRoPE._reshape_cache
  )


def _is_exact_complex_rope(rope: RoPE) -> bool:
  """Matches ``ComplexRoPE`` / ``TpuRealArithmeticComplexRoPE`` (incl. SimpleFSDP)."""
  return (
      isinstance(rope, ComplexRoPE)
      and type(rope).apply_rotary_emb in (
          ComplexRoPE.apply_rotary_emb,
          TpuRealArithmeticComplexRoPE.apply_rotary_emb,
      )
      and type(rope)._reshape_cache is ComplexRoPE._reshape_cache
  )


def _resolve_cp_group(inner_attention: Any) -> Any:
  """Returns the CP process group from a saved CP mesh or active SPMD mesh."""
  mesh = getattr(inner_attention, "_cp_rank_mesh", None)
  if mesh is not None:
    group = mesh.get_group()
    return group if group.size() > 1 else None
  return spmd_mesh_group(MeshAxisName.CP)


def _split_sequences(t: torch.Tensor, flat_ndim: int) -> torch.Tensor:
  """``[T, ...]`` token stream -> ``[B, S, ...]``; one sequence outside a trainer.

  Uses the TPU lane's unflatten shim (``components/unflatten_shim.py``), as
  the splash kernels do: the indexer scores keys within a sequence.
  """
  t = unflatten_tensor(t, expected_flat_ndim=flat_ndim)
  return t if t.ndim > flat_ndim else t.unsqueeze(0)


def allowed_keys(
    seq_len: int,
    segment_ids: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
  """Causal, same-document mask ``[B or 1, S, S]``; True where a query may attend.

  Args:
    seq_len: Sequence length S.
    segment_ids: Optional ``[B, S]`` document ids of packed sequences.
    device: Device of the mask.
  """
  causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
  if segment_ids is None:
    return causal.unsqueeze(0)
  same_document = segment_ids[:, :, None] == segment_ids[:, None, :]
  return causal & same_document


class Indexer(Module):
  """Lightning indexer: one relevance score per (query, key) pair.

  ``score[b, t, s] = sum_h w[b, t, h] * relu(q[b, t, h] . k[b, s])``, with
  ``num_index_heads`` small query heads (64 in the 671B model) and one shared
  key (MaxText ``Indexer.__call__``, attention_mla.py:300-428). Its inputs are
  detached and the top-k mask carries no gradient, so only ``IndexerLoss``
  trains it; without that loss (MaxText's stock V3.2 recipe,
  ``indexer_loss_scaling_factor: 0``) ``DeepSeekV32Attention`` gives its
  weights zero gradients.

  ``forward`` returns the projections ``(q, k, weights)``, as upstream's
  DeepSeek-V4 and Kimi K3.1 indexers do (``models/deepseek_v4/compressor.py``);
  ``index_scores`` and ``topk_mask`` turn them into scores and a mask.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Module.Config):
    wq_b: Linear.Config
    """Query latent (``q_lora_rank``) -> ``num_index_heads * index_head_dim``."""
    wk: Linear.Config
    """Hidden state -> one shared ``index_head_dim`` key."""
    k_norm: LayerNorm.Config
    weights_proj: Linear.Config
    """Hidden state -> one weight per indexer head; ``with_indexer`` makes it
    an FP32 ``CastLinear``."""
    rope: RoPE.Config
    """Non-interleaved (rotate-half) RoPE over the first ``rope.dim`` dims,
    unlike MLA's interleaved RoPE on its last dims (attention_mla.py:236-259)."""
    num_index_heads: int = INDEXER_NUM_HEADS
    index_head_dim: int = INDEXER_HEAD_DIM
    topk: int = INDEXER_TOPK
    threshold_search: ThresholdSearch = "sort"
    """How ``topk_mask`` finds each query's k-th score; both give the same mask.
    ``sort``: ``torch.topk``, which XLA lowers to a full sort of every row.
    ``bits``: a binary search over the score's bit pattern, one count per bit
    (16 for bf16), so no sort."""

  def __init__(self, config: Config):
    super().__init__()
    self.num_index_heads = config.num_index_heads
    self.index_head_dim = config.index_head_dim
    self.rope_head_dim = config.rope.dim
    self.topk = config.topk
    if config.threshold_search not in get_args(ThresholdSearch):
      raise ValueError(
          f"threshold_search must be one of {get_args(ThresholdSearch)}, got "
          f"{config.threshold_search!r}")
    self.threshold_search = config.threshold_search
    # Scales the scores, not their order; DeepSeek keeps it for numerical
    # stability (V3.2-Exp inference/model.py:478-480).
    self.weights_scale = (
        config.num_index_heads**-0.5 * config.index_head_dim**-0.5
    )
    self.wq_b = config.wq_b.build()
    self.wk = config.wk.build()
    self.k_norm = config.k_norm.build()
    self.weights_proj = config.weights_proj.build()
    self.rope = config.rope.build()

  def forward(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      positions: torch.Tensor | None = None,
      *,
      seq_len: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Indexer projections: ``q [B, S, H, D]``, ``k [B, S, D]``, ``weights [B, S, H]``.

    Args:
      x: Attention input ``[T, dim]``.
      q_latent: MLA's normalized query latent ``[T, q_lora_rank]``.
      positions: Optional position ids ``[T]``.
      seq_len: Optional explicit local sequence length (e.g. ``S // cp`` under
        context parallelism).
    """
    # Stop-gradient: the LM loss must not train the indexer, and the indexer
    # loss must not train the layers below it (attention_mla.py:347-349).
    x = x.detach()
    q_latent = q_latent.detach()
    num_tokens = x.shape[0]

    q = self.wq_b(q_latent).view(
        num_tokens, self.num_index_heads, self.index_head_dim
    )
    k = self.k_norm(self.wk(x)).unsqueeze(1)
    q, k = self._apply_partial_rope(q, k, positions)
    weights = self.weights_proj(x) * self.weights_scale

    if seq_len is not None:
      batch = num_tokens // seq_len
      with spmd.no_typecheck():
        q = q.view(batch, seq_len, self.num_index_heads, self.index_head_dim)
        k = k.squeeze(1).view(batch, seq_len, self.index_head_dim)
        weights = weights.view(batch, seq_len, self.num_index_heads)
    else:
      q = _split_sequences(q, flat_ndim=3)
      k = _split_sequences(k.squeeze(1), flat_ndim=2)
      weights = _split_sequences(weights, flat_ndim=2)
    return q, k, weights

  def _apply_partial_rope(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      positions: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE on the first ``rope_head_dim`` dims of ``q [T, H, d]`` and ``k [T, 1, d]``."""
    split = [self.rope_head_dim, self.index_head_dim - self.rope_head_dim]
    if (
        _use_tpu_pallas_ops(q)
        and _is_exact_cossin_rope(self.rope)
        and self.index_head_dim == 128
        and self.rope_head_dim == 64
        and q.shape[0] % 128 == 0
        and q.shape[1] % 16 == 0
    ):
      from torchtitan.experiments.tpu.kernels.fused_rope_pallas import (  # pylint: disable=g-import-not-at-top
          fused_partial_cossin_rope,
      )

      k_pe, k_nope = torch.split(k, split, dim=-1)
      rope_cache = self.rope._reshape_cache(k_pe, positions)
      with spmd.no_typecheck():
        cos = rope_cache[:, 0, : self.rope_head_dim]
        sin = rope_cache[:, 0, self.rope_head_dim :]
        q_rot = fused_partial_cossin_rope(q, cos, sin)
      if spmd.is_type_checking() and spmd.has_local_type(q):
        spmd.assert_type(
            q_rot, spmd.get_local_type(q), spmd.get_partition_spec(q)
        )
      k_pe = self.rope.apply_rotary_emb(k_pe, None, rope_cache)
      return q_rot, torch.cat([k_pe, k_nope], dim=-1)

    q_pe, q_nope = torch.split(q, split, dim=-1)
    k_pe, k_nope = torch.split(k, split, dim=-1)
    q_pe, k_pe = self.rope(q_pe, k_pe, positions)
    return torch.cat([q_pe, q_nope], dim=-1), torch.cat([k_pe, k_nope], dim=-1)

  def topk_mask(self, score: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """True for each query's ``topk`` best allowed keys, ``[B, S, S]``.

    Exact top-k by comparison with each query's k-th score, as MaxText's
    default ``indexer_mask_exact_topk`` (attention_mla.py:262-298): keys above
    it, then the first keys equal to it, up to ``topk``. A scatter of the top-k
    indices builds the same mask but took 38 ms per layer call at S = 4096 on
    v6e, 89% of the indexer's cost (xprof).

    Args:
      score: Index scores ``[B, S, S]``.
      allowed: Causal/document mask, broadcastable to ``score``.
    """
    with spmd.no_typecheck():
      if score.shape[-1] <= self.topk:
        return torch.broadcast_to(allowed.to(torch.bool), score.shape)
      score = score.masked_fill(~allowed, float("-inf"))
      if self.threshold_search == "bits":
        # Same order as the scores, so the same mask (+0 and -0 share a key).
        bits = score.element_size() * 8
        score = _order_key(score)
        threshold = _kth_largest(score, self.topk, bits)
      else:
        threshold = score.topk(self.topk, dim=-1).values[..., -1:]
      above = score > threshold
      at_threshold = score == threshold
      ties_left = self.topk - above.sum(dim=-1, keepdim=True)
      first_ties = at_threshold & (at_threshold.int().cumsum(dim=-1) <= ties_left)
      # Queries with fewer than ``topk`` allowed keys tie at -inf with masked keys.
      return (above | first_ties) & allowed


def index_scores(
    q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
  """Index scores ``[B, S, S]`` from ``Indexer``'s projections, before any mask.

  ``score[b, t, s] = sum_h weights[b, t, h] * relu(q[b, t, h] . k[b, s])``
  (MaxText attention_mla.py:300-428). The head sum is FP32, as MaxText's with
  its FP32 head weights: BF16 scores (8-bit mantissa) tie near the k-th score,
  and ``topk_mask`` then keeps the earliest tied keys.
  """
  with spmd.no_typecheck():
    logits = torch.einsum("bthd,bsd->btsh", q, k).relu()
    return torch.einsum("btsh,bth->bts", logits.float(), weights.float())


# Float bit width -> the same-width integer type its bits are read as.
_ORDER_KEY_INT_DTYPES = {16: torch.int16, 32: torch.int32}


def _order_key(score: torch.Tensor) -> torch.Tensor:
  """int32 keys in the order of the float ``score`` values; +0 and -0 both map to 0.

  IEEE floats order like their bits read as sign-magnitude integers, so
  flipping the magnitude bits of the negatives gives two's-complement integers
  in the same order. 16-bit floats are widened to int32 too, so every key has
  one type: int32 holds 32-bit keys as they are, and TPUs emulate int64.
  """
  bits = score.element_size() * 8
  if bits not in _ORDER_KEY_INT_DTYPES:
    raise ValueError(
        "threshold_search='bits' needs 16- or 32-bit float scores, got "
        f"{score.dtype}; use threshold_search='sort'."
    )
  key = score.view(_ORDER_KEY_INT_DTYPES[bits]).to(torch.int32)
  key = key ^ ((key >> (bits - 1)) & ((1 << (bits - 1)) - 1))
  return key.masked_fill(score == 0, 0)


def _kth_largest(key: torch.Tensor, k: int, bits: int) -> torch.Tensor:
  """Each row's ``k``-th largest ``_order_key`` value, ``[..., 1]``, without a sort.

  A binary search from the top bit down: keep a bit when at least ``k`` keys
  are still at or above the threshold with it set. One compare-and-count over
  the row per bit of the original float (``bits``), each a fused read of the
  row. On v6e at bf16 [4, 4096, 4096], k = 2048, this takes 3.1 ms where the
  full sort that ``torch.topk`` lowers to takes 7.6 ms. Needs at least ``k``
  keys per row.

  The sign bit is decided first, as the choice between the lowest key and 0;
  the lower bits are then OR-ed into a threshold that has them clear, so no
  step leaves int32, even for 32-bit keys.
  """
  lowest = torch.full_like(key[..., :1], -(1 << (bits - 1)))
  non_negative = (key >= 0).sum(dim=-1, keepdim=True) >= k
  threshold = torch.where(non_negative, 0, lowest)
  for bit in reversed(range(bits - 1)):
    candidate = threshold | (1 << bit)
    keep = (key >= candidate).sum(dim=-1, keepdim=True) >= k
    threshold = torch.where(keep, candidate, threshold)
  return threshold


def masked_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
  """Reference attention under an explicit mask; ``[B, S, H, D]`` in and out.

  Materializes ``[B, H, S, S]`` scores, so it is for checks and small models;
  every query must keep at least one key (the top-k mask always keeps one).
  """
  with spmd.no_typecheck():
    scores = torch.einsum("bthd,bshd->bhts", q, k).float() * scale
    scores = scores.masked_fill(~mask[:, None], float("-inf"))
    probs = scores.softmax(dim=-1).to(v.dtype)
    return torch.einsum("bhts,bshd->bthd", probs, v)


# Keeps log() finite on keys with zero probability (MaxText utils/globals.py:45).
_KL_EPS = 1e-8
# Queries per step of the KL: the teacher's logits are [B, H, chunk, S] f32
# instead of [B, H, S, S] (upstream SparseIndexerLoss's chunk_size=128,
# models/deepseek_v4/compressor.py); 256 MiB at H 128, S 4096.
_KL_QUERY_CHUNK = 128


class IndexerLoss(AuxLoss):
  """KL loss that trains the indexer to predict where MLA attends.

  Target: MLA's attention probabilities summed over heads, renormalized per
  query; prediction: ``softmax`` of the index scores; loss
  ``KL(target || prediction)`` per query (MaxText ``calculate_indexer_loss``,
  attention_mla.py:1120-1259; V3.2 paper Sec. 2.1). Both sides are detached
  from the main model, so only the indexer learns from it. Upstream's
  ``SparseIndexerLoss`` (models/deepseek_v4/compressor.py) is the same loss
  for V4's compressed keys and covers only the sparse stage.

  ``coeff`` is per layer. MaxText averages the per-layer losses
  (trainers/pre_train/train.py:381-388); ``AuxLoss`` adds them, so MaxText's
  ``indexer_loss_scaling_factor`` corresponds to ``coeff = factor / n_layers``.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(AuxLoss.Config):
    reduce_mesh: str = "loss"
    sparse: bool = False
    """MaxText ``indexer_sparse_training``: False (dense warm-up) compares
    over all causal keys; True compares over the top-k keys only."""
    log_metric: bool = True
    """Log the loss as ``indexer_loss/mean``. False only trains: no
    ``instance_acc`` buffer to write in the forward, which a scan body cannot
    do (``layer_stack.check_layers_are_stackable``), so the loss can run under
    ``--compile.use-scan-layers``, as ``MoELoadBalanceAuxLoss`` does
    (models/common/moe.py)."""

  def __init__(self, config: Config):
    super().__init__(config)
    self.sparse = config.sparse
    self.log_metric = config.log_metric
    if not self.log_metric:
      # Not reported by ``collect_aux_loss_metrics``, as MoELoadBalanceAuxLoss.
      metric_group = (self.reduce_mesh, self.metric_name)
      AuxLoss._group_counts[metric_group] -= 1
      if AuxLoss._group_counts[metric_group] == 0:
        del AuxLoss._group_counts[metric_group]
      # A plain zero tensor instead of the buffer: scan and the graph trainer
      # look for the buffer only, while the DeepSeek optimizer pre-hook
      # ``_zero_aux_losses`` (models/common/aux_loss.py:222-236) reads
      # ``instance_acc`` on every AuxLoss and raises without one.
      del self.instance_acc
      self.instance_acc = torch.zeros((), dtype=torch.float32)

  def inject(self, raw_sum: torch.Tensor, *, carrier: torch.Tensor) -> torch.Tensor:
    """``AuxLoss.inject``; with ``log_metric=False`` only the gradient.

    With no metric to accumulate there is no forward side effect, so this
    skips ``AuxLoss.inject``'s retained remat region.
    """
    if self.log_metric:
      return super().inject(raw_sum, carrier=carrier)
    denominator = AuxLoss._step_denominator
    if denominator is None:
      raise ValueError(
          "AuxLoss.set_step_denominator() must be called with the "
          "step's global valid-token count before the first forward."
      )
    # Same scaling as AuxLoss._accumulate_and_inject, so both settings give
    # the same gradient.
    with spmd.no_typecheck():
      injected = raw_sum * (self.coeff * (1.0 / denominator))
    return _AuxLossInjection.apply(carrier, injected)

  @property
  def metric_name(self) -> str:
    # Fixed, not ``AuxLoss``'s class-derived name: SimpleFSDP swaps in a
    # renamed subclass (graph_trainer/simple_fsdp.py:238) after
    # ``AuxLoss.__init__`` registered the metric, so the step's value would
    # land under a name the logger never reads.
    return "indexer_loss"

  def per_query_sum(
      self,
      score: torch.Tensor,
      q: torch.Tensor,
      k: torch.Tensor,
      scale: float,
      allowed: torch.Tensor,
      topk_mask: torch.Tensor,
      topk_lse: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """Sum over queries of the per-query KL; the ``raw_sum`` ``inject`` takes.

    Args:
      score: Index scores ``[B, S, S]``.
      q: MLA queries ``[B, S, H, D]``, roped.
      k: MLA keys ``[B, S, H, D]``, roped.
      scale: MLA's softmax scale.
      allowed: Causal/document mask, broadcastable to ``score``.
      topk_mask: The indexer's top-k mask ``[B, S, S]``.
      topk_lse: Optional log-sum-exp of each head's scaled logits over the
        top-k keys, ``[B, H, 1, S]``, as the MLA kernel returns it. The sparse
        stage then skips its own softmax normalization; the dense stage
        normalizes over all allowed keys, so it does not use it.
    """
    keys = topk_mask if self.sparse else allowed
    lse = topk_lse if self.sparse else None
    with spmd.no_typecheck():
      # Cast k once before chunking queries so eager mode does not re-cast the
      # full [B, S, H, D] tensor on every chunk.
      k = k.detach().float()
    total = score.new_zeros((), dtype=torch.float32)
    for start in range(0, score.shape[1], _KL_QUERY_CHUNK):
      rows = slice(start, start + _KL_QUERY_CHUNK)
      total = total + self._chunk_sum(
          score[:, rows], q[:, rows], k, scale, keys[:, rows],
          None if lse is None else lse[:, :, 0, rows],
      )
    return total

  def _chunk_sum(
      self,
      score: torch.Tensor,
      q: torch.Tensor,
      k: torch.Tensor,
      scale: float,
      keys: torch.Tensor,
      lse: torch.Tensor | None,
  ) -> torch.Tensor:
    """``per_query_sum`` for one chunk of queries; ``lse`` is ``[B, H, chunk]``."""
    with spmd.no_typecheck():
      # Widen before einsum so BF16 q/k do not round logits to BF16 before
      # subtracting the MLA kernel's FP32 topk_lse.
      logits = torch.einsum(
          "bthd,bshd->bhts", q.detach().float(), k.detach().float()
      )
      logits = logits * scale
      if lse is None:
        probs = logits.masked_fill(~keys[:, None], float("-inf")).softmax(-1)
      else:
        # Masked first: a dropped key's logit can exceed the top-k lse by more
        # than exp() can take, which would give an +inf before the mask.
        logits = logits.masked_fill(~keys[:, None], float("-inf"))
        probs = (logits - lse[..., None]).exp()
      target = probs.sum(dim=1)
      target = target / (target.sum(dim=-1, keepdim=True) + _KL_EPS)
      prediction = score.float().masked_fill(~keys, float("-inf")).softmax(-1)
      kl = target * (torch.log(target + _KL_EPS) - torch.log(prediction + _KL_EPS))
      return kl.sum()


class _ScaleGradByDenom(torch.autograd.Function):
  """Identity in forward; divides backward gradient by ``denom`` in float32.

  Used by Pallas fused KL backward so the custom op receives the static
  ``coeff`` while its backward gradients match ``AuxLoss.inject``'s dynamic
  ``coeff / AuxLoss._step_denominator`` normalization without host syncs or
  graph breaks.
  """

  @staticmethod
  def forward(ctx, x: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:  # pyrefly: ignore[bad-override]
    ctx.save_for_backward(denom)
    return x

  @staticmethod
  def backward(ctx, grad_x: torch.Tensor):  # pyrefly: ignore[bad-override]
    (denom,) = ctx.saved_tensors
    with spmd.no_typecheck():
      scaled = (grad_x.float() / denom.float()).to(grad_x.dtype)
    return scaled, None


class _ZeroGradients(torch.autograd.Function):
  """Identity on ``carrier``; zero gradients for ``params``.

  Nothing differentiates the indexer (detached inputs, boolean mask), yet
  MaxText keeps it in the optimizer with zero gradients when its loss is off,
  so AdamW weight decay still applies (configs/base.yml:1452, 1460-1461). This
  hands the trainer the same zeros, which the graph trainer also needs: it
  fails on parameters that get no gradient. Same shape as
  ``aux_loss._AuxLossInjection``, without its SPMD type rule: this module's
  score math already runs under ``spmd.no_typecheck``.
  """

  @staticmethod
  def forward(ctx, carrier, *params):  # pyrefly: ignore[bad-override]
    ctx.save_for_backward(*params)
    return carrier

  @staticmethod
  def backward(ctx, grad_carrier):  # pyrefly: ignore[bad-override]
    return grad_carrier, *(torch.zeros_like(p) for p in ctx.saved_tensors)


class DeepSeekV32Attention(Attention):
  """DeepSeek-V3 MLA plus the V3.2 indexer.

  When a sequence is no longer than ``indexer.topk``, every query keeps all its
  keys, so the layer runs exactly as V3 (MaxText skips the indexer there too,
  attention_mla.py:369-371). Longer sequences attend through the top-k mask.

  Like MaxText, attention is sparse in both training stages; the stages differ
  only in the indexer loss (``IndexerLoss.Config.sparse``). Freezing the main
  model during the dense warm-up is the optimizer's job, not this module's.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(Attention.Config):
    indexer: Indexer.Config
    sparse_attention: SparseAttention = "reference"
    """``reference``: ``masked_attention``, any device, ``[B, H, S, S]`` memory.
    ``mla``: the MLA Splash kernel under the packed mask (TPU,
    ``kernels/mla_attention.py``): reads MLA's projections as they are, with no
    q/k concat, k_pe broadcast, transposes or ``[B, H, S, S]`` scores."""
    indexer_loss: IndexerLoss.Config | None = None
    """None trains no indexer, as MaxText's ``indexer_loss_scaling_factor: 0``."""
    use_pallas_kl_bwd: bool = False
    """Use ``mla_splash_bwd(return_teacher=True)`` + 2D Pallas Indexer KL
    backward (``kernels/indexer_kl_bwd_2d_pallas.py``) instead of XLA
    ``IndexerLoss.per_query_sum`` when ``sparse_attention="mla"`` and
    ``indexer_loss.sparse`` is True."""
    use_pallas_mask_bits_indexer: bool = False
    """Use the pure-TC fused Lightning Indexer Pallas kernel
    (``kernels/indexer_mask_bits_pallas.py``) to emit ``mask_bits`` and exact
    fp32 ``lse_q`` directly without materializing ``[B, S, S]`` scores.
    Requires ``sparse_attention='mla'`` and, when ``indexer_loss`` is enabled,
    ``use_pallas_kl_bwd=True``."""
    save_output_fp8: bool = False
    """Keep attention output in e4m3 (with per-token/head FP32 scales) inside
    ``ATTENTION_INNER_ATTENTION`` so backward skips forward replay while
    halving saved-output HBM bytes."""
    save_output_bf16: bool = False
    """Zero-remat fused-``w_uv`` pure-BF16 output save inside
    ``ATTENTION_INNER_ATTENTION`` for ``sparse_attention='absorbed'``. Saves
    ``[B, T, H * D_v]`` BF16 (4x smaller than ``O_latent``) + FP32 ``lse`` with
    zero FP8 quantization, eliminating ``sparse_mla_fwd`` replay in backward."""
    fused_output_quant: bool = False
    """Quantize MLA Splash output inside the forward kernel epilogue so no BF16
    output reaches HBM. Requires ``save_output_fp8=True`` and
    ``sparse_attention='mla'``."""
    sparse_mla_qb: int | None = None
    """Optional query-block override for ``sparse_attention="absorbed"``."""
    sparse_mla_seg: int | None = None
    """Optional KV segment-size override for ``sparse_attention="absorbed"``."""
    cp_reduce_dtype: str = "float32"
    """Backward reduce-scatter dtype for Absorbed-Latent CP all-gather."""
    index_share_block_size: int = 1
    """Opt-in pooled-query Block-Shared Top-K group size (1, 2, 4, or 8) for
    ``sparse_attention="absorbed"``. 1 runs exact per-query DeepSeek-V3.2
    top-k."""
    scatter_key_tile: int | None = None
    """Optional SparseCore scatter key-tile override (e.g. 1024) for
    ``sparse_attention="absorbed"`` backward (``None`` keeps the default
    ``min(2048, align_up(S, 128))``)."""
    bwd_mxu_fp8: bool = False
    """Opt-in FP8 (``float8_e4m3fn``) for 512-dim latent backward MXU matmuls
    with constant ``P * 256.0`` scaling (BF16 ``z``, ``k_rope``, ``KL``) for
    ``sparse_attention="absorbed"``."""
    aligned_split_bwd: bool = False
    """Opt-in aligned-split KV packing (``[384]`` u32 rows with elementwise
    unpack) for Exact (``index_share_block_size == 1``)
    ``sparse_attention="absorbed"`` backward."""

  def __init__(self, config: Config):
    super().__init__(config)
    if self.q_lora_rank == 0:
      raise ValueError(
          "DeepSeek-V3.2's indexer reads MLA's query latent; set q_lora_rank > 0."
      )
    if config.sparse_attention not in get_args(SparseAttention):
      raise ValueError(
          f"sparse_attention must be one of {get_args(SparseAttention)}, got "
          f"{config.sparse_attention!r}")
    if config.use_pallas_kl_bwd:
      if config.sparse_attention != "mla":
        raise ValueError(
            "use_pallas_kl_bwd=True requires sparse_attention='mla'."
        )
      if config.indexer_loss is not None and not config.indexer_loss.sparse:
        raise ValueError(
            "use_pallas_kl_bwd=True requires indexer_loss.sparse=True."
        )
      if config.indexer_loss is not None and config.indexer_loss.log_metric:
        raise ValueError(
            "use_pallas_kl_bwd=True requires indexer_loss.log_metric=False "
            "(fused KL backward injects gradients directly without "
            "materializing a forward scalar metric)."
        )
    if config.use_pallas_mask_bits_indexer:
      if config.sparse_attention != "mla":
        raise ValueError(
            "use_pallas_mask_bits_indexer=True requires sparse_attention='mla'."
        )
      if config.indexer_loss is not None and not config.use_pallas_kl_bwd:
        raise ValueError(
            "use_pallas_mask_bits_indexer=True with indexer_loss enabled "
            "requires use_pallas_kl_bwd=True."
        )
    if config.fused_output_quant and not config.save_output_fp8:
      raise ValueError(
          "fused_output_quant=True requires save_output_fp8=True."
      )
    if config.fused_output_quant and config.sparse_attention != "mla":
      raise ValueError(
          "fused_output_quant=True requires sparse_attention='mla'."
      )
    if config.cp_reduce_dtype not in TORCH_DTYPE_MAP:
      raise ValueError(
          f"cp_reduce_dtype must be one of {sorted(TORCH_DTYPE_MAP)}, got "
          f"{config.cp_reduce_dtype!r}"
      )
    if config.index_share_block_size not in (1, 2, 4, 8):
      raise ValueError(
          "index_share_block_size must be in (1, 2, 4, 8), got "
          f"{config.index_share_block_size}"
      )
    if config.index_share_block_size > 1 and config.sparse_attention != "absorbed":
      raise ValueError(
          "index_share_block_size > 1 requires sparse_attention='absorbed'."
      )
    if config.scatter_key_tile is not None:
      if config.sparse_attention != "absorbed":
        raise ValueError(
            "scatter_key_tile requires sparse_attention='absorbed'."
        )
      if config.scatter_key_tile <= 0 or config.scatter_key_tile % 128 != 0:
        raise ValueError(
            "scatter_key_tile must be a positive multiple of 128, got "
            f"{config.scatter_key_tile}."
        )
    if config.bwd_mxu_fp8 and config.sparse_attention != "absorbed":
      raise ValueError(
          "bwd_mxu_fp8=True requires sparse_attention='absorbed'."
      )
    if config.aligned_split_bwd:
      if config.sparse_attention != "absorbed":
        raise ValueError(
            "aligned_split_bwd=True requires sparse_attention='absorbed'."
        )
      if config.index_share_block_size != 1:
        raise ValueError(
            "aligned_split_bwd=True requires index_share_block_size == 1 "
            "(exact absorbed mode)."
        )
    if config.save_output_fp8 and config.sparse_attention not in (
        "mla",
        "absorbed",
    ):
      raise ValueError(
          "save_output_fp8=True requires sparse_attention in ('mla', 'absorbed')."
      )
    if config.save_output_bf16:
      if config.sparse_attention != "absorbed":
        raise ValueError(
            "save_output_bf16=True requires sparse_attention='absorbed'."
        )
      if config.save_output_fp8:
        raise ValueError(
            "save_output_bf16=True and save_output_fp8=True are mutually"
            " exclusive."
        )
    if config.sparse_attention == "mla":
      check_mla_kernel_shapes(self, "sparse_attention='mla'")
    elif config.sparse_attention == "absorbed":
      if self.qk_nope_head_dim != 128 or self.v_head_dim != 128:
        raise ValueError(
            "sparse_attention='absorbed' needs qk_nope_head_dim == v_head_dim "
            f"== 128, got {self.qk_nope_head_dim} / {self.v_head_dim}."
        )
      if self.kv_lora_rank % 256 != 0 or self.qk_rope_head_dim % 64 != 0:
        raise ValueError(
            "sparse_attention='absorbed' requires kv_lora_rank % 256 == 0 and "
            f"qk_rope_head_dim % 64 == 0, got ({self.kv_lora_rank}, "
            f"{self.qk_rope_head_dim})."
        )
      if config.indexer_loss is not None:
        if not config.indexer_loss.sparse:
          raise ValueError(
              "sparse_attention='absorbed' with indexer_loss requires "
              "indexer_loss.sparse=True."
          )
        if config.indexer_loss.log_metric:
          raise ValueError(
              "sparse_attention='absorbed' with indexer_loss requires "
              "indexer_loss.log_metric=False (fused KL backward injects "
              "gradients directly without materializing a forward scalar)."
          )
    self.indexer = config.indexer.build()
    self.sparse_attention = config.sparse_attention
    self.use_pallas_kl_bwd = config.use_pallas_kl_bwd
    self.use_pallas_mask_bits_indexer = config.use_pallas_mask_bits_indexer
    self.save_output_fp8 = config.save_output_fp8
    self.save_output_bf16 = config.save_output_bf16
    self.fused_output_quant = config.fused_output_quant
    self.sparse_mla_qb = config.sparse_mla_qb
    self.sparse_mla_seg = config.sparse_mla_seg
    self.cp_reduce_dtype = TORCH_DTYPE_MAP[config.cp_reduce_dtype]
    self.index_share_block_size = config.index_share_block_size
    self.scatter_key_tile = config.scatter_key_tile
    self.bwd_mxu_fp8 = config.bwd_mxu_fp8
    self.aligned_split_bwd = config.aligned_split_bwd
    self.indexer_loss = (
        config.indexer_loss.build() if config.indexer_loss is not None else None
    )

  def forward(
      self,
      x: torch.Tensor,
      attention_masks,
      positions: torch.Tensor | None = None,
      segment_ids: torch.Tensor | None = None,
  ):
    q_latent = self.q_norm(self.wq_a(x))
    # Up to topk keys per sequence, every query keeps all its keys: V3.
    cp_group = _resolve_cp_group(self.inner_attention)
    cp = 1 if cp_group is None else cp_group.size()
    full_seq = get_unflatten_seq_len() or (x.shape[0] * cp)
    sparse = full_seq > self.indexer.topk
    if not sparse and self._indexer_loss_on():
      warnings.warn(
          "DeepSeekV32Attention: indexer_loss is off for sequences no longer "
          f"than the indexer's topk ({self.indexer.topk}): they run as V3, "
          "with no indexer, so the indexer gets zero gradients."
      )
    if self.sparse_attention == "absorbed":
      output = self._absorbed_sparse_mla(
          x, q_latent, attention_masks, positions, segment_ids,
          cp_group=cp_group, sparse=sparse,
      )
    elif self.sparse_attention == "mla":
      output = self._mla_attention(
          x, q_latent, attention_masks, positions, segment_ids, sparse=sparse
      )
    else:
      q, k, v = self._project_qkv(x, q_latent, positions)
      if sparse:
        output = self._sparse_attention(
            x, q_latent, q, k, v, positions, segment_ids
        )
      else:
        output = self.inner_attention(
            q, k, v, attention_masks=attention_masks, scale=self.softmax_scale,
            positions=positions, segment_ids=segment_ids,
        )
    # Inject zero gradients only when IndexerLoss is inactive; otherwise
    # IndexerLoss / fused KL already differentiates every indexer parameter,
    # and adding a redundant zeros_like breaks FSDP gradient-reduction
    # classification in GraphSplitter (fsdp_pipeline).
    if not (sparse and self._indexer_loss_on()):
      output = _ZeroGradients.apply(output, *self.indexer.parameters())
    return self.wo(output.contiguous().view(x.shape[0], -1))

  def _indexer_loss_on(self) -> bool:
    """Whether this forward trains the indexer: only in training, as
    ``TokenChoiceTopKRouter``'s aux loss (models/common/moe.py); eval and
    forward-only steps set no ``AuxLoss`` step denominator."""
    return self.indexer_loss is not None and self.training

  def _project_qkv(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      positions: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MLA's q, k, v ``[T, H, *]``: ``Attention.forward`` up to the inner attention.

    Repeated here because upstream does not expose the query latent the
    indexer reads (torchtitan/models/deepseek_v3/model.py:99-155).
    """
    num_tokens = x.shape[0]
    q = self.wq_b(q_latent)
    with spmd.local():
      q = q.view(num_tokens, -1, self.qk_head_dim)
    q_nope, q_pe = torch.split(
        q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    kv = self.wkv_a(x)
    kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    q_pe, k_pe = self.rope(q_pe, k_pe.unsqueeze(1), positions)
    q = torch.cat([q_nope, q_pe], dim=-1)
    kv = self.wkv_b(self.kv_norm(kv))
    with spmd.local():
      kv = kv.view(num_tokens, -1, self.qk_nope_head_dim + self.v_head_dim)
      k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
      k = torch.cat([k_nope, k_pe.expand(-1, k_nope.size(1), -1)], dim=-1)
    return q, k, v

  def _absorbed_sparse_mla(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      attention_masks,
      positions: torch.Tensor | None,
      segment_ids: torch.Tensor | None,
      *,
      cp_group: Any,
      sparse: bool,
  ) -> torch.Tensor:
    """Absorbed O(S*K) SparseMLA + fused KL + Absorbed-Latent head-tail CP.

    Packs compressed KV latents ``[c_kv_norm | k_pe | k_idx]`` (704 bf16 dims
    at 671B, 46.5x smaller than expanded KV) into a single
    ``cp_all_gather_with_grad`` issued ahead of the ``q_abs`` projection for
    compute/comm overlap, restores contiguous sequence order, and runs the
    Absorbed SparseMLA + Indexer Pallas kernels (or exact PyTorch reference on
    CPU).
    """
    if attention_masks is not None:
      raise ValueError(
          "sparse_attention='absorbed' takes segment_ids, not attention_masks."
      )
    x_type = (
        (spmd.get_local_type(x), spmd.get_partition_spec(x))
        if spmd.is_type_checking() and spmd.has_local_type(x)
        else None
    )
    num_tokens = x.shape[0]
    cp = 1 if cp_group is None else cp_group.size()
    cp_active = cp > 1
    if cp_active:
      if not isinstance(self.inner_attention, KVAllGatherCPInnerAttention):
        raise NotImplementedError(
            "DeepSeekV32Attention CP uses head-tail KV all-gather and requires "
            "inner_attention to be a KVAllGatherCPInnerAttention (apply "
            f"ContextParallelTransform); got {type(self.inner_attention).__name__}."
        )
      if positions is None:
        raise ValueError(
            "sparse_attention='absorbed' with CP requires per-token positions."
        )
      full_seq = get_unflatten_seq_len()
      if full_seq is None:
        raise ValueError(
            "sparse_attention='absorbed' with CP requires unflatten_seq_len "
            "to be set so batch and per-rank sequence length are unambiguous "
            f"(got num_tokens={num_tokens}, cp={cp})."
        )
      if full_seq % cp != 0:
        raise ValueError(
            f"sparse_attention='absorbed' CP requires full_seq ({full_seq}) "
            f"divisible by cp ({cp})."
        )
      q_seq = full_seq // cp
      if num_tokens % q_seq != 0:
        raise ValueError(
            f"sparse_attention='absorbed' CP requires num_tokens ({num_tokens}) "
            f"divisible by full_seq // cp ({q_seq})."
        )
      batch = num_tokens // q_seq
      kv_seq = full_seq
      stripes = int(getattr(self.inner_attention, "headtail_stripes", 1))
      active_stripes = get_cp_headtail_stripes()
      if stripes != active_stripes:
        raise ValueError(
            "DeepSeekV32Attention CP headtail_stripes mismatch: "
            f"inner_attention has {stripes} but active cp_shard context has "
            f"{active_stripes}. Wrap execution with "
            f"set_cp_headtail_stripes({stripes})."
        )
      n_cp_chunks = 2 * cp * stripes
      if kv_seq % n_cp_chunks != 0:
        raise ValueError(
            f"Head-tail CP requires kv_seq ({kv_seq}) divisible by "
            f"2 * cp * stripes ({n_cp_chunks})."
        )
      chunk_size = kv_seq // n_cp_chunks
      if (
          self.index_share_block_size > 1
          and chunk_size % self.index_share_block_size != 0
      ):
        raise ValueError(
            "Head-tail CP with Block-Shared Top-K requires chunk_size "
            f"({chunk_size} = kv_seq // (2*cp*stripes)) divisible by "
            f"index_share_block_size ({self.index_share_block_size}) so no "
            "query block straddles a stripe boundary."
        )
      if q_seq % 8 != 0 or kv_seq % 128 != 0:
        raise ValueError(
            f"sparse_attention='absorbed' CP requires q_seq % 8 == 0 and "
            f"kv_seq % 128 == 0, got q_seq={q_seq}, kv_seq={kv_seq}."
        )
      full_seg = getattr(positions, "_cp_full_segment_ids", None)
      if segment_ids is not None and segment_ids.numel() == batch * kv_seq:
        k_seg_BS = segment_ids.reshape(batch, kv_seq).to(torch.int32).contiguous()
      elif full_seg is not None and full_seg.numel() == batch * kv_seq:
        k_seg_BS = full_seg.reshape(batch, kv_seq).to(torch.int32).contiguous()
      else:
        k_seg_BS = (
            self.inner_attention._full_sequence_segment_ids_all_gather(  # pylint: disable=protected-access
                positions.reshape(-1), cp_group, batch, q_seq
            )
            .to(torch.int32)
            .contiguous()
        )
      cp_rank = self.inner_attention._get_cp_rank_tensor(x.device, cp_group)  # pylint: disable=protected-access
      with spmd.no_typecheck():
        offs = torch.arange(chunk_size, device=x.device, dtype=torch.int32)
        cp_rank_i32 = cp_rank.to(torch.int32)
        q_pos_parts = []
        for g in range(stripes):
          base = g * 2 * cp
          q_pos_parts.append((base + cp_rank_i32) * chunk_size + offs)
          q_pos_parts.append((base + 2 * cp - 1 - cp_rank_i32) * chunk_size + offs)
        q_pos_1d = torch.cat(q_pos_parts, dim=0)
        q_pos_BT = q_pos_1d.unsqueeze(0).expand(batch, q_seq).contiguous()
        k_pos_BS = (
            torch.arange(kv_seq, device=x.device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(batch, kv_seq)
            .contiguous()
        )
        q_seg_BT = torch.gather(k_seg_BS, 1, q_pos_BT.long()).contiguous()
    else:
      q_seq = get_unflatten_seq_len() or (
          segment_ids.shape[-1] if segment_ids is not None else num_tokens
      )
      if num_tokens % q_seq != 0:
        raise ValueError(
            f"{num_tokens} tokens do not split into sequences of {q_seq}."
        )
      kv_seq = q_seq
      batch = num_tokens // q_seq
      if (
          self.index_share_block_size > 1
          and q_seq % self.index_share_block_size != 0
      ):
        raise ValueError(
            f"Block-Shared Top-K requires q_seq ({q_seq}) divisible by "
            f"index_share_block_size ({self.index_share_block_size})."
        )
      if segment_ids is None and positions is not None:
        segment_ids = segment_ids_from_positions(positions)
      if segment_ids is None:
        q_seg_BT = torch.zeros((batch, q_seq), dtype=torch.int32, device=x.device)
      else:
        q_seg_BT = segment_ids.reshape(batch, q_seq).to(torch.int32).contiguous()
      k_seg_BS = None
      q_pos_BT = None
      k_pos_BS = None

    expected_rows = self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)
    # Read self.wkv_b.weight ONCE so SimpleFSDP triggers a single all-gather.
    wkv_b_w = self.wkv_b.weight
    if isinstance(wkv_b_w, DTensor):
      wkv_b_w = wkv_b_w.to_local()
    if wkv_b_w.shape[0] != expected_rows:
      raise NotImplementedError(
          "sparse_attention='absorbed' currently requires tp == 1 "
          f"(expected wkv_b.weight rows {expected_rows}, got {wkv_b_w.shape[0]})."
      )
    wkv_b_3d = wkv_b_w.view(
        self.n_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
    )
    w_uk, w_uv = torch.split(
        wkv_b_3d, [self.qk_nope_head_dim, self.v_head_dim], dim=1
    )

    q_TQ = self.wq_b(q_latent)
    with spmd.local():
      q_THD = q_TQ.view(num_tokens, self.n_heads, self.qk_head_dim)
    q_nope_TH, q_pe_TH = torch.split(
        q_THD, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    kv_a_TL = self.wkv_a(x)
    c_kv_TC, k_pe_TR = torch.split(
        kv_a_TL, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    use_in_vmem_q_rope = (
        sparse
        and _use_tpu_pallas_ops(q_nope_TH)
        and (self.save_output_fp8 or self.save_output_bf16)
        and positions is not None
        and _is_exact_complex_rope(self.rope)
        and self.qk_rope_head_dim > 0
        and (2 * self.qk_rope_head_dim) % 128 == 0
    )
    if use_in_vmem_q_rope:
      from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
          rope_pair_tables,
      )

      cis_T1R = self.rope._reshape_cache(k_pe_TR.unsqueeze(1), positions)
      k_pe_TR = self.rope.apply_rotary_emb(
          k_pe_TR.unsqueeze(1), None, cis_T1R
      ).squeeze(1)
      with spmd.no_typecheck():
        q_rope_cos, q_rope_sin = rope_pair_tables(
            cis_T1R.squeeze(1), batch, q_seq
        )
    else:
      q_pe_TH, k_pe_T1 = self.rope(q_pe_TH, k_pe_TR.unsqueeze(1), positions)
      k_pe_TR = k_pe_T1.squeeze(1)
      q_rope_cos = q_rope_sin = None
    c_kv_norm_TC = self.kv_norm(c_kv_TC)

    if sparse:
      q_idx, k_idx, w_idx = self.indexer(x, q_latent, positions, seq_len=q_seq)
    else:
      q_idx = k_idx = w_idx = None
    packed_ag: torch.Tensor | None = None
    if cp_active:
      # Issue single packed latent all-gather ahead of q_abs matmul for overlap.
      with spmd.no_typecheck():
        packed_parts = [
            c_kv_norm_TC,
            k_pe_TR.type_as(c_kv_norm_TC),
        ]
        if sparse:
          assert k_idx is not None
          packed_parts.append(
              k_idx.reshape(num_tokens, self.indexer.index_head_dim).type_as(
                  c_kv_norm_TC
              )
          )
        packed_local = torch.cat(packed_parts, dim=-1)
      if spmd.is_type_checking() and spmd.has_local_type(c_kv_norm_TC):
        spmd.assert_type(
            packed_local,
            spmd.get_local_type(c_kv_norm_TC),
            spmd.get_partition_spec(c_kv_norm_TC),
        )
      packed_ag = cp_all_gather_with_grad(
          packed_local, cp_group, dim=0, reduce_dtype=self.cp_reduce_dtype
      )

    with spmd.no_typecheck():
      q_pe = q_pe_TH.view(
          batch, q_seq, self.n_heads, self.qk_rope_head_dim
      ).type_as(q_nope_TH)
      q_abs = torch.einsum(
          "thd,hdc->thc", q_nope_TH, w_uk.type_as(q_nope_TH)
      ).view(batch, q_seq, self.n_heads, self.kv_lora_rank)

    with_loss = (
        sparse and self._indexer_loss_on() and torch.is_grad_enabled()
    )

    def _run_core() -> torch.Tensor:
      if cp_active:
        assert packed_ag is not None
        packed_bs = (
            packed_ag.reshape(cp, batch, q_seq, -1)
            .movedim(0, 1)
            .reshape(batch, kv_seq, -1)
        )
        packed_bs = reorder_sequence(
            packed_bs,
            cp_size=cp,
            seq_dim=1,
            to_contiguous=True,
            stripe_factor=stripes,
        )
        if sparse:
          assert k_idx is not None
          c_kv_norm_BS, k_pe_BSR, k_idx_BS = torch.split(
              packed_bs,
              [
                  self.kv_lora_rank,
                  self.qk_rope_head_dim,
                  self.indexer.index_head_dim,
              ],
              dim=-1,
          )
          k_idx_BS = k_idx_BS.to(k_idx.dtype)
        else:
          c_kv_norm_BS, k_pe_BSR = torch.split(
              packed_bs,
              [self.kv_lora_rank, self.qk_rope_head_dim],
              dim=-1,
          )
          k_idx_BS = None
        k_pe_BSR = k_pe_BSR.to(k_pe_TR.dtype)
      else:
        c_kv_norm_BS = c_kv_norm_TC.view(batch, kv_seq, self.kv_lora_rank)
        k_pe_BSR = k_pe_TR.view(batch, kv_seq, self.qk_rope_head_dim)
        k_idx_BS = k_idx

      block_size = self.index_share_block_size
      eff_k_seg = q_seg_BT if k_seg_BS is None else k_seg_BS
      eff_q_pos = (
          torch.arange(q_seq, device=q_abs.device, dtype=torch.int32)
          .unsqueeze(0)
          .expand(batch, q_seq)
          if q_pos_BT is None
          else q_pos_BT
      )
      eff_k_pos = (
          torch.arange(kv_seq, device=q_abs.device, dtype=torch.int32)
          .unsqueeze(0)
          .expand(batch, kv_seq)
          if k_pos_BS is None
          else k_pos_BS
      )

      if sparse and _use_tpu_pallas_ops(q_abs):
        assert q_idx is not None and k_idx_BS is not None and w_idx is not None
        from torchtitan.experiments.tpu.kernels.indexer_pallas import (  # pylint: disable=g-import-not-at-top
            indexer_block_shared_topk_op,
            indexer_topk_cp_detached_op,
            indexer_topk_detached_op,
        )
        from torchtitan.experiments.tpu.kernels.sparse_mla_pallas import (  # pylint: disable=g-import-not-at-top
            sparse_mla_absorbed_joint,
            sparse_mla_absorbed_wuv_fp8,
            sparse_mla_block_shared_joint,
            sparse_mla_block_shared_wuv_fp8,
        )

        if with_loss:
          assert self.indexer_loss is not None
          denom = AuxLoss._step_denominator
          if denom is None:
            raise ValueError(
                "AuxLoss.set_step_denominator() must be called with the "
                "step's global valid-token count before the first forward."
            )
          q_idx_k = _ScaleGradByDenom.apply(q_idx, denom)
          k_idx_k = _ScaleGradByDenom.apply(k_idx_BS, denom)
          w_idx_k = _ScaleGradByDenom.apply(w_idx, denom)
          kl_scale = float(self.indexer_loss.coeff)
        else:
          q_idx_k, k_idx_k, w_idx_k = q_idx, k_idx_BS, w_idx
          kl_scale = 0.0

        # Prepare all detached/cast/contiguous indexer inputs OUTSIDE
        # ATTENTION_INDEXER_MASK so scan_body_policy saves strictly the
        # top-k indices (and lse_q for exact), never q_idx/k_idx/w_idx copies,
        # for both save_output_fp8=True and pure-BF16 save_output_fp8=False.
        qi_d = q_idx.detach().contiguous()
        ki_d = k_idx_BS.detach().contiguous()
        wi_d = w_idx.detach().float().contiguous()
        q_seg_d = q_seg_BT.detach().to(torch.int32).contiguous()
        k_seg_d = eff_k_seg.detach().to(torch.int32).contiguous()
        q_pos_d = eff_q_pos.detach().to(torch.int32).contiguous()
        k_pos_d = eff_k_pos.detach().to(torch.int32).contiguous()
        eff_bkv = (
            1024
            if kv_seq >= 8192 and kv_seq % 1024 == 0
            else min(512, kv_seq)
        )

        if block_size > 1:
          nb = q_seq // block_size
          bq = min(256, max(8, nb))
          with (
              torch.no_grad(),
              spmd.no_typecheck(),
              annotate_region(ATTENTION_INDEXER_MASK),
          ):
            topk_block = indexer_block_shared_topk_op(
                qi_d,
                ki_d,
                wi_d,
                q_seg_d,
                k_seg_d,
                q_pos_d,
                k_pos_d,
                int(self.indexer.topk),
                int(block_size),
                int(bq),
                int(eff_bkv),
                False,
            )
          if self.save_output_fp8 or self.save_output_bf16:
            w_uv_t = w_uv.type_as(q_abs)
            return sparse_mla_block_shared_wuv_fp8(
                q_abs,
                q_pe,
                c_kv_norm_BS,
                k_pe_BSR,
                w_uv_t,
                q_idx_k,
                k_idx_k,
                w_idx_k,
                topk_block,
                q_pos_d,
                q_seg_d,
                k_seg_d,
                scale=self.softmax_scale,
                block_size=block_size,
                kl_scale=kl_scale,
                seg=self.sparse_mla_seg,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
                scatter_key_tile=self.scatter_key_tile,
                bwd_mxu_fp8=self.bwd_mxu_fp8,
                save_bf16=self.save_output_bf16,
            )
          return sparse_mla_block_shared_joint(
              q_abs,
              q_pe,
              c_kv_norm_BS,
              k_pe_BSR,
              q_idx_k,
              k_idx_k,
              w_idx_k,
              topk_block,
              eff_q_pos,
              q_seg_BT,
              eff_k_seg,
              scale=self.softmax_scale,
              block_size=block_size,
              kl_scale=kl_scale,
              seg=self.sparse_mla_seg,
              scatter_key_tile=self.scatter_key_tile,
              bwd_mxu_fp8=self.bwd_mxu_fp8,
          )

        bq = min(256, q_seq)
        needs_cp_op = (
            q_seq != kv_seq
            or k_seg_BS is not None
            or q_pos_BT is not None
            or k_pos_BS is not None
        )
        with (
            torch.no_grad(),
            spmd.no_typecheck(),
            annotate_region(ATTENTION_INDEXER_MASK),
        ):
          if not needs_cp_op:
            topk_indices, lse_q = indexer_topk_detached_op(
                qi_d,
                ki_d,
                wi_d,
                q_seg_d,
                int(self.indexer.topk),
                int(bq),
                int(eff_bkv),
                8,
            )
          else:
            topk_indices, lse_q = indexer_topk_cp_detached_op(
                qi_d,
                ki_d,
                wi_d,
                q_seg_d,
                k_seg_d,
                q_pos_d,
                k_pos_d,
                int(self.indexer.topk),
                int(bq),
                int(eff_bkv),
                8,
                False,
            )
        if self.save_output_fp8 or self.save_output_bf16:
          w_uv_t = w_uv.type_as(q_abs)
          return sparse_mla_absorbed_wuv_fp8(
              q_abs,
              q_pe,
              c_kv_norm_BS,
              k_pe_BSR,
              w_uv_t,
              q_idx_k,
              k_idx_k,
              w_idx_k,
              topk_indices,
              lse_q,
              scale=self.softmax_scale,
              kl_scale=kl_scale,
              qb=self.sparse_mla_qb,
              seg=self.sparse_mla_seg,
              q_rope_cos=q_rope_cos,
              q_rope_sin=q_rope_sin,
              scatter_key_tile=self.scatter_key_tile,
              bwd_mxu_fp8=self.bwd_mxu_fp8,
              aligned_split_bwd=self.aligned_split_bwd,
              save_bf16=self.save_output_bf16,
          )
        return sparse_mla_absorbed_joint(
            q_abs,
            q_pe,
            c_kv_norm_BS,
            k_pe_BSR,
            q_idx_k,
            k_idx_k,
            w_idx_k,
            topk_indices,
            lse_q,
            scale=self.softmax_scale,
            kl_scale=kl_scale,
            qb=self.sparse_mla_qb,
            seg=self.sparse_mla_seg,
            scatter_key_tile=self.scatter_key_tile,
            bwd_mxu_fp8=self.bwd_mxu_fp8,
            aligned_split_bwd=self.aligned_split_bwd,
        )

      return self._absorbed_sparse_mla_reference(
          q_abs,
          q_pe,
          c_kv_norm_BS,
          k_pe_BSR,
          q_idx,
          k_idx_BS,
          w_idx,
          q_seg_BT,
          eff_k_seg,
          eff_q_pos,
          eff_k_pos,
          sparse=sparse,
          block_size=block_size,
          with_loss=with_loss,
      )

    with spmd.no_typecheck():
      if (
          (self.save_output_fp8 or self.save_output_bf16)
          and sparse
          and _use_tpu_pallas_ops(q_abs)
      ):
        o_tv = _run_core().reshape(num_tokens, -1)
      else:
        o_latent = _run_core()
        o_bshd = torch.einsum("bshc,hdc->bshd", o_latent, w_uv.type_as(o_latent))
        o_tv = o_bshd.reshape(num_tokens, -1)
    if x_type is not None:
      spmd.assert_type(o_tv, *x_type)
    return o_tv

  def _absorbed_sparse_mla_reference(
      self,
      q_abs: torch.Tensor,
      q_pe: torch.Tensor,
      c_kv_norm: torch.Tensor,
      k_pe: torch.Tensor,
      q_idx: torch.Tensor | None,
      k_idx: torch.Tensor | None,
      w_idx: torch.Tensor | None,
      q_seg: torch.Tensor,
      k_seg: torch.Tensor,
      q_pos: torch.Tensor,
      k_pos: torch.Tensor,
      *,
      sparse: bool = True,
      block_size: int,
      with_loss: bool,
  ) -> torch.Tensor:
    """CPU/reference fp32 implementation of Absorbed SparseMLA (+ Block-Shared + KL)."""
    b, t, h, _ = q_abs.shape
    s = c_kv_norm.shape[1]
    valid = (q_pos[:, :, None] >= k_pos[:, None, :]) & (
        q_seg[:, :, None] == k_seg[:, None, :]
    )
    if sparse:
      assert q_idx is not None and k_idx is not None and w_idx is not None
      idx_score = torch.einsum(
          "bthd,bsd->btsh", q_idx.float(), k_idx.float()
      ).relu()
      idx_score = torch.einsum("btsh,bth->bts", idx_score, w_idx.float())
      with torch.no_grad():
        if block_size > 1:
          nb = t // block_size
          q_pool = (
              q_idx.reshape(b, nb, block_size, q_idx.shape[2], -1)
              .float()
              .mean(dim=2)
              .to(q_idx.dtype)
              .float()
          )
          w_pool = w_idx.reshape(b, nb, block_size, -1).float().mean(dim=2)
          qp_max = q_pos.reshape(b, nb, block_size).max(dim=2).values
          qs_blk = q_seg.reshape(b, nb, block_size)
          qs_lo = qs_blk.min(dim=2).values
          qs_hi = qs_blk.max(dim=2).values
          blk_logits = torch.einsum("bnhd,bsd->bnhs", q_pool, k_idx.float()).relu()
          blk_score = (blk_logits * w_pool.unsqueeze(-1)).sum(dim=2)
          blk_valid = (
              (k_seg[:, None, :] >= qs_lo[:, :, None])
              & (k_seg[:, None, :] <= qs_hi[:, :, None])
              & (k_pos[:, None, :] <= qp_max[:, :, None])
          )
          f32_max = torch.finfo(torch.float32).max
          boost = (
              blk_valid
              & (qs_hi > qs_lo)[:, :, None]
              & (k_seg[:, None, :] > qs_lo[:, :, None])
          )
          blk_score = torch.where(boost, torch.full_like(blk_score, f32_max), blk_score)
          blk_keep = self.indexer.topk_mask(blk_score, blk_valid)
          keep = blk_keep.repeat_interleave(block_size, dim=1) & valid
        else:
          keep = self.indexer.topk_mask(idx_score, valid)
    else:
      idx_score = None
      keep = valid

    logits = (
        torch.einsum("bqhc,bkc->bhqk", q_abs.float(), c_kv_norm.float())
        + torch.einsum("bqhr,bkr->bhqk", q_pe.float(), k_pe.float())
    ) * self.softmax_scale
    mask_4d = keep.unsqueeze(1)
    logits = logits.masked_fill(~mask_4d, float("-inf"))
    lse = torch.logsumexp(logits, dim=-1)
    lse_safe = torch.where(torch.isfinite(lse), lse, 0.0)
    probs = torch.where(mask_4d, torch.exp(logits - lse_safe[..., None]), 0.0)
    o_latent = torch.einsum("bhqk,bkc->bqhc", probs, c_kv_norm.float()).type_as(q_abs)
    if with_loss and sparse:
      assert self.indexer_loss is not None
      assert idx_score is not None
      teacher = probs.detach().sum(dim=1)
      teacher = teacher / (teacher.sum(dim=-1, keepdim=True) + _KL_EPS)
      pred = idx_score.masked_fill(~keep, float("-inf")).softmax(dim=-1)
      kl_sum = (
          teacher * (torch.log(teacher + _KL_EPS) - torch.log(pred + _KL_EPS))
      ).sum()
      o_latent = self.indexer_loss.inject(kl_sum, carrier=o_latent)
    return o_latent


  def _mla_attention(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      attention_masks,
      positions: torch.Tensor | None,
      segment_ids: torch.Tensor | None,
      *,
      sparse: bool,
  ) -> torch.Tensor:
    """The MLA Splash kernel, under the top-k mask if ``sparse``; ``[B, S, H * v_head_dim]``."""
    # Imported here: the kernel module needs torch_tpu.
    from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
        mla_attention,
        pack_mask_bits,
    )

    q, kv, k_pe, cos, sin, segment_ids = mla_kernel_inputs(
        self, x, q_latent, attention_masks, positions, segment_ids
    )
    with_loss = sparse and self._indexer_loss_on()
    mask_bits = None
    lse_q = None
    if sparse:
      if self.use_pallas_mask_bits_indexer or (with_loss and self.use_pallas_kl_bwd):
        q_idx, k_idx, w_idx = self.indexer(x, q_latent, positions)
        use_fused_mb = False
        if self.use_pallas_mask_bits_indexer:
          from torchtitan.experiments.tpu.kernels.indexer_mask_bits_pallas import (  # pylint: disable=g-import-not-at-top
              MAX_SUPPORTED_SEQ_LEN,
              indexer_mask_bits_detached_op,
          )

          seq_len = q_idx.shape[1]
          head_dim = q_idx.shape[-1]
          if (
              seq_len <= MAX_SUPPORTED_SEQ_LEN
              and seq_len % 128 == 0
              and head_dim % 128 == 0
          ):
            use_fused_mb = True
          else:
            logger.warning(
                "use_pallas_mask_bits_indexer=True unsupported for S=%d, D=%d "
                "(requires S <= %d, S %% 128 == 0, D %% 128 == 0); falling back "
                "to XLA bit-search.",
                seq_len,
                head_dim,
                MAX_SUPPORTED_SEQ_LEN,
            )
        if use_fused_mb:
          # Prepare detached inputs outside ATTENTION_INDEXER_MASK so
          # scan_body_policy / select_indexer_mask save strictly (mask_bits, lse_q).
          qi_c = q_idx.detach().contiguous()
          ki_c = k_idx.detach().contiguous()
          wi_c = w_idx.detach().float().contiguous()
          if segment_ids is None:
            seg_c = torch.zeros(
                (q_idx.shape[0], q_idx.shape[1]),
                dtype=torch.int32,
                device=q_idx.device,
            )
          else:
            seg_c = segment_ids.detach().to(torch.int32).contiguous()
          with (
              torch.no_grad(),
              spmd.no_typecheck(),
              annotate_region(ATTENTION_INDEXER_MASK),
          ):
            mask_bits, lse_q_raw = indexer_mask_bits_detached_op(
                qi_c, ki_c, wi_c, seg_c, int(self.indexer.topk)
            )
          lse_q = lse_q_raw if (with_loss and self.use_pallas_kl_bwd) else None
        else:
          score = index_scores(q_idx, k_idx, w_idx)
          allowed = allowed_keys(score.shape[-1], segment_ids, score.device)
          mask = self.indexer.topk_mask(score, allowed)
          if with_loss and self.use_pallas_kl_bwd:
            with torch.no_grad():
              lse_q_raw = (
                  score.float().masked_fill(~mask, float("-inf")).logsumexp(dim=-1)
              )
          with annotate_region(ATTENTION_INDEXER_MASK):
            mask_bits = pack_mask_bits(mask)
            if with_loss and self.use_pallas_kl_bwd:
              lse_q = lse_q_raw.clone()
      else:
        mask_bits, score, allowed, mask = self._topk_mask_bits(
            x, q_latent, positions, segment_ids
        )
    if with_loss and self.use_pallas_kl_bwd:
      with spmd.no_typecheck():
        return self._mla_pallas_kl(
            q, kv, k_pe, cos, sin, segment_ids, mask_bits,
            q_idx, k_idx, w_idx, lse_q,
        )
    # Only the sparse stage normalizes over the kernel's top-k keys.
    return_lse = with_loss and self.indexer_loss.sparse
    # The Pallas op has no spmd_types rule: run it unchecked, as
    # TpuMLAAttention.forward does.
    with spmd.no_typecheck():
      output = mla_attention(
          q, kv, k_pe, cos, sin, segment_ids, scale=self.softmax_scale,
          mask_bits=mask_bits,
          save_output_fp8=self.save_output_fp8,
          fused_output_quant=self.fused_output_quant,
          return_lse=return_lse,
      )
      if not with_loss:
        return output
      output, lse = output if return_lse else (output, None)
      q_heads, k_heads = self._mla_heads(q, kv, k_pe, cos, sin)
    kl_sum = self.indexer_loss.per_query_sum(
        score, q_heads, k_heads, self.softmax_scale, allowed, mask, lse
    )
    return self.indexer_loss.inject(kl_sum, carrier=output)

  def _mla_pallas_kl(
      self,
      q: torch.Tensor,
      kv: torch.Tensor,
      k_pe: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
      segment_ids: torch.Tensor,
      mask_bits: torch.Tensor | None,
      q_idx: torch.Tensor,
      k_idx: torch.Tensor,
      w_idx: torch.Tensor,
      lse_q: torch.Tensor,
  ) -> torch.Tensor:
    """MLA Splash + fused-teacher 2D Pallas Indexer KL backward."""
    from torchtitan.experiments.tpu.kernels.indexer_kl_bwd_2d_pallas import (  # pylint: disable=g-import-not-at-top
        mla_sparse_expanded_joint,
    )

    assert self.indexer_loss is not None
    denom = AuxLoss._step_denominator
    if denom is None:
      raise ValueError(
          "AuxLoss.set_step_denominator() must be called with the "
          "step's global valid-token count before the first forward."
      )
    q_idx_s = _ScaleGradByDenom.apply(q_idx, denom)
    k_idx_s = _ScaleGradByDenom.apply(k_idx, denom)
    w_idx_s = _ScaleGradByDenom.apply(w_idx, denom)
    return mla_sparse_expanded_joint(
        q, kv, k_pe, cos, sin, segment_ids, mask_bits,
        q_idx_s, k_idx_s, w_idx_s, lse_q,
        scale=self.softmax_scale,
        kl_scale=float(self.indexer_loss.coeff),
        save_output_fp8=self.save_output_fp8,
        fused_output_quant=self.fused_output_quant,
    )

  def _topk_mask_bits(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      positions: torch.Tensor | None,
      segment_ids: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The top-k mask packed for the MLA kernel: ``(mask_bits, score, allowed, mask)``.

    ``score``, ``allowed`` and ``mask`` (``[B, S, S]``) are what
    ``IndexerLoss`` reads; a fused indexer kernel that emits ``mask_bits``
    directly would replace this method.
    """
    # Imported here: the kernel module needs torch_tpu.
    from torchtitan.experiments.tpu.kernels.mla_attention import (  # pylint: disable=g-import-not-at-top
        pack_mask_bits,
    )

    score = index_scores(*self.indexer(x, q_latent, positions))
    allowed = allowed_keys(score.shape[-1], segment_ids, score.device)
    mask = self.indexer.topk_mask(score, allowed)
    # `compile.save_regions attention.indexer_mask` keeps these bits for the
    # backward, which then does not recompute the indexer.
    with annotate_region(ATTENTION_INDEXER_MASK):
      mask_bits = pack_mask_bits(mask)
    return mask_bits, score, allowed, mask

  def _mla_heads(
      self,
      q: torch.Tensor,
      kv: torch.Tensor,
      k_pe: torch.Tensor,
      cos: torch.Tensor,
      sin: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Roped per-head ``(q, k)`` ``[B, S, H, qk_head_dim]`` from ``mla_attention``'s inputs.

    The q and k the kernel attends with: q_pe roped with the pair tables
    (``mla_splash.mla_reference``), and k = ``[k_nope | k_pe]`` with k_pe
    shared by every head.
    """
    batch, seq, _ = q.shape
    heads = kv.shape[-1] // (self.qk_nope_head_dim + self.v_head_dim)
    q_nope, q_pe = q.view(batch, seq, heads, self.qk_head_dim).split(
        [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )
    pair_swapped = q_pe.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)
    q_pe = q_pe * cos[:, :, None] + pair_swapped * sin[:, :, None]
    k_nope = kv.view(batch, seq, heads, -1)[..., : self.qk_nope_head_dim]
    k_pe = k_pe[:, :, None].expand(-1, -1, heads, -1)
    return (
        torch.cat([q_nope, q_pe.to(q_nope.dtype)], dim=-1),
        torch.cat([k_nope, k_pe], dim=-1),
    )

  def _sparse_attention(
      self,
      x: torch.Tensor,
      q_latent: torch.Tensor,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      positions: torch.Tensor | None,
      segment_ids: torch.Tensor | None,
  ) -> torch.Tensor:
    """Attention over each query's top-k keys; ``[T, H, v_head_dim]``."""
    if segment_ids is None and positions is not None:
      segment_ids = segment_ids_from_positions(positions)
    score = index_scores(*self.indexer(x, q_latent, positions))
    if segment_ids is not None:
      segment_ids = _split_sequences(segment_ids, flat_ndim=1)
    allowed = allowed_keys(score.shape[-1], segment_ids, score.device)
    mask = self.indexer.topk_mask(score, allowed)
    q, k, v = (_split_sequences(t, flat_ndim=3) for t in (q, k, v))
    output = masked_attention(q, k, v, mask, self.softmax_scale)
    if self._indexer_loss_on():
      kl_sum = self.indexer_loss.per_query_sum(
          score, q, k, self.softmax_scale, allowed, mask
      )
      output = self.indexer_loss.inject(kl_sum, carrier=output)
    return output.flatten(0, 1)


@register_tpu_cp_validator
def validate_v32_context_parallel(model: Any, parallelism: Any) -> None:
  """Rejects CP unless DeepSeekV32Attention uses ``sparse_attention='absorbed'``."""
  if parallelism.context_parallel_degree > 1 and any(
      cfg.sparse_attention != "absorbed"
      for _, cfg, _, _ in model.traverse(DeepSeekV32Attention.Config)
  ):
    raise NotImplementedError(
        "DeepSeekV32Attention supports context parallelism only with "
        "sparse_attention='absorbed' (its 'reference' and 'mla' modes score "
        "only each rank's local keys). Set sparse_attention='absorbed' or "
        "parallelism.context_parallel_degree=1.")
