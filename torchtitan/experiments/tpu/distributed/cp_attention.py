"""Context parallelism (Ulysses and Load-Balanced KV All-Gather) for the TPU lane.

As on GPU, a recipe turns CP on explicitly: it sets
``parallelism.context_parallel_degree`` and the load balancer, then applies
core ``ContextParallelTransform`` with one of the TPU CP inner attentions
below (see ``qwen3/config_registry.py``). Two strategies are provided:

1. ``all_gather`` (MaxText-style load-balanced KV All-Gather): Inputs
   are reordered into head-tail load-balanced order
   (`[0, 2*cp-1, 1, 2*cp-2, ...]`) and sharded along the sequence dimension.
   Each attention layer keeps ``Q`` sharded (`S / cp` tokens, all ``H``
   heads), all-gathers ``K`` and ``V`` to the full sequence ``S`` (with fp32
   reduce-scatter in backward), reorders ``K`` and ``V`` back to contiguous
   order, and runs SplashAttention with its causal / local mask in head-tail
   ``Q`` order (`q_seq_shards=cp`). A kernel must be plugged in on TPU (see
   ``KVAllGatherCPInnerAttention.forward``).
2. ``ulysses``: Each attention layer all-to-alls q/k/v from token-sharded to
   head-sharded, runs full-sequence attention on ``H / cp`` heads, then
   all-to-alls the output back. When ``n_kv_heads < cp`` and
   ``cp % n_kv_heads == 0``, KV heads are repeated before the all-to-all.

Tensor suffixes: ``T`` tokens, ``H`` heads, ``K`` qk head dim, ``V`` v head dim.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
import math
import sys
from typing import Any, Literal

# pyformat: disable
# Import torch before spmd_types to avoid circular import with torch_tpu.
import torch
import spmd_types as spmd
# pyformat: enable
import torch.distributed._functional_collectives as funcol
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torchtitan.config import TORCH_DTYPE_MAP
from torchtitan.distributed import fsdp as fsdp_mod
from torchtitan.distributed.context_parallel import (
    _cp_shard_dims,
    HeadTailCPLoadBalancer,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.experiments.tpu.components.attention import (
    ScaledDotProductInnerAttention,
    segment_ids_from_positions,
)
from torchtitan.experiments.tpu.distributed.headtail import headtail_chunk_order
from torchtitan.experiments.tpu.components.unflatten_shim import get_unflatten_seq_len
from torchtitan.models.common.attention import (
    Attention as BaseAttention,
    VarlenInnerAttention,
)
from torchtitan.models.common.attention.mla import MLAAttention


def prepare_context_parallel_input(
    input_dict: dict,
    input_shardings: dict | None,
    cp_mesh,
    load_balancer_type: str | None = "headtail",
    ptrr_mask_key: str | None = None,
) -> dict:
  """Shard named tensors for Context Parallel (TPU CP helper)."""
  del ptrr_mask_key
  from torchtitan.distributed.context_parallel import cp_shard as _cp_shard

  if input_shardings is not None:
    shard_dims = _cp_shard_dims(input_shardings)
  else:
    shard_dims = {"input": 0, "labels": 0, "positions": 0}
  named = {k: v for k, v in input_dict.items() if isinstance(v, torch.Tensor)}
  shard_names = [n for n in shard_dims if n in named]
  if not shard_names:
    return input_dict
  buffers = tuple(named[n] for n in shard_names)
  seq_dims = tuple(shard_dims[n] for n in shard_names)
  sharded_buffers, _ = _cp_shard(
      cp_mesh,
      buffers,
      None,
      load_balancer_type,
      input_seq_dims=seq_dims,
  )
  for n, buf in zip(shard_names, sharded_buffers):
    input_dict[n] = buf
  return input_dict
from torchtitan.models.common.attention.cp_attention import CPInnerAttention

logger = logging.getLogger(__name__)

__all__ = [
    "UlyssesCPInnerAttention",
    "UlyssesCPScaledDotProductInnerAttention",
    "UlyssesCPVarlenInnerAttention",
    "KVAllGatherCPInnerAttention",
    "KVAllGatherCPScaledDotProductInnerAttention",
    "KVAllGatherCPVarlenInnerAttention",
    "cp_all_gather",
    "cp_all_gather_with_grad",
    "cp_all_to_all",
    "cp_rank_tensor",
    "init_cp_rank_buffer",
    "module_cp_group",
    "module_cp_rank",
    "register_cp_rank_buffer",
    "cp_reduce_scatter",
    "register_tpu_cp_inner_attention",
    "register_tpu_cp_reverter",
    "register_tpu_cp_validator",
    "reorder_sequence",
    "save_cp_mesh",
    "tpu_cp_inner_attention",
    "tpu_cp_load_balancer",
    "validate_tpu_context_parallel",
    "revert_tpu_context_parallel",
    "install_tpu_cp_patches",
]

_TOKEN_DIM = 0
_HEAD_DIM = 1

# Per-(device, rank) cache for the local CP rank tensor (shape (1,), int32),
# populated during cp_shard / eager setup so torch.compile lifts it as a dynamic
# graph input instead of baking a constant rank into the traced graph.
_CP_RANK_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
# Keys whose cache miss while tracing was already logged.
_CP_RANK_MISS_WARNED: set[tuple[torch.device, int]] = set()


def _normalize_cp_device(device: torch.device | str) -> torch.device:
  """Returns a canonical ``torch.device`` for ``_CP_RANK_CACHE`` keys.

  ``_cache_cp_rank_for_mesh`` (from ``cp_shard``), ``init_weights`` and
  ``cp_rank_tensor`` (KV all-gather attention, head-parallel GatedDeltaNet)
  receive the device from different sources (mesh ``device_type``,
  ``buffer_device``, the activations' device). Normalizing ``cpu:0`` -> ``cpu``
  and filling in a missing accelerator index from the active device module's
  ``current_device()`` (or 0) keeps all three on the same cache key.
  """
  dev = torch.device(device)
  if dev.type == "cpu":
    return torch.device("cpu")
  if dev.index is not None:
    return dev
  dev_mod = getattr(torch, dev.type, None)
  idx = 0
  if dev_mod is not None and hasattr(dev_mod, "current_device"):
    try:
      idx = int(dev_mod.current_device())
    except Exception:  # pylint: disable=broad-exception-caught
      idx = 0
  return torch.device(dev.type, idx)


def _cache_cp_rank_for_mesh(cp_mesh: DeviceMesh) -> None:
  dev = _normalize_cp_device(cp_mesh.device_type)
  r = int(cp_mesh.get_local_rank())
  key = (dev, r)
  if key not in _CP_RANK_CACHE:
    _CP_RANK_CACHE[key] = torch.tensor([r], dtype=torch.int32, device=dev)


def cp_rank_tensor(device: torch.device | str, group: Any) -> torch.Tensor:
  """This rank's index in the CP ``group`` as a ``(1,)`` int32 tensor.

  The fallback of ``module_cp_rank`` for modules whose CP-rank buffer is not
  filled. Under ``torch.compile`` the tensor cached by ``cp_shard`` (or by an
  earlier eager call) becomes a graph input; the graph trainer's trace records
  it as a constant, which is why the CP modules carry a buffer instead.

  Args:
    device: The device the tensor lives on.
    group: The CP process group.

  Returns:
    The cached rank tensor (cached now on an eager miss). While tracing or
    compiling, a miss returns an uncached tensor that the graph records as a
    constant.
  """
  r = int(group.rank())
  dev = _normalize_cp_device(device)
  key = (dev, r)
  cached = _CP_RANK_CACHE.get(key)
  if cached is not None:
    return cached
  if torch.compiler.is_dynamo_compiling():
    # No logging here: Dynamo cannot trace a logger call under fullgraph.
    return torch.tensor([r], dtype=torch.int32, device=dev)
  if _tracing() and key not in _CP_RANK_MISS_WARNED:
    # Non-strict tracing (e.g. the graph trainer's export) runs this Python
    # code as is: the rank becomes a constant of the traced graph.
    _CP_RANK_MISS_WARNED.add(key)
    logger.warning(
        "CP rank cache miss while tracing for key=%s; baking rank %d into the"
        " graph. Shard the inputs with the CP inner attention's cp_shard"
        " before tracing.",
        key,
        r,
    )
  t = torch.tensor([r], dtype=torch.int32, device=dev)
  if not _tracing():
    _CP_RANK_CACHE[key] = t
  return t


_CP_RANK_BUFFER = "_cp_rank"


def save_cp_mesh(module: torch.nn.Module, parallelism_context: Any) -> None:
  """Saves the CP mesh on ``module``, for ``module_cp_group`` and its rank.

  Called from ``parallelize`` when CP is on. ``spmd_mesh_group`` cannot find
  the ``cp`` axis everywhere the module runs: the trainers run
  ``init_weights`` before entering the SPMD context, and a scan with expert
  parallelism runs its body under the EP sparse mesh, which has no ``cp``
  axis (``_scan_spmd_mesh_window`` in graph_trainer/layer_stack.py).
  """
  get_mesh = getattr(parallelism_context, "get_optional_mesh", None)
  module._cp_rank_mesh = get_mesh("cp") if callable(get_mesh) else None


def register_cp_rank_buffer(
    module: torch.nn.Module, parallelism_context: Any
) -> None:
  """Registers ``module``'s CP-rank buffer (non-persistent, ``(1,)`` int32).

  Called from ``parallelize`` (after the states are distributed, as
  ``TpuRoutedExperts`` does for its EP rank) when CP is on; ``init_states``
  then fills it (``init_cp_rank_buffer``). Rank-dependent selections
  (``index_select`` with the rank) read it through ``module_cp_rank``. As a
  buffer it is a graph input under both ``torch.compile`` and the graph
  trainer's ``make_fx`` trace, which lifts parameters and buffers but records
  other captured tensors as constants: every CP rank runs the same program.

  Also saves the CP mesh on ``module`` (``save_cp_mesh``).
  """
  if not parallelism_context.cp_enabled:
    return
  save_cp_mesh(module, parallelism_context)
  module.register_buffer(
      _CP_RANK_BUFFER, torch.zeros(1, dtype=torch.int32), persistent=False
  )
  module._cp_rank_ready = False


def _module_cp_rank_index(module: torch.nn.Module) -> int | None:
  """This rank's CP index from the saved CP mesh or the active SPMD mesh."""
  mesh = getattr(module, "_cp_rank_mesh", None)
  if mesh is not None:
    return int(mesh.get_local_rank())
  group = spmd_mesh_group(MeshAxisName.CP)
  return None if group is None else int(group.rank())


def module_cp_group(module: torch.nn.Module) -> Any:
  """``module``'s CP group, from its saved CP mesh or the active SPMD mesh.

  The saved mesh wins whenever there is one, so a CP layer runs its CP
  collectives even where no SPMD mesh has a ``cp`` axis (the scan body under
  EP). ``None`` for a CP group of one, as ``spmd_mesh_group``.
  """
  mesh = getattr(module, "_cp_rank_mesh", None)
  if mesh is None:
    return spmd_mesh_group(MeshAxisName.CP)
  group = mesh.get_group()
  return group if group.size() > 1 else None


def init_cp_rank_buffer(
    module: torch.nn.Module, buffer_device: torch.device | str | None
) -> None:
  """Fills ``module``'s CP-rank buffer.

  ``buffer_device`` is ``None`` unless the states live on CPU (CPU offload,
  seed checkpoint); the buffer has then already been moved to its device by
  ``to_empty``, so it is refilled where it is. A meta buffer stays unfilled.
  """
  if _CP_RANK_BUFFER not in module._buffers:
    return
  device = (
      buffer_device
      if buffer_device is not None
      else module._buffers[_CP_RANK_BUFFER].device
  )
  if torch.device(device).type == "meta":
    return
  rank = _module_cp_rank_index(module)
  if rank is None:
    return
  setattr(
      module,
      _CP_RANK_BUFFER,
      torch.tensor(
          [rank], dtype=torch.int32, device=_normalize_cp_device(device)
      ),
  )
  module._cp_rank_ready = True


def module_cp_rank(
    module: torch.nn.Module, device: torch.device | str, group: Any
) -> torch.Tensor:
  """``module``'s CP-rank buffer, or ``cp_rank_tensor`` if it is not filled."""
  if getattr(module, "_cp_rank_ready", False):
    return getattr(module, _CP_RANK_BUFFER)
  return cp_rank_tensor(device, group)


def _type_checking() -> bool:
  return spmd.is_type_checking()


def _tracing() -> bool:
  # spmd.redistribute is an autograd.Function around dist.* collectives,
  # which Dynamo skips; use traceable functional collectives instead.
  return (
      torch.compiler.is_compiling() or torch.compiler._is_non_strict_tracing()
  )


def _wait(x: torch.Tensor) -> torch.Tensor:
  """Waits on a functional collective's result exactly once.

  While tracing, funcol already applies ``wait_tensor`` to its result, and
  TorchTPU's split compiler requires every ``wait_tensor`` to consume a
  collective, so a second wait fails to compile. In eager mode funcol returns
  an ``AsyncCollectiveTensor`` that still needs its one wait.
  """
  if isinstance(x, funcol.AsyncCollectiveTensor):
    return x.wait()
  return x


def _all_to_all(
    x: torch.Tensor, group: Any, *, src_dim: int, dst_dim: int
) -> torch.Tensor:
  """Reshards ``x`` from ``S(src_dim)`` to ``S(dst_dim)`` over ``group``."""
  if not _tracing():
    return spmd.redistribute(x, group, src=spmd.S(src_dim), dst=spmd.S(dst_dim))
  n = group.size()
  shape = list(x.shape)
  if shape[dst_dim] % n:
    raise ValueError(
        f"dim {dst_dim} (size {shape[dst_dim]}) is not divisible by cp={n}."
    )
  # [.., D, ..] -> [n, .., D / n, ..]: chunk i goes to rank i.
  chunked = shape[:dst_dim] + [n, shape[dst_dim] // n] + shape[dst_dim + 1 :]
  x = x.reshape(chunked).movedim(dst_dim, 0).contiguous()
  x = _wait(funcol.all_to_all_single(x, None, None, group))
  # [n, ..] -> concatenate the received chunks along src_dim.
  out_shape = list(shape)
  out_shape[dst_dim] //= n
  out_shape[src_dim] *= n
  return x.movedim(0, src_dim).reshape(out_shape)


class _AllGatherKV(torch.autograd.Function):
  """Traceable All-Gather in forward and dtype-controlled Reduce-Scatter in backward."""

  @staticmethod
  def forward(
      ctx,
      x: torch.Tensor,
      group: Any,
      seq_dim: int,
      reduce_dtype: torch.dtype,
  ) -> torch.Tensor:
    ctx.group = group
    ctx.seq_dim = seq_dim
    ctx.reduce_dtype = reduce_dtype
    ctx.orig_dtype = x.dtype
    return _wait(funcol.all_gather_tensor(x, seq_dim, group))

  @staticmethod
  def backward(ctx, grad_out: torch.Tensor):
    g = grad_out.to(ctx.reduce_dtype)
    g = _wait(funcol.reduce_scatter_tensor(g, "sum", ctx.seq_dim, ctx.group))
    return g.to(ctx.orig_dtype), None, None, None


def _all_gather_kv(
    x: torch.Tensor,
    group: Any,
    *,
    seq_dim: int = _TOKEN_DIM,
    reduce_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """All-gathers ``x`` from ``S(seq_dim)`` to ``R`` with ``reduce_dtype`` backward RS."""
  if not _tracing():
    return spmd.redistribute(
        x,
        group,
        src=spmd.S(seq_dim),
        dst=spmd.R,
        backward_options={"op_dtype": reduce_dtype},
    )
  return _AllGatherKV.apply(x, group, seq_dim, reduce_dtype)


def cp_all_to_all(
    x: torch.Tensor, group: Any, *, src_dim: int, dst_dim: int
) -> torch.Tensor:
  """Reshards ``x`` from ``S(src_dim)`` to ``S(dst_dim)`` over the CP ``group``.

  Differentiable (the backward is the reverse all-to-all), eager
  (``spmd.redistribute``) or traced (functional collectives). The received
  chunks are concatenated along ``src_dim`` in rank order.
  """
  return _all_to_all(x, group, src_dim=src_dim, dst_dim=dst_dim)


@spmd.no_typecheck()
def cp_all_gather(x: torch.Tensor, group: Any, *, dim: int = 0) -> torch.Tensor:
  """All-gathers ``x`` along ``dim`` over the CP ``group``, in rank order.

  Forward only, for metadata such as ``positions``: the traced collective has
  no gradient, so ``x`` must not require one.

  Raises:
    ValueError: If ``x`` requires a gradient.
  """
  if x.requires_grad:
    raise ValueError(
        "cp_all_gather is forward-only; for activations use"
        " cp_all_gather_with_grad or cp_all_to_all."
    )
  if _tracing():
    return _wait(funcol.all_gather_tensor(x, dim, group))
  return spmd.redistribute(x, group, src=spmd.S(dim), dst=spmd.R)


def cp_all_gather_with_grad(
    x: torch.Tensor,
    group: Any,
    *,
    dim: int = _TOKEN_DIM,
    reduce_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """All-gathers activations ``x`` along ``dim`` over the CP ``group``.

  Differentiable: the backward reduce-scatters the gradient in
  ``reduce_dtype``, as KV all-gather CP does for K and V.
  """
  return _all_gather_kv(x, group, seq_dim=dim, reduce_dtype=reduce_dtype)


class _ReduceScatterSum(torch.autograd.Function):
  """Reduce-scatter (sum) in forward, all-gather in backward."""

  @staticmethod
  def forward(
      ctx,
      x: torch.Tensor,
      group: Any,
      dim: int,
      reduce_dtype: torch.dtype,
  ) -> torch.Tensor:
    ctx.group = group
    ctx.dim = dim
    ctx.set_materialize_grads(False)
    out = _wait(
        funcol.reduce_scatter_tensor(
            x.to(reduce_dtype).contiguous(), "sum", dim, group
        )
    )
    return out.to(x.dtype)

  @staticmethod
  @spmd.no_typecheck()
  def backward(ctx, grad_out: torch.Tensor | None):
    if grad_out is None:
      return None, None, None, None
    grad = _wait(
        funcol.all_gather_tensor(grad_out.contiguous(), ctx.dim, ctx.group)
    )
    return grad, None, None, None


@spmd.no_typecheck()
def cp_reduce_scatter(
    x: torch.Tensor,
    group: Any,
    *,
    dim: int = _TOKEN_DIM,
    reduce_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
  """Sums per-rank partial ``x`` over the CP ``group`` and scatters ``dim``.

  Each rank gets its ``1 / cp`` slice of ``dim`` (rank order), summed in
  ``reduce_dtype`` and cast back to ``x.dtype``. Differentiable: the backward
  all-gathers the gradient. Uses functional collectives in eager and traced
  mode (no spmd_types typing: ``x`` holds per-rank partial sums that the
  callers do not annotate), and the caller re-asserts the output's SPMD type.
  """
  return _ReduceScatterSum.apply(x, group, dim, reduce_dtype)


def reorder_sequence(
    tensor: torch.Tensor,
    cp_size: int,
    seq_dim: int = 1,
    to_contiguous: bool = False,
) -> torch.Tensor:
  """Reorders ``tensor`` along ``seq_dim`` between contiguous and head-tail CP order.

  Matches MaxText's ``reorder_sequence`` (``maxtext/utils/max_utils.py``):
  splits the sequence into ``2 * cp_size`` chunks and pairs chunk ``i`` from
  the front with chunk ``2 * cp_size - 1 - i`` from the back so each rank's
  ``S / cp_size`` shard has identical causal attention work.
  """
  if cp_size <= 1:
    return tensor
  seq_len = tensor.shape[seq_dim]
  if seq_len % (2 * cp_size) != 0:
    raise ValueError(
        f"Sequence length ({seq_len}) must be divisible by"
        f" 2 * cp_size ({2 * cp_size})."
    )
  chunk_size = seq_len // (2 * cp_size)
  orig_shape = list(tensor.shape)
  new_shape = (
      orig_shape[:seq_dim]
      + [2 * cp_size, chunk_size]
      + orig_shape[seq_dim + 1 :]
  )
  reshaped = tensor.reshape(new_shape)
  indices = headtail_chunk_order(cp_size)
  if to_contiguous:
    # Inverse permutation: the head-tail index of each contiguous chunk.
    indices = sorted(range(2 * cp_size), key=indices.__getitem__)
  idx_tensor = torch.tensor(indices, dtype=torch.long, device=tensor.device)
  reordered = torch.index_select(reshaped, seq_dim, idx_tensor)
  return reordered.reshape(orig_shape)


def _repeat_kv_heads(x: torch.Tensor, cp: int) -> torch.Tensor:
  """Repeats KV heads so that each of the ``cp`` head shards gets one.

  Needed when ``n_kv_heads < cp``, e.g. Qwen3.5-397B (2 KV heads) at cp=4.
  The result keeps the token sharding of ``x``.
  """
  n_kv = x.shape[_HEAD_DIM]
  if n_kv >= cp:
    return x
  if cp % n_kv:
    raise ValueError(f"cp ({cp}) must be a multiple of n_kv_heads ({n_kv}).")
  with spmd.no_typecheck():
    out = x.repeat_interleave(cp // n_kv, dim=_HEAD_DIM)
  if _type_checking():
    spmd.assert_type(out, spmd.get_local_type(x), spmd.get_partition_spec(x))
  return out


_orig_segment_ids_from_positions = segment_ids_from_positions


def _cp_segment_ids_from_positions(positions: torch.Tensor) -> torch.Tensor:
  """Returns precomputed full-sequence ``segment_ids`` when sharded by ``cp_shard``."""
  full_seg = getattr(positions, "_cp_full_segment_ids", None)
  if full_seg is not None:
    return full_seg
  return _orig_segment_ids_from_positions(positions)


def _patch_segment_ids_from_positions() -> None:
  """Patches ``Decoder`` to reuse full-sequence ``segment_ids`` from ``cp_shard``."""
  from torchtitan.models.common import decoder as decoder_mod  # pylint: disable=g-import-not-at-top

  decoder_mod.segment_ids_from_positions = _cp_segment_ids_from_positions
  for name, mod in list(sys.modules.items()):
    if (
        name.startswith("torchtitan.")
        and name != __name__
        and vars(mod).get("segment_ids_from_positions")
        is _orig_segment_ids_from_positions
    ):
      mod.segment_ids_from_positions = _cp_segment_ids_from_positions


@spmd.no_typecheck()
def _full_sequence_segment_ids(
    positions: torch.Tensor, group: Any
) -> torch.Tensor:
  """Fallback packed-document ``segment_ids`` when ``cp_shard`` was not used."""
  return _orig_segment_ids_from_positions(
      cp_all_gather(positions, group, dim=_TOKEN_DIM)
  )


class _TPUCPInnerAttention(CPInnerAttention):
  """Shared base for TPU CP inner attentions with pluggable local attention."""

  _local_attn_override: Callable[..., torch.Tensor] | None = None

  @staticmethod
  def prepare_cp_metadata(
      attention_metadata: Any, *, permutation: torch.Tensor | None
  ) -> Any:
    del permutation
    return attention_metadata

  # TODO: Replace set_local_attention (runtime kernel injection) with
  # first-class Splash/Tokamax InnerAttention configs with a CP counterparts
  # registered via ContextParallelTransform(inner_attention_map=...), once the
  # fork syncs to the upstream API.
  def set_local_attention(
      self, local_attn: Callable[..., torch.Tensor] | None
  ) -> None:
    """Replaces the local attention kernel, e.g. with TPU splash attention."""
    object.__setattr__(self, "_local_attn_override", local_attn)

  def extra_repr(self) -> str:
    return f"local_attention={self._local_attn_override!r}"


class UlyssesCPInnerAttention(_TPUCPInnerAttention):
  """Ulysses (all-to-all) CP mixin for any single-device inner attention."""

  def __init__(self, config: Any) -> None:
    super().__init__(config)  # pyrefly: ignore[bad-argument-count]
    # A full-sequence attention kernel, plugged in with set_local_attention;
    # None runs the wrapped inner attention (local_forward).
    self.set_local_attention(None)

  @classmethod
  def cp_shard(
      cls,
      input_dict: dict[str, Any],
      input_shardings: dict[str, Any] | None,
      cp_mesh: Any,
      load_balancer_type: str | None,
      ptrr_mask_key: str | None,
  ) -> dict[str, Any]:
    # Attention sees the full sequence, so masks stay unsharded, and there is
    # no per-rank causal imbalance to load-balance. Precompute full-sequence
    # segment_ids once per step before sharding positions so Decoder.forward
    # can thread them into every layer without per-layer positions all-gathers.
    # Cache the CP rank tensor before tracing for head-parallel layers that
    # select their rank's heads (e.g. Qwen3.5's GatedDeltaNet).
    _cache_cp_rank_for_mesh(cp_mesh)
    _patch_segment_ids_from_positions()
    raw_positions = input_dict.get("positions")
    full_segment_ids = (
        _orig_segment_ids_from_positions(raw_positions)
        if isinstance(raw_positions, torch.Tensor)
        else None
    )
    attention_masks = input_dict.pop("attention_masks", None)
    prepare_context_parallel_input(
        input_dict, input_shardings, cp_mesh, None, None
    )
    if full_segment_ids is not None and isinstance(
        input_dict.get("positions"), torch.Tensor
    ):
      input_dict["positions"]._cp_full_segment_ids = full_segment_ids
    if attention_masks is not None:
      input_dict["attention_masks"] = attention_masks
    return input_dict

  def _parallelize(self, parallelism_context: Any) -> None:
    super()._parallelize(parallelism_context)  # pyrefly: ignore[missing-attribute]
    if parallelism_context.cp_enabled:
      save_cp_mesh(self, parallelism_context)

  def local_forward(self, q_THK, k_THK, v_THV, **kwargs) -> torch.Tensor:
    """The wrapped single-device inner attention."""
    if isinstance(self, ScaledDotProductInnerAttention) and (
        getattr(self, "sliding_window_size", None) is not None
    ):
      # F.scaled_dot_product_attention only masks causally.
      raise NotImplementedError(
          "Ulysses CP over SDPA does not support sliding windows without an"
          " attention kernel; plug in the Splash kernel with"
          " set_local_attention (splash_attention_kernel."
          "use_splash_attention_kernel=True)."
      )
    return super().forward(  # pyrefly: ignore[missing-attribute]
        q_THK, k_THK, v_THV, **kwargs
    )

  def forward(
      self,
      q_THK: torch.Tensor,
      k_THK: torch.Tensor,
      v_THV: torch.Tensor,
      **kwargs,
  ) -> torch.Tensor:
    # Only the plain Varlen attention applies an LSE epilogue: SDPA and the
    # TPU kernels would drop it.
    if kwargs.get("out_transform") is not None and (
        self._local_attn_override is not None
        or not isinstance(self, VarlenInnerAttention)
    ):
      raise NotImplementedError(
          "Ulysses CP supports out_transform only with VarlenInnerAttention"
          " and no attention kernel plugged in."
      )
    group = module_cp_group(self)
    if group is None:
      raise RuntimeError("CP attention requires an active CP mesh axis.")
    cp = group.size()
    k_THK, v_THV = _repeat_kv_heads(k_THK, cp), _repeat_kv_heads(v_THV, cp)
    # (T/cp, H, *) -> (T, H/cp, *).
    q_THK, k_THK, v_THV = (
        _all_to_all(x, group, src_dim=_TOKEN_DIM, dst_dim=_HEAD_DIM)
        for x in (q_THK, k_THK, v_THV)
    )
    if "enable_gqa" in kwargs:
      kwargs["enable_gqa"] = q_THK.shape[_HEAD_DIM] != k_THK.shape[_HEAD_DIM]
    # In normal training, cp_shard + Decoder.forward compute full-sequence
    # segment_ids once per step before the layer loop. Fall back to
    # all-gathering positions only when called directly with sharded inputs.
    positions = kwargs.pop("positions", None)
    seg = kwargs.get("segment_ids")
    attn_meta = kwargs.get("attention_metadata")
    if attn_meta is not None:
      if seg is None:
        seg = getattr(attn_meta, "segment_ids", None)
      if positions is None:
        positions = getattr(attn_meta, "positions", None)
    if seg is None or seg.shape[_TOKEN_DIM] != q_THK.shape[_TOKEN_DIM]:
      full_seg = getattr(positions, "_cp_full_segment_ids", None)
      if full_seg is not None:
        kwargs["segment_ids"] = full_seg
      elif positions is not None:
        kwargs["segment_ids"] = _full_sequence_segment_ids(positions, group)

    local_attn = self._local_attn_override or self.local_forward
    type_check = _type_checking()
    if type_check:
      q_type = spmd.get_local_type(q_THK), spmd.get_partition_spec(q_THK)
    # Kernels below (SDPA shim, Pallas) carry no spmd_types annotations.
    with spmd.no_typecheck():
      out_THV = local_attn(q_THK, k_THK, v_THV, **kwargs)
    if type_check and not spmd.has_local_type(out_THV):
      spmd.assert_type(out_THV, *q_type)
    # (T, H/cp, V) -> (T/cp, H, V).
    return _all_to_all(out_THV, group, src_dim=_HEAD_DIM, dst_dim=_TOKEN_DIM)


class KVAllGatherCPInnerAttention(_TPUCPInnerAttention):
  """MaxText-style load-balanced KV All-Gather CP mixin for inner attention."""

  _supported_cp_load_balancers = (HeadTailCPLoadBalancer,)

  def __init__(self, config: Any) -> None:
    super().__init__(config)  # pyrefly: ignore[bad-argument-count]
    window_size = getattr(self, "window_size", None)
    if (
        isinstance(self, VarlenInnerAttention)
        and window_size is not None
        and window_size[1] != 0
    ):
      # The head-tail masks (and the reference attention) are causal.
      raise NotImplementedError(
          "KV all-gather CP supports causal attention only, i.e."
          " window_size=(left, 0); got window_size="
          f"{tuple(window_size)}."
      )
    self.reduce_dtype = TORCH_DTYPE_MAP[config.reduce_dtype]
    self.allow_reference_attention = config.allow_reference_attention
    # The local attention kernel, plugged in with set_local_attention.
    self.set_local_attention(None)

  def _parallelize(self, parallelism_context: Any) -> None:
    super()._parallelize(parallelism_context)  # pyrefly: ignore[missing-attribute]
    register_cp_rank_buffer(self, parallelism_context)

  def _init_self_buffers(
      self, *, buffer_device: torch.device | None = None
  ) -> None:
    if hasattr(super(), "_init_self_buffers"):
      super()._init_self_buffers(buffer_device=buffer_device)  # pyrefly: ignore[missing-attribute]
    self._maybe_cache_cp_rank(buffer_device)

  def init_weights(self, **kwargs) -> None:
    if hasattr(super(), "init_weights"):
      super().init_weights(**kwargs)  # pyrefly: ignore[missing-attribute]
    self._maybe_cache_cp_rank(kwargs.get("buffer_device"))

  def _maybe_cache_cp_rank(
      self, buffer_device: torch.device | str | None
  ) -> None:
    init_cp_rank_buffer(self, buffer_device)
    group = spmd_mesh_group(MeshAxisName.CP)
    if (
        group is not None
        and buffer_device is not None
        and torch.device(buffer_device).type != "meta"
    ):
      dev = _normalize_cp_device(buffer_device)
      r = int(group.rank())
      _CP_RANK_CACHE[(dev, r)] = torch.tensor(
          [r], dtype=torch.int32, device=dev
      )

  def _get_cp_rank_tensor(
      self, device: torch.device, group: Any
  ) -> torch.Tensor:
    return module_cp_rank(self, device, group)

  @classmethod
  def cp_shard(
      cls,
      input_dict: dict[str, Any],
      input_shardings: dict[str, Any] | None,
      cp_mesh: Any,
      load_balancer_type: str | None,
      ptrr_mask_key: str | None,
  ) -> dict[str, Any]:
    # Populate the per-device CP rank tensor in eager mode before tracing, and
    # ensure Decoder.forward reuses full-sequence segment_ids from cp_shard.
    _cache_cp_rank_for_mesh(cp_mesh)
    _patch_segment_ids_from_positions()

    if isinstance(load_balancer_type, HeadTailCPLoadBalancer.Config):
      load_balancer_type = "headtail"
    if load_balancer_type != "headtail":
      raise ValueError(
          "KV all-gather CP shards inputs in head-tail order, so"
          " context_parallel_load_balancer must be 'headtail', got"
          f" {load_balancer_type!r}."
      )
    attention_masks = input_dict.pop("attention_masks", None)
    seq_len = get_unflatten_seq_len()
    cp = cp_mesh.size(0)
    inp = input_dict.get("input")
    raw_positions = input_dict.get("positions")
    full_segment_ids = None
    if isinstance(raw_positions, torch.Tensor):
      if (
          seq_len is not None
          and raw_positions.ndim == 1
          and raw_positions.shape[0] > seq_len
          and raw_positions.shape[0] % seq_len == 0
      ):
        full_segment_ids = _orig_segment_ids_from_positions(
            raw_positions.reshape(-1, seq_len)
        )
      else:
        seg = _orig_segment_ids_from_positions(raw_positions)
        full_segment_ids = seg.unsqueeze(0) if seg.ndim == 1 else seg

    # When multiple sequences (B > 1) are folded into 1D [B * S], head-tail
    # reordering and CP sharding must happen per sequence of length S, not
    # across the folded B * S axis.
    if (
        seq_len is not None
        and isinstance(inp, torch.Tensor)
        and inp.ndim >= 1
        and inp.shape[0] > seq_len
        and inp.shape[0] % seq_len == 0
    ):
      bsz = inp.shape[0] // seq_len
      shard_dims = (
          _cp_shard_dims(input_shardings)
          if input_shardings is not None
          else {"input": 0, "labels": 0, "positions": 0}
      )
      for key, seq_dim in shard_dims.items():
        val = input_dict.get(key)
        if not isinstance(val, torch.Tensor):
          continue
        if seq_dim != 0 or val.ndim < 1 or val.shape[0] != bsz * seq_len:
          raise ValueError(
              f"KV all-gather CP with folded batch (B={bsz}, S={seq_len})"
              f" expects {key!r} to be sharded on dim 0 with leading size"
              f" {bsz * seq_len}; got seq_dim={seq_dim}, shape="
              f"{tuple(val.shape)}."
          )
        rest = list(val.shape[1:])
        v_bs = val.reshape([bsz, seq_len] + rest)
        v_reord = reorder_sequence(
            v_bs, cp_size=cp, seq_dim=1, to_contiguous=False
        )
        # Place the cp shard axis first so dim-0 chunking gives rank r
        # its [bsz, seq_len // cp] slice across all batch elements.
        v_grouped = v_reord.reshape([bsz, cp, seq_len // cp] + rest).movedim(
            1, 0
        )
        input_dict[key] = v_grouped.reshape([bsz * seq_len] + rest)
      prepare_context_parallel_input(
          input_dict, input_shardings, cp_mesh, None, ptrr_mask_key
      )
    else:
      prepare_context_parallel_input(
          input_dict, input_shardings, cp_mesh, "headtail", ptrr_mask_key
      )
    if full_segment_ids is not None and isinstance(
        input_dict.get("positions"), torch.Tensor
    ):
      input_dict["positions"]._cp_full_segment_ids = full_segment_ids
    if attention_masks is not None:
      input_dict["attention_masks"] = attention_masks
    return input_dict

  def local_forward(
      self,
      q: torch.Tensor,
      k: torch.Tensor,
      v: torch.Tensor,
      *,
      scale: float | None = None,
      enable_gqa: bool = False,
      is_causal: bool = True,
      segment_ids: torch.Tensor | None = None,
      cp_rank: torch.Tensor | None = None,
      **kwargs,
  ) -> torch.Tensor:
    """Reference attention for CPU, tests and short sequences.

    Computes explicit masked attention in fp32 over the full (S / cp, S) score
    matrix (avoiding the torch_tpu compiled SDPA backward NaN issue when
    ``q_seq_len != kv_seq_len``) using tensor indexing with ``cp_rank`` so it is
    traceable without graph breaks. It is the Splash wrapper's fallback for CPU
    and short sequences; ``forward`` refuses it on TPU unless
    ``allow_reference_attention`` is set. Sliding windows are not supported.
    """
    if self._uses_sliding_window():
      raise NotImplementedError(
          "The KV all-gather CP reference attention does not support sliding"
          " windows; plug in the Splash kernel with set_local_attention."
      )
    # Unpatched ScaledDotProductInnerAttention on CPU ignores segment_ids
    # (F.scaled_dot_product_attention only masks via is_causal), so match its
    # behavior when called from GQAttention (which passes attention_masks=None).
    use_segment_ids = segment_ids is not None and not (
        isinstance(self, ScaledDotProductInnerAttention)
        and ("attention_masks" in kwargs or "attention_metadata" in kwargs)
    )
    del kwargs
    was_3d = q.ndim == 3
    if was_3d:
      q = q.unsqueeze(0)
      k = k.unsqueeze(0)
      v = v.unsqueeze(0)
    bsz, q_len, n_heads, head_dim = q.shape
    kv_len = k.shape[1]
    n_kv_heads = k.shape[2]
    cp = kv_len // q_len

    if enable_gqa and n_heads != n_kv_heads:
      k = k.repeat_interleave(n_heads // n_kv_heads, dim=2)
      v = v.repeat_interleave(n_heads // n_kv_heads, dim=2)

    q_bh = q.transpose(1, 2).float()
    k_bh = k.transpose(1, 2).float()
    v_bh = v.transpose(1, 2).float()
    sm_scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q_bh, k_bh.transpose(-2, -1)) * sm_scale

    if cp > 1 and cp_rank is None:
      raise ValueError("cp_rank is required when Q is a CP shard (cp > 1).")
    kv_pos = torch.arange(kv_len, device=q.device, dtype=torch.int32)
    if cp > 1:
      # index_select keeps the rank a tensor: indexing with it would read its
      # value (a data-dependent graph break under torch.compile).
      rank = cp_rank.reshape(1)
      q_pos_full = reorder_sequence(kv_pos, cp_size=cp, seq_dim=0)
      q_pos = q_pos_full.reshape(cp, q_len).index_select(0, rank).reshape(q_len)
    else:
      q_pos = kv_pos

    mask = torch.ones(
        (bsz, 1, q_len, kv_len), dtype=torch.bool, device=q.device
    )
    if is_causal:
      mask = mask & (q_pos[None, None, :, None] >= kv_pos[None, None, None, :])
    if use_segment_ids and segment_ids is not None:
      seg_2d = (
          segment_ids.reshape(bsz, kv_len)
          if segment_ids.ndim == 1
          else segment_ids
      )
      if cp > 1:
        q_seg_full = reorder_sequence(seg_2d, cp_size=cp, seq_dim=1)
        q_seg = (
            q_seg_full.reshape(bsz, cp, q_len)
            .index_select(1, rank)
            .reshape(bsz, q_len)
        )
      else:
        q_seg = seg_2d
      mask = mask & (q_seg[:, None, :, None] == seg_2d[:, None, None, :])

    scores = scores.masked_fill(~mask, -1e30)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_bh).to(q.dtype).transpose(1, 2)
    return out.squeeze(0) if was_3d else out

  def _uses_sliding_window(self) -> bool:
    window_size = getattr(self, "window_size", None)
    if window_size is not None:
      return window_size[0] >= 0
    # SDPA-based models set the window on the module, not in its config.
    return getattr(self, "sliding_window_size", None) is not None

  @spmd.no_typecheck()
  def _full_sequence_segment_ids_all_gather(
      self,
      positions: torch.Tensor,
      group: Any,
      bsz: int,
      q_seq_len: int,
  ) -> torch.Tensor:
    """All-gather sharded ``positions`` and return contiguous ``(B, S)`` ``segment_ids``."""
    cp = group.size()
    pos_ag = cp_all_gather(positions, group, dim=_TOKEN_DIM)
    pos_bs = (
        pos_ag.reshape(cp, bsz, q_seq_len)
        .movedim(0, 1)
        .reshape(bsz, cp * q_seq_len)
    )
    pos_bs = reorder_sequence(pos_bs, cp_size=cp, seq_dim=1, to_contiguous=True)
    return _orig_segment_ids_from_positions(pos_bs)

  def forward(
      self,
      q_THK: torch.Tensor,
      k_THK: torch.Tensor,
      v_THV: torch.Tensor,
      **kwargs,
  ) -> torch.Tensor:
    if kwargs.get("out_transform") is not None:
      # Neither the head-tail kernels nor the reference return the LSE.
      raise NotImplementedError(
          "KV all-gather CP does not support out_transform."
      )
    is_varlen = isinstance(self, VarlenInnerAttention)
    if not is_varlen and kwargs.get("attention_masks") is not None:
      raise ValueError(
          "KV all-gather CP over SDPA does not support attention_masks; it"
          " masks causally, and by document through positions."
      )
    if (
        is_varlen
        and kwargs.get("attention_masks") is not None
        and kwargs.get("positions") is None
        and kwargs.get("segment_ids") is None
    ):
      # cu_seqlens describe the unsharded sequence; document masks are rebuilt
      # from the all-gathered positions instead.
      raise ValueError(
          "KV all-gather CP needs positions (or segment_ids) to mask packed"
          " documents; it does not use the Varlen cu_seqlens."
      )
    local_attn = self._local_attn_override
    if local_attn is None:
      if q_THK.device.type != "cpu" and not self.allow_reference_attention:
        raise RuntimeError(
            "KV all-gather CP has no attention kernel. Set"
            " splash_attention_kernel.use_splash_attention_kernel=True: the"
            " Splash patch plugs the kernel in via set_local_attention. The"
            " plain-PyTorch reference (local_forward) builds the full"
            " (S / cp, S) score matrix and does not support sliding windows;"
            " set allow_reference_attention=True to run it on TPU anyway"
            " (tests, tiny models)."
        )
      local_attn = self.local_forward
    group = module_cp_group(self)
    if group is None:
      raise RuntimeError("CP attention requires an active CP mesh axis.")
    cp = group.size()
    cp_rank = self._get_cp_rank_tensor(q_THK.device, group)

    type_check = _type_checking()
    if type_check:
      q_type = spmd.get_local_type(q_THK), spmd.get_partition_spec(q_THK)

    was_3d = q_THK.ndim == 3
    if was_3d:
      total_q = q_THK.shape[0]
      full_seq_len = get_unflatten_seq_len()
      if (
          full_seq_len is not None
          and full_seq_len % cp == 0
          and total_q % (full_seq_len // cp) == 0
      ):
        q_seq_len = full_seq_len // cp
        bsz = total_q // q_seq_len
      else:
        bsz = 1
        q_seq_len = total_q
    else:
      bsz, q_seq_len = q_THK.shape[0], q_THK.shape[1]
    kv_seq_len = q_seq_len * cp

    # All-Gather K and V across the CP group (with fp32 Reduce-Scatter in backward).
    k_ag = _all_gather_kv(
        k_THK, group, seq_dim=_TOKEN_DIM, reduce_dtype=self.reduce_dtype
    )
    v_ag = _all_gather_kv(
        v_THV, group, seq_dim=_TOKEN_DIM, reduce_dtype=self.reduce_dtype
    )

    with spmd.no_typecheck():
      q_4d = q_THK.reshape(bsz, q_seq_len, q_THK.shape[-2], q_THK.shape[-1])
      k_4d = (
          k_ag.reshape(cp, bsz, q_seq_len, k_THK.shape[-2], k_THK.shape[-1])
          .movedim(0, 1)
          .reshape(bsz, kv_seq_len, k_THK.shape[-2], k_THK.shape[-1])
      )
      v_4d = (
          v_ag.reshape(cp, bsz, q_seq_len, v_THV.shape[-2], v_THV.shape[-1])
          .movedim(0, 1)
          .reshape(bsz, kv_seq_len, v_THV.shape[-2], v_THV.shape[-1])
      )
      k_4d = reorder_sequence(k_4d, cp_size=cp, seq_dim=1, to_contiguous=True)
      v_4d = reorder_sequence(v_4d, cp_size=cp, seq_dim=1, to_contiguous=True)

      if "enable_gqa" in kwargs:
        kwargs["enable_gqa"] = q_4d.shape[2] != k_4d.shape[2]

      # In normal training, cp_shard + Decoder.forward compute full-sequence
      # (B, S) segment_ids once per step before the layer loop. Fall back to
      # all-gathering positions/segment_ids only when called with sharded inputs.
      positions = kwargs.pop("positions", None)
      seg = kwargs.get("segment_ids")
      attn_meta = kwargs.get("attention_metadata")
      if attn_meta is not None:
        if seg is None:
          seg = getattr(attn_meta, "segment_ids", None)
        if positions is None:
          positions = getattr(attn_meta, "positions", None)
      if seg is not None and seg.numel() == bsz * kv_seq_len:
        kwargs["segment_ids"] = seg.reshape(bsz, kv_seq_len)
      elif getattr(positions, "_cp_full_segment_ids", None) is not None:
        kwargs["segment_ids"] = positions._cp_full_segment_ids.reshape(
            bsz, kv_seq_len
        )
      elif positions is not None:
        kwargs["segment_ids"] = self._full_sequence_segment_ids_all_gather(
            positions, group, bsz, q_seq_len
        )
      elif seg is not None and seg.numel() == bsz * q_seq_len:
        seg_ag = cp_all_gather(seg, group, dim=_TOKEN_DIM)
        seg_bs = (
            seg_ag.reshape(cp, bsz, q_seq_len)
            .movedim(0, 1)
            .reshape(bsz, kv_seq_len)
        )
        kwargs["segment_ids"] = reorder_sequence(
            seg_bs, cp_size=cp, seq_dim=1, to_contiguous=True
        )

      kwargs["cp_rank"] = cp_rank
      out_4d = local_attn(q_4d, k_4d, v_4d, **kwargs)
      out_THV = (
          out_4d.reshape(bsz * q_seq_len, out_4d.shape[-2], out_4d.shape[-1])
          if was_3d
          else out_4d
      )

    if type_check and not spmd.has_local_type(out_THV):
      spmd.assert_type(out_THV, *q_type)
    return out_THV


class UlyssesCPScaledDotProductInnerAttention(
    UlyssesCPInnerAttention, ScaledDotProductInnerAttention
):

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, ScaledDotProductInnerAttention.Config):
    pass


class UlyssesCPVarlenInnerAttention(
    UlyssesCPInnerAttention, VarlenInnerAttention
):

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, VarlenInnerAttention.Config):
    pass


class KVAllGatherCPScaledDotProductInnerAttention(
    KVAllGatherCPInnerAttention, ScaledDotProductInnerAttention
):

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, ScaledDotProductInnerAttention.Config):
    reduce_dtype: Literal["float32", "bfloat16"] = "float32"
    allow_reference_attention: bool = False
    """Run ``local_forward`` on TPU when no kernel is plugged in (tests, tiny models)."""


class KVAllGatherCPVarlenInnerAttention(
    KVAllGatherCPInnerAttention, VarlenInnerAttention
):

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, VarlenInnerAttention.Config):
    reduce_dtype: Literal["float32", "bfloat16"] = "float32"
    allow_reference_attention: bool = False
    """Run ``local_forward`` on TPU when no kernel is plugged in (tests, tiny models)."""


class UlyssesCPMLAAttention(UlyssesCPInnerAttention, MLAAttention):
  """Ulysses CP wrapper around ``MLAAttention``.

  Projects compact KV latents on the token-sharded inputs and delegates the
  materialized Q/K/V attention (and any injected Splash kernel) to the wrapped
  Ulysses CP inner attention.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, MLAAttention.Config):
    pass

  def __init__(self, config: Config) -> None:
    inner_cfg = config.inner_attention
    if not issubclass(inner_cfg._owner, UlyssesCPInnerAttention):
      from torchtitan.config.transform.base import convert_config_type  # pylint: disable=g-import-not-at-top

      inner_cfg = convert_config_type(
          inner_cfg, tpu_cp_inner_attention(inner_cfg._owner, "ulysses")
      )
    super().__init__(replace(config, inner_attention=inner_cfg))

  def set_local_attention(self, fn: Any) -> None:
    super().set_local_attention(fn)
    inner = getattr(self, "inner_attention", None)
    if inner is not None and hasattr(inner, "set_local_attention"):
      inner.set_local_attention(fn)

  def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
    return MLAAttention.forward(self, *args, **kwargs)


class KVAllGatherCPMLAAttention(KVAllGatherCPInnerAttention, MLAAttention):
  """KV all-gather CP wrapper around ``MLAAttention``.

  Projects compact KV latents on the token-sharded inputs and delegates the
  materialized Q/K/V attention (and any injected Splash kernel) to the wrapped
  KV all-gather CP inner attention.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(CPInnerAttention.Config, MLAAttention.Config):
    reduce_dtype: Literal["float32", "bfloat16"] = "float32"
    allow_reference_attention: bool = False
    """Run ``local_forward`` on TPU when no kernel is plugged in (tests, tiny models)."""

  def __init__(self, config: Config) -> None:
    inner_cfg = config.inner_attention
    if not issubclass(inner_cfg._owner, KVAllGatherCPInnerAttention):
      from torchtitan.config.transform.base import convert_config_type  # pylint: disable=g-import-not-at-top

      inner_cfg = replace(
          convert_config_type(
              inner_cfg, tpu_cp_inner_attention(inner_cfg._owner, "all_gather")
          ),
          reduce_dtype=config.reduce_dtype,
          allow_reference_attention=config.allow_reference_attention,
      )
    super().__init__(replace(config, inner_attention=inner_cfg))

  def set_local_attention(self, fn: Any) -> None:
    super().set_local_attention(fn)
    inner = getattr(self, "inner_attention", None)
    if inner is not None and hasattr(inner, "set_local_attention"):
      inner.set_local_attention(fn)

  def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
    return MLAAttention.forward(self, *args, **kwargs)


CPStrategy = Literal["ulysses", "all_gather"]

# (single-device inner attention, Ulysses CP, KV All-Gather CP). Model packages
# add CP variants of their own inner attentions with
# `register_tpu_cp_inner_attention`.
_CP_INNER_ATTENTIONS: list[tuple[type[Any], type[Any], type[Any]]] = [
    (
        ScaledDotProductInnerAttention,
        UlyssesCPScaledDotProductInnerAttention,
        KVAllGatherCPScaledDotProductInnerAttention,
    ),
    (
        VarlenInnerAttention,
        UlyssesCPVarlenInnerAttention,
        KVAllGatherCPVarlenInnerAttention,
    ),
    (
        MLAAttention,
        UlyssesCPMLAAttention,
        KVAllGatherCPMLAAttention,
    ),
]


def register_tpu_cp_inner_attention(
    single: type[Any], ulysses: type[Any], all_gather: type[Any]
) -> None:
  """Registers the Ulysses and KV all-gather CP versions of ``single``.

  ``tpu_cp_inner_attention`` then maps ``single`` to them, and
  ``revert_tpu_context_parallel`` maps them back. ``ulysses`` and
  ``all_gather`` must subclass ``single`` and ``UlyssesCPInnerAttention`` /
  ``KVAllGatherCPInnerAttention``.

  Args:
    single: A single-device inner attention class.
    ulysses: Its Ulysses CP version.
    all_gather: Its KV all-gather CP version.
  """
  for cls, mixin in (
      (ulysses, UlyssesCPInnerAttention),
      (all_gather, KVAllGatherCPInnerAttention),
  ):
    if not (issubclass(cls, single) and issubclass(cls, mixin)):
      raise TypeError(
          f"{cls.__qualname__} must subclass {single.__qualname__} and"
          f" {mixin.__qualname__}."
      )
  entry = (single, ulysses, all_gather)
  for registered in _CP_INNER_ATTENTIONS:
    if registered[0] is single and registered != entry:
      raise ValueError(
          f"{single.__qualname__} already has TPU CP inner attentions"
          f" {registered[1].__qualname__} / {registered[2].__qualname__}."
      )
  if entry not in _CP_INNER_ATTENTIONS:
    _CP_INNER_ATTENTIONS.append(entry)


# Extra CP checks for layers other than attention (e.g. Qwen3.5's
# GatedDeltaNet), registered by the model packages that define those layers;
# each is called as fn(model, parallelism) by validate_tpu_context_parallel.
_TPU_CP_VALIDATORS: list[Callable[[Any, Any], None]] = []


def register_tpu_cp_validator(
    fn: Callable[[Any, Any], None],
) -> Callable[[Any, Any], None]:
  """Registers a CP validator for ``validate_tpu_context_parallel``.

  It is called as ``fn(model, parallelism)``.

  Lets a model package reject CP configs of its own layers (e.g. a sequence
  mixer that is not CP-aware) instead of training them on token shards as if
  they were whole sequences. Usable as a decorator.

  Args:
    fn: Raises if the model config is invalid under the parallelism config.

  Returns:
    ``fn``.
  """
  if fn not in _TPU_CP_VALIDATORS:
    _TPU_CP_VALIDATORS.append(fn)
  return fn


# Reverts of CP layers other than attention, registered by the model packages
# that define them; each is called as fn(model) by revert_tpu_context_parallel.
_TPU_CP_REVERTERS: list[Callable[[Any], None]] = []


def register_tpu_cp_reverter(
    fn: Callable[[Any], None],
) -> Callable[[Any], None]:
  """Registers ``fn(model)`` to run in ``revert_tpu_context_parallel``.

  Lets a model package swap its own CP layers (e.g. a head-parallel sequence
  mixer that requires an active CP group) back to their single-device versions
  for a ``cp == 1`` rerun of a CP recipe. Usable as a decorator.

  Args:
    fn: Converts the model config's CP layers back in place.

  Returns:
    ``fn``.
  """
  if fn not in _TPU_CP_REVERTERS:
    _TPU_CP_REVERTERS.append(fn)
  return fn


def tpu_cp_inner_attention(base: type[Any], strategy: CPStrategy) -> type[Any]:
  """Returns the TPU CP inner attention for ``base`` under ``strategy``.

  ``base`` is a single-device inner attention class (e.g.
  ``ScaledDotProductInnerAttention``). The result is meant for core
  ``ContextParallelTransform(inner_attention=...)``.
  """
  if strategy not in ("ulysses", "all_gather"):
    raise ValueError(
        f"Unknown CP strategy {strategy!r}; expected 'ulysses' or 'all_gather'."
    )
  for single, ulysses, all_gather in _CP_INNER_ATTENTIONS:
    if base is single:
      return all_gather if strategy == "all_gather" else ulysses
  supported = ", ".join(
      single.__qualname__ for single, _, _ in _CP_INNER_ATTENTIONS
  )
  raise ValueError(
      f"No TPU CP inner attention for {base.__qualname__}; TPU CP supports"
      f" {supported} (Flex attention does not run on TPU; see"
      " register_tpu_cp_inner_attention)."
  )


def tpu_cp_load_balancer(
    strategy: CPStrategy,
) -> HeadTailCPLoadBalancer.Config | None:
  """Returns the ``context_parallel_load_balancer`` that ``strategy`` needs.

  KV All-Gather keeps Q sequence-sharded in head-tail order (see
  ``headtail.py``), which its Splash masks are built for; Ulysses attends over
  the full sequence, so there is no causal imbalance to balance.
  """
  return HeadTailCPLoadBalancer.Config() if strategy == "all_gather" else None


def _validate_heads(
    fqn: str,
    attn: Any,
    tp: int,
    cp: int,
    strategy: CPStrategy,
) -> None:
  n_heads = attn.n_heads
  n_kv = getattr(attn, "n_kv_heads", None) or n_heads
  if strategy == "all_gather":
    if n_heads % tp:
      raise ValueError(
          f"{fqn}: n_heads ({n_heads}) must be divisible by tp ({tp})."
      )
    if n_kv % tp:
      raise ValueError(
          f"{fqn}: n_kv_heads ({n_kv}) must be divisible by tp ({tp})."
      )
    return
  if n_heads % (tp * cp):
    raise ValueError(
        f"{fqn}: n_heads ({n_heads}) must be divisible by tp * cp ({tp * cp})."
    )
  # KV heads are TP-sharded, then repeated up to cp if there are fewer.
  local_kv = n_kv // tp
  if n_kv % tp or (local_kv % cp and cp % local_kv):
    raise ValueError(
        f"{fqn}: n_kv_heads ({n_kv}) / tp ({tp}) must divide or be divisible"
        f" by cp ({cp})."
    )


def _validate_sequence_lengths(
    strategy: CPStrategy,
    cp: int,
    training: Any,
    splash_attention_kernel: Any | None,
    model_config: Any | None = None,
) -> None:
  """Checks the sequence lengths a strategy can shard (and Splash can tile)."""
  seq_len = getattr(model_config, "max_context_length", None)
  num_tokens = training.num_tokens_per_microbatch_per_dp_rank
  if strategy == "ulysses":
    # Ulysses shards the folded token stream into cp contiguous pieces.
    if num_tokens % cp:
      raise ValueError(
          "Ulysses CP shards the tokens of each microbatch over cp ranks, so"
          f" training.num_tokens_per_microbatch_per_dp_rank ({num_tokens})"
          f" must be divisible by cp ({cp})."
      )
    return
  if seq_len is None:
    raise ValueError(
        "KV all-gather CP validation requires model_config.max_context_length."
    )
  # KV all-gather cuts every sequence into 2 * cp head-tail chunks.
  if seq_len % (2 * cp):
    raise ValueError(
        "KV all-gather CP splits each sequence into 2 * cp head-tail chunks,"
        f" so model.max_context_length ({seq_len}) must be divisible by"
        f" {2 * cp}."
    )
  if num_tokens > seq_len and num_tokens % seq_len:
    raise ValueError(
        "KV all-gather CP shards each sequence separately, so"
        f" training.num_tokens_per_microbatch_per_dp_rank ({num_tokens}) must"
        f" be a multiple of model.max_context_length ({seq_len})."
    )
  if num_tokens < seq_len and num_tokens % (2 * cp):
    raise ValueError(
        "KV all-gather CP splits the sequence into 2 * cp head-tail chunks, so"
        f" training.num_tokens_per_microbatch_per_dp_rank ({num_tokens}) must"
        f" be divisible by {2 * cp}."
    )
  if splash_attention_kernel is None or not (
      splash_attention_kernel.use_splash_attention_kernel
      or splash_attention_kernel.use_tokamax_splash_attention_kernel
  ):
    return
  if getattr(splash_attention_kernel, "sa_qk_diag_skip", False) or getattr(
      splash_attention_kernel, "sa_sv_diag_skip", False
  ):
    raise NotImplementedError(
        "Tokamax *_diag_skip assumes natural Q order; unsupported with"
        " head-tail CP."
    )
  # The kernel sees each rank's S / cp queries against all S keys and values;
  # every block size (capped at its length) must divide that length.
  q_len = min(seq_len, num_tokens) // cp
  kv_len = q_len * cp
  q_blocks = ["sa_block_q", "sa_block_q_dkv"]
  kv_blocks = [
      "sa_block_kv",
      "sa_block_kv_compute",
      "sa_block_kv_dkv",
      "sa_block_kv_dkv_compute",
  ]
  if not splash_attention_kernel.sa_use_fused_bwd_kernel:
    q_blocks.append("sa_block_q_dq")
    kv_blocks.append("sa_block_kv_dq")
  for names, length, what in (
      (q_blocks, q_len, "the per-rank query length S / cp"),
      (kv_blocks, kv_len, "the key/value length S"),
  ):
    for name in names:
      block = getattr(splash_attention_kernel, name)
      if block is not None and length % min(block, length):
        raise ValueError(
            "KV all-gather CP with Splash attention: splash_attention_kernel."
            f"{name} ({block}) must divide {what} ({length})."
        )


def validate_tpu_context_parallel(
    model: Any,
    parallelism: Any,
    *,
    training: Any | None = None,
    splash_attention_kernel: Any | None = None,
) -> None:
  """Checks TPU CP attention against the parallelism config.

  Complements core ``validate_context_parallel`` (which checks the SPMD
  backend and that every attention is a ``CPInnerAttention``) with the
  TPU-specific rules: head divisibility per strategy, the load balancer each
  strategy expects, causal-only KV all-gather, no pipeline parallelism, no
  CP + TP/EP under FSDP2 on torch builds that ``install_tpu_cp_patches``
  cannot fix and, given ``training`` (and ``splash_attention_kernel``), the
  sequence lengths each strategy can shard and the Splash block sizes for
  them. Then runs the validators model packages registered with
  ``register_tpu_cp_validator`` for their non-attention layers (e.g. Qwen3.5's
  GatedDeltaNet). Does not modify anything.
  """
  cp = parallelism.context_parallel_degree
  if cp <= 1:
    return
  if parallelism.pipeline_parallel_degree > 1:
    # Pipeline microbatches would split each rank's head-tail / token shard.
    raise NotImplementedError(
        "TPU context parallelism does not support pipeline parallelism."
    )
  if (
      not hasattr(FSDPParam, "_resolve_spmd_types_for_storage")
      and not parallelism.use_simple_fsdp
      and (
          parallelism.tensor_parallel_degree > 1
          or parallelism.expert_parallel_degree > 1
      )
  ):
    raise NotImplementedError(
        "CP with TP or EP under FSDP2 needs a torch release with"
        " FSDPParam._resolve_spmd_types_for_storage; this one has none, and"
        " install_tpu_cp_patches only covers CP with FSDP/HSDP. Use"
        " parallelism.use_simple_fsdp, or turn off TP/EP."
    )
  strategies = set()
  for fqn, attn, _, _ in model.traverse(BaseAttention.Config):
    owner = attn.inner_attention._owner
    if owner is None:
      continue
    if issubclass(owner, KVAllGatherCPInnerAttention):
      strategy = "all_gather"
      expected_lb = "headtail"
      # Varlen windows are (left, right) pairs (a list when parsed from a
      # config file or the command line); SDPA-based inner attentions (e.g.
      # SlidingWindowScaledDotProductInnerAttention) keep a causal int window
      # or None.
      window = getattr(attn.inner_attention, "window_size", (-1, 0))
      if isinstance(window, (tuple, list)) and window[1] != 0:
        raise NotImplementedError(
            f"{fqn}.inner_attention: KV all-gather CP supports causal"
            f" attention only, i.e. window_size=(left, 0); got {window}."
        )
    elif issubclass(owner, UlyssesCPInnerAttention):
      strategy = "ulysses"
      expected_lb = None
    else:
      continue
    actual_lb = parallelism.context_parallel_load_balancer
    if isinstance(actual_lb, HeadTailCPLoadBalancer.Config):
      actual_lb = "headtail"
    if actual_lb != expected_lb:
      raise ValueError(
          f"{fqn}.inner_attention uses {owner.__qualname__}, so"
          f" context_parallel_load_balancer must be {expected_lb!r}, got"
          f" {parallelism.context_parallel_load_balancer!r}."
      )
    _validate_heads(fqn, attn, parallelism.tensor_parallel_degree, cp, strategy)
    strategies.add(strategy)
  if training is not None:
    for strategy in sorted(strategies):
      _validate_sequence_lengths(
          strategy, cp, training, splash_attention_kernel, model_config=model
      )
  for validator in _TPU_CP_VALIDATORS:
    validator(model, parallelism)


def revert_tpu_context_parallel(model: Any) -> None:
  """Swaps TPU CP inner attentions back to their single-device versions.

  Lets a CP recipe be rerun on one device (cp == 1), e.g. as the CPU
  reference in the distributed parity tests; core validation rejects CP
  attention when cp == 1. Then runs the reverters model packages registered
  with ``register_tpu_cp_reverter`` for their non-attention CP layers.
  """
  for _, attn, _, _ in model.traverse(BaseAttention.Config):
    owner = attn.inner_attention._owner
    for single, ulysses, all_gather in _CP_INNER_ATTENTIONS:
      if owner in (ulysses, all_gather):
        attn.inner_attention = single.Config(**{
            f.name: getattr(attn.inner_attention, f.name)
            for f in fields(single.Config)
            if f.init
        })
  for reverter in _TPU_CP_REVERTERS:
    reverter(model)


_patched = False


def install_tpu_cp_patches() -> None:
  """Lets FSDP2 shard over ``(dp_shard, cp)`` on torch without spmd_types FSDP.

  Released torch (e.g. 2.13.0) has no ``FSDPParam._resolve_spmd_types_for_
  storage`` and rejects the multi-axis ``DataParallelMeshDims`` that
  ``resolve_fsdp_mesh`` returns when CP is on; give it the flattened
  ``dp_shard_cp`` mesh instead. No-op on torch versions that have it. It does
  not cover CP with TP or EP, which ``validate_tpu_context_parallel`` rejects
  on such torch versions.

  TODO: Remove once the TPU stack moves to a torch release with
  ``FSDPParam._resolve_spmd_types_for_storage``.
  """
  global _patched
  _patch_segment_ids_from_positions()
  if _patched:
    return
  _patched = True
  if hasattr(FSDPParam, "_resolve_spmd_types_for_storage"):
    return
  resolve = fsdp_mod.resolve_fsdp_mesh

  def resolve_flattened(parallelism_context):
    mesh, dims = resolve(parallelism_context)
    if (
        dims is None
        or not parallelism_context.cp_enabled
        or parallelism_context.tp_enabled
        or parallelism_context.ep_enabled
    ):
      return mesh, dims
    shard = mesh["dp_shard", "cp"]._flatten("dp_shard_cp")
    if parallelism_context.dp_replicate_enabled:
      shard = DeviceMesh._concatenate([mesh["dp_replicate"], shard])
    return shard, None

  # `torchtitan.distributed.fsdp` itself (the models' `_apply_fsdp` import the
  # function from it when called) and any module that bound it at import time.
  for name, mod in list(sys.modules.items()):
    if (
        name.startswith("torchtitan.")
        and vars(mod).get("resolve_fsdp_mesh") is resolve
    ):
      mod.resolve_fsdp_mesh = resolve_flattened
