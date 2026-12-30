"""TPU job config."""

import dataclasses
from typing import Any, Literal

import torchtitan.config
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.checkpointer import mtc_config
from torchtitan.experiments.tpu.distributed.cp_attention import validate_tpu_context_parallel
from torchtitan.experiments.tpu.goodput import config as goodput_config
import torchtitan.trainer


@dataclasses.dataclass
class TPUConfig:
  """TorchTPU runtime controls shared by the regular and graph trainers."""

  use_simple_fsdp: bool = False
  apply_rope_complex_workaround: bool = False
  # Compute dense Llama3/Qwen3 transformer blocks on [B, L, ...] views instead
  # of upstream's folded [T, ...] tensors, which make XLA pick slow TPU layouts
  # (see experiments/tpu/components/bld_layout.py). Numerics match to rounding order.
  bld_block_layout: bool = True
  use_jax_profiler: bool = False
  # Emit one aggregate MFU measurement after the configured start log step
  # through the end of training. Both boundaries must be metric log steps.
  enable_mfu_benchmark: bool = False
  mfu_benchmark_start_step: int = 5
  # Disable Automatic Mixed Precision (AMP), so all training is done in uniform
  # precision.
  enable_amp: bool = True
  log_freq: int = 10
  eager_mode: Literal[
      "",
      "DEFER_AND_FUSE",
      "INTERNAL_DEFER_ALL",
      "DEFER_NEVER",
      "DEFER_NEVER_AND_LAUNCH_BLOCKING",
  ] = ""
  # Optional CLI overrides forwarded to `use_expert_parallel` under EP > 1.
  # `ep_transport`: None keeps each MoE dispatcher's explicit transport and
  # uses "auto" where none is set; any value here applies to every dispatcher.
  # "ring_of_experts" needs a TPU and hidden_dim % 128 == 0 and raises
  # otherwise; "auto" then picks "ragged_all_to_all".
  # `ep_capacity_factor`: multiples of the balanced per-rank routed rows
  # `T * top_k`. On "ragged_all_to_all" it bounds the receive buffer and
  # expert rows; on "ring_of_experts" only the locally gathered expert rows
  # (rounded up to a multiple of 1024; the all-gather stays full size).
  # None keeps the dispatcher's factor (default: dropless).
  ep_transport: Literal[
      "all_to_all", "ragged_all_to_all", "ring_of_experts", "auto"
  ] | None = None
  ep_scale_before_down_proj: bool | None = None
  ep_capacity_factor: float | None = None
  # `ep_overflow_mode`: "drop" (the dispatcher default) drops routes past the
  # capacity; "chunked" runs them in extra capacity-sized windows inside a
  # while loop that runs zero iterations without overflow, so nothing is
  # dropped (ring_of_experts only). None keeps the dispatcher's mode.
  ep_overflow_mode: Literal["drop", "chunked"] | None = None
  ep_token_chunks: int | None = None
  ep_max_inflight_chunks: int | None = None
  # False sums each layer's cross-chunk expert dWeights in BF16 instead of FP32.
  ep_chunk_dw_fp32: bool | None = None
  # True all-gathers Ring-of-Experts top-k expert ids and routing scores once
  # per layer across EP instead of once per token chunk.
  ep_pack_routing_all_gather: bool | None = None
  # False switches paired W1+W3 Pallas grouped matmuls to unpaired under EP.
  ep_paired_grouped_mm: bool | None = None
  # True runs the Ring-of-Experts token all-gather and combine reduce-scatter
  # on the TensorCore kernels' 3D `[T, D // 128, 128]` token view, so XLA
  # relayouts only rank-local tokens instead of the all-gathered buffer;
  # False forces the 2D `[T, D]` view. None keeps the dispatcher's setting,
  # by default automatic: a tile-padding rule that picks 3D iff
  # `(D // 128) % packed_row_tile == 0` (16 for BF16, 8 for FP32) to avoid
  # padded ICI bytes. It is not a general performance rule: models where 3D
  # pads (e.g. BF16 D = 7168) may still prefer forcing True if the relayout
  # savings outweigh the padding.
  ep_roe_3d_tokens: bool | None = None
  # Override the Ring-of-Experts gather-reduce token block size.
  ep_roe_reduce_block_size: int | None = None
  # True carries the routes' scores through the Ring-of-Experts routing sort
  # instead of index-gathering the window's scores (see
  # `TpuAllToAllTokenDispatcher.Config.roe_sorted_row_scales`).
  ep_roe_sorted_row_scales: bool | None = None
  # True selects every router's top-k scores with VPU masks in both passes
  # instead of an index gather (`TpuTokenChoiceTopKRouter.Config.vpu_gather_fwd`).
  ep_router_vpu_gather: bool | None = None
  # True quantizes tokens row-wise to e4m3 + FP32 scale before the
  # Ring-of-Experts all-gather and feeds them directly to FP8 experts.
  ep_quantize_token_all_gather: bool | None = None
  # True fuses BF16 Ring-of-Experts combine + backward dY gather + W2 dgrad +
  # SwiGLU backward into `gmm_v2_swiglu_combine_mlp` (requires
  # `ep_scale_before_down_proj=True` and `use_gmm_v2=True` on
  # `TpuGroupedExperts`).
  ep_roe_bf16_fused_bwd_gather: bool | None = None
  # TpuGraphTrainer only. True logs each MoE layer's required EP capacity
  # factor on every metrics step: the smallest `ep_capacity_factor` that would
  # have dropped no route in that step. That is the most-loaded token chunk's
  # routes to one rank's experts over the chunk's balanced share `T * top_k`,
  # maxed over the ranks, before Ring-of-Experts rounds the buffer up to 1024
  # rows. Works dropless too, so a dropless run shows how often a capped
  # buffer would overflow. Not an `ep_*` field: those configure the EP layers
  # (`use_expert_parallel_from_config`), and this only logs.
  log_required_ep_capacity_factor: bool = False


TpuTrainerCompileMode = Literal["layer", "fullgraph", "whole", "block"]
TpuTrainerOptimizerCompileMode = Literal["eager", "separate_graph"]


def sync_compile_components(compile_config: Any) -> None:
  """Makes ``components`` (what upstream reads) follow the fork's ``enable``.

  Upstream consumers read "compile is not None and <component> in components"
  (model parallelize fns, config validation, loss build), so a disabled TPU
  compile config must present no components. The components asked for are kept
  in ``enabled_components`` and come back when the config is enabled: tyro
  builds ``--compile.enable`` from the recipe's default instance, whose
  ``components`` is already empty when the recipe leaves compile off.
  """
  if compile_config.components:
    compile_config.enabled_components = list(compile_config.components)
  elif compile_config.enabled_components is None:
    compile_config.enabled_components = []
  compile_config.components = (
      list(compile_config.enabled_components) if compile_config.enable else []
  )


def validate_compile_components(compile_config: Any) -> None:
  """Raises when ``enable`` and ``components`` of a TPU compile config disagree.

  ``sync_compile_components`` runs when the config is constructed, so
  assigning ``config.compile.enable`` afterwards leaves ``components`` as it
  was: set to True, consumers that read ``components`` silently skip
  torch.compile; set to False, upstream's ``"model" in compile.components``
  checks still compile. The TPU entry points call this before building a
  trainer.

  Raises:
    ValueError: If ``enable`` is set and ``components`` is empty, or ``enable``
      is unset and ``components`` is not empty.
  """
  if compile_config is None or not hasattr(compile_config, "enable"):
    return
  how = (
      " Set compile.enable when the config is constructed (--compile.enable /"
      " --compile.no-enable, or dataclasses.replace(config.compile,"
      " enable=...)) instead of assigning it afterwards."
  )
  if compile_config.enable and not compile_config.components:
    raise ValueError(
        "compile.enable is set but compile.components is empty, so the"
        " components would not be compiled; list the components to compile."
        + how
    )
  if not compile_config.enable and compile_config.components:
    raise ValueError(
        "compile.enable is unset but compile.components is"
        f" {compile_config.components}, which upstream consumers would still"
        " compile." + how
    )


def requested_compile_components(compile_config: Any) -> list[str]:
  """Components ``compile_config`` compiles when enabled."""
  requested = getattr(compile_config, "enabled_components", None)
  return list(requested if requested else compile_config.components)


@dataclasses.dataclass(kw_only=True, slots=True)
class TpuCompileConfig(LocalCompileConfig):
  """The block-level compile policy upstream's ``CompileConfig`` used to carry.

  Upstream #4895 removed ``CompileConfig`` (``components`` / ``backend``) and
  replaced ``Trainer.Config.compile`` with ``LocalCompileConfig``, which only
  names inductor-compiled regions (gated RMSNorm, loss). The TPU parallelize
  paths still compile each transformer block with the ``tpu`` backend, so the
  fork keeps the old fields on top of upstream's, with ``regions`` empty: the
  inductor regions have no TPU lowering.
  """

  # Upstream ec953b36 dropped ``CompileConfig.enable`` in favour of
  # ``Trainer.Config.compile`` being ``None``. The TPU compile config also
  # carries execution controls that apply when torch.compile is off, so it is
  # always present and keeps the explicit switch.
  # TODO: move the TorchTPU execution controls
  # (materialize_forward_before_backward, optimizer_compile, compile_grad_norm)
  # out of this config so it can follow upstream's `compile=None` convention,
  # then drop `enable`, `enabled_components` and the enable/components sync
  # and validation.
  enable: bool = False
  enable_async_tensor_parallel: bool = False
  components: list[str] = dataclasses.field(
      default_factory=lambda: ["model", "loss"]
  )
  """Which components to compile block-wise (``model``) or wrap (``loss``)."""
  backend: str = "inductor"
  regions: list[str] = dataclasses.field(default_factory=list)
  # ``components`` to restore when ``enable`` is set; maintained by
  # ``sync_compile_components``, not a user option.
  enabled_components: list[str] | None = None

  def __post_init__(self) -> None:
    allowed = frozenset({"model", "loss"})
    unknown = [c for c in self.components if c not in allowed]
    if unknown:
      raise ValueError(
          f"Unknown compile.components entries {unknown}; "
          f"allowed values are {sorted(allowed)}"
      )
    if self.enable_async_tensor_parallel and "model" not in self.components:
      raise ValueError("Async TP requires 'model' in compile.components.")
    sync_compile_components(self)

  def apply_model_compile(
      self, model: Any, *, parallelism_context: Any = None
  ) -> None:
    """Applies block-level ``torch.compile`` when enabled for ``"model"``."""
    from torchtitan.experiments.tpu.components.compile import apply_compile  # pylint: disable=g-import-not-at-top

    apply_compile(
        model,
        compile_config=self,
        parallelism_context=parallelism_context,
    )


@dataclasses.dataclass(kw_only=True, slots=True)
class TpuTrainerCompileConfig(TpuCompileConfig):
  """Generic compile policy plus regular-Trainer TorchTPU controls."""

  # TPU model families support different subsets: Llama/Qwen use
  # layer/fullgraph, Conformer uses layer/whole, and redacted uses block/whole.
  mode: TpuTrainerCompileMode = "layer"
  # TorchTPU builds lazy XLA graphs even though TPUTrainer does not capture a
  # joint FX graph. Materializing loss before backward ends the forward XLA
  # graph while preserving autograd, so backward forms a second XLA graph.
  # This is one runtime boundary, not GraphTrainer's multi-executable splitter.
  materialize_forward_before_backward: bool = False
  # How optimizer.step executes: normally through TorchTPU eager/deferred
  # execution, or as a separately captured and compiled FX graph.
  optimizer_compile: TpuTrainerOptimizerCompileMode = "eager"
  # Compile the DTensor-aware global gradient norm as a separate static graph.
  compile_grad_norm: bool = False


@dataclasses.dataclass
class ConformerConfig:
  use_ctc_loss: bool = False
  use_jax_ctc_loss: bool = False
  # Target sequence length for synthetic data generation when CTC loss is enabled.
  # Input sequence length must be >= target sequence length.
  ctc_loss_target_len: int = 30


@dataclasses.dataclass
class Qwen3Config:
  use_gmm_kernel: bool = False
  use_fill_indices_kernel: bool = False


@dataclasses.dataclass
class FluxConfig:
  precomputed_dataset_path: str | None = None
  """Path to the precomputed embeddings"""
  random_dataset: bool = False
  """Whether to train on random instead of real data"""
  img_size: int | None = None
  """Overrides the image size (and derived max_context_length) of the config.

  Upstream nests img_size under the tyro-suppressed dataloader.dataset, so it
  cannot be set from the command line otherwise.
  """


@dataclasses.dataclass
class LoRAConfig:
  # Whether to enable LoRA.
  use_lora: bool = False
  lora_rank: int = 16
  lora_alpha: float = 16.0
  lora_dtype: str = "bfloat16"
  # Whether to force LoRA parameters to use DDP (replicated) instead of FSDP
  # (sharded).
  force_lora_parameter_ddp: bool = True


@dataclasses.dataclass
class SplashAttentionKernelConfig:
  use_splash_attention_kernel: bool = False
  use_tokamax_splash_attention_kernel: bool = False
  # Forward is always vmapped. Enabling this also vectorizes backward instead
  # of using its memory-safe sequential scan. With batch-native masking below,
  # this permits a batched backward custom call. Vectorized intermediates can
  # scale with local batch size, so recipes should validate peak memory.
  use_vmap_bwd: bool = False
  # Independently select document-aware block skipping when True or
  # batch-native masking when False. Both retain exact segment-ID masking.
  # False remains useful with a scanned backward because forward still benefits;
  # combine False with use_vmap_bwd=True to make backward batch-native too.
  sa_use_document_aware_block_skipping: bool = True
  # Tokamax only. Query heads sharing a KV head that the forward processes as
  # one tile.
  sa_num_stacked_q_heads: int = 1
  # Tokamax only. Run the forward once per example instead of vmapping it.
  # Tokamax skips tiles with no same-document pair, but a vmapped call must keep
  # every tile that any example in the batch needs.
  use_batch_loop_fwd: bool = False
  # Tokamax only. Compute the backward with the transposed Splash kernel
  # (kernels/splash_tbwd.py: one call for the whole batch, dK/dV produced
  # transposed so P and dS fill the MXU) instead of Tokamax's dkv kernel; the
  # forward is unchanged. Takes precedence over use_vmap_bwd. Supports causal
  # self-attention (optional packed-document segment ids), bf16, 2-16 query
  # heads per KV head, head_dim a multiple of 32 and >= 64, seq_len a multiple
  # of 128, within a VMEM / SMEM estimate (see "Supported shapes" in
  # splash_tbwd.py); no window and no context parallelism. Anything else
  # (and 1 query head per KV head, where Tokamax is faster) warns and uses the
  # Tokamax backward.
  use_transposed_bwd: bool = False
  # Splash attention block sizes for performance optimization.
  sa_block_q: int = 512
  sa_block_kv: int = 512
  sa_block_dkv: int = 512
  sa_block_kv_compute: int = 512
  sa_block_q_dkv: int = 512
  sa_block_kv_dkv: int = 512
  sa_block_kv_dkv_compute: int = 512
  sa_block_q_dq: int = 512
  sa_block_kv_dq: int = 512
  sa_use_fused_bwd_kernel: bool = True
  sa_q_layout: str = "HEAD_DIM_MINOR"
  sa_k_layout: str = "HEAD_DIM_MINOR"
  sa_v_layout: str = "HEAD_DIM_MINOR"
  # The fields below tune the SplashAttention module that
  # use_splash_attention_kernel patches in (kernels/splash_attention.py).
  # Defaults keep its behavior unchanged.
  # Dispatch SplashAttention to the Tokamax kernel, keeping its per-call block
  # sizes and per-row batching. Unlike use_tokamax_splash_attention_kernel
  # (a separate patch with fixed tiles), the Tokamax tiles here are picked per
  # call from the sequence length, the *_override fields and
  # sa_max_compute_block; sa_q/k/v_layout, use_vmap_bwd, use_batch_loop_fwd and
  # use_transposed_bwd also apply. Needs use_splash_attention_kernel=True.
  sa_use_tokamax: bool = False
  # Cap on the per-call block size SplashAttention picks for auto block sizes
  # (None: 512, or 2048 on the Tokamax path).
  sa_max_block: int | None = None
  # Cap on the *_compute blocks of the per-call block sizes; rounded down to a
  # power of two dividing the block. Non-positive means the default.
  sa_max_compute_block: int = 1024
  # Per-call block size overrides. A value that is None, non-positive or does
  # not divide the sequence length is ignored. On the JAX splash path only
  # sa_block_q_override and sa_block_kv_dkv_override apply.
  sa_block_q_override: int | None = None
  sa_block_kv_override: int | None = None
  sa_block_q_dkv_override: int | None = None
  sa_block_kv_dkv_override: int | None = None
  sa_block_kv_dkv_compute_override: int | None = None
  # Causal attention with no window and sequences longer than this uses a
  # sliding window of this many tokens, so blocks no document can span are
  # skipped. WARNING: only correct if every packed document is at most this
  # long; a longer document silently loses the context before the window
  # (wrong attention, no error). Leave None unless the data guarantees it.
  sa_max_doc_len: int | None = None
  # sa_use_tokamax only: query heads per KV head processed as one forward tile
  # (None: 4, unlike sa_num_stacked_q_heads, which the Tokamax patch uses).
  sa_tokamax_num_stacked_q_heads: int | None = None
  # Tokamax SplashConfig knobs, for both Tokamax paths. None / False keeps the
  # Tokamax default.
  sa_tokamax_dq_reduction_steps: int | None = None
  sa_tokamax_use_experimental_scheduler: bool = False
  # Experimental scheduler for the forward only.
  sa_tokamax_fwd_use_experimental_scheduler: bool = False
  sa_tokamax_dkv_reuse_scaled_q: bool = False


@dataclasses.dataclass
class LossKernelConfig:
  use_loss_kernel: bool = False
  # Linear softmax cross entropy loss block sizes for performance optimization.
  loss_b_block_size: int = 1024
  loss_h_block_size: int = 512
  loss_v_block_size: int = 2048
  enable_pallas_loss_kernel: bool = True


def _FluxModelConfigTypes() -> tuple[type, ...]:  # pylint: disable=invalid-name
  """Flux sizes its context from the image size (``_apply_flux_img_size``)."""
  from torchtitan.models.flux.model import FluxModel  # pylint: disable=g-import-not-at-top

  return (FluxModel.Config,)


def align_model_context_length(config, *, shrink_rope: bool = True) -> None:
  """Resizes every RoPE cache on ``config.model`` to ``model.max_context_length``.

  Upstream #5779 removed ``training.max_context_length`` in favor of
  ``model.max_context_length``. When ``shrink_rope=True``, resize every RoPE
  cache to that length — shrinking saves HBM (so flavors built with a larger
  RoPE cache don't OOM HBM), and growing covers recipes that train longer than
  the flavor's RoPE cache (#358).

  ``BaseTPUTrainerConfig.__post_init__`` passes ``shrink_rope=False`` so
  derived recipes that raise ``max_context_length`` after constructing a base
  config (e.g. ``_qwen3_1_7b_32k`` building from ``qwen3_1_7b``) do not get
  their RoPE caches permanently clamped to the base recipe's length before
  trainer startup.
  """
  model_config = config.model
  if model_config is None:
    return
  max_context_length = getattr(model_config, "max_context_length", None) or 0
  if max_context_length <= 0:
    return
  if not shrink_rope:
    return
  from torchtitan.models.common.rope import RoPE  # pylint: disable=g-import-not-at-top

  traverse = getattr(model_config, "traverse", None)
  if traverse is None:
    return
  for _, rope, parent, attr in traverse(RoPE.Config):
    # Resize both ways: shrink to save HBM, grow for recipes longer than the
    # flavor's RoPE cache (#358).
    if parent is None or rope.max_context_length == max_context_length:
      continue
    new_rope = dataclasses.replace(rope, max_context_length=max_context_length)
    if isinstance(parent, list):
      parent[attr] = new_rope
    else:
      setattr(parent, attr, new_rope)


# Shared base for every TPU-targeted lane (torch_tpu, jax, torchax). Holds the
# lane-agnostic, TPU-flavored config blocks (splash attention, Pallas loss
# kernel, LoRA, per-model toggles). The truly lane-specific runtime knobs
# (``tpu_config`` for torch_tpu, ``jax_config`` for jax, ``torchax_config`` for
# torchax) live on the subclasses below.
@dataclasses.dataclass(kw_only=True)
class BaseTPUTrainerFields:
  """Non-slotted mixin holding TPU-specific trainer config fields."""

  xla_flags: tpu_flags.FlagMap = dataclasses.field(
      default_factory=tpu_flags.FlagMap
  )
  libtpu_init_flags: tpu_flags.FlagMap = dataclasses.field(
      default_factory=tpu_flags.FlagMap
  )
  extra_xla_flags: tpu_flags.FlagMap = dataclasses.field(
      default_factory=tpu_flags.FlagMap
  )
  extra_libtpu_init_flags: tpu_flags.FlagMap = dataclasses.field(
      default_factory=tpu_flags.FlagMap
  )
  # Runtime environment defaults applied at trainer launch (via
  # ``tpu_flags.apply_init_flags`` using ``setdefault``), not inside config
  # factories, so instantiating recipes in tests never mutates ``os.environ``.
  env_vars: tpu_flags.FlagMap = dataclasses.field(
      default_factory=tpu_flags.FlagMap
  )
  conformer: ConformerConfig = dataclasses.field(
      default_factory=ConformerConfig
  )
  qwen3: Qwen3Config = dataclasses.field(default_factory=Qwen3Config)
  flux: FluxConfig = dataclasses.field(default_factory=FluxConfig)
  lora: LoRAConfig = dataclasses.field(default_factory=LoRAConfig)
  splash_attention_kernel: SplashAttentionKernelConfig = dataclasses.field(
      default_factory=SplashAttentionKernelConfig
  )
  loss_kernel: LossKernelConfig = dataclasses.field(
      default_factory=LossKernelConfig
  )

  def _prepare_tpu_config(self) -> None:
    """Runs TPU pre-validation before ``Trainer.Config.__post_init__``."""
    # Upstream d771abb0 validates CUDA-graph capturability in
    # `Trainer.Config.__post_init__`, and rejects any MoE token dispatcher it
    # does not recognize -- which is all of the TPU ones. There is no CUDA
    # graph to capture in this lane, so opt out before the check runs. Must
    # come before `Trainer.Config.__post_init__`, which validates graphs.
    self.training.disable_accelerator_graphs = True
    if not isinstance(self.model, _FluxModelConfigTypes()):
      align_model_context_length(self, shrink_rope=False)
    if self.model is not None:
      from torchtitan.experiments.tpu.components.expert_parallel import (  # pylint: disable=g-import-not-at-top
          sync_routed_experts_ep_sharding,
      )

      sync_routed_experts_ep_sharding(
          self.model, enable_ep=self.parallelism.expert_parallel_degree > 1
      )
      if (
          getattr(self.parallelism, "use_simple_fsdp", False)
          or getattr(getattr(self, "tpu", None), "use_simple_fsdp", False)
          or getattr(getattr(self, "compile", None), "enable", False)
      ):
        from torchtitan.experiments.graph_trainer.common_utils import (  # pylint: disable=g-import-not-at-top
            disable_inplace_wgrad_accum,
        )

        disable_inplace_wgrad_accum(self.model)
    if (
        self.model is not None
        and self.parallelism.context_parallel_degree > 1
    ):
      # CP recipes apply core ContextParallelTransform with a TPU CP inner
      # attention; core validates the CP backend, this adds the TPU rules.
      # Runs before ``Trainer.Config.__post_init__`` so the strategy-specific
      # sequence-length error surfaces instead of upstream's generic ring-CP
      # (``2 * cp``) token check.
      validate_tpu_context_parallel(
          self.model,
          self.parallelism,
          training=self.training,
          splash_attention_kernel=self.splash_attention_kernel,
      )

  def _finalize_tpu_config(self) -> None:
    """Runs TPU post-validation after ``Trainer.Config.__post_init__``."""
    # ``loss.global_vocab_size`` (spmd_types loss-parallel CE needs the full
    # vocab) is filled from the final model config by the trainers right before
    # ``Trainer.__init__`` (``components.loss.set_global_vocab_size``), not
    # here: the model vocab can still change after construction
    # (``train_minimal`` widens it to the tokenizer's).
    if (
        self.model is not None
        and self.parallelism.context_parallel_degree > 1
    ):
      # The Pallas fused loss tiles each rank's tokens by b_block_size, and a
      # CP rank holds 1 / cp of the data-parallel rank's tokens.
      cp = self.parallelism.context_parallel_degree
      b_block_size = getattr(self.loss, "b_block_size", None)
      tokens_per_rank = (
          self.training.num_tokens_per_microbatch_per_dp_rank // cp
      )
      if (
          b_block_size
          and getattr(self.loss, "implementation", None) == "mosaic_tpu"
          and tokens_per_rank % b_block_size
      ):
        raise ValueError(
            f"With context_parallel_degree={cp}, each rank holds"
            f" {tokens_per_rank} tokens, which the Pallas loss's b_block_size"
            f" ({b_block_size}) must divide."
        )
    # This prevents creating folder in
    # torchtitan.distributed.utils.init_distributed
    # that is crashing when running on TAP.
    self.comm.trace_buf_size = 0


@dataclasses.dataclass(kw_only=True, slots=True)
class BaseTPUTrainerConfig(torchtitan.trainer.Trainer.Config, BaseTPUTrainerFields):

  def __post_init__(self):
    self._prepare_tpu_config()
    # NOTE: explicit ``super(...)`` (rather than zero-arg ``super()``) is
    # required because ``@dataclass(slots=True)`` replaces the class object
    # after decoration, leaving the ``__class__`` cell that zero-arg
    # ``super()`` relies on pointing at a stale class. See bpo-46404.
    super(BaseTPUTrainerConfig, self).__post_init__()
    self._finalize_tpu_config()

  @classmethod
  def derive_from(cls, src, **overrides):
    """Copy-construct a ``cls`` instance from a sibling ``BaseTPUTrainerConfig``
    subclass, then apply ``overrides``.

    Used by the jax / torchax config registries to delegate to the tpu lane:
    call the tpu function, then ``derive_from`` the resulting
    ``TPUTrainerConfig`` onto ``JaxJobConfig`` / ``TorchaxJobConfig``. Fields
    that exist only on the source (e.g. ``tpu_config``) are silently dropped;
    fields that exist only on the destination (``jax_config`` etc.) get their
    default unless supplied via ``overrides``. The model config and most
    other state flow through unchanged — call sites typically only need to
    mutate the lane-specific bits after construction.
    """
    dst_fields = {f.name: f for f in dataclasses.fields(cls)}
    dst_names = set(dst_fields)
    src_names = {f.name for f in dataclasses.fields(src)}
    shared = (dst_names & src_names) - set(overrides)
    values = {name: getattr(src, name) for name in shared}

    # Sibling TPU lanes share Trainer's generic compile policy, but TorchTPU's
    # concrete config adds execution controls that JAX and TorchAX must not
    # inherit merely because they reuse a TorchTPU recipe. Reconstruct the
    # destination's declared/default type and carry only the generic policy.
    if "compile" in values:
      compile_field = dst_fields["compile"]
      if compile_field.default_factory is not dataclasses.MISSING:
        dst_compile = compile_field.default_factory()
      elif compile_field.default is not dataclasses.MISSING:
        dst_compile = compile_field.default
      else:
        raise TypeError(f"{cls.__name__}.compile must have a default")
      src_compile = values["compile"]
      if src_compile is None or dst_compile is None:
        values["compile"] = dst_compile
      elif type(src_compile) is not type(dst_compile):
        dst_names = {f.name for f in dataclasses.fields(dst_compile)}
        src_names = {f.name for f in dataclasses.fields(src_compile)}
        kwargs = {
            name: getattr(src_compile, name)
            for name in dst_names & src_names
            if not (name == "regions" and "enable" in dst_names and "enable" not in src_names)
        }
        if "components" in kwargs:
          kwargs["components"] = requested_compile_components(src_compile)
        values["compile"] = type(dst_compile)(**kwargs)
    return cls(
        **values,
        **overrides,
    )


@dataclasses.dataclass(kw_only=True)
class TPUTrainerFields(BaseTPUTrainerFields):
  """Non-slotted mixin holding TorchTPU-specific trainer config fields.

  Shared by ``TPUTrainerConfig`` and ``TpuGraphTrainer.Config`` so each
  inherits from a single slotted ``Trainer.Config`` subclass (avoiding Python's
  ``multiple bases have instance lay-out conflict`` when both ``GraphTrainer``
  and ``TPUTrainerConfig`` define ``__slots__``).
  """

  tpu_config: TPUConfig = dataclasses.field(default_factory=TPUConfig)
  # Goodput recording/monitoring; only the graph trainer is instrumented.
  goodput: goodput_config.GoodputConfig = dataclasses.field(
      default_factory=goodput_config.GoodputConfig
  )
  mtc: mtc_config.MTCConfig = dataclasses.field(
      default_factory=mtc_config.MTCConfig
  )

  def _validate_tpu_fields(self) -> None:
    """Validates TorchTPU-specific fields after base config post-init."""
    if self.compile.compile_grad_norm:
      # PP needs an additional reduction across stages, which each own only a
      # subset of the parameters. EP mixes dense and expert gradients on
      # different meshes, so upstream computes their norms separately before
      # combining the scalar results. Both can be supported by tracing those
      # extra reductions; the current compiled path handles one gradient list.
      if (
          self.parallelism.expert_parallel_degree > 1
          or self.parallelism.pipeline_parallel_degree > 1
      ):
        raise ValueError(
            "compile.compile_grad_norm currently requires EP1 and PP1; pass"
            " --compile.no-compile_grad_norm with"
            " --parallelism.expert_parallel_degree > 1 or"
            " --parallelism.pipeline_parallel_degree > 1"
        )
    # Set the default location of dump_folder. Allow the runtime CLI
    # configuration (i.e. --job.dump_folder=...) to override this parameter.
    if not self.dump_folder:
      self.dump_folder = "/tmp/outputs"
    self.mtc.validate(self.checkpointer, parallelism_config=self.parallelism)


@dataclasses.dataclass(kw_only=True, slots=True)
class TPUTrainerConfig(BaseTPUTrainerConfig, TPUTrainerFields):
  compile: TpuTrainerCompileConfig = dataclasses.field(
      default_factory=TpuTrainerCompileConfig
  )

  def __post_init__(self):
    super(TPUTrainerConfig, self).__post_init__()
    if self.compile is None:
      # Upstream ``Trainer.Config.compile`` is optional; the TPU lane always
      # carries its concrete policy (``enable`` defaults to False).
      self.compile = TpuTrainerCompileConfig()
    elif type(self.compile) is LocalCompileConfig:
      # ``derive_from`` may receive an upstream Trainer.Config whose compile
      # is a plain ``LocalCompileConfig``. Restore the TPU-specific type
      # (keeping ``regions=[]``: upstream inductor regions have no TPU lowering).
      self.compile = TpuTrainerCompileConfig()
    self._validate_tpu_fields()
