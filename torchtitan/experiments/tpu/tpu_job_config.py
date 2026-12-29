"""TPU job config."""

import dataclasses
from typing import Literal

import torchtitan.config
from torchtitan.experiments.tpu.goodput import config as goodput_config
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.distributed.cp_attention import validate_tpu_context_parallel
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
  # True counts each router's routes per expert with a VPU compare instead of
  # histc (`TpuTokenChoiceTopKRouter.Config.vpu_token_counts`); same counts.
  ep_router_vpu_token_counts: bool | None = None
  # True all-gathers the Ring-of-Experts tokens as e4m3 plus one FP32 scale
  # per token (half the bytes), then dequantizes; changes numerics.
  # None keeps the dispatcher's setting (default: BF16).
  ep_roe_fp8_tokens: bool | None = None
  # With ep_roe_fp8_tokens: the FP8 W1/W3 GEMM takes the all-gathered e4m3
  # bytes and scales directly instead of dequantizing and re-quantizing
  # them (bit-identical operands). None keeps the dispatcher's setting.
  ep_roe_fp8_direct: bool | None = None
  # True runs W2 and the RoE unsort-reduce as one kernel (FP8 experts,
  # scale_before_down_proj, 3D tokens; each top-k add rounds to BF16, so values
  # change slightly). None keeps the dispatcher's setting (default: separate).
  ep_roe_fp8_fused_combine: bool | None = None
  # With ep_roe_fp8_fused_combine and fp8_direct, the
  # W1/W3 dX GEMM writes straight into token order (fused top-k sum) in the
  # backward. None keeps the dispatcher's setting.
  ep_roe_fp8_fused_dx_combine: bool | None = None
  # With ep_roe_fp8_direct (packed tokens): gather the routed e4m3 rows with
  # ragged_gather_unpack_e4m3_tc, which unpacks them in VMEM, so the W1/W3 GEMM
  # skips its XLA unpack. None keeps the dispatcher's setting.
  ep_roe_fp8_gather_unpack: bool | None = None
  # With ep_roe_fp8_tokens: all-gather the e4m3 tokens as float8, not as their
  # BF16-packed view, and quantize them (and, with ep_roe_fp8_grad_tokens, the
  # e5m2 dY rows) in one Pallas pass instead of XLA's upcast, relayout, amax
  # and pack ops (same values; needs ep_roe_fp8_gather_unpack off). None keeps
  # the dispatcher's setting.
  ep_roe_fp8_plain_tokens: bool | None = None
  # With ep_roe_fp8_fused_combine: True fuses the combine's backward row gather
  # into the W2 backward kernel (dY scaled per 256-row tile; changes numerics
  # slightly). None keeps the dispatcher's setting (default: separate gather).
  ep_roe_fp8_fused_bwd_gather: bool | None = None
  # With ep_roe_fp8_fused_bwd_gather, True
  # all-gathers the combine's dY as e5m2 rows that the W2 dgrad kernel reads
  # directly. None keeps the dispatcher's setting (default: BF16 dY).
  ep_roe_fp8_grad_tokens: bool | None = None


TpuTrainerCompileMode = Literal["layer", "fullgraph", "whole", "block"]
TpuTrainerOptimizerCompileMode = Literal["eager", "separate_graph"]


@dataclasses.dataclass(kw_only=True, slots=True)
class TpuTrainerCompileConfig(torchtitan.config.CompileConfig):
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


# Shared base for every TPU-targeted lane (torch_tpu, jax, torchax). Holds the
# lane-agnostic, TPU-flavored config blocks (splash attention, Pallas loss
# kernel, LoRA, per-model toggles). The truly lane-specific runtime knobs
# (``tpu_config`` for torch_tpu, ``jax_config`` for jax, ``torchax_config`` for
# torchax) live on the subclasses below.
@dataclasses.dataclass(kw_only=True, slots=True)
class BaseTPUTrainerConfig(torchtitan.trainer.Trainer.Config):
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

  def __post_init__(self):
    # Upstream d771abb0 validates CUDA-graph capturability in
    # `Trainer.Config.__post_init__`, and rejects any MoE token dispatcher it
    # does not recognize -- which is all of the TPU ones. There is no CUDA
    # graph to capture in this lane, so opt out before the check runs. Must
    # come before `super()`, which is what calls `_validate_cuda_graphs`.
    self.training.disable_cuda_graphs = True
    # NOTE: explicit ``super(...)`` (rather than zero-arg ``super()``) is
    # required because ``@dataclass(slots=True)`` replaces the class object
    # after decoration, leaving the ``__class__`` cell that zero-arg
    # ``super()`` relies on pointing at a stale class. See bpo-46404.
    super(BaseTPUTrainerConfig, self).__post_init__()
    # ``loss.global_vocab_size`` (spmd_types loss-parallel CE needs the full
    # vocab) is filled from the final model config by the trainers right before
    # ``Trainer.__init__`` (``components.loss.set_global_vocab_size``), not
    # here: the model vocab can still change after construction
    # (``train_minimal`` widens it to the tokenizer's).
    if (
        self.model_spec is not None
        and self.parallelism.context_parallel_degree > 1
    ):
      # CP recipes apply core ContextParallelTransform with a TPU CP inner
      # attention; core validates the CP backend, this adds the TPU rules.
      validate_tpu_context_parallel(
          self.model_spec.model,
          self.parallelism,
          training=self.training,
          splash_attention_kernel=self.splash_attention_kernel,
      )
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

  @classmethod
  def derive_from(cls, src, **overrides):
    """Copy-construct a ``cls`` instance from a sibling ``BaseTPUTrainerConfig``
    subclass, then apply ``overrides``.

    Used by the jax / torchax config registries to delegate to the tpu lane:
    call the tpu function, then ``derive_from`` the resulting
    ``TPUTrainerConfig`` onto ``JaxJobConfig`` / ``TorchaxJobConfig``. Fields
    that exist only on the source (e.g. ``tpu_config``) are silently dropped;
    fields that exist only on the destination (``jax_config`` etc.) get their
    default unless supplied via ``overrides``. The model_spec.flavor and most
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
      compile_factory = dst_fields["compile"].default_factory
      if compile_factory is dataclasses.MISSING:
        raise TypeError(f"{cls.__name__}.compile must have a default factory")
      dst_compile = compile_factory()
      src_compile = values["compile"]
      if type(src_compile) is not type(dst_compile):
        values["compile"] = type(dst_compile)(
            enable=src_compile.enable,
            components=list(src_compile.components),
            backend=src_compile.backend,
        )
    return cls(
        **values,
        **overrides,
    )


@dataclasses.dataclass(kw_only=True, slots=True)
class TPUTrainerConfig(BaseTPUTrainerConfig):
  compile: TpuTrainerCompileConfig = dataclasses.field(
      default_factory=TpuTrainerCompileConfig
  )
  tpu_config: TPUConfig = dataclasses.field(default_factory=TPUConfig)
  # Goodput recording/monitoring; only the graph trainer is instrumented.
  goodput: goodput_config.GoodputConfig = dataclasses.field(
      default_factory=goodput_config.GoodputConfig
  )

  def __post_init__(self):
    super(TPUTrainerConfig, self).__post_init__()
    if type(self.compile) is torchtitan.config.CompileConfig:
      # ``derive_from`` may receive an upstream Trainer.Config. Preserve its
      # generic compile policy while restoring the TPU-specific config type.
      self.compile = TpuTrainerCompileConfig(
          enable=self.compile.enable,
          components=list(self.compile.components),
          backend=self.compile.backend,
      )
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
