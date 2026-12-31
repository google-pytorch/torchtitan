"""TPU specific loss functions and builders.

This module provides loss functions tailored for TPU execution, including
fused linear cross entropy implemented with Pallas.
"""

from dataclasses import dataclass
from typing import Any, Literal

import logging
import math
import spmd_types as spmd
import torch
from torchtitan.components import loss as components_loss
from torchtitan.distributed.local_compile import LocalCompileConfig
import torchtitan.config
import torchtitan.trainer
import torchtitan.experiments.tpu.tpu_job_config as tpu_job_config_module

logger = logging.getLogger(__name__)


# Pallas/JAX custom ops carry no spmd_types annotations; CP forces spmd_types.
@spmd.no_typecheck()
def pallas_cross_entropy_loss(
    pred: tuple[torch.Tensor, torch.Tensor],
    labels: torch.Tensor,
    *,
    implementation: Literal["mosaic_tpu", "xla"] = "mosaic_tpu",
    b_block_size: int = 1024,
    h_block_size: int = 512,
    v_block_size: int = 2048,
    soft_cap: float | None = None,
    output_multiplier: float = 1.0,
    fwd_block_sizes: tuple[int, int, int] | None = None,
) -> torch.Tensor:
  """Compute sum-reduced linear cross entropy without materializing logits.

  ``FusedLossLinearWrapper`` supplies hidden states and the transposed LM-head
  weight instead of computing logits itself. This function passes those
  operands to the fused kernel, which performs the projection, softmax, and
  cross entropy together. It also flattens TorchTitan's batched shapes to the
  token-major shapes required by Tokamax and rejects incompatible Mosaic tiles
  instead of silently switching kernels.

  ``soft_cap`` / ``output_multiplier`` reproduce a ``SoftCappedLinear`` LM head
  (``logits = cap * tanh(z * mul / cap)``, or ``z * mul`` without a cap) inside
  the kernel; the defaults are the identity, i.e. a plain ``Linear`` head.
  ``fwd_block_sizes`` optionally gives the forward its own ``(b, h, v)`` tiles
  (the backward keeps ``b/h/v_block_size``).
  """
  if not isinstance(pred, tuple) or len(pred) != 2:
    raise ValueError("Pallas loss requires (x, weights) as input")

  x, weights = pred
  if x.ndim == 3:
    x = x.flatten(0, 1)
  if labels.ndim == 2:
    labels = labels.flatten(0, 1)

  if x.ndim != 2 or labels.ndim != 1 or weights.ndim != 2:
    raise ValueError(
        "Pallas loss requires x [tokens, hidden], labels [tokens], and "
        "weights [hidden, vocab]"
    )
  if x.shape[0] != labels.shape[0] or x.shape[1] != weights.shape[0]:
    raise ValueError(
        "Pallas loss received incompatible x, labels, and weight shapes: "
        f"{tuple(x.shape)}, {tuple(labels.shape)}, {tuple(weights.shape)}"
    )
  if min(b_block_size, h_block_size, v_block_size) <= 0:
    raise ValueError("Pallas loss block sizes must be positive")
  if implementation not in ("mosaic_tpu", "xla"):
    raise ValueError(f"Unsupported Pallas loss implementation: {implementation}")

  # ChatDataset marks prompt and padding tokens with IGNORE_INDEX (-100). Keep
  # the fixed token count required by the kernel, but zero those hidden states
  # and use an in-range label. Each ignored row then contributes exactly
  # log(vocab_size), which is removed from the sum below, with zero gradient.
  # This still holds with the logit transform: zero hidden states give z = 0
  # and both tanh(0) and 0 * mul are 0, so the row's logits stay all-zero.
  ignored = labels == components_loss.IGNORE_INDEX
  x = torch.where(ignored.unsqueeze(-1), torch.zeros_like(x), x)
  labels = torch.where(ignored, torch.zeros_like(labels), labels)

  # Do not silently switch implementations: an accidental XLA fallback changes
  # the memory and performance contract that selecting the fused loss promises.
  # Mosaic tiles must cover the token dimension exactly, so validate against the
  # configured tile rather than assuming the default b_block_size of 1024.
  if implementation == "mosaic_tpu" and x.shape[0] % b_block_size != 0:
    raise ValueError(
        f"Pallas loss requires the token count ({x.shape[0]}) to be a "
        f"multiple of b_block_size ({b_block_size}); use implementation='xla' "
        "or select a compatible block size"
    )

  from torchtitan.experiments.tpu.kernels import linear_softmax_cross_entropy_loss  # pylint: disable=g-import-not-at-top

  loss_sum = linear_softmax_cross_entropy_loss.linear_softmax_cross_entropy_loss(
      x,
      labels,
      weights,
      implementation=implementation,
      b_block_size=b_block_size,
      h_block_size=h_block_size,
      v_block_size=v_block_size,
      soft_cap=soft_cap,
      output_multiplier=output_multiplier,
      fwd_block_sizes=fwd_block_sizes,
  )
  return loss_sum - ignored.sum().to(loss_sum.dtype) * math.log(weights.shape[-1])


class PallasCrossEntropyLoss(components_loss.Loss):
  """Expose fused linear cross entropy through TorchTitan's loss protocol.

  Kernel selection and tile sizes live in the loss config rather than the
  legacy side-band TPU config, so GraphTrainer builds and optionally compiles
  the same component as every other TorchTitan loss. ``BaseLoss`` also applies
  TorchTitan's global-valid-token normalization after the kernel's sum
  reduction.

  ``soft_cap`` / ``output_multiplier`` must mirror the LM head the fused-loss
  override replaced: the wrapper only hands over ``(hidden, weight.T)``, so the
  head's elementwise logit transform (Muse Glimmer's ``SoftCappedLinear``) is
  re-applied here, inside the kernel. Recipes copy the two values from
  ``config.model.lm_head`` when they select this loss.
  """

  @dataclass(kw_only=True, slots=True)
  class Config(components_loss.Loss.Config):
    implementation: Literal["mosaic_tpu", "xla"] = "mosaic_tpu"
    b_block_size: int = 1024
    h_block_size: int = 512
    v_block_size: int = 2048
    soft_cap: float | None = None
    """Tanh soft-cap on the logits.

    Mirrors ``SoftCappedLinear.output_soft_cap_temp``.
    """
    output_multiplier: float = 1.0
    """Logit multiplier applied before the cap.

    Mirrors ``SoftCappedLinear.output_multiplier``.
    """
    fwd_block_sizes: tuple[int, int, int] | None = None
    """Forward-only ``(b, h, v)`` tiles of the fused kernel.

    ``None`` uses ``b/h/v_block_size`` for both passes. The backward's larger
    VMEM footprint bounds those tiles, so the forward can often use bigger
    ones (e.g. ``(1024, 1024, 4096)``). The backward re-tiles the forward's
    unpadded LSE residual, so the batch tile may differ too.
    """

  def __init__(
      self,
      config: Config,
      *,
      compile_config: LocalCompileConfig | None = None
  ):
    self.fn = lambda pred, labels: pallas_cross_entropy_loss(
        pred,
        labels,
        implementation=config.implementation,
        b_block_size=config.b_block_size,
        h_block_size=config.h_block_size,
        v_block_size=config.v_block_size,
        soft_cap=config.soft_cap,
        output_multiplier=config.output_multiplier,
        fwd_block_sizes=config.fwd_block_sizes,
    )
    self.implementation = config.implementation
    self.b_block_size = config.b_block_size
    self.h_block_size = config.h_block_size
    self.v_block_size = config.v_block_size
    self.soft_cap = config.soft_cap
    self.output_multiplier = config.output_multiplier
    self.fwd_block_sizes = config.fwd_block_sizes
    # Upstream #4895 dropped ``BaseLoss._maybe_compile`` (core losses compile
    # through ``LocalCompileConfig.regions``); the TPU compile config keeps
    # the ``enable`` / ``components`` policy.
    if (
        compile_config is not None
        and getattr(compile_config, "enable", False)
        and "loss" in getattr(compile_config, "components", ())
    ):
      logger.info("Compiling the Pallas loss function with torch.compile")
      self.fn = torch.compile(self.fn, backend=compile_config.backend)

  def __call__(
      self,
      pred: torch.Tensor,
      labels: torch.Tensor,
      global_loss_token_counts: torch.Tensor | None = None,
      **kwargs: Any,
  ) -> components_loss.LossResult:
    del kwargs
    loss = self.fn(pred, labels)
    if global_loss_token_counts is not None:
      loss = loss / global_loss_token_counts
    return loss, {}


def _legacy_pallas_loss_config(
    job_config: tpu_job_config_module.TPUTrainerConfig,
) -> PallasCrossEntropyLoss.Config:
  loss_kernel = job_config.loss_kernel
  return PallasCrossEntropyLoss.Config(
      implementation=(
          "mosaic_tpu" if loss_kernel.enable_pallas_loss_kernel else "xla"
      ),
      b_block_size=loss_kernel.loss_b_block_size,
      h_block_size=loss_kernel.loss_h_block_size,
      v_block_size=loss_kernel.loss_v_block_size,
  )


def set_global_vocab_size(loss_config, model_config) -> None:
  """Fill ``loss_config.global_vocab_size`` from the model config if unset.

  spmd_types loss-parallel CE sees only the local vocab shard, so it needs the
  full vocab size. Call this once the model config is final (right before
  ``Trainer.__init__`` builds the model and the loss, or after ``train_minimal``
  widens the vocab to the tokenizer's), the same way upstream's HF backend sets
  it at model build. An explicit value is kept; configs without the field (e.g.
  MSE) are left alone; the chunked wrapper's inner ``loss_fn`` is handled.
  """
  inner = getattr(loss_config, "loss_fn", None)
  if inner is not None:
    set_global_vocab_size(inner, model_config)
  if not hasattr(loss_config, "global_vocab_size"):
    return
  model_vocab_size = getattr(model_config, "vocab_size", None)
  if model_vocab_size is None:
    return
  if loss_config.global_vocab_size is None:
    loss_config.global_vocab_size = model_vocab_size
  elif loss_config.global_vocab_size != model_vocab_size:
    raise ValueError(
        f"loss.global_vocab_size={loss_config.global_vocab_size} does not match"
        f" the model's vocab_size={model_vocab_size}. Leave it unset to derive"
        " it from the model config."
    )


def build_loss(loss_config, compile_config=None):
  """Builds any loss config; only the TPU Pallas loss takes the compile policy.

  Upstream #4895 removed the ``compile_config`` argument from the core losses
  (they compile through ``LocalCompileConfig.regions``).
  """
  if isinstance(loss_config, PallasCrossEntropyLoss.Config):
    return loss_config.build(compile_config=compile_config)
  return loss_config.build()


def build_cross_entropy_loss(
    job_config: (
        torchtitan.trainer.Trainer.Config
        | tpu_job_config_module.TPUTrainerConfig
    ),
    **kwargs
):
  """Build explicit loss config, with legacy TPU recipe compatibility.

  New recipes select ``PallasCrossEntropyLoss.Config`` directly. The
  ``loss_kernel`` branch preserves older regular-TPU callers during migration;
  all other recipes retain ordinary cross entropy.
  """
  loss_config = job_config.loss
  if isinstance(loss_config, PallasCrossEntropyLoss.Config):
    return loss_config.build(compile_config=getattr(job_config, "compile", None))
  if not isinstance(loss_config, components_loss.CrossEntropyLoss.Config):
    # Another loss (e.g. MSE): upstream losses take no compile config.
    return loss_config.build()

  # TODO: Remove this backward-compatibility fallback once all TPU recipes
  # select PallasCrossEntropyLoss.Config directly.
  if isinstance(job_config, tpu_job_config_module.TPUTrainerFields) and getattr(
      job_config.loss_kernel, "use_loss_kernel", False
  ):
    return _legacy_pallas_loss_config(job_config).build(
        compile_config=job_config.compile
    )
  # A fresh Config is built here, so carry over ``global_vocab_size`` (set from
  # the model config in ``TPUTrainer.__init__``). Not every loss config has it.
  return components_loss.CrossEntropyLoss(
      components_loss.CrossEntropyLoss.Config(
          global_vocab_size=getattr(loss_config, "global_vocab_size", None)
      )
  )
