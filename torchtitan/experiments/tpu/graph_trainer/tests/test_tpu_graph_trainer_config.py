# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for TPU GraphTrainer config conversion."""

import contextlib
import dataclasses
import enum
import importlib
import inspect
import operator
import pathlib
import typing
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.nn.attention.flex_attention import (
    _MaskModWrapper,
    BlockMask,
    create_block_mask,
)
import torch.utils._pytree as pytree
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.config import (
    OverrideConfig,
    TORCH_DTYPE_MAP,
    apply_overrides,
)
from torchtitan.distributed.local_compile import LocalCompileConfig
from torchtitan.experiments.graph_trainer import common_utils
from torchtitan.experiments.graph_trainer import make_fx_tracer
from torchtitan.experiments.tpu.config_manager import ConfigManager
from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.jax.jax_job_config import JaxJobConfig
from torchtitan.experiments.graph_trainer import llama3 as llama3_gt
from torchtitan.experiments.graph_trainer import qwen3 as qwen3_gt
from torchtitan.experiments.graph_trainer.qwen3.model import GraphTrainerQwen3Model
import torchtitan.experiments.tpu as tpu_package
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.graph_trainer.config import (
    DualSparseCoreConfig,
    GraphSplitterConfig,
    TpuGraphTrainerCompileConfig,
    apply_tpu_graph_trainer_model_transforms,
)
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    EXPERT_STACK_ATTR,
)
from torchtitan.experiments.tpu.graph_trainer.graph_split import GraphSplitter
from torchtitan.experiments.tpu.graph_trainer.passes.reduce_scatter_allreduce import (
    matching_parameter_patterns,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    construct_tpu_pass_pipeline,
)
from torchtitan.experiments.tpu.graph_trainer import scan_fsdp
from torchtitan.experiments.tpu.graph_trainer import tpu_backend_pass
from torchtitan.experiments.tpu.graph_trainer import (
    tpu_graph_trainer as tpu_graph_trainer_module,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    FwdOutputs,
    TpuGraphTrainer,
    TpuGraphTrainingEngine,
)
from torchtitan.experiments.tpu.graph_trainer.gemma4 import (
    TpuGraphTrainerGemma4Model,
    model_registry as tpu_gemma4_graph_registry,
    parallelize_gemma4 as graph_trainer_parallelize_gemma4,
)
from torchtitan.experiments.tpu.graph_trainer.qwen3 import (
    MaxTextTpuGraphTrainerQwen3Model,
    TpuGraphTrainerQwen3Model,
    model_registry as tpu_qwen3_graph_registry,
)
from torchtitan.experiments.tpu.examples import gemma4 as tpu_gemma4
from torchtitan.experiments.tpu.examples.gemma4 import Gemma4Model
from torchtitan.experiments.tpu.examples.gemma4.config_registry import (
    gemma4_26b_a4b,
    gemma4_26b_a4b_graph_split,
    gemma4_26b_a4b_graph_split_offload,
    gemma4_26b_a4b_graph_trainer,
    gemma4_31b,
    gemma4_31b_graph_split,
    gemma4_31b_graph_split_offload,
    gemma4_31b_graph_trainer,
    gemma4_debugmodel,
    gemma4_moe_debug,
    gemma4_moe_testmodel,
    graph_trainer_gemma4_debugmodel,
    graph_trainer_gemma4_moe_debug,
)
from torchtitan.experiments.tpu.components.layer_loop import (
    builds_layer_loop,
    runs_layer_loop,
)
from torchtitan.experiments.tpu.llama3.config_registry import (
    llama3_1b,
    llama3_8b,
    llama3_8b_scan,
    llama3_70b,
    llama3_70b_scan,
    llama3_405b,
    llama3_405b_scan,
    llama3_debugmodel,
    sft_llama3_8b_metamath,
)
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.overrides.bf16_rope import (
    TpuActivationDtypeCosSinRoPE,
)
from torchtitan.experiments.tpu.overrides.fused_loss import (
    FusedLossLinearWrapper,
    fused_loss_lm_head,
)
from torchtitan.experiments.tpu.overrides.real_rope import (
    TpuRealArithmeticComplexRoPE,
)
from torchtitan.experiments.tpu.overrides.discarded_token_counter import (
    TpuDiscardedTokenCounterDeepSeekV3Router,
    TpuDiscardedTokenCounterMoE,
    TpuDiscardedTokenCounterRouter,
)
from torchtitan.experiments.tpu.components.ffn import TpuSingleProjPackedFeedForward
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.components.qkv import TpuPackedQKVLinear
from torchtitan.experiments.tpu.deepseek_v3 import (
    config_registry as deepseek_v3_config_registry,
)
from torchtitan.experiments.tpu.deepseek_v3.mla_attention import TpuMLAAttention
from torchtitan.experiments.tpu.distributed.cp_attention import (
    validate_tpu_context_parallel,
)
from torchtitan.experiments.tpu.kernels.fp8_linear import TpuFp8Linear
from torchtitan.experiments.tpu.qwen3 import config_registry as qwen3_config_registry
from torchtitan.experiments.tpu.qwen3.config_registry import (
    graph_trainer_qwen3_debugmodel,
    qwen3_8b,
    qwen3_8b_maxtext_parity,
    qwen3_8b_zero3,
    qwen3_32b,
    qwen3_32b_4x8x8,
    qwen3_32b_maxtext_parity,
    qwen3_moe_30b,
    qwen3_moe_30b_fsdp_only_attention_parity_benchmark,
    qwen3_moe_30b_fsdp_only_full_ac_benchmark,
    qwen3_moe_30b_fsdp_only_full_ac_profile,
    qwen3_moe_30b_fsdp_only_maxtext_benchmark,
    qwen3_moe_235b_fsdp_activation_offload_4x4x4,
    qwen3_moe_235b_fsdp_activation_offload_maxtext,
    qwen3_moe_235b_fsdp_activation_offload_maxtext_4x4x4,
    qwen3_moe_235b_scan,
    qwen3_moe_235b_scan_fp8,
    qwen3_moe_235b_scan_maxtext,
    qwen3_moe_235b_scan_proxy,
    reg_trainer_qwen3_8b,
)
from torchtitan.experiments.tpu.tpu_job_config import (
    TPUTrainerConfig,
    TpuTrainerCompileConfig,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.models.common import ComplexRoPE, Linear
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.linear import RouterGateLinear
from torchtitan.models.common.moe import (
    MoE,
    MoELoadBalanceAuxLoss,
    TokenChoiceTopKRouter,
)
from torchtitan.models.deepseek_v3.model import DeepSeekV3Model
from torchtitan.models.llama3 import build_model_config as llama3_model_registry
from torchtitan.trainer import prepare_model_config


def _tpu_graph_recipes():
  """Yields ``(name, recipe)`` for every TPU GraphTrainer registry recipe.

  Scans every ``config_registry.py`` under ``torchtitan/experiments/tpu`` whose
  source names ``TpuGraphTrainer``: only its config has the TPU graph compile
  options, and the other registries are not imported. A recipe is a public
  function defined in the registry that can be called without arguments, which
  is how ``ConfigManager`` calls it.
  """
  root = pathlib.Path(tpu_package.__file__).parent
  for path in sorted(root.rglob("config_registry.py")):
    if "TpuGraphTrainer" not in path.read_text():
      continue
    module_name = ".".join(
        (tpu_package.__name__, *path.relative_to(root).with_suffix("").parts)
    )
    module = importlib.import_module(module_name)
    for name, fn in inspect.getmembers(module, inspect.isfunction):
      if name.startswith("_") or fn.__module__ != module_name:
        continue
      if any(
          parameter.default is parameter.empty
          and parameter.kind
          not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
          for parameter in inspect.signature(fn).parameters.values()
      ):
        continue
      yield f"{module_name}.{name}", fn


def _full_world_fsdp_size(config) -> int:
  """The world size a full-world FSDP recipe's token budgets are written for.

  The all-reduce rewrite requires full-world FSDP, so every device is one
  data-parallel rank. The recipes that use it set the global token budget to
  one microbatch per rank, with no gradient accumulation.
  """
  training = config.training
  world_size, remainder = divmod(
      training.num_tokens_per_train_step,
      training.num_tokens_per_microbatch_per_dp_rank,
  )
  if remainder or world_size < 2:
    raise ValueError(
        "Cannot tell the recipe's world size from its token budgets: "
        f"{training.num_tokens_per_train_step} per step, "
        f"{training.num_tokens_per_microbatch_per_dp_rank} per rank"
    )
  return world_size


class TpuGraphTrainerConfigTest(parameterized.TestCase):

  def _qwen3_graph_config(self, config):
    graph_config = (
        config
        if isinstance(config, TpuGraphTrainer.Config)
        else TpuGraphTrainer.Config.from_tpu_trainer_config(
            config, tpu_qwen3_graph_registry
        )
    )
    apply_tpu_graph_trainer_model_transforms(graph_config)
    return graph_config

  @parameterized.parameters(
      (
          "torchtitan.experiments.tpu.qwen3",
          "graph_trainer_qwen3_debugmodel",
      ),
      (
          "torchtitan.experiments.tpu.llama3",
          "graph_trainer_llama3_debugmodel",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "graph_trainer_deepseek_v3_debugmodel",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "graph_trainer_deepseek_v3_debugmodel_tokamax",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "deepseek_v3_671b_proxy",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "deepseek_v3_671b_proxy_4x4x4",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "deepseek_v3_671b_proxy_4x4x8",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "deepseek_v3_671b_fsdp_4x4x8",
      ),
      (
          "torchtitan.experiments.tpu.deepseek_v3",
          "deepseek_v3_671b_fsdp_4x8x8",
      ),
      (
          "torchtitan.experiments.tpu.muse_glimmer",
          "graph_trainer_muse_glimmer_debugmodel",
      ),
      (
          "torchtitan.experiments.tpu.examples.gemma4",
          "graph_trainer_gemma4_debugmodel",
      ),
      (
          "torchtitan.experiments.tpu.examples.gemma4",
          "graph_trainer_gemma4_moe_debug",
      ),
  )
  def test_graph_recipe_returns_final_config_type(
      self, module: str, recipe: str
  ) -> None:
    config = ConfigManager().parse_args([
        f"--module={module}",
        f"--config={recipe}",
    ])

    self.assertIsInstance(config, TpuGraphTrainer.Config)
    self.assertIsInstance(config.compile, TpuGraphTrainerCompileConfig)
    self.assertIs(type(config)._owner, TpuGraphTrainer)

  def _qwen3_graph_flops(self, config) -> int:
    """GraphTrainer FLOPs/token at sequence length 2048."""
    graph_config = self._qwen3_graph_config(config)
    with torch.device("meta"):
      model = graph_config.model.build()
    self.assertIsInstance(model, GraphTrainerQwen3Model)
    return graph_config.model.get_nparams_and_flops(
        model, seq_len=2048
    )[1]

  def test_qwen3_graph_config_reports_torchtitan_flops_by_default(
      self,
  ) -> None:
    self.assertEqual(self._qwen3_graph_flops(qwen3_moe_30b()), 23_083_044_864)

  def test_maxtext_recipe_reports_maxtext_flops_on_graph_trainer(self) -> None:
    """A ``*maxtext*`` recipe keeps MaxText FLOPs through the conversion.

    Same model as the test above, so the values differ only by convention.
    """
    self.assertEqual(
        self._qwen3_graph_flops(qwen3_moe_30b_fsdp_only_maxtext_benchmark()),
        20_665_860_096,
    )

  def test_maxtext_scan_recipe_reports_maxtext_flops_on_graph_trainer(
      self,
  ) -> None:
    """The scan rewrite keeps the MaxText class picked before it."""
    graph_config = self._qwen3_graph_config(qwen3_moe_235b_scan_maxtext())
    self.assertIsInstance(
        graph_config.model,
        MaxTextTpuGraphTrainerQwen3Model.Config,
    )
    self.assertTrue(builds_layer_loop(graph_config.model))

  @parameterized.named_parameters(
      ("torchtitan_flops", qwen3_moe_235b_scan_proxy),
      ("maxtext_flops", qwen3_moe_235b_scan_maxtext),
  )
  def test_scanned_moe_reports_the_same_flops_as_unstacked(self, recipe):
    """Stacking the layer weights must not change the FLOP estimate.

    Scan moves expert weights out of their MoE modules; upstream's active-
    parameter count would then miss the top-k discount and count every expert.
    """
    config = recipe()
    unstacked = config.model
    scanned = self._qwen3_graph_config(config).model
    self.assertTrue(builds_layer_loop(scanned))
    with torch.device("meta"):
      unstacked_model, scanned_model = unstacked.build(), scanned.build()
    self.assertEqual(
        scanned.get_nparams_and_flops(scanned_model, seq_len=4096),
        unstacked.get_nparams_and_flops(unstacked_model, seq_len=4096),
    )

  @parameterized.parameters(False, True)
  def test_scanning_converts_the_model_and_nothing_else_does(
      self, scanned: bool
  ) -> None:
    """Scanning needs a model that runs its layers container.

    Recipe conversion selects the graph model before CLI parsing; the
    post-parse preparation applies CLI-selected TPU model transforms.
    """
    config = qwen3_8b()
    config.compile.use_scan_layers = scanned
    graph_config = self._qwen3_graph_config(config)

    plain = qwen3_8b().model
    with torch.device("meta"):
      model = graph_config.model.build()
      plain_model = plain.build()

    self.assertEqual(runs_layer_loop(model), scanned)
    # The MaxText FLOP accounting the registry installed must survive it.
    self.assertEqual(
        graph_config.model.get_nparams_and_flops(model, seq_len=2048),
        plain.get_nparams_and_flops(plain_model, seq_len=2048),
    )

  def test_scanning_allows_the_moe_recipe(self) -> None:
    """Scanning refuses MoE load balancing, which this recipe does not use.

    The only MoE recipe on this lane is the global-aux one, so it sets no
    `load_balance_coeff`: there is no `expert_bias_E` and nothing reads
    `tokens_per_expert_E`, and sharing layer 0's buffers changes nothing. The
    refusal itself is covered in ``test_layer_stack.py`` -- it cannot be reached
    from here, because turning the coefficient on for this recipe trips the
    aux-loss mutual exclusion first.
    """
    config = qwen3_moe_30b()
    config.compile.use_scan_layers = True
    config.parallelism.expert_parallel_degree = 1

    with torch.device("meta"):
      self._qwen3_graph_config(config).model.build()

  def test_scan_segment_lengths_need_scanning(self) -> None:
    config = qwen3_8b()
    config.compile.scan_segment_lengths = (1, 35)

    with self.assertRaisesRegex(ValueError, "scan_segment_lengths"):
      self._qwen3_graph_config(config)

  def test_scanning_runs_one_stack_per_segment(self) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    n_layers = len(config.model.layers)
    config.compile.scan_segment_lengths = (1, n_layers - 1)

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()
    self.assertEqual(
        [stack.n_layers for stack in model.layers.stacks], [1, n_layers - 1]
    )

  def test_scan_segment_lengths_allow_expert_parallelism(self) -> None:
    config = qwen3_moe_30b()
    config.compile.use_scan_layers = True
    n_layers = len(config.model.layers)
    config.compile.scan_segment_lengths = (1, n_layers - 1)
    config.parallelism.expert_parallel_degree = 2

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()
    self.assertEqual(
        [stack.n_layers for stack in model.layers.stacks], [1, n_layers - 1]
    )
    self.assertEqual(
        [stack.expert_holder is not None for stack in model.layers.stacks],
        [True, True],
    )

  def test_scanning_allows_expert_parallelism(self) -> None:
    config = qwen3_moe_30b()
    config.compile.use_scan_layers = True
    config.parallelism.expert_parallel_degree = 2

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()

    self.assertTrue(runs_layer_loop(model))
    self.assertTrue(hasattr(model, EXPERT_STACK_ATTR))

  def test_scanning_refuses_hsdp_with_expert_parallelism(self) -> None:
    config = qwen3_moe_30b()
    config.compile.use_scan_layers = True
    config.parallelism.data_parallel_replicate_degree = 2
    config.parallelism.expert_parallel_degree = 2

    with self.assertRaisesRegex(
        ValueError,
        "data-parallel-replicate-degree.*expert-parallel-degree",
    ):
      self._qwen3_graph_config(config)

  def test_regular_recipe_has_no_graph_compile_controls(self) -> None:
    config = llama3_debugmodel()
    self.assertNotIsInstance(config, TpuGraphTrainer.Config)
    self.assertIsInstance(config.compile, TpuTrainerCompileConfig)
    self.assertFalse(hasattr(config.compile, "use_scan_layers"))

  def test_compile_controls_belong_to_compile_config(self) -> None:
    regular_config = reg_trainer_qwen3_8b()
    graph_config = qwen3_8b()

    self.assertTrue(
        regular_config.compile.materialize_forward_before_backward
    )
    self.assertTrue(regular_config.compile.compile_grad_norm)
    self.assertEqual(graph_config.compile.optimizer_compile, "in_graph")
    self.assertTrue(graph_config.compile.enable)
    for name in (
        "compile_mode",
        "use_graph_split",
        "compile_optimizer",
        "optimizer_compile",
        "optimizer_in_graph",
        "compile_grad_norm",
    ):
      self.assertFalse(hasattr(regular_config.tpu_config, name))
      self.assertFalse(hasattr(graph_config.tpu_config, name))

  def test_sibling_lane_derivation_restores_generic_compile_type(self) -> None:
    source = TPUTrainerConfig(
        model=llama3_model_registry("debugmodel", attn_backend="sdpa"),
        compile=TpuTrainerCompileConfig(
            enable=True,
            components=["model"],
            backend="tpu",
            materialize_forward_before_backward=True,
            optimizer_compile="separate_graph",
        )
    )

    config = JaxJobConfig.derive_from(source)

    # Upstream #4895: Trainer.Config.compile is a LocalCompileConfig that only
    # names inductor regions; the TorchTPU block-compile policy and execution
    # controls stay on the TorchTPU lane.
    self.assertIs(type(config.compile), LocalCompileConfig)
    self.assertFalse(hasattr(config.compile, "enable"))
    self.assertFalse(hasattr(config.compile, "components"))
    self.assertEqual(config.compile.regions, [])
    self.assertFalse(
        hasattr(config.compile, "materialize_forward_before_backward")
    )
    self.assertFalse(hasattr(config.compile, "optimizer_compile"))

  @parameterized.named_parameters(
      ("generic", LocalCompileConfig(regions=[])),
      ("graph", GraphTrainerCompileConfig(memory_policy="full")),
  )
  def test_graph_config_normalizes_upstream_compile_types(
      self, compile_config
  ) -> None:
    config = TpuGraphTrainer.Config(
        model=tpu_qwen3_graph_registry("debugmodel"),
        compile=compile_config,
    )

    self.assertIsInstance(config.compile, TpuGraphTrainerCompileConfig)
    self.assertEqual(
        config.compile.backend,
        "tpu",
    )
    self.assertEqual(config.compile.pass_pipeline, "tpu")
    if isinstance(compile_config, GraphTrainerCompileConfig):
      self.assertTrue(config.compile.enable)
      self.assertIn("model", config.compile.components)
      self.assertEqual(config.compile.memory_policy, "full")
    else:
      self.assertFalse(config.compile.enable)

  @parameterized.parameters("jit", None)
  def test_plain_non_aot_modes_remain_available(self, mode) -> None:
    config = graph_trainer_qwen3_debugmodel()
    config.compile.mode = mode

    apply_tpu_graph_trainer_model_transforms(config)

  def test_non_scan_build_clears_native_all_gather_dim(self) -> None:
    # The flag is process-wide; a scanned trainer built earlier left it on.
    with mock.patch.object(scan_fsdp, "_native_all_gather_dim", True):
      apply_tpu_graph_trainer_model_transforms(graph_trainer_qwen3_debugmodel())
      self.assertFalse(scan_fsdp._native_all_gather_dim)  # pylint: disable=protected-access

  @parameterized.named_parameters(
      ("zero", 0, None, "must be >= 1"),
      ("with_precompile", 2, "/tmp/artifact", "does not support"),
  )
  def test_max_traced_shapes_validation(
      self, max_traced_shapes: int, artifact_dir, error: str
  ) -> None:
    config = graph_trainer_qwen3_debugmodel()
    config.compile.max_traced_shapes = max_traced_shapes
    config.compile.precompile_artifact_dir = artifact_dir

    with self.assertRaisesRegex(ValueError, error):
      apply_tpu_graph_trainer_model_transforms(config)

  @parameterized.named_parameters(
      ("scan", "use_scan_layers", True),
      ("remat", "enable_remat_barriers", True),
      ("in_graph_optimizer", "optimizer_compile", "in_graph"),
  )
  def test_joint_graph_options_require_aot_fx_trace(
      self, field_name: str, value
  ) -> None:
    config = graph_trainer_qwen3_debugmodel()
    config.compile.mode = "jit"
    setattr(config.compile, field_name, value)

    with self.assertRaisesRegex(ValueError, "require compile.mode"):
      apply_tpu_graph_trainer_model_transforms(config)

  def test_regular_compile_controls_are_cli_addressable(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=reg_trainer_qwen3_8b",
        "--compile.mode=fullgraph",
        "--compile.optimizer_compile=separate_graph",
        "--compile.no-compile-grad-norm",
        "--compile.no-materialize-forward-before-backward",
    ])

    self.assertIsInstance(config.compile, TpuTrainerCompileConfig)
    self.assertEqual(config.compile.mode, "fullgraph")
    self.assertEqual(config.compile.optimizer_compile, "separate_graph")
    self.assertFalse(config.compile.compile_grad_norm)
    self.assertFalse(config.compile.materialize_forward_before_backward)

  @parameterized.parameters(
      TpuTrainerCompileConfig, TpuGraphTrainerCompileConfig
  )
  def test_disabled_compile_keeps_its_components_for_enabling(
      self, compile_cls
  ) -> None:
    # Upstream reads `"model" in compile.components`, so a disabled config
    # presents none; enabling it must bring back what was asked for.
    disabled = compile_cls()
    self.assertFalse(disabled.enable)
    self.assertEqual(disabled.components, [])
    self.assertEqual(
        dataclasses.replace(disabled, enable=True).components,
        ["model", "loss"],
    )

    custom = compile_cls(components=["model"])
    self.assertEqual(custom.components, [])
    enabled = dataclasses.replace(custom, enable=True)
    self.assertEqual(enabled.components, ["model"])
    self.assertEqual(
        dataclasses.replace(enabled, enable=False).components, []
    )
    self.assertEqual(
        dataclasses.replace(enabled, components=["loss"]).components,
        ["loss"],
    )

  @parameterized.parameters(
      TpuTrainerCompileConfig, TpuGraphTrainerCompileConfig
  )
  def test_enable_assigned_after_construction_is_rejected(
      self, compile_cls
  ) -> None:
    # `components` follows `enable` only at construction; the TPU entry points
    # refuse an enabled config that would compile nothing.
    from torchtitan.experiments.tpu.tpu_job_config import validate_compile_components  # pylint: disable=g-import-not-at-top

    compile_config = compile_cls()
    validate_compile_components(compile_config)
    validate_compile_components(None)
    compile_config.enable = True
    self.assertEqual(compile_config.components, [])
    with self.assertRaisesRegex(ValueError, "compile.components is empty"):
      validate_compile_components(compile_config)
    validate_compile_components(dataclasses.replace(compile_cls(), enable=True))

    enabled = compile_cls(enable=True)
    enabled.enable = False
    with self.assertRaisesRegex(ValueError, "compile.enable is unset"):
      validate_compile_components(enabled)
    validate_compile_components(dataclasses.replace(enabled, enable=False))

  def test_cli_enable_compiles_a_recipe_that_leaves_compile_off(self) -> None:
    # tyro builds the parsed config from the recipe's default instance, whose
    # `components` is already empty. `--compile.enable` alone used to yield an
    # enabled config with no components, i.e. nothing compiled (flux_dev).
    args = [
        "--module=torchtitan.experiments.tpu.llama3",
        "--config=llama3_debugmodel",
    ]
    default = ConfigManager().parse_args(args)
    self.assertFalse(default.compile.enable)
    self.assertEqual(default.compile.components, [])

    enabled = ConfigManager().parse_args(args + ["--compile.enable"])
    self.assertTrue(enabled.compile.enable)
    self.assertEqual(enabled.compile.components, ["model", "loss"])

    model_only = ConfigManager().parse_args(
        args + ["--compile.enable", "--compile.components", "model"]
    )
    self.assertEqual(model_only.compile.components, ["model"])

  def test_graph_optimizer_compile_mode_is_cli_addressable(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.optimizer_compile=separate_graph",
    ])

    self.assertIsInstance(config.compile, TpuGraphTrainerCompileConfig)
    self.assertEqual(config.compile.optimizer_compile, "separate_graph")

  @parameterized.parameters("sac_and_offload", "full_and_offload")
  def test_scanning_rejects_generic_offload_policy(self, policy: str) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.memory_policy = typing.cast(
        typing.Any, policy
    )

    with self.assertRaisesRegex(ValueError, "full_and_scan_offload"):
      self._qwen3_graph_config(config)

  @parameterized.parameters("tpu_selective", "tpu_selective_and_offload")
  def test_scanning_passes_save_regions_to_the_scan_body(
      self, memory_policy: str
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.memory_policy = memory_policy
    config.compile.save_regions = ("attention.inner_attention",)

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()
    self.assertEqual(model.layers.save_regions, ("attention.inner_attention",))

  def test_scanning_takes_layer_output_alone(self) -> None:
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.experiments.tpu.qwen3_5.config_registry import (
        graph_trainer_qwen35_moe_debugmodel,
    )

    config = graph_trainer_qwen35_moe_debugmodel()
    config.compile.graph_split.enabled = False
    config.compile.use_scan_layers = True
    config.compile.memory_policy = "tpu_selective"
    config.compile.save_regions = ("layer_output",)
    # 8 layers = 2 periods: stacking refuses a segment that is exactly one period.
    config.model.layers *= 2

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()
    self.assertEqual(model.layers.stacks[0].period, 4)
    self.assertEqual(model.layers.save_regions, ("layer_output",))

  @parameterized.named_parameters(
      ("in_proj", ("layer_output", "gated_delta.in_proj")),
      ("core", ("layer_output", "gated_delta.core")),
  )
  def test_scanning_takes_gated_delta_save_regions(
      self, regions: tuple[str, ...]
  ) -> None:
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.qwen3_5.config_registry import (
        graph_trainer_qwen35_moe_debugmodel,
    )

    config = graph_trainer_qwen35_moe_debugmodel()
    config.compile.graph_split.enabled = False
    config.compile.use_scan_layers = True
    config.compile.memory_policy = "tpu_selective"
    config.compile.save_regions = regions
    config.model.layers *= 2

    with torch.device("meta"):
      model = self._qwen3_graph_config(config).model.build()
    self.assertEqual(model.layers.save_regions, regions)

  def test_scan_offload_takes_a_saved_region(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.use-scan-layers",
        "--compile.memory_policy=tpu_selective_and_offload",
        "--compile.save_regions", "attention.inner_attention",
        "--compile.scan_offload", "layer_input", "attention.inner_attention",
    ])

    self._qwen3_graph_config(config)
    self.assertEqual(
        config.compile.scan_offload,
        ("layer_input", "attention.inner_attention"),
    )

  def test_scan_offload_allows_layer_output_and_options(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.use-scan-layers",
        "--compile.memory_policy=tpu_selective_and_offload",
        "--compile.save_regions", "layer_output", "attention.inner_attention",
        "--compile.scan_offload", "layer_input", "layer_output",
        "--compile.scan_offload_min_bytes=536870912",
        "--compile.scan_offload_skip_last_layer_output",
    ])

    self._qwen3_graph_config(config)
    self.assertEqual(config.compile.scan_offload, ("layer_input", "layer_output"))
    self.assertEqual(config.compile.scan_offload_min_bytes, 536870912)
    self.assertTrue(config.compile.scan_offload_skip_last_layer_output)

  @parameterized.named_parameters(
      ("unknown_name", True, "tpu_selective_and_offload", ("layer_inputs",),
       "at most once"),
      # Only tpu_selective_and_offload saves a region.
      ("region_not_saved", True, "full_and_scan_offload",
       ("attention.inner_attention",), "not saved"),
      ("nothing", True, "tpu_selective_and_offload", (), "at least one"),
      ("layer_output_not_saved", True, "tpu_selective_and_offload",
       ("layer_input", "layer_output"), "not saved"),
      ("no_scan", False, "tpu_selective_and_offload",
       ("attention.inner_attention",), "only applies"),
  )
  def test_scan_offload_rejects(
      self, use_scan, policy, names, error
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.memory_policy = policy
    if policy == "tpu_selective_and_offload":
      config.compile.save_regions = ("attention.inner_attention",)
    config.compile.scan_offload = names

    with self.assertRaisesRegex(ValueError, error):
      self._qwen3_graph_config(config)

  @parameterized.named_parameters(
      ("negative_min_bytes", True, "tpu_selective_and_offload",
       ("layer_input",), -1, False, "0 or positive"),
      ("min_bytes_without_scan", False, "tpu_selective_and_offload",
       ("layer_input",), 1024, False, "only applies"),
      ("skip_last_without_scan", False, "tpu_selective_and_offload",
       ("layer_input",), 0, True, "only applies"),
      ("skip_last_without_layer_output", True, "tpu_selective_and_offload",
       ("layer_input",), 0, True, "requires 'layer_output'"),
  )
  def test_scan_offload_options_reject(
      self, use_scan, policy, names, min_bytes, skip_last, error
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.memory_policy = policy
    if policy == "tpu_selective_and_offload":
      config.compile.save_regions = ("attention.inner_attention",)
    config.compile.scan_offload = names
    config.compile.scan_offload_min_bytes = min_bytes
    config.compile.scan_offload_skip_last_layer_output = skip_last

    with self.assertRaisesRegex(ValueError, error):
      self._qwen3_graph_config(config)

  @parameterized.parameters(
      (False, 1024, 0, True),
      (True, -1, 0, True),
      (True, 1024, -1, True),
      (True, 1024, 0, False),
  )
  def test_scan_reduce_scatter_bucketing_rejects(
      self, use_scan, max_bytes, max_bucket_bytes, enable_passes
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_bucket_reduce_scatter_max_input_bytes = max_bytes
    config.compile.scan_bucket_reduce_scatter_max_bucket_bytes = (
        max_bucket_bytes
    )

    with self.assertRaisesRegex(ValueError, "must be 0"):
      self._qwen3_graph_config(config)

  @parameterized.parameters(
      (False, 1024, 0, True),
      (True, -1, 0, True),
      (True, 1024, -1, True),
      (True, 1024, 0, False),
  )
  def test_scan_all_gather_bucketing_rejects(
      self, use_scan, max_bytes, max_bucket_bytes, enable_passes
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_bucket_all_gather_max_output_bytes = max_bytes
    config.compile.scan_bucket_all_gather_max_bucket_bytes = max_bucket_bytes

    with self.assertRaisesRegex(ValueError, "must be 0"):
      self._qwen3_graph_config(config)

  @parameterized.parameters(
      (False, True, False, 1024, True),
      (True, True, False, 1024, False),
      (True, False, True, 1024, True),
      (True, True, False, -1, True),
  )
  def test_scan_expert_all_gathers_under_attn_rejects(
      self, use_scan, under_attn, under_attn_bwd, min_bytes, enable_passes
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_expert_all_gathers_under_attn = under_attn
    config.compile.scan_expert_all_gathers_under_attn_bwd = under_attn_bwd
    config.compile.scan_expert_all_gathers_under_attn_min_bytes = min_bytes

    with self.assertRaises(ValueError):
      self._qwen3_graph_config(config)

  @parameterized.parameters(
      (False, True, False),
      (True, False, False),
      (True, True, True),
  )
  def test_scan_backward_weight_prefetch_rejects(
      self, use_scan, enable_passes, under_attn_bwd
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_backward_weight_prefetch = True
    config.compile.scan_expert_all_gathers_under_attn = under_attn_bwd
    config.compile.scan_expert_all_gathers_under_attn_bwd = under_attn_bwd

    with self.assertRaisesRegex(
        ValueError, "scan_backward_weight_prefetch"
    ):
      self._qwen3_graph_config(config)

  @parameterized.parameters((False, True), (True, False))
  def test_scan_forward_weight_prefetch_rejects(self, use_scan, enable_passes):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_forward_weight_prefetch = True

    with self.assertRaisesRegex(ValueError, "scan_forward_weight_prefetch"):
      self._qwen3_graph_config(config)

  @parameterized.named_parameters(
      ("include_copy_views", True, 0, "scan_weight_prefetch_include_copy_views"),
      ("min_1d_bytes", False, 1048576, "scan_weight_prefetch_min_1d_bytes"),
      ("both", True, 1048576, "scan_weight_prefetch_include_copy_views"),
      ("negative_min_1d_bytes", False, -1, "scan_weight_prefetch_min_1d_bytes"),
  )
  def test_scan_weight_prefetch_options_rejects_without_prefetch(
      self, include_copy_views, min_1d_bytes, expected_msg
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.enable_passes = True
    config.compile.scan_weight_prefetch_include_copy_views = include_copy_views
    config.compile.scan_weight_prefetch_min_1d_bytes = min_1d_bytes

    with self.assertRaisesRegex(ValueError, expected_msg):
      self._qwen3_graph_config(config)

  @parameterized.named_parameters(
      ("forward_only", True, False),
      ("backward_only", False, True),
      ("both", True, True),
  )
  def test_scan_weight_prefetch_options_accept_with_prefetch(
      self, fwd_prefetch, bwd_prefetch
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.enable_passes = True
    config.compile.scan_forward_weight_prefetch = fwd_prefetch
    config.compile.scan_backward_weight_prefetch = bwd_prefetch
    config.compile.scan_weight_prefetch_include_copy_views = True
    config.compile.scan_weight_prefetch_min_1d_bytes = 1048576

    graph_config = self._qwen3_graph_config(config)
    self.assertTrue(graph_config.compile.scan_weight_prefetch_include_copy_views)
    self.assertEqual(
        graph_config.compile.scan_weight_prefetch_min_1d_bytes, 1048576
    )

  @parameterized.parameters(
      (False, True, 3, 1),
      (True, False, 3, 1),
      (True, True, 0, 1),
      (True, True, 1, 1),
      (True, True, 2, 1),
      (True, True, 3, 0),
  )
  def test_scan_backward_drop_pipeline_ties_rejects(
      self, use_scan, enable_passes, pipeline, barriers
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_backward_drop_pipeline_ties = True
    config.compile.scan_moe_pipeline = pipeline
    config.compile.scan_moe_pipeline_barriers = barriers

    with self.assertRaisesRegex(
        ValueError, "scan_backward_drop_pipeline_ties requires"
    ):
      self._qwen3_graph_config(config)

  @parameterized.parameters((False, True), (True, False))
  def test_scan_backward_ep_prefetch_rejects(
      self, use_scan: bool, enable_passes: bool
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_backward_ep_prefetch = True

    with self.assertRaisesRegex(ValueError, "scan_backward_ep_prefetch"):
      self._qwen3_graph_config(config)

  def test_scan_backward_drop_pipeline_ties_fence_gather_inputs_needs_drop(
      self,
  ):
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.enable_passes = True
    config.compile.scan_backward_drop_pipeline_ties_fence_gather_inputs = True

    with self.assertRaisesRegex(
        ValueError, "pipeline_ties_fence_gather_inputs requires"
    ):
      self._qwen3_graph_config(config)

  @parameterized.named_parameters(
      ("without_scan", False, True, False),
      ("without_enable_passes", True, False, False),
      ("with_scan_and_enable_passes", True, True, True),
  )
  def test_scan_fuse_fp32_grad_accum_validation(
      self, use_scan: bool, enable_passes: bool, should_accept: bool
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.enable_passes = enable_passes
    config.compile.scan_fuse_fp32_grad_accum = True

    if should_accept:
      graph_config = self._qwen3_graph_config(config)
      self.assertTrue(graph_config.compile.scan_fuse_fp32_grad_accum)
    else:
      with self.assertRaisesRegex(ValueError, "scan_fuse_fp32_grad_accum"):
        self._qwen3_graph_config(config)

  def test_scan_moe_cross_layer_valid(self) -> None:
    self.assertFalse(TpuGraphTrainerCompileConfig().scan_moe_cross_layer)
    config = qwen3_moe_235b_scan_proxy()
    config.compile.use_scan_layers = True
    config.compile.enable_passes = True
    config.compile.scan_moe_pipeline = 3
    config.compile.memory_policy = "tpu_selective_and_offload"
    config.compile.save_regions = ("layer_output",)
    config.compile.scan_offload = ("layer_input", "layer_output")
    config.compile.scan_moe_cross_layer = True

    graph_config = self._qwen3_graph_config(config)
    with torch.device("meta"):
      model = graph_config.model.build()
    self.assertTrue(model.layers.cross_layer_moe_carry)
    self.assertEqual(model.layers.save_regions, ("layer_output",))
    self.assertEqual(model.layers.stacks[0].moe_pipeline, 3)

    cli_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=qwen3_moe_235b_scan_proxy",
        "--compile.use-scan-layers",
        "--compile.scan-moe-pipeline=3",
        "--compile.memory_policy=tpu_selective_and_offload",
        "--compile.save_regions",
        "layer_output",
        "--compile.scan_offload",
        "layer_input",
        "layer_output",
        "--compile.scan-moe-cross-layer",
    ])
    self.assertTrue(cli_config.compile.scan_moe_cross_layer)
    self.assertEqual(cli_config.compile.scan_moe_pipeline, 3)
    self._qwen3_graph_config(cli_config)

  @parameterized.named_parameters(
      (
          "no_scan",
          False,
          3,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "use-scan-layers",
      ),
      (
          "pipeline_mode_0",
          True,
          0,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "scan_moe_pipeline=3",
      ),
      (
          "pipeline_mode_1",
          True,
          1,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "scan_moe_pipeline=3",
      ),
      (
          "pipeline_mode_2",
          True,
          2,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "scan_moe_pipeline=3",
      ),
      (
          "passes_disabled",
          True,
          3,
          False,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "enable_passes",
      ),
      (
          "memory_policy_pass_disabled",
          True,
          3,
          True,
          ["tag_with_memory_policy_pass"],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          False,
          "enable_passes",
      ),
      (
          "no_offload_policy",
          True,
          3,
          True,
          [],
          "tpu_selective",
          ("layer_output",),
          ("layer_input",),
          False,
          False,
          "tpu_selective_and_offload",
      ),
      (
          "missing_layer_output_save_region",
          True,
          3,
          True,
          [],
          "tpu_selective_and_offload",
          ("attention.inner_attention",),
          ("layer_input", "layer_output"),
          False,
          False,
          "save_regions",
      ),
      (
          "missing_layer_output_scan_offload",
          True,
          3,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input",),
          False,
          False,
          "scan_offload",
      ),
      (
          "ep_load_stats_enabled",
          True,
          3,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          True,
          False,
          "log_required_ep_capacity_factor",
      ),
      (
          "fp8_gather_quantized_weights",
          True,
          3,
          True,
          [],
          "tpu_selective_and_offload",
          ("layer_output",),
          ("layer_input", "layer_output"),
          False,
          True,
          "fp8_gather_quantized_weights",
      ),
  )
  def test_scan_moe_cross_layer_rejects(
      self,
      use_scan: bool,
      scan_moe_pipeline: int,
      enable_passes: bool,
      disable_passes: list[str],
      memory_policy: str,
      save_regions: tuple[str, ...],
      scan_offload: tuple[str, ...],
      log_ep_cap: bool,
      fp8_gather_quantized: bool,
      error: str,
  ) -> None:
    config = qwen3_moe_235b_scan_proxy()
    config.compile.use_scan_layers = use_scan
    config.compile.scan_moe_pipeline = scan_moe_pipeline
    config.compile.enable_passes = enable_passes
    config.compile.disable_passes = list(disable_passes)
    config.compile.memory_policy = memory_policy
    config.compile.save_regions = save_regions
    config.compile.scan_offload = scan_offload
    config.compile.scan_moe_cross_layer = True
    config.tpu_config.log_required_ep_capacity_factor = log_ep_cap
    if fp8_gather_quantized:
      assert config.model is not None
      for _, experts, _, _ in config.model.traverse(TpuGroupedExperts.Config):
        experts.fp8_gather_quantized_weights = True

    with self.assertRaisesRegex(ValueError, error):
      self._qwen3_graph_config(config)

  def test_scan_moe_cross_layer_allows_deferred_grad_reduce(self) -> None:
    config = qwen3_moe_235b_scan_proxy()
    config.compile.use_scan_layers = True
    config.compile.scan_moe_pipeline = 3
    config.compile.memory_policy = "tpu_selective_and_offload"
    config.compile.save_regions = ("layer_output",)
    config.compile.scan_offload = ("layer_input", "layer_output")
    config.compile.scan_moe_cross_layer = True
    config.compile.scan_deferred_grad_reduce = (
        "moe.routed_experts.inner_experts.w2_EFD",
    )

    graph_config = self._qwen3_graph_config(config)
    self.assertTrue(graph_config.compile.scan_moe_cross_layer)
    self.assertEqual(
        graph_config.compile.scan_deferred_grad_reduce,
        ("moe.routed_experts.inner_experts.w2_EFD",),
    )

  def test_scan_offload_warns_that_the_budget_is_ignored(self) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = True
    config.compile.memory_policy = "full_and_scan_offload"
    config.compile.cpu_offload_budget_gb = 4.5

    with self.assertLogs(level="WARNING") as logs:
      self._qwen3_graph_config(config)
    self.assertTrue(
        any("cpu_offload_budget_gb is ignored" in m for m in logs.output)
    )

  def test_offload_gdn_layers(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.memory_policy=tpu_selective_and_offload",
        "--compile.save_regions", "attention.inner_attention",
        "--compile.offload_gdn_layers=2",
    ])

    self._qwen3_graph_config(config)
    self.assertEqual(config.compile.offload_gdn_layers, 2)
    self.assertEqual(TpuGraphTrainerCompileConfig().offload_gdn_layers, 0)

  @parameterized.named_parameters(
      ("negative", False, "tpu_selective_and_offload", -1, "must be >= 0"),
      ("other_policy", False, "tpu_selective", 2, "only applies"),
      ("scan", True, "tpu_selective_and_offload", 2, "only applies"),
  )
  def test_offload_gdn_layers_rejects(
      self, use_scan, policy, offload_gdn_layers, error
  ) -> None:
    config = qwen3_8b()
    config.compile.use_scan_layers = use_scan
    config.compile.memory_policy = policy
    config.compile.save_regions = ("attention.inner_attention",)
    config.compile.offload_gdn_layers = offload_gdn_layers

    with self.assertRaisesRegex(ValueError, error):
      self._qwen3_graph_config(config)

  def test_expert_all_gathers_under_gdn(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.graph_split.expert_all_gathers_under_splash",
        "--compile.graph_split.expert_all_gathers_under_gdn",
        "--compile.foreach_grad_accum",
    ])
    graph_split = config.compile.graph_split
    self.assertTrue(graph_split.expert_all_gathers_under_gdn)
    self.assertTrue(config.compile.foreach_grad_accum)
    self._qwen3_graph_config(config)
    self.assertFalse(GraphSplitterConfig().expert_all_gathers_under_gdn)
    self.assertFalse(TpuGraphTrainerCompileConfig().foreach_grad_accum)

    config.compile.graph_split = dataclasses.replace(
        graph_split, expert_all_gathers_under_splash=False
    )
    with self.assertRaisesRegex(
        ValueError, "requires compile.graph_split.expert_all_gathers_under_"
    ):
      self._qwen3_graph_config(config)

  @parameterized.parameters(
      "default", "full", "eager", "sac_and_offload", "full_and_offload"
  )
  def test_cli_memory_policy_is_native(self, policy: str) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        f"--compile.memory_policy={policy}",
    ])

    self.assertIsInstance(graph_config, TpuGraphTrainer.Config)
    self.assertEqual(graph_config.compile.memory_policy, policy)

  def test_cpu_offload_controls_are_propagated(self) -> None:
    config = qwen3_8b()
    config.compile.memory_policy = "full_and_offload"
    config.compile.cpu_offload_budget_gb = 4.5

    self.assertEqual(config.compile.memory_policy, "full_and_offload")
    self.assertEqual(config.compile.cpu_offload_budget_gb, 4.5)
    passes = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        config,
    )
    pass_names = [
        getattr(graph_pass, "func", graph_pass).__name__
        for graph_pass in passes
    ]
    self.assertLess(
        pass_names.index("tag_with_memory_policy_pass"),
        pass_names.index("apply_cpu_offload_pass"),
    )
    self.assertLess(
        pass_names.index("apply_cpu_offload_pass"),
        pass_names.index("selective_activation_remat_pass"),
    )

  def test_cpu_offload_prefetch_requires_backward_split(self) -> None:
    config = qwen3_8b()
    config.compile.graph_split.cpu_offload_prefetch_executables = 1

    with self.assertRaisesRegex(ValueError, "requires a split backward graph"):
      GraphSplitter.from_trainer_config(
          config,
          optimizer_in_graph=False,
      )

    config.compile.graph_split.enabled = True
    config.compile.graph_split.forward_layers_per_executable = 1
    with self.assertRaisesRegex(ValueError, "requires a split backward graph"):
      GraphSplitter.from_trainer_config(
          config,
          optimizer_in_graph=False,
      )

    config.compile.graph_split.backward_partition_mode = "by_layer"
    splitter = GraphSplitter.from_trainer_config(
        config,
        optimizer_in_graph=False,
    )
    self.assertTrue(splitter.enabled)

  def test_negative_cpu_offload_budget_is_rejected(self) -> None:
    config = qwen3_8b()
    config.compile.cpu_offload_budget_gb = -0.1

    with self.assertRaisesRegex(ValueError, "must be nonnegative"):
      apply_tpu_graph_trainer_model_transforms(config)

  def test_tpu_selective_cli_is_native(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.memory_policy=tpu_selective",
        "--compile.save_regions",
        "moe.routing",
        "--compile.save_last_n_layers",
        "attention.inner_attention",
        "4",
    ])

    self.assertEqual(graph_config.compile.memory_policy, "tpu_selective")
    self.assertEqual(graph_config.compile.save_regions, ("moe.routing",))
    self.assertEqual(
        graph_config.compile.save_last_n_layers,
        {"attention.inner_attention": 4},
    )

  @parameterized.named_parameters(
      ("no_regions", "tpu_selective", (), {}, False, "needs a region"),
      ("unknown_region", "tpu_selective", ("moe.nope",), {}, False, "Unknown"),
      (
          "duplicate_layer_output",
          "tpu_selective",
          ("layer_output", "layer_output"),
          {},
          True,
          "Duplicate",
      ),
      (
          "layer_output_without_scan",
          "tpu_selective",
          ("layer_output",),
          {},
          False,
          "Unknown",
      ),
      (
          "gated_delta_in_proj_without_scan",
          "tpu_selective",
          ("gated_delta.in_proj",),
          {},
          False,
          "Unknown",
      ),
      (
          "gated_delta_core_without_scan",
          "tpu_selective",
          ("gated_delta.core",),
          {},
          False,
          "Unknown",
      ),
      (
          "region_in_both_fields",
          "tpu_selective",
          ("attention.inner_attention",),
          {"attention.inner_attention": 2},
          False,
          "in both",
      ),
      (
          "zero_layers",
          "tpu_selective",
          (),
          {"attention.inner_attention": 0},
          False,
          "positive integer",
      ),
      (
          "scan",
          "tpu_selective",
          ("feed_forward.w2",),
          {},
          True,
          "use-scan-layers",
      ),
      (
          "scan_unknown_region",
          "tpu_selective",
          ("moe.nope",),
          {},
          True,
          "use-scan-layers",
      ),
      (
          "scan_last_n_layers",
          "tpu_selective",
          (),
          {"attention.inner_attention": 2},
          True,
          "no compile.save_last_n_layers",
      ),
      (
          "regions_without_policy",
          "full",
          ("moe.routing",),
          {},
          False,
          "only apply",
      ),
      (
          "limits_without_policy",
          "full",
          (),
          {"attention.inner_attention": 2},
          False,
          "only apply",
      ),
  )
  def test_tpu_selective_rejects_bad_settings(
      self, policy, save_regions, last_n_layers, scanned, message
  ) -> None:
    config = qwen3_8b()
    config.compile.memory_policy = policy
    config.compile.save_regions = save_regions
    config.compile.save_last_n_layers = last_n_layers
    config.compile.use_scan_layers = scanned

    with self.assertRaisesRegex(ValueError, message):
      self._qwen3_graph_config(config)

  def test_negative_cpu_offload_executable_prefetch_is_rejected(self) -> None:
    config = qwen3_8b()
    config.compile.graph_split.cpu_offload_prefetch_executables = -1

    with self.assertRaisesRegex(ValueError, "must be nonnegative"):
      GraphSplitter.from_trainer_config(
          config,
          optimizer_in_graph=False,
      )

  def test_cli_remat_barriers_are_native(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.enable_remat_barriers",
    ])

    self.assertTrue(graph_config.compile.enable_remat_barriers)

  def test_cli_fsdp_barrier_policy_is_native(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.fsdp_barrier_policy=interleave",
    ])

    self.assertEqual(graph_config.compile.fsdp_barrier_policy, "interleave")

  def test_cli_fsdp_barrier_prefetch_distance_is_native(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.fsdp_barrier_prefetch_distance=2",
    ])

    self.assertEqual(graph_config.compile.fsdp_barrier_prefetch_distance, 2)

  def test_backward_layer_split_is_native(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--compile.graph_split.enabled",
        "--compile.graph_split.backward_partition_mode=by_layer",
        "--compile.graph_split.backward_layers_per_executable=2",
    ])

    self.assertEqual(
        graph_config.compile.graph_split.backward_partition_mode,
        "by_layer",
    )
    self.assertEqual(
        graph_config.compile.graph_split.backward_layers_per_executable,
        2,
    )
    splitter = GraphSplitter.from_trainer_config(
        graph_config, optimizer_in_graph=False
    )
    self.assertTrue(splitter.enabled)

  def test_layerwise_remat_barriers_compose_with_graph_split(self) -> None:
    config = qwen3_8b()
    config.compile.enable_remat_barriers = True
    config.compile.graph_split.enabled = True
    config.compile.graph_split.backward_partition_mode = "by_layer"
    config.compile.graph_split.backward_layers_per_executable = 2

    splitter = GraphSplitter.from_trainer_config(
        config,
        optimizer_in_graph=False,
    )

    self.assertTrue(splitter.enabled)

  def test_fsdp_barrier_policy_rejects_graph_split(self) -> None:
    config = qwen3_8b()
    config.compile.enable_remat_barriers = True
    config.compile.fsdp_barrier_policy = "prefetch"
    config.compile.graph_split.enabled = True
    config.compile.graph_split.backward_partition_mode = "by_layer"
    config.compile.graph_split.backward_layers_per_executable = 2

    with self.assertRaisesRegex(ValueError, "partition-boundary aware"):
      GraphSplitter.from_trainer_config(
          config,
          optimizer_in_graph=False,
      )

  def test_qwen3_8b_explicitly_uses_default_graph_policy(self) -> None:
    config = qwen3_8b()

    self.assertIsInstance(config.loss, PallasCrossEntropyLoss.Config)
    self.assertTrue(config.parallelism.enable_tpu_topo_mesh)
    self.assertEqual(config.compile.memory_policy, "default")
    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "never")
    splash = config.splash_attention_kernel
    self.assertEqual(splash.sa_q_layout, "SEQ_MINOR")
    self.assertEqual(splash.sa_k_layout, "SEQ_MINOR")
    self.assertEqual(splash.sa_v_layout, "HEAD_DIM_MINOR")
    self.assertEqual(splash.sa_block_kv_compute, 512)
    self.assertEqual(splash.sa_block_q_dkv, 2048)
    self.assertEqual(splash.sa_block_kv_dkv, 2048)

    self.assertIsInstance(config.loss, PallasCrossEntropyLoss.Config)

  def test_qwen3_8b_zero3_recipe_uses_whole_graph_fsdp_barriers(self) -> None:
    config = qwen3_8b_zero3()

    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "always")
    self.assertEqual(config.compile.memory_policy, "full")
    self.assertTrue(config.compile.enable_remat_barriers)
    self.assertEqual(config.compile.fsdp_barrier_policy, "interleave")
    self.assertEqual(config.compile.optimizer_compile, "in_graph")
    self.assertFalse(config.compile.graph_split.enabled)
    self.assertTrue(config.splash_attention_kernel.use_vmap_bwd)
    self.assertFalse(
        config.splash_attention_kernel.sa_use_document_aware_block_skipping
    )

  def test_unprotected_graph_trainer_zero3_is_rejected(self) -> None:
    config = qwen3_8b()
    config.parallelism.fsdp_reshard_after_forward = "always"

    with self.assertRaisesRegex(ValueError, "GraphTrainer ZeRO-3 requires"):
      self._qwen3_graph_config(config)

  @parameterized.named_parameters(
      ("fsdp_barriers", False, False, "prefetch"),
      ("graph_split", True, False, "none"),
      ("scan", False, True, "none"),
  )
  def test_graph_trainer_zero3_accepts_lifetime_boundary(
      self,
      use_graph_split: bool,
      use_scan_layers: bool,
      fsdp_barrier_policy: str,
  ) -> None:
    config = qwen3_8b()
    config.parallelism.fsdp_reshard_after_forward = "always"
    config.compile.graph_split.enabled = use_graph_split
    config.compile.use_scan_layers = use_scan_layers
    config.compile.fsdp_barrier_policy = fsdp_barrier_policy
    config.compile.enable_remat_barriers = fsdp_barrier_policy != "none"

    self._qwen3_graph_config(config)

  def test_qwen3_8b_maxtext_parity_recipe(self) -> None:
    config = qwen3_8b_maxtext_parity()

    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "always")
    self.assertEqual(config.training.mixed_precision_reduce, "bfloat16")
    self.assertFalse(config.compile.use_scan_layers)
    self.assertIn(
        "torchtitan.experiments.tpu.overrides.bf16_rope"
        ".tpu_activation_dtype_cossin_rope",
        config.override.imports,
    )
    splash = config.splash_attention_kernel
    self.assertTrue(splash.use_vmap_bwd)
    self.assertFalse(splash.sa_use_document_aware_block_skipping)
    self.assertEqual(splash.sa_q_layout, "SEQ_MINOR")
    self.assertEqual(splash.sa_k_layout, "SEQ_MINOR")
    self.assertEqual(splash.sa_v_layout, "HEAD_DIM_MINOR")
    self.assertEqual(splash.sa_block_kv_compute, 512)
    self.assertEqual(splash.sa_block_q_dkv, 2048)
    self.assertEqual(splash.sa_block_kv_dkv, 2048)

    graph_config = self._qwen3_graph_config(config)
    apply_overrides(graph_config.override, graph_config)
    assert graph_config.model is not None
    ropes = [layer.attention.rope for layer in graph_config.model.layers]
    self.assertTrue(ropes)
    self.assertTrue(
        all(
            isinstance(rope, TpuActivationDtypeCosSinRoPE.Config)
            for rope in ropes
        )
    )

  @parameterized.named_parameters(
      ("fp32_reduce", qwen3_32b, "float32", False),
      ("maxtext_parity", qwen3_32b_maxtext_parity, "bfloat16", True),
  )
  def test_qwen3_32b_recipes_reuse_8b_zero3_policy(
      self, recipe, reduce_dtype: str, bf16_rope: bool
  ) -> None:
    config = recipe()
    zero3 = qwen3_8b_zero3()

    assert config.model is not None
    self.assertFalse(config.model.enable_weight_tying)
    self.assertLen(config.model.layers, 64)
    self.assertLen(
        list(config.model.traverse(TpuPackedQKVLinear.Config)), 64
    )
    self.assertEqual(config.training.max_context_length, 4096)
    self.assertEqual(
        config.training.num_tokens_per_microbatch_per_dp_rank, 8 * 4096
    )
    self.assertEqual(config.training.num_tokens_per_train_step, 1024 * 4096)
    self.assertEqual(config.training.mixed_precision_reduce, reduce_dtype)
    self.assertEqual(config.parallelism, zero3.parallelism)
    self.assertEqual(config.tpu_config, zero3.tpu_config)
    self.assertEqual(
        config.compile,
        dataclasses.replace(zero3.compile, fsdp_barrier_policy="prefetch"),
    )
    self.assertEqual(
        config.splash_attention_kernel, zero3.splash_attention_kernel
    )
    self.assertEqual(
        "torchtitan.experiments.tpu.overrides.bf16_rope"
        ".tpu_activation_dtype_cossin_rope"
        in config.override.imports,
        bf16_rope,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.HIERARCHICAL_REDUCE_SCATTER
        },
        tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
    )
    self.assertEqual(config.libtpu_init_flags["xla_tpu_dvfs_p_state"], "7")

    graph_config = self._qwen3_graph_config(config)
    assert graph_config.model is not None
    self.assertFalse(graph_config.model.enable_weight_tying)
    self.assertLen(
        list(
            graph_config.model.traverse(TpuPackedQKVLinear.Config)
        ),
        64,
    )
    self.assertEqual(graph_config.compile.memory_policy, "full")

  def test_qwen3_32b_4x8x8_reduces_ffn_gradients_with_allreduce(self) -> None:
    config = qwen3_32b_4x8x8()
    base = qwen3_32b()

    self.assertEqual(config.training.num_tokens_per_train_step, 4096 * 4096)
    self.assertEqual(config.tpu_config, base.tpu_config)
    self.assertEqual(
        config.compile,
        dataclasses.replace(
            base.compile,
            fsdp_barrier_policy="interleave",
            fsdp_allreduce_slice_parameter_patterns=(
                "layers.*.feed_forward.w13.weight",
            ),
            fsdp_allreduce_slice_max_input_bytes=51200 * 5120 * 4,
        ),
    )
    self.assertEqual(config.libtpu_init_flags, base.libtpu_init_flags)
    self.assertEqual(_full_world_fsdp_size(config), 512)
    self._qwen3_graph_config(config)

  def _check_allreduce_slice_patterns(self, config) -> None:
    """Checks a recipe's all-reduce patterns as the pass does at compile time.

    ``apply_selected_reduce_scatter_allreduce_pass`` raises if a pattern
    selects no parameter gradient, if a selected gradient exceeds the byte
    limit in the reduction dtype, or if its dimension zero is not sharded over
    the world. This checks the same three things on the parameters of the model
    the recipe builds, without a device.
    """
    self.assertIsInstance(config, TpuGraphTrainer.Config)
    patterns = config.compile.fsdp_allreduce_slice_parameter_patterns
    max_input_bytes = config.compile.fsdp_allreduce_slice_max_input_bytes
    world_size = _full_world_fsdp_size(config)

    # The model config TpuGraphTrainer builds: its model transforms, then the
    # recipe's overrides. Modules patched in after the build
    # (`workarounds.apply_patches`) are not reproduced here.
    apply_tpu_graph_trainer_model_transforms(config)
    if config.override.imports:
      apply_overrides(config.override, config)
    assert config.model is not None
    with torch.device("meta"):
      model = config.model.build()
    # The trainer names each gradient after its trainable parameter.
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if parameter.requires_grad
    }
    patterns_by_name = {
        name: matching_parameter_patterns(name, patterns) for name in parameters
    }
    matched = {
        pattern for matches in patterns_by_name.values() for pattern in matches
    }
    self.assertEqual(
        [pattern for pattern in patterns if pattern not in matched],
        [],
        "patterns that select no parameter of the built model",
    )

    reduce_dtype = TORCH_DTYPE_MAP[config.training.mixed_precision_reduce]
    element_size = torch.finfo(reduce_dtype).bits // 8
    input_bytes = {
        name: parameters[name].numel() * element_size
        for name, matches in patterns_by_name.items()
        if matches
    }
    self.assertEqual(
        {
            name: size
            for name, size in input_bytes.items()
            if size > max_input_bytes
        },
        {},
        f"selected gradients larger than the {max_input_bytes}-byte limit",
    )
    self.assertEqual(
        {
            name: tuple(parameters[name].shape)
            for name in input_bytes
            if parameters[name].shape[0] % world_size
        },
        {},
        f"selected gradients whose dimension zero does not divide {world_size}",
    )

  def test_allreduce_slice_patterns_select_reducible_parameters(self) -> None:
    """Every recipe that sets all-reduce patterns passes the pass's checks."""
    checked = []
    for name, recipe in _tpu_graph_recipes():
      with self.subTest(recipe=name):
        config = recipe()
        compile_config = getattr(config, "compile", None)
        if not getattr(
            compile_config, "fsdp_allreduce_slice_parameter_patterns", ()
        ):
          continue
        checked.append(name)
        self._check_allreduce_slice_patterns(config)
    # The scan found the recipes, including the one pinned above.
    self.assertIn(
        f"{qwen3_config_registry.__name__}.{qwen3_32b_4x8x8.__name__}", checked
    )

  @parameterized.named_parameters(
      # (recipe, dense layers, MoE layers, routed experts, FSDP degree,
      #  sequences per rank)
      ("proxy_v6e8", "deepseek_v3_671b_proxy", 1, 3, 32, -1, 1),
      ("proxy_4x4x4", "deepseek_v3_671b_proxy_4x4x4", 1, 7, 256, 128, 8),
      ("proxy_4x4x8", "deepseek_v3_671b_proxy_4x4x8", 1, 7, 256, 256, 8),
      ("full_4x4x8", "deepseek_v3_671b_fsdp_4x4x8", 3, 58, 256, 256, 8),
      ("full_4x8x8", "deepseek_v3_671b_fsdp_4x8x8", 3, 58, 256, 512, 8),
  )
  def test_deepseek_v3_671b_recipes(
      self,
      recipe: str,
      num_dense_layers: int,
      num_moe_layers: int,
      num_experts: int,
      fsdp_degree: int,
      seqs_per_rank: int,
  ) -> None:
    config = getattr(deepseek_v3_config_registry, recipe)()

    assert config.model is not None
    model_config = config.model
    self.assertEqual(
        [layer.moe is None for layer in model_config.layers],
        [True] * num_dense_layers + [False] * num_moe_layers,
    )
    self.assertFalse(model_config.mtp_layers)
    moes = [moe for _, moe, _, _ in model_config.traverse(MoE.Config)]
    self.assertLen(moes, num_moe_layers)
    for moe in moes:
      self.assertEqual(moe.num_experts, num_experts)
      self.assertEqual(moe.router.gate.out_features, num_experts)
      # DeepSeek-V3's best 4 of 8 expert groups.
      self.assertEqual(
          (moe.router.num_expert_groups, moe.router.num_limited_groups),
          (8, 4),
      )
      self.assertIsNone(moe.router.aux_loss)
      self.assertIsNone(moe.load_balance_coeff)
    experts = [
        e for _, e, _, _ in model_config.traverse(TpuGroupedExperts.Config)
    ]
    self.assertLen(experts, num_moe_layers)
    for e in experts:
      self.assertTrue(e.use_pallas_grouped_mm)
      self.assertFalse(e.use_pallas_paired_grouped_mm)
      # The tiles that fit a TPU7x core's 63.94 MiB VMEM.
      self.assertEqual(
          (
              e.pallas_grouped_mm_tile_m,
              e.pallas_grouped_mm_tile_k,
              e.pallas_grouped_mm_tile_n,
              e.pallas_grouped_mm_w2_tgmm_tiling,
          ),
          (512, 1024, 0, (256, 1024, 3584)),
      )
    self.assertIsInstance(config.loss, PallasCrossEntropyLoss.Config)
    self.assertEqual(
        (
            config.optim.lr_scheduler.warmup_steps,
            config.optim.lr_scheduler.total_steps,
        ),
        (2000, 10000),
    )
    self.assertTrue(
        config.splash_attention_kernel.use_tokamax_splash_attention_kernel
    )
    self.assertEqual(
        (
            config.parallelism.data_parallel_shard_degree,
            config.parallelism.expert_parallel_degree,
        ),
        (fsdp_degree, 1),
    )
    self.assertEqual(
        config.training.num_tokens_per_microbatch_per_dp_rank,
        seqs_per_rank * 4096,
    )
    if fsdp_degree > 0:
      self.assertEqual(
          config.training.num_tokens_per_train_step,
          fsdp_degree * seqs_per_rank * 4096,
      )
      self.assertEqual(config.libtpu_init_flags["xla_tpu_dvfs_p_state"], "7")
      # Each layer's gradients reduce-scatter in bf16 inside its own executable.
      self.assertEqual(config.training.mixed_precision_reduce, "bfloat16")
    else:
      # TPU v6e: the TPU7x-sized expert tiles need more than v6e's 32 MiB
      # default scoped VMEM (58 MiB in W2's forward), and nothing else.
      self.assertEqual(
          config.libtpu_init_flags, {"xla_tpu_scoped_vmem_limit_kib": "65536"}
      )
    split = config.compile.graph_split
    self.assertEqual(split.backward_partition_mode, "by_layer")
    self.assertEqual(config.compile.memory_policy, "full_and_offload")

  def test_deepseek_v3_671b_mla_recipes_use_mla_attention(self) -> None:
    # TpuMLAAttentionConverter skips any Attention.Config subclass without a
    # warning, so a recipe change could leave an `_mla` recipe on Tokamax.
    recipes = sorted(
        name
        for name in dir(deepseek_v3_config_registry)
        if name.startswith("deepseek_v3_671b_") and name.endswith("_mla")
    )
    self.assertEqual(
        recipes,
        [
            "deepseek_v3_671b_fsdp_scan_4x8x8_mla",
            "deepseek_v3_671b_proxy_scan_mla",
        ],
    )
    for recipe in recipes:
      with self.subTest(recipe=recipe):
        config = getattr(deepseek_v3_config_registry, recipe)()
        assert config.model is not None
        self.assertEqual(
            {type(layer.attention) for layer in config.model.layers},
            {TpuMLAAttention.Config},
        )

  def test_deepseek_v3_671b_proxy_scan_mla_attn_fp8_saves_e4m3_output(
      self,
  ) -> None:
    registry = deepseek_v3_config_registry
    config = registry.deepseek_v3_671b_proxy_scan_mla_attn_fp8()
    self.assertTrue(config.compile.use_scan_layers)
    apply_tpu_graph_trainer_model_transforms(config)
    assert config.model is not None
    attentions = [layer.attention for layer in config.model.layers]
    self.assertEqual({type(a) for a in attentions}, {TpuMLAAttention.Config})
    self.assertTrue(all(a.save_output_fp8 for a in attentions))
    self.assertEqual(config.compile.memory_policy, "tpu_selective_and_offload")
    self.assertEqual(
        config.compile.save_regions, ("attention.inner_attention",)
    )
    # The `_mla` recipes keep the BF16 output.
    base = registry.deepseek_v3_671b_proxy_scan_mla()
    assert base.model is not None
    self.assertFalse(
        any(layer.attention.save_output_fp8
            for layer in base.model.layers)
    )

  def test_deepseek_v3_671b_mla_recipe_refuses_context_parallel(self) -> None:
    config = deepseek_v3_config_registry.deepseek_v3_671b_proxy_scan_mla()
    config.parallelism.context_parallel_degree = 2
    with self.assertRaisesRegex(
        NotImplementedError, "parallelism.context_parallel_degree=1"
    ):
      validate_tpu_context_parallel(config.model, config.parallelism)

  # The DeepSeek-V3 EP 16 scan recipe and its v6e proxy: each landed step
  # turns its switches on in both, and adds them here.
  _DSV3_SCAN_EP_SWITCHES = {
      "compile.use_scan_layers": True,
      "training.mixed_precision_reduce": "bfloat16",
      "optim.optimizer.implementation": "fused_opt_states_bf16",
      "tpu_config.ep_transport": "ring_of_experts",
      "tpu_config.ep_capacity_factor": 2.0,
      "tpu_config.ep_token_chunks": 2,
      "tpu_config.ep_roe_3d_tokens": True,
      "tpu_config.ep_chunk_dw_fp32": False,
      "tpu_config.ep_scale_before_down_proj": True,
      "compile.graph_split.enabled": False,
  }

  @parameterized.named_parameters(
      ("tpu7x_4x8x8", "deepseek_v3_671b_fsdp_scan_ep16_4x8x8", 16, (3, 58)),
      ("v6e_proxy", "deepseek_v3_671b_proxy_scan_ep", 8, (1, 3)),
  )
  def test_deepseek_v3_scan_ep_recipe_switches(
      self, recipe: str, ep_degree: int, scan_segment_lengths: tuple[int, int]
  ) -> None:
    config = getattr(deepseek_v3_config_registry, recipe)()

    self.assertEqual(config.parallelism.expert_parallel_degree, ep_degree)
    self.assertEqual(config.compile.scan_segment_lengths, scan_segment_lengths)
    for path, value in self._DSV3_SCAN_EP_SWITCHES.items():
      self.assertEqual(operator.attrgetter(path)(config), value, msg=path)
    model_config = config.model
    self.assertEqual(
        {type(layer.attention) for layer in model_config.layers},
        {TpuMLAAttention.Config},
    )
    # The routed experts take EP when the trainer builds the model.
    model_config.update_from_config(config=config)
    moes = [moe for _, moe, _, _ in model_config.traverse(MoE.Config)]
    self.assertNotEmpty(moes)
    for moe in moes:
      self.assertIs(type(moe.routed_experts), TpuRoutedExperts.Config)
    if ep_degree == 16:
      self.assertEqual(
          config.libtpu_init_flags[
              "xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes"
          ],
          "16384",
      )
      self.assertEqual(
          config.libtpu_init_flags["xla_tpu_offload_gather_to_sparsecore"],
          tpu_flags.REMOVE,
      )
      self.assertEqual(
          (
              config.training.num_tokens_per_microbatch_per_dp_rank,
              config.training.num_tokens_per_train_step,
          ),
          (32768, 16777216),
      )

  def test_deepseek_v3_671b_ep16_bf16_recipe_has_no_fp8(self) -> None:
    config = (
        deepseek_v3_config_registry.deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024()
    )
    parent = deepseek_v3_config_registry.deepseek_v3_671b_fsdp_scan_ep16_4x8x8()
    apply_tpu_graph_trainer_model_transforms(config)

    self.assertEqual(
        config.parallelism,
        dataclasses.replace(parent.parallelism, enable_tpu_ep_topo_mesh=True),
    )
    self.assertEqual(config.compile.scan_segment_lengths, (3, 58))
    self.assertEqual(config.training.mixed_precision_reduce, "float32")
    self.assertEqual(config.optim.optimizer.implementation, "fused")
    self.assertEqual(
        (
            config.training.num_tokens_per_microbatch_per_dp_rank,
            config.training.num_tokens_per_train_step,
        ),
        (2 * 4096, 1024 * 4096),
    )
    model_config = config.model
    for layer in model_config.layers:
      self.assertFalse(layer.attention.save_output_fp8)
      self.assertFalse(layer.attention.fused_output_quant)
    experts = [
        e for _, e, _, _ in model_config.traverse(TpuGroupedExperts.Config)
    ]
    self.assertLen(experts, 58)
    for e in experts:
      self.assertFalse(e.use_fp8_grouped_mm)
    for _, moe, _, _ in model_config.traverse(MoE.Config):
      self.assertEqual(moe.load_balance_coeff, 1e-3)
    # The routed experts take EP, and their token dispatcher, when the trainer
    # builds the model.
    model_config.update_from_config(config=config)
    routed_experts = [
        r for _, r, _, _ in model_config.traverse(TpuRoutedExperts.Config)
    ]
    self.assertLen(routed_experts, 58)
    for r in routed_experts:
      self.assertFalse(r.token_dispatcher.ep_quantize_token_all_gather)
      self.assertFalse(r.inner_experts.use_fp8_grouped_mm)
    self.assertTrue(config.compile.dual_sc_collectives.enabled)
    self.assertEqual(config.compile.dual_sc_collectives.pin_ops, ("ag",))
    self.assertEqual(config.compile.scan_moe_pipeline, 3)
    self.assertEqual(config.compile.scan_moe_pipeline_barriers, 2)
    self.assertTrue(config.compile.scan_native_all_gather_dim)
    self.assertTrue(config.compile.max_async_overlap)
    # Only the SC reduce-scatter latency multiplier is added to the parent's
    # libtpu flags.
    flags = dict(config.libtpu_init_flags)
    self.assertEqual(
        flags.pop("xla_tpu_sparse_core_reduce_scatter_latency_multiplier"), "6"
    )
    self.assertEqual(flags, dict(parent.libtpu_init_flags))

  def test_deepseek_v3_671b_ep16_bf16_gbs2048_recipe_changes_only_batch(
      self,
  ) -> None:
    config = (
        deepseek_v3_config_registry.deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs2048()
    )
    parent = (
        deepseek_v3_config_registry.deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024()
    )

    # Model configs hold init functions built per call, so they never compare
    # equal across two calls; compare everything else.
    self.assertEqual(
        dataclasses.replace(config, model=None),
        dataclasses.replace(
            parent,
            model=None,
            training=dataclasses.replace(
                parent.training,
                num_tokens_per_microbatch_per_dp_rank=4 * 4096,
                num_tokens_per_train_step=2048 * 4096,
            ),
        ),
    )

  @parameterized.parameters("gbs1024", "gbs2048")
  def test_deepseek_v3_671b_ep16_bf16_levers_recipe(self, gbs) -> None:
    registry = deepseek_v3_config_registry
    prefix = "deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_"
    config = getattr(registry, f"{prefix}levers_{gbs}")()
    parent = getattr(registry, f"{prefix}{gbs}")()

    assert config.model is not None
    experts = [
        e for _, e, _, _ in config.model.traverse(TpuGroupedExperts.Config)
    ]
    self.assertLen(experts, 58)
    for e in experts:
      self.assertFalse(e.use_fp8_grouped_mm)
      self.assertTrue(e.use_pallas_grouped_mm)
      self.assertTrue(e.use_kernel_native_weight_layout)
      self.assertTrue(e.use_gmm_v2)
      self.assertTrue(e.use_fused_w13)
      self.assertIsNotNone(e.gmm_v2_tilings)

    is_gbs1024 = gbs == "gbs1024"
    dual_sc = config.compile.dual_sc_collectives
    self.assertTrue(dual_sc.enabled)
    self.assertEqual(
        dual_sc.pin_ops,
        ("ag", "ep_rs", "efsdp_rs", "fsdp_rs")
        if is_gbs1024
        else ("ag", "ep_rs", "efsdp_rs"),
    )
    self.assertEqual(dual_sc.fsdp_group_sizes, (8, 32, 64, 128, 512))
    self.assertEqual(dual_sc.min_bytes, 4 * 1024**2)
    self.assertEqual(dual_sc.fsdp_rs_min_bytes, 48 * 1024**2)
    self.assertEqual(
        dual_sc.fsdp_rs_sc0_max_bytes, 128 * 1024**2 if is_gbs1024 else 0
    )
    self.assertEqual(dual_sc.layout_pin, "outer")
    deferred = (
        (
            "moe.routed_experts.inner_experts.w13_ED2F",
            "moe.routed_experts.inner_experts.w2_EFD",
            "attention.wo.weight",
            "attention.wq_b.weight",
            "attention.wkv_b.weight",
            "moe.shared_experts.w13.weight",
            "moe.shared_experts.w2.weight",
        )
        if is_gbs1024
        else (
            "moe.routed_experts.inner_experts.w13_ED2F",
            "moe.routed_experts.inner_experts.w2_EFD",
            "attention.wo.weight",
        )
    )
    expected_save_regions = (
        (
            "attention.inner_attention",
            "attention.wo",
            "attention.qkv_a",
            "feed_forward.w13",
            "moe.shared_experts.w13",
            "moe.routing",
            "moe.roe_routing",
            "layer_output",
        )
        if is_gbs1024
        else ("attention.inner_attention", "layer_output")
    )
    # Everything else is the parent recipe, including MAO and the batch.
    self.assertEqual(
        dataclasses.replace(config, model=None),
        dataclasses.replace(
            parent,
            model=None,
            dataloader=dataclasses.replace(
                parent.dataloader,
                balance_attention_window=256,
            ),
            tpu_config=dataclasses.replace(
                parent.tpu_config,
                ep_capacity_factor=2.0,
                ep_overflow_mode="chunked",
                ep_chunk_dw_fp32=not is_gbs1024,
                ep_roe_bf16_fused_bwd_gather=True,
                ep_roe_bf16_fused_fwd_gather=True,
                log_required_ep_capacity_factor=False,
            ),
            compile=dataclasses.replace(
                parent.compile,
                dual_sc_collectives=dual_sc,
                scan_deferred_grad_reduce=deferred,
                scan_backward_weight_prefetch=True,
                scan_forward_weight_prefetch=True,
                scan_weight_prefetch_include_copy_views=True,
                scan_weight_prefetch_min_1d_bytes=1024**2,
                scan_backward_drop_pipeline_ties=True,
                scan_backward_drop_pipeline_ties_fence_gather_inputs=True,
                scan_backward_ep_prefetch=True,
                fuse_tgmm_v2_dw_accum=is_gbs1024,
                max_async_overlap_allow_kor=is_gbs1024,
                scan_fuse_fp32_grad_accum=True,
                scan_replicate_1d_params=True,
                scan_moe_cross_layer=True,
                save_regions=expected_save_regions,
                scan_offload=("layer_input", "layer_output"),
                scan_offload_min_bytes=1,
            ),
            loss=(
                dataclasses.replace(
                    parent.loss,
                    fwd_block_sizes=(2048, 1024, 2048),
                )
                if isinstance(parent.loss, PallasCrossEntropyLoss.Config)
                else parent.loss
            ),
            env_vars=tpu_flags.merge_flags(
                parent.env_vars,
                {
                    "TT_MLA_SPLASH_FWD_BLOCK": "512",
                    "TT_MLA_SPLASH_BWD_BLOCK": "512",
                },
            ),
            libtpu_init_flags=tpu_flags.merge_flags(
                parent.libtpu_init_flags,
                xla_sink_broadcast_of_constant_into_while_loop=False,
                xla_tpu_enable_sparse_core_reduce_scatter_padding=True,
            ),
        ),
    )
    self.assertTrue(config.compile.max_async_overlap)

  @parameterized.parameters(
      ("deepseek_v3_671b_proxy_scan", "deepseek_v3_671b_proxy"),
      ("deepseek_v3_671b_proxy_scan_4x4x4", "deepseek_v3_671b_proxy_4x4x4"),
      ("deepseek_v3_671b_fsdp_scan_4x4x8", "deepseek_v3_671b_fsdp_4x4x8"),
      ("deepseek_v3_671b_fsdp_scan_4x8x8", "deepseek_v3_671b_fsdp_4x8x8"),
  )
  def test_deepseek_v3_671b_scan_recipes_override_what_scan_cannot_trace(
      self, recipe: str, splitter_recipe: str
  ) -> None:
    config = getattr(deepseek_v3_config_registry, recipe)()
    splitter = getattr(deepseek_v3_config_registry, splitter_recipe)()

    assert config.model is not None
    model_config = config.model
    num_dense_layers = sum(layer.moe is None for layer in model_config.layers)
    # The splitter recipe's layers, slice and flags, run as scans instead.
    self.assertLen(model_config.layers, len(splitter.model.layers))
    self.assertEqual(config.parallelism, splitter.parallelism)
    self.assertEqual(config.libtpu_init_flags, splitter.libtpu_init_flags)
    self.assertFalse(config.compile.graph_split.enabled)
    self.assertEqual(config.compile.memory_policy, "full_and_scan_offload")
    self.assertTrue(config.compile.use_scan_layers)
    self.assertEqual(
        config.compile.scan_segment_lengths,
        (num_dense_layers, len(model_config.layers) - num_dense_layers),
    )
    # A scan body can neither differentiate `view_as_complex` (MLA's RoPE) nor
    # write to the MoE token counter, so the overrides have to reach every one.
    apply_overrides(config.override, config)
    ropes = [rope for _, rope, _, _ in model_config.traverse(ComplexRoPE.Config)]
    self.assertNotEmpty(ropes)
    for rope in ropes:
      self.assertIsInstance(rope, TpuRealArithmeticComplexRoPE.Config)
    moes = [moe for _, moe, _, _ in model_config.traverse(MoE.Config)]
    self.assertLen(moes, len(model_config.layers) - num_dense_layers)
    for moe in moes:
      self.assertIsInstance(moe, TpuDiscardedTokenCounterMoE.Config)

  @parameterized.named_parameters(
      ("proxy_v6e8", "deepseek_v3_671b_proxy_scan"),
      ("full_4x4x8", "deepseek_v3_671b_fsdp_scan_4x4x8"),
      ("full_4x8x8", "deepseek_v3_671b_fsdp_scan_4x8x8"),
  )
  def test_deepseek_v3_671b_scan_aux_recipes(self, scan_recipe: str) -> None:
    """The scan recipe plus DeepSeek-V3's sequence-wise balance loss."""
    config = getattr(
        deepseek_v3_config_registry, scan_recipe.replace("_scan", "_scan_aux")
    )()

    assert config.model is not None
    # Upstream DeepSeek-V3's aux_loss_coeff 1e-3 and top 8 experts.
    want = MoELoadBalanceAuxLoss.Config(
        type="sequence_wise", top_k=8, coeff=1e-3
    )
    moes = [moe for _, moe, _, _ in config.model.traverse(MoE.Config)]
    self.assertTrue(moes)
    for moe in moes:
      self.assertEqual(moe.router.aux_loss, want)
    # The optimizer hooks are DeepSeek-V3's: the MoE load-balancing hook and
    # the aux-loss zero hook.
    self.assertIs(
        config.model._owner._register_optimizer_hooks.__func__,
        DeepSeekV3Model._register_optimizer_hooks.__func__,
    )

  def test_deepseek_v3_optimizer_hooks_run_with_the_sequence_aux_loss(
      self,
  ) -> None:
    """The zero hook skips the ``*_scan_aux`` loss, which has no buffer."""
    aux_loss = MoELoadBalanceAuxLoss(
        MoELoadBalanceAuxLoss.Config(
            type="sequence_wise",
            top_k=8,
            coeff=1e-3,
            global_batch_size=2,
            seq_len=8,
        )
    )
    hooks = []
    optimizers = SimpleNamespace(register_step_pre_hook=hooks.append)
    DeepSeekV3Model._register_optimizer_hooks(
        optimizers, [nn.Sequential(aux_loss)], None
    )
    self.assertTrue(hooks)
    for hook in hooks:
      hook()

  def test_deepseek_v3_prepare_model_config_sets_the_aux_loss_batch_size(
      self,
  ) -> None:
    """The batch size ``prepare_model_config`` sets reaches every aux loss."""
    config = deepseek_v3_config_registry.deepseek_v3_671b_proxy_scan_aux()
    seq_len = config.training.max_context_length
    # 2 sequences per rank x 4 DP ranks = 8 per microbatch; 32 per step.
    config.training.num_tokens_per_microbatch_per_dp_rank = 2 * seq_len
    config.training.num_tokens_per_train_step = 32 * seq_len

    prepare_model_config(config, dp_degree=4)

    aux_losses = [
        moe.router.aux_loss
        for _, moe, _, _ in config.model.traverse(MoE.Config)
    ]
    self.assertTrue(aux_losses)
    for aux_loss in aux_losses:
      self.assertEqual(aux_loss.global_batch_size, 32)
      self.assertEqual(aux_loss.seq_len, seq_len)
    # Callers without batch sizes (rl_nc_ray/trainer.py) still work.
    config.model.update_from_config(config=config)

  @parameterized.named_parameters(
      ("proxy_v6e8", "deepseek_v3_671b_proxy_scan"),
      ("full_4x4x8", "deepseek_v3_671b_fsdp_scan_4x4x8"),
      ("full_4x8x8", "deepseek_v3_671b_fsdp_scan_4x8x8"),
  )
  def test_deepseek_v3_671b_scan_fp8_linears_recipes_swap_only_the_linears(
      self, bf16_recipe: str
  ) -> None:
    # MLA projections, dense FFNs and shared experts become FP8 with a BF16
    # backward; the router gate and lm_head keep their BF16 config types.
    def linears(recipe: str) -> dict[str, Linear.Config]:
      config = getattr(deepseek_v3_config_registry, recipe)()
      assert config.model is not None
      return {
          fqn: linear
          for fqn, linear, _, _ in config.model.traverse(
              Linear.Config
          )
      }

    bf16 = linears(bf16_recipe)
    fp8 = linears(f"{bf16_recipe}_fp8_linears")

    # Every dense-layer and shared-expert FFN runs its FP8 w13 as one packed
    # projection (upstream's stacked FeedForward cannot build it).
    def ffns(recipe: str) -> dict[str, type]:
      config = getattr(deepseek_v3_config_registry, recipe)()
      assert config.model is not None
      return {
          fqn: type(ffn)
          for fqn, ffn, _, _ in config.model.traverse(FeedForward.Config)
      }

    bf16_ffns = ffns(bf16_recipe)
    fp8_ffns = ffns(f"{bf16_recipe}_fp8_linears")
    self.assertTrue(any(fqn.endswith(".shared_experts") for fqn in fp8_ffns))
    self.assertEqual(fp8_ffns.keys(), bf16_ffns.keys())
    for fqn, ffn_type in fp8_ffns.items():
      self.assertIs(ffn_type, TpuSingleProjPackedFeedForward.Config, fqn)

    self.assertFalse(
        any(isinstance(linear, TpuFp8Linear.Config) for linear in bf16.values())
    )
    self.assertEqual(fp8.keys(), bf16.keys())
    for fqn, linear in fp8.items():
      if fqn == "lm_head" or fqn.endswith(".router.gate"):
        self.assertIs(type(linear), type(bf16[fqn]), fqn)
        continue
      self.assertIsInstance(linear, TpuFp8Linear.Config, fqn)
      self.assertFalse(linear.fp8_grad_input, fqn)
      self.assertFalse(linear.fp8_grad_weight, fqn)
      self.assertEqual(
          (linear.in_features, linear.out_features),
          (bf16[fqn].in_features, bf16[fqn].out_features),
          fqn,
      )

  @parameterized.named_parameters(
      ("proxy_v6e8", "deepseek_v3_671b_proxy_scan_fp8_experts", 1, 3, 32, -1, 1, False),
      ("proxy_4x4x4", "deepseek_v3_671b_proxy_scan_4x4x4_fp8_experts", 1, 7, 256, 128, 1, True),
      ("proxy_ep8_4x4x4", "deepseek_v3_671b_proxy_scan_ep8_4x4x4_fp8_experts", 1, 7, 256, 128, 8, True),
      ("full_4x4x8", "deepseek_v3_671b_fsdp_scan_4x4x8_fp8_experts", 3, 58, 256, 256, 1, True),
      ("full_4x8x8", "deepseek_v3_671b_fsdp_scan_4x8x8_fp8_experts", 3, 58, 256, 512, 1, True),
      ("full_ep4_4x8x8", "deepseek_v3_671b_fsdp_scan_ep4_4x8x8_fp8_experts", 3, 58, 256, 512, 4, True),
      ("full_ep8_4x8x8", "deepseek_v3_671b_fsdp_scan_ep8_4x8x8_fp8_experts", 3, 58, 256, 512, 8, True),
      ("full_ep16_4x8x8", "deepseek_v3_671b_fsdp_scan_ep16_4x8x8_fp8_experts", 3, 58, 256, 512, 16, True),
  )
  def test_deepseek_v3_671b_fp8_expert_recipes(
      self,
      recipe: str,
      num_dense_layers: int,
      num_moe_layers: int,
      num_experts: int,
      fsdp_degree: int,
      ep_degree: int,
      fused_lhs_quant: bool,
  ) -> None:
    config = getattr(deepseek_v3_config_registry, recipe)()
    assert config.model is not None
    model_config = config.model
    self.assertTrue(config.compile.use_scan_layers)
    self.assertEqual(
        config.compile.scan_segment_lengths, (num_dense_layers, num_moe_layers)
    )
    self.assertEqual(
        (
            config.parallelism.data_parallel_shard_degree,
            config.parallelism.expert_parallel_degree,
        ),
        (fsdp_degree, ep_degree),
    )
    experts = [
        e for _, e, _, _ in model_config.traverse(TpuGroupedExperts.Config)
    ]
    self.assertLen(experts, num_moe_layers)
    for e in experts:
      self.assertEqual(e.num_experts, num_experts)
      self.assertTrue(e.use_fp8_grouped_mm)
      self.assertTrue(e.fp8_gather_quantized_weights)
      self.assertEqual(e.fp8_w13_fused_lhs_quant, fused_lhs_quant)
      self.assertEqual(e.fp8_use_gmm_v2, fused_lhs_quant)
      # Every non-zero M/K/N tile must be a 128-aligned exact divisor of
      # D=7168, F=2048, or 2F=4096; (0, 0, 0) delegates to v2 auto-tiling.
      for (tm, tk, tn), (k_dim, n_dim) in zip(
          e.fp8_w13_tilings, ((7168, 4096), (4096, 7168), (7168, 4096))
      ):
        if tm:
          self.assertEqual(tm % 128, 0)
        if tk:
          self.assertEqual(tk % 128, 0)
          self.assertEqual(k_dim % tk, 0)
        if tn:
          self.assertEqual(tn % 128, 0)
          self.assertEqual(n_dim % tn, 0)
      for (tm, tk, tn), (k_dim, n_dim) in zip(
          e.fp8_w2_tilings, ((2048, 7168), (7168, 2048), (2048, 7168))
      ):
        if tm:
          self.assertEqual(tm % 128, 0)
        if tk:
          self.assertEqual(tk % 128, 0)
          self.assertEqual(k_dim % tk, 0)
        if tn:
          self.assertEqual(tn % 128, 0)
          self.assertEqual(n_dim % tn, 0)
    routed_cfgs = [
        r for _, r, _, _ in model_config.traverse(TpuRoutedExperts.Config)
    ]
    self.assertLen(routed_cfgs, num_moe_layers)
    for r in routed_cfgs:
      self.assertTrue(r.scale_before_down_proj)
    dispatcher_cfgs = [
        d
        for _, d, _, _ in model_config.traverse(
            TpuAllToAllTokenDispatcher.Config
        )
    ]
    self.assertLen(dispatcher_cfgs, num_moe_layers)
    for d in dispatcher_cfgs:
      self.assertFalse(d.fuse_route_score_backward)
    self.assertEqual(config.parallelism.enable_tpu_ep_topo_mesh, ep_degree > 1)
    if ep_degree > 1:
      self.assertFalse(config.compile.compile_grad_norm)
      self.assertEqual(
          config.tpu_config.ep_transport,
          "ring_of_experts" if ep_degree == 16 else "auto",
      )
      self.assertEqual(config.tpu_config.ep_capacity_factor, 2.0)
      self.assertEqual(config.tpu_config.ep_token_chunks, 2)
      self.assertTrue(config.tpu_config.ep_roe_3d_tokens)
      self.assertTrue(config.tpu_config.ep_scale_before_down_proj)
      self.assertEqual(
          config.libtpu_init_flags["xla_tpu_enable_sparse_core_reduce_scatter_v2"],
          "true",
      )
      self.assertEqual(
          config.libtpu_init_flags[
              "xla_tpu_enable_sparse_core_collective_offload_3d_all_gather"
          ],
          "true",
      )
      self.assertNotIn(
          "xla_tpu_offload_gather_to_sparsecore", config.libtpu_init_flags
      )

  def test_fsdp_only_recipe_uses_fused_adamw_and_attention_tuning(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()

    self.assertEqual(config.optim.optimizer.implementation, "fused")
    self.assertTrue(
        config.splash_attention_kernel.use_tokamax_splash_attention_kernel
    )
    self.assertTrue(config.splash_attention_kernel.use_vmap_bwd)
    self.assertFalse(
        config.splash_attention_kernel.sa_use_document_aware_block_skipping
    )
    self.assertEqual(config.splash_attention_kernel.sa_q_layout, "SEQ_MINOR")
    self.assertEqual(config.splash_attention_kernel.sa_k_layout, "SEQ_MINOR")
    self.assertEqual(
        config.splash_attention_kernel.sa_v_layout,
        "HEAD_DIM_MINOR",
    )
    splash = config.splash_attention_kernel
    self.assertTrue(splash.use_batch_loop_fwd)
    self.assertEqual(splash.sa_num_stacked_q_heads, 8)
    self.assertEqual(
        (splash.sa_block_q, splash.sa_block_kv, splash.sa_block_kv_compute),
        (256, 512, 512),
    )

    self.assertEqual(config.splash_attention_kernel.sa_block_kv_compute, 512)
    self.assertEqual(config.splash_attention_kernel.sa_block_q_dkv, 2048)
    self.assertEqual(config.splash_attention_kernel.sa_block_kv_dkv, 2048)
    self.assertEqual(config.splash_attention_kernel.sa_block_kv_dkv_compute, 1024)
    assert config.model is not None
    dispatchers = list(
        config.model.traverse(TpuAllToAllTokenDispatcher.Config)
    )
    self.assertTrue(dispatchers)
    self.assertTrue(
        all(
            not dispatcher.fuse_route_score_backward
            for _, dispatcher, _, _ in dispatchers
        )
    )
    routed = list(config.model.traverse(TpuRoutedExperts.Config))
    self.assertTrue(routed)
    self.assertTrue(all(r.scale_before_down_proj for _, r, _, _ in routed))

  def test_fsdp_only_recipe_selects_attention_gradients_for_allreduce(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()

    self.assertSequenceEqual(
        config.compile.fsdp_allreduce_slice_parameter_patterns,
        (
            "layers.*.attention.qkv_linear.wqkv_packed.weight",
            "layers.*.attention.wo.weight",
        ),
    )
    self.assertEqual(
        config.compile.fsdp_allreduce_slice_max_input_bytes,
        40 * 1024**2,
    )
    pipeline = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        config,
    )
    pipeline_names = [
        getattr(getattr(step, "func", step), "__name__", "")
        for step in pipeline
    ]
    self.assertIn("apply_selected_reduce_scatter_allreduce_pass", pipeline_names)

  @parameterized.named_parameters(
      ("requires_simple_fsdp", "use_simple_fsdp", False, "SimpleFSDP"),
      (
          "rejects_dp_replication",
          "data_parallel_replicate_degree",
          2,
          "full-world FSDP",
      ),
      (
          "rejects_fixed_fsdp_degree",
          "data_parallel_shard_degree",
          64,
          "full-world FSDP",
      ),
      (
          "rejects_tensor_parallel",
          "tensor_parallel_degree",
          2,
          "full-world FSDP",
      ),
      (
          "rejects_context_parallel",
          "context_parallel_degree",
          2,
          "full-world FSDP",
      ),
      (
          "rejects_pipeline_parallel",
          "pipeline_parallel_degree",
          2,
          "full-world FSDP",
      ),
      (
          "rejects_expert_parallel",
          "expert_parallel_degree",
          2,
          "full-world FSDP",
      ),
  )
  def test_fsdp_allreduce_slice_rejects_unsupported_parallelism(
      self,
      field: str,
      value: bool | int,
      message: str,
  ) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()
    setattr(config.parallelism, field, value)

    with self.assertRaisesRegex(ValueError, message):
      apply_tpu_graph_trainer_model_transforms(config)

  def test_fsdp_allreduce_slice_allows_bf16_reductions(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()
    config.training.mixed_precision_reduce = "bfloat16"

    apply_tpu_graph_trainer_model_transforms(config)

  def test_attention_parity_recipe_adds_bf16_rope(self) -> None:
    graph_config = qwen3_moe_30b_fsdp_only_attention_parity_benchmark()
    self.assertIn(
        "torchtitan.experiments.tpu.overrides.bf16_rope"
        ".tpu_activation_dtype_cossin_rope",
        graph_config.override.imports,
    )
    assert graph_config.model is not None
    routed = list(
        graph_config.model.traverse(TpuRoutedExperts.Config)
    )
    self.assertTrue(routed)
    self.assertTrue(all(r.scale_before_down_proj for _, r, _, _ in routed))

    apply_overrides(graph_config.override, graph_config)
    assert graph_config.model is not None
    rope_configs = [
        layer.attention.rope for layer in graph_config.model.layers
    ]
    self.assertTrue(rope_configs)
    self.assertTrue(
        all(
            isinstance(rope, TpuActivationDtypeCosSinRoPE.Config)
            for rope in rope_configs
        )
    )

  def test_235b_recipe_stays_stackable_under_scan(self) -> None:
    config = qwen3_moe_235b_scan()

    assert config.model is not None
    self.assertLen(config.model.layers, 94)
    # Bias-based load balancing (#22) and the routing metrics (#28) both keep
    # per-layer state a scan body cannot hold.
    moes = list(config.model.traverse(MoE.Config))
    self.assertLen(moes, 94)
    self.assertTrue(all(moe.load_balance_coeff is None for _, moe, _, _ in moes))
    self.assertTrue(
        all(moe.router.aux_loss is not None for _, moe, _, _ in moes)
    )
    self.assertFalse(config.metrics.enable_moe_routing)
    # Clearing the coeff leaves a dead in-place write scan also rejects, so the
    # override has to reach every MoE.
    apply_overrides(config.override, config)
    self.assertTrue(
        all(
            isinstance(moe, TpuDiscardedTokenCounterMoE.Config)
            for _, moe, _, _ in config.model.traverse(MoE.Config)
        )
    )
    # The counter is the router's, so the router is what stops writing it.
    for _, moe, _, _ in config.model.traverse(MoE.Config):
      self.assertIs(type(moe.router), TpuDiscardedTokenCounterRouter.Config)

  @parameterized.named_parameters(
      (
          "deepseek_v3_proxy_scan",
          deepseek_v3_config_registry,
          "deepseek_v3_671b_proxy_scan",
          TpuDiscardedTokenCounterDeepSeekV3Router,
      ),
      (
          "deepseek_v3_fsdp_scan",
          deepseek_v3_config_registry,
          "deepseek_v3_671b_fsdp_scan_4x4x8",
          TpuDiscardedTokenCounterDeepSeekV3Router,
      ),
      (
          "qwen3_ep_testmodel",
          qwen3_config_registry,
          "graph_trainer_qwen3_moe_testmodel",
          TpuDiscardedTokenCounterRouter,
      ),
  )
  def test_scan_recipes_discard_the_router_token_counter(
      self, registry, recipe: str, router_cls: type
  ) -> None:
    """Under scan no router of these recipes may write `tokens_per_expert_E`."""
    config = getattr(registry, recipe)()
    override = (
        "torchtitan.experiments.tpu.overrides.discarded_token_counter"
        ".tpu_discarded_token_counter"
    )
    self.assertIn(override, config.override.imports)

    assert config.model is not None
    model_config = config.model
    # Only this override: the test is about which router each MoE ends up with.
    apply_overrides(OverrideConfig(imports=[override]), model_config)
    moes = list(model_config.traverse(MoE.Config))
    self.assertNotEmpty(moes)
    for _, moe, _, _ in moes:
      self.assertIs(type(moe), TpuDiscardedTokenCounterMoE.Config)
      self.assertIs(type(moe.router), router_cls.Config)

  def test_235b_splitter_uses_global_aux_loss(self) -> None:
    config = qwen3_moe_235b_fsdp_activation_offload_4x4x4()

    assert config.model is not None
    moes = list(config.model.traverse(MoE.Config))
    self.assertLen(moes, 94)
    for _, moe, _, _ in moes:
      self.assertIsNone(moe.load_balance_coeff)
      aux_loss = moe.router.aux_loss
      self.assertIsInstance(aux_loss, MoELoadBalanceAuxLoss.Config)
      assert isinstance(aux_loss, MoELoadBalanceAuxLoss.Config)
      self.assertEqual(aux_loss.type, "batch_wise")
      self.assertEqual(aux_loss.coeff, 1e-3)
      self.assertEqual(aux_loss.top_k, moe.router.top_k)

  def test_30b_global_aux_recipe_uses_global_batch_aux_loss(self) -> None:
    # 30B-A3B-global-aux (and the fsdp_only recipes derived from it) must get
    # the fork's global-batch loss, not upstream's microbatch-wise one.
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()

    assert config.model is not None
    self.assertTrue(config.metrics.enable_moe_routing)
    moes = list(config.model.traverse(MoE.Config))
    self.assertLen(moes, 48)
    for _, moe, _, _ in moes:
      self.assertIsNone(moe.load_balance_coeff)
      aux_loss = moe.router.aux_loss
      self.assertIsInstance(aux_loss, MoELoadBalanceAuxLoss.Config)
      assert isinstance(aux_loss, MoELoadBalanceAuxLoss.Config)
      self.assertEqual(aux_loss.type, "batch_wise")
      self.assertEqual(aux_loss.coeff, 1e-3)
      self.assertEqual(aux_loss.top_k, moe.router.top_k)

  def test_235b_uses_tuned_tokamax_splash_attention(self) -> None:
    for name, config in (
        ("splitter", qwen3_moe_235b_fsdp_activation_offload_4x4x4()),
        ("splitter_maxtext", qwen3_moe_235b_fsdp_activation_offload_maxtext_4x4x4()),
        ("scan", qwen3_moe_235b_scan()),
    ):
      with self.subTest(name):
        splash = config.splash_attention_kernel
        self.assertTrue(splash.use_tokamax_splash_attention_kernel)
        self.assertFalse(splash.sa_use_document_aware_block_skipping)
        self.assertTrue(splash.use_batch_loop_fwd)
        self.assertEqual(splash.sa_num_stacked_q_heads, 16)
        self.assertEqual(
            (splash.sa_block_q, splash.sa_block_kv, splash.sa_block_kv_compute),
            (128, 512, 512),
        )

  def test_235b_4x4x4_reduce_scatter_policy(self) -> None:
    config = qwen3_moe_235b_fsdp_activation_offload_4x4x4()

    graph_split = config.compile.graph_split
    self.assertEqual(graph_split.backward_partition_mode, "fsdp_pipeline")
    self.assertEqual(graph_split.pipeline_kinds, ("rs",))
    apply_tpu_graph_trainer_model_transforms(config)
    # Knobs that would leave the split unchanged are rejected.
    for mode, kinds, message in (
        ("by_layer", ("rs",), "applies only to"),
        ("fsdp_pipeline", (), "is empty"),
    ):
      with self.subTest(mode=mode, kinds=kinds):
        config.compile.graph_split = dataclasses.replace(
            graph_split, backward_partition_mode=mode, pipeline_kinds=kinds
        )
        with self.assertRaisesRegex(ValueError, message):
          apply_tpu_graph_trainer_model_transforms(config)
    config.compile.graph_split = graph_split

    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.HIERARCHICAL_REDUCE_SCATTER
        },
        tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
    )

  @parameterized.named_parameters(
      ("scan", qwen3_moe_235b_scan),
      ("activation_offload", qwen3_moe_235b_fsdp_activation_offload_maxtext),
  )
  def test_235b_recipes_keep_graph_trainer_model_config(self, recipe) -> None:
    config = recipe()
    assert config.model is not None
    self.assertIsInstance(
        config.model, TpuGraphTrainerQwen3Model.Config
    )

  def test_235b_scan_recipe_packs_qkv(self) -> None:
    config = qwen3_moe_235b_scan()

    assert config.model is not None
    self.assertLen(
        list(config.model.traverse(TpuPackedQKVLinear.Config)), 94
    )
    # The scanned graph-trainer model keeps the packed projection.
    graph_config = self._qwen3_graph_config(config)
    self.assertLen(
        list(graph_config.model.traverse(TpuPackedQKVLinear.Config)),
        94,
    )

  def test_235b_scan_fp8_keeps_route_scores_after_the_experts(self) -> None:
    # The FP8 fused SwiGLU + W2 op cannot apply the routing scores before W2,
    # so the recipe multiplies them after the experts instead.
    config = qwen3_moe_235b_scan_fp8()

    assert config.model is not None
    model = config.model
    experts = list(model.traverse(TpuGroupedExperts.Config))
    self.assertLen(experts, 94)
    self.assertTrue(all(e.use_fp8_grouped_mm for _, e, _, _ in experts))
    # The recipe targets v7x, so it turns on in-kernel W1/W3 quantization.
    self.assertTrue(all(e.fp8_w13_fused_lhs_quant for _, e, _, _ in experts))
    routed = list(model.traverse(TpuRoutedExperts.Config))
    self.assertLen(routed, 94)
    self.assertFalse(any(r.scale_before_down_proj for _, r, _, _ in routed))
    dispatchers = list(model.traverse(TpuAllToAllTokenDispatcher.Config))
    self.assertLen(dispatchers, 94)
    self.assertTrue(
        all(d.fuse_route_score_backward for _, d, _, _ in dispatchers)
    )

  def test_235b_recipe_matches_the_maxtext_shape(self) -> None:
    config = qwen3_moe_235b_scan()

    # local_batch_size is now
    # num_tokens_per_microbatch_per_dp_rank // max_context_length.
    self.assertEqual(
        config.training.num_tokens_per_microbatch_per_dp_rank
        // config.training.max_context_length,
        16,
    )
    self.assertEqual(config.training.max_context_length, 4096)
    self.assertTrue(config.compile.use_scan_layers)
    self.assertEqual(
        config.compile.memory_policy, "full_and_scan_offload"
    )
    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "always")
    for group in (
        tpu_flags.ICI_AG_PIPELINING,
        tpu_flags.SPARSECORE_ASYNC_ALL_GATHER,
    ):
      self.assertEqual(
          {name: config.libtpu_init_flags[name] for name in group}, group
      )
    self.assertEqual(
        config.libtpu_init_flags["xla_tpu_enable_ici_rs_pipelining"], "true"
    )
    # Raised from SELECTIVE_ICI_RS_PIPELINING's 1024 to cover the expert
    # gradient reduce-scatters.
    self.assertEqual(
        config.libtpu_init_flags["xla_tpu_ici_rs_pipelining_threshold_kib"],
        "32768",
    )
    self.assertEqual(
        config.libtpu_init_flags[
            "xla_tpu_layer_scheduler_min_compute_latency_for_backward_pass"
        ],
        "25000000",
    )
    self.assertEqual(
        config.libtpu_init_flags["xla_tpu_copy_insertion_use_region_analysis"],
        "true",
    )
    self.assertEqual(
        config.libtpu_init_flags[
            "xla_tpu_copy_insertion_use_region_analysis_limit"
        ],
        "1000",
    )

  def test_235b_proxy_keeps_the_layer_shape_and_drops_the_count(self) -> None:
    proxy = qwen3_moe_235b_scan_proxy()

    assert proxy.model is not None
    self.assertLen(proxy.model.layers, 12)
    # The 32x global-to-local ratio, now in token counts: both sides scale by
    # the same max_context_length, so the ratio carries over unchanged.
    self.assertEqual(
        proxy.training.num_tokens_per_train_step,
        32 * proxy.training.num_tokens_per_microbatch_per_dp_rank,
    )

  def test_235b_maxtext_twin_changes_only_the_two_numerics_knobs(self) -> None:
    base = qwen3_moe_235b_scan()
    maxtext = qwen3_moe_235b_scan_maxtext()

    self.assertEqual(base.training.mixed_precision_reduce, "float32")
    self.assertEqual(maxtext.training.mixed_precision_reduce, "bfloat16")
    self.assertEqual(
        set(maxtext.override.imports) - set(base.override.imports),
        {
            "torchtitan.experiments.tpu.overrides.bf16_rope"
            ".tpu_activation_dtype_cossin_rope"
        },
    )
    assert base.model is not None and maxtext.model is not None
    # Scaling routes before W2 is not a numerics knob: both scan recipes and
    # the splitter use it.
    splitter = qwen3_moe_235b_fsdp_activation_offload_4x4x4()
    for config in (base, maxtext, splitter):
      assert config.model is not None
      routed = list(config.model.traverse(TpuRoutedExperts.Config))
      self.assertLen(routed, 94)
      self.assertTrue(all(r.scale_before_down_proj for _, r, _, _ in routed))
    # Everything the base recipe works around is inherited, not re-derived.
    self.assertEqual(len(maxtext.model.layers), len(base.model.layers))
    self.assertEqual(
        maxtext.training.num_tokens_per_microbatch_per_dp_rank
        // maxtext.training.max_context_length,
        16,
    )
    self.assertTrue(maxtext.compile.use_scan_layers)

  def test_optimizer_implementation_cli_override_is_authoritative(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=qwen3_8b",
        "--optimizer.implementation=fused",
    ])

    self.assertEqual(config.optim.optimizer.implementation, "fused")

  def test_qwen3_30b_fsdp_profile_explicitly_uses_zero2(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_profile()

    self.assertEqual(config.compile.memory_policy, "tpu_selective")
    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "never")

  def test_qwen3_30b_fsdp_recipe_saves_routing_and_splash(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_benchmark()

    self.assertEqual(config.compile.memory_policy, "tpu_selective")
    self.assertEqual(
        config.compile.save_regions,
        ("moe.routing", "attention.inner_attention"),
    )
    self.assertEqual(config.compile.save_last_n_layers, {})
    self._qwen3_graph_config(config)

  def test_qwen3_30b_fsdp_recipe_opts_out_to_full_from_cli(self) -> None:
    # The opt-out documented in the recipe README.
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=qwen3_moe_30b_fsdp_only_full_ac_benchmark",
        "--compile.memory_policy=full",
        "--compile.save_regions",
    ])

    self.assertEqual(graph_config.compile.memory_policy, "full")
    self.assertEqual(graph_config.compile.save_regions, ())

  def test_qwen3_30b_fsdp_recipe_limits_splash_to_last_layers_from_cli(
      self,
  ) -> None:
    # The partial save documented in the recipe README.
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=qwen3_moe_30b_fsdp_only_full_ac_benchmark",
        "--compile.save_regions",
        "moe.routing",
        "--compile.save_last_n_layers",
        "attention.inner_attention",
        "24",
    ])

    self.assertEqual(graph_config.compile.memory_policy, "tpu_selective")
    self.assertEqual(graph_config.compile.save_regions, ("moe.routing",))
    self.assertEqual(
        graph_config.compile.save_last_n_layers,
        {"attention.inner_attention": 24},
    )

  @parameterized.parameters(
      name
      for name in dir(qwen3_config_registry)
      if name.startswith("qwen3_moe_235b")
  )
  def test_qwen3_235b_recipes_keep_their_own_memory_policy(self, name) -> None:
    # The 235B recipes start from the 30B benchmark recipe, whose
    # tpu_selective saves were measured only on 30B.
    config = getattr(qwen3_config_registry, name)()

    self.assertNotEqual(config.compile.memory_policy, "tpu_selective")
    self.assertEqual(config.compile.save_regions, ())
    # The model transforms validate the memory settings.
    self._qwen3_graph_config(config)

  def test_qwen3_moe_fsdp_uses_pallas_cross_entropy(self) -> None:
    config = qwen3_moe_30b_fsdp_only_full_ac_profile()

    self.assertIsInstance(config.loss, PallasCrossEntropyLoss.Config)

  @parameterized.parameters(
      llama3_8b,
      llama3_70b,
      llama3_405b,
      sft_llama3_8b_metamath,
  )
  def test_llama3_recipe_uses_pallas_cross_entropy(self, recipe) -> None:
    """`loss_kernel.use_loss_kernel` is the route that does not survive here.

    It patches `lm_head` a second time, behind the graph trainer's back.
    """
    config = recipe()

    self.assertIsInstance(config.loss, PallasCrossEntropyLoss.Config)
    self.assertFalse(config.loss_kernel.use_loss_kernel)

  @parameterized.parameters(
      llama3_8b_scan,
      llama3_70b_scan,
      llama3_405b_scan,
  )
  def test_scan_recipe_sets_the_whole_lane(self, recipe) -> None:
    """Every field here is load-bearing and silent when missing.

    Without `full_and_scan_offload` 405B does not compile, and f32 Adam moments
    cost 12.7 GiB that sequence 8192 needs.
    """
    config = recipe()

    self.assertIsInstance(config, TpuGraphTrainer.Config)
    self.assertTrue(config.compile.use_scan_layers)
    self.assertEqual(config.compile.mode, "aot_fx_trace")
    self.assertEqual(
        config.compile.memory_policy, "full_and_scan_offload"
    )
    self.assertEqual(config.optim.optimizer.implementation, "fused_opt_states_bf16")
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.SELECTIVE_ICI_RS_PIPELINING
        },
        tpu_flags.SELECTIVE_ICI_RS_PIPELINING,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.ICI_AG_PIPELINING
        },
        tpu_flags.ICI_AG_PIPELINING,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.HIERARCHICAL_REDUCE_SCATTER
        },
        tpu_flags.HIERARCHICAL_REDUCE_SCATTER,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.SPARSECORE_ASYNC_ALL_GATHER
        },
        tpu_flags.SPARSECORE_ASYNC_ALL_GATHER,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER
        },
        tpu_flags.SPARSECORE_LATENCY_HIDING_SCHEDULER,
    )
    self.assertEqual(
        {
            name: config.libtpu_init_flags[name]
            for name in tpu_flags.CONVOLUTION_UNFUSING
        },
        tpu_flags.CONVOLUTION_UNFUSING,
    )
    self.assertEqual(
        config.libtpu_init_flags["xla_tpu_copy_insertion_use_region_analysis"],
        "true",
    )
    self.assertEqual(
        config.libtpu_init_flags[
            "xla_tpu_copy_insertion_use_region_analysis_limit"
        ],
        "1000",
    )

  @parameterized.parameters(
      llama3_8b,
      llama3_70b,
      llama3_405b,
  )
  def test_layerwise_recipe_stays_off_the_graph_trainer(self, recipe) -> None:
    """The production lane is layerwise; adding a `_scan` twin must not move it."""
    self.assertNotIsInstance(recipe(), TpuGraphTrainer.Config)

  @parameterized.parameters(
      llama3_debugmodel,
      llama3_1b,
      llama3_8b,
      llama3_8b_scan,
      llama3_70b,
      llama3_70b_scan,
      llama3_405b,
      llama3_405b_scan,
      sft_llama3_8b_metamath,
  )
  def test_llama3_recipe_overrides_complex_rope(self, recipe) -> None:
    """A recipe without it cannot run its decoder loop as a `scan`."""
    config = recipe()
    graph_config = (
        config
        if isinstance(config, TpuGraphTrainer.Config)
        else TpuGraphTrainer.Config.from_tpu_trainer_config(
            config, llama3_gt.build_model_config
        )
    )

    self.assertIn(
        "torchtitan.experiments.tpu.overrides.real_rope"
        ".tpu_real_arithmetic_complex_rope",
        graph_config.override.imports,
    )
    apply_overrides(graph_config.override, graph_config)
    assert graph_config.model is not None
    with torch.device("meta"):
      model = graph_config.model.build()
    ropes = [m for m in model.modules() if isinstance(m, ComplexRoPE)]
    self.assertNotEmpty(ropes)
    for rope in ropes:
      self.assertIsInstance(rope, TpuRealArithmeticComplexRoPE)

  @parameterized.parameters(
      (qwen3_8b, qwen3_gt),
      (qwen3_moe_30b_fsdp_only_full_ac_profile, qwen3_gt),
      (llama3_8b, llama3_gt),
      (llama3_70b, llama3_gt),
      (llama3_405b, llama3_gt),
      (sft_llama3_8b_metamath, llama3_gt),
  )
  def test_pallas_loss_recipe_overrides_lm_head(self, recipe, module) -> None:
    config = recipe()
    graph_config = (
        config
        if isinstance(config, TpuGraphTrainer.Config)
        else TpuGraphTrainer.Config.from_tpu_trainer_config(
            config, module.build_model_config
        )
    )

    self.assertFalse(
        graph_config.compile.enable
        and "loss" in graph_config.compile.components
    )

    self.assertIn(
        "torchtitan.experiments.tpu.overrides.fused_loss.fused_loss_lm_head",
        graph_config.override.imports,
    )
    apply_overrides(graph_config.override, graph_config)
    assert graph_config.model is not None
    lm_head_config = graph_config.model.lm_head
    self.assertIsInstance(lm_head_config, FusedLossLinearWrapper.Config)

    with torch.device("meta"):
      model = graph_config.model.build()
    self.assertIsInstance(model.lm_head, FusedLossLinearWrapper)
    self.assertEqual(
        [name for name in model.state_dict() if name.endswith("lm_head.weight")],
        ["lm_head.weight"],
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer_params = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    self.assertTrue(
        any(parameter is model.lm_head.weight for parameter in optimizer_params)
    )

  def test_fused_loss_linear_wrapper_contract(self) -> None:
    param_init = {"weight": lambda weight: nn.init.constant_(weight, 0.25)}
    sharding_config = object()
    linear_config = Linear.Config(
        in_features=4,
        out_features=8,
        param_init=param_init,
        sharding_config=sharding_config,
    )
    config = fused_loss_lm_head(linear_config)

    self.assertIs(config.param_init, linear_config.param_init)
    self.assertIs(config.sharding_config, linear_config.sharding_config)
    lm_head = config.build()
    lm_head.init_states()
    hidden = torch.randn(2, 4)
    output, output_weight = lm_head(hidden)

    self.assertIs(output, hidden)
    self.assertEqual(list(lm_head.state_dict()), ["weight"])
    torch.testing.assert_close(
        lm_head.weight,
        torch.full_like(lm_head.weight, 0.25),
    )
    torch.testing.assert_close(output_weight, lm_head.weight.t())

  def test_qwen3_moe_ep_keeps_plain_cross_entropy(self) -> None:
    config = qwen3_moe_30b()

    self.assertIsInstance(config.loss, CrossEntropyLoss.Config)

  def test_chunked_loss_is_rejected(self) -> None:
    graph_config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
    ])
    graph_config.loss = ChunkedLossWrapper.Config()

    with self.assertRaisesRegex(
        ValueError, "TPU GraphTrainer does not support ChunkedLossWrapper"
    ):
      TpuGraphTrainer(graph_config)

  def test_remat_barriers_support_in_graph_optimizer(self) -> None:
    graph_config = qwen3_8b()
    graph_config.compile.enable_remat_barriers = True
    graph_config.compile.fsdp_barrier_policy = "interleave"
    graph_config.compile.fsdp_barrier_prefetch_distance = 2
    graph_config.compile.optimizer_compile = "in_graph"

    passes = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        graph_config,
    )
    pass_names = [
        getattr(graph_pass, "func", graph_pass).__name__ for graph_pass in passes
    ]

    self.assertIn("apply_tpu_remat_schedule", pass_names)
    self.assertEqual(pass_names[0], "remove_parameter_gradient_markers_pass")
    self.assertLess(
        pass_names.index("apply_tpu_remat_schedule"),
        pass_names.index("apply_tpu_remat_fsdp_all_gather_schedule"),
    )
    self.assertLess(
        pass_names.index("schedule_fsdp_comms_to_dense_regions_pass"),
        pass_names.index("apply_tpu_fsdp_rs_deadline_schedule"),
    )
    fsdp_barrier_pass = next(
        graph_pass
        for graph_pass in passes
        if getattr(graph_pass, "func", graph_pass).__name__
        == "apply_tpu_remat_fsdp_all_gather_schedule"
    )
    self.assertEqual(fsdp_barrier_pass.keywords["prefetch_distance"], 2)

  @parameterized.parameters(
      ("none", False, False),
      ("prefetch", True, False),
      ("interleave", True, True),
  )
  def test_fsdp_barrier_policy_selects_passes(
      self,
      policy: str,
      has_prefetch: bool,
      has_interleave: bool,
  ) -> None:
    graph_config = qwen3_8b()
    graph_config.compile.enable_remat_barriers = True
    graph_config.compile.fsdp_barrier_policy = policy
    passes = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        graph_config,
    )
    pass_names = {
        getattr(graph_pass, "func", graph_pass).__name__ for graph_pass in passes
    }

    self.assertEqual(
        "apply_tpu_remat_fsdp_all_gather_schedule" in pass_names,
        has_prefetch,
    )
    self.assertEqual(
        "schedule_fsdp_comms_to_dense_regions_pass" in pass_names,
        has_prefetch,
    )
    self.assertEqual(
        "apply_tpu_fsdp_rs_deadline_schedule" in pass_names,
        has_interleave,
    )

  def test_fsdp_barrier_policy_requires_rematerialization(self) -> None:
    graph_config = qwen3_8b()
    graph_config.compile.fsdp_barrier_policy = "interleave"
    with self.assertRaisesRegex(ValueError, "rematerialization"):
      construct_tpu_pass_pipeline(
          typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
          graph_config,
      )

    with self.assertRaisesRegex(ValueError, "rematerialization"):
      apply_tpu_graph_trainer_model_transforms(graph_config)

  def test_fsdp_barrier_prefetch_distance_must_be_positive(self) -> None:
    graph_config = qwen3_8b_zero3()
    graph_config.compile.fsdp_barrier_prefetch_distance = 0

    with self.assertRaisesRegex(ValueError, "must be positive"):
      apply_tpu_graph_trainer_model_transforms(graph_config)

  def test_scan_transform_configures_simple_fsdp_shard_dims(self) -> None:
    from unittest import mock

    config = llama3_8b_scan()
    config.parallelism.data_parallel_shard_degree = 512
    called_with: list[nn.Module] = []

    apply_tpu_graph_trainer_model_transforms(config)
    scanned_cls = config.model._owner
    base_cls = scanned_cls.__bases__[0]

    class DummyHolder(nn.Module):
      def __init__(self):
        super().__init__()
        self.flattened_for = None
        self.split_meshes_built = False

      def flatten_for(self, degree: int) -> list[str]:
        self.flattened_for = degree
        return []

      def plan_shard_dims(self, degree: int) -> dict[str, int]:
        return {"w": 1}

      def build_split_meshes(self) -> None:
        self.split_meshes_built = True

    class DummyModel(nn.Module):
      def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(128256, 4096)
        self.lm_head = nn.Linear(4096, 128256, bias=False)
        self.layer_stacks = DummyHolder()

    m = DummyModel()
    pdims = SimpleNamespace(dp_shard=512, cp=1)
    with mock.patch.object(
        base_cls,
        "parallelize",
        side_effect=lambda model, **kwargs: (called_with.append(model) or model),
    ):
      out = scanned_cls.parallelize(m, parallelism_context=pdims)
    self.assertIs(out, m)
    self.assertEqual(called_with, [m])
    self.assertEqual(getattr(m.tok_embeddings, "_fsdp_shard_dim", None), 1)
    self.assertEqual(getattr(m.lm_head, "_fsdp_shard_dim", None), 1)
    self.assertEqual(m.layer_stacks.flattened_for, 512)
    self.assertEqual(getattr(m.layer_stacks, "_fsdp_shard_dim", None), {"w": 1})
    self.assertTrue(m.layer_stacks.split_meshes_built)


class TpuGraphTrainerGemma4ConfigTest(parameterized.TestCase):
  """Config-level checks for the Gemma 4 GraphTrainer wrapper."""

  @parameterized.parameters(
      "debugmodel",
      "debugmodel_moe",
      "testmodel_moe",
      "31B",
      "26B-A4B",
  )
  def test_recipe_flavor_resolves_through_the_graph_trainer(self, flavor):
    model_cfg = tpu_gemma4_graph_registry(flavor)
    self.assertIsInstance(model_cfg, TpuGraphTrainerGemma4Model.Config)

  @parameterized.parameters(gemma4_debugmodel, gemma4_moe_debug)
  def test_graph_config_keeps_the_recipe_model(self, recipe) -> None:
    """The conversion swaps only the class; the recipe's fields survive it.

    That is what carries ``enable_weight_tying=False`` (SimpleFSDP needs it),
    the TPU MoE converters of ``gemma4_moe_debug``, and the MaxText-style FLOP
    accounting the MFU benchmark reads.
    """
    config = recipe()
    assert config.model is not None
    recipe_model_config = config.model

    graph_config = TpuGraphTrainer.Config.from_tpu_trainer_config(
        config, tpu_gemma4_graph_registry
    )

    assert graph_config.model is not None
    graph_model_config = graph_config.model
    self.assertIsInstance(graph_model_config, TpuGraphTrainerGemma4Model.Config)
    self.assertFalse(graph_model_config.enable_weight_tying)
    # Checkpoint adapter and the MoE load-balancing hook come from the model class.
    self.assertIs(
        graph_model_config._owner.state_dict_adapter_cls,
        recipe_model_config._owner.state_dict_adapter_cls,
    )
    self.assertIs(
        graph_model_config._owner._register_optimizer_hooks.__func__,
        recipe_model_config._owner._register_optimizer_hooks.__func__,
    )
    for field in dataclasses.fields(recipe_model_config):
      if field.name == "max_context_length":
        # The TPU config aligns the model to training.max_context_length
        # (upstream #4908 requires them equal); the recipe set its training
        # length after construction, so only the converted config saw it.
        self.assertEqual(
            graph_model_config.max_context_length,
            graph_config.training.max_context_length,
        )
        continue
      self.assertIs(
          getattr(graph_model_config, field.name),
          getattr(recipe_model_config, field.name),
          msg=field.name,
      )

    with torch.device("meta"):
      model = graph_model_config.build()
      recipe_model = recipe_model_config.build()
    self.assertIsInstance(model, Gemma4Model)
    self.assertEqual(
        graph_model_config.get_nparams_and_flops(model, seq_len=256),
        recipe_model_config.get_nparams_and_flops(recipe_model, seq_len=256),
    )

  @parameterized.named_parameters(
      ("tensor", dict(tp_enabled=True)),
      ("context", dict(cp_enabled=True)),
      ("pipeline", dict(pp_enabled=True)),
      ("expert", dict(ep_enabled=True)),
  )
  def test_parallelize_rejects_unsupported_parallelism(self, enabled) -> None:
    graph_config = graph_trainer_gemma4_debugmodel()
    assert graph_config.model is not None
    with torch.device("meta"):
      model = graph_config.model.build()
    flags = dict(
        tp_enabled=False, cp_enabled=False, pp_enabled=False, ep_enabled=False
    )
    flags.update(enabled)
    parallelism_context = SimpleNamespace(**flags, dp_shard=8)

    with self.assertRaisesRegex(NotImplementedError, "SimpleFSDP/HSDP only"):
      graph_trainer_parallelize_gemma4(
          model,
          parallelism_context=parallelism_context,
          training=graph_config.training,
          parallelism=graph_config.parallelism,
          compile_config=graph_config.compile,
          ac_config=graph_config.activation_checkpoint,
          dump_folder="",
      )

  def test_parallelize_rejects_tied_embeddings(self) -> None:
    """SimpleFSDP's read-only ``weight`` cannot be re-tied by ``init_states``."""
    tied = tpu_gemma4.model_registry("testmodel", enable_weight_tying=True)
    with torch.device("meta"):
      model = tied.build()
    parallelism_context = SimpleNamespace(
        tp_enabled=False,
        cp_enabled=False,
        pp_enabled=False,
        ep_enabled=False,
        dp_shard=8,
    )
    config = graph_trainer_gemma4_debugmodel()

    with self.assertRaisesRegex(ValueError, "untied Gemma4 model"):
      graph_trainer_parallelize_gemma4(
          model,
          parallelism_context=parallelism_context,
          training=config.training,
          parallelism=config.parallelism,
          compile_config=config.compile,
          ac_config=config.activation_checkpoint,
          dump_folder="",
      )

  def test_scan_is_refused_at_model_build(self) -> None:
    """Gemma 4's sliding and global layers cannot share a stack.

    Layer 0 is sliding (``QKVLinear``) while layer 5 is global ``K=V``
    (``QKVLinearKeqV`` with a larger ``head_dim``), so
    ``check_layers_are_stackable`` refuses the model when ``build()`` constructs the scan stack.
    """
    graph_config = graph_trainer_gemma4_debugmodel()
    graph_config.compile.use_scan_layers = True
    apply_tpu_graph_trainer_model_transforms(graph_config)

    assert graph_config.model is not None
    with (
        torch.device("meta"),
        self.assertRaisesRegex(
            ValueError, "layer 5 does not match layer 0, so their weights cannot"
        ),
    ):
      graph_config.model.build()

  @parameterized.parameters(
      (graph_trainer_gemma4_debugmodel, 6, 1),
      (graph_trainer_gemma4_moe_debug, 6, 1),
      (gemma4_31b, 60, 10),
      (gemma4_31b_graph_trainer, 60, 10),
      (gemma4_31b_graph_split, 60, 10),
      (gemma4_31b_graph_split_offload, 60, 10),
      (gemma4_26b_a4b, 30, 5),
      (gemma4_26b_a4b_graph_trainer, 30, 5),
      (gemma4_26b_a4b_graph_split, 30, 5),
      (gemma4_26b_a4b_graph_split_offload, 30, 5),
  )
  def test_graph_trainer_recipes_use_packed_qkv(
      self, recipe, expected_packed_layers: int, expected_keqv_layers: int
  ) -> None:
    """Production and GraphTrainer Gemma 4 recipes convert all layers (sliding and global K=V) to TpuPackedQKVLinear."""
    config = recipe()
    assert config.model is not None
    packed_cfgs = [
        cfg
        for _, cfg, _, _ in config.model.traverse(
            TpuPackedQKVLinear.Config
        )
    ]
    self.assertLen(packed_cfgs, expected_packed_layers)
    self.assertEqual(
        sum(1 for cfg in packed_cfgs if cfg.k_eq_v), expected_keqv_layers
    )

  @parameterized.parameters(
      gemma4_debugmodel,
      gemma4_moe_debug,
      gemma4_moe_testmodel,
      gemma4_31b,
      gemma4_26b_a4b,
  )
  def test_base_recipes_stay_on_regular_tpu_trainer(self, recipe) -> None:
    """Base Gemma 4 recipes return regular ``TPUTrainerConfig`` with Shardy off."""
    config = recipe()

    self.assertIsInstance(config, TPUTrainerConfig)
    self.assertNotIsInstance(config, TpuGraphTrainer.Config)
    self.assertIsInstance(config.compile, TpuTrainerCompileConfig)
    self.assertEqual(
        config.xla_flags.get("xla_enable_hlo_sharding_v3"), "false"
    )

  @parameterized.parameters(
      graph_trainer_gemma4_debugmodel,
      graph_trainer_gemma4_moe_debug,
  )
  def test_debug_graph_recipes_match_full_ac(self, recipe) -> None:
    """Debug GraphTrainer recipes match the base recipes' ``FullAC`` with ``full``."""
    config = recipe()

    self.assertIsInstance(config, TpuGraphTrainer.Config)
    self.assertTrue(config.compile.enable)
    self.assertEqual(config.compile.mode, "aot_fx_trace")
    self.assertEqual(config.compile.memory_policy, "full")
    self.assertEqual(
        config.xla_flags.get("xla_enable_hlo_sharding_v3"), "false"
    )
    apply_tpu_graph_trainer_model_transforms(config)

  @parameterized.named_parameters(
      ("31b", gemma4_31b_graph_trainer, frozenset()),
      ("26b_a4b", gemma4_26b_a4b_graph_trainer, frozenset(range(30))),
  )
  def test_zero3_full_ac_recipes_configure_remat_and_interleave_schedule(
      self, recipe, expected_moe_layers: frozenset[int]
  ) -> None:
    config = recipe()

    self.assertIsInstance(config, TpuGraphTrainer.Config)
    self.assertTrue(config.compile.enable)
    self.assertEqual(config.compile.mode, "aot_fx_trace")
    self.assertFalse(config.compile.graph_split.enabled)
    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "always")
    self.assertEqual(config.compile.memory_policy, "full")
    self.assertTrue(config.compile.enable_remat_barriers)
    self.assertEqual(config.compile.fsdp_barrier_policy, "interleave")
    apply_tpu_graph_trainer_model_transforms(config)

    passes = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        config,
    )
    pass_names = [
        getattr(graph_pass, "func", graph_pass).__name__ for graph_pass in passes
    ]
    self.assertIn("tag_with_memory_policy_pass", pass_names)
    self.assertIn("selective_activation_remat_pass", pass_names)
    self.assertLess(
        pass_names.index("apply_tpu_remat_schedule"),
        pass_names.index("apply_tpu_remat_fsdp_all_gather_schedule"),
    )
    self.assertLess(
        pass_names.index("schedule_fsdp_comms_to_dense_regions_pass"),
        pass_names.index("apply_tpu_fsdp_rs_deadline_schedule"),
    )
    comms_pass = next(
        graph_pass
        for graph_pass in passes
        if getattr(graph_pass, "func", graph_pass).__name__
        == "schedule_fsdp_comms_to_dense_regions_pass"
    )
    self.assertEqual(comms_pass.keywords["moe_layer_ids"], expected_moe_layers)

  @parameterized.named_parameters(
      ("31b_full", gemma4_31b_graph_split, False),
      ("31b_offload", gemma4_31b_graph_split_offload, True),
      ("26b_a4b_full", gemma4_26b_a4b_graph_split, False),
      ("26b_a4b_offload", gemma4_26b_a4b_graph_split_offload, True),
  )
  def test_graph_split_recipes_configure_full_and_offload_ac(
      self, recipe, offload: bool
  ) -> None:
    config = recipe()
    expected_policy = "full_and_offload" if offload else "full"

    self.assertIsInstance(config, TpuGraphTrainer.Config)
    self.assertTrue(config.compile.enable)
    self.assertEqual(config.compile.mode, "aot_fx_trace")
    self.assertTrue(config.compile.graph_split.enabled)
    self.assertEqual(config.parallelism.fsdp_reshard_after_forward, "always")
    self.assertEqual(config.compile.memory_policy, expected_policy)
    self.assertFalse(config.compile.enable_remat_barriers)
    self.assertEqual(config.compile.fsdp_barrier_policy, "none")
    self.assertEqual(config.compile.optimizer_compile, "eager")

    split = config.compile.graph_split
    self.assertEqual(split.forward_layers_per_executable, 1)
    self.assertTrue(split.forward_isolate_prefix)
    self.assertEqual(split.backward_partition_mode, "by_layer")
    self.assertEqual(split.backward_layers_per_executable, 1)
    self.assertTrue(split.donate_internal_buffers)
    self.assertEqual(
        split.cpu_offload_prefetch_executables, 1 if offload else 0
    )
    if offload:
      self.assertEqual(
          config.libtpu_init_flags[
              "xla_tpu_enable_offloading_copy_to_sparsecore"
          ],
          "false",
      )
      self.assertEqual(
          config.libtpu_init_flags[
              "xla_tpu_copy_insertion_use_region_analysis"
          ],
          "true",
      )
      self.assertEqual(
          config.libtpu_init_flags[
              "xla_tpu_copy_insertion_use_region_analysis_limit"
          ],
          "1000",
      )

    apply_tpu_graph_trainer_model_transforms(config)
    splitter = GraphSplitter.from_trainer_config(
        config,
        optimizer_in_graph=(config.compile.optimizer_compile == "in_graph"),
    )
    self.assertTrue(splitter.enabled)
    self.assertEqual(
        splitter.n_layers,
        len(config.model.layers),
    )
    self.assertEqual(
        splitter.config.cpu_offload_prefetch_executables, 1 if offload else 0
    )

  def test_distributed_cli_overrides_parse_and_validate(self) -> None:
    """CLI overrides used by TpuGraphTrainerDistributedTest parse cleanly."""
    for recipe in (
        "graph_trainer_gemma4_debugmodel",
        "graph_trainer_gemma4_moe_debug",
    ):
      cfg = ConfigManager().parse_args([
          "--module=torchtitan.experiments.tpu.examples.gemma4",
          f"--config={recipe}",
          "--parallelism.use_simple_fsdp",
          "--parallelism.fsdp_reshard_after_forward=always",
          "--compile.enable_remat_barriers",
          "--compile.fsdp_barrier_policy=interleave",
      ])
      self.assertIsInstance(cfg, TpuGraphTrainer.Config)
      apply_tpu_graph_trainer_model_transforms(cfg)

    split_cfg = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.examples.gemma4",
        "--config=graph_trainer_gemma4_debugmodel",
        "--parallelism.use_simple_fsdp",
        "--parallelism.fsdp_reshard_after_forward=always",
        "--compile.memory_policy=full_and_offload",
        "--compile.graph_split.enabled",
        "--compile.graph_split.forward_layers_per_executable=1",
        "--compile.graph_split.forward_isolate_prefix",
        "--compile.graph_split.backward_partition_mode=by_layer",
        "--compile.graph_split.backward_layers_per_executable=1",
        "--compile.graph_split.cpu_offload_prefetch_executables=1",
    ])
    self.assertIsInstance(split_cfg, TpuGraphTrainer.Config)
    apply_tpu_graph_trainer_model_transforms(split_cfg)
    splitter = GraphSplitter.from_trainer_config(
        split_cfg,
        optimizer_in_graph=(split_cfg.compile.optimizer_compile == "in_graph"),
    )
    self.assertTrue(splitter.enabled)

    pipeline_cfg = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.examples.gemma4",
        "--config=graph_trainer_gemma4_debugmodel",
        "--parallelism.use_simple_fsdp",
        "--parallelism.fsdp_reshard_after_forward=always",
        "--compile.graph_split.enabled",
        "--compile.graph_split.backward_partition_mode=fsdp_pipeline",
        "--compile.graph_split.pipeline_kinds",
        "rs",
    ])
    self.assertEqual(pipeline_cfg.compile.graph_split.pipeline_kinds, ("rs",))
    apply_tpu_graph_trainer_model_transforms(pipeline_cfg)

  def test_graph_split_pin_options_validated_by_transforms(self) -> None:
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.examples.gemma4",
        "--config=graph_trainer_gemma4_debugmodel",
        "--parallelism.use_simple_fsdp",
        "--parallelism.fsdp_reshard_after_forward=always",
        "--compile.graph_split.enabled",
        "--compile.graph_split.forward_layers_per_executable=1",
        "--compile.graph_split.forward_prefetch_parameter_gathers",
        "--compile.graph_split.forward_prefetch_pin_fraction=0.75",
        "--compile.graph_split.backward_partition_mode=fsdp_pipeline",
        "--compile.graph_split.pipeline_kinds",
        "rs",
        "--compile.graph_split.backward_pin_deferred_rs_fraction=0.75",
        "--compile.graph_split.backward_pin_deferred_rs_max_bytes=67108864",
    ])
    apply_tpu_graph_trainer_model_transforms(config)
    enabled = config.compile.graph_split
    config.compile.graph_split = dataclasses.replace(
        enabled, forward_prefetch_parameter_gathers=False
    )
    with self.assertRaisesRegex(
        ValueError, "forward_prefetch_pin_fraction requires"
    ):
      apply_tpu_graph_trainer_model_transforms(config)
    # A pin fraction has no effect without graph split, so it is rejected.
    config.compile.graph_split = dataclasses.replace(enabled, enabled=False)
    with self.assertRaisesRegex(
        ValueError, "pin_fraction requires compile.graph_split.enabled"
    ):
      apply_tpu_graph_trainer_model_transforms(config)

  @parameterized.parameters("by_layer", "fsdp_pipeline")
  def test_ep_allows_backward_partition_mode(self, mode) -> None:
    # fsdp_pipeline moves only collectives that classify_fsdp_roles marks as
    # parameter gathers or gradient reductions on an FSDP group; EP's token
    # exchanges run on the EP group and stay with their layer.
    ep_cfg = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3_5",
        "--config=graph_trainer_qwen35_moe_debugmodel",
        "--parallelism.expert_parallel_degree=2",
        "--compile.no-compile_grad_norm",
        f"--compile.graph_split.backward_partition_mode={mode}",
    ])
    apply_tpu_graph_trainer_model_transforms(ep_cfg)


class TpuGraphTrainerEpDropStatsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("_single_rank", False, False, False),
      ("_dp_cp", True, False, False),
      ("_ep_dp_cp", True, True, False),
      ("_ep_tp", True, True, True),
      ("_ep_tp_only", False, True, True),
      # tp without EP holds the same tokens; drop stats never get here, but
      # the reduction must not add tp.
      ("_tp_without_ep", True, False, True),
  )
  def test_drop_stats_sum_over_token_holding_ranks(
      self, has_loss_mesh, ep_enabled, has_tp_mesh
  ):
    loss_mesh = object() if has_loss_mesh else None
    tp_group = object()
    tp_mesh = (
        SimpleNamespace(get_group=lambda: tp_group) if has_tp_mesh else None
    )
    meshes = {"loss": loss_mesh, "tp": tp_mesh}

    def get_mesh(name):
      raise AssertionError(f"drop stats must not require the {name!r} mesh")

    trainer = SimpleNamespace(
        _ep_drop_stats_enabled=True,
        _ep_drop_stats_L2=torch.tensor([[1, 8], [0, 8]], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=ep_enabled,
            get_optional_mesh=meshes.__getitem__,
            get_mesh=get_mesh,
        ),
        num_completed_steps=1,
    )
    with mock.patch.object(
        tpu_graph_trainer_module.dist_utils,
        "dist_sum_tensor",
        side_effect=lambda x, mesh=None, extra_pg=None: x,
    ) as sum_mock:
      global_L2 = tpu_graph_trainer_module.TpuGraphTrainingEngine._maybe_log_ep_drop_stats(
          typing.cast(typing.Any, trainer)
      )
    sum_mock.assert_called_once()
    args, kwargs = sum_mock.call_args
    self.assertIs(args[1], loss_mesh)
    self.assertIs(
        kwargs["extra_pg"], tp_group if ep_enabled and has_tp_mesh else None
    )
    self.assertEqual(global_L2.dtype, torch.int64)
    self.assertEqual(global_L2.tolist(), [[1, 8], [0, 8]])

  def test_drop_stats_sum_overflow_routes_in_the_same_reduction(self):
    trainer = SimpleNamespace(
        _ep_drop_stats_enabled=True,
        _ep_drop_stats_L2=torch.tensor([[0, 8], [0, 8]], dtype=torch.int32),
        _ep_overflow_L=torch.tensor([3, 5], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=True,
            get_optional_mesh=lambda name: None,
        ),
        num_completed_steps=1,
    )
    with (
        mock.patch.object(
            tpu_graph_trainer_module.dist_utils,
            "dist_sum_tensor",
            side_effect=lambda x, mesh=None, extra_pg=None: x,
        ) as sum_mock,
        mock.patch.object(tpu_graph_trainer_module, "logger") as log_mock,
    ):
      global_L2 = tpu_graph_trainer_module.TpuGraphTrainingEngine._maybe_log_ep_drop_stats(
          typing.cast(typing.Any, trainer)
      )
    sum_mock.assert_called_once()
    # Trailing column is the collective missing-sentinel flag (0 = all valid).
    self.assertEqual(
        sum_mock.call_args[0][0].tolist(), [[0, 8, 3, 0], [0, 8, 5, 0]]
    )
    self.assertEqual(global_L2.tolist(), [[0, 8], [0, 8]])
    lines = [c.args[0] for c in log_mock.info.call_args_list]
    self.assertTrue(any("overflow_routes=8/16" in l for l in lines), lines)

  def test_drop_stats_negative_sentinel_raises_collectively(self):
    trainer = SimpleNamespace(
        _ep_drop_stats_enabled=True,
        _ep_drop_stats_L2=torch.tensor([[1, 8], [-1, -1]], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=True,
            get_optional_mesh=lambda name: None,
        ),
        num_completed_steps=1,
    )
    with (
        mock.patch.object(
            tpu_graph_trainer_module.dist_utils,
            "dist_sum_tensor",
            side_effect=lambda x, mesh=None, extra_pg=None: x,
        ) as sum_mock,
        self.assertRaisesRegex(RuntimeError, r"MoE layer\(s\) \[1\]"),
    ):
      tpu_graph_trainer_module.TpuGraphTrainingEngine._maybe_log_ep_drop_stats(
          typing.cast(typing.Any, trainer)
      )
    sum_mock.assert_called_once()
    # Missing flag is reduced BEFORE raising so healthy ranks do not hang.
    self.assertEqual(sum_mock.call_args[0][0][:, -1].tolist(), [0, 1])

  def test_drop_stats_max_rank_drop_of_received_uses_dist_max(self):
    loss_mesh = object()
    tp_group = object()
    tp_mesh = SimpleNamespace(get_group=lambda: tp_group)
    meshes = {"loss": loss_mesh, "tp": tp_mesh}
    trainer = SimpleNamespace(
        _ep_drop_stats_enabled=True,
        _ep_drop_stats_L2=torch.tensor([[1, 8], [3, 8]], dtype=torch.int32),
        _ep_received_L=torch.tensor([10, 12], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=True,
            get_optional_mesh=meshes.__getitem__,
        ),
        num_completed_steps=1,
    )
    with (
        mock.patch.object(
            tpu_graph_trainer_module.dist_utils,
            "dist_sum_tensor",
            side_effect=lambda x, mesh=None, extra_pg=None: x,
        ) as sum_mock,
        mock.patch.object(
            tpu_graph_trainer_module,
            "_dist_max_tensor",
            side_effect=lambda x, mesh=None, extra_pg=None: x,
        ) as max_mock,
        mock.patch.object(tpu_graph_trainer_module, "logger") as log_mock,
    ):
      tpu_graph_trainer_module.TpuGraphTrainingEngine._maybe_log_ep_drop_stats(
          typing.cast(typing.Any, trainer)
      )
    sum_mock.assert_called_once()
    max_mock.assert_called_once()
    args, kwargs = max_mock.call_args
    self.assertEqual(args[0].dtype, torch.int32)
    self.assertTrue(args[0].is_contiguous())
    # 1/10 = 100_000 ppm (10%), 3/12 = 250_000 ppm (25%).
    self.assertEqual(args[0].tolist(), [100_000, 250_000])
    self.assertIs(args[1], loss_mesh)
    self.assertIs(kwargs["extra_pg"], tp_group)
    lines = [c.args[0] for c in log_mock.info.call_args_list]
    self.assertTrue(
        any("max_rank_drop_of_received=25.0000% (moe_layer=1)" in l for l in lines),
        lines,
    )

  def test_pop_ep_drop_stat_outputs_keeps_overflow_and_received(self):
    trainer = SimpleNamespace(
        _ep_drop_stats_enabled=True,
        _ep_drop_stats_L2=None,
        _ep_overflow_L=None,
        _ep_received_L=None,
    )
    stats = torch.zeros(2, 2, dtype=torch.int32)
    overflow = torch.tensor([1, 2], dtype=torch.int32)
    received = torch.tensor([10, 12], dtype=torch.int32)
    # 4-tuple form with overflow and received.
    out = tpu_graph_trainer_module.TpuGraphTrainingEngine._pop_ep_drop_stat_outputs(
        typing.cast(typing.Any, trainer), ("outs", stats, [overflow], [received])
    )
    self.assertEqual(out, "outs")
    self.assertIs(trainer._ep_drop_stats_L2, stats)
    self.assertIs(trainer._ep_overflow_L, overflow)
    self.assertIs(trainer._ep_received_L, received)
    # 4-tuple form with empty overflow/received lists.
    tpu_graph_trainer_module.TpuGraphTrainingEngine._pop_ep_drop_stat_outputs(
        typing.cast(typing.Any, trainer), ("outs", stats, [], [])
    )
    self.assertIsNone(trainer._ep_overflow_L)
    self.assertIsNone(trainer._ep_received_L)

  def test_train_step_logs_ep_drop_stats_once_on_step_1(self):
    engine = SimpleNamespace(
        num_completed_steps=1,
        ntokens_seen=16,
        _ep_load_stats_enabled=True,
        _maybe_log_ep_drop_stats=mock.MagicMock(),
        _maybe_log_ep_load_stats=mock.MagicMock(),
    )
    trainer = tpu_graph_trainer_module.TpuGraphTrainer.__new__(
        tpu_graph_trainer_module.TpuGraphTrainer
    )
    trainer.engine = engine
    trainer._mfu_benchmark = None
    trainer.config = SimpleNamespace(training=SimpleNamespace(steps=10))
    trainer.metrics_processor = SimpleNamespace(should_log=lambda step: True)
    with (
        mock.patch.object(
            tpu_graph_trainer_module.GraphTrainer, "train_step", return_value=None
        ),
        mock.patch.object(tpu_graph_trainer_module.goodput, "record_step_start"),
    ):
      trainer.train_step(iter([]))
    engine._maybe_log_ep_drop_stats.assert_called_once()
    engine._maybe_log_ep_load_stats.assert_called_once()


class TpuGraphTrainerAuxLossOutputsTest(absltest.TestCase):

  def test_aux_loss_buffers_round_trip_through_the_loss_metrics(self):
    aux_loss = AuxLoss(AuxLoss.Config(coeff=1.0))
    model = nn.Sequential(nn.Linear(2, 2), aux_loss)
    trainer = SimpleNamespace(_aux_loss_outputs_enabled=True)
    loss = torch.tensor(1.0)
    metrics = {"tokens": torch.tensor(4.0)}
    # In a traced step the forward's write lands only in the graph's copy.
    aux_loss.instance_acc.add_(3.0)
    out_loss, loss_metrics = tpu_graph_trainer_module._with_aux_loss_outputs(
        lambda pred, labels: (loss, metrics), model
    )(None, None)
    aux_loss.instance_acc.zero_()
    popped = TpuGraphTrainingEngine._pop_aux_loss_outputs(
        typing.cast(typing.Any, trainer), model, loss_metrics
    )
    self.assertIs(out_loss, loss)
    self.assertIs(popped, metrics)
    self.assertEqual(aux_loss.instance_acc.item(), 3.0)

  def test_bare_loss_gets_empty_metrics(self):
    model = nn.Sequential(AuxLoss(AuxLoss.Config(coeff=1.0)))
    _, (metrics, buffers) = tpu_graph_trainer_module._with_aux_loss_outputs(
        lambda pred, labels: torch.tensor(1.0), model
    )(None, None)
    self.assertEqual(metrics, {})
    self.assertEqual(list(buffers), ["0"])

  def test_aux_loss_outputs_off_where_the_step_cannot_log_them(self):
    model = nn.Sequential(AuxLoss(AuxLoss.Config(coeff=1.0)))
    for precompile_dir, in_graph, separate_graph, enabled in (
        ("", False, False, True),
        ("/tmp/artifacts", False, False, False),
        ("", True, False, False),
        ("", False, True, False),
    ):
      with self.subTest(
          precompile_dir=precompile_dir,
          in_graph=in_graph,
          separate_graph=separate_graph,
      ):
        trainer = SimpleNamespace(
            config=SimpleNamespace(
                compile=SimpleNamespace(precompile_artifact_dir=precompile_dir)
            ),
            model_parts=[model],
            _optimizer_in_graph=in_graph,
            _optimizer_separate_graph=separate_graph,
        )
        with mock.patch.object(tpu_graph_trainer_module, "logger") as log_mock:
          got = TpuGraphTrainingEngine._configure_aux_loss_outputs(
              typing.cast(typing.Any, trainer)
          )
        self.assertEqual(got, enabled)
        self.assertEqual(log_mock.warning.called, not enabled)

  def test_aux_loss_without_buffer_adds_no_outputs(self):
    aux_loss = AuxLoss(AuxLoss.Config(coeff=1.0))
    # As MoELoadBalanceAuxLoss does (models/common/moe.py:254).
    del aux_loss.instance_acc
    model = nn.Sequential(nn.Linear(2, 2), aux_loss)
    self.assertEqual(
        tpu_graph_trainer_module._aux_losses_with_buffer(model), {}
    )


def _single_trace_engine() -> TpuGraphTrainingEngine:
  """A bare engine that traces one step, then replays it uncompiled."""
  trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
  trainer._traced_step = None
  trainer._graph_runner = None
  trainer._trace_cache = {}
  trainer._collect_moe_routing_metrics = False
  trainer._ep_drop_stats_enabled = False
  trainer._ep_load_stats_enabled = False
  trainer._aux_loss_outputs_enabled = False
  trainer.parallelism_context = None
  # No main-loss gradient, so the weight gradient is the aux loss's alone.
  trainer.loss_fn = (
      lambda pred, labels, *, global_valid_tokens: pred.sum() * 0.0
  )
  trainer._graph_splitter = SimpleNamespace(enabled=False)
  trainer._prepare_trace_inputs = None
  trainer._prepare_trace_call_inputs = None
  trainer.config = SimpleNamespace(
      compile=TpuGraphTrainerCompileConfig(
          enable=False,
          enable_passes=False,
          pass_pipeline="none",
          max_traced_shapes=1,
      ),
      debug=SimpleNamespace(spmd_typechecking=False),
  )
  return trainer


class TpuGraphTrainerAuxLossDenominatorTest(absltest.TestCase):
  """The traced step reads each step's aux-loss denominator, not step 1's."""

  def test_cached_step_scales_aux_loss_by_its_own_token_count(self):
    class LinearWithAuxLoss(nn.Module):

      def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False)
        self.aux_loss = AuxLoss(AuxLoss.Config(coeff=1.0))

      def forward(self, x):
        out = self.proj(x)
        return self.aux_loss.inject(out.square().sum(), carrier=out)

    model = LinearWithAuxLoss()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    trainer = _single_trace_engine()
    self.addCleanup(AuxLoss.set_step_denominator, None)
    x = torch.randn(4, 4)
    labels = torch.zeros(4, 3)
    grads = []
    # Step 1 traces; step 2 runs the cached graph with a quarter of the tokens.
    for tokens in (8.0, 2.0):
      model.proj.weight.grad = None
      global_valid_tokens = torch.tensor(tokens)
      AuxLoss.set_step_denominator(global_valid_tokens)
      trainer._make_fx_forward_backward_microbatch(
          model, x, labels, global_valid_tokens, params, {}
      )
      grads.append(model.proj.weight.grad.clone())
      self.assertIs(AuxLoss._step_denominator, global_valid_tokens)
    self.assertLen(trainer._trace_cache, 1)
    torch.testing.assert_close(grads[1], grads[0] * 4.0)

  def test_cached_step_recomputes_the_sequence_aux_loss(self):
    """Each cached step's aux gradient comes from its own routing and padding.

    The sequence-wise loss reads its per-sequence expert counts and padding
    from the step's inputs, so the graph traced at step 1 matches eager at
    step 2 (the #394/#502 bug class: a step-1 value frozen into the graph).
    """
    class RouterScores(nn.Module):

      def __init__(self, router: TokenChoiceTopKRouter) -> None:
        super().__init__()
        self.router = router

      def forward(self, x, padding_mask_T):
        topk_scores_TK, _, _ = self.router(x, padding_mask_T=padding_mask_T)
        return topk_scores_TK

    batch, seq_len, dim, num_experts, top_k = 2, 4, 4, 8, 2
    torch.manual_seed(0)
    router = TokenChoiceTopKRouter.Config(
        num_experts=num_experts,
        top_k=top_k,
        gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
        score_func=Sigmoid.Config(),
        aux_loss=MoELoadBalanceAuxLoss.Config(
            type="sequence_wise",
            top_k=top_k,
            coeff=1.0,
            global_batch_size=batch,
            seq_len=seq_len,
        ),
    ).build()
    with torch.no_grad():
      router.gate.weight.normal_()
    model = RouterScores(router)
    weight = router.gate.weight
    trainer = _single_trace_engine()
    num_tokens = batch * seq_len
    labels = torch.zeros(num_tokens, top_k)
    global_valid_tokens = torch.tensor(float(num_tokens))
    traced_grads = []
    # Step 1 traces; step 2 runs the cached graph on new tokens and padding
    # (the end of sequence 1, then of sequence 2).
    for padded_tokens in (slice(seq_len - 1, seq_len), slice(-3, None)):
      x = torch.randn(num_tokens, dim)
      padding_mask_T = torch.zeros(num_tokens, dtype=torch.bool)
      padding_mask_T[padded_tokens] = True
      topk_scores_TK = model(x, padding_mask_T)
      (eager_grad,) = torch.autograd.grad((topk_scores_TK * 0).sum(), weight)
      weight.grad = None
      trainer._make_fx_forward_backward_microbatch(
          model,
          x,
          labels,
          global_valid_tokens,
          (weight,),
          {"padding_mask_T": padding_mask_T},
      )
      torch.testing.assert_close(weight.grad, eager_grad)
      traced_grads.append(weight.grad.clone())
    self.assertLen(trainer._trace_cache, 1)
    self.assertFalse(torch.allclose(traced_grads[0], traced_grads[1]))


class ForeachGradAccumulationTest(absltest.TestCase):
  """``_accumulate_param_grads_foreach_`` vs ``accumulate_param_grads_``."""

  def test_foreach_and_fallback_paths(self):
    accumulate = tpu_graph_trainer_module._accumulate_param_grads_foreach_
    same = nn.Parameter(torch.zeros(4, 3))
    same.grad = torch.ones(4, 3)
    no_grad_yet = nn.Parameter(torch.zeros(2))
    other_dtype = nn.Parameter(torch.zeros(3, dtype=torch.float64))
    other_dtype.grad = torch.ones(3, dtype=torch.float64)
    transposed = nn.Parameter(torch.zeros(3, 4))
    transposed.grad = torch.ones(3, 4)
    skipped = nn.Parameter(torch.zeros(2))
    skipped.grad = torch.full((2,), 7.0)
    params = [same, no_grad_yet, other_dtype, transposed, skipped]
    grads = [
        torch.full((4, 3), 2.0),
        torch.full((2,), 3.0),
        torch.full((3,), 4.0, dtype=torch.float32),
        torch.full((4, 3), 5.0).t(),  # Same shape, different stride.
        None,
    ]
    fallback = mock.Mock(side_effect=common_utils.accumulate_param_grads_)
    accumulate(params, grads, fallback)

    fallback.assert_called_once()
    fallback_params, _ = fallback.call_args.args
    self.assertEqual(
        [id(p) for p in fallback_params],
        [id(no_grad_yet), id(other_dtype), id(transposed)],
    )
    torch.testing.assert_close(same.grad, torch.full((4, 3), 3.0))
    torch.testing.assert_close(no_grad_yet.grad, torch.full((2,), 3.0))
    torch.testing.assert_close(
        other_dtype.grad, torch.full((3,), 5.0, dtype=torch.float64)
    )
    torch.testing.assert_close(transposed.grad, torch.full((3, 4), 6.0))
    torch.testing.assert_close(skipped.grad, torch.full((2,), 7.0))

  def test_compile_foreach_grad_accum_selects_the_path(self):
    """``compile.foreach_grad_accum`` picks the accumulation function."""
    param = nn.Parameter(torch.zeros(2))
    grad = torch.ones(2)
    outputs = SimpleNamespace(
        loss=torch.tensor(1.0),
        loss_metrics=(),
        routing_metrics=(),
        grads=(grad,),
    )
    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = object()
    trainer._collect_moe_routing_metrics = False
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer._aux_loss_outputs_enabled = False
    trainer.parallelism_context = None
    for enabled in (False, True):
      with self.subTest(foreach_grad_accum=enabled):
        trainer.config = SimpleNamespace(
            compile=TpuGraphTrainerCompileConfig(foreach_grad_accum=enabled),
            debug=SimpleNamespace(spmd_typechecking=False),
        )
        with (
            mock.patch(
                "torchtitan.experiments.graph_trainer.make_fx_tracer."
                "run_traced",
                return_value=lambda *args: outputs,
            ),
            mock.patch.object(
                common_utils, "accumulate_param_grads_"
            ) as per_param,
            mock.patch.object(
                tpu_graph_trainer_module, "_accumulate_param_grads_foreach_"
            ) as foreach,
        ):
          trainer._make_fx_forward_backward_microbatch(
              nn.Module(), None, None, None, [param], {}
          )
        self.assertEqual(foreach.call_count, int(enabled))
        self.assertEqual(per_param.call_count, int(not enabled))

  def test_multi_shape_trace_cache_reuses_and_bounds_shapes(self) -> None:
    model = nn.Linear(4, 3, bias=False)
    params = tuple(p for p in model.parameters() if p.requires_grad)

    def build_stub(max_traced_shapes: int, pass_pipeline: str = "none"):
      trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
      trainer._traced_step = None
      trainer._graph_runner = None
      trainer._trace_cache = {}
      trainer._collect_moe_routing_metrics = False
      trainer._ep_drop_stats_enabled = False
      trainer._ep_load_stats_enabled = False
      trainer._aux_loss_outputs_enabled = False
      trainer.parallelism_context = None
      trainer.loss_fn = (
          lambda pred, labels, *, global_valid_tokens: pred.sum()
          / global_valid_tokens
      )
      trainer._graph_splitter = SimpleNamespace(enabled=False)
      trainer._prepare_trace_inputs = None
      trainer._prepare_trace_call_inputs = None
      trainer.config = SimpleNamespace(
          compile=TpuGraphTrainerCompileConfig(
              enable=False,
              enable_passes=False,
              pass_pipeline=pass_pipeline,
              max_traced_shapes=max_traced_shapes,
          ),
          debug=SimpleNamespace(spmd_typechecking=False),
      )
      return trainer

    t1 = build_stub(max_traced_shapes=1)
    x4 = torch.randn(4, 4)
    y4 = torch.zeros(4, 3)
    vt = torch.tensor(4.0)
    loss4 = t1._make_fx_forward_backward_microbatch(model, x4, y4, vt, params, {})
    self.assertEqual(loss4.ndim, 0)
    self.assertLen(t1._trace_cache, 1)
    # Different token value with the same shape hits the single cached trace.
    t1._make_fx_forward_backward_microbatch(
        model, x4, y4, torch.tensor(8.0), params, {}
    )
    self.assertLen(t1._trace_cache, 1)
    # A second shape fails when max_traced_shapes=1.
    x6 = torch.randn(6, 4)
    y6 = torch.zeros(6, 3)
    with self.assertRaisesRegex(RuntimeError, "max_traced_shapes=1"):
      t1._make_fx_forward_backward_microbatch(model, x6, y6, vt, params, {})

    # With max_traced_shapes=2, both shapes trace once and reuse on alternating calls.
    t2 = build_stub(max_traced_shapes=2)
    with mock.patch(
        "torchtitan.experiments.graph_trainer.make_fx_tracer.minimal_fx_tracer",
        wraps=make_fx_tracer.minimal_fx_tracer,
    ) as trace_spy:
      t2._make_fx_forward_backward_microbatch(model, x4, y4, vt, params, {})
      t2._make_fx_forward_backward_microbatch(model, x6, y6, vt, params, {})
      t2._make_fx_forward_backward_microbatch(
          model, x4, y4, torch.tensor(2.0), params, {}
      )
      t2._make_fx_forward_backward_microbatch(
          model, x6, y6, torch.tensor(3.0), params, {}
      )
    self.assertEqual(trace_spy.call_count, 2)
    self.assertLen(t2._trace_cache, 2)

    # close() drops every cached graph and the active one.
    with mock.patch.object(tpu_graph_trainer_module.GraphTrainingEngine, "close"):
      t2.close()
    self.assertEmpty(t2._trace_cache)
    self.assertIsNone(t2._traced_step)

  def test_trace_cache_reuses_graph_for_fresh_flex_block_masks(self) -> None:
    """A BlockMask rebuilt every step (fresh mask_mod closure) keeps the same cache key.

    The first key must be computed after BlockMask is a registered pytree node,
    as the trace does; otherwise step 1 keys the mask as one identity leaf and
    step 2's flattened key never matches (max_traced_shapes=1 then raises).
    """

    class MaskedLinear(nn.Module):
      def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False)

      def forward(self, x, attention_masks=None):
        return self.proj(x)

    def fresh_block_mask(doc_ids: torch.Tensor) -> BlockMask:
      def mask_mod(b, h, q_idx, kv_idx):  # a new closure on every call
        return doc_ids[q_idx] == doc_ids[kv_idx]

      return create_block_mask(mask_mod, None, None, 256, 256, device="cpu")

    model = MaskedLinear()
    params = tuple(p for p in model.parameters() if p.requires_grad)
    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer._collect_moe_routing_metrics = False
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer._aux_loss_outputs_enabled = False
    trainer.train_context = contextlib.nullcontext
    trainer.parallelism_context = None
    trainer.loss_fn = (
        lambda pred, labels, *, global_valid_tokens: pred.sum()
        / global_valid_tokens
    )
    trainer._graph_splitter = SimpleNamespace(enabled=False)
    trainer._prepare_trace_inputs = None
    trainer._prepare_trace_call_inputs = None
    trainer.config = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            enable=False,
            enable_passes=False,
            pass_pipeline="none",
            max_traced_shapes=1,
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
    )

    # Start as a fresh process would: BlockMask not yet a pytree node.
    for node_type in (BlockMask, _MaskModWrapper):
      if node_type in pytree.SUPPORTED_NODES:
        pytree._deregister_pytree_node(node_type)
    x, y, vt = torch.randn(4, 4), torch.zeros(4, 3), torch.tensor(4.0)
    with mock.patch(
        "torchtitan.experiments.graph_trainer.make_fx_tracer.minimal_fx_tracer",
        wraps=make_fx_tracer.minimal_fx_tracer,
    ) as trace_spy:
      for step in range(3):
        doc_ids = torch.arange(256) // (64 + 32 * step)  # new data, same shape
        trainer._make_fx_forward_backward_microbatch(
            model, x, y, vt, params, {"attention_masks": fresh_block_mask(doc_ids)}
        )
    self.assertIn(BlockMask, pytree.SUPPORTED_NODES)
    self.assertEqual(trace_spy.call_count, 1)
    self.assertLen(trainer._trace_cache, 1)

  def test_trace_cache_key_accepts_only_tensors_and_plain_values(self) -> None:
    """Non-tensor leaves must be plain values; others raise at the first step with their path."""

    class StepOptions:  # no __eq__ / __hash__: compared by identity
      def __init__(self, k: int) -> None:
        self.k = k

    class Mode(enum.Enum):
      TRAIN = 1

    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer.config = SimpleNamespace(compile=SimpleNamespace(max_traced_shapes=2))
    x, vt = torch.zeros(4, 4), torch.tensor(1.0)

    def step(extra_kwargs):
      key = trainer._trace_cache_key(x, x, vt, extra_kwargs)
      missed = trainer._select_active_trace(key)
      if missed:
        trainer._traced_step = f"graph {len(trainer._trace_cache)}"
        trainer._cache_active_trace(key)
      return missed

    plain = {"dtype": torch.bfloat16, "device": torch.device("cpu"), "mode": Mode.TRAIN,
             "n": 3, "scale": 0.5, "flag": True, "name": "a", "opt": None}
    self.assertTrue(step(dict(plain)))
    self.assertFalse(step(dict(plain)))  # equal plain values hit on every step
    self.assertTrue(step({**plain, "dtype": torch.float32}))  # a real change is a new graph
    self.assertLen(trainer._trace_cache, 2)

    for value, type_name in ((StepOptions(4), "StepOptions"), (lambda v: v, "function")):
      with self.assertRaisesRegex(
          TypeError,
          rf"input leaf extra_kwargs\['opts'\] of type .*{type_name} cannot be part of the trace cache key",
      ):
        step({"opts": value})
    self.assertLen(trainer._trace_cache, 2)

  def test_trace_cache_miss_error_names_only_changed_leaves(self) -> None:
    """The cap error lists the changed leaves by path, not the whole cache key."""
    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer.config = SimpleNamespace(compile=SimpleNamespace(max_traced_shapes=1))
    vt = torch.tensor(1.0)

    def step(x, extra_kwargs):
      key = trainer._trace_cache_key(x, x, vt, extra_kwargs)
      if trainer._select_active_trace(key):
        trainer._traced_step = "graph"
        trainer._cache_active_trace(key)

    step(torch.zeros(4, 4), {"max_q": 1530, "positions": torch.zeros(4)})
    # A per-batch scalar change (as VarlenMetadata.max_q) names the leaf and both values.
    with self.assertRaises(RuntimeError) as ctx:
      step(torch.zeros(4, 4), {"max_q": 1700, "positions": torch.zeros(4)})
    message = str(ctx.exception)
    self.assertIn("extra_kwargs['max_q']: 1530 -> 1700", message)
    self.assertIn("keep non-tensor values constant", message)
    self.assertNotIn("TreeSpec", message)
    self.assertLess(len(message), 600)
    # A shape change names the tensors and their shapes.
    with self.assertRaisesRegex(
        RuntimeError,
        r"inputs: shape \(4, 4\) float32 -> shape \(6, 4\) float32; "
        r"labels: shape \(4, 4\) float32 -> shape \(6, 4\) float32",
    ):
      step(torch.zeros(6, 4), {"max_q": 1530, "positions": torch.zeros(4)})
    # Different structure (a new kwarg) is reported as such.
    with self.assertRaisesRegex(RuntimeError, r"input structure changed"):
      step(torch.zeros(4, 4), {"max_q": 1530, "positions": torch.zeros(4), "extra": 1})

  def test_trace_cache_key_reports_unhashable_leaf(self) -> None:
    class StepOptions:  # defines __eq__ without __hash__, so it is unhashable
      def __eq__(self, other):
        return isinstance(other, StepOptions)

    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    x = torch.zeros(4, 4)
    with self.assertRaisesRegex(
        TypeError, r"input leaf extra_kwargs\['opts'\] of type .*StepOptions cannot be part"
    ):
      trainer._trace_cache_key(x, x, torch.tensor(1.0), {"opts": StepOptions()})

  def test_trace_cache_key_includes_stride_requires_grad_and_placements(self) -> None:
    """Inputs with the same shape and dtype but a different layout get their own graph."""
    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer.config = SimpleNamespace(compile=SimpleNamespace(max_traced_shapes=1))
    vt = torch.tensor(1.0)

    def step(x):
      key = trainer._trace_cache_key(x, x, vt, {})
      if trainer._select_active_trace(key):
        trainer._traced_step = "graph"
        trainer._cache_active_trace(key)
      return key

    contiguous = torch.zeros(8, 4)
    key = step(contiguous)
    self.assertEqual(step(torch.zeros(8, 4)), key)  # same layout hits
    for other, expected in (
        (torch.zeros(4, 8).t(), r"stride \(1, 8\)"),
        (torch.zeros(8, 4, requires_grad=True), r"requires_grad"),
    ):
      with self.assertRaisesRegex(RuntimeError, rf"inputs: shape \(8, 4\) float32 -> .*{expected}"):
        step(other)

    created_group = not dist.is_initialized()
    if created_group:
      dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
      mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
      sharded = DTensor.from_local(contiguous, mesh, [Shard(0)], run_check=False)
      replicated = DTensor.from_local(contiguous, mesh, [Replicate()], run_check=False)
      self.assertEqual(tuple(sharded.shape), tuple(replicated.shape))
      self.assertNotEqual(
          trainer._trace_cache_key(sharded, sharded, vt, {}),
          trainer._trace_cache_key(replicated, replicated, vt, {}),
      )
      self.assertEqual(
          trainer._trace_cache_key(sharded, sharded, vt, {}),
          trainer._trace_cache_key(
              DTensor.from_local(torch.ones(8, 4), mesh, [Shard(0)], run_check=False),
              sharded, vt, {},
          ),
      )
      key = trainer._trace_cache_key(sharded, sharded, vt, {})
      self.assertIn(
          "mesh (1,) ('dp',) placements (Shard(dim=0))",
          tpu_graph_trainer_module._key_summary(key)[0][1],
      )
      # The summary is found inside caller-wrapped keys too, e.g. (tag, key).
      self.assertEqual(
          tpu_graph_trainer_module._key_summary(("fwd", (4096, key))),
          tpu_graph_trainer_module._key_summary(key),
      )
    finally:
      if created_group:
        dist.destroy_process_group()

  def test_precompiled_trace_load_gets_runtime_args(self) -> None:
    """With compile.precompile_artifact_dir set, the TPU step loads the artifact
    with the step inputs, as GraphTrainer._load_precompiled_fx_trace requires.
    """

    class Loaded(Exception):
      pass

    trainer = object.__new__(tpu_graph_trainer_module.TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer.parallelism_context = None
    trainer.config = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            enable=False,
            enable_passes=False,
            pass_pipeline="none",
            precompile_artifact_dir="/tmp/precompiled",
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
    )
    model = nn.Linear(4, 3, bias=False)
    x, y, vt = torch.randn(4, 4), torch.zeros(4, 3), torch.tensor(4.0)
    extra_kwargs = {"positions": torch.arange(4)}
    with mock.patch.object(
        tpu_graph_trainer_module.TpuGraphTrainingEngine,
        "_load_precompiled_fx_trace",
        side_effect=Loaded,
    ) as load:
      with self.assertRaises(Loaded):
        trainer._make_fx_forward_backward_microbatch(
            model, x, y, vt, list(model.parameters()), extra_kwargs
        )
    load.assert_called_once()
    self.assertIs(load.call_args.args[0], model)
    self.assertEqual(len(load.call_args.args), 2)
    runtime_args = load.call_args.args[1]
    self.assertLen(runtime_args, 4)
    for got, want in zip(runtime_args, (x, y, vt, extra_kwargs)):
      self.assertIs(got, want)

  def test_dual_sc_collectives_config_validation_and_pipeline(self) -> None:
    config = graph_trainer_qwen3_debugmodel()
    config.compile.dual_sc_collectives.enabled = True
    config.compile.dual_sc_collectives.pin_ops = ("ag", "ep_rs", "efsdp_rs")
    config.compile.dual_sc_collectives.fsdp_group_sizes = (64, 1024)
    apply_tpu_graph_trainer_model_transforms(config)

    passes = construct_tpu_pass_pipeline(
        typing.cast(typing.Any, SimpleNamespace(num_static_inputs=0)),
        config,
    )
    self.assertEqual(
        getattr(passes[-1], "func", passes[-1]).__name__,
        "tpu_backend_compile_pass",
    )
    self.assertIs(
        passes[-1].keywords["dual_sc_config"],
        config.compile.dual_sc_collectives,
    )

    bad_ep = graph_trainer_qwen3_debugmodel()
    bad_ep.compile.dual_sc_collectives.ep_group_size = 1
    with self.assertRaisesRegex(ValueError, "ep_group_size"):
      apply_tpu_graph_trainer_model_transforms(bad_ep)

    bad_ops = graph_trainer_qwen3_debugmodel()
    bad_ops.compile.dual_sc_collectives.enabled = True
    bad_ops.compile.dual_sc_collectives.pin_ops = ()
    bad_ops.compile.dual_sc_collectives.offload_small_ep_rs = False
    with self.assertRaisesRegex(ValueError, "pin_ops"):
      apply_tpu_graph_trainer_model_transforms(bad_ops)

    bad_split = graph_trainer_qwen3_debugmodel()
    bad_split.compile.dual_sc_collectives.enabled = True
    bad_split.compile.graph_split.enabled = True
    with self.assertRaisesRegex(ValueError, "graph_split"):
      apply_tpu_graph_trainer_model_transforms(bad_split)

  def test_dual_sc_collectives_layout_pin_and_auto_sizes_config(self) -> None:
    defaults = graph_trainer_qwen3_debugmodel().compile.dual_sc_collectives
    self.assertEqual(defaults.layout_pin, "off")
    self.assertFalse(defaults.fsdp_group_sizes_auto)
    self.assertEqual(defaults.layout_pin_min_bytes, 2 * 1024 * 1024)

    config = graph_trainer_qwen3_debugmodel()
    config.compile.dual_sc_collectives.enabled = True
    config.compile.dual_sc_collectives.fsdp_group_sizes_auto = True
    config.compile.dual_sc_collectives.layout_pin = "outer"
    apply_tpu_graph_trainer_model_transforms(config)

    bad_mode = graph_trainer_qwen3_debugmodel()
    bad_mode.compile.dual_sc_collectives.layout_pin = typing.cast(
        typing.Any, "inner"
    )
    with self.assertRaisesRegex(ValueError, "layout_pin"):
      apply_tpu_graph_trainer_model_transforms(bad_mode)

    bad_bytes = graph_trainer_qwen3_debugmodel()
    bad_bytes.compile.dual_sc_collectives.layout_pin_min_bytes = -1
    with self.assertRaisesRegex(ValueError, "layout_pin_min_bytes"):
      apply_tpu_graph_trainer_model_transforms(bad_bytes)

  def test_qwen3_moe_testmodel_uses_tpu_graph_trainer_model(self) -> None:
    from torchtitan.experiments.tpu.qwen3.config_registry import (
        graph_trainer_qwen3_moe_testmodel,
    )

    config = graph_trainer_qwen3_moe_testmodel()
    self.assertIsInstance(config.model, TpuGraphTrainerQwen3Model.Config)

  def test_forward_step_traces_without_backward_and_shares_the_cache(
      self,
  ) -> None:
    """forward_step: loss + loss metrics without gradients, cached next to the training step."""
    model = nn.Linear(4, 3, bias=False)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    trainer = object.__new__(TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer._collect_moe_routing_metrics = False
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer._aux_loss_outputs_enabled = False
    trainer.parallelism_context = None
    trainer.loss_fn = (
        lambda pred, labels, *, global_valid_tokens: pred.sum()
        / global_valid_tokens
    )
    trainer._graph_splitter = SimpleNamespace(enabled=False)
    trainer._prepare_trace_inputs = None
    trainer._prepare_trace_call_inputs = None
    trainer.config = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            enable=False,
            enable_passes=False,
            pass_pipeline="none",
            max_traced_shapes=3,
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
    )

    def log_prob_loss(pred, labels, *, global_valid_tokens):
      return pred.sum() * 0.0, {"out": pred}

    x4, y4 = torch.randn(4, 4), torch.zeros(4, 3)
    vt = torch.tensor(4.0)
    loss = trainer._make_fx_forward_step(
        model, x4, y4, vt, {}, loss_fn=log_prob_loss, cache_tag="lp"
    )
    torch.testing.assert_close(loss, torch.tensor(0.0))
    torch.testing.assert_close(trainer.last_loss_metrics["out"], model(x4).detach())
    self.assertFalse(trainer.last_loss_metrics["out"].requires_grad)
    self.assertTrue(all(p.grad is None for p in model.parameters()))
    self.assertLen(trainer._trace_cache, 1)

    # The training step with the same inputs gets its own entry.
    trainer._make_fx_forward_backward_microbatch(model, x4, y4, vt, params, {})
    self.assertLen(trainer._trace_cache, 2)
    self.assertIsNotNone(model.weight.grad)

    with mock.patch(
        "torchtitan.experiments.graph_trainer.make_fx_tracer.minimal_fx_tracer",
        wraps=make_fx_tracer.minimal_fx_tracer,
    ) as trace_spy:
      # Same inputs and tag: reused. Another tag: traced again.
      trainer._make_fx_forward_step(
          model, x4, y4, torch.tensor(9.0), {}, loss_fn=log_prob_loss, cache_tag="lp"
      )
      self.assertEqual(trace_spy.call_count, 0)
      trainer._make_fx_forward_step(
          model, x4, y4, vt, {}, loss_fn=log_prob_loss, cache_tag="other"
      )
      self.assertEqual(trace_spy.call_count, 1)
    self.assertLen(trainer._trace_cache, 3)
    torch.testing.assert_close(trainer.last_loss_metrics["out"], model(x4).detach())

    # With compile.graph_split enabled, forward_step ignores it: it compiles the
    # whole forward unsplit and never calls the splitter.
    trainer.config.compile.max_traced_shapes = 4
    splitter = mock.Mock(enabled=True)
    trainer._graph_splitter = splitter
    x5 = torch.randn(5, 4)
    trainer._make_fx_forward_step(
        model, x5, torch.zeros(5, 3), vt, {}, loss_fn=log_prob_loss, cache_tag="lp"
    )
    torch.testing.assert_close(trainer.last_loss_metrics["out"], model(x5).detach())
    splitter.split_and_compile.assert_not_called()
    self.assertLen(trainer._trace_cache, 4)

  def test_forward_step_traces_in_eval_mode_without_training_side_effects(self) -> None:
    """The forward graph is traced in eval mode and without EP step stats; flags are restored."""

    class TrainingOnlyCounter(nn.Module):
      """Like the MoE router: a load-balancing counter updated only in training mode."""

      def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False)
        self.register_buffer("tokens_seen", torch.zeros(()))
        self.collect_ep_drop_stats = True
        self.collect_ep_load_stats = True
        self.seen_flags: list[tuple[bool, bool, bool]] = []

      def forward(self, x):
        self.seen_flags.append(
            (self.training, self.collect_ep_drop_stats, self.collect_ep_load_stats)
        )
        if self.training:
          with torch.no_grad():
            self.tokens_seen.add_(x.shape[0])
        return self.proj(x)

    model = TrainingOnlyCounter()
    model.train()
    trainer = object.__new__(TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer._collect_moe_routing_metrics = False
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer.parallelism_context = None
    trainer._graph_splitter = SimpleNamespace(enabled=False)
    trainer._prepare_trace_inputs = None
    trainer._prepare_trace_call_inputs = None
    trainer.config = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            enable=False, enable_passes=False, pass_pipeline="none", max_traced_shapes=2
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
    )

    def log_prob_loss(pred, labels, *, global_valid_tokens):
      return pred.sum() * 0.0, {"out": pred}

    x, y, vt = torch.randn(4, 4), torch.zeros(4, 3), torch.tensor(4.0)
    for caller_mode in ("train", "eval", "train"):
      getattr(model, caller_mode)()
      trainer._make_fx_forward_step(model, x, y, vt, {}, loss_fn=log_prob_loss, cache_tag="lp")
      self.assertEqual(model.training, caller_mode == "train")  # caller's mode restored
      self.assertTrue(model.collect_ep_drop_stats)
      self.assertTrue(model.collect_ep_load_stats)
    # Traced once, in eval mode with drop and load stats off; the cached graph
    # serves both caller modes, and the training-only counter was never updated.
    self.assertEqual(model.seen_flags, [(False, False, False)])
    self.assertLen(trainer._trace_cache, 1)
    self.assertEqual(float(model.tokens_seen), 0.0)
    torch.testing.assert_close(trainer.last_loss_metrics["out"], model.proj(x).detach())

  def test_forward_step_registers_in_graph_optimizer_buffers_first(self) -> None:
    """With optimizer_compile='in_graph', forward_step registers the optstate buffers before tracing."""
    model = SimpleNamespace(preprocess_inputs=lambda input_dict, **_: (input_dict["input"], (), {}))
    trainer = object.__new__(TpuGraphTrainingEngine)
    trainer.parallelism_context = SimpleNamespace(
        pp_enabled=False, activate_spmd=contextlib.nullcontext
    )
    trainer.config = SimpleNamespace(
        compile=SimpleNamespace(mode="aot_fx_trace", precompile_artifact_dir=None),
        training=SimpleNamespace(max_context_length=8),
        parallelism=None,
    )
    trainer.model_parts = [model]
    trainer.loss_fn = None
    calls = []
    trainer._register_optimizer_buffers = lambda: calls.append("register")
    trainer._make_fx_forward_step = lambda *a, **kw: calls.append("trace") or torch.tensor(0.0)
    for in_graph, expected in ((True, ["register", "trace"]), (False, ["trace"])):
      calls.clear()
      trainer._optimizer_in_graph = in_graph
      trainer.forward_step(input_dict={"input": torch.zeros(4)}, global_valid_tokens=torch.tensor(1.0))
      self.assertEqual(calls, expected)

  def test_precompiled_fx_trace_list_output_adapts_to_fwd_bwd_outputs(self) -> None:
    """Precompiled traces return [loss, *grads]; _make_fx_forward_backward_microbatch adapts them."""
    from unittest.mock import patch

    param = nn.Parameter(torch.ones(2))
    model = SimpleNamespace(named_parameters=lambda: [("w", param)])
    trainer = object.__new__(TpuGraphTrainingEngine)
    trainer.parallelism_context = SimpleNamespace(pp_enabled=False)
    trainer.config = SimpleNamespace(
        compile=SimpleNamespace(
            mode="aot_fx_trace",
            precompile_artifact_dir="/tmp/unused",
            foreach_grad_accum=False,
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
        tpu_config=SimpleNamespace(log_required_ep_capacity_factor=False),
    )
    trainer.model_parts = [model]
    trainer._traced_step = object()
    trainer._trace_cache = {}
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer._aux_loss_outputs_enabled = False
    trainer._collect_moe_routing_metrics = False
    trainer._trace_cache_key = lambda *a: "k"
    trainer._select_active_trace = lambda k: False
    trainer._cache_active_trace = lambda k: None

    fake_loss = torch.tensor(2.5)
    fake_grad = torch.tensor([3.0, 4.0])
    with (
        patch("torchtitan.experiments.graph_trainer.make_fx_tracer.run_traced", return_value=lambda *a: [fake_loss, fake_grad]),
        patch("torchtitan.distributed.utils.get_spmd_context", return_value=contextlib.nullcontext()),
    ):
      loss = trainer._make_fx_forward_backward_microbatch(
          model, torch.zeros(1), torch.zeros(1), torch.tensor(1.0), [param], {}
      )
    self.assertEqual(float(loss), 2.5)
    torch.testing.assert_close(param.grad, fake_grad)
    self.assertEqual(trainer.last_loss_metrics, {})

    trainer._collect_moe_routing_metrics = True
    with (
        patch("torchtitan.experiments.graph_trainer.make_fx_tracer.run_traced", return_value=lambda *a: [fake_loss, fake_grad]),
        patch("torchtitan.distributed.utils.get_spmd_context", return_value=contextlib.nullcontext()),
    ):
      with self.assertRaisesRegex(ValueError, "MoE routing metrics"):
        trainer._make_fx_forward_backward_microbatch(
            model, torch.zeros(1), torch.zeros(1), torch.tensor(1.0), [param], {}
        )

  def test_forward_step_leaves_moe_routing_metrics_untouched(self) -> None:
    """With MoE routing metrics on, forward_step neither collects nor writes them back."""
    self.assertEqual(FwdOutputs._fields, ("loss", "loss_metrics"))
    model = nn.Linear(4, 3, bias=False)
    trainer = object.__new__(TpuGraphTrainingEngine)
    trainer._traced_step = None
    trainer._graph_runner = None
    trainer._trace_cache = {}
    trainer._collect_moe_routing_metrics = True
    trainer._ep_drop_stats_enabled = False
    trainer._ep_load_stats_enabled = False
    trainer.parallelism_context = None
    trainer._graph_splitter = SimpleNamespace(enabled=False)
    trainer._prepare_trace_inputs = None
    trainer._prepare_trace_call_inputs = None
    trainer.config = SimpleNamespace(
        compile=TpuGraphTrainerCompileConfig(
            enable=False, enable_passes=False, pass_pipeline="none"
        ),
        debug=SimpleNamespace(spmd_typechecking=False),
    )

    def log_prob_loss(pred, labels, *, global_valid_tokens):
      return pred.sum() * 0.0, {"out": pred}

    with (
        mock.patch.object(
            tpu_graph_trainer_module, "collect_moe_routing_metric_tensors"
        ) as collect,
        mock.patch.object(
            tpu_graph_trainer_module, "set_moe_routing_metric_tensors"
        ) as set_back,
    ):
      for _ in range(2):  # trace + run, then a cached run
        trainer._make_fx_forward_step(
            model,
            torch.randn(4, 4),
            torch.zeros(4, 3),
            torch.tensor(4.0),
            {},
            loss_fn=log_prob_loss,
        )
    collect.assert_not_called()
    set_back.assert_not_called()

  def test_forward_step_requires_cache_tag_with_custom_loss(self) -> None:
    """A custom loss_fn without a cache_tag would share the default loss's cache slot."""
    trainer = object.__new__(TpuGraphTrainingEngine)
    # pp_enabled makes forward_step stop right after the cache_tag check.
    trainer.parallelism_context = SimpleNamespace(pp_enabled=True)
    trainer.config = SimpleNamespace(compile=SimpleNamespace(mode="aot_fx_trace"))
    kwargs = dict(input_dict={}, global_valid_tokens=torch.tensor(1.0))

    def custom_loss(pred, labels, *, global_valid_tokens):
      return pred.sum()

    with self.assertRaisesRegex(ValueError, "needs a cache_tag"):
      trainer.forward_step(**kwargs, loss_fn=custom_loss)
    # With a tag, or with the default loss and no tag, the check passes.
    for extra in (dict(loss_fn=custom_loss, cache_tag="custom"), {}):
      with self.assertRaises(NotImplementedError):
        trainer.forward_step(**kwargs, **extra)

  def test_forward_pass_pipeline_has_no_backward_schedules(self) -> None:
    dual_sc = DualSparseCoreConfig()
    config = SimpleNamespace(
        compile=SimpleNamespace(
            memory_policy="tpu_selective",
            fsdp_barrier_policy="interleave",
            enable_remat_barriers=True,
            dual_sc_collectives=dual_sc,
        )
    )
    passes = tpu_backend_pass.construct_tpu_forward_pass_pipeline(None, config)
    names = [getattr(p, "__name__", type(p).__name__) for p in passes]
    self.assertEqual(passes[-1], tpu_backend_pass.tpu_backend_compile_pass)
    self.assertNotIn("selective_activation_remat_pass", names)
    self.assertFalse(any("remat" in name or "fsdp" in name for name in names))

    # Dual-SparseCore pinning applies to the forward-only graph as in training.
    dual_sc.enabled = True
    compile_pass = tpu_backend_pass.construct_tpu_forward_pass_pipeline(
        None, config
    )[-1]
    self.assertIs(compile_pass.func, tpu_backend_pass.tpu_backend_compile_pass)
    self.assertIs(compile_pass.keywords["dual_sc_config"], dual_sc)

  def test_load_checkpoint_registers_in_graph_optimizer_buffers(self) -> None:
    import tempfile
    import torch.distributed.checkpoint as dcp
    from torchtitan.components.checkpointer.base import ModelWrapper

    def make_engine():
      model = nn.Linear(4, 3, bias=False)
      engine = object.__new__(TpuGraphTrainingEngine)
      engine._optimizer_in_graph = True
      engine._opt_state_registered = False
      engine.model_parts = [model]
      engine.device = torch.device("cpu")
      engine.optim = SimpleNamespace(
          lr_schedulers=SimpleNamespace(
              schedulers=[SimpleNamespace(get_last_lr=lambda: [1e-3])]
          )
      )
      engine.config = SimpleNamespace(
          checkpointer=SimpleNamespace(load_step=-1)
      )
      return engine, model

    src_engine, src_model = make_engine()
    src_engine._register_optimizer_buffers()
    src_model._optstate_weight_exp_avg.fill_(2.5)
    src_model._optstate_weight_exp_avg_sq.fill_(0.75)
    src_model._optstate_step.fill_(3.0)

    with tempfile.TemporaryDirectory() as tmpdir:
      dcp.save(
          {"model": ModelWrapper(src_model)},
          checkpoint_id=tmpdir,
          no_dist=True,
      )

      dst_engine, dst_model = make_engine()

      def fake_load(step=-1):
        del step
        dcp.load(
            {"model": ModelWrapper(dst_model)},
            checkpoint_id=tmpdir,
            no_dist=True,
        )
        return True

      dst_engine.checkpointer = SimpleNamespace(load=fake_load)
      self.assertFalse(dst_engine._opt_state_registered)
      self.assertTrue(dst_engine.load_checkpoint())
      self.assertTrue(dst_engine._opt_state_registered)
      torch.testing.assert_close(
          dst_model._optstate_step, torch.tensor(3.0)
      )
      torch.testing.assert_close(
          dst_model._optstate_weight_exp_avg,
          torch.full_like(dst_model.weight, 2.5),
      )
      torch.testing.assert_close(
          dst_model._optstate_weight_exp_avg_sq,
          torch.full_like(dst_model.weight, 0.75),
      )


class InstallTpuParallelizeTest(absltest.TestCase):
  """CPU tests for `install_tpu_parallelize` one-shot wrapper."""

  def test_install_tpu_parallelize_dispatches_and_cleans_up(self) -> None:
    from torchtitan.experiments.tpu.parallelize import install_tpu_parallelize
    from torchtitan.experiments.tpu.qwen3.config_registry import qwen3_debugmodel
    from torchtitan.models.qwen3.model import Qwen3Model

    cfg = qwen3_debugmodel()
    with torch.device("meta"):
      model = cfg.model.build()

    with (
        mock.patch(
            "torchtitan.experiments.tpu.qwen3.infra.parallelize.parallelize_qwen3",
            return_value=model,
        ) as mock_tpu_par,
        mock.patch(
            "torchtitan.experiments.tpu.workarounds.apply_patches"
        ) as mock_patches,
    ):
      install_tpu_parallelize(model, cfg, tpu_compile_mode="layer")
      self.assertIn("parallelize", model.__dict__)
      out = model.parallelize(
          parallelism_context=None,
          training=cfg.training,
          parallelism=cfg.parallelism,
          compile_config=cfg.compile,
          ac_config=cfg.activation_checkpoint,
          dump_folder="",
      )
    self.assertIs(out, model)
    mock_patches.assert_called_once_with(model, cfg)
    mock_tpu_par.assert_called_once()
    self.assertEqual(mock_tpu_par.call_args.kwargs["tpu_compile_mode"], "layer")
    self.assertNotIn("parallelize", model.__dict__)

    with (
        mock.patch.object(
            Qwen3Model, "parallelize", return_value=model
        ) as mock_cls_par,
        mock.patch(
            "torchtitan.experiments.tpu.workarounds.apply_patches"
        ) as mock_patches,
    ):
      install_tpu_parallelize(model, cfg, tpu_compile_mode=None)
      out = model.parallelize(
          parallelism_context=None,
          training=cfg.training,
          parallelism=cfg.parallelism,
          compile_config=cfg.compile,
          ac_config=cfg.activation_checkpoint,
          dump_folder="",
      )
    self.assertIs(out, model)
    mock_patches.assert_called_once_with(model, cfg)
    mock_cls_par.assert_called_once()
    self.assertNotIn("tpu_compile_mode", mock_cls_par.call_args.kwargs)
    self.assertNotIn("parallelize", model.__dict__)


class TpuGraphTrainerEpLoadStatsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("_single_rank", False, False, False),
      ("_ep_dp_cp", True, True, False),
      ("_ep_tp", True, True, True),
      # tp without EP holds the same tokens: the max must not span tp.
      ("_tp_without_ep", True, False, True),
  )
  def test_load_stats_max_over_token_holding_ranks(
      self, has_loss_mesh, ep_enabled, has_tp_mesh
  ):
    loss_mesh = object() if has_loss_mesh else None
    tp_group = object()
    tp_mesh = (
        SimpleNamespace(get_group=lambda: tp_group) if has_tp_mesh else None
    )
    meshes = {"loss": loss_mesh, "tp": tp_mesh}
    trainer = SimpleNamespace(
        _ep_load_stats_enabled=True,
        # Layer 0's worst chunk sends 16 routes to one rank, twice its
        # balanced 8; layer 1's sends 6.
        _ep_load_stats_L2=torch.tensor([[16, 8], [6, 8]], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=ep_enabled, get_optional_mesh=meshes.__getitem__
        ),
        num_completed_steps=3,
    )
    with mock.patch.object(
        tpu_graph_trainer_module,
        "_dist_max_tensor",
        side_effect=lambda x, mesh=None, extra_pg=None: x,
    ) as max_mock, mock.patch.object(
        tpu_graph_trainer_module.logger, "info"
    ) as info_mock:
      global_L2 = TpuGraphTrainingEngine._maybe_log_ep_load_stats(
          typing.cast(typing.Any, trainer)
      )
    max_mock.assert_called_once()
    args, kwargs = max_mock.call_args
    self.assertIs(args[1], loss_mesh)
    self.assertIs(
        kwargs["extra_pg"], tp_group if ep_enabled and has_tp_mesh else None
    )
    self.assertEqual(global_L2.dtype, torch.int64)
    self.assertEqual(global_L2.tolist(), [[16, 8], [6, 8]])
    (message,), _ = info_mock.call_args
    self.assertIn(
        "[ep_load] step=3 required_capacity_factor=2.0000 (moe_layer=0)",
        message,
    )
    self.assertIn("per_layer=[2.00,0.75]", message)
    # Lower median of [2.00, 0.75].
    self.assertIn("median_layer=0.7500", message)

  def test_unrecorded_load_stats_raise(self):
    # A scan sink buffer left at its -1 sentinel: layer 0 never recorded.
    trainer = SimpleNamespace(
        _ep_load_stats_enabled=True,
        _ep_load_stats_L2=torch.tensor([[-1, -1], [6, 8]], dtype=torch.int32),
        parallelism_context=SimpleNamespace(
            ep_enabled=False, get_optional_mesh=lambda name: None
        ),
        num_completed_steps=1,
    )
    with mock.patch.object(
        tpu_graph_trainer_module,
        "_dist_max_tensor",
        side_effect=lambda x, mesh=None, extra_pg=None: x,
    ):
      with self.assertRaisesRegex(RuntimeError, r"MoE layer\(s\) \[0\]"):
        TpuGraphTrainingEngine._maybe_log_ep_load_stats(
            typing.cast(typing.Any, trainer)
        )

  def test_load_stats_off_logs_nothing(self):
    trainer = SimpleNamespace(_ep_load_stats_enabled=False)
    self.assertIsNone(
        TpuGraphTrainingEngine._maybe_log_ep_load_stats(
            typing.cast(typing.Any, trainer)
        )
    )

  def test_dist_max_tensor_without_groups_is_a_no_op(self):
    x = torch.tensor([3, 1])
    self.assertIs(tpu_graph_trainer_module._dist_max_tensor(x, None), x)

  @parameterized.named_parameters(("_off", False), ("_on", True))
  def test_flag_without_ep_layers_stays_off(self, flag):
    config = SimpleNamespace(
        tpu_config=SimpleNamespace(log_required_ep_capacity_factor=flag)
    )
    trainer = SimpleNamespace(
        model_parts=[nn.Linear(2, 2)],
        config=config,
        _ep_step_stats_unavailable=lambda **kwargs: None,
    )
    with mock.patch.object(
        tpu_graph_trainer_module.logger, "warning"
    ) as warning_mock:
      enabled = TpuGraphTrainingEngine._configure_ep_load_stats(
          typing.cast(typing.Any, trainer)
      )
    self.assertFalse(enabled)
    if flag:
      (message,), _ = warning_mock.call_args
      self.assertIn("no MoE layer runs a TPU EP transport", message)
    else:
      warning_mock.assert_not_called()

  def test_ep_step_stats_unavailable_allows_stacked_for_drop_and_load_stats(self):
    from torchtitan.experiments.tpu.graph_trainer import layer_stack

    stacked = layer_stack.StackedLayers(
        nn.ModuleDict({"0": nn.Linear(2, 2)}), [], use_scan=True
    )
    cfg = SimpleNamespace(compile=SimpleNamespace(precompile_artifact_dir=""))
    trainer = SimpleNamespace(model_parts=[stacked], config=cfg)
    # Default allow_stacked=False still reports stacked layers; allow_stacked=True
    # (used by both drop stats and load stats) allows stacked layers.
    self.assertIn(
        "stacked layers",
        TpuGraphTrainingEngine._ep_step_stats_unavailable(
            typing.cast(typing.Any, trainer)
        ),
    )
    self.assertIsNone(
        TpuGraphTrainingEngine._ep_step_stats_unavailable(
            typing.cast(typing.Any, trainer),
            allow_stacked=True,
        )
    )
    # Precompiled steps remain unavailable for both.
    precomp_trainer = SimpleNamespace(
        model_parts=[stacked],
        config=SimpleNamespace(
            compile=SimpleNamespace(precompile_artifact_dir="/tmp/precomp")
        ),
    )
    for allow_stacked in (False, True):
      self.assertIn(
          "precompiled",
          TpuGraphTrainingEngine._ep_step_stats_unavailable(
              typing.cast(typing.Any, precomp_trainer),
              allow_stacked=allow_stacked,
          ),
      )

  def test_flag_is_cli_addressable(self):
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
        "--tpu_config.log_required_ep_capacity_factor",
    ])
    self.assertTrue(config.tpu_config.log_required_ep_capacity_factor)
    default = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
    ])
    self.assertFalse(default.tpu_config.log_required_ep_capacity_factor)


class InGraphOptimStepFinitenessTest(absltest.TestCase):
  """In-graph optim_step must match Optim._update's non-finite guard."""

  def _make_engine(
      self, raw_loss: float | None, raw_norm: float | None
  ) -> TpuGraphTrainingEngine:
    engine = object.__new__(TpuGraphTrainingEngine)
    engine._optimizer_in_graph = True
    engine.optim = SimpleNamespace(
        lr_schedulers=SimpleNamespace(step=mock.Mock()), ema=None
    )
    engine.device = torch.device("cpu")
    engine.num_completed_steps = 0
    engine.loss = torch.tensor(raw_loss) if raw_loss is not None else None
    engine._last_grad_norm = (
        torch.tensor(raw_norm) if raw_norm is not None else None
    )
    engine.parallelism_context = SimpleNamespace(
        pp_enabled=False, get_optional_mesh=lambda *_a, **_k: None
    )
    return engine

  def test_finite_step_advances_schedule_and_returns_norm(self):
    engine = self._make_engine(1.5, 2.5)
    grad_norm = engine.optim_step()
    engine.optim.lr_schedulers.step.assert_called_once()
    self.assertEqual(engine.num_completed_steps, 1)
    self.assertAlmostEqual(float(grad_norm.item()), 2.5)

  def test_all_reduces_loss_finiteness_over_loss_mesh(self):
    engine = self._make_engine(1.5, 2.5)
    fake_group = object()
    fake_mesh = SimpleNamespace(get_group=lambda: fake_group)
    engine.parallelism_context = SimpleNamespace(
        get_optional_mesh=lambda name: fake_mesh if name == "loss" else None
    )
    with mock.patch.object(torch.distributed, "all_reduce") as mock_all_reduce:
      engine.optim_step()
    mock_all_reduce.assert_called_once()
    args, kwargs = mock_all_reduce.call_args
    self.assertEqual(int(args[0].item()), 1)
    self.assertEqual(kwargs["op"], torch.distributed.ReduceOp.MIN)
    self.assertIs(kwargs["group"], fake_group)

  def test_nonfinite_loss_or_grad_norm_stops_before_advancing_state(self):
    for name, raw_loss, raw_norm in (
        ("nan_grad_norm", 1.0, float("nan")),
        ("inf_grad_norm", 1.0, float("inf")),
        ("nan_loss", float("nan"), 1.0),
        ("inf_loss", float("inf"), 1.0),
    ):
      with self.subTest(case=name):
        engine = self._make_engine(raw_loss, raw_norm)
        with self.assertRaisesRegex(RuntimeError, "not finite"):
          engine.optim_step()
        engine.optim.lr_schedulers.step.assert_not_called()
        self.assertEqual(engine.num_completed_steps, 0)


if __name__ == "__main__":
  absltest.main()
