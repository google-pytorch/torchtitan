"""Tests for TPU expert parallelism on Qwen3 (model config wiring and recipes).

CPU-only config tests: the Qwen3 model configs apply `use_expert_parallel` from
`update_from_config`, also under the MaxText FLOPs wrappers; EP = 1 resolves as
upstream; `qwen3_moe_30b` keeps upstream's all-to-all; and the
Qwen3 EP recipes carry the EP, chunk, transport and graph-split settings their
docstrings state. `use_expert_parallel` itself is tested in
`tests/test_roe_ep_dispatcher_distributed.py`.
"""

import copy
import dataclasses
import re
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.config.manager import ConfigManager
from torchtitan.experiments.graph_trainer.qwen3.model import (
    GraphTrainerQwen3Model,
)
from torchtitan.experiments.tpu import tpu_flags
from torchtitan.experiments.tpu.components import expert_parallel
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.graph_trainer.config import (
    apply_tpu_graph_trainer_model_transforms,
)
from torchtitan.experiments.tpu.graph_trainer.qwen3 import (
    MaxTextTpuGraphTrainerQwen3Model,
    TpuGraphTrainerQwen3Config,
    model_registry as tpu_graph_qwen3_registry,
    parallelize_qwen3 as tpu_graph_parallelize_qwen3,
)
import torchtitan.experiments.tpu.qwen3 as tpu_qwen3
from torchtitan.experiments.tpu.qwen3 import config_registry
from torchtitan.experiments.tpu.qwen3.model import (
    MaxTextQwen3Config,
    TpuQwen3Config,
)
from torchtitan.experiments.tpu.tpu_job_config import TPUConfig
from torchtitan.models.common.moe import MoE, RoutedExperts
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models.qwen3.model import Qwen3Model

# `update_from_config` needs the batch sizes (in samples) when an MoE layer
# uses `MoELoadBalanceAuxLoss`, as Trainer passes them.
_BATCH_KWARGS = dict(global_batch_size=8, local_global_batch_size=8)

_EP_FLAGS = tpu_flags.merge_flags(
    tpu_flags.SPARSECORE_COLLECTIVE_OFFLOAD,
    tpu_flags.SPARSECORE_REDUCE_SCATTER_V2,
    tpu_flags.LAYER_SCHEDULER_FOR_DEPENDENT_COLLECTIVES,
    tpu_flags.EP_GATHER_COPY_ON_TENSORCORE,
)


def _job_config(ep_degree: int = 1, **tpu_config_kwargs):
  """The fields of a job config that the Qwen3 `update_from_config` reads."""
  return SimpleNamespace(
      parallelism=ParallelismConfig(expert_parallel_degree=ep_degree),
      tpu_config=TPUConfig(**tpu_config_kwargs),
      training=TrainingConfig(max_context_length=128),
  )


def _testmodel_moe(config_cls):
  """A fresh `testmodel_moe` (8 experts, top-2, dim 128) as `config_cls`."""
  config = copy.deepcopy(tpu_qwen3.qwen3_configs["testmodel_moe"])
  return config_cls(
      **{
          field.name: getattr(config, field.name)
          for field in dataclasses.fields(Qwen3Model.Config)
          if field.init
      }
  )


def _dispatchers(model_config):
  return [
      d
      for _, d, _, _ in model_config.traverse(AllToAllTokenDispatcher.Config)
  ]


def _routed_experts(model_config):
  return [e for _, e, _, _ in model_config.traverse(RoutedExperts.Config)]


def _assert_same_repr(test, actual, expected) -> None:
  """Asserts equal reprs, showing only where they first differ.

  The configs' reprs are long enough that `assertEqual`'s full diff takes
  minutes.
  """
  actual, expected = _normalized_repr(actual), _normalized_repr(expected)
  test.assertTrue(actual == expected, _first_difference(actual, expected))


def _normalized_repr(config) -> str:
  """``repr(config)`` without object addresses, which differ between copies."""
  return re.sub(r" at 0x[0-9a-f]+", "", repr(config))


def _first_difference(actual: str, expected: str) -> str:
  """Where two config reprs first differ, with some context."""
  index = next(
      (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
      min(len(actual), len(expected)),
  )
  start = max(0, index - 200)
  return (
      f"reprs differ at {index}:\n  actual:   ...{actual[start:index + 200]}"
      f"\n  expected: ...{expected[start:index + 200]}"
  )


def _upstream_update(model_config, job_config):
  """`model_config` updated by upstream's `update_from_config` alone (main)."""
  reference = copy.deepcopy(model_config)
  Qwen3Model.Config.update_from_config(
      reference, config=job_config, **_BATCH_KWARGS
  )
  return reference


_EP_CONFIG_CLASSES = [
    dict(testcase_name="tpu", config_cls=TpuQwen3Config),
    dict(testcase_name="graph_trainer", config_cls=TpuGraphTrainerQwen3Config),
]


class Qwen3ExpertParallelWiringTest(parameterized.TestCase):
  """The Qwen3 model configs apply TPU EP from `update_from_config`."""

  def test_debug_recipes_leave_the_shared_test_config_alone(self):
    config_registry.graph_trainer_qwen3_moe_debugmodel()
    shared = tpu_qwen3.qwen3_configs["testmodel_moe"]
    for dispatcher in _dispatchers(shared):
      self.assertIs(type(dispatcher), AllToAllTokenDispatcher.Config)
    for experts in _routed_experts(shared):
      self.assertIs(type(experts), RoutedExperts.Config)

  def test_from_config_forwards_every_tpu_config_ep_field(self):
    """Every `tpu_config.ep_*` field reaches `use_expert_parallel`.

    Qwen3 and Qwen3.5 both read the EP flags through
    `use_expert_parallel_from_config`, so a new `ep_*` field that it doesn't
    forward would be silently ignored by both.
    """
    ep_fields = [
        field.name
        for field in dataclasses.fields(TPUConfig)
        if field.name.startswith("ep_")
    ]
    self.assertNotEmpty(ep_fields)
    job_config = SimpleNamespace(
        parallelism=ParallelismConfig(expert_parallel_degree=2),
        tpu_config=SimpleNamespace(**{name: object() for name in ep_fields}),
    )
    with mock.patch.object(expert_parallel, "use_expert_parallel") as use:
      expert_parallel.use_expert_parallel_from_config(object(), job_config)
    kwargs = use.call_args.kwargs
    self.assertEqual(kwargs["ep_degree"], 2)
    forwarded = {id(value) for value in kwargs.values()}
    self.assertEqual(
        [
            name
            for name in ep_fields
            if id(getattr(job_config.tpu_config, name)) not in forwarded
        ],
        [],
    )

  def test_registries_return_the_ep_configs(self):
    self.assertIsInstance(
        tpu_qwen3.model_registry("30B-A3B").model, TpuQwen3Config
    )
    self.assertIsInstance(
        tpu_graph_qwen3_registry("30B-A3B").model, TpuGraphTrainerQwen3Config
    )
    self.assertIsInstance(
        config_registry.qwen3_moe_testmodel().model_spec.model, TpuQwen3Config
    )
    # The FLOPs wrappers keep the EP wiring.
    self.assertTrue(issubclass(MaxTextQwen3Config, TpuQwen3Config))
    self.assertTrue(
        issubclass(
            MaxTextTpuGraphTrainerQwen3Model.Config, TpuGraphTrainerQwen3Config
        )
    )
    # They still build the upstream modules.
    self.assertIs(TpuQwen3Config._owner, Qwen3Model)
    self.assertIs(MaxTextQwen3Config._owner, Qwen3Model)
    self.assertIs(TpuGraphTrainerQwen3Config._owner, GraphTrainerQwen3Model)

  @parameterized.named_parameters(_EP_CONFIG_CLASSES)
  def test_ep1_leaves_the_config_as_upstream_does(self, config_cls):
    model_config = _testmodel_moe(config_cls)
    job_config = _job_config(ep_degree=1, ep_transport="auto")
    reference = _upstream_update(model_config, job_config)

    model_config.update_from_config(config=job_config, **_BATCH_KWARGS)

    _assert_same_repr(self, model_config.layers, reference.layers)
    self.assertEqual(
        [type(d) for d in _dispatchers(model_config)],
        [type(d) for d in _dispatchers(reference)],
    )
    self.assertEqual(
        [type(e) for e in _routed_experts(model_config)],
        [type(e) for e in _routed_experts(reference)],
    )

  @parameterized.named_parameters(_EP_CONFIG_CLASSES)
  def test_ep2_swaps_in_the_tpu_ep_classes(self, config_cls):
    model_config = _testmodel_moe(config_cls)

    model_config.update_from_config(
        config=_job_config(ep_degree=2), **_BATCH_KWARGS
    )

    dispatchers = _dispatchers(model_config)
    routed = _routed_experts(model_config)
    self.assertLen(dispatchers, 3)
    self.assertLen(routed, 3)
    for dispatcher in dispatchers:
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
    for experts in routed:
      self.assertIs(type(experts), TpuRoutedExperts.Config)

  def test_ep_flags_apply_to_a_recipe_from_the_command_line(self):
    """`--parallelism.expert_parallel_degree` alone turns on TPU EP."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=qwen3_moe_30b_fsdp_only_full_ac_benchmark",
        "--parallelism.expert_parallel_degree=4",
        "--tpu_config.ep_token_chunks=4",
        # The recipe's compiled gradient norm supports only EP = 1.
        "--compile.no-compile_grad_norm",
    ])
    model_config = config.model_spec.model

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    for dispatcher in _dispatchers(model_config):
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
    for experts in _routed_experts(model_config):
      self.assertEqual(experts.num_token_chunks, 4)
      self.assertTrue(experts.scale_before_down_proj)

  def test_maxtext_recipe_keeps_ep_wiring_and_maxtext_flops(self):
    config = config_registry.qwen3_moe_30b_fsdp_only_maxtext_benchmark()
    model_config = config.model_spec.model
    self.assertIsInstance(model_config, MaxTextTpuGraphTrainerQwen3Model.Config)
    config.parallelism.expert_parallel_degree = 4

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    for dispatcher in _dispatchers(model_config):
      self.assertEqual(dispatcher.ep_transport, "auto")
    with torch.device("meta"):
      model = model_config.build()
    # MaxText's convention (as in `test_mfu_flops`), not upstream's.
    self.assertEqual(
        model_config.get_nparams_and_flops(model, seq_len=2048)[1],
        20_665_860_096,
    )


def _resolved(recipe):
  """A recipe and its model config after `update_from_config`."""
  config = recipe()
  model_config = config.model_spec.model
  model_config.update_from_config(config=config, **_BATCH_KWARGS)
  return config, model_config


class Qwen3ExistingRecipesTest(parameterized.TestCase):
  """Existing Qwen3 recipes resolve as they did before the wiring."""

  @parameterized.named_parameters(
      dict(testcase_name="qwen3_moe_30b", recipe=config_registry.qwen3_moe_30b),
      dict(
          testcase_name="qwen3_moe_30b_proxy",
          recipe=config_registry.qwen3_moe_30b_proxy,
      ),
  )
  def test_ep128_recipe_keeps_upstream_all_to_all(self, recipe):
    config = recipe()
    self.assertEqual(config.parallelism.expert_parallel_degree, 128)
    self.assertEqual(config.tpu_config.ep_transport, "all_to_all")
    model_config = config.model_spec.model
    before = copy.deepcopy(model_config)
    reference = _upstream_update(model_config, config)

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    before_dispatchers = _dispatchers(before)
    after_dispatchers = _dispatchers(model_config)
    self.assertLen(after_dispatchers, len(before_dispatchers))
    for old, new in zip(before_dispatchers, after_dispatchers):
      self.assertIs(type(new), TpuAllToAllTokenDispatcher.Config)
      self.assertIsNone(old.ep_transport)
      self.assertEqual(new.ep_transport, "all_to_all")
      self.assertIsNone(new.ep_capacity_factor)
      self.assertFalse(new.fuse_route_score_backward)
      # The transport the dispatcher runs is the one it ran before.
      self.assertEqual(new.build().ep_transport, old.build().ep_transport)
      self.assertEqual(new.build().ep_transport, "all_to_all")
    for experts in _routed_experts(model_config):
      self.assertIs(type(experts), TpuRoutedExperts.Config)
      self.assertFalse(experts.scale_before_down_proj)
      self.assertEqual(experts.num_token_chunks, 1)
    # Apart from the now explicit transport, the resolved config is upstream's.
    for dispatcher in after_dispatchers:
      dispatcher.ep_transport = None
    _assert_same_repr(self, model_config.layers, reference.layers)

  @parameterized.named_parameters(
      dict(
          testcase_name="moe_testmodel",
          recipe=config_registry.qwen3_moe_testmodel,
      ),
      dict(
          testcase_name="moe_30b_fsdp",
          recipe=config_registry.qwen3_moe_30b_fsdp_only_full_ac_benchmark,
      ),
      dict(
          testcase_name="moe_235b_offload",
          recipe=config_registry.qwen3_moe_235b_fsdp_activation_offload_4x4x4,
      ),
      dict(testcase_name="dense_8b", recipe=config_registry.qwen3_8b),
  )
  def test_ep1_recipe_resolves_as_upstream(self, recipe):
    config = recipe()
    self.assertEqual(config.parallelism.expert_parallel_degree, 1)
    model_config = config.model_spec.model
    reference = _upstream_update(model_config, config)

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    _assert_same_repr(self, model_config.layers, reference.layers)


_EP_RECIPES = [
    dict(
        testcase_name="moe_30b_ep_benchmark",
        recipe=config_registry.qwen3_moe_30b_ep_benchmark,
        ep_degree=4,
        num_token_chunks=4,
        num_layers=48,
        dp_shard=-1,
    ),
    dict(
        testcase_name="moe_235b_split_ep",
        recipe=config_registry.qwen3_moe_235b_split_ep,
        ep_degree=8,
        num_token_chunks=8,
        num_layers=94,
        dp_shard=128,
    ),
]


class Qwen3EpRecipesTest(parameterized.TestCase):
  """The Qwen3 EP recipes."""

  def test_debugmodel_is_the_ep1_split_base(self):
    config, model_config = _resolved(
        config_registry.graph_trainer_qwen3_moe_debugmodel
    )
    self.assertEqual(config.parallelism.expert_parallel_degree, 1)
    self.assertIsNone(config.tpu_config.ep_transport)
    self.assertIsInstance(model_config, TpuGraphTrainerQwen3Config)
    self.assertIs(config.model_spec.parallelize_fn, tpu_graph_parallelize_qwen3)
    self.assertLen(model_config.layers, 3)
    split = config.compile.graph_split
    self.assertTrue(split.enabled)
    self.assertEqual(split.forward_layers_per_executable, 1)
    self.assertEqual(split.backward_layers_per_executable, 1)
    self.assertEqual(split.backward_partition_mode, "by_layer")
    self.assertFalse(config.compile.compile_grad_norm)
    for experts in _routed_experts(model_config):
      self.assertTrue(experts.inner_experts.use_pallas_grouped_mm)
      self.assertTrue(experts.inner_experts.use_pallas_paired_grouped_mm)
    # The global batch-wise aux loss, which the routing metrics need.
    for _, moe, _, _ in model_config.traverse(MoE.Config):
      self.assertIsNone(moe.load_balance_coeff)
      self.assertEqual(moe.router.aux_loss.type, "batch_wise")
    apply_tpu_graph_trainer_model_transforms(config)

  def test_enable_alone_runs_ep_with_the_dispatchers_transport(self):
    """`enable_expert_parallel` without `tune_expert_parallel` is valid EP."""
    config = config_registry.qwen3_moe_30b_fsdp_only_full_ac_benchmark()
    self.assertTrue(config.compile.fsdp_allreduce_slice_parameter_patterns)
    expert_parallel.enable_expert_parallel(config, ep_degree=4)
    self.assertEqual(config.parallelism.expert_parallel_degree, 4)
    self.assertFalse(config.compile.compile_grad_norm)
    self.assertEqual(config.compile.fsdp_allreduce_slice_parameter_patterns, ())
    self.assertFalse(config.compile.graph_split.enabled)  # Left to the recipe.
    self.assertIsNone(config.tpu_config.ep_token_chunks)
    config.__post_init__()
    apply_tpu_graph_trainer_model_transforms(config)
    model_config = config.model_spec.model
    model_config.update_from_config(config=config, **_BATCH_KWARGS)
    for dispatcher in _dispatchers(model_config):
      self.assertEqual(dispatcher.ep_transport, "auto")

  def test_tune_needs_graph_split(self):
    config = config_registry.qwen3_moe_30b_fsdp_only_full_ac_benchmark()
    expert_parallel.enable_expert_parallel(config, ep_degree=4)
    with self.assertRaisesRegex(ValueError, "graph-split"):
      expert_parallel.tune_expert_parallel(config)

  @parameterized.named_parameters(_EP_RECIPES)
  def test_ep_recipe_settings(
      self, recipe, ep_degree, num_token_chunks, num_layers, dp_shard
  ):
    config, model_config = _resolved(recipe)
    self.assertIsInstance(model_config, TpuGraphTrainerQwen3Config)
    self.assertIs(config.model_spec.parallelize_fn, tpu_graph_parallelize_qwen3)
    self.assertLen(model_config.layers, num_layers)

    parallelism = config.parallelism
    self.assertEqual(parallelism.expert_parallel_degree, ep_degree)
    self.assertEqual(parallelism.data_parallel_shard_degree, dp_shard)
    self.assertTrue(parallelism.use_simple_fsdp)
    self.assertTrue(parallelism.enable_tpu_topo_mesh)
    self.assertEqual(parallelism.fsdp_reshard_after_forward, "always")

    tpu_config = config.tpu_config
    self.assertEqual(tpu_config.ep_transport, "auto")
    self.assertTrue(tpu_config.ep_scale_before_down_proj)
    self.assertEqual(tpu_config.ep_token_chunks, num_token_chunks)
    self.assertIsNone(tpu_config.ep_capacity_factor)  # Dropless.
    self.assertEqual(tpu_config.eager_mode, "DEFER_AND_FUSE")

    compile_config = config.compile
    self.assertFalse(compile_config.compile_grad_norm)
    self.assertFalse(compile_config.use_scan_layers)
    self.assertEqual(compile_config.fsdp_allreduce_slice_parameter_patterns, ())
    split = compile_config.graph_split
    self.assertTrue(split.enabled)
    self.assertEqual(split.forward_layers_per_executable, 1)
    self.assertEqual(split.backward_layers_per_executable, 1)
    self.assertEqual(split.backward_partition_mode, "by_layer")
    self.assertIsNone(split.pipeline_kinds)
    self.assertEqual(
        {k: config.libtpu_init_flags[k] for k in _EP_FLAGS},
        dict(_EP_FLAGS),
    )

    # The resolved model: TPU EP on every MoE layer, routing weights before
    # W2 (with the Pallas grouped matmuls it needs), and the chunk count.
    dispatchers = _dispatchers(model_config)
    routed = _routed_experts(model_config)
    self.assertLen(dispatchers, num_layers)
    self.assertLen(routed, num_layers)
    for dispatcher in dispatchers:
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
      self.assertIsNone(dispatcher.ep_capacity_factor)
      self.assertEqual(dispatcher.num_experts % ep_degree, 0)
      self.assertLessEqual(ep_degree, dispatcher.top_k)  # Ring-of-Experts.
    for experts in routed:
      self.assertIs(type(experts), TpuRoutedExperts.Config)
      self.assertTrue(experts.scale_before_down_proj)
      self.assertEqual(experts.num_token_chunks, num_token_chunks)
      self.assertTrue(experts.inner_experts.use_pallas_grouped_mm)

    # Passes the TPU trainer and GraphTrainer config validation.
    config.__post_init__()
    apply_tpu_graph_trainer_model_transforms(config)



if __name__ == "__main__":
  absltest.main()
