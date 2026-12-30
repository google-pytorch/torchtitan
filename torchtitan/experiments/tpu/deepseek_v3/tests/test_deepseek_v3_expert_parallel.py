"""Tests for TPU expert parallelism on DeepSeek-V3 (model config wiring).

CPU-only: the TPU DeepSeek-V3 registries and recipes return configs that apply
`use_expert_parallel` from `update_from_config`, EP = 1 resolves as upstream,
and the EP flags turn on TPU EP on the 671B proxy recipes from the command line.
"""

import copy
import re
from types import SimpleNamespace
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from torch import nn
from torchtitan.config import apply_overrides, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.tpu.config_manager import ConfigManager
from torchtitan.experiments.tpu.components.router import TpuDeepSeekV3Router
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
import torchtitan.experiments.tpu.deepseek_v3 as tpu_deepseek_v3
from torchtitan.experiments.tpu.deepseek_v3 import config_registry
from torchtitan.experiments.tpu.deepseek_v3.model import TpuDeepSeekV3Config
from torchtitan.experiments.tpu.graph_trainer import deepseek_v3 as tpu_graph
from torchtitan.experiments.tpu.graph_trainer.config import (
    apply_tpu_graph_trainer_model_transforms,
)
from torchtitan.experiments.tpu.overrides.discarded_token_counter import (
    TpuDiscardedTokenCounterTpuDeepSeekV3Router,
)
from torchtitan.experiments.tpu.tpu_job_config import TPUConfig
from torchtitan.models.common.moe import RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.token_dispatcher import AllToAllTokenDispatcher
from torchtitan.models import deepseek_v3 as upstream_deepseek_v3
from torchtitan.models.deepseek_v3 import DeepSeekV3Model
from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

_BATCH_KWARGS = dict(global_batch_size=8, local_global_batch_size=8)

# Upstream's debugmodel: 6 layers, the first dense.
_NUM_MOE_LAYERS = 5

_CONFIG_CLASSES = [
    dict(testcase_name="tpu", registry=tpu_deepseek_v3.model_registry),
    dict(testcase_name="graph_trainer", registry=tpu_graph.model_registry),
]


def _job_config(ep_degree: int = 1, **tpu_config_kwargs):
  """The fields of a job config that `update_from_config` reads."""
  return SimpleNamespace(
      parallelism=ParallelismConfig(expert_parallel_degree=ep_degree),
      tpu_config=TPUConfig(**tpu_config_kwargs),
      training=TrainingConfig(max_context_length=128),
  )


def _dispatchers(model_config):
  return [
      d
      for _, d, _, _ in model_config.traverse(AllToAllTokenDispatcher.Config)
  ]


def _routed_experts(model_config):
  return [e for _, e, _, _ in model_config.traverse(RoutedExperts.Config)]


def _normalized_repr(config) -> str:
  """``repr(config)`` without object addresses, which differ between copies."""
  return re.sub(r" at 0x[0-9a-f]+", "", repr(config))


class DeepSeekV3ExpertParallelWiringTest(parameterized.TestCase):
  """The TPU DeepSeek-V3 model configs apply TPU EP from `update_from_config`."""

  def test_registries_and_recipes_return_the_ep_configs(self):
    self.assertIsInstance(
        tpu_deepseek_v3.model_registry("671B"), TpuDeepSeekV3Config
    )
    graph_cfg = tpu_graph.model_registry("671B")
    self.assertIsInstance(
        graph_cfg, tpu_graph.TpuGraphTrainerDeepSeekV3Model.Config
    )

    for recipe in (
        config_registry.deepseek_v3_debugmodel,
        config_registry.deepseek_v3_debugmodel_tokamax,
    ):
      self.assertIsInstance(recipe().model, TpuDeepSeekV3Config)
    for recipe in (
        config_registry.graph_trainer_deepseek_v3_debugmodel,
        config_registry.graph_trainer_deepseek_v3_debugmodel_tokamax,
        config_registry.deepseek_v3_671b_proxy,
        config_registry.deepseek_v3_671b_proxy_4x4x4,
    ):
      cfg = recipe()
      self.assertIsInstance(
          cfg.model, tpu_graph.TpuGraphTrainerDeepSeekV3Model.Config
      )
    self.assertIs(TpuDeepSeekV3Config._owner, DeepSeekV3Model)
    self.assertIs(
        tpu_graph.TpuGraphTrainerDeepSeekV3Model.Config._owner,
        tpu_graph.TpuGraphTrainerDeepSeekV3Model,
    )

  @parameterized.named_parameters(_CONFIG_CLASSES)
  def test_ep1_leaves_the_config_as_upstream_does(self, registry):
    model_config = registry("debugmodel")
    job_config = _job_config(ep_degree=1, ep_transport="auto")
    reference = copy.deepcopy(model_config)
    reference.set_sharding_(job_config.parallelism)

    model_config.update_from_config(config=job_config, **_BATCH_KWARGS)

    # Not assertEqual: its diff of these long reprs takes minutes.
    self.assertTrue(
        _normalized_repr(model_config.layers)
        == _normalized_repr(reference.layers)
    )
    for dispatcher in _dispatchers(model_config):
      self.assertIs(type(dispatcher), AllToAllTokenDispatcher.Config)
    for experts in _routed_experts(model_config):
      self.assertIs(type(experts), RoutedExperts.Config)

  @parameterized.named_parameters(_CONFIG_CLASSES)
  def test_ep2_swaps_in_the_tpu_ep_classes(self, registry):
    model_config = registry("debugmodel")

    model_config.update_from_config(
        config=_job_config(ep_degree=2), **_BATCH_KWARGS
    )

    dispatchers = _dispatchers(model_config)
    routed = _routed_experts(model_config)
    self.assertLen(dispatchers, _NUM_MOE_LAYERS)
    self.assertLen(routed, _NUM_MOE_LAYERS)
    for dispatcher in dispatchers:
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
    for experts in routed:
      self.assertIs(type(experts), TpuRoutedExperts.Config)

  def test_ep_covers_the_mtp_layers(self):
    model_config = TpuDeepSeekV3Config.from_dsv3(
        upstream_deepseek_v3.build_model_config("debugmodel", num_mtp_layers=1)
    )

    model_config.update_from_config(
        config=_job_config(ep_degree=2), **_BATCH_KWARGS
    )

    dispatchers = _dispatchers(model_config)
    self.assertLen(dispatchers, _NUM_MOE_LAYERS + 1)
    for dispatcher in dispatchers:
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)

  def test_ep_flags_apply_to_the_graph_recipe_from_the_command_line(self):
    """`--parallelism.expert_parallel_degree` alone turns on TPU EP."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.deepseek_v3",
        "--config=graph_trainer_deepseek_v3_debugmodel_tokamax",
        "--parallelism.expert_parallel_degree=2",
        "--tpu_config.ep_transport=ragged_all_to_all",
        "--tpu_config.ep_token_chunks=4",
    ])
    model_config = config.model

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    for dispatcher in _dispatchers(model_config):
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "ragged_all_to_all")
    for experts in _routed_experts(model_config):
      self.assertEqual(experts.num_token_chunks, 4)

  @parameterized.named_parameters(
      dict(
          testcase_name="v6e_proxy",
          recipe="deepseek_v3_671b_proxy",
          num_token_chunks=4,
          num_moe_layers=3,
          num_experts=32,
      ),
      dict(
          testcase_name="4x4x4_proxy",
          recipe="deepseek_v3_671b_proxy_4x4x4",
          num_token_chunks=8,
          num_moe_layers=7,
          num_experts=256,
      ),
  )
  def test_ep_flags_apply_to_the_671b_proxy_recipes(
      self, recipe, num_token_chunks, num_moe_layers, num_experts
  ):
    """The FSDP proxy recipes run EP from flags; no separate EP recipe."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.deepseek_v3",
        f"--config={recipe}",
        "--parallelism.expert_parallel_degree=8",
        f"--tpu_config.ep_token_chunks={num_token_chunks}",
        "--compile.no-compile_grad_norm",
    ])
    model_config = config.model
    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    self.assertEqual(config.parallelism.expert_parallel_degree, 8)
    dispatchers = _dispatchers(model_config)
    routed = _routed_experts(model_config)
    self.assertLen(dispatchers, num_moe_layers)
    self.assertLen(routed, num_moe_layers)
    for dispatcher in dispatchers:
      self.assertIs(type(dispatcher), TpuAllToAllTokenDispatcher.Config)
      self.assertEqual(dispatcher.ep_transport, "auto")
      self.assertEqual(dispatcher.num_experts, num_experts)
    for experts in routed:
      self.assertIs(type(experts), TpuRoutedExperts.Config)
      self.assertEqual(experts.num_token_chunks, num_token_chunks)
      self.assertTrue(experts.inner_experts.use_pallas_grouped_mm)

    config.__post_init__()
    apply_tpu_graph_trainer_model_transforms(config)

  @parameterized.parameters(
      ("True", TpuDeepSeekV3Router.Config),
      ("False", DeepSeekV3Router.Config),
  )
  def test_router_vpu_gather_flag_keeps_the_deepseek_v3_router(
      self, flag, router_config_cls
  ):
    """True swaps in the TPU DeepSeek-V3 router, False keeps upstream's; group
    routing stays."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.deepseek_v3",
        "--config=deepseek_v3_671b_proxy_4x4x4",
        "--parallelism.expert_parallel_degree=8",
        f"--tpu_config.ep_router_vpu_gather={flag}",
        "--compile.no-compile_grad_norm",
    ])
    model_config = config.model
    upstream_routers = [
        copy.deepcopy(r)
        for _, r, _, _ in model_config.traverse(DeepSeekV3Router.Config)
    ]

    model_config.update_from_config(config=config, **_BATCH_KWARGS)

    routers = [
        r for _, r, _, _ in model_config.traverse(TokenChoiceTopKRouter.Config)
    ]
    # The proxy has `num_moe_layers=7` (config_registry.py:441).
    self.assertLen(routers, 7)
    self.assertLen(upstream_routers, 7)
    for router, upstream in zip(routers, upstream_routers):
      self.assertIs(type(router), router_config_cls)
      self.assertIsNotNone(upstream.num_expert_groups)
      self.assertEqual(router.num_expert_groups, upstream.num_expert_groups)
      self.assertEqual(router.num_limited_groups, upstream.num_limited_groups)
    if router_config_cls is TpuDeepSeekV3Router.Config:
      built = routers[0].build()
      self.assertTrue(built.vpu_gather_fwd and built.vpu_gather_bwd)

  def test_router_vpu_gather_flag_survives_the_scan_recipe_overrides(self):
    """The scan recipe's discarded-counter override, applied after
    `update_from_config` as in the trainer, keeps the TPU router's fields."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.deepseek_v3",
        "--config=deepseek_v3_671b_proxy_scan_4x4x4",
        "--parallelism.expert_parallel_degree=8",
        "--tpu_config.ep_router_vpu_gather=True",
        "--tpu_config.ep_router_iterative_topk=True",
        "--compile.no-compile_grad_norm",
    ])
    config.model.update_from_config(config=config, **_BATCH_KWARGS)
    apply_overrides(config.override, config)

    routers = [
        r
        for _, r, _, _ in config.model.traverse(
            TokenChoiceTopKRouter.Config
        )
    ]
    # The scan proxy wraps the `num_moe_layers=7` proxy (config_registry.py:441).
    self.assertLen(routers, 7)
    for router in routers:
      self.assertIs(
          type(router), TpuDiscardedTokenCounterTpuDeepSeekV3Router.Config
      )
      self.assertTrue(router.vpu_gather_fwd)
      self.assertTrue(router.iterative_topk)
      self.assertIsNotNone(router.num_expert_groups)

  def test_router_approx_topk_and_presort_cli_flags(self):
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.deepseek_v3",
        "--config=deepseek_v3_671b_proxy_scan_4x4x4",
        "--parallelism.expert_parallel_degree=8",
        "--tpu_config.ep_router_approx_topk=True",
        "--tpu_config.ep_router_approx_topk_recall=0.90",
        "--tpu_config.ep_scale_before_down_proj=True",
        "--tpu_config.ep_roe_fuse_routing_into_token_ag=True",
        "--tpu_config.ep_roe_presort_routing=True",
        "--compile.no-compile_grad_norm",
    ])
    config.model.update_from_config(config=config, **_BATCH_KWARGS)
    apply_overrides(config.override, config)

    routers = [
        r
        for _, r, _, _ in config.model.traverse(
            TokenChoiceTopKRouter.Config
        )
    ]
    self.assertLen(routers, 7)
    for router in routers:
      self.assertIs(
          type(router), TpuDiscardedTokenCounterTpuDeepSeekV3Router.Config
      )
      self.assertTrue(router.approx_topk)
      self.assertAlmostEqual(router.approx_topk_recall, 0.90)
    dispatchers = [
        d
        for _, d, _, _ in config.model.traverse(
            TpuAllToAllTokenDispatcher.Config
        )
    ]
    self.assertLen(dispatchers, 7)
    for disp in dispatchers:
      self.assertTrue(disp.roe_fuse_routing_into_token_ag)
      self.assertTrue(disp.roe_presort_routing)


class _Chunked(nn.Module):

  def __init__(self, num_token_chunks: int):
    super().__init__()
    self.num_token_chunks = num_token_chunks


class GraphTrainerParallelizeTest(parameterized.TestCase):
  """`parallelize_deepseekv3` tags `unshard_weights` whenever EP is enabled."""

  @parameterized.named_parameters(
      dict(testcase_name="ep_chunked", ep=True, chunks=4, annotates=True),
      dict(testcase_name="ep_unchunked", ep=True, chunks=1, annotates=True),
      dict(testcase_name="no_ep", ep=False, chunks=4, annotates=False),
  )
  def test_annotates_unshard_when_ep_enabled(self, ep, chunks, annotates):
    model = nn.Sequential(_Chunked(chunks))
    parallelism_context = SimpleNamespace(
        ep_enabled=ep, tp_enabled=False, pp_enabled=False
    )
    with (
        mock.patch.object(
            tpu_graph, "configure_deepseek_v3_simple_fsdp_shard_dims"
        ),
        mock.patch.object(
            tpu_graph.GraphTrainerDeepSeekV3Model,
            "parallelize",
            return_value=model,
        ) as upstream,
        mock.patch.object(tpu_graph, "install_tpu_replicate_computation"),
        mock.patch(
            "torchtitan.experiments.tpu.graph_trainer.qwen3_5."
            "annotate_expert_unshard_fqns"
        ) as annotate,
    ):
      tpu_graph.parallelize_deepseekv3(
          model, parallelism_context=parallelism_context, training="training"
      )
    upstream.assert_called_once_with(
        model, parallelism_context=parallelism_context, training="training"
    )
    self.assertEqual(annotate.called, annotates)


if __name__ == "__main__":
  absltest.main()
