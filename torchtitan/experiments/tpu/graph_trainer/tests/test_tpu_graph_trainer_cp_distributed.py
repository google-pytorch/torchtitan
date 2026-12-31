"""Distributed scan vs. layer-loop tests with context parallelism."""

import json
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.multiprocessing as mp
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.experiments.tpu.distributed.cp_attention import (
    tpu_cp_inner_attention,
    tpu_cp_load_balancer,
)
from torchtitan.experiments.tpu.graph_trainer.layer_stack import STACK_ATTR
from torchtitan.experiments.tpu.graph_trainer.tests.test_tpu_graph_trainer_distributed import (
    _RecordLosses,
    _train_args,
)
from torchtitan.experiments.tpu.qwen3_5.cp_gated_delta import GatedDeltaNetContextParallelTransform
from torchtitan.experiments.tpu.testing import base_distributed_device_test


class _WithContextParallelism:
  """Turns on CP in each worker, as ``_qwen35_cp`` does in a recipe, then trains.

  Not a flag: with CP on, the config must already have CP attention when it is
  parsed (``validate_context_parallel``). Module-level to pickle, as
  ``_RecordLosses``.
  """

  def __init__(self, start_trainer, *, strategy: str, cp_degree: int):
    self.start_trainer = start_trainer
    self.strategy = strategy
    self.cp_degree = cp_degree
    self.__name__ = "_WithContextParallelism"
    self.__qualname__ = "_WithContextParallelism"

  def __call__(self, config):
    load_balancer = tpu_cp_load_balancer(self.strategy)
    config.parallelism.context_parallel_degree = self.cp_degree
    config.parallelism.context_parallel_load_balancer = load_balancer
    assert config.model is not None
    inner_attention = config.model.first_full_attention_backend
    cp_inner_attention = tpu_cp_inner_attention(
        inner_attention._owner, self.strategy
    )
    from torchtitan.experiments.tpu.qwen3_5.cp_gated_delta import CPTpuInnerGatedDeltaNet  # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.qwen3_5.gated_delta import TpuInnerGatedDeltaNet  # pylint: disable=g-import-not-at-top

    inner_attention_map = {inner_attention._owner: cp_inner_attention}
    if any(True for _ in config.model.traverse(TpuInnerGatedDeltaNet.Config)):
      inner_attention_map[TpuInnerGatedDeltaNet] = CPTpuInnerGatedDeltaNet
    self.start_trainer(
        apply_transforms(
            config,
            [
                ContextParallelTransform(
                    inner_attention_map=inner_attention_map
                ),
                GatedDeltaNetContextParallelTransform(
                    load_balancer=load_balancer
                ),
            ],
        )
    )


class _RecordWeights:
  """Trains, saving the full weights and how each stack is sharded at ``steps``.

  Step 0 is the initial weights. A stacked model's ``state_dict()`` names its
  weights per layer (``layer_stack.py``), so the arms compare key by key.
  ``initial_weights``, a step-0 file, is loaded before step 1. Module-level to
  pickle, as ``_RecordLosses``.
  """

  def __init__(
      self, start_trainer, output_prefix: str, *, steps, initial_weights=None
  ):
    self.start_trainer = start_trainer
    self.output_prefix = output_prefix
    self.steps = tuple(steps)
    self.initial_weights = initial_weights
    self.__name__ = "_RecordWeights"
    self.__qualname__ = "_RecordWeights"

  def __call__(self, config):
    from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import TpuGraphTrainer  # pylint: disable=g-import-not-at-top

    original = TpuGraphTrainer.train_step

    def train_step(trainer, data_iterator):
      engine = trainer.engine
      # ``num_completed_steps`` increments inside ``train_step``, so it is 0
      # before step 1 and equals the completed step index afterward.
      if engine.num_completed_steps == 0 and self.initial_weights:
        self._load(engine.model_parts[0], self.initial_weights)
      if engine.num_completed_steps == 0 and 0 in self.steps:
        self._save(engine.model_parts[0], 0)
      original(trainer, data_iterator)
      if engine.num_completed_steps in self.steps:
        self._save(engine.model_parts[0], engine.num_completed_steps)

    with mock.patch.object(TpuGraphTrainer, "train_step", train_step):
      self.start_trainer(config)

  def _load(self, model, path: str):
    weights = torch.load(path)["weights"]
    model.load_state_dict({
        name: distribute_tensor(
            weights[name].to(t.device), t.device_mesh, t.placements
        )
        if isinstance(t, DTensor)
        else weights[name]
        for name, t in model.state_dict().items()
    })

  def _save(self, model, step: int):
    weights = {
        name: (t.full_tensor() if isinstance(t, DTensor) else t).detach().cpu()
        for name, t in model.state_dict().items()
    }
    # The dense stacks, one holder per scan segment (`layer_stacks`, or
    # `layer_stacks_<i>`); routed-expert stacks sit on the expert meshes.
    stacks = {
        name: dict(
            mesh_dim_names=list(param.device_mesh.mesh_dim_names),
            mesh_shape=list(param.device_mesh.shape),
            shard_dims=[
                p.dim if isinstance(p, Shard) else None
                for p in param.placements
            ],
            local_shape=list(param.to_local().shape),
            shape=list(param.shape),
        )
        for name, param in model.named_parameters()
        if name.split(".")[0].startswith(STACK_ATTR)
    }
    if int(os.environ.get("RANK", "0")) == 0:
      torch.save(
          {"weights": weights, "stacks": stacks},
          f"{self.output_prefix}{step}.pt",
      )


# Scan vs layer loop, steps after the first, for models with routed experts:
# the MoE reorders its accumulation, and a near-tie in top-k can route a token
# differently. Measured up to 6.6e-5 over 10 steps (Qwen3 MoE, CP 4); the same
# bound as `test_scan_matches_the_layer_loop_with_expert_parallelism`.
_MOE_LOSS_RTOL = 1e-4


class TpuGraphTrainerContextParallelTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):

  # Each model in both CP styles: Ulysses all-to-alls q/k/v to head shards,
  # KV all-gather keeps q sequence-sharded and gathers k/v. Context 256 (four
  # sequences per rank) where the model allows it; the Qwen3 MoE test model's
  # RoPE stops at 128 (`TESTMODEL_MAX_CONTEXT_LENGTH`), the `_train_args`
  # default.
  @parameterized.named_parameters(
      [
          dict(
              testcase_name=f"llama3_{strategy}",
              module="torchtitan.experiments.tpu.llama3",
              config="graph_trainer_llama3_debugmodel",
              strategy=strategy,
              args=[
                  "--model.max_context_length=256",
                  "--training.num_tokens_per_microbatch_per_dp_rank=1024",
              ],
          )
          for strategy in ("ulysses", "all_gather")
      ]
      + [
          dict(
              testcase_name=f"qwen3_moe_{strategy}",
              module="torchtitan.experiments.tpu.qwen3",
              config="graph_trainer_qwen3_moe_testmodel",
              strategy=strategy,
              loss_rtol=_MOE_LOSS_RTOL,
          )
          for strategy in ("ulysses", "all_gather")
      ]
      + [
          # dp_shard 2 x cp 4: a CP group wider than the dp_shard group.
          # Loss bound 2e-4 (same as qwen3_5_moe_ep2): with packed-document
          # masking active on the short-sequence CP reference fallback, step-10
          # MoE accumulation/top-k drift reaches 1.04e-4 (step 1 matches within
          # 5e-6 and steps 2-9 stay within 6.4e-5).
          dict(
              testcase_name="qwen3_moe_cp4_all_gather",
              module="torchtitan.experiments.tpu.qwen3",
              config="graph_trainer_qwen3_moe_testmodel",
              strategy="all_gather",
              cp_degree=4,
              loss_rtol=2e-4,
          ),
      ]
      + [
          # Hybrid layers as period stacks (3 GatedDeltaNet + 1 attention),
          # both getting the whole sequence's document boundaries under CP.
          # Splash, as `test_train_distributed`'s Qwen3.5 CP cases on TPU.
          # The scan starts from the loop's weights: on an fsdp axis of 8 the
          # GatedDeltaNet's 4-row weights (`in_proj_a`, `in_proj_b`) shard on
          # different dims stacked and per layer, and initialize to different
          # values. HSDP, which avoided that, is refused under scan with CP.
          dict(
              testcase_name=f"qwen3_5_{strategy}",
              module="torchtitan.experiments.tpu.qwen3_5",
              config="graph_trainer_qwen35_debugmodel",
              strategy=strategy,
              start_scan_from_loop=True,
              args=[
                  "--splash_attention_kernel.use_splash_attention_kernel",
                  "--model.max_context_length=256",
                  "--training.num_tokens_per_microbatch_per_dp_rank=1024",
              ],
          )
          for strategy in ("ulysses", "all_gather")
      ]
      + [
          # MLA through stock Tokamax Splash, and two scans (dense, then
          # MoE) instead of one.
          dict(
              testcase_name=f"deepseek_v3_{strategy}",
              module="torchtitan.experiments.tpu.deepseek_v3",
              config="graph_trainer_deepseek_v3_debugmodel_tokamax_no_aux_loss",
              scan_config="graph_trainer_deepseek_v3_debugmodel_tokamax_scan",
              strategy=strategy,
              loss_rtol=_MOE_LOSS_RTOL,
              args=[
                  "--model.max_context_length=256",
                  "--training.num_tokens_per_microbatch_per_dp_rank=1024",
              ],
          )
          for strategy in ("ulysses", "all_gather")
      ]
      + [
          # EP 2 x CP 2: the scan body runs under the EP sparse mesh, which
          # has no cp axis, so the CP attention and GatedDeltaNet take their
          # group from the CP mesh they saved (`module_cp_group`).
          dict(
              testcase_name=f"deepseek_v3_ep2_{strategy}",
              module="torchtitan.experiments.tpu.deepseek_v3",
              config="graph_trainer_deepseek_v3_debugmodel_tokamax_no_aux_loss",
              scan_config="graph_trainer_deepseek_v3_debugmodel_tokamax_scan",
              strategy=strategy,
              loss_rtol=_MOE_LOSS_RTOL,
              args=[
                  "--model.max_context_length=256",
                  "--training.num_tokens_per_microbatch_per_dp_rank=1024",
                  "--parallelism.expert_parallel_degree=2",
              ],
          )
          for strategy in ("ulysses", "all_gather")
      ]
      + [
          # The scan starts from the loop's weights: the stacked init of the
          # 1-row `shared_experts.gate` differs from the per-layer one (a
          # separate bug), and HSDP, which avoided that, refuses EP.
          # Loss bound 2e-4: all_gather spiked to 1.09e-4 at step 5 and was
          # back to 7e-6 at step 6, likely a top-k near tie flipping.
          dict(
              testcase_name=f"qwen3_5_moe_ep2_{strategy}",
              module="torchtitan.experiments.tpu.qwen3_5",
              config="graph_trainer_qwen35_moe_debugmodel_two_periods",
              strategy=strategy,
              loss_rtol=2e-4,
              start_scan_from_loop=True,
              args=[
                  "--splash_attention_kernel.use_splash_attention_kernel",
                  "--model.max_context_length=256",
                  "--training.num_tokens_per_microbatch_per_dp_rank=1024",
                  "--parallelism.expert_parallel_degree=2",
              ],
          )
          for strategy in ("ulysses", "all_gather")
      ]
  )
  def test_scan_matches_the_layer_loop_with_context_parallelism(
      self,
      module,
      config,
      strategy,
      cp_degree=2,
      data_parallel_replicate_degree=None,
      scan_config=None,
      loss_rtol=5e-5,
      args=(),
      start_scan_from_loop=False,
  ):
    """Scan with CP trains as the layer loop does with the same CP.

    SimpleFSDP shards the weights over dp_shard x cp, so this covers the
    in-body gather on that folded axis, and the CP attention's collectives and
    traced cp-rank inside the scan body. Checked three ways: the stacks are
    sharded on the folded axis, the weights match after two optimizer steps,
    and the losses match for ten. ``scan_config`` is for models whose scan
    needs more than the flag.
    """
    tempdir = self.create_tempdir().full_path
    losses, weights = {}, {}
    for arm, arm_config, extra in (
        ("loop", config, []),
        ("scan", scan_config or config, ["--compile.use_scan_layers"]),
    ):
      losses_path = os.path.join(tempdir, f"{arm}.json")
      weights_prefix = os.path.join(tempdir, f"{arm}_step")
      self._test_train_distributed(
          config_args=_train_args(module, arm_config)
          + ["--parallelism.use_simple_fsdp", "--training.steps=10"]
          + list(args)
          + extra,
          # Unset, so FSDP gets the num_devices / cp the CP group leaves.
          data_parallel_shard_degree=None,
          tensor_parallel_degree=1,
          data_parallel_replicate_degree=data_parallel_replicate_degree,
          start_trainer=_WithContextParallelism(  # pyrefly: ignore[bad-argument-type]
              _RecordWeights(
                  _RecordLosses(losses_path),
                  weights_prefix,
                  steps=(0, 2),
                  initial_weights=os.path.join(tempdir, "loop_step0.pt")
                  if arm == "scan" and start_scan_from_loop
                  else None,
              ),
              strategy=strategy,
              cp_degree=cp_degree,
          ),
          enable_compile=True,
      )
      with open(losses_path) as f:
        losses[arm] = json.load(f)
      weights[arm] = {
          step: torch.load(f"{weights_prefix}{step}.pt") for step in (0, 2)
      }

    # Every stack is on the folded fsdp axis (num_devices over dp_replicate,
    # so cp ranks included), sharded off the layer axis, in even shards.
    fsdp_degree = self.num_devices // (data_parallel_replicate_degree or 1)
    stacks = weights["scan"][2]["stacks"]
    self.assertNotEmpty(stacks)
    self.assertEmpty(weights["loop"][2]["stacks"])
    for name, stack in stacks.items():
      with self.subTest(stack=name):
        expected_fsdp_axis = "dp_shard_cp" if cp_degree > 1 else "dp_shard"
        self.assertEqual(stack["mesh_dim_names"][-1], expected_fsdp_axis)
        self.assertEqual(stack["mesh_shape"][-1], fsdp_degree)
        dim = stack["shard_dims"][-1]
        if dim is not None:
          self.assertNotEqual(dim, 0)
          self.assertEqual(
              stack["local_shape"][dim] * fsdp_degree, stack["shape"][dim]
          )
    # A norm weight narrower than the mesh may stay replicated; the matmul
    # weights may not.
    self.assertTrue(
        any(stack["shard_dims"][-1] is not None for stack in stacks.values())
    )

    # Same initial weights, so every gap below comes from training. Then the
    # update: AdamW's first steps move each weight by about lr whatever its
    # gradient's size, so one weight with a near-zero gradient may step either
    # way on rounding, but a whole tensor's two-step update may not. Measured:
    # within 6% (a MoE router gate, whose top-k can flip on a near tie); a
    # weight that missed its update, or got another layer's, is off by 100%.
    (loop_0, scan_0), (loop_2, scan_2) = (
        (weights["loop"][step]["weights"], weights["scan"][step]["weights"])
        for step in (0, 2)
    )
    self.assertEqual(scan_2.keys(), loop_2.keys())
    for name, loop_update in ((k, loop_2[k] - loop_0[k]) for k in loop_2):
      with self.subTest(weight=name):
        torch.testing.assert_close(scan_0[name], loop_0[name], rtol=0, atol=0)
        scan_update = scan_2[name] - scan_0[name]
        # Floored so a buffer neither arm changes reads as no gap, not NaN.
        gap = torch.linalg.vector_norm(
            scan_update - loop_update
        ) / torch.linalg.vector_norm(loop_update).clamp_min(1e-12)
        self.assertLess(gap.item(), 0.2)

    self.assertLen(losses["loop"], 10)
    self.assertLen(losses["scan"], 10)
    (_, scan_1), (_, loop_1) = losses["scan"][0], losses["loop"][0]
    self.assertAlmostEqual(scan_1, loop_1, delta=abs(loop_1) * 5e-6)
    # The accumulation order drifts the last bits once the optimizer has
    # stepped (dense: within 5e-6 over 10 steps here); a wrong shard or a
    # severed carry moves the loss by percent.
    for (step, scan), (_, loop) in zip(losses["scan"], losses["loop"]):
      self.assertAlmostEqual(
          scan, loop, delta=abs(loop) * loss_rtol, msg=f"step {step}"
      )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
