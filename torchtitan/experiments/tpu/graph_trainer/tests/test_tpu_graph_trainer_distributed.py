"""Tests for the minimal distributed training setup under TpuGraphTrainer."""

import copy
import json
import math
import os
from unittest import mock

from absl import logging
from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torchtitan.observability import metrics
from torchtitan.config.transform import apply_transforms, ContextParallelTransform
from torchtitan.experiments.graph_trainer import make_fx_tracer
from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.distributed.cp_attention import (
    tpu_cp_inner_attention,
    tpu_cp_load_balancer,
)
from torchtitan.experiments.tpu.graph_trainer import tpu_graph_trainer
from torchtitan.experiments.tpu.graph_trainer.layer_stack import STACK_ATTR
from torchtitan.experiments.tpu.graph_trainer.tests.test_tpu_graph_trainer_unit_tpu import (
    DummyModule,
    _loss_from_pred,
)
from torchtitan.experiments.tpu.qwen3_5.cp_gated_delta import GatedDeltaNetContextParallelTransform
from torchtitan.experiments.tpu.testing import base_distributed_device_test
import torchtitan.experiments.tpu.train


_MODELS = [
    dict(
        testcase_name="qwen3",
        module="torchtitan.experiments.tpu.qwen3",
        config="graph_trainer_qwen3_debugmodel",
    ),
    dict(
        testcase_name="llama3",
        module="torchtitan.experiments.tpu.llama3",
        config="graph_trainer_llama3_debugmodel",
    ),
]


def _train_args(
    module: str,
    config: str,
    optimizer_implementation: str = "foreach",
    dataset_path: str = "tests/assets/c4_test",
    dataset: str = "c4_test",
    *,
    use_splash_attention_kernel: bool = True,
) -> list[str]:
  """The flags every case here shares, so the arms differ only in what they test.

  ``use_splash_attention_kernel=False`` keeps the model on its plain SDPA
  inner attention (models whose Splash parity is not yet established).
  """
  # Upstream replaced seq_len/local_batch_size with a token budget:
  # num_tokens_per_microbatch_per_dp_rank = local_batch_size * seq_len = 4 * 128.
  args = [
      f"--module={module}",
      f"--config={config}",
      f"--optimizer.implementation={optimizer_implementation}",
      f"--dataloader.dataset_path={dataset_path}",
      f"--dataloader.dataset={dataset}",
      "--hf_assets_path=tests/assets/tokenizer",
      "--training.max_context_length=128",
      "--training.steps=3",
      "--training.mixed_precision_param=float32",
      "--training.mixed_precision_reduce=float32",
      "--training.num_tokens_per_microbatch_per_dp_rank=512",
  ]
  if use_splash_attention_kernel:
    args.append("--splash_attention_kernel.use_splash_attention_kernel")
  return args


class _RecordLosses:
  """Runs the trainer, saving rank 0's reported loss for every step.

  Wraps ``MetricsProcessor.log`` because every step's reduced loss passes
  through it, so the record is what the run reported rather than something
  recomputed beside it. Spawned workers get this by pickle, so it has to be a
  module-level class with the name attributes ``torchrun`` looks for.
  """

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordLosses"
    self.__qualname__ = "_RecordLosses"

  def __call__(self, config):
    history = []
    original = metrics.MetricsProcessor.log

    def log(processor, step, global_avg_loss, global_max_loss, *args, **kwargs):
      history.append([step, global_avg_loss])
      return original(
          processor, step, global_avg_loss, global_max_loss, *args, **kwargs
      )

    with mock.patch.object(metrics.MetricsProcessor, "log", log):
      torchtitan.experiments.tpu.train.start_trainer(config)

    if int(os.environ.get("RANK", "0")) == 0:
      with open(self.output_path, "w") as f:
        json.dump(history, f)


class _RecordEpStats:
  """Runs the trainer, saving rank 0's losses and logged EP stats.

  Wraps ``TpuGraphTrainingEngine._maybe_log_ep_drop_stats`` and
  ``_maybe_log_ep_load_stats``, which return what they logged (the batch-mesh
  sum of the drop counts, and the max-reduced ``[routed, balanced]`` rows), so
  the record is what the run reported. A module-level class for the same
  pickling reason as ``_RecordLosses``.
  """

  def __init__(self, output_path: str):
    self.output_path = output_path
    self.__name__ = "_RecordEpStats"
    self.__qualname__ = "_RecordEpStats"

  def __call__(self, config):
    from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import TpuGraphTrainingEngine  # pylint: disable=g-import-not-at-top

    losses = []
    drop_stats = []
    load_stats = []
    original_log = metrics.MetricsProcessor.log
    original_drop_stats = TpuGraphTrainingEngine._maybe_log_ep_drop_stats
    original_load_stats = TpuGraphTrainingEngine._maybe_log_ep_load_stats

    def log(processor, step, global_avg_loss, global_max_loss, *args, **kwargs):
      losses.append([step, global_avg_loss])
      return original_log(
          processor, step, global_avg_loss, global_max_loss, *args, **kwargs
      )

    def log_drop_stats(engine):
      stats = original_drop_stats(engine)
      if stats is not None:
        drop_stats.append([engine.num_completed_steps, stats.tolist()])
      return stats

    def log_load_stats(engine):
      stats = original_load_stats(engine)
      if stats is not None:
        load_stats.append([engine.num_completed_steps, stats.tolist()])
      return stats

    with mock.patch.object(metrics.MetricsProcessor, "log", log):
      with mock.patch.object(
          TpuGraphTrainingEngine, "_maybe_log_ep_drop_stats", log_drop_stats
      ):
        with mock.patch.object(
            TpuGraphTrainingEngine, "_maybe_log_ep_load_stats", log_load_stats
        ):
          torchtitan.experiments.tpu.train.start_trainer(config)

    if int(os.environ.get("RANK", "0")) == 0:
      with open(self.output_path, "w") as f:
        json.dump(
            {
                "losses": losses,
                "ep_drop_stats": drop_stats,
                "ep_load_stats": load_stats,
            },
            f,
        )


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
    self.start_trainer(
        apply_transforms(
            config,
            [
                ContextParallelTransform(inner_attention=cp_inner_attention),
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


# EP=2 flags shared by the Qwen3.5 MoE GraphTrainer EP tests.
_QWEN35_MOE_EP2 = [
    "--parallelism.expert_parallel_degree=2",
    "--compile.no-compile_grad_norm",
    "--compile.graph_split.backward_partition_mode=by_layer",
]


def in_graph_grad_norm_is_global(device, rank, world_size):
  """The in-graph step returns the global grad norm, not a rank's own.

  SimpleFSDP shards every param over the ranks (DummyModule's dims divide by
  8), and each rank runs its own slice of the batch. The returned norm must
  be the norm of the full-batch, full-size gradient, which a single eager
  model computes; a rank's own shard's norm would come out about
  1/sqrt(world_size) as large.
  """
  if world_size == 1:
    logging.warning("skipped: needs 2 ranks")
    return
  torch.set_float32_matmul_precision("highest")
  torch.manual_seed(0)
  reference = DummyModule().to(device)
  model = copy.deepcopy(reference)
  mesh = init_device_mesh(
      device.type, (world_size,), mesh_dim_names=("dp_shard",)
  )
  data_parallel(model, mesh, "fully_shard")

  param_fqns = [name for name, _ in model.named_parameters()]
  for name in param_fqns:
    parent_path, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_path)
    for kind in ("exp_avg", "exp_avg_sq"):
      parent.register_buffer(
          f"_optstate_{leaf}_{kind}", torch.zeros_like(parent._parameters[leaf])
      )
  model.register_buffer("_optstate_step", torch.zeros((), device=device))
  model.register_buffer("_optstate_lr", torch.tensor(1e-3, device=device))
  step = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
      model,
      loss_fn=_loss_from_pred,
      param_fqns=param_fqns,
      beta1=0.9,
      beta2=0.95,
      eps=1e-8,
      weight_decay=0.1,
      max_norm=1.0,
  )

  # The same global batch on every rank; each rank takes its own rows.
  inputs = torch.randint(0, 128, (2 * world_size, 16), device=device)
  labels = torch.randint(0, 128, (2 * world_size, 16), device=device)
  tokens = torch.tensor(float(labels.numel()), device=device)
  local_inputs = inputs.chunk(world_size)[rank]
  local_labels = labels.chunk(world_size)[rank]
  traced = make_fx_tracer.minimal_fx_tracer(step, module=model)(
      local_inputs, local_labels, tokens, {}
  )
  outputs = make_fx_tracer.run_traced(traced, module=model)(
      local_inputs, local_labels, tokens, {}
  )

  _loss_from_pred(reference(inputs), labels, tokens).backward()
  ref_norm = torch.linalg.vector_norm(
      torch.stack(
          [torch.linalg.vector_norm(p.grad) for p in reference.parameters()]
      )
  )
  assert not isinstance(outputs.grad_norm, DTensor), type(outputs.grad_norm)
  # f32 throughout; the two sides differ only in summation order.
  torch.testing.assert_close(
      outputs.grad_norm, ref_norm, rtol=1e-5, atol=0
  )


def in_graph_grad_norm_multi_mesh(device, rank, world_size):
  """In-graph grad norm clipping works across parameters on distinct meshes.

  Mirrors EP + FSDP where dense params live on a 1-D mesh and routed expert
  params live on a 2-D mesh. Verifies both exact global grad-norm parity with
  an eager reference and that updated params remain on their original meshes.
  """
  if world_size < 2 or world_size % 2 != 0:
    logging.warning("skipped: needs an even world_size >= 2")
    return
  torch.set_float32_matmul_precision("highest")
  torch.manual_seed(0)
  reference = DummyModule().to(device)
  model = copy.deepcopy(reference)
  mesh_2d = init_device_mesh(
      device.type,
      (world_size // 2, 2),
      mesh_dim_names=("dp_replicate", "dp_shard"),
  )
  mesh_1d = init_device_mesh(
      device.type, (world_size,), mesh_dim_names=("dp_shard",)
  )
  data_parallel(model.linear, mesh_2d, "hybrid_shard")
  data_parallel(model, mesh_1d, "fully_shard")

  meshes = {id(p.device_mesh) for p in model.parameters() if isinstance(p, DTensor)}
  assert len(meshes) == 2, f"expected 2 distinct DeviceMeshes, got {len(meshes)}"

  param_fqns = [name for name, _ in model.named_parameters()]
  for name in param_fqns:
    parent_path, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_path)
    for kind in ("exp_avg", "exp_avg_sq"):
      parent.register_buffer(
          f"_optstate_{leaf}_{kind}", torch.zeros_like(parent._parameters[leaf])
      )
  model.register_buffer("_optstate_step", torch.zeros((), device=device))
  model.register_buffer("_optstate_lr", torch.tensor(1e-3, device=device))
  step = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
      model,
      loss_fn=_loss_from_pred,
      param_fqns=param_fqns,
      beta1=0.9,
      beta2=0.95,
      eps=1e-8,
      weight_decay=0.1,
      max_norm=1.0,
  )

  inputs = torch.randint(0, 128, (2 * world_size, 16), device=device)
  labels = torch.randint(0, 128, (2 * world_size, 16), device=device)
  tokens = torch.tensor(float(labels.numel()), device=device)
  local_inputs = inputs.chunk(world_size)[rank]
  local_labels = labels.chunk(world_size)[rank]
  traced = make_fx_tracer.minimal_fx_tracer(step, module=model)(
      local_inputs, local_labels, tokens, {}
  )
  outputs = make_fx_tracer.run_traced(traced, module=model)(
      local_inputs, local_labels, tokens, {}
  )

  _loss_from_pred(reference(inputs), labels, tokens).backward()
  ref_norm = torch.linalg.vector_norm(
      torch.stack(
          [torch.linalg.vector_norm(p.grad) for p in reference.parameters()]
      )
  )
  assert not isinstance(outputs.grad_norm, DTensor), type(outputs.grad_norm)
  torch.testing.assert_close(
      outputs.grad_norm, ref_norm, rtol=1e-5, atol=0
  )
  for updated, (_, orig) in zip(
      outputs.params, model.named_parameters(), strict=True
  ):
    assert isinstance(updated, DTensor) and isinstance(orig, DTensor)
    assert updated.device_mesh == orig.device_mesh


class TpuGraphTrainerDistributedTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):
  """Tests the distributed training setup under TpuGraphTrainer."""

  # The `hsdp` case is not about a model. It leaves
  # `data_parallel_shard_degree` unset so torchtitan fills it from what
  # replicate leaves -- the mesh is 2-D for any even device count, which is the
  # only shape the in-body gather has to tell apart from a 1-D one.
  @parameterized.named_parameters([
      dict(
          testcase_name="qwen3_simple_fsdp",
          module="torchtitan.experiments.tpu.qwen3",
          config="graph_trainer_qwen3_debugmodel",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          args=[
              "--parallelism.use_simple_fsdp",
          ],
      ),
      dict(
          testcase_name="llama3_simple_fsdp",
          module="torchtitan.experiments.tpu.llama3",
          config="graph_trainer_llama3_debugmodel",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          args=[
              "--parallelism.use_simple_fsdp",
          ],
      ),
      dict(
          testcase_name="llama3_simple_fsdp_scan_layers_hsdp",
          module="torchtitan.experiments.tpu.llama3",
          config="graph_trainer_llama3_debugmodel",
          # Unset, so FSDP gets the remaining num_devices / 2.
          data_parallel_shard_degree=None,
          tensor_parallel_degree=1,
          data_parallel_replicate_degree=2,
          args=[
              "--parallelism.use_simple_fsdp",
              "--compile.use_scan_layers",
          ],
      ),
      # The HSDP mesh over the topology-ordered rank permutation, as the
      # recipes run it. Every multi-axis mesh failed spmd_types' orthogonality
      # check under that permutation (b/587033846). TPU only: the flag is a
      # no-op without torch.tpu.topology_aware_mesh.
      dict(
          testcase_name="llama3_simple_fsdp_scan_layers_hsdp_topo_mesh",
          module="torchtitan.experiments.tpu.llama3",
          config="graph_trainer_llama3_debugmodel",
          data_parallel_shard_degree=None,
          tensor_parallel_degree=1,
          data_parallel_replicate_degree=2,
          args=[
              "--parallelism.use_simple_fsdp",
              "--parallelism.enable_tpu_topo_mesh",
              "--compile.use_scan_layers",
          ],
          skip_devices=[
              device_type.AcceleratorDeviceType.CPU,
              device_type.AcceleratorDeviceType.CUDA,
          ],
      ),
      # Muse Glimmer (text-only). Context 256 exceeds the debugmodel's
      # 128-token sliding window, so the SWA layers actually mask; the token
      # budget keeps 4 sequences per rank. No scan case: the SWA/RoPE and
      # global/NoPE layers differ, so they cannot be stacked. No TP case:
      # b/567185409.
      dict(
          testcase_name="muse_glimmer_simple_fsdp",
          module="torchtitan.experiments.tpu.muse_glimmer",
          config="graph_trainer_muse_glimmer_debugmodel",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          args=[
              "--parallelism.use_simple_fsdp",
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ],
      ),
      # Gemma 4 (examples/gemma4). Context 256 exceeds the debugmodel's
      # 128-token sliding window, so the sliding layers actually mask; the
      # token budget keeps 4 sequences per rank. Plain SDPA: Splash/tokamax
      # parity on Gemma 4 is its own PR. No scan case: the sliding (head_dim
      # 32, QKVLinear) and global (head_dim 64, QKVLinearKeqV)
      # layers cannot be stacked. No TP case: the wrapper is SimpleFSDP/HSDP
      # only.
      dict(
          testcase_name="gemma4_simple_fsdp",
          module="torchtitan.experiments.tpu.examples.gemma4",
          config="graph_trainer_gemma4_debugmodel",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          use_splash_attention_kernel=False,
          args=[
              "--parallelism.use_simple_fsdp",
              "--parallelism.fsdp_reshard_after_forward=always",
              "--compile.enable_remat_barriers",
              "--compile.fsdp_barrier_policy=interleave",
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ],
      ),
      dict(
          testcase_name="gemma4_moe_simple_fsdp",
          module="torchtitan.experiments.tpu.examples.gemma4",
          config="graph_trainer_gemma4_moe_debug",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          use_splash_attention_kernel=False,
          args=[
              "--parallelism.use_simple_fsdp",
              "--parallelism.fsdp_reshard_after_forward=always",
              "--compile.enable_remat_barriers",
              "--compile.fsdp_barrier_policy=interleave",
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ],
      ),
      # DeepSeek-V3 on the TPU stack: TPU MoE modules, Tokamax Splash with
      # MLA's q/k 192 / v 128 head dims, and (from the recipe) one graph-split
      # executable per layer with layer-boundary offload.
      dict(
          testcase_name="deepseek_v3_tokamax_graph_split_offload",
          module="torchtitan.experiments.tpu.deepseek_v3",
          config="graph_trainer_deepseek_v3_debugmodel_tokamax",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          args=[
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ],
      ),
      dict(
          testcase_name="gemma4_graph_split_offload",
          module="torchtitan.experiments.tpu.examples.gemma4",
          config="graph_trainer_gemma4_debugmodel",
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          use_splash_attention_kernel=False,
          args=[
              "--parallelism.use_simple_fsdp",
              "--parallelism.fsdp_reshard_after_forward=always",
              "--compile.memory_policy=full_and_offload",
              "--compile.graph_split.enabled",
              "--compile.graph_split.forward_layers_per_executable=1",
              "--compile.graph_split.forward_isolate_prefix",
              "--compile.graph_split.backward_partition_mode=by_layer",
              "--compile.graph_split.backward_layers_per_executable=1",
              "--compile.graph_split.cpu_offload_prefetch_executables=1",
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ],
      ),
  ])
  def test_graph_trainer_distributed(
      self,
      module,
      config,
      data_parallel_shard_degree,
      tensor_parallel_degree,
      data_parallel_replicate_degree=None,
      skip_devices=None,
      optimizer_implementation="foreach",
      enable_compile=True,
      dataset_path="tests/assets/c4_test",
      dataset="c4_test",
      args: list[str] | None = None,
      skip_reason: str | None = None,
      use_splash_attention_kernel: bool = True,
  ):
    if skip_reason:
      self.skipTest(skip_reason)

    combined_args = _train_args(
        module,
        config,
        optimizer_implementation,
        dataset_path,
        dataset,
        use_splash_attention_kernel=use_splash_attention_kernel,
    ) + (args or [])

    self._test_train_distributed(
        config_args=combined_args,
        data_parallel_shard_degree=data_parallel_shard_degree,
        tensor_parallel_degree=tensor_parallel_degree,
        data_parallel_replicate_degree=data_parallel_replicate_degree,
        skip_devices=skip_devices,
        start_trainer=torchtitan.experiments.tpu.train.start_trainer,  # pyrefly: ignore[bad-argument-type]
        enable_compile=enable_compile,
    )

  # Both models, because the flag reaches them through a config rewrite with no
  # model-specific code, and running it end to end on two models is what holds
  # that true. qwen3 is also the MoE arm.
  @parameterized.named_parameters(_MODELS)
  def test_scan_matches_the_layer_loop(self, module, config):
    """The scan must train to the same losses as the layer loop it replaces.

    Every step, not just the first: a scan that drops the gradient on its init
    carry leaves step 1 exact and only diverges once the optimizer has stepped
    on the wrong grads.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra in (("loop", []), ("scan", ["--compile.use_scan_layers"])):
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=_train_args(module, config)
          + ["--parallelism.use_simple_fsdp"]
          + extra,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = json.load(f)

    self.assertNotEmpty(losses["loop"])
    # Bit-identical on llama3. qwen3's MoE reorders its accumulation between the
    # arms, so the last mantissa bits drift once the optimizer has stepped; a
    # severed carry moves the loss by percent, far outside this.
    for (step, scan), (_, loop) in zip(losses["scan"], losses["loop"]):
      self.assertAlmostEqual(scan, loop, delta=abs(loop) * 1e-5, msg=f"step {step}")

  def test_scan_matches_the_layer_loop_with_expert_parallelism(self):
    """Scan with EP=4 (expert FSDP over 2 ranks) trains as the layer loop does.

    Covers the expert stacks on the (edp_shard, ep) meshes, the in-body expert
    gather and the ragged all-to-all inside the scan body.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra in (("loop", []), ("scan", ["--compile.use_scan_layers"])):
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=_train_args(
              "torchtitan.experiments.tpu.qwen3",
              "graph_trainer_qwen3_moe_testmodel",
          )
          + [
              "--parallelism.use_simple_fsdp",
              "--parallelism.expert_parallel_degree=4",
          ]
          + extra,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = json.load(f)

    self.assertNotEmpty(losses["loop"])
    (_, scan_1), (_, loop_1) = losses["scan"][0], losses["loop"][0]
    self.assertAlmostEqual(scan_1, loop_1, delta=abs(loop_1) * 1e-6)
    # After the first optimizer step the scan's full rematerialization and
    # the MoE's accumulation order drift the last bits (measured: within
    # 3e-5 relative over 10 steps); a wrong expert shard or a severed carry
    # moves the loss by percent.
    for (step, scan), (_, loop) in zip(losses["scan"], losses["loop"]):
      self.assertAlmostEqual(scan, loop, delta=abs(loop) * 1e-4, msg=f"step {step}")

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
                  "--training.max_context_length=256",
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
          dict(
              testcase_name="qwen3_moe_cp4_all_gather",
              module="torchtitan.experiments.tpu.qwen3",
              config="graph_trainer_qwen3_moe_testmodel",
              strategy="all_gather",
              cp_degree=4,
              loss_rtol=_MOE_LOSS_RTOL,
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
                  "--training.max_context_length=256",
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
                  "--training.max_context_length=256",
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
                  "--training.max_context_length=256",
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
                  "--training.max_context_length=256",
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
        self.assertEqual(stack["mesh_dim_names"][-1], "fsdp")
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

  def test_gemma4_graph_trainer_matches_the_layer_compile(self):
    """The graph trainer must train Gemma 4 to the losses of the eager lane.

    The PR-1 lane is the regular TPU trainer with per-block
    ``torch.compile(dynamic=False)`` and SimpleFSDP; this PR adds the
    ``aot_fx_trace`` joint graph on the same recipe. Same model config, data,
    seed, fp32 params and reductions, so the two arms differ only in how the
    step is captured. Every step is compared, not just the first: a wrapper
    that mis-shards an uneven parameter (the vocabulary over 8 ranks, say) or
    drops a gradient leaves step 1 exact and only diverges once the optimizer
    has stepped.
    """
    module = "torchtitan.experiments.tpu.examples.gemma4"
    # Context 256 > the 128-token sliding window, 4 sequences per rank.
    shape = [
        "--training.max_context_length=256",
        "--training.num_tokens_per_microbatch_per_dp_rank=1024",
    ]
    layer_compile_args = _train_args(
        module,
        "gemma4_debugmodel",
        use_splash_attention_kernel=False,
    )
    graph_trainer_args = _train_args(
        module,
        "graph_trainer_gemma4_debugmodel",
        use_splash_attention_kernel=False,
    )
    arms = {
        "layer_compile": [
            *layer_compile_args,
            "--parallelism.use_simple_fsdp",
            *shape,
        ],
        "graph_trainer": [
            *graph_trainer_args,
            "--parallelism.use_simple_fsdp",
            *shape,
        ],
        "control": [
            *graph_trainer_args,
            "--parallelism.use_simple_fsdp",
            *shape,
            "--lr_scheduler.warmup_steps=3",
        ],
    }
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, config_args in arms.items():
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=config_args,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = json.load(f)

    self.assertNotEmpty(losses["layer_compile"])
    self.assertLen(losses["graph_trainer"], len(losses["layer_compile"]))
    # Both arms are fp32 end to end; what differs is XLA's fusion and
    # reduction order between one joint program and per-block programs.
    # Measured on v5e-8 (tpu_4x2x1) with full AC on both arms: |diff| <= 4.3e-6
    # absolute, 5.9e-7 relative, over the 3 steps (7.674668 vs 7.674666 at step 1). A dropped
    # gradient or a mis-sharded parameter moves the loss by percent, far
    # outside this.
    for (step, graph), (_, layer) in zip(
        losses["graph_trainer"], losses["layer_compile"]
    ):
      logging.info(
          "gemma4 step %d: graph_trainer loss %.6f, layer_compile loss %.6f,"
          " |diff| %.2e (%.2e relative)",
          step,
          graph,
          layer,
          abs(graph - layer),
          abs(graph - layer) / abs(layer),
      )
      self.assertAlmostEqual(
          graph, layer, delta=abs(layer) * 1e-5, msg=f"step {step}"
      )
    control_losses = dict(losses["control"])
    layer_losses = dict(losses["layer_compile"])
    for step in (2, 3):
      self.assertGreater(
          abs(control_losses[step] - layer_losses[step]),
          abs(layer_losses[step]) * 1e-5,
          msg=f"control, step {step}",
      )

  def _train_qwen3_5_moe(self, start_trainer, extra_args: list[str]) -> None:
    """Trains graph_trainer_qwen35_moe_debugmodel with ``extra_args`` appended."""
    self._test_train_distributed(
        config_args=_train_args(
            "torchtitan.experiments.tpu.qwen3_5",
            "graph_trainer_qwen35_moe_debugmodel",
            use_splash_attention_kernel=False,
        )
        + extra_args,
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        start_trainer=start_trainer,  # pyrefly: ignore[bad-argument-type]
        enable_compile=True,
    )

  # The EP tests below run one EP=2 arm per test instead of looping over the
  # arms in one test. Every EP=2 arm compiles its own programs, which takes
  # minutes on the test TPUs, and absltest shards by test method, so a test
  # that ran every arm would not fit in a 15-minute test shard.
  @parameterized.named_parameters(
      dict(testcase_name="unchunked", ep2_args=[]),
      dict(testcase_name="chunk4", ep2_args=["--tpu_config.ep_token_chunks=4"]),
  )
  def test_qwen3_5_moe_graph_trainer_ep2_matches_ep1(self, ep2_args):
    """GraphTrainer Qwen3.5 MoE at EP=2 (unchunked or 4-chunk RoE) matches EP=1."""
    tempdir = self.create_tempdir().full_path
    step1_loss = {}
    for arm, extra_args in (("ep1", []), ("ep2", _QWEN35_MOE_EP2 + ep2_args)):
      path = os.path.join(tempdir, f"{arm}.json")
      self._train_qwen3_5_moe(
          _RecordLosses(path), ["--training.steps=1"] + extra_args
      )
      with open(path) as f:
        step1_loss[arm] = dict(json.load(f))[1]
    logging.info("qwen3_5 MoE GraphTrainer step-1 loss by arm: %s", step1_loss)
    self.assertTrue(math.isfinite(step1_loss["ep2"]))
    self.assertLess(
        abs(step1_loss["ep2"] - step1_loss["ep1"]),
        abs(step1_loss["ep1"]) * 1e-3,
    )

  def test_qwen3_5_moe_graph_trainer_ep2_fsdp_pipeline_matches_by_layer(self):
    """EP=2 with fsdp_pipeline backward matches by_layer over three steps.

    fsdp_pipeline only moves each backward executable's FSDP all-gathers one
    executable earlier and its gradient reduce-scatters one later, so the
    losses after two optimizer updates match by_layer's.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    base_args = [
        arg
        for arg in _QWEN35_MOE_EP2
        if not arg.startswith("--compile.graph_split.backward_partition_mode=")
    ]
    for mode in ("by_layer", "fsdp_pipeline"):
      path = os.path.join(tempdir, f"{mode}.json")
      self._train_qwen3_5_moe(
          _RecordLosses(path),
          ["--training.steps=3", "--debug.seed=0"]
          + base_args
          + [f"--compile.graph_split.backward_partition_mode={mode}"],
      )
      with open(path) as f:
        losses[mode] = {int(k): v for k, v in json.load(f)}
    logging.info("qwen3_5 MoE GraphTrainer EP=2 losses by mode: %s", losses)
    for step in (1, 2, 3):
      self.assertTrue(math.isfinite(losses["fsdp_pipeline"][step]))
      self.assertLess(
          abs(losses["fsdp_pipeline"][step] - losses["by_layer"][step]),
          abs(losses["by_layer"][step]) * 1e-3,
          msg=f"step {step}",
      )

  def _small_param_grad_bucketing_losses(self, train, base_args):
    """Losses with and without small parameter-gradient bucketing.

    Three steps, so two optimizer updates on the deferred gradients count.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra in (
        ("base", []),
        ("bucketed", ["--compile.small_param_grad_bucket_max_input_bytes=65536"]),
    ):
      path = os.path.join(tempdir, f"{arm}.json")
      train(
          _RecordLosses(path),
          ["--training.steps=3", "--debug.seed=0"] + base_args + extra,
      )
      with open(path) as f:
        losses[arm] = {int(k): v for k, v in json.load(f)}
    logging.info("small parameter-gradient bucketing losses: %s", losses)
    return losses

  def _assert_small_param_grad_bucketing_matches(self, losses):
    # FP32 parameters and reductions; deferring only reorders the adds inside
    # the collectives. A dropped, unreduced or mis-sliced gradient moves the
    # loss by percent after an optimizer step.
    self.assertEqual(sorted(losses["bucketed"]), [1, 2, 3])
    for step in (1, 2, 3):
      self.assertTrue(math.isfinite(losses["bucketed"][step]))
      self.assertAlmostEqual(
          losses["bucketed"][step],
          losses["base"][step],
          delta=abs(losses["base"][step]) * 1e-5,
          msg=f"step {step}",
      )

  @parameterized.named_parameters(
      dict(
          testcase_name="by_layer",
          mode_args=["--compile.graph_split.backward_partition_mode=by_layer"],
      ),
      dict(
          testcase_name="fsdp_pipeline_rs",
          mode_args=[
              "--compile.graph_split.backward_partition_mode=fsdp_pipeline",
              "--compile.graph_split.pipeline_kinds",
              "rs",
          ],
      ),
  )
  def test_qwen3_5_moe_small_param_grad_bucketing_matches_baseline(
      self, mode_args
  ):
    """Graph split: one end-of-backward bucket trains as per-layer reductions.

    Qwen3.5's GatedDeltaNet layers carry the tiny parameters the pass is for
    (A_log, dt_bias, the gated norm, short conv kernels, norms).
    """
    losses = self._small_param_grad_bucketing_losses(
        self._train_qwen3_5_moe, mode_args
    )
    self._assert_small_param_grad_bucketing_matches(losses)

  def test_scan_small_param_grad_bucketing_matches_baseline(self):
    """Scan with the in-graph optimizer, as the 397B scan recipe runs it.

    The backward scan body hands its small gradients out unreduced; the
    bucket reduces them after the scan, and scan reduce-scatter bucketing
    takes what is left in the body.
    """

    def train(start_trainer, extra_args):
      self._test_train_distributed(
          config_args=_train_args(
              "torchtitan.experiments.tpu.qwen3",
              "graph_trainer_qwen3_debugmodel",
          )
          + extra_args,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=start_trainer,  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )

    losses = self._small_param_grad_bucketing_losses(
        train,
        [
            "--parallelism.use_simple_fsdp",
            "--compile.use_scan_layers",
            "--compile.optimizer_compile=in_graph",
            "--compile.scan_bucket_reduce_scatter_max_input_bytes=16777216",
        ],
    )
    self._assert_small_param_grad_bucketing_matches(losses)

  @parameterized.named_parameters(
      # Ragged all-to-all caps at int(1024 * 0.5) = 512 rows, half the balanced
      # load, so at least half the routes drop.
      dict(
          testcase_name="ragged_half",
          extra_args=[
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_capacity_factor=0.5",
          ],
          drops="at_least_half",
      ),
      # `auto` picks Ring-of-Experts at EP=2, which rounds the 512-row cap up
      # to the Pallas block, 1024 rows, i.e. the balanced load. With 2048
      # routes over two ranks each holding 1024, fewer than half can drop (only
      # if every route went to one rank would half).
      dict(
          testcase_name="roe_half_rounded",
          extra_args=["--tpu_config.ep_capacity_factor=0.5"],
          drops="under_half",
      ),
      # 2.0 is the EP=2 worst case, so nothing drops.
      dict(
          testcase_name="roe_worst_case",
          extra_args=["--tpu_config.ep_capacity_factor=2.0"],
          drops="none",
      ),
      # 4 token chunks, each capped separately at int(256 * 0.5) = 128 rows, so
      # at least half drop; the stats carry the sum over chunks. (Ring-of-Experts
      # would round each chunk's cap up to 1024 rows, above the chunk's 512-row
      # worst case, and drop nothing.) Also logs the required capacity factor,
      # per chunk, which must count the dropped routes too.
      dict(
          testcase_name="ragged_chunk4_half",
          extra_args=[
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_token_chunks=4",
              "--tpu_config.ep_capacity_factor=0.5",
          ],
          drops="at_least_half",
          load_chunks=4,
      ),
      # Dropless: no drop counts are collected. Also logs the required capacity
      # factor (Ring-of-Experts, one token chunk).
      dict(testcase_name="dropless", extra_args=[], drops=None, load_chunks=1),
  )
  def test_qwen3_5_moe_graph_trainer_ep2_capacity_reports_drops(
      self, extra_args, drops, load_chunks=None
  ):
    """Capacity-bounded EP=2 reports every MoE layer's drops from the step.

    A traced step does not write module state back, so the counts are a step
    output. A capacity-bounded run must count every rank's routes on every
    layer at steps 1 and 2; a dropless run must not collect them at all.
    Per rank: 512 tokens * top_k 2 = 1024 routes, worst case 2 * 1024 rows.

    With ``load_chunks``, the run also sets
    ``tpu_config.log_required_ep_capacity_factor`` and logs on both steps. Each
    MoE layer then reports its most-loaded token chunk's routes to one rank,
    max-reduced over the ranks, and the chunk's balanced share. The two ranks'
    routes add up to twice the share, so the max is at least the share and at
    most the EP=2 worst case, twice it, whether or not the buffer kept them.
    Without ``load_chunks``, nothing is collected.
    """
    tokens_per_rank = 512  # _train_args' per-rank token budget.
    if load_chunks is not None:
      extra_args = extra_args + [
          "--metrics.log_freq=1",
          "--tpu_config.log_required_ep_capacity_factor",
      ]
    path = os.path.join(self.create_tempdir().full_path, "record.json")
    self._train_qwen3_5_moe(
        _RecordEpStats(path),
        _QWEN35_MOE_EP2 + ["--training.steps=2"] + extra_args,
    )
    with open(path) as f:
      record = json.load(f)
    logging.info("qwen3_5 MoE EP=2 capacity record: %s", record)

    for step, loss in record["losses"]:
      self.assertTrue(math.isfinite(loss), msg=f"step {step}")
    if load_chunks is None:
      self.assertEqual(record["ep_load_stats"], [])
    else:
      self.assertEqual([step for step, _ in record["ep_load_stats"]], [1, 2])
      balanced = tokens_per_rank // load_chunks * 2  # top_k 2
      for step, rows in record["ep_load_stats"]:
        msg = f"step {step} load"
        self.assertNotEmpty(rows, msg=msg)
        for routed, balanced_rows in rows:
          self.assertEqual(balanced_rows, balanced, msg=msg)
          self.assertGreaterEqual(routed, balanced, msg=msg)
          self.assertLessEqual(routed, 2 * balanced, msg=msg)
    if drops is None:
      self.assertEqual(record["ep_drop_stats"], [])
      return
    self.assertEqual([step for step, _ in record["ep_drop_stats"]], [1, 2])
    for step, rows in record["ep_drop_stats"]:
      msg = f"step {step}"
      self.assertNotEmpty(rows, msg=msg)
      for dropped, routes in rows:
        # Every rank's tokens times top_k, on every MoE layer.
        self.assertEqual(routes, self.num_devices * tokens_per_rank * 2, msg=msg)
        if drops == "none":
          self.assertEqual(dropped, 0, msg=msg)
        elif drops == "at_least_half":
          self.assertGreaterEqual(2 * dropped, routes, msg=msg)
          self.assertLess(dropped, routes, msg=msg)
        else:  # "under_half"
          self.assertGreaterEqual(dropped, 0, msg=msg)
          self.assertLess(2 * dropped, routes, msg=msg)

  def test_qwen3_5_moe_graph_trainer_tpu_moe_kernels_ep2_matches_ep1(self):
    """GraphTrainer with the split recipes' MoE kernels: EP=2 matches EP=1.

    Paired W1+W3 Pallas grouped matmuls on kernel-native expert weights and
    the fused route-score backward (`_use_tpu_moe_kernels`), under EP=2
    Ring-of-Experts with 4 token chunks and routing weights before W2 on the
    topology-aware mesh (the 397B recipe's combination). All 3 steps are
    compared, so dWeights count too.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    common = [
        "--training.steps=3",
        # The fused route-score backward needs BF16 expert outputs.
        "--training.mixed_precision_param=bfloat16",
    ]
    ep2_args = _QWEN35_MOE_EP2 + [
        "--parallelism.enable_tpu_topo_mesh",
        "--tpu_config.ep_token_chunks=4",
        "--tpu_config.ep_scale_before_down_proj=True",
    ]
    for arm, extra_args in (("ep1", []), ("ep2", ep2_args)):
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=_train_args(
              "torchtitan.experiments.tpu.qwen3_5",
              "graph_trainer_qwen35_moe_debugmodel_tpu_moe_kernels",
              use_splash_attention_kernel=False,
          )
          + common
          + extra_args,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = dict(json.load(f))
    logging.info(
        "qwen3_5 MoE TPU-kernel GraphTrainer losses by arm: %s", losses
    )
    for step in (1, 2, 3):
      self.assertTrue(math.isfinite(losses["ep2"][step]), msg=f"step {step}")
      self.assertLess(
          abs(losses["ep2"][step] - losses["ep1"][step]),
          abs(losses["ep1"][step]) * 2e-3,
          msg=f"step {step}",
      )

  def test_qwen3_5_graph_trainer_matches_eager(self):
    """The graph-split GraphTrainer must train Qwen3.5 MoE to eager's losses.

    The eager lane is the regular TPU trainer on `qwen35_moe_debugmodel`
    (SimpleFSDP, selective AC, no compile); the GraphTrainer lane is
    `graph_trainer_qwen35_moe_debugmodel`: the same model through
    `_use_graph_split`, as the 35B recipes use it (one layer per forward and
    backward executable, `tpu_selective` saving only `moe.routing`). Same model
    config, data, seed, fp32 params and reductions, and foreach AdamW, so the
    arms differ only in how the step is captured and executed. Every step is
    compared, not just the first (see the Gemma 4 test).
    """
    module = "torchtitan.experiments.tpu.qwen3_5"
    arms = {
        "eager": (
            _train_args(
                module,
                "qwen35_moe_debugmodel",
                use_splash_attention_kernel=False,
            ),
            False,
        ),
        "graph_trainer": (
            _train_args(
                module,
                "graph_trainer_qwen35_moe_debugmodel",
                use_splash_attention_kernel=False,
            ),
            True,
        ),
        "control": (
            _train_args(
                module,
                "graph_trainer_qwen35_moe_debugmodel",
                use_splash_attention_kernel=False,
            )
            + ["--lr_scheduler.warmup_steps=3"],
            True,
        ),
    }
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, (config_args, enable_compile) in arms.items():
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=config_args + ["--parallelism.use_simple_fsdp"],
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=enable_compile,
      )
      with open(path) as f:
        losses[arm] = json.load(f)

    self.assertNotEmpty(losses["eager"])
    self.assertLen(losses["graph_trainer"], len(losses["eager"]))
    for (step, graph), (_, eager) in zip(
        losses["graph_trainer"], losses["eager"]
    ):
      logging.info(
          "qwen3_5 step %d: graph_trainer loss %.6f, eager loss %.6f,"
          " |diff| %.2e (%.2e relative)",
          step,
          graph,
          eager,
          abs(graph - eager),
          abs(graph - eager) / abs(eager),
      )
      self.assertAlmostEqual(
          graph, eager, delta=abs(eager) * 1e-4, msg=f"step {step}"
      )
    control_losses = dict(losses["control"])
    eager_losses = dict(losses["eager"])
    for step in (2, 3):
      self.assertGreater(
          abs(control_losses[step] - eager_losses[step]),
          abs(eager_losses[step]) * 1e-4,
          msg=f"control, step {step}",
      )

  def test_in_graph_grad_norm_is_global(self):
    if self.accelerator_device_type == device_type.AcceleratorDeviceType.CPU:
      # AdamW does not trace with DTensor params on CPU.
      self.skipTest("needs an accelerator")
    distributed.run_distributed(
        self.num_devices,
        self.accelerator_device_type,
        in_graph_grad_norm_is_global,
    )

  def test_in_graph_grad_norm_multi_mesh(self):
    if self.accelerator_device_type == device_type.AcceleratorDeviceType.CPU:
      # AdamW does not trace with DTensor params on CPU.
      self.skipTest("needs an accelerator")
    distributed.run_distributed(
        self.num_devices,
        self.accelerator_device_type,
        in_graph_grad_norm_multi_mesh,
    )

  # Graph-split EP is in
  # deepseek_v3/tests/test_deepseek_v3_graph_trainer_ep_distributed.py.
  def test_deepseek_v3_graph_trainer_scan_ep_matches_ep1(self):
    """Scanned DeepSeek-V3 at EP = 2 and 4 trains to EP = 1's losses.

    The debug model as two scans (the dense layer, then the MoE layers). Only
    the routed experts' reduction order differs, so the bound is the Qwen3 EP
    test's 1e-3. EP 2 runs Ring-of-Experts (`auto`, EP <= top_k = 3); EP 4 runs
    it too, in 4 token chunks: in this test process (not under torchrun) the
    ragged all-to-all inside a scan body is traced with fake tensors, which its
    TPU kernel rejects.
    """
    tempdir = self.create_tempdir().full_path
    losses = {}
    for arm, extra_args in (
        ("ep1", []),
        ("ep2", ["--parallelism.expert_parallel_degree=2"]),
        (
            "ep4",
            [
                "--parallelism.expert_parallel_degree=4",
                "--tpu_config.ep_token_chunks=4",
                "--tpu_config.ep_transport=ring_of_experts",
                "--tpu_config.ep_roe_3d_tokens=True",
            ],
        ),
    ):
      path = os.path.join(tempdir, f"{arm}.json")
      self._test_train_distributed(
          config_args=_train_args(
              "torchtitan.experiments.tpu.deepseek_v3",
              "graph_trainer_deepseek_v3_debugmodel_tokamax_scan",
          )
          + [
              "--training.max_context_length=256",
              "--training.num_tokens_per_microbatch_per_dp_rank=1024",
          ]
          + extra_args,
          data_parallel_shard_degree=-1,
          tensor_parallel_degree=1,
          start_trainer=_RecordLosses(path),  # pyrefly: ignore[bad-argument-type]
          enable_compile=True,
      )
      with open(path) as f:
        losses[arm] = dict(json.load(f))
    logging.info("DeepSeek-V3 scan GraphTrainer losses by arm: %s", losses)
    for arm in ("ep2", "ep4"):
      self.assertEqual(sorted(losses[arm]), [1, 2, 3], msg=arm)
      for step in (1, 2, 3):
        msg = f"{arm} step {step}"
        self.assertTrue(math.isfinite(losses[arm][step]), msg=msg)
        self.assertLess(
            abs(losses[arm][step] - losses["ep1"][step]),
            abs(losses["ep1"][step]) * 1e-3,
            msg=msg,
        )


if __name__ == "__main__":
  mp.set_start_method("spawn")  # pyrefly: ignore[missing-attribute]
  absltest.main()
