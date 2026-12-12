"""Unit tests for TpuGraphTrainer (tracing, loss override, and config wiring)."""

import contextlib
import copy
from types import SimpleNamespace
import typing
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.nn import functional as F
from torchtitan.config.manager import ConfigManager
from torchtitan.experiments.graph_trainer import make_fx_tracer
from torchtitan.experiments.graph_trainer.common_utils import (
    PARAMETER_GRADIENT_FQNS_META,
)
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    remove_parameter_gradient_markers_pass,
)
from torchtitan.experiments.graph_trainer.trainer import FwdBwdOutputs
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.experiments.tpu.graph_trainer import mfu_benchmark
from torchtitan.experiments.tpu.graph_trainer.qwen3 import (
    model_registry as tpu_graph_trainer_model_registry,
)
from torchtitan.experiments.tpu.testing.base_device_test import BaseAcceleratorDeviceTest
from torchtitan.experiments.tpu.compiled_optimizers import functional
from torchtitan.experiments.tpu.graph_trainer import tpu_graph_trainer
from torchtitan.experiments.tpu.components.loss import build_cross_entropy_loss
from torchtitan.experiments.tpu.components.loss import PallasCrossEntropyLoss
from torchtitan.experiments.tpu.tpu_job_config import TPUTrainerConfig


class DummyModule(nn.Module):
  """Simple synthetic module for fast FX tracing checks."""

  def __init__(self, dim: int = 32, vocab_size: int = 128) -> None:
    super().__init__()
    self.tok_embeddings = nn.Embedding(vocab_size, dim)
    self.linear = nn.Linear(dim, dim)
    self.lm_head = nn.Linear(dim, vocab_size, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    h = self.tok_embeddings(x)
    return self.lm_head(torch.relu(self.linear(h)))


def _make_dummy_fwd_bwd_step(loss_fn: nn.Module, model: nn.Module):
  """Returns a joint forward+loss+backward step function for tracing verification."""

  def fwd_bwd_fn(x, target):
    pred = model(x)
    loss = loss_fn(pred.view(-1, 128), target.view(-1))
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params)
    return [loss] + list(grads)

  return fwd_bwd_fn


class _SharedGradModel(nn.Module):
  """The traced graph returns one tensor as the grad of both a and b."""

  def __init__(self) -> None:
    super().__init__()
    self.a = nn.Parameter(torch.randn(128, 128))
    self.b = nn.Parameter(torch.randn(128, 128))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.embedding(x, self.a + self.b)


class _ShardedModel(nn.Module):
  """DTensor params gathered in forward, as SimpleFSDP does, plus a plain one.

  a and b get one grad tensor back, which run_traced wraps once per param.
  """

  def __init__(self, mesh) -> None:
    super().__init__()
    self.a = nn.Parameter(
        distribute_tensor(torch.randn(128, 32), mesh, [Shard(0)])
    )
    self.b = nn.Parameter(
        distribute_tensor(torch.randn(128, 32), mesh, [Shard(0)])
    )
    self.scale = nn.Parameter(torch.ones(32))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    embed = (self.a + self.b).redistribute(placements=[Replicate()]).to_local()
    return (F.embedding(x, embed) * self.scale) @ embed.T


class _TiedShardedModel(nn.Module):
  """One DTensor parameter under two names, as SimpleFSDP holds a tied
  embedding: ``tok_embeddings.weight`` is ``lm_head.weight``."""

  def __init__(self, mesh) -> None:
    super().__init__()
    weight = nn.Parameter(
        distribute_tensor(torch.randn(128, 32) * 0.1, mesh, [Shard(0)])
    )
    self.tok_embeddings = nn.Module()
    self.tok_embeddings.weight = weight
    self.lm_head = nn.Module()
    self.lm_head.weight = weight
    self.scale = nn.Parameter(
        distribute_tensor(torch.ones(32), mesh, [Replicate()])
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    embed = self.tok_embeddings.weight.redistribute(
        placements=[Replicate()]
    ).to_local()
    head = self.lm_head.weight.redistribute(placements=[Replicate()]).to_local()
    return (F.embedding(x, embed) * self.scale.to_local()) @ head.T


def _register_in_graph_optimizer_state(model: nn.Module, device, lr: float):
  """The buffers TpuGraphTrainer._register_optimizer_buffers adds; returns the
  canonical (first-name) FQNs, in its order."""
  param_fqns, seen = [], set()
  for name, p in model.named_parameters(remove_duplicate=False):
    if id(p) in seen:
      continue
    seen.add(id(p))
    param_fqns.append(name)
    parent_path, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    for kind in ("exp_avg", "exp_avg_sq"):
      parent.register_buffer(f"_optstate_{leaf}_{kind}", torch.zeros_like(p))
  model.register_buffer("_optstate_step", torch.zeros((), device=device))
  model.register_buffer(
      "_optstate_lr", torch.tensor(lr, device=device), persistent=False
  )
  return param_fqns


def _loss(model: nn.Module, inputs, labels, global_valid_tokens):
  return _loss_from_pred(model(inputs), labels, global_valid_tokens)


def _loss_from_pred(pred, labels, global_valid_tokens):
  # log_softmax + nll_loss, not F.cross_entropy: eager can pick a fused
  # cross-entropy kernel that the traced graph decomposes, which rounds
  # differently. This way both paths run the same ops.
  logp = F.log_softmax(pred.view(-1, 128), dim=-1)
  loss = F.nll_loss(logp, labels.view(-1), reduction="sum")
  return loss / global_valid_tokens


def _traced_trainer(
    model: nn.Module,
    batch_size: int,
    device,
    *,
    foreach_grad_accum: bool = False,
):
  """A bare TpuGraphTrainer holding one traced fwd+bwd step on (batch_size, 16)."""

  def fwd_bwd(inputs, labels, global_valid_tokens, extra_kwargs):
    loss = _loss(model, inputs, labels, global_valid_tokens)
    params = [p for _, p in model.named_parameters(remove_duplicate=False)]
    grads = list(torch.autograd.grad(loss, params))
    # Same output structure as make_fwd_bwd_step, which the trainer reads.
    return FwdBwdOutputs(loss, grads, [], {})

  inputs = torch.randint(0, 128, (batch_size, 16), device=device)
  labels = torch.randint(0, 128, (batch_size, 16), device=device)
  trainer = object.__new__(tpu_graph_trainer.TpuGraphTrainer)
  trainer._traced_step = make_fx_tracer.minimal_fx_tracer(
      fwd_bwd, module=model
  )(inputs, labels, torch.tensor(1.0, device=device), {})
  trainer.train_context = contextlib.nullcontext
  trainer._collect_moe_routing_metrics = False
  trainer._ep_drop_stats_enabled = False
  # The only config field the fwd+bwd step reads.
  trainer.config = SimpleNamespace(
      compile=SimpleNamespace(foreach_grad_accum=foreach_grad_accum)
  )
  return trainer


def _check_grad_accum_step(test, trainer, model, num_microbatches, device):
  """Runs one batch-4 step as num_microbatches calls; grads must equal eager's."""
  inputs = torch.randint(0, 128, (4, 16), device=device)
  labels = torch.randint(0, 128, (4, 16), device=device)
  tokens = torch.tensor(float(labels.numel()), device=device)
  params = tuple(p for _, p in model.named_parameters(remove_duplicate=False))
  for x, y in zip(
      inputs.chunk(num_microbatches), labels.chunk(num_microbatches)
  ):
    trainer._make_fx_forward_backward_step(model, x, y, tokens, params, {})

  ref = copy.deepcopy(model)
  ref.zero_grad(set_to_none=True)
  _loss(ref, inputs, labels, tokens).backward()
  for (name, got), want in zip(
      model.named_parameters(), ref.parameters(), strict=True
  ):
    test.assertIs(type(got.grad), type(want.grad), name)
    if isinstance(want.grad, DTensor):
      got, want = got.grad.full_tensor(), want.grad.full_tensor()
    else:
      got, want = got.grad, want.grad
    # A callable msg keeps assert_close's mismatch report; a string replaces it.
    torch.testing.assert_close(
        got, want, rtol=1e-5, atol=1e-6, msg=lambda m: f"{name}: {m}"
    )


class MfuBenchmarkTest(absltest.TestCase):

  def test_mfu_benchmark_bracket(self) -> None:
    metrics = SimpleNamespace(
        parallel_dims=SimpleNamespace(non_data_parallel_size=1),
        num_flops_per_token=2e9,
        gpu_peak_flops=100e12,
        should_log=lambda step: step in (5, 7),
    )
    messages: list[str] = []
    with (
        mock.patch.object(
            mfu_benchmark.time,
            "perf_counter",
            side_effect=(10.0, 17.0),
        ),
        mock.patch.object(
            mfu_benchmark.logger,
            "info",
            side_effect=lambda message, *args: messages.append(message % args),
        ),
    ):
      benchmark = mfu_benchmark.MfuBenchmark(metrics, 5, 7)
      benchmark.record(5, 100)
      benchmark.record(6, 200)
      benchmark.record(7, 300)

    self.assertEqual(
        messages,
        [
            "[mfu_benchmark] start_step=5 final_step=7 measured_steps=2 "
            "wall=7.000000s mean_step_time=3.500000s tokens_per_rank=200 "
            "tflops=0.057143 mfu=0.057143%"
        ],
    )


class TpuGraphTrainerUnitTest(BaseAcceleratorDeviceTest):
  """Fast single-process unit tests for TpuGraphTrainer components cleanly without mocks."""

  def setUp(self) -> None:
    super().setUp()
    self.config_manager = ConfigManager()
    # Upstream replaced seq_len/local_batch_size with a token budget:
    # num_tokens_per_microbatch_per_dp_rank = local_batch_size * seq_len = 2 * 16.
    self.config = typing.cast(
        TPUTrainerConfig,
        self.config_manager.parse_args([
            "--module=torchtitan.experiments.tpu.qwen3",
            "--config=qwen3_debugmodel",
            "--training.num_tokens_per_microbatch_per_dp_rank=32",
            "--training.max_context_length=16",
            "--compile.mode=fullgraph",
        ]),
    )

  def test_from_tpu_trainer_config_target_cls(self) -> None:
    """The classmethod binds the final TpuGraphTrainer config type."""
    gt_cfg = tpu_graph_trainer.TpuGraphTrainer.Config.from_tpu_trainer_config(
        self.config,
        tpu_graph_trainer_model_registry,
    )
    self.assertIsInstance(
        gt_cfg,
        tpu_graph_trainer.TpuGraphTrainer.Config,
        "from_tpu_trainer_config must produce TpuGraphTrainer.Config.",
    )
    assert self.config.model_spec is not None
    assert gt_cfg.model_spec is not None
    self.assertEqual(gt_cfg.model_spec.name, self.config.model_spec.name)

  def test_pallas_ce_loss_override(self) -> None:
    """Verifies build_cross_entropy_loss returns PallasCrossEntropyLoss when use_loss_kernel=True."""
    # Upstream replaced seq_len/local_batch_size with a token budget:
    # num_tokens_per_microbatch_per_dp_rank = local_batch_size * seq_len = 2 * 16.
    config = typing.cast(
        TPUTrainerConfig,
        self.config_manager.parse_args([
            "--module=torchtitan.experiments.tpu.qwen3",
            "--config=qwen3_debugmodel",
            "--training.num_tokens_per_microbatch_per_dp_rank=32",
            "--training.max_context_length=16",
            "--compile.mode=fullgraph",
            "--loss-kernel.use-loss-kernel",
        ]),
    )

    loss_fn = build_cross_entropy_loss(config)
    self.assertIsInstance(
        loss_fn,
        PallasCrossEntropyLoss,
        "build_cross_entropy_loss must produce PallasCrossEntropyLoss when use_loss_kernel is set.",
    )

  def test_make_fx_tracing_on_synthetic_model(self) -> None:
    """Verifies make_fx joint tracing and execution on a synthetic fwd+loss+bwd step."""
    device = self.accelerator_device
    model = DummyModule(dim=32, vocab_size=128).to(device)
    loss_fn = nn.CrossEntropyLoss()
    fwd_bwd_fn = _make_dummy_fwd_bwd_step(loss_fn, model)

    inputs = torch.randint(0, 128, (2, 16), device=device)
    labels = torch.randint(0, 128, (2, 16), device=device)

    traced_step = make_fx_tracer.minimal_fx_tracer(fwd_bwd_fn, module=model)(
        inputs, labels
    )
    self.assertIsInstance(
        traced_step.gm,
        torch.fx.GraphModule,
        "traced_step.gm must be a valid FX GraphModule.",
    )
    num_params = len(list(model.parameters()))
    self.assertEqual(
        traced_step.num_flat_outputs,
        1 + num_params,
        "Traced graph outputs must match 1 loss + parameter gradients.",
    )

    bw_nodes = [
        node for node in traced_step.gm.graph.nodes
        if "backward" in str(node.target) or node.meta.get("autograd_backward", False)
    ]
    self.assertNotEmpty(bw_nodes, "Traced graph must contain backward pass nodes.")

    outputs = make_fx_tracer.run_traced(traced_step, module=model)(
        inputs, labels
    )
    self.assertLen(outputs, 1 + num_params)
    loss = outputs[0]
    grads = outputs[1:]
    self.assertEqual(loss.ndim, 0, "Loss output must be a scalar tensor.")
    for p, g in zip(model.parameters(), grads):
      self.assertEqual(
          g.shape, p.shape, "Gradient shape must match parameter shape."
      )

  def test_fwd_bwd_adamw_grad_clipping_tracing(self) -> None:
    """Verifies that fwd_bwd_adamw traces and executes cleanly with max_norm > 0."""
    device = self.accelerator_device
    model = DummyModule(dim=32, vocab_size=128).to(device)

    def loss_fn(pred, labels, global_valid_tokens):
      return nn.CrossEntropyLoss()(
          pred.view(-1, 128), labels.view(-1)
      ) / global_valid_tokens

    param_fqns = []
    for name, p in model.named_parameters():
      if not p.requires_grad:
        continue
      param_fqns.append(name)
      parent_path, _, leaf = name.rpartition(".")
      parent = model.get_submodule(parent_path) if parent_path else model
      parent.register_buffer(
          f"_optstate_{leaf}_exp_avg", torch.zeros_like(p), persistent=True
      )
      parent.register_buffer(
          f"_optstate_{leaf}_exp_avg_sq", torch.zeros_like(p), persistent=True
      )

    model.register_buffer(
        "_optstate_step",
        torch.zeros((), dtype=torch.float32, device=device),
        persistent=True,
    )
    model.register_buffer(
        "_optstate_lr",
        torch.tensor(1e-3, dtype=torch.float32, device=device),
        persistent=False,
    )

    fwd_bwd_adamw = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
        model,
        loss_fn=loss_fn,
        param_fqns=param_fqns,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        max_norm=1.0,
        capturable=False,
    )

    inputs = torch.randint(0, 128, (2, 16), device=device)
    labels = torch.randint(0, 128, (2, 16), device=device)
    valid_tokens = torch.tensor(32.0, device=device)

    traced_step = make_fx_tracer.minimal_fx_tracer(fwd_bwd_adamw, module=model)(
        inputs, labels, valid_tokens, {}
    )
    self.assertIsInstance(
        traced_step.gm,
        torch.fx.GraphModule,
        "traced_step.gm must be a valid FX GraphModule when max_norm > 0.",
    )
    marker_nodes = [
        node
        for node in traced_step.gm.graph.nodes
        if node.target is torch.ops.aten.alias.default
        and PARAMETER_GRADIENT_FQNS_META in node.meta.get("custom", {})
    ]
    self.assertSequenceEqual(
        [
            node.meta["custom"][PARAMETER_GRADIENT_FQNS_META][0]
            for node in marker_nodes
        ],
        param_fqns,
    )
    graph_outputs = set(
        traced_step.gm.graph.find_nodes(op="output")[0].all_input_nodes
    )
    self.assertTrue(all(node not in graph_outputs for node in marker_nodes))

    remove_parameter_gradient_markers_pass(
        traced_step.gm, traced_step.example_inputs
    )
    tagged_fqns = {
        fqn
        for node in traced_step.gm.graph.nodes
        for fqn in node.meta.get("custom", {}).get(
            PARAMETER_GRADIENT_FQNS_META, ()
        )
    }
    self.assertSetEqual(tagged_fqns, set(param_fqns))

    outputs = make_fx_tracer.run_traced(traced_step, module=model)(
        inputs, labels, valid_tokens, {}
    )
    self.assertNotEmpty(outputs)
    loss = outputs[0]
    self.assertEqual(loss.ndim, 0, "Loss output must be a scalar tensor.")

  def test_make_fwd_bwd_adamw_fn_returns_loss_metrics(self) -> None:
    device = self.accelerator_device
    model = DummyModule().to(device)

    def loss_fn(pred, labels, *, global_valid_tokens):
      log_prob = pred.mean(dim=-1)
      loss = torch.nn.functional.cross_entropy(
          pred.view(-1, 128), labels.view(-1)
      ) / global_valid_tokens
      return loss, {"log_prob": log_prob.detach()}

    param_fqns = []
    for name, p in model.named_parameters():
      if not p.requires_grad:
        continue
      param_fqns.append(name)
      parent_path, _, leaf = name.rpartition(".")
      parent = model.get_submodule(parent_path) if parent_path else model
      parent.register_buffer(
          f"_optstate_{leaf}_exp_avg", torch.zeros_like(p), persistent=True
      )
      parent.register_buffer(
          f"_optstate_{leaf}_exp_avg_sq", torch.zeros_like(p), persistent=True
      )

    model.register_buffer(
        "_optstate_step",
        torch.zeros((), dtype=torch.float32, device=device),
        persistent=True,
    )
    model.register_buffer(
        "_optstate_lr",
        torch.tensor(1e-3, dtype=torch.float32, device=device),
        persistent=False,
    )

    fwd_bwd_adamw = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
        model,
        loss_fn=loss_fn,
        param_fqns=param_fqns,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        max_norm=1.0,
        capturable=False,
    )

    inputs = torch.randint(0, 128, (2, 16), device=device)
    labels = torch.randint(0, 128, (2, 16), device=device)
    valid_tokens = torch.tensor(32.0, device=device)

    traced_step = make_fx_tracer.minimal_fx_tracer(fwd_bwd_adamw, module=model)(
        inputs, labels, valid_tokens, {}
    )
    outputs = make_fx_tracer.run_traced(traced_step, module=model)(
        inputs, labels, valid_tokens, {}
    )
    self.assertIsInstance(outputs, tpu_graph_trainer.FwdBwdAdamWOutputs)
    self.assertEqual(outputs.loss.ndim, 0, "Loss output must be a scalar tensor.")
    self.assertLen(outputs.params, len(param_fqns))
    self.assertEqual(set(outputs.loss_metrics), {"log_prob"})
    self.assertEqual(
        outputs.loss_metrics["log_prob"].shape, model(inputs).mean(dim=-1).shape
    )

  @parameterized.named_parameters(
      ("no_clipping", 0.0),
      ("clipping", 1e-3),
  )
  def test_fwd_bwd_adamw_returns_pre_clip_grad_norm(self, max_norm) -> None:
    """Returns the pre-clip norm when clipping is on, and None when off."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, previous)
    device = self.accelerator_device
    model = DummyModule().to(device)
    param_fqns = []
    for name, p in model.named_parameters():
      param_fqns.append(name)
      parent_path, _, leaf = name.rpartition(".")
      parent = model.get_submodule(parent_path) if parent_path else model
      for kind in ("exp_avg", "exp_avg_sq"):
        parent.register_buffer(f"_optstate_{leaf}_{kind}", torch.zeros_like(p))
    model.register_buffer("_optstate_step", torch.zeros((), device=device))
    model.register_buffer("_optstate_lr", torch.tensor(1e-3, device=device))

    def loss_fn(pred, labels, *, global_valid_tokens):
      return _loss_from_pred(pred, labels, global_valid_tokens)

    fwd_bwd_adamw = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
        model,
        loss_fn=loss_fn,
        param_fqns=param_fqns,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        max_norm=max_norm,
        capturable=False,
    )
    inputs = torch.randint(0, 128, (2, 16), device=device)
    labels = torch.randint(0, 128, (2, 16), device=device)
    valid_tokens = torch.tensor(32.0, device=device)
    traced_step = make_fx_tracer.minimal_fx_tracer(fwd_bwd_adamw, module=model)(
        inputs, labels, valid_tokens, {}
    )
    outputs = make_fx_tracer.run_traced(traced_step, module=model)(
        inputs, labels, valid_tokens, {}
    )

    if not max_norm:
      self.assertIsNone(outputs.grad_norm)
      norm_nodes = [
          n
          for n in traced_step.gm.graph.nodes
          if n.target is torch.ops.aten.linalg_vector_norm.default
      ]
      self.assertEmpty(norm_nodes)
      return

    _loss(model, inputs, labels, valid_tokens).backward()
    want = torch.linalg.vector_norm(
        torch.stack(
            [torch.linalg.vector_norm(p.grad) for p in model.parameters()]
        )
    )
    self.assertGreater(want.item(), max_norm, "the step must clip")
    # f32 at full matmul precision; traced and eager differ only in rounding.
    torch.testing.assert_close(outputs.grad_norm, want, rtol=1e-5, atol=0)


class InGraphOptimizerTest(BaseAcceleratorDeviceTest):
  """The fused fwd+bwd+AdamW step against eager autograd and AdamW."""

  def setUp(self):
    super().setUp()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, previous)

  def test_tied_dtensor_param_gets_full_gradient(self) -> None:
    """Each gradient the step feeds AdamW, and its norm, match eager autograd."""
    dist.init_process_group(
        "gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    self.addCleanup(dist.destroy_process_group)
    torch.manual_seed(0)
    model = _TiedShardedModel(init_device_mesh("cpu", (1,)))
    ref = copy.deepcopy(model)
    param_fqns = _register_in_graph_optimizer_state(model, "cpu", 1e-3)
    self.assertEqual(param_fqns, ["scale", "tok_embeddings.weight"])

    def loss_fn(pred, labels, *, global_valid_tokens):
      return _loss_from_pred(pred, labels, global_valid_tokens)

    def grads_as_params(params, grads, exp_avgs, exp_avg_sqs, steps, lr, **kw):
      # AdamW on CPU DTensors cannot be traced (capturable needs an
      # accelerator); return the gradients AdamW would get in its place.
      del params, lr, kw
      return list(grads), list(exp_avgs), list(exp_avg_sqs), list(steps)

    with mock.patch(
        "torchtitan.experiments.tpu.compiled_optimizers.functional"
        ".functional_adamw_step",
        grads_as_params,
    ):
      fwd_bwd_adamw = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
          model,
          loss_fn=loss_fn,
          param_fqns=param_fqns,
          beta1=0.9,
          beta2=0.95,
          eps=1e-8,
          weight_decay=0.0,
          max_norm=1e9,
      )
      inputs = torch.randint(0, 128, (2, 16))
      labels = torch.randint(0, 128, (2, 16))
      valid_tokens = torch.tensor(32.0)
      traced = make_fx_tracer.minimal_fx_tracer(fwd_bwd_adamw, module=model)(
          inputs, labels, valid_tokens, {}
      )
      outputs = make_fx_tracer.run_traced(traced, module=model)(
          inputs, labels, valid_tokens, {}
      )

    _loss(ref, inputs, labels, valid_tokens).backward()
    ref_params = dict(ref.named_parameters())
    for fqn, got in zip(param_fqns, outputs.params, strict=True):
      torch.testing.assert_close(
          got.full_tensor(),
          ref_params[fqn].grad.full_tensor(),
          rtol=1e-5,
          atol=1e-7,
          msg=lambda m, fqn=fqn: f"{fqn}: {m}",
      )
    want = torch.linalg.vector_norm(
        torch.stack([p.grad.full_tensor().norm() for p in ref.parameters()])
    )
    got = outputs.grad_norm
    got = got.full_tensor() if isinstance(got, DTensor) else got
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)

  def test_param_groups_keep_their_own_settings(self) -> None:
    """Over warmup steps, each group's betas, eps, weight decay and rate apply
    in-graph: params, both moments and the step counter match torch AdamW."""
    device = self.accelerator_device
    torch.manual_seed(0)
    model = DummyModule().to(device)
    ref = copy.deepcopy(model)
    is_bias = lambda fqn: fqn.endswith("bias")  # noqa: E731

    def adamw(m):
      named = list(m.named_parameters())
      opt = torch.optim.AdamW(
          [
              {"params": [p for n, p in named if not is_bias(n)], "lr": 1e-3,
               "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1},
              {"params": [p for n, p in named if is_bias(n)], "lr": 5e-4,
               "betas": (0.8, 0.99), "eps": 1e-6, "weight_decay": 0.0},
          ],
          foreach=False,
      )
      warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / 4)
      return opt, warmup

    optimizer, scheduler = adamw(model)
    ref_opt, ref_sched = adamw(ref)
    param_fqns = _register_in_graph_optimizer_state(
        model, device, scheduler.get_last_lr()[0]
    )
    hparams = tpu_graph_trainer._in_graph_adamw_hparams(
        [optimizer], model, param_fqns
    )
    self.assertEqual(
        {h.lr_scale for h, n in zip(hparams, param_fqns) if is_bias(n)}, {0.5}
    )

    def loss_fn(pred, labels, *, global_valid_tokens):
      return _loss_from_pred(pred, labels, global_valid_tokens)

    fwd_bwd_adamw = tpu_graph_trainer._make_fwd_bwd_adamw_fn(
        model,
        loss_fn=loss_fn,
        param_fqns=param_fqns,
        param_hparams=hparams,
        # The first group's settings, which every parameter used to get.
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        weight_decay=0.1,
        capturable=False,
    )
    batches = [
        tuple(torch.randint(0, 128, (2, 16), device=device) for _ in range(2))
        for _ in range(3)
    ]
    valid_tokens = torch.tensor(32.0, device=device)
    traced = make_fx_tracer.minimal_fx_tracer(fwd_bwd_adamw, module=model)(
        *batches[0], valid_tokens, {}
    )
    ref_named = dict(ref.named_parameters())
    for step, (inputs, labels) in enumerate(batches, start=1):
      model._optstate_lr.fill_(scheduler.get_last_lr()[0])
      outputs = make_fx_tracer.run_traced(traced, module=model)(
          inputs, labels, valid_tokens, {}
      )
      functional.update_model_and_optstate_buffers(
          model, param_fqns, outputs.params, outputs.exp_avgs,
          outputs.exp_avg_sqs,
      )
      model._optstate_step.copy_(outputs.step)
      scheduler.step()

      ref_opt.zero_grad()
      _loss(ref, inputs, labels, valid_tokens).backward()
      ref_opt.step()
      ref_sched.step()

      self.assertEqual(model._optstate_step.item(), step)
      for fqn in param_fqns:
        want = ref_opt.state[ref_named[fqn]]
        got = {
            "param": functional._get_param_by_fqn(model, fqn),
            "exp_avg": functional._get_optstate_buffer(model, fqn, "exp_avg"),
            "exp_avg_sq": functional._get_optstate_buffer(
                model, fqn, "exp_avg_sq"
            ),
        }
        for key, value in got.items():
          torch.testing.assert_close(
              value,
              ref_named[fqn] if key == "param" else want[key],
              rtol=1e-5,
              atol=1e-7,
              msg=lambda m, k=key, f=fqn: f"step {step} {f} {k}: {m}",
          )

  def test_hparams_reject_params_outside_the_optimizer(self) -> None:
    model = DummyModule()
    optimizer = torch.optim.AdamW([model.linear.weight], lr=1e-3)
    with self.assertRaisesRegex(ValueError, "not in any optimizer param group"):
      tpu_graph_trainer._in_graph_adamw_hparams(
          [optimizer], model, ["linear.weight", "linear.bias"]
      )

  def test_hparams_reject_a_param_in_two_groups(self) -> None:
    """torch rejects this within one optimizer, not across optimizers."""
    model = DummyModule()
    optimizers = [
        torch.optim.AdamW([model.linear.weight], lr=1e-3),
        torch.optim.AdamW([model.linear.weight, model.linear.bias], lr=1e-3),
    ]
    with self.assertRaisesRegex(ValueError, "is in two"):
      tpu_graph_trainer._in_graph_adamw_hparams(
          optimizers, model, ["linear.weight", "linear.bias"]
      )


class InGraphTrainStepLoggingTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("with_norm", 2.5, 2.5),
      ("without_norm", None, 0.0),
  )
  def test_logs_the_step_grad_norm(self, raw_norm, want_norm) -> None:
    """_train_step_optimizer_in_graph logs the step norm, or 0.0 when None."""
    trainer = object.__new__(tpu_graph_trainer.TpuGraphTrainer)
    trainer._register_optimizer_buffers = mock.Mock()
    scheduler = mock.Mock()
    scheduler.get_last_lr.return_value = [1e-3]
    trainer.lr_schedulers = SimpleNamespace(
        schedulers=[scheduler], step=mock.Mock()
    )
    trainer.parallel_dims = SimpleNamespace(
        dp_enabled=False, dp_cp_enabled=False
    )
    trainer.model_parts = [SimpleNamespace(_optstate_lr=torch.tensor(0.0))]
    trainer.metrics_processor = mock.Mock()
    trainer.metrics_processor.should_log.return_value = True
    trainer.gradient_accumulation_steps = 1
    trainer.device = torch.device("cpu")
    trainer.step = 1
    trainer.ntokens_seen = 32

    def forward_backward_step(*, input_dict, global_valid_tokens):
      del input_dict, global_valid_tokens
      trainer._last_grad_norm = (
          torch.tensor(raw_norm) if raw_norm is not None else None
      )
      return torch.tensor(1.5)

    trainer.forward_backward_step = forward_backward_step
    batch = (
        {"input": torch.zeros(2, 16, dtype=torch.int64)},
        torch.zeros(2, 16, dtype=torch.int64),
    )
    with mock.patch(
        "torchtitan.models.common.aux_loss.AuxLoss.set_step_denominator"
    ):
      trainer._train_step_optimizer_in_graph(iter([batch]))

    log = trainer.metrics_processor.log
    log.assert_called_once()
    _, global_avg_loss, _, grad_norm = log.call_args.args
    self.assertEqual(global_avg_loss, 1.5)
    self.assertEqual(grad_norm, want_norm)


class GradAccumulationTest(BaseAcceleratorDeviceTest):
  """Grads add up over a step's fwd+bwd calls to the full-batch grad."""

  def setUp(self):
    super().setUp()
    # Compare at full f32 matmul precision, as the gemma4 TPU tests do; a
    # reduced default would put rounding above the 1e-5 tolerance.
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    self.addCleanup(torch.set_float32_matmul_precision, previous)

  @parameterized.named_parameters(
      ("ga1", "tied", 1, True),
      ("ga2", "tied", 2, True),
      ("ga2_zeroed_not_none", "tied", 2, False),
      ("ga2_shared_grad_tensor", "shared_grad", 2, True),
  )
  def test_grads_match_full_batch(
      self, model_kind: str, num_microbatches: int, set_to_none: bool
  ) -> None:
    """Two steps, each batch 4 split into microbatches, match eager batch 4."""
    device = self.accelerator_device
    if model_kind == "tied":
      model = DummyModule(dim=32, vocab_size=128).to(device)
      # One param under two names: the graph returns its full grad twice.
      model.lm_head.weight = model.tok_embeddings.weight
    else:
      model = _SharedGradModel().to(device)
    trainer = _traced_trainer(model, 4 // num_microbatches, device)
    if model_kind == "shared_grad":
      grad_a, grad_b = trainer._traced_step.gm.graph.output_node().args[0][1:3]
      self.assertIs(grad_a, grad_b, "the traced graph no longer aliases grads")
    for _ in range(2):
      model.zero_grad(set_to_none=set_to_none)
      _check_grad_accum_step(self, trainer, model, num_microbatches, device)

  @parameterized.named_parameters(
      ("ga2", "tied", 2, True),
      ("ga2_zeroed_not_none", "tied", 2, False),
      ("ga2_shared_grad_tensor", "shared_grad", 2, True),
  )
  def test_foreach_grads_match_full_batch(
      self, model_kind: str, num_microbatches: int, set_to_none: bool
  ) -> None:
    """``compile.foreach_grad_accum`` accumulates the same grads as eager."""
    device = self.accelerator_device
    if model_kind == "tied":
      model = DummyModule(dim=32, vocab_size=128).to(device)
      model.lm_head.weight = model.tok_embeddings.weight
    else:
      model = _SharedGradModel().to(device)
    trainer = _traced_trainer(
        model, 4 // num_microbatches, device, foreach_grad_accum=True
    )
    for _ in range(2):
      model.zero_grad(set_to_none=set_to_none)
      _check_grad_accum_step(self, trainer, model, num_microbatches, device)

  def test_dtensor_grads_match_full_batch(self) -> None:
    """GA=2 with DTensor and plain params, on CPU (needs a process group)."""
    dist.init_process_group(
        "gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    self.addCleanup(dist.destroy_process_group)
    model = _ShardedModel(init_device_mesh("cpu", (1,)))
    trainer = _traced_trainer(model, 2, "cpu")
    _check_grad_accum_step(self, trainer, model, 2, "cpu")

  @parameterized.parameters(1, 2)
  def test_tied_dtensor_grads_match_full_batch(self, num_microbatches) -> None:
    """A tied DTensor param gets the gradient of both of its uses.

    The tracer flattens module state per name; without sharing the rewrapped
    DTensor, each name was its own autograd leaf and the kept grad covered
    only the embedding lookup.
    """
    dist.init_process_group(
        "gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    self.addCleanup(dist.destroy_process_group)
    model = _TiedShardedModel(init_device_mesh("cpu", (1,)))
    self.assertIs(model.tok_embeddings.weight, model.lm_head.weight)
    trainer = _traced_trainer(model, 4 // num_microbatches, "cpu")
    _check_grad_accum_step(self, trainer, model, num_microbatches, "cpu")

  @parameterized.parameters(1, 2)
  def test_in_graph_optimizer_rejects_grad_accumulation(self, steps) -> None:
    """The in-graph step runs AdamW per call, so GA > 1 must raise."""
    config = ConfigManager().parse_args([
        "--module=torchtitan.experiments.tpu.qwen3",
        "--config=graph_trainer_qwen3_debugmodel",
    ])
    config.compile.optimizer_compile = "in_graph"

    def fake_init(trainer, config):
      del config
      trainer.model_parts = []
      trainer.optimizers = SimpleNamespace(optimizers=[])
      trainer.gradient_accumulation_steps = steps

    with mock.patch.object(GraphTrainer, "__init__", fake_init):
      if steps > 1:
        with self.assertRaisesRegex(ValueError, "gradient accumulation"):
          tpu_graph_trainer.TpuGraphTrainer(config)
      else:
        tpu_graph_trainer.TpuGraphTrainer(config)


if __name__ == "__main__":
  absltest.main()
