# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""``scan_layers`` tags layers without changing the model, and the layer roll
turns a traced step into two loops with the unrolled step's values."""

from types import SimpleNamespace

from absl.testing import absltest
import torch
from torch import nn

from torchtitan.experiments.graph_trainer.common_utils import (
    annotate_module_fqns,
    compute_parameter_gradients,
)
from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    extract_module_state,
    minimal_fx_tracer,
)
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    remove_parameter_gradient_markers_pass,
)
from torchtitan.experiments.tpu.graph_trainer import layer_roll, scan_layers as sl
from torchtitan.experiments.tpu.graph_trainer.config import (
    apply_tpu_graph_trainer_model_transforms,
)
from torchtitan.experiments.tpu.graph_trainer.qwen3 import (
    model_registry as tpu_qwen3_graph_registry,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_backend_pass import (
    construct_tpu_transform_passes,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.experiments.tpu.qwen3.config_registry import qwen3_8b

DIM = 8


class _Block(nn.Module):
    def __init__(self, hidden: int = 2 * DIM):
        super().__init__()
        self.norm = nn.Parameter(torch.ones(DIM))
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.fc1 = nn.Linear(DIM, hidden)
        self.fc2 = nn.Linear(hidden, DIM, bias=False)

    def forward(self, x):
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.norm
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        x = x + torch.softmax(q @ k.transpose(-1, -2), dim=-1) @ v
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _Model(nn.Module):
    def __init__(self, hidden: list[int]):
        super().__init__()
        self.emb = nn.Linear(DIM, DIM)
        self.layers = nn.ModuleDict({str(i): _Block(h) for i, h in enumerate(hidden)})
        self.out = nn.Linear(DIM, DIM)

    def forward(self, x):
        h = self.emb(x)
        for layer in self.layers.values():
            h = layer(h)
        return self.out(h)


def _model(hidden=(2 * DIM,) * 4) -> _Model:
    torch.manual_seed(0)
    return _Model(list(hidden)).double()


def _trace(model: nn.Module, x: torch.Tensor):
    """The joint fw+bw graph of one step, as the graph trainer traces it."""
    # The graph trainer labels every module's ops; the gradient rule in
    # tag_regions relies on non-layer backward ops carrying their label.
    annotate_module_fqns(model)

    def step(x):
        loss = model(x).square().mean()
        return loss, list(compute_parameter_gradients(loss, list(model.named_parameters())))

    traced = minimal_fx_tracer(step, module=model)(x)
    gm = remove_parameter_gradient_markers_pass(traced.gm, traced.example_inputs)
    flat = [t.detach() for t in extract_module_state(model).values()] + [x]
    return gm, traced.example_inputs, flat


def _run(gm, flat) -> list[torch.Tensor]:
    with torch.no_grad():
        return [o for o in gm(*flat) if isinstance(o, torch.Tensor)]


def _num_scans(gm) -> int:
    return len(gm.graph.find_nodes(op="call_function", target=torch.ops.higher_order.scan))


class ScanLayersTest(absltest.TestCase):
    def test_parameters_names_and_eager_output_do_not_change(self):
        model = _model()
        x = torch.randn(2, 4, DIM, dtype=torch.float64)
        names, keys, expected = (
            [n for n, _ in model.named_parameters()], list(model.state_dict()), model(x))
        sl.scan_layers(model.layers)
        self.assertEqual([n for n, _ in model.named_parameters()], names)
        self.assertEqual(list(model.state_dict()), keys)
        self.assertTrue(torch.equal(model(x), expected))
        self.assertEqual([layer._scan_layer for layer in model.layers.values()], [0, 1, 2, 3])

    def test_refuses_layers_that_differ_and_names_the_field(self):
        model = _model((2 * DIM, 3 * DIM, 2 * DIM, 2 * DIM))
        with self.assertRaisesRegex(ValueError, "layer 1 differs from layer 0 in parameter and buffer shapes"):
            sl.scan_layers(model.layers)

    def test_refuses_a_hook_on_one_layer_only(self):
        model = _model()
        model.layers["2"].register_forward_hook(lambda mod, args, out: out)
        with self.assertRaisesRegex(ValueError, "layer 2 differs from layer 0 in hooks"):
            sl.scan_layers(model.layers)

    def test_refuses_a_shared_buffer_that_may_differ(self):
        def model(scales, caches):
            m = _model()
            for layer, scale, cache in zip(m.layers.values(), scales, caches):
                layer.rope = nn.Module()
                layer.rope.config = {"theta": scale}  # stands in for RoPE.config
                layer.rope.register_buffer("cache", cache)
            return m

        same = [torch.ones(3)] * 4
        sl.scan_layers(model([1.0] * 4, same).layers, shared_buffers=("rope.cache",))
        for scales, caches in (([1.0, 2.0, 1.0, 1.0], same),
                               ([1.0] * 4, [torch.ones(3), torch.zeros(3), torch.ones(3), torch.ones(3)])):
            with self.assertRaisesRegex(ValueError, "shared buffer rope.cache of layer 1"):
                sl.scan_layers(model(scales, caches).layers, shared_buffers=("rope.cache",))

    def test_tags_every_layer_op_in_the_trace(self):
        model = _model()
        sl.scan_layers(model.layers)
        gm, _, _ = _trace(model, torch.randn(2, 4, DIM, dtype=torch.float64))
        regions = sl.tag_regions(gm)
        self.assertEqual(sorted(regions), [(i, r) for i in range(4) for r in ("bw", "fw")])
        self.assertEqual(len({len(regions[(i, "fw")]) for i in range(4)}), 1)
        self.assertEqual(len({len(regions[(i, "bw")]) for i in range(4)}), 1)


class LayerRollTest(absltest.TestCase):
    def _check_roll(self, hidden, period, units):
        x = torch.randn(2, 4, DIM, dtype=torch.float64)
        unrolled, _, flat = _trace(_model(hidden), x)
        model = _model(hidden)
        sl.scan_layers(model.layers, period=period)
        gm, example_inputs, flat_tagged = _trace(model, x)
        rolled = sl.roll_scan_layers(gm, example_inputs, period=period, cpu=True)
        self.assertEqual(rolled.meta["layer_roll"], {"rolled": units, "units": units})
        self.assertEqual(_num_scans(rolled), 2)
        for a, b in zip(_run(unrolled, flat), _run(rolled, flat_tagged), strict=True):
            torch.testing.assert_close(b, a, rtol=0, atol=1e-12)

    def test_rolled_step_matches_the_unrolled_step(self):
        self._check_roll((2 * DIM,) * 4, period=1, units=4)

    def test_period_rolls_repeating_groups_of_layers(self):
        self._check_roll((2 * DIM, 4 * DIM) * 2, period=2, units=2)

    def test_tpu_path_marks_only_the_backward_loop(self):
        # cpu=False is the torch_tpu form: the bw body runs in reverse by
        # annotation. The passes after the roll find the bw loop by the flag.
        model = _model((2 * DIM,) * 3)
        sl.scan_layers(model.layers)
        gm, example_inputs, _ = _trace(model, torch.randn(2, 4, DIM, dtype=torch.float64))
        rolled = layer_roll.roll(gm, example_inputs, sl.tag_regions(gm), cpu=False)
        scans = rolled.graph.find_nodes(op="call_function", target=torch.ops.higher_order.scan)
        self.assertEqual([bool(n.meta.get("autograd_backward")) for n in scans], [False, True])
        reversed_body = [any((b.meta.get("custom") or {}).get(layer_roll.SCAN_REVERSE_ANNOTATION)
                             for b in getattr(rolled, n.args[0].target).graph.nodes) for n in scans]
        self.assertEqual(reversed_body, [False, True])

    def test_layers_that_cannot_roll_train_unrolled(self):
        model = _model()
        sl.scan_layers(model.layers)
        model.layers["2"]._scan_layer = 1  # layers 1 and 2 now share a tag
        gm, example_inputs, flat = _trace(model, torch.randn(2, 4, DIM, dtype=torch.float64))
        expected = _run(gm, flat)
        out = sl.roll_scan_layers(gm, example_inputs, cpu=True)
        self.assertIs(out, gm)
        self.assertEqual(out.meta["layer_roll"]["rolled"], 0)
        self.assertEqual(_num_scans(out), 0)
        for a, b in zip(expected, _run(out, flat), strict=True):
            self.assertTrue(torch.equal(a, b))


    def test_a_run_that_needs_the_loop_raises_instead(self):
        model = _model()
        sl.scan_layers(model.layers)
        model.layers["2"]._scan_layer = 1
        gm, example_inputs, _ = _trace(model, torch.randn(2, 4, DIM, dtype=torch.float64))
        with self.assertRaisesRegex(RuntimeError, "could not roll the layers and ZeRO-3"):
            sl.roll_scan_layers(gm, example_inputs, required="ZeRO-3", cpu=True)

    def test_outputs_must_sit_at_the_same_positions(self):
        """Same ops and output count, but layer 1 exposes a different node."""

        def f(x, w):
            exposed, h = [], x
            for i in range(3):
                a = h * w
                b = a.sin()
                h = b + 1
                exposed.append(b if i == 1 else a)
            return h, *exposed

        gm = torch.fx.symbolic_trace(f)
        ops = [n for n in gm.graph.nodes if n.op in ("call_function", "call_method")]
        forms = [layer_roll._canon(ops[3 * i:3 * i + 3], gm) for i in range(3)]
        self.assertEqual({len(outputs) for _, _, outputs in forms}, {2})
        self.assertEqual(forms[0][0], forms[2][0])
        self.assertNotEqual(forms[0][0], forms[1][0])


    def test_inplace_all_reduce_of_a_region_input_is_refused(self):
        """The body returns c10d.allreduce_'s result as a new value, so an
        in-place update of a tensor from outside the region would be lost."""
        import torch.distributed as dist
        from torch.fx.experimental.proxy_tensor import make_fx

        if not dist.is_initialized():
            dist.init_process_group("gloo", init_method="tcp://localhost:29517", world_size=1, rank=0)

        def f(x):
            c = x * 2
            dist.all_reduce(c)
            return c + 1

        gm = make_fx(f)(torch.ones(4))
        ops = [n for n in gm.graph.nodes if n.op == "call_function"]
        reduce_at = next(j for j, n in enumerate(ops) if n.target is torch.ops.c10d.allreduce_.default)
        region = ops[reduce_at:]  # `c = x * 2` stays outside
        _, inputs, outputs = layer_roll._canon(region, gm)
        with self.assertRaisesRegex(RuntimeError, "cannot rewrite c10d.allreduce_"):
            layer_roll._build_body(gm, region, inputs, outputs, [], layer_roll._SourceMeta(), False)


class ScanLayersConfigTest(absltest.TestCase):
    def _graph_config(self, **compile_options):
        config = TpuGraphTrainer.Config.from_tpu_trainer_config(qwen3_8b(), tpu_qwen3_graph_registry)
        for k, v in compile_options.items():
            setattr(config.compile, k, v)
        return config

    def test_tags_the_layers_in_parallelize(self):
        config = self._graph_config(scan_layers=True)
        original = config.model_spec.parallelize_fn
        apply_tpu_graph_trainer_model_transforms(config)
        self.assertIsNot(config.model_spec.parallelize_fn, original)

    def test_allows_zero3(self):
        config = self._graph_config(scan_layers=True)
        config.parallelism.fsdp_reshard_after_forward = "always"
        apply_tpu_graph_trainer_model_transforms(config)

    def test_refuses_options_it_does_not_support(self):
        for option, value in (("use_scan_layers", True), ("fsdp_barrier_policy", "prefetch")):
            config = self._graph_config(scan_layers=True, enable_remat_barriers=True,
                                        memory_policy="full", **{option: value})
            with self.subTest(option), self.assertRaisesRegex(ValueError, f"scan_layers cannot be combined with compile.{option}"):
                apply_tpu_graph_trainer_model_transforms(config)

    def test_layers_that_differ_train_unrolled_unless_the_run_needs_the_loop(self):
        for reshard, raises in (("default", False), ("always", True)):
            config = self._graph_config(scan_layers=True)
            config.parallelism.fsdp_reshard_after_forward = reshard
            config.model_spec.parallelize_fn = lambda model, **kwargs: model
            apply_tpu_graph_trainer_model_transforms(config)
            model = _model((2 * DIM, 3 * DIM, 2 * DIM, 2 * DIM))
            with self.subTest(reshard):
                if raises:
                    with self.assertRaisesRegex(ValueError, "ZeRO-3"):
                        config.model_spec.parallelize_fn(model)
                else:
                    config.model_spec.parallelize_fn(model)
                    self.assertFalse(any(hasattr(m, "_scan_layer") for m in model.layers.values()))

    def test_pipeline_rolls_then_offloads(self):
        traced = SimpleNamespace(num_static_inputs=0, state_fqns=[], input_subclass_layouts={})

        def names(config):
            return [getattr(getattr(p, "func", p), "__name__", "") for p in construct_tpu_transform_passes(traced, config)]

        off = names(self._graph_config(memory_policy="full_and_scan_offload", use_scan_layers=True))
        on = names(self._graph_config(memory_policy="full_and_scan_offload", scan_layers=True))
        self.assertNotIn("roll_scan_layers", off)
        self.assertLess(on.index("tag_memory_policy_before_roll"), on.index("roll_scan_layers"))
        self.assertEqual(on.index("_offload_after_roll"), len(on) - 1)


if __name__ == "__main__":
    absltest.main()
