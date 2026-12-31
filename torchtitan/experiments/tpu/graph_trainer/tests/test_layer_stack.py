"""Stacking a decoder's layer weights must change storage and nothing else.

Every check here is against an unstacked model built the same way, because the
failure modes are silent: a stack initialized in the wrong order trains to a
plausible loss, and a dropped view shows up only as a checkpoint that no longer
loads.
"""

import contextlib
import copy
import dataclasses
import functools
import itertools
import unittest
from unittest.mock import MagicMock, patch

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch import fx, nn
from torch._functorch import partitioners
from torch._higher_order_ops.scan import scan_op, ScanAutogradImpl
from torch.distributed.tensor import DTensor, Shard
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.components.optim.optimizer import (
    default_adamw,
    OptimizersContainer,
    register_moe_load_balancing_hook,
)
from torchtitan.config import (
    apply_overrides,
    derive,
    OverrideConfig,
    TORCH_DTYPE_MAP,
)
from torchtitan.config.configs import TrainingConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    check_layers_are_stackable,
    find_layer_period,
    LayerStack,
    LayerStackHolder,
    shard_expert_stacks,
    STACK_ATTR,
    with_tpu_stacked_layers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import ScanFSDPSpec
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import gather_slice
from torchtitan.experiments.tpu.graph_trainer import scan_fsdp

# Imported here so it is not first imported under the mocked `call_backward`
# below: it captures that method at import time.
from torchtitan.experiments.tpu.components import scan_backward_patch  # noqa: F401  pylint: disable=unused-import,g-bad-import-order
from torchtitan.experiments.tpu.components.layer_loop import tpu_model_class
from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
from torchtitan.experiments.tpu.deepseek_v32 import deepseekv32_configs as tpu_deepseekv32_configs
from torchtitan.experiments.tpu.deepseek_v32.model import IndexerLoss
from torchtitan.experiments.tpu import qwen3_5 as tpu_qwen3_5
from torchtitan.models.qwen3 import flavors as qwen3_models
from torchtitan.models.common import CosSinRoPE
from torchtitan.models.common.attention import segment_ids_from_positions
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.common.config_utils import make_aux_loss_config
from torchtitan.models.common.moe import MoELoadBalanceAuxLoss
from torchtitan.models.deepseek_v3 import build_model_config as deepseek_v3_registry
from torchtitan.models.llama3 import build_model_config as model_registry
from torchtitan.models.qwen3 import build_model_config as qwen3_registry


SEQ_LEN = 32
TOKENS = 2 * SEQ_LEN
SEED = 1234

# `scan` re-traces its body through functionalization, which has no derivative
# for `view_as_complex_copy`. The llama3 TPU recipes request this override for
# the same reason; here there is no recipe to carry it. qwen3 uses `CosSinRoPE`
# and needs nothing. Drop it once `view_as_complex_copy` has a derivative.
# https://github.com/google-pytorch/torchtitan/issues/20
_REAL_ROPE_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.real_rope"
    ".tpu_real_arithmetic_complex_rope"
)
_DISCARDED_TOKEN_COUNTER_OVERRIDE = (
    "torchtitan.experiments.tpu.overrides.discarded_token_counter"
    ".tpu_discarded_token_counter"
)


def _layer_loop(config):
    """The unstacked arm: the same model class, without the stacking."""
    return derive(config, tpu_model_class(type(config)).Config)


def _config(registry=model_registry):
    """A debug model, shortened to ``TOKENS`` so the RoPE cache stays small.

    Stock and unconverted; ``_build`` applies the rewrite. Every arm gets one,
    so that stacking is the only difference between them: a stock ``Decoder``
    loops over its layers directly and would ignore the stacks entirely.
    """
    config = registry("debugmodel", attn_backend="sdpa")
    for layer in config.layers:
        layer.attention.rope = dataclasses.replace(
            layer.attention.rope, max_context_length=TOKENS
        )
    if registry is model_registry:
        apply_overrides(OverrideConfig(imports=[_REAL_ROPE_OVERRIDE]), config)
    return config


def _moe_config(num_experts: int):
    """A 2-layer qwen3 MoE with ``num_experts`` experts, stackable.

    Few experts, so that a small mesh already exceeds them and ``flatten_for``
    has something to flatten. Load balancing is off as in the scan recipes,
    and weight tying is off for the reason ``TestQwen3._build`` gives.
    """
    config = dataclasses.replace(
        _config(qwen3_registry), enable_weight_tying=False
    )
    config.layers = qwen3_models._build_qwen3_moe_layers(  # pylint: disable=protected-access
        n_layers=2,
        dim=config.dim,
        n_heads=16,
        n_kv_heads=8,
        head_dim=128,
        moe_hidden_dim=768,
        num_experts=num_experts,
        top_k=2,
        load_balance_coeff=None,
        attn_backend="sdpa",
        rope=CosSinRoPE.Config(
            dim=128, max_context_length=SEQ_LEN, theta=1000000.0
        ),
    )
    return config


def _hybrid_config():
    """The debug model with every third layer's MLP half as wide: period 3.

    Six layers, so two periods; stands in for hybrid models such as Qwen3.5,
    whose GatedDeltaNet and attention layers have different weights.
    """
    config = _config()
    config.layers = [copy.deepcopy(layer) for layer in config.layers]
    for i in (2, 5):
        ff = config.layers[i].feed_forward
        hidden = ff.w2.in_features // 2
        # w13 has num_linears=2, so out_features is the per-projection size.
        ff.w13.out_features = hidden
        ff.w2.in_features = hidden
    return config


def _reads_only_tangents(node: fx.Node) -> bool:
    """Whether every graph input ``node`` depends on is an incoming gradient."""
    inputs, seen, todo = set(), set(), [node]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        if n.op == "placeholder":
            inputs.add(n.name)
        todo.extend(n.all_input_nodes)
    return bool(inputs) and all(name.startswith("tangents") for name in inputs)


def _record_padding_masks(model) -> list:
    """Records the ``padding_mask`` keyword every layer call of ``model`` gets."""
    seen = []

    def record(module, args, kwargs):
        del module, args
        seen.append(kwargs.get("padding_mask"))

    for layer in model.layers.values():
        layer.register_forward_pre_hook(record, with_kwargs=True)
    return seen


def _build(
    *,
    stacked: bool,
    scan: bool = False,
    param_dtype: str = "float32",
    config=None,
    device: str | torch.device = "cpu",
    world_size: int = 1,
    flatten: bool = False,
    segment_lengths: tuple[int, ...] = (),
    reduce_dtype: str = "float32",
    save_regions: tuple[str, ...] = (),
    deferred_grad_reduce: tuple[str, ...] = (),
    shard_dims: dict[str, int] | None = None,
):
    """Build a model the way the trainer does: convert, build, parallelize, init.

    ``stacked``/``scan`` pick the converter, exactly as
    ``apply_tpu_graph_trainer_model_transforms`` does -- the model arrives
    from ``build()`` already stacked, and ``apply_simple_fsdp`` is given the same
    arguments in every arm.

    ``device`` and ``world_size`` exist for ``test_layer_stack_distributed``,
    which builds the same two models on a real mesh.

    ``flatten`` runs the stack half of ``configure_qwen_simple_fsdp_shard_dims``
    before sharding, and the ``build_split_meshes`` both Qwen3 parallelize
    paths run right after it.

    ``segment_lengths``, ``save_regions`` and ``deferred_grad_reduce`` are
    passed to the stacking converter, see ``with_tpu_stacked_layers``.

    ``shard_dims`` maps a stack's key (``moe__routed_experts__w13__weight``) to
    the axis SimpleFSDP shards it on, in place of the holder's default.
    """
    parallelism_context = ParallelismContext(
        dp_replicate=1,
        dp_shard=world_size,
        cp=1,
        tp=1,
        pp=1,
        ep=1,
        world_size=world_size,
    )
    training = TrainingConfig(
        mixed_precision_param=param_dtype, mixed_precision_reduce=reduce_dtype
    )
    if stacked or scan:
        convert = functools.partial(
            with_tpu_stacked_layers,
            use_scan=scan,
            segment_lengths=segment_lengths,
            save_regions=save_regions,
            deferred_grad_reduce=deferred_grad_reduce,
        )
    else:
        convert = _layer_loop
    with torch.device("meta"):
        model = convert(config or _config()).build()
    holders = [m for m in model.modules() if hasattr(m, "flatten_for")]
    if flatten:
        for holder in holders:
            holder.flatten_for(world_size)
            holder._fsdp_shard_dim = holder.plan_shard_dims(world_size)  # pylint: disable=protected-access
    for holder in holders:
        for key, dim in (shard_dims or {}).items():
            if key in holder._parameters:  # pylint: disable=protected-access
                holder._fsdp_shard_dim[key] = dim  # pylint: disable=protected-access
    model = apply_simple_fsdp(
        model,
        parallelism_context=parallelism_context,
        training=training,
    )
    if flatten:
        # Creates process groups, so every rank runs it, before anything
        # (here `init_weights`) views a flattened layer.
        for holder in holders:
            holder.build_split_meshes()
    # `to_empty` leaves garbage, and `init_weights` does not necessarily write
    # every parameter (qwen3's `tok_embeddings`, with tying off). Garbage is
    # sometimes NaN, and NaN fails `assert_close` at any tolerance, so zero
    # everything first and let `init_weights` overwrite what it owns.
    model.to_empty(device=device)
    with torch.no_grad():
        for t in itertools.chain(model.parameters(), model.buffers()):
            t.zero_()
    torch.manual_seed(SEED)
    model.init_weights()
    return model


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestLayerStack(unittest.TestCase):
    def setUp(self):
        # Same reason as `TestQwen3.setUp`: a scan body of a different shape
        # traced earlier in the process leaves an unbacked symbol behind.
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12377",
                world_size=1,
                rank=0,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_scan_build_skips_tpu_autocast(self):
        """A scanned model makes `scan` fall through TorchTPU's autocast key."""
        key = torch._C.DispatchKey.AutocastPrivateUse1
        saved = scan_op.non_fallthrough_keys
        scan_op.non_fallthrough_keys = saved.add(key)  # PyTorch's default
        try:
            _build(stacked=True, scan=True)
            self.assertFalse(scan_op.non_fallthrough_keys.has(key))
        finally:
            scan_op.non_fallthrough_keys = saved

    def test_state_dict_is_identical(self):
        """Checkpoints stay in the unrolled format, down to the bits.

        This is the check that an existing 70B checkpoint still loads.
        """
        plain = _build(stacked=False).state_dict()
        stacked = _build(stacked=True).state_dict()

        self.assertEqual(set(stacked), set(plain))
        for key, want in plain.items():
            torch.testing.assert_close(
                stacked[key].to_local(), want.to_local(), rtol=0, atol=0, msg=key
            )

    def test_init_differs_per_row(self):
        """Every layer's row is different.

        llama3 scales each layer's init by its depth. Initializing the stack in
        the wrong order -- or initializing one row and broadcasting it -- gives a
        model that still trains, so compare the rows against each other.
        """
        model = _build(stacked=True)
        state = model.state_dict()
        rows = [
            state[f"layers.{i}.attention.wo.weight"] for i in range(len(model.layers))
        ]
        for i in range(1, len(rows)):
            self.assertFalse(
                torch.equal(rows[0].to_local(), rows[i].to_local()),
                f"layer {i} was initialized identically to layer 0",
            )

    def test_module_tree_is_unchanged(self):
        """All n layer modules stay registered, so tree walkers still find them.

        The splash-attention patcher matches on class name over
        ``model.modules()``, activation checkpointing parses layer numbers out
        of FQNs, and the device move visits every module. None of them are
        touched by this change, and this is why.
        """
        plain = dict(_build(stacked=False).named_modules())
        stacked = dict(_build(stacked=True).named_modules())

        self.assertEqual(set(stacked) - set(plain), {STACK_ATTR})
        self.assertEqual(set(plain) - set(stacked), set())

    def test_each_weight_is_a_parameter_exactly_once(self):
        """Otherwise the optimizer applies every layer gradient twice.

        The row views exist only while ``init_states`` runs. If they are left
        registered, ``model.parameters()`` yields each weight both as a row and
        inside its stack.
        """
        model = _build(stacked=True)
        params = list(model.parameters())
        self.assertEqual(len({id(p) for p in params}), len(params))

        # The layer modules keep no parameters of their own, and the holder holds
        # nothing but the stacks -- one per parameter of a single layer.
        self.assertEqual(list(model.layers.parameters()), [])
        holder = getattr(model, STACK_ATTR)
        plain_layer = dict(_build(stacked=False).layers["0"].named_parameters())
        self.assertEqual(
            len(dict(holder.named_parameters(recurse=False))), len(plain_layer)
        )
        self.assertEqual(
            len(list(holder.parameters(recurse=False))), len(list(holder.parameters()))
        )

    def test_stacks_are_sharded_off_the_layer_axis(self):
        """Sharding dim 0 would split one layer's weight across ranks.

        It would also silently fall back to ``Replicate`` whenever ``n_layers``
        is below the mesh size, which is the usual case -- so pin the dim.
        """
        holder = getattr(_build(stacked=True), STACK_ATTR)
        for name, stack in holder.named_parameters(recurse=False):
            expected_dim = 2 if "__w13__" in name else 1
            self.assertEqual(stack.placements, (Shard(expected_dim),), name)

    def test_forward_matches_unrolled(self):
        model = _build(stacked=False)
        stacked = _build(stacked=True)
        tokens = torch.randint(0, model.config.vocab_size, (TOKENS,))

        torch.testing.assert_close(
            stacked(tokens), model(tokens), rtol=0, atol=0
        )

    def test_scan_forward_matches_the_loop(self):
        plain = _build(stacked=False)
        scanned = _build(stacked=True, scan=True)
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        # Bit-exact on x86, but on arm traced scan and eager loop pick
        # different kernels and drift in the lowest bits (~1e-6).
        torch.testing.assert_close(
            scanned(tokens), plain(tokens), rtol=1e-5, atol=1e-6
        )

    def test_hybrid_layers_stack_by_period(self):
        """Layers that repeat with a period stack per position of the period.

        The checkpoint keeps the unrolled keys and values, and the loop and
        the scan over periods compute what the unrolled model does.
        """
        plain = _build(stacked=False, config=_hybrid_config())
        stacked = _build(stacked=True, config=_hybrid_config())
        scanned = _build(stacked=True, scan=True, config=_hybrid_config())
        self.assertEqual(stacked.layers.stacks[0].period, 3)
        self.assertEqual(stacked.layers.stacks[0].n_rows, 2)

        want = plain.state_dict()
        got = stacked.state_dict()
        self.assertEqual(set(got), set(want))
        for key, value in want.items():
            torch.testing.assert_close(
                got[key].to_local(), value.to_local(), rtol=0, atol=0, msg=key
            )

        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))
        torch.testing.assert_close(stacked(tokens), plain(tokens), rtol=0, atol=0)
        torch.testing.assert_close(
            scanned(tokens), plain(tokens), rtol=1e-5, atol=1e-6
        )

    def test_hybrid_layers_get_the_padding_mask(self):
        """Keyword inputs reach every layer of a period, as in the unrolled loop.

        The decoder passes ``padding_mask`` to its layers by keyword, and every
        batch carries one.
        """
        plain = _build(stacked=False, config=_hybrid_config())
        stacked = _build(stacked=True, config=_hybrid_config())
        scanned = _build(stacked=True, scan=True, config=_hybrid_config())
        self.assertEqual(stacked.layers.stacks[0].period, 3)
        seen = _record_padding_masks(stacked)

        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))
        padding_mask = torch.zeros(TOKENS, dtype=torch.bool)
        padding_mask[-2:] = True
        want = plain(tokens, padding_mask=padding_mask)
        torch.testing.assert_close(
            stacked(tokens, padding_mask=padding_mask), want, rtol=0, atol=0
        )
        torch.testing.assert_close(
            scanned(tokens, padding_mask=padding_mask), want, rtol=1e-5, atol=1e-6
        )
        self.assertEqual(len(seen), len(stacked.layers))
        for got in seen:
            self.assertIsNotNone(got)
            torch.testing.assert_close(got, padding_mask)

    def test_building_a_scan_refuses_without_the_backward_patch(self):
        """Failing to install is a warning; building a scan without it is not --
        that run reverses by copy and OOMs some steps later."""

        def not_the_method(self, *grad_fw_outputs):
            raise AssertionError("unreachable")

        with patch.object(ScanAutogradImpl, "call_backward", not_the_method):
            with self.assertRaises(RuntimeError):
                _build(stacked=True, scan=True)
            # ... and a model that never asked for scan is unaffected.
            _build(stacked=True)

    def test_the_body_recomputes_its_gather_in_backward(self):
        """Backward must redo each layer's weight all-gather.

        If it saved the gathered weight instead, every layer's full weight
        would stay in memory and scan would save nothing.
        """
        captured = []
        partition = partitioners.min_cut_rematerialization_partition

        def capture(joint, inputs, **kwargs):
            forward, backward = partition(joint, inputs, **kwargs)
            captured.append(backward)
            return forward, backward

        model = _build(stacked=True, scan=True)
        tokens = torch.randint(0, model.config.vocab_size, (TOKENS,))
        with patch.object(
            partitioners, "min_cut_rematerialization_partition", capture
        ):
            model(tokens).sum().backward()

        self.assertTrue(captured, "the scan body was never partitioned")
        self.assertTrue(
            any("all_gather" in str(n.target) for n in captured[0].graph.nodes),
            "the body's backward reuses a saved gather instead of redoing it",
        )

    def test_saved_layer_outputs_change_no_value(self):
        """Save region ``layer_output`` moves where values come from, only.

        float64, period 3 (two periods of three layers). With the region the
        body's forward also saves the two inner layer outputs, and its backward
        recomputes less; the output and every stack gradient are bitwise those
        of the run without it.
        """
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            with patch.dict(TORCH_DTYPE_MAP, {"float64": torch.float64}):
                kw = dict(
                    stacked=True,
                    scan=True,
                    config=_hybrid_config(),
                    param_dtype="float64",
                    reduce_dtype="float64",
                )
                base = _build(**kw)
                saved = _build(**kw, save_regions=("layer_output",))
        finally:
            torch.set_default_dtype(default)
        tokens = torch.randint(0, base.config.vocab_size, (TOKENS,))
        partition = partitioners.min_cut_rematerialization_partition
        graphs, outputs = {}, {}
        for name, model in (("base", base), ("saved", saved)):
            captured = []

            def capture(joint, inputs, captured=captured, **kwargs):
                captured.append(partition(joint, inputs, **kwargs))
                return captured[-1]

            torch._dynamo.reset()
            with patch.object(
                partitioners, "min_cut_rematerialization_partition", capture
            ):
                outputs[name] = model(tokens)
                outputs[name].sum().backward()
            self.assertTrue(captured, f"{name}: the body was never partitioned")
            graphs[name] = captured[0]

        torch.testing.assert_close(outputs["saved"], outputs["base"], rtol=0, atol=0)
        want = getattr(base, STACK_ATTR)._parameters
        for key, param in getattr(saved, STACK_ATTR)._parameters.items():
            self.assertEqual(param.grad.dtype, torch.float64, key)
            torch.testing.assert_close(
                param.grad.to_local(),
                want[key].grad.to_local(),
                rtol=0,
                atol=0,
                msg=key,
            )

        carry = (*outputs["base"].shape[:-1], base.config.dim)

        def saved_carries(forward):
            (out,) = forward.graph.find_nodes(op="output")
            return sum(
                isinstance(n, fx.Node)
                and tuple(n.meta["val"].shape)[-len(carry) :] == carry
                for n in out.args[0]
            )

        fw = {k: saved_carries(graphs[k][0]) for k in graphs}
        self.assertEqual(fw["saved"], fw["base"] + 2, fw)
        bw = {k: len(graphs[k][1].graph.nodes) for k in graphs}
        self.assertLess(bw["saved"], bw["base"], bw)

    def test_layer_output_needs_a_period(self):
        """One layer per body has no inner output to save: refuse at build."""
        with self.assertRaisesRegex(ValueError, "period > 1"):
            _build(stacked=True, scan=True, save_regions=("layer_output",))

    def test_deferred_grad_reduce_refuses_a_periodic_stack(self):
        """Only the period-1 scan body carries the gradient to the next step."""
        scanned = _build(
            stacked=True,
            scan=True,
            config=_hybrid_config(),
            deferred_grad_reduce=("attention.wo.weight",),
        )
        tokens = torch.randint(0, scanned.config.vocab_size, (TOKENS,))
        with self.assertRaisesRegex(ValueError, "this stack has period 3"):
            scanned(tokens)

    def test_deferred_grad_reduce_refuses_the_layer_loop(self):
        """Without scan there is no next step to carry the gradient to."""
        stacked = _build(
            stacked=True, deferred_grad_reduce=("attention.wo.weight",)
        )
        tokens = torch.randint(0, stacked.config.vocab_size, (TOKENS,))
        with self.assertRaisesRegex(ValueError, "use_scan=False"):
            stacked(tokens)

    def test_deferred_grad_reduce_refuses_an_unsharded_or_replicated_plan(self):
        """The carry is reduced by one reduce-scatter over the shard axis only.

        A replicated stack needs an all-reduce, and an HSDP stack another sum
        over its replicate axis: deferring either would reduce differently.
        """
        sharded = ScanFSDPSpec(
            group_name="fsdp",
            group=object(),
            param_dtype=None,
            reduce_dtype=None,
            sharded=True,
        )
        # Accepted, so each refusal below is down to the one field it changes.
        scan_fsdp.check_grad_reduce_deferrable("w", sharded)
        refused = {
            "no plan": None,
            "replicated": dataclasses.replace(sharded, sharded=False),
            "hsdp": dataclasses.replace(
                sharded,
                replicate_group_name="dp_replicate",
                replicate_group=object(),
            ),
        }
        for case, spec in refused.items():
            with self.subTest(case), self.assertRaisesRegex(
                ValueError, "sharded over one axis, with no replicate axis"
            ):
                scan_fsdp.check_grad_reduce_deferrable("w", spec)

    def test_scan_gradients_match_the_loop(self):
        """Per layer, because a severed carry chain keeps the loss exact.

        If the scan's init carry does not carry a gradient, the inter-layer
        chain is cut: the loss is unchanged, no error is raised, and only the
        layer at one end of the stack is visibly wrong.
        """
        plain = _build(stacked=False)
        scanned = _build(stacked=True, scan=True)
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        for model in (plain, scanned):
            model(tokens).sum().backward()

        # `_parameters`, not `get_parameter`: after SimpleFSDP the attribute
        # returns the gathered tensor, which has no `.grad`.
        stacks = getattr(scanned, STACK_ATTR)._parameters
        for i, layer in enumerate(plain.layers.values()):
            for name, param in layer.named_parameters():
                stack = stacks[name.replace(".", "__")]
                torch.testing.assert_close(
                    stack.grad[i].to_local(),
                    param.grad.to_local(),
                    rtol=1e-5,
                    atol=5e-5,
                    msg=f"layers.{i}.{name}",
                )

    def test_the_body_gathers_in_the_compute_dtype(self):
        """The gather is also the cast, exactly as SimpleFSDP's is.

        The stacks are stored in fp32 and the layers run in bf16; unrolled,
        SimpleFSDP's parametrization casts as it gathers. If the in-body gather
        skipped that, the scanned model would run its layers in fp32 -- slower,
        more memory, and numerically *closer* to the reference, so a loss
        comparison would not catch it.
        """
        model = _build(stacked=True, scan=True, param_dtype="bfloat16")
        # The plan is read off the installed container, so it is the one the
        # body will use. The body itself cannot be instrumented: dynamo rejects
        # any side effect inside a HOP.
        (stack,) = model.layers.stacks
        # Nothing to inspect until a forward has run, since the plan is read
        # off the sharded stacks. Asserted rather than assumed: a plan built at
        # construction would read meta tensors, find nothing sharded, and run
        # each layer on this rank's slice.
        self.assertFalse(stack.fsdp_plan, "the plan was built before a forward")
        model(torch.randint(0, model.config.vocab_size, (TOKENS,)))
        self.assertTrue(stack.fsdp_plan, "no gather plan was installed")

        holder = getattr(model, STACK_ATTR)
        for name, spec in stack.fsdp_plan.items():
            param = holder._parameters[name]
            local = param.to_local() if isinstance(param, DTensor) else param
            gathered = funcol.wait_tensor(gather_slice(local[0], spec))
            self.assertEqual(gathered.dtype, torch.bfloat16, name)
            # ... and the stored weight is untouched, so the optimizer still
            # steps in fp32.
            self.assertEqual(param.dtype, torch.float32, name)

    def test_the_optimizer_sees_each_stack_once(self):
        """Param groups are built from ``named_parameters``, which the stacks change.

        Under the default catch-all pattern the assignment must still be exactly
        the stacks plus the non-layer weights, each once. Compared by identity:
        the row views and the stacks share storage, so a name- or value-based
        check would not notice the optimizer stepping a view.
        """
        model = _build(stacked=True)
        optimizers = OptimizersContainer(default_adamw(), model_parts=[model])

        assigned = [
            p
            for opt in optimizers
            for group in opt.param_groups
            for p in group["params"]
        ]
        self.assertEqual(len({id(p) for p in assigned}), len(assigned))
        self.assertEqual(
            {id(p) for p in assigned}, {id(p) for p in model.parameters()}
        )
        holder = getattr(model, STACK_ATTR)
        self.assertTrue(
            {id(p) for p in holder.parameters()} <= {id(p) for p in assigned}
        )

    def test_loads_an_unrolled_checkpoint(self):
        """A checkpoint written by the unrolled model loads into the stacked one."""
        plain = _build(stacked=False)
        stacked = _build(stacked=True)
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        # Perturb the source so a no-op load cannot pass.
        with torch.no_grad():
            for p in plain.parameters():
                p.add_(torch.randn_like(p))
        checkpoint = copy.deepcopy(plain.state_dict())

        stacked.load_state_dict(checkpoint)
        torch.testing.assert_close(stacked(tokens), plain(tokens), rtol=0, atol=0)

    def test_refuses_load_state_dict_with_assign(self):
        """``assign=True`` would load into a tensor the stack never sees.

        It replaces the per-layer view instead of writing through it, so the
        stack keeps its old values and the loaded ones are dropped with the
        views. Silently wrong weights, so it has to raise.
        """
        stacked = _build(stacked=True)
        checkpoint = copy.deepcopy(_build(stacked=False).state_dict())

        with self.assertRaisesRegex(RuntimeError, "assign=True"):
            stacked.load_state_dict(checkpoint, assign=True)

    def test_plan_shard_dims_prefers_8_row_tile_aligned_axis_for_2d_weights(self):
        """For 3-D stacks (2-D per-layer weights), prefer an axis whose per-rank
        shard size is a multiple of 8 (TPU MXU row tile) to avoid `_fold_rows`."""
        holder = LayerStackHolder()
        with torch.device("meta"):
            # Llama3-405B at 2048 ranks: w1 [126, 53248, 16384] has 26 rows/rank
            # on dim 1 (not % 8) vs 8 cols/rank on dim 2 (% 8 == 0) -> Shard(2).
            holder.register_parameter(
                "w1", nn.Parameter(torch.empty(2, 53248, 16384))
            )
            # wqkv [126, 18432, 16384] has 9 rows/rank on dim 1 vs 8 on dim 2 -> Shard(2).
            holder.register_parameter(
                "wqkv", nn.Parameter(torch.empty(2, 18432, 16384))
            )
            # w2 [126, 16384, 53248] has 8 rows/rank on dim 1 (% 8 == 0) -> Shard(1).
            holder.register_parameter(
                "w2", nn.Parameter(torch.empty(2, 16384, 53248))
            )
            # 4-D MoE stack [2, 128, 1536, 4096] at 128 ranks keeps dim 1 (num_experts).
            holder.register_parameter(
                "experts_w1", nn.Parameter(torch.empty(2, 128, 1536, 4096))
            )

        self.assertEqual(
            holder.plan_shard_dims(2048),
            {"w1": 2, "wqkv": 2, "w2": 1, "experts_w1": 3},
        )
        self.assertEqual(
            holder.plan_shard_dims(128)["experts_w1"],
            1,
        )

    def test_shard_expert_stacks_raises_when_ep_finds_no_expert_stacks(self):
        """EP > 1 on a stacked model without routed-expert stacks must fail loudly."""
        with torch.device("meta"):
            model = with_tpu_stacked_layers(_config(), use_scan=False).build()
        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=2,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=2,
        )
        training = TrainingConfig(
            mixed_precision_param="float32", mixed_precision_reduce="float32"
        )
        with self.assertRaisesRegex(ValueError, "moe\\.routed_experts\\."):
            shard_expert_stacks(
                model, parallelism_context=parallelism_context, training=training
            )


def _toy_layer(dim=4, extra=None, out=None, cache=None, frozen=False):
    layer = nn.Module()
    layer.wq = nn.Linear(dim, out if out is not None else dim, bias=False)
    layer.wq.weight.requires_grad_(not frozen)
    if extra is not None:
        layer.wextra = nn.Linear(dim, extra, bias=False)
    if cache is not None:
        layer.register_buffer("cache", torch.as_tensor(cache))
    return layer


def _toy_layers(*mods):
    return nn.ModuleDict({str(i): m for i, m in enumerate(mods)})


# The first `_MIXED_FIRST_LAYERS` layers of `_mixed_config` get a narrower FFN,
# like DeepSeek-V3's dense layers ahead of its MoE layers: two runs of layers
# that cannot share one stack.
_MIXED_FIRST_LAYERS = 2
_MIXED_HIDDEN_DIM = 512


def _mixed_config():
    """The llama3 debug model, with a narrower FFN in its first layers."""
    config = _config()
    for layer in config.layers[:_MIXED_FIRST_LAYERS]:
        ffn = layer.feed_forward
        layer.feed_forward = dataclasses.replace(
            ffn,
            # w13 has num_linears=2, so out_features is the per-projection size.
            w13=dataclasses.replace(ffn.w13, out_features=_MIXED_HIDDEN_DIM),
            w2=dataclasses.replace(ffn.w2, in_features=_MIXED_HIDDEN_DIM),
        )
    return config


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestSegments(unittest.TestCase):
    """Layers in runs of different shapes: one stack and one scan per run.

    Compared against the unstacked model, as in ``TestLayerStack``: a run
    stacked from the wrong layers, or a segment boundary that drops the carry's
    gradient, still trains to a plausible loss.
    """

    def setUp(self):
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12377",
                world_size=1,
                rank=0,
            )
        self.lengths = (
            _MIXED_FIRST_LAYERS,
            len(_mixed_config().layers) - _MIXED_FIRST_LAYERS,
        )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _build(self, **kwargs):
        return _build(config=_mixed_config(), **kwargs)

    def test_mixed_layers_without_segments_are_refused(self):
        with self.assertRaisesRegex(ValueError, "does not match layer 0"):
            self._build(stacked=True)

    def test_lengths_must_cover_every_layer(self):
        for lengths in ((_MIXED_FIRST_LAYERS,), (0, *self.lengths)):
            with self.subTest(lengths):
                with self.assertRaisesRegex(ValueError, "add up to"):
                    self._build(stacked=True, segment_lengths=lengths)

    def test_one_holder_per_segment_and_identical_state_dict(self):
        plain = self._build(stacked=False)
        stacked = self._build(stacked=True, segment_lengths=self.lengths)

        self.assertEqual(
            set(dict(stacked.named_modules())) - set(dict(plain.named_modules())),
            {f"{STACK_ATTR}_0", f"{STACK_ATTR}_1"},
        )
        want, got = plain.state_dict(), stacked.state_dict()
        self.assertEqual(set(got), set(want))
        for key in want:
            torch.testing.assert_close(
                got[key].to_local(), want[key].to_local(), rtol=0, atol=0, msg=key
            )

    def test_scan_matches_the_loop(self):
        """Loss and every layer's weight gradients, across the segment boundary."""
        plain = self._build(stacked=False)
        scanned = self._build(stacked=True, scan=True, segment_lengths=self.lengths)
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        losses = [model(tokens).sum() for model in (plain, scanned)]
        # Tolerances as in `TestLayerStack`: traced scan and the eager loop may
        # pick different kernels and drift in the lowest bits.
        torch.testing.assert_close(losses[1], losses[0], rtol=1e-5, atol=1e-6)
        for loss in losses:
            loss.backward()

        keys = list(plain.layers.keys())
        holders = [getattr(scanned, f"{STACK_ATTR}_{i}") for i in range(2)]
        rows = [(holders[0], i) for i in range(self.lengths[0])] + [
            (holders[1], i) for i in range(self.lengths[1])
        ]
        for key, (holder, row) in zip(keys, rows):
            for name, param in plain.layers[key].named_parameters():
                # `_parameters`: after SimpleFSDP the attribute is the gathered
                # tensor, which has no `.grad`.
                stack = holder._parameters[name.replace(".", "__")]
                torch.testing.assert_close(
                    stack.grad[row].to_local(),
                    param.grad.to_local(),
                    rtol=1e-5,
                    atol=5e-5,
                    msg=f"layers.{key}.{name}",
                )


class TestStackable(unittest.TestCase):
    """Every rejection here would otherwise be a silently wrong run.

    A layer that does not match layer 0 still trains: its weights are cast into
    layer 0's stack, or it runs with layer 0's buffers. So each case checks the
    message names the layer and the thing that differs.
    """

    def test_find_layer_period(self):
        a, b, c = _toy_layer(), _toy_layer(extra=2), _toy_layer(out=3)
        same = [_toy_layer() for _ in range(4)]
        self.assertEqual(find_layer_period(_toy_layers(*same)), 1)
        pattern = [_toy_layer(), _toy_layer(), _toy_layer(extra=2)] * 2
        self.assertEqual(find_layer_period(_toy_layers(*pattern)), 3)
        # No repeat: every layer is its own position.
        self.assertEqual(find_layer_period(_toy_layers(a, b, a, c)), 4)

    def test_period_stackable_checks_each_position(self):
        pattern = [_toy_layer(), _toy_layer(extra=2)] * 2
        check_layers_are_stackable(_toy_layers(*pattern), period=2)
        with self.assertRaisesRegex(ValueError, "layer 1 does not match layer 0"):
            check_layers_are_stackable(_toy_layers(*pattern))

    def test_non_repeating_segment_is_refused_pointing_to_segments(self):
        layers = _toy_layers(
            _toy_layer(), _toy_layer(), _toy_layer(), _toy_layer(extra=2)
        )
        stack = LayerStack(layers, LayerStackHolder())
        with self.assertRaisesRegex(
            ValueError,
            r"layer 3 does not match layer 0.*at least two repeats of the period.*scan_segment_lengths",
        ):
            stack.unregister_and_allocate()

    def test_identical_layers_are_stackable(self):
        check_layers_are_stackable(_toy_layers(*[_toy_layer() for _ in range(3)]))
        check_layers_are_stackable(
            _toy_layers(_toy_layer(cache=[1.0]), _toy_layer(cache=[1.0]))
        )

    def test_a_differing_parameter_set_names_the_layer_and_the_parameter(self):
        # Both directions -- extra and missing.
        for label, layers in (
            (
                "extra",
                _toy_layers(_toy_layer(), _toy_layer(extra=8), _toy_layer(extra=16)),
            ),
            ("missing", _toy_layers(_toy_layer(extra=8), _toy_layer(), _toy_layer())),
        ):
            with self.subTest(label):
                with self.assertRaises(ValueError) as caught:
                    check_layers_are_stackable(layers)
                self.assertIn("layer 1", str(caught.exception))
                self.assertIn("wextra.weight", str(caught.exception))

    def test_a_same_named_parameter_shows_what_differs(self):
        # Dtype and requires_grad are the quiet ones: the stack is allocated
        # from layer 0, so a layer that disagrees is folded into it in silence.
        odd_dtype = _toy_layer()
        odd_dtype.wq.to(torch.float64)
        for expected, layers in (
            (["(4, 4)", "(6, 4)"], _toy_layers(_toy_layer(), _toy_layer(out=6))),
            (["float64"], _toy_layers(_toy_layer(), odd_dtype)),
            (["False"], _toy_layers(_toy_layer(), _toy_layer(frozen=True))),
        ):
            with self.subTest(expected):
                with self.assertRaises(ValueError) as caught:
                    check_layers_are_stackable(layers)
                message = str(caught.exception)
                self.assertIn("wq.weight", message)
                for fragment in expected:
                    self.assertIn(fragment, message)

    def test_a_differing_buffer_is_rejected(self):
        # Same name, shape and dtype: nothing structural to notice, and every
        # layer would run with layer 0's value.
        for label, layers in (
            ("values", _toy_layers(_toy_layer(cache=[1.0]), _toy_layer(cache=[2.0]))),
            ("absent", _toy_layers(_toy_layer(cache=[1.0]), _toy_layer())),
        ):
            with self.subTest(label):
                with self.assertRaises(ValueError) as caught:
                    check_layers_are_stackable(layers)
                message = str(caught.exception)
                self.assertIn("layer 1", message)
                self.assertIn("cache", message)

    def test_meta_buffers_are_compared_by_shape_only(self):
        # No values to compare yet; refusing here would reject every model.
        with torch.device("meta"):
            check_layers_are_stackable(
                _toy_layers(_toy_layer(cache=[1.0]), _toy_layer(cache=[2.0]))
            )

    def _moe_model(self, load_balance_coeff: float | None):
        config = qwen3_registry("debugmodel_moe", attn_backend="sdpa")
        for layer in config.layers:
            layer.moe.load_balance_coeff = load_balance_coeff
        with torch.device("meta"):
            return config.build()

    def test_moe_layers_with_load_balancing_are_stackable(self):
        """`LayerStack.run` passes each layer its own balancer buffers, so
        they may differ, unlike every other buffer."""
        layers = self._moe_model(1e-3).to_empty(device="cpu").layers
        with torch.no_grad():
            for i, layer in enumerate(layers.values()):
                # Real values, or the check skips them as meta. Every other
                # buffer equal, as it is after init.
                for buffer in layer.buffers():
                    buffer.zero_()
                layer.moe.expert_bias_E.fill_(i)
                layer.moe.router.tokens_per_expert_E.fill_(i)
        check_layers_are_stackable(layers)

    def test_moe_layers_with_load_balancing_and_a_period_are_refused(self):
        """`_run_periodic` does not pass per-layer balancer buffers."""
        with self.assertRaisesRegex(ValueError, "load balancing.*period > 1"):
            check_layers_are_stackable(self._moe_model(1e-3).layers, period=2)

    def test_moe_layers_without_load_balancing_are_stackable(self):
        """With no coefficient there is no `expert_bias_E`, and nothing reads
        `tokens_per_expert_E`, so sharing layer 0's buffers changes nothing."""
        check_layers_are_stackable(self._moe_model(None).layers)


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestQwen3(unittest.TestCase):
    """The same two properties on a second model, to pin that none of this is llama3.

    Stacking reads the layers' own parameters and never their names, so a model
    with a different attention shape, a different norm placement and its own
    RoPE should need no code. That is a claim about the implementation, and the
    only way to keep it true is to check it against something that is not
    llama3.
    """

    def setUp(self):
        # `scan` traces its body through dynamo. Tracing a *differently shaped*
        # body in the same process reuses the cached shape environment and
        # fails on an unbacked symbol. Both directions break, so both classes
        # reset.
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12378",
                world_size=1,
                rank=0,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _build(self, **kwargs):
        # Weight tying off, and not because of stacking: `init_states` re-ties
        # by assigning `lm_head.weight` to `tok_embeddings.weight`, and under
        # SimpleFSDP that attribute is a parametrization returning a plain
        # gathered tensor, which `nn.Module.__setattr__` refuses. The unrolled
        # arm fails identically, so it is a gap in this lane, not in the stack.
        #
        # With tying off nothing initializes `tok_embeddings` -- `init_states`
        # was its only writer, and `skip_param_init` skips it -- so it holds
        # whatever `to_empty` left. Hence `_pair` below, and the restriction of
        # the state-dict comparison to the decoder.
        config = dataclasses.replace(
            _config(qwen3_registry), enable_weight_tying=False
        )
        return _build(config=config, **kwargs)

    def _pair(self, **kwargs):
        """A plain model and a stacked one holding exactly its weights."""
        plain = self._build(stacked=False)
        other = self._build(**kwargs)
        other.load_state_dict(copy.deepcopy(plain.state_dict()))
        return plain, other

    def test_layer_weights_are_identical(self):
        plain = self._build(stacked=False).state_dict()
        stacked = self._build(stacked=True).state_dict()

        self.assertEqual(set(stacked), set(plain))
        layer_keys = [k for k in plain if k.startswith("layers.")]
        self.assertTrue(layer_keys)
        for key in layer_keys:
            torch.testing.assert_close(
                stacked[key].to_local(),
                plain[key].to_local(),
                rtol=0,
                atol=0,
                msg=key,
            )

    def test_scan_forward_matches_the_loop(self):
        plain, scanned = self._pair(stacked=True, scan=True)
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        # Bit-exact on x86, but on arm traced scan and eager loop pick
        # different kernels and drift in the lowest bits (~1e-6).
        torch.testing.assert_close(
            scanned(tokens), plain(tokens), rtol=1e-5, atol=1e-6
        )

    def _moe_config_with_global_batch_aux_loss(self, coeff):
        config = qwen3_registry("debugmodel_moe", attn_backend="sdpa")
        config = dataclasses.replace(config, enable_weight_tying=False)
        for layer in config.layers:
            layer.attention.rope = dataclasses.replace(
                layer.attention.rope, max_context_length=TOKENS
            )
            layer.moe.load_balance_coeff = None
            if coeff is not None:
                aux_loss = make_aux_loss_config(
                    type="batch_wise", coeff=coeff, top_k=layer.moe.router.top_k
                )
                aux_loss.global_batch_size = TOKENS // SEQ_LEN
                aux_loss.seq_len = SEQ_LEN
                layer.moe.router.aux_loss = aux_loss
        # As in the 235B scan recipe: no `tokens_per_expert_E` write either.
        apply_overrides(
            OverrideConfig(imports=[_DISCARDED_TOKEN_COUNTER_OVERRIDE]), config
        )
        return config

    def test_scan_gradients_match_the_loop_with_global_batch_aux_loss(self):
        """The fork's router aux loss (the 235B recipes') runs inside a scan.

        It must not write a buffer in the forward, which the scan body cannot
        do, and its injected gradient must reach every layer's router as it
        does unrolled. The routed experts run in bf16, so scan and loop agree
        only to a few ulps; the check is that the aux-loss gradient, which
        is far larger than that, is carried through the scan.
        """
        # Large enough that the aux loss dominates the gate gradient of the
        # `output.sum()` loss, so a dropped injection cannot hide in the noise.
        aux_coeff = 100.0
        plain = _build(
            stacked=False,
            config=self._moe_config_with_global_batch_aux_loss(aux_coeff),
        )
        scanned = _build(
            stacked=True,
            scan=True,
            config=self._moe_config_with_global_batch_aux_loss(aux_coeff),
        )
        no_aux = _build(
            stacked=False,
            config=self._moe_config_with_global_batch_aux_loss(None),
        )
        scanned.load_state_dict(copy.deepcopy(plain.state_dict()))
        no_aux.load_state_dict(copy.deepcopy(plain.state_dict()))
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        with set_unflatten_seq_len(SEQ_LEN):
            outputs = [model(tokens) for model in (plain, scanned, no_aux)]
            for output in outputs:
                output.sum().backward()
        # Relative Frobenius norm, not elementwise: the bf16 experts leave
        # scattered few-ulp differences (large relative error on near-zero
        # logits; up to ~1e-3 in norm depending on the host's CPU kernels),
        # while a broken scan is off by O(1).
        output_error = ((outputs[1] - outputs[0]).norm() / outputs[0].norm()).item()
        self.assertLess(output_error, 1e-2)

        stacks = getattr(scanned, STACK_ATTR)._parameters
        gate = "moe.router.gate.weight"
        scan_error, aux_effect = [], []
        for i, (layer, no_aux_layer) in enumerate(
            zip(plain.layers.values(), no_aux.layers.values(), strict=True)
        ):
            want = dict(layer.named_parameters())[gate].grad.to_local()
            got = stacks[gate.replace(".", "__")].grad[i].to_local()
            reference = dict(no_aux_layer.named_parameters())[gate]
            reference = reference.grad.to_local()
            scan_error.append(((got - want).norm() / want.norm()).item())
            aux_effect.append(((want - reference).norm() / want.norm()).item())
        # Per layer, relative Frobenius norms: scan-vs-loop error, and how much
        # the aux loss changes the gate gradient. Scan error is ~6e-4 on most
        # hosts and up to ~2e-2 on some (host-dependent CPU kernels); the aux
        # effect is >= 0.2, so a scan that dropped the injected gradient
        # (scan error == aux effect) fails the first bound.
        summary = f"scan error {scan_error}, aux effect {aux_effect}"
        self.assertLess(max(scan_error), 5e-2, summary)
        self.assertGreater(min(aux_effect), 3 * max(scan_error), summary)


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestDeepSeekV3(unittest.TestCase):
    """DeepSeek-V3: dense layers, then MoE layers, scanned as two segments.

    What llama3 and qwen3 do not cover: MLA attention, the MTP decoder class
    (``tpu_model_class`` accepts it with MTP off), and a layer list that only
    stacks in segments.
    """

    def setUp(self):
        # Same reason as `TestQwen3.setUp`.
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12379",
                world_size=1,
                rank=0,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _config(
        self,
        num_mtp_layers: int = 0,
        load_balance_coeff: float | None = None,
        sequence_aux_coeff: float | None = None,
    ):
        """The debug model, set up as the TPU DeepSeek-V3 scan recipes are.

        ``load_balance_coeff`` turns the expert-bias balancer on.
        ``sequence_aux_coeff`` adds the ``*_scan_aux`` recipes' router aux loss
        (``_enable_sequence_aux_loss``) at that weight, with the batch size
        their ``update_from_config`` sets: ``TOKENS`` is two sequences.
        """
        config = deepseek_v3_registry(
            "debugmodel",
            seq_len=TOKENS,
            attn_backend="sdpa",
            num_mtp_layers=num_mtp_layers,
        )
        return self._route_as_recipes(
            config, load_balance_coeff, sequence_aux_coeff
        )

    def _route_as_recipes(
        self,
        config,
        load_balance_coeff: float | None,
        sequence_aux_coeff: float | None = None,
    ):
        """MoE routing and overrides as the TPU DeepSeek scan recipes set them."""
        for layer in config.layers:
            if layer.moe is not None:
                # The recipes run with no balancer and no aux loss
                # (`_set_moe_to_deepseek_v3_routing`).
                layer.moe.load_balance_coeff = load_balance_coeff
                layer.moe.router.aux_loss = None
                if sequence_aux_coeff is not None:
                    layer.moe.router.aux_loss = MoELoadBalanceAuxLoss.Config(
                        type="sequence_wise",
                        top_k=layer.moe.router.top_k,
                        coeff=sequence_aux_coeff,
                        global_batch_size=TOKENS // SEQ_LEN,
                        seq_len=SEQ_LEN,
                    )
        apply_overrides(
            OverrideConfig(
                imports=[_REAL_ROPE_OVERRIDE, _DISCARDED_TOKEN_COUNTER_OVERRIDE]
            ),
            config,
        )
        return config

    def _segment_lengths(self, config) -> tuple[int, int]:
        n_dense = sum(layer.moe is None for layer in config.layers)
        return n_dense, len(config.layers) - n_dense

    def test_scan_matches_the_loop(self):
        """Loss and every layer's weight gradients, across the segment boundary."""
        config = self._config()
        lengths = self._segment_lengths(config)
        self.assertTrue(all(lengths), f"debug model is not dense + MoE: {lengths}")
        plain = _build(stacked=False, config=config)
        scanned = _build(
            stacked=True, scan=True, config=self._config(), segment_lengths=lengths
        )
        scanned.load_state_dict(copy.deepcopy(plain.state_dict()))
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        outputs = [model(tokens) for model in (plain, scanned)]
        for output in outputs:
            output.sum().backward()
        self._assert_output_and_grads_match(plain, scanned, outputs, lengths)

    def _assert_output_and_grads_match(
        self, plain, stacked, outputs, lengths, output_bound=1e-2, grad_bound=5e-2
    ):
        """``stacked``'s output and every layer's weight gradients, vs ``plain``.

        Relative Frobenius norm. The default bounds are `TestQwen3`'s MoE
        bounds: the bf16 experts leave host-dependent differences (up to ~2e-2
        on some hosts), while a broken scan is off by O(1).
        """
        output_error = ((outputs[1] - outputs[0]).norm() / outputs[0].norm()).item()
        self.assertLess(output_error, output_bound)

        stacks = stacked.layers.stacks
        rows = [(stacks[0], i) for i in range(lengths[0])] + [
            (stacks[1], i) for i in range(lengths[1])
        ]
        for (key, layer), (stack, row) in zip(
            plain.layers.items(), rows, strict=True
        ):
            for name, param in layer.named_parameters():
                want = param.grad.to_local()
                # The routed experts sit on the segment's expert holder.
                holder = stack.holder_of(name)
                grad = holder._parameters[name.replace(".", "__")].grad
                if not want.any():
                    # V3.2's untrained indexer: zero, not merely close. The
                    # stacked loop never touches it, so its .grad stays None;
                    # the scan must give zeros (the graph trainer fails on a
                    # parameter with no gradient).
                    if grad is None and not stacked.layers.use_scan:
                        continue
                    self.assertIsNotNone(grad, f"layers.{key}.{name}")
                    torch.testing.assert_close(grad[row].to_local(), want)
                    continue
                got = grad[row]
                error = ((got.to_local() - want).norm() / want.norm()).item()
                self.assertLess(error, grad_bound, f"layers.{key}.{name}")

    def test_stacked_layers_match_the_loop_with_the_balancer(self):
        """Each layer routes off its own bias and counts into its own counter.

        Against the unstacked model, for the stacked loop and the scan: token
        counts per layer and the bias after the upstream optimizer pre-hook
        exactly (counts are integers in fp32, and the hook is the same eager
        code on the same counts), output to 1e-4 and gradients to 1e-3. Each
        layer's bias is distinct and larger than the router's sigmoid scores
        (0 to 1), so it decides the top-k: running every layer with layer 0's
        bias, or counting into one counter, changes the counts.
        """
        coeff = 1e-3  # Upstream's default (`MoE.Config.load_balance_coeff`).
        lengths = self._segment_lengths(self._config())

        def build(**kwargs):
            config = self._config(load_balance_coeff=coeff)
            return _build(config=config, segment_lengths=lengths, **kwargs)

        # Never run, only copied from, so every arm starts from its state.
        source = build(stacked=False)
        with torch.no_grad():
            for layer in source.layers.values():
                if layer.moe_enabled:
                    layer.moe.expert_bias_E.normal_()
        tokens = torch.randint(0, source.config.vocab_size, (TOKENS,))
        parallelism_context = ParallelismContext(
            dp_replicate=1, dp_shard=1, cp=1, tp=1, pp=1, ep=1, world_size=1
        )

        def moes(model):
            return [l.moe for l in model.layers.values() if l.moe_enabled]

        def train_step(model):
            """Forward and backward, then the hook; returns (output, counts, bias)."""
            output = model(tokens)
            output.sum().backward()
            counts = [moe.router.tokens_per_expert_E.clone() for moe in moes(model)]
            optimizers = OptimizersContainer(default_adamw(), model_parts=[model])
            register_moe_load_balancing_hook(optimizers, [model], parallelism_context)
            optimizers.step()
            bias = [moe.expert_bias_E.clone() for moe in moes(model)]
            return output, counts, bias

        for arm, scan in (("loop", False), ("scan", True)):
            with self.subTest(arm):
                plain, model = build(stacked=False), build(stacked=True, scan=scan)
                for m in (plain, model):
                    m.load_state_dict(copy.deepcopy(source.state_dict()))
                want_output, want_counts, want_bias = train_step(plain)
                output, counts, bias = train_step(model)
                # Not vacuous: the layers route differently.
                self.assertGreater(len({tuple(c.tolist()) for c in want_counts}), 1)
                for i in range(len(want_counts)):
                    torch.testing.assert_close(
                        counts[i], want_counts[i], rtol=0, atol=0, msg=f"counts {i}"
                    )
                    torch.testing.assert_close(
                        bias[i], want_bias[i], rtol=0, atol=0, msg=f"bias {i}"
                    )
                # Tighter than `test_scan_matches_the_loop`: measured 1.3e-7
                # (output) and 2.1e-4 (worst grad, an expert weight) on a v6e
                # host, the same in 3 runs.
                self._assert_output_and_grads_match(
                    plain,
                    model,
                    (want_output, output),
                    lengths,
                    output_bound=1e-4,
                    grad_bound=1e-3,
                )

    def test_scan_gradients_match_the_loop_with_sequence_aux_loss(self):
        """The ``*_scan_aux`` recipes' router aux loss runs inside the MoE scan.

        Its injected gradient must reach every MoE layer's router as it does
        unrolled. Bounds as in ``TestQwen3``'s global-batch aux loss test.
        """
        # Large enough that the aux loss dominates the gate gradient of the
        # `output.sum()` loss, so a dropped injection cannot hide in the noise.
        aux_coeff = 100.0
        lengths = self._segment_lengths(self._config())
        plain = _build(
            stacked=False, config=self._config(sequence_aux_coeff=aux_coeff)
        )
        scanned = _build(
            stacked=True,
            scan=True,
            config=self._config(sequence_aux_coeff=aux_coeff),
            segment_lengths=lengths,
        )
        no_aux = _build(stacked=False, config=self._config())
        scanned.load_state_dict(copy.deepcopy(plain.state_dict()))
        no_aux.load_state_dict(copy.deepcopy(plain.state_dict()))
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))

        outputs = [model(tokens) for model in (plain, scanned, no_aux)]
        for output in outputs:
            output.sum().backward()
        output_error = ((outputs[1] - outputs[0]).norm() / outputs[0].norm()).item()
        self.assertLess(output_error, 1e-2)

        moe_stack = scanned.layers.stacks[1]
        moe_layers = [
            (layer, no_aux_layer)
            for layer, no_aux_layer in zip(
                plain.layers.values(), no_aux.layers.values(), strict=True
            )
            # Dense layers have no `moe` submodule.
            if hasattr(layer, "moe")
        ]
        self.assertEqual(len(moe_layers), lengths[1])
        gate = "moe.router.gate.weight"
        holder = moe_stack.holder_of(gate)
        scan_error, aux_effect = [], []
        for row, (layer, no_aux_layer) in enumerate(moe_layers):
            want = dict(layer.named_parameters())[gate].grad.to_local()
            got = holder._parameters[gate.replace(".", "__")].grad[row]
            reference = dict(no_aux_layer.named_parameters())[gate]
            reference = reference.grad.to_local()
            scan_error.append(((got.to_local() - want).norm() / want.norm()).item())
            aux_effect.append(((want - reference).norm() / want.norm()).item())
        # A scan that dropped the injected gradient has scan error == aux
        # effect, so it fails the second bound.
        summary = f"scan error {scan_error}, aux effect {aux_effect}"
        self.assertLess(max(scan_error), 5e-2, summary)
        self.assertGreater(min(aux_effect), 3 * max(scan_error), summary)

    _ROUTED_EXPERTS = tuple(
        f"moe.routed_experts.{w}.weight" for w in ("w13", "w2")
    )

    def _deferred_and_in_step(self):
        """The scanned debug model with and without the expert reduce deferred.

        Same weights, one backward each over the same tokens.
        """
        lengths = self._segment_lengths(self._config())
        in_step = _build(
            stacked=True, scan=True, config=self._config(), segment_lengths=lengths
        )
        deferred = _build(
            stacked=True,
            scan=True,
            config=self._config(),
            segment_lengths=lengths,
            deferred_grad_reduce=self._ROUTED_EXPERTS,
        )
        deferred.load_state_dict(copy.deepcopy(in_step.state_dict()))
        return in_step, deferred

    def test_deferred_grad_reduce_matches_in_step(self):
        """A gradient reduced one step later must be the in-step one, per layer.

        The deferred path reduces layer i+1's gradient in layer i's backward
        step and shifts it back a row. Off by one row, or reduced twice, and
        training still runs to a plausible loss, so compare every stack's
        gradient bit for bit: the reduction and its dtypes are the same ops,
        only one step later.
        """
        in_step, deferred = self._deferred_and_in_step()
        tokens = torch.randint(0, in_step.config.vocab_size, (TOKENS,))
        for model in (in_step, deferred):
            model(tokens).sum().backward()

        n_compared = 0
        for want_stack, got_stack in zip(
            in_step.layers.stacks, deferred.layers.stacks, strict=True
        ):
            for name in want_stack.names:
                key = name.replace(".", "__")
                want = want_stack.holder_of(name)._parameters[key].grad
                got = got_stack.holder_of(name)._parameters[key].grad
                torch.testing.assert_close(
                    got.to_local(), want.to_local(), rtol=0, atol=0, msg=name
                )
                n_compared += name in self._ROUTED_EXPERTS
        self.assertEqual(n_compared, len(self._ROUTED_EXPERTS))

    def test_deferred_grad_reduce_runs_in_the_next_step(self):
        """Each expert reduce-scatter in the backward body reduces the carry.

        In-step, the body reduce-scatters the weight gradient it just computed
        from the layer's saved inputs. Deferred, it reduce-scatters the
        gradient carried in from the step before, which the body reads only as
        the incoming gradient (a ``tangents`` input) of its ``pending`` carry.
        """
        captured = []
        partition = partitioners.min_cut_rematerialization_partition

        def capture(joint, inputs, **kwargs):
            forward, backward = partition(joint, inputs, **kwargs)
            captured.append(backward)
            return forward, backward

        def carried_reduce_scatters(model) -> set[int]:
            """How many reduce-scatters read only the carry, per backward graph.

            A set, since one scan body can be partitioned more than once.
            """
            captured.clear()
            tokens = torch.randint(0, model.config.vocab_size, (TOKENS,))
            with patch.object(
                partitioners, "min_cut_rematerialization_partition", capture
            ):
                model(tokens).sum().backward()
            self.assertTrue(captured, "no scan body was partitioned")
            return {
                sum(
                    _reads_only_tangents(node)
                    for node in backward.graph.nodes
                    if "reduce_scatter" in str(node.target)
                )
                for backward in captured
            }

        in_step, deferred = self._deferred_and_in_step()
        self.assertEqual(carried_reduce_scatters(in_step), {0})
        # The dense body has no expert stacks, so reduces nothing carried.
        self.assertEqual(
            carried_reduce_scatters(deferred), {0, len(self._ROUTED_EXPERTS)}
        )

    def test_rs_carry_holds_the_reduce_dtype(self):
        """bf16 weights with an f32 reduce: the carry must be f32, not bf16.

        ``attention.wo``'s gradient stays f32 in-step at 256 chips on TPU; a
        bf16 carry rounds it before the f32 reduce-scatter. On CPU autograd
        rounds the gathered weight's gradient to bf16 in both paths, so the
        gradients match either way and only the carry's dtype tells them apart.
        """
        name = "attention.wo.weight"
        key = name.replace(".", "__")
        lengths = self._segment_lengths(self._config())
        kwargs = dict(
            stacked=True,
            scan=True,
            segment_lengths=lengths,
            param_dtype="bfloat16",
            reduce_dtype="float32",
        )
        in_step = _build(config=self._config(), **kwargs)
        deferred = _build(
            config=self._config(), deferred_grad_reduce=(name,), **kwargs
        )
        deferred.load_state_dict(copy.deepcopy(in_step.state_dict()))
        tokens = torch.randint(0, in_step.config.vocab_size, (TOKENS,))
        for model in (in_step, deferred):
            model(tokens).sum().backward()

        for want_stack, got_stack in zip(
            in_step.layers.stacks, deferred.layers.stacks, strict=True
        ):
            want = want_stack.holder_of(name)._parameters[key].grad
            got = got_stack.holder_of(name)._parameters[key].grad
            torch.testing.assert_close(
                got.to_local(), want.to_local(), rtol=0, atol=0
            )
            shard = got_stack.holder_of(name)._parameters[key].to_local()[0]
            carry = scan_fsdp.pending_grad(
                shard, got_stack.fsdp_plan[key], shard.shape
            )
            self.assertEqual(carry.dtype, torch.float32)

    def test_deferred_grad_reduce_refuses_an_unknown_name(self):
        """A misspelt name would defer nothing and look like a no-op run."""
        with self.assertRaisesRegex(ValueError, "not stacked layer parameters"):
            _build(
                stacked=True,
                scan=True,
                config=self._config(),
                segment_lengths=self._segment_lengths(self._config()),
                deferred_grad_reduce=("moe.no_such.weight",),
            )

    def test_mtp_layers_are_refused(self):
        """The layer loop runs the main decoder only, so MTP would train nothing."""
        with self.assertRaisesRegex(ValueError, "MTP layers"):
            _build(stacked=False, config=self._config(num_mtp_layers=1))


class TestDeepSeekV32(TestDeepSeekV3):
    """DeepSeek-V3.2: ``TestDeepSeekV3`` with an indexer in every layer.

    What V3 does not cover: the indexer's weights on the stacks, and its top-k
    mask (reference attention) and zero gradients inside the scan body.
    ``testmodel_v32`` (1 dense + 2 MoE layers) keeps the top 16 keys, fewer
    than ``TOKENS``, so the sparse path runs.
    """

    def _config(
        self,
        num_mtp_layers: int = 0,
        load_balance_coeff: float | None = None,
        sequence_aux_coeff: float | None = None,
    ):
        if num_mtp_layers:
            self.skipTest("testmodel_v32 has no MTP layers; TestDeepSeekV3 covers MTP")
        config = copy.deepcopy(tpu_deepseekv32_configs["testmodel_v32"])
        return self._route_as_recipes(
            config, load_balance_coeff, sequence_aux_coeff
        )

    def test_indexer_loss_is_refused(self):
        """The KL loss logs through a buffer, which a scan body cannot write."""
        config = self._config()
        for layer in config.layers:
            layer.attention = dataclasses.replace(
                layer.attention, indexer_loss=IndexerLoss.Config(coeff=1.0)
            )
        with self.assertRaisesRegex(ValueError, r"\['IndexerLoss'\].*indexer_loss=None"):
            _build(
                stacked=True,
                scan=True,
                config=config,
                segment_lengths=self._segment_lengths(config),
            )

    # The class decorator of TestDeepSeekV3 patches only the methods defined
    # there, not this subclass's.
    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_unlogged_indexer_loss_scans(self):
        """With ``log_metric=False`` the KL loss scans, and its indexer
        gradients match the unstacked loop's."""
        AuxLoss.set_step_denominator(torch.tensor(float(TOKENS)))
        self.addCleanup(AuxLoss.set_step_denominator, None)
        loss = IndexerLoss.Config(coeff=1.0, sparse=True, log_metric=False)

        def config_with_loss():
            config = self._config()
            for layer in config.layers:
                layer.attention = dataclasses.replace(
                    layer.attention, indexer_loss=loss
                )
            return config

        config = config_with_loss()
        lengths = self._segment_lengths(config)
        plain = _build(stacked=False, config=config)
        scanned = _build(
            stacked=True, scan=True, config=config_with_loss(),
            segment_lengths=lengths,
        )
        scanned.load_state_dict(copy.deepcopy(plain.state_dict()))
        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))
        outputs = [model(tokens) for model in (plain, scanned)]
        for output in outputs:
            output.sum().backward()
        indexer_grads = [
            p.grad for n, p in plain.named_parameters() if ".indexer." in n
        ]
        self.assertTrue(all(g.any() for g in indexer_grads), "the KL did not run")
        self._assert_output_and_grads_match(plain, scanned, outputs, lengths)


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestQwen35(unittest.TestCase):
    """Qwen3.5 hybrid (3 GatedDeltaNet + 1 attention) scanned via period stacking."""

    def setUp(self):
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12380",
                world_size=1,
                rank=0,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _config(self):
        config = tpu_qwen3_5.model_registry("debugmodel", seq_len=TOKENS)
        config.enable_weight_tying = False
        vocab_size = 256
        config.vocab_size = vocab_size
        config.tok_embeddings.num_embeddings = vocab_size
        config.lm_head.out_features = vocab_size
        return config

    def test_scan_matches_the_loop(self):
        """State dict, forward logits, and per-layer weight gradients match unstacked."""
        plain = _build(stacked=False, config=self._config())
        stacked = _build(stacked=True, config=self._config())
        scanned = _build(stacked=True, scan=True, config=self._config())
        stack = scanned.layers.stacks[0]
        self.assertEqual(stack.period, 4)
        self.assertEqual(stack.n_rows, len(plain.layers) // 4)

        want_sd, got_sd = plain.state_dict(), stacked.state_dict()
        self.assertEqual(set(got_sd), set(want_sd))
        for key, value in want_sd.items():
            torch.testing.assert_close(
                got_sd[key].to_local(), value.to_local(), rtol=0, atol=0, msg=key
            )

        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)

        with set_unflatten_seq_len(SEQ_LEN):
            plain_out = plain(tokens, positions=positions)
            stacked_out = stacked(tokens, positions=positions)
            scanned_out = scanned(tokens, positions=positions)

        torch.testing.assert_close(stacked_out, plain_out, rtol=0, atol=0)
        torch.testing.assert_close(scanned_out, plain_out, rtol=1e-4, atol=1e-4)

        plain_out.sum().backward()
        scanned_out.sum().backward()
        for i, layer in enumerate(plain.layers.values()):
            row, pos = divmod(i, stack.period)
            for name, param in layer.named_parameters():
                want = param.grad.to_local()
                key = stack._key(pos, name)  # pylint: disable=protected-access
                got = stack.holder_of(name)._parameters[key].grad[row].to_local()
                torch.testing.assert_close(
                    got,
                    want,
                    rtol=1e-3,
                    atol=1e-3,
                    msg=f"layers.{i}.{name}",
                )

    def test_padding_mask_reaches_the_stacked_layers(self):
        """Every batch carries a padding mask, so stacking must take one.

        Main refused a padding mask here; since the upstream merge the collator
        always emits one, and the layers get it by keyword as in the unstacked
        forward.
        """
        plain = _build(stacked=False, config=self._config())
        stacked = _build(stacked=True, config=self._config())
        scanned = _build(stacked=True, scan=True, config=self._config())
        self.assertEqual(stacked.layers.stacks[0].period, 4)
        seen = _record_padding_masks(stacked)

        tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,))
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)
        padding_mask = torch.zeros(TOKENS, dtype=torch.bool)
        padding_mask[-2:] = True
        inputs = dict(positions=positions, padding_mask=padding_mask)
        with set_unflatten_seq_len(SEQ_LEN):
            plain_out = plain(tokens, **inputs)
            stacked_out = stacked(tokens, **inputs)
            scanned_out = scanned(tokens, **inputs)

        torch.testing.assert_close(stacked_out, plain_out, rtol=0, atol=0)
        torch.testing.assert_close(scanned_out, plain_out, rtol=1e-4, atol=1e-4)
        self.assertEqual(len(seen), len(stacked.layers))
        for got in seen:
            self.assertIsNotNone(got)
            torch.testing.assert_close(got, padding_mask)

    def test_cp_inputs_reach_the_stacked_layers(self):
        """Every stacked layer gets the CP inputs by keyword, as in the loop.

        Without them the CP layers all-gather positions in every layer, with
        the same result, so a parity test would not catch a dropped input.
        """
        stacked = _build(stacked=True, config=self._config())
        self.assertEqual(stacked.layers.stacks[0].period, 4)
        seen = []

        def record_and_drop(module, args, kwargs):
            # Records the CP inputs, then drops them: these layers are not
            # the CP ones, whose inner modules take them.
            del module
            seen.append(
                (kwargs.pop("full_positions"), kwargs.pop("full_segment_ids"))
            )
            return args, kwargs

        for layer in stacked.layers.values():
            layer.register_forward_pre_hook(record_and_drop, with_kwargs=True)

        tokens = torch.randint(0, stacked.config.vocab_size, (TOKENS,))
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)
        # Its own tensor, so forwarding `positions` in its place fails.
        cp_full_positions = positions.clone()
        segment_ids = segment_ids_from_positions(positions)
        with set_unflatten_seq_len(SEQ_LEN):
            stacked(
                tokens,
                positions=positions,
                cp_full_positions=cp_full_positions,
                cp_full_segment_ids=segment_ids,
            )

        self.assertEqual(len(seen), len(stacked.layers))
        for full_positions, full_segment_ids in seen:
            self.assertIs(full_positions, cp_full_positions)
            self.assertIs(full_segment_ids, segment_ids)


class TestPrequantizedScanBody(unittest.TestCase):
    """The opt-in FP8 scan body, and that nothing else gets it."""

    def _stack(self) -> LayerStack:
        stack = LayerStack(nn.ModuleDict(), holder=None)
        stack.names = ["mlp.w1", "mlp.w3"]
        return stack

    def test_no_opt_in_means_no_prequantized_body(self):
        # `run` keeps the plain scan body unless this plan is non-empty, and
        # only modules defining `scan_prequantize_groups` can make it so.
        template = nn.ModuleDict({"mlp": nn.Linear(4, 4)})
        self.assertEqual(self._stack()._plan_prequantized_gathers(template, {}), [])

    def test_prequantized_body_adds_fp8_weights_to_the_plain_params(self):
        stack = self._stack()
        seen = {}

        def quantize(shard, all_gather, reduce_amax=None):
            del all_gather, reduce_amax
            seen["shard"] = shard
            return shard.to(torch.float8_e4m3fn), shard.abs().amax(0, keepdim=True)

        def body(carry, params):
            seen["params"] = params
            return carry + 1

        prequant = [("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, None)]
        scan_body = stack._prequantized_scan_body(body, prequant)
        w1, w3 = torch.randn(2, 3), torch.randn(2, 5)
        out, y = scan_body(torch.zeros(2), {"mlp__w1": w1, "mlp__w3": w3})

        torch.testing.assert_close(out, torch.ones(2))
        self.assertEqual(y.shape, ())
        params = seen["params"]
        self.assertEqual(
            set(params), {"mlp.w1", "mlp.w3", "mlp.fp8_w13_q", "mlp.fp8_w13_scale"}
        )
        # No FSDP plan: the plain params are the rows as they came in.
        self.assertIs(params["mlp.w1"], w1)
        self.assertIs(params["mlp.w3"], w3)
        # The group's shards are quantized together, concatenated on the last axis.
        torch.testing.assert_close(seen["shard"], torch.cat([w1, w3], dim=-1))

    def test_prequantized_body_passes_balancer_state(self):
        stack = self._stack()
        stack.balanced_moes = ["moe"]
        seen = {}

        def quantize(shard, all_gather, reduce_amax=None):
            del all_gather, reduce_amax
            return shard.to(torch.float8_e4m3fn), shard.abs().amax(0, keepdim=True)

        def body(carry, params):
            seen["params"] = params
            return carry + 1

        prequant = [("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, None)]
        scan_body = stack._prequantized_scan_body(body, prequant)
        bias = torch.randn(4)
        slices = {
            "mlp__w1": torch.randn(2, 3),
            "mlp__w3": torch.randn(2, 5),
            "moe__expert_bias_E": bias,
        }
        _, y = scan_body(torch.zeros(2), slices)

        params = seen["params"]
        # The row's bias goes in as is; the counter starts from fresh zeros.
        self.assertIs(params["moe.expert_bias_E"], bias)
        counts = params["moe.router.tokens_per_expert_E"]
        torch.testing.assert_close(counts, torch.zeros(4))
        # y is the counts the body wrote into, not the scalar placeholder.
        self.assertEqual(set(y), {"moe.router.tokens_per_expert_E"})
        self.assertIs(y["moe.router.tokens_per_expert_E"], counts)

    def test_prequantized_body_passes_ep_load_stats_as_y(self):
        # With `log_required_ep_capacity_factor`, `run`'s body returns
        # (carry, [n_moe, 2] stats); the FP8 body must pass the stats through
        # as the scan's y instead of a scalar, and still add the FP8 weights.
        stack = self._stack()
        seen = {}

        def quantize(shard, all_gather, reduce_amax=None):
            return shard.to(torch.float8_e4m3fn), shard.abs().amax(
                0, keepdim=True
            )

        stats = torch.tensor([[12.0, 8.0]])

        def body(carry, params):
            seen["params"] = params
            return carry + 1, stats

        prequant = [
            ("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, None)
        ]
        scan_body = stack._prequantized_scan_body(
            body, prequant, has_load_stats=True
        )
        w1, w3 = torch.randn(2, 3), torch.randn(2, 5)
        out, y = scan_body(torch.zeros(2), {"mlp__w1": w1, "mlp__w3": w3})

        torch.testing.assert_close(out, torch.ones(2))
        self.assertIs(y, stats)
        self.assertEqual(
            set(seen["params"]),
            {"mlp.w1", "mlp.w3", "mlp.fp8_w13_q", "mlp.fp8_w13_scale"},
        )

    def test_prequantized_body_returns_balancer_counts_and_ep_load_stats(self):
        # Both on: y carries the row's token counts and its EP load stats.
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        stack = self._stack()
        stack.balanced_moes = ["moe"]
        stats = torch.tensor([[12.0, 8.0]])

        def quantize(shard, all_gather, reduce_amax=None):
            return shard.to(torch.float8_e4m3fn), shard.abs().amax(
                0, keepdim=True
            )

        def body(carry, params):
            params["moe.router.tokens_per_expert_E"].add_(1.0)
            return carry + 1, stats

        prequant = [
            ("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, None)
        ]
        scan_body = stack._prequantized_scan_body(
            body, prequant, has_load_stats=True
        )
        slices = {
            "mlp__w1": torch.randn(2, 3),
            "mlp__w3": torch.randn(2, 5),
            "moe__expert_bias_E": torch.randn(4),
        }
        out, y = scan_body(torch.zeros(2), slices)

        torch.testing.assert_close(out, torch.ones(2))
        self.assertEqual(
            set(y), {"moe.router.tokens_per_expert_E", ls._EP_LOAD_STATS_Y}
        )
        torch.testing.assert_close(
            y["moe.router.tokens_per_expert_E"], torch.ones(4)
        )
        self.assertIs(y[ls._EP_LOAD_STATS_Y], stats)
        # After the scan, the stats split back out from the counts.
        counts, split_stats = ls._split_scan_ys(y, has_load_stats=True)
        self.assertEqual(set(counts), {"moe.router.tokens_per_expert_E"})
        self.assertIs(split_stats, stats)

    def test_scan_row_y_keeps_single_feature_ys(self):
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        out = torch.zeros(2)
        counts = {"moe.router.tokens_per_expert_E": torch.ones(4)}
        stats = torch.tensor([[3.0, 8.0]])
        self.assertEqual(ls._scan_row_y(out, {}, None).shape, ())
        self.assertIs(ls._scan_row_y(out, counts, None), counts)
        self.assertIs(ls._scan_row_y(out, {}, stats), stats)
        split_counts, split_stats = ls._split_scan_ys(stats, True)
        self.assertEqual(split_counts, {})
        self.assertIs(split_stats, stats)
        split_counts, split_stats = ls._split_scan_ys(counts, False)
        self.assertIs(split_counts, counts)
        self.assertIsNone(split_stats)
        split_counts, split_stats = ls._split_scan_ys(out, False)
        self.assertEqual(split_counts, {})
        self.assertIsNone(split_stats)

    def _plan_with_holder(self, shapes, gather_dim, layer_shapes=None):
        holder = LayerStackHolder()
        for name, shape in shapes.items():
            holder.register_parameter(
                name.replace(".", "__"), nn.Parameter(torch.zeros(shape))
            )
        stack = LayerStack(nn.ModuleDict(), holder=holder)
        stack.names = list(shapes)
        fake_pg = object()
        stack.fsdp_plan = {
            name.replace(".", "__"): ScanFSDPSpec(
                group_name="fsdp",
                group=fake_pg,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                sharded=True,
                gather_dim=gather_dim,
            )
            for name in shapes
        }

        class FakeExperts(nn.Module):
            @staticmethod
            def scan_prequantize_groups():
                return {"fp8_w13": ("w1", "w3")}

            @staticmethod
            def scan_prequantize(shard, all_gather, reduce_amax=None):
                del all_gather, reduce_amax
                return shard.to(torch.float8_e4m3fn), shard.abs().amax(0, keepdim=True)

        template = nn.ModuleDict({"mlp": FakeExperts()})
        return stack, stack._plan_prequantized_gathers(template, layer_shapes or {})

    def test_prequantized_plan_accepts_flattened_and_reshapes_to_3d(self):
        # Case A (EP=1, 512 ranks): [L, E*K, N] flattened with gather_dim=0.
        stack, plan = self._plan_with_holder(
            {"mlp.w1": (2, 12, 3), "mlp.w3": (2, 12, 5)},
            gather_dim=0,
            layer_shapes={"mlp.w1": (4, 3, 3), "mlp.w3": (4, 3, 5)},
        )
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0][4], (4, 3))

        seen = {}
        def quantize(shard, all_gather, reduce_amax=None):
            del all_gather, reduce_amax
            return shard.to(torch.float8_e4m3fn), torch.ones(1, shard.shape[-1])

        def body(carry, params):
            seen["q_shape"] = tuple(params["mlp.fp8_w13_q"].shape)
            return carry

        prequant = [("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, (4, 3))]
        stack.fsdp_plan = {}
        scan_body = stack._prequantized_scan_body(body, prequant)
        scan_body(torch.zeros(1), {"mlp__w1": torch.randn(12, 3), "mlp__w3": torch.randn(12, 5)})
        self.assertEqual(seen["q_shape"], (4, 3, 8))

    def test_prequantized_plan_accepts_ep_gather_dim_1_and_rejects_column_axis(self):
        # Case B (EP>1, 512 ranks): [L, E_local, K_shard, N] with gather_dim=1.
        _, plan_dim1 = self._plan_with_holder(
            {"mlp.w1": (2, 4, 8, 3), "mlp.w3": (2, 4, 8, 5)},
            gather_dim=1,
        )
        self.assertEqual(len(plan_dim1), 1)
        self.assertIsNone(plan_dim1[0][4])

        # Trailing column axis (gather_dim=2 for 3D slice) must be rejected.
        _, plan_col = self._plan_with_holder(
            {"mlp.w1": (2, 4, 8, 3), "mlp.w3": (2, 4, 8, 5)},
            gather_dim=2,
        )
        self.assertEqual(plan_col, [])

        # Mismatched flattened leading dimensions must be rejected.
        _, plan_mismatch = self._plan_with_holder(
            {"mlp.w1": (2, 12, 3), "mlp.w3": (2, 12, 5)},
            gather_dim=0,
            layer_shapes={"mlp.w1": (4, 3, 3), "mlp.w3": (3, 4, 5)},
        )
        self.assertEqual(plan_mismatch, [])


class TestPeriodicMoePipeline(unittest.TestCase):
    """Gating and safety checks for periodic 2-microbatch MoE pipelining."""

    def setUp(self):
        torch._dynamo.reset()
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12381",
                world_size=1,
                rank=0,
            )

    def tearDown(self):
        if dist.is_initialized():
            dist.destroy_process_group()

    def _qwen35_moe_config(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            TpuRoutedExpertsConverter,
        )
        from torchtitan.experiments.tpu.qwen3_5 import (
            config_registry as qwen35_recipes,
        )
        from torchtitan.models.common.moe import MoE

        converters = qwen35_recipes._TPU_MOE_CONVERTERS + [
            TpuRoutedExpertsConverter.Config()
        ]
        config = tpu_qwen3_5.model_registry(
            "debugmodel_moe", seq_len=TOKENS, converters=converters
        )
        config.enable_weight_tying = False
        config.vocab_size = 256
        config.tok_embeddings.num_embeddings = 256
        config.lm_head.out_features = 256
        config.layers = list(config.layers) + [
            copy.deepcopy(layer) for layer in config.layers
        ]
        for _, moe, _, _ in config.traverse(MoE.Config):
            moe.load_balance_coeff = None
            moe.router.aux_loss = None
        return config

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_gating_falls_back_without_ep_and_on_non_roe_mode3(self):
        """mode=1/3 without EP and mode=3 on ragged_all_to_all fall back cleanly."""
        model = _build(stacked=True, scan=False, config=self._qwen35_moe_config())
        tokens = torch.randint(0, model.config.vocab_size, (TOKENS,))
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)

        stack = model.layers.stacks[0]

        with set_unflatten_seq_len(SEQ_LEN):
            with patch.object(stack, "moe_pipeline", 0):
                ref_out = model(tokens, positions=positions).detach()

            # EP=1 (ep_mesh is None): mode=1 and mode=3 must fall back to mode=0
            # instead of crashing on `assert self.ep_mesh is not None`.
            for mode in (1, 3):
                with patch.object(stack, "moe_pipeline", mode):
                    out = model(tokens, positions=positions).detach()
                torch.testing.assert_close(out, ref_out, rtol=0, atol=0)

            # mode=3 on ragged_all_to_all must not force RoE (`dispatch_roe_ag`).
            templates = list(stack.layers.values())[: stack.period]
            fake_mesh = MagicMock()
            fake_mesh.size.return_value = 2
            for t in templates:
                disp = t.moe.routed_experts.token_dispatcher
                disp.ep_mesh = fake_mesh
                disp.ep_transport = "ragged_all_to_all"
            with (
                patch.object(stack, "moe_pipeline", 3),
                patch.object(
                    templates[0].moe.routed_experts,
                    "ep_dispatch_ag_stage",
                    side_effect=AssertionError("mode=3 must not run on ragged_all_to_all"),
                ),
                patch.object(
                    templates[0],
                    "forward",
                    wraps=templates[0].forward,
                ) as spy_fwd,
            ):
                # Restore ep_mesh=None inside normal forward by checking that
                # stage="attn_route" is never invoked when mode=3 is gated off.
                for t in templates:
                    t.moe.routed_experts.token_dispatcher.ep_mesh = fake_mesh
                with patch.object(
                    templates[0].moe.routed_experts.token_dispatcher,
                    "dispatch",
                    side_effect=RuntimeError("entered_unpipelined_dispatch"),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "entered_unpipelined_dispatch"
                    ):
                        model(tokens, positions=positions)
                for call in spy_fwd.call_args_list:
                    self.assertNotIn("stage", call.kwargs)

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_skip_padding_tokens_disables_moe_pipeline(self):
        """The padding skip of ``MoE.forward`` is not pipelined: gate it off.

        A padding mask alone does not turn the pipeline off (every batch
        carries one); see ``test_moe_pipeline_honours_the_padding_mask``.
        """
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
        )

        model = _build(stacked=True, scan=False, config=self._qwen35_moe_config())
        stack = model.layers.stacks[0]
        templates = list(stack.layers.values())[: stack.period]
        fake_mesh = MagicMock()
        fake_mesh.size.return_value = 2
        for t in templates:
            t.moe.routed_experts.token_dispatcher.ep_mesh = fake_mesh
        x = torch.randn(TOKENS, model.config.dim)
        mask = torch.zeros(TOKENS, dtype=torch.bool)
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)
        # The stacked Qwen3.5 forward's layer inputs: masks and positions by
        # position, the padding mask by keyword.
        args = (None, positions)
        prepare = functools.partial(_prepare_moe_pipeline, pipeline_mode=1)
        with set_unflatten_seq_len(SEQ_LEN):
            # Default (padding only dropped from the router's counts): eligible
            # without and with a padding mask.
            self.assertFalse(templates[0].moe.skip_padding_tokens)
            self.assertIsNotNone(prepare(templates, x, args))
            self.assertIsNotNone(
                prepare(templates, x, args, {"padding_mask": mask})
            )
            # A keyword input that cannot be split per microbatch -> gated off,
            # as for positional inputs.
            self.assertIsNone(
                prepare(
                    templates, x, args, {"attention_masks": {"full": object()}}
                )
            )
            # One MoE that skips padded tokens -> cleanly gated off, with or
            # without a mask.
            templates[-1].moe.skip_padding_tokens = True
            self.assertIsNone(prepare(templates, x, args))
            self.assertIsNone(
                prepare(templates, x, args, {"padding_mask": mask})
            )

    @staticmethod
    def _make_generic_moe_block_cls():
        """Build a non-Qwen MoE block using stock ``MoE.forward`` and a mock ``TpuRoutedExperts``."""
        from torchtitan.experiments.tpu.components import token_dispatcher as td
        from torchtitan.models.common.moe import MoE

        class _FakeDispatcher:
            ep_mesh = MagicMock()
            ep_transport = "ring_of_experts"

            def resolve_ep_transport(self, _x):
                return "ring_of_experts"

        class _FakeRouter(nn.Module):
            def __init__(self, dim: int, num_experts: int):
                super().__init__()
                self.gate = nn.Linear(dim, num_experts, bias=False)

            def forward(
                self, x_TD, _expert_bias_E=None, *, padding_mask_T=None, **_kwargs
            ):
                logits = self.gate(x_TD)
                scores, ids = torch.topk(torch.softmax(logits, dim=-1), k=2, dim=-1)
                if padding_mask_T is not None:
                    # Not what the real router does (it only drops padding
                    # from its counts and aux loss): zeroing the scores makes
                    # a dropped or mis-split mask change the block's output.
                    scores = scores * (~padding_mask_T).unsqueeze(-1)
                routing_map = torch.ones(
                    x_TD.shape[0], logits.shape[-1], dtype=x_TD.dtype, device=x_TD.device
                )
                return scores, ids, routing_map

        class _FakeInnerExperts(nn.Module):
            """Minimal inner_experts holding the routed weight (like TpuGroupedExperts)."""

            def __init__(self, dim: int):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(dim, dim) * 0.1)

            def forward(self, x_TD: torch.Tensor, scores_TK: torch.Tensor) -> torch.Tensor:
                return (x_TD @ self.weight) * scores_TK.sum(dim=-1, keepdim=True)

        class _FakeRouted(nn.Module):
            """Minimal TpuRoutedExperts stand-in exercising capture + stage methods.

            Wraps ``forward`` with a strict positional-arg check mimicking
            ``Module.forward_with_redistribution`` (which raises ``KeyError`` if
            ``functional_call(routed, ...)`` omits positional args).
            """

            def __init__(self, dim: int):
                super().__init__()
                self.inner_experts = _FakeInnerExperts(dim)
                self.token_dispatcher = _FakeDispatcher()
                orig_forward = self.forward

                def _forward_with_redistribution(*args, **kwargs):
                    pos_names = ("x_TD", "scores_TK", "ids_TK", "counts_E")
                    bound = dict(zip(pos_names, args, strict=False))
                    bound.update(kwargs)
                    # Raises KeyError if any positional arg is omitted.
                    rebuilt = tuple(bound.pop(name) for name in pos_names)
                    return orig_forward(*rebuilt, **bound)

                self.forward = _forward_with_redistribution

            def _apply_routed(
                self,
                x_TD: torch.Tensor,
                scores_TK: torch.Tensor,
                experts_params: dict[str, torch.Tensor] | None = None,
            ) -> torch.Tensor:
                if experts_params is not None:
                    return torch.func.functional_call(
                        self.inner_experts, experts_params, (x_TD, scores_TK)
                    )
                return self.inner_experts(x_TD, scores_TK)

            def forward(
                self,
                x_TD: torch.Tensor,
                scores_TK: torch.Tensor,
                ids_TK: torch.Tensor,
                counts_E: torch.Tensor,
            ) -> torch.Tensor:
                capture = td._ACTIVE_ROUTED_CAPTURE
                if capture is not None and capture[0] is self:
                    capture[2] += 1
                    capture[1] = (x_TD, scores_TK, ids_TK, counts_E)
                    return torch.zeros_like(x_TD)
                return self._apply_routed(x_TD, scores_TK)

            def ep_dispatch_stage(self, x_TD, scores_TK, ids_TK, counts_E):
                return x_TD, counts_E, (scores_TK, ids_TK)

            def ep_experts_stage(
                self,
                routed_input_RD,
                _counts_e,
                metadata,
                *,
                experts_params=None,
            ):
                scores_TK, _ = metadata
                return self._apply_routed(
                    routed_input_RD, scores_TK, experts_params=experts_params
                )

            def ep_combine_stage(self, routed_out_RD, _metadata, _x_TD):
                return routed_out_RD

            def ep_dispatch_ag_stage(self, x_TD, scores_TK, ids_TK):
                return x_TD, scores_TK, ids_TK

            def ep_gather_experts_reduce_stage(
                self,
                x_all_GD,
                scores_all_GK,
                _ids_all_GK,
                _x_TD,
                *,
                experts_params=None,
            ):
                return self._apply_routed(
                    x_all_GD, scores_all_GK, experts_params=experts_params
                )

            def ep_combine_rs_stage(self, partial_GD, _x_TD):
                return partial_GD

        class _MinimalStockMoE(MoE):
            """Minimal ``MoE`` inheriting stock ``MoE.forward`` verbatim."""

            def __init__(self, dim: int, num_experts: int = 4):
                nn.Module.__init__(self)
                self.router = _FakeRouter(dim, num_experts)
                self.routed_experts = _FakeRouted(dim)
                self.shared_experts = nn.Linear(dim, dim, bias=False)
                self.expert_bias_E = None
                # Read by stock `MoE.forward` when it is given a padding mask.
                self.skip_padding_tokens = False
                self.register_buffer(
                    "tokens_per_expert_E",
                    torch.zeros(num_experts, dtype=torch.float32),
                )

        class _PostTransformedMoE(_MinimalStockMoE):
            """MoE subclass overriding ``forward`` with a post-routed transform."""

            def __init__(self, dim: int, num_experts: int = 4):
                super().__init__(dim, num_experts)
                self.post_proj = nn.Linear(dim, dim, bias=False)

            def forward(self, x_TD, padding_mask_T=None):
                return self.post_proj(super().forward(x_TD, padding_mask_T))

        class _GenericMoeBlock(nn.Module):
            """Arbitrary non-Qwen block with NO ``stage=`` argument."""

            def __init__(
                self, dim: int, num_experts: int = 4, *, override_moe_fwd: bool = False
            ):
                super().__init__()
                self.attn_proj = nn.Linear(dim, dim, bias=False)
                self.moe = (
                    _PostTransformedMoE(dim, num_experts)
                    if override_moe_fwd
                    else _MinimalStockMoE(dim, num_experts)
                )
                self.moe.eval()

            def forward(
                self, x: torch.Tensor, *, padding_mask: torch.Tensor | None = None
            ) -> torch.Tensor:
                x = x + self.attn_proj(x)
                return x + self.moe(x, padding_mask_T=padding_mask)

        return _GenericMoeBlock

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_post_routed_override_disables_moe_pipeline(self):
        """MoE subclasses overriding ``MoE.forward`` are cleanly gated off."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
        )

        block_cls = self._make_generic_moe_block_cls()
        x = torch.randn(TOKENS, 8)
        prepare = functools.partial(_prepare_moe_pipeline, pipeline_mode=1)
        with set_unflatten_seq_len(SEQ_LEN):
            self.assertIsNotNone(prepare([block_cls(8)], x, ()))
            self.assertIsNone(
                prepare(
                    [block_cls(8, override_moe_fwd=True)], x, ()
                )
            )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cp_inputs_disable_moe_pipeline(self):
        """Qwen3.5's whole-sequence CP inputs cannot be split: gate it off.

        Under CP 2 this rank holds ``TOKENS`` of ``2 * TOKENS`` tokens; each
        microbatch would get all of them.
        """
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
        )

        block_cls = self._make_generic_moe_block_cls()
        x = torch.randn(TOKENS, 8)
        positions = torch.arange(SEQ_LEN).repeat(TOKENS // SEQ_LEN)
        full_positions = torch.arange(SEQ_LEN).repeat(2 * TOKENS // SEQ_LEN)
        cp_inputs = {
            "full_positions": full_positions,
            "full_segment_ids": segment_ids_from_positions(full_positions),
        }
        prepare = functools.partial(_prepare_moe_pipeline, pipeline_mode=1)
        with set_unflatten_seq_len(SEQ_LEN):
            # Without CP, TpuQwen35Model.forward passes both as None.
            self.assertIsNotNone(
                prepare(
                    [block_cls(8)],
                    x,
                    (None, positions),
                    dict.fromkeys(cp_inputs),
                )
            )
            # Each alone, and both together as Qwen3.5 passes them.
            for names in (*((name,) for name in cp_inputs), tuple(cp_inputs)):
                kwargs = {name: cp_inputs[name] for name in names}
                self.assertIsNone(
                    prepare(
                        [block_cls(8)], x, (None, positions), kwargs
                    ),
                    msg=names,
                )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_pipeline_safety_guards(self):
        """Safety guards reject unsupported overflow, post-MoE, mask, aux-loss, and shape cases."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _find_pipeline_routed_experts,
            _prepare_moe_pipeline,
        )
        from torchtitan.models.common.moe import (
            MicrobatchWiseLoadBalanceLoss,
            MoELoadBalanceAuxLoss,
        )

        block_cls = self._make_generic_moe_block_cls()
        x = torch.randn(TOKENS, 8)
        # 1b. Pure-SC/TC mode allows capped chunked overflow iff the routed
        # experts advertise supports_chunked_pure_tc_stage(h). Tested directly
        # via _find_pipeline_routed_experts (no env var required).
        blk = block_cls(8)
        routed = blk.moe.routed_experts
        disp = routed.token_dispatcher
        disp.ep_overflow_mode = "chunked"
        disp.ep_capacity_factor = 1.25
        disp.resolve_ep_transport = lambda _h: "ring_of_experts"
        routed.ep_dispatch_ag_stage = lambda *a, **kw: None
        # Non-pure-SC/TC mode gates off capped chunked overflow.
        self.assertIsNone(_find_pipeline_routed_experts(blk, x, pure_sc_tc=False))
        # Missing supports_chunked_pure_tc_stage -> gated off.
        self.assertIsNone(_find_pipeline_routed_experts(blk, x, pure_sc_tc=True))
        # Unsupported (e.g., FP8 experts) -> gated off.
        routed.supports_chunked_pure_tc_stage = lambda _h=None: False
        self.assertIsNone(_find_pipeline_routed_experts(blk, x, pure_sc_tc=True))
        # Supported (unified gmm_v2 or non-FP8 split experts) -> allowed!
        routed.supports_chunked_pure_tc_stage = lambda _h=None: True
        self.assertIsNotNone(_find_pipeline_routed_experts(blk, x, pure_sc_tc=True))
        self.assertIsNone(_find_pipeline_routed_experts(blk, x, pure_sc_tc=False))

        prepare = functools.partial(_prepare_moe_pipeline, pipeline_mode=1)
        with set_unflatten_seq_len(SEQ_LEN):
            # 1. Chunked overflow with capacity cap is gated off; uncapped stays on.
            blk = block_cls(8)
            disp = blk.moe.routed_experts.token_dispatcher
            disp.ep_overflow_mode = "chunked"
            disp.ep_capacity_factor = None
            self.assertIsNotNone(prepare([blk], x, ()))
            disp.ep_capacity_factor = 1.25
            self.assertIsNone(prepare([blk], x, ()))

            # 2. Blocks with post-MoE transforms (e.g. DeepSeek-V4 hc_post) gate off.
            blk = block_cls(8)
            blk.hc_post = nn.Identity()
            self.assertIsNone(prepare([blk], x, ()))

            # 3. Non-None non-tensor attention masks (Mapping/BlockMask/VarlenMetadata).
            blk = block_cls(8)
            self.assertIsNone(
                prepare([blk], x, ({"full_attention": object()},))
            )

            # 4. Batch-wise / microbatch-wise aux losses gate off; sequence_wise stays on.
            blk = block_cls(8)
            blk.moe.router.aux_loss = MoELoadBalanceAuxLoss(
                MoELoadBalanceAuxLoss.Config(type="batch_wise", coeff=1e-2, top_k=2)
            )
            self.assertIsNone(prepare([blk], x, ()))
            blk.moe.router.aux_loss = MoELoadBalanceAuxLoss(
                MoELoadBalanceAuxLoss.Config(type="sequence_wise", coeff=1e-2, top_k=2)
            )
            self.assertIsNotNone(prepare([blk], x, ()))
            blk.moe.router.aux_loss = MicrobatchWiseLoadBalanceLoss(
                MicrobatchWiseLoadBalanceLoss.Config(coeff=1e-2)
            )
            self.assertIsNone(prepare([blk], x, ()))

            # 5. Empty batch is rejected for both 2D and 3D inputs.
            blk = block_cls(8)
            self.assertIsNone(prepare([blk], torch.randn(0, 8), ()))
            self.assertIsNone(prepare([blk], torch.randn(0, 4, 8), ()))

        # 6. mode=2 (subchunks=2) requires divisibility by 4 for 3D and >=4 / even half for 2D.
        prepare = functools.partial(_prepare_moe_pipeline, pipeline_mode=2)
        blk = block_cls(8)
        self.assertIsNone(prepare([blk], torch.randn(2, 4, 8), ()))
        self.assertIsNone(prepare([blk], torch.randn(6, 4, 8), ()))
        self.assertIsNotNone(prepare([blk], torch.randn(4, 4, 8), ()))
        with set_unflatten_seq_len(1):
            self.assertIsNone(prepare([blk], torch.randn(2, 8), ()))
            self.assertIsNone(prepare([blk], torch.randn(6, 8), ()))
            self.assertIsNotNone(prepare([blk], torch.randn(4, 8), ()))

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_model_agnostic_generic_moe_block_parity(self):
        """Any MoE block using stock ``MoE.forward`` pipelines without block changes."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )

        block_cls = self._make_generic_moe_block_cls()
        torch.manual_seed(0)
        dim = 8
        for period in (1, 2):
            templates = [block_cls(dim) for _ in range(period)]
            layer_param_list = [
                {k: v.detach().clone().requires_grad_(True) for k, v in t.named_parameters()}
                for t in templates
            ]
            x_ref = torch.randn(TOKENS, dim, requires_grad=True)
            grad_out = torch.randn(TOKENS, dim)

            # Unpipelined reference.
            h_ref = x_ref
            for pos, t in enumerate(templates):
                h_ref = torch.func.functional_call(t, layer_param_list[pos], (h_ref,))
            (h_ref * grad_out).sum().backward()
            ref_grads = [
                {k: v.grad.clone() for k, v in lp.items()}
                for lp in layer_param_list
            ]
            ref_dx = x_ref.grad.clone()

            for mode in (1, 2, 3):
                lp_test = [
                    {k: v.detach().clone().requires_grad_(True) for k, v in lp.items()}
                    for lp in layer_param_list
                ]
                x_test = x_ref.detach().clone().requires_grad_(True)
                with set_unflatten_seq_len(SEQ_LEN):
                    plan = _prepare_moe_pipeline(
                        templates, x_test, (), pipeline_mode=mode
                    )
                    self.assertIsNotNone(plan)
                    h_test = _run_moe_pipelined_layers(
                        x_test,
                        (),
                        templates,
                        lambda pos: lp_test[pos],
                        plan,
                        save_outputs=False,
                    )
                torch.testing.assert_close(h_test, h_ref, rtol=1e-5, atol=1e-5)
                (h_test * grad_out).sum().backward()
                torch.testing.assert_close(x_test.grad, ref_dx, rtol=1e-5, atol=1e-5)
                for pos in range(period):
                    for k in lp_test[pos]:
                        torch.testing.assert_close(
                            lp_test[pos][k].grad,
                            ref_grads[pos][k],
                            rtol=1e-5,
                            atol=1e-5,
                            msg=f"period={period} mode={mode} pos={pos} param={k}",
                        )

    @staticmethod
    def _padding_mask() -> torch.Tensor:
        """Padding at the end of each of the two sequences, of different length."""
        mask = torch.zeros(TOKENS, dtype=torch.bool)
        mask[SEQ_LEN - 3 : SEQ_LEN] = True
        mask[-7:] = True
        return mask

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_moe_pipeline_honours_the_padding_mask(self):
        """With a ``padding_mask`` keyword the pipeline stays on and matches.

        Every batch carries a padding mask, and the decoder passes it to its
        layers by keyword. Each microbatch must get its own part of it.
        """
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )

        block_cls = self._make_generic_moe_block_cls()
        torch.manual_seed(0)
        dim = 8
        mask = self._padding_mask()
        for period in (1, 2):
            templates = [block_cls(dim) for _ in range(period)]
            layer_param_list = [
                {k: v.detach().clone().requires_grad_(True) for k, v in t.named_parameters()}
                for t in templates
            ]
            x_ref = torch.randn(TOKENS, dim, requires_grad=True)
            grad_out = torch.randn(TOKENS, dim)

            # Unpipelined reference, with and without the mask.
            h_ref = x_ref
            h_unmasked = x_ref.detach()
            for pos, t in enumerate(templates):
                h_ref = torch.func.functional_call(
                    t, layer_param_list[pos], (h_ref,), {"padding_mask": mask}
                )
                h_unmasked = torch.func.functional_call(
                    t, layer_param_list[pos], (h_unmasked,)
                )
            # The mask matters to this block, so dropping it would show.
            self.assertFalse(torch.allclose(h_ref, h_unmasked))
            (h_ref * grad_out).sum().backward()
            ref_grads = [
                {k: v.grad.clone() for k, v in lp.items()}
                for lp in layer_param_list
            ]
            ref_dx = x_ref.grad.clone()

            for mode in (1, 2, 3):
                lp_test = [
                    {k: v.detach().clone().requires_grad_(True) for k, v in lp.items()}
                    for lp in layer_param_list
                ]
                x_test = x_ref.detach().clone().requires_grad_(True)
                with set_unflatten_seq_len(SEQ_LEN):
                    plan = _prepare_moe_pipeline(
                        templates,
                        x_test,
                        (),
                        {"padding_mask": mask},
                        pipeline_mode=mode,
                    )
                    self.assertIsNotNone(plan)
                    h_test = _run_moe_pipelined_layers(
                        x_test,
                        (),
                        templates,
                        lambda pos: lp_test[pos],
                        plan,
                        save_outputs=False,
                        kwargs={"padding_mask": mask},
                    )
                torch.testing.assert_close(h_test, h_ref, rtol=1e-5, atol=1e-5)
                (h_test * grad_out).sum().backward()
                torch.testing.assert_close(x_test.grad, ref_dx, rtol=1e-5, atol=1e-5)
                for pos in range(period):
                    for k in lp_test[pos]:
                        torch.testing.assert_close(
                            lp_test[pos][k].grad,
                            ref_grads[pos][k],
                            rtol=1e-5,
                            atol=1e-5,
                            msg=f"period={period} mode={mode} pos={pos} param={k}",
                        )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_moe_pipeline_with_quantized_dispatch_matches_and_skips_carrier(self):
        """Modes 1 and 2 on a quantized token dispatch (FP8 rows in metadata).

        The dispatch stage returns what ``ep_quantize_token_all_gather`` does:
        a storage-free routed carrier, and the rows the experts read in
        ``metadata.lhs_q_RD``/``lhs_scale_R``. Here the "quantization" is the
        identity, so every mode must match the unpipelined block exactly,
        and with barriers no forward barrier may tie a zero-stride tensor
        (the carrier) while the rows the experts read are tied.
        """
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            TpuEpDispatchMetadata,
            _EpGradReduceScatterCarrier,
        )
        from torchtitan.experiments.tpu.graph_trainer import layer_stack

        class _StraightThrough(torch.autograd.Function):
            """Reads ``rows``; sends their gradient to ``carrier``."""

            @staticmethod
            def forward(ctx, carrier, rows):
                del ctx, carrier
                return rows.clone()

            @staticmethod
            def backward(ctx, grad):
                del ctx
                return grad, None

        dispatched_rows = []

        def quantized_dispatch_stage(self, x_TD, scores_TK, ids_TK, counts_E):
            carrier = _EpGradReduceScatterCarrier.apply(x_TD, None, None)
            rows = x_TD.detach().clone()
            dispatched_rows.append(rows)
            meta = TpuEpDispatchMetadata(
                token_indices_experts_sorted_N=ids_TK,
                valid_count=counts_E.sum(),
                dropped_count=counts_E.new_zeros(()),
                # Carries the scores to the fake experts.
                row_scale_R=scores_TK,
                lhs_q_RD=rows,
                lhs_scale_R=torch.ones(rows.shape[0], 1),
            )
            return carrier, counts_E, meta

        def quantized_experts_stage(
            self, carrier, _counts_e, meta, *, experts_params=None
        ):
            assert carrier.stride() == (0, 0), carrier.stride()
            rows = _StraightThrough.apply(
                carrier, meta.lhs_q_RD * meta.lhs_scale_R
            )
            return self._apply_routed(
                rows, meta.row_scale_R, experts_params=experts_params
            )

        block_cls = self._make_generic_moe_block_cls()
        torch.manual_seed(0)
        dim = 8
        templates = [block_cls(dim) for _ in range(2)]
        for t in templates:
            routed = t.moe.routed_experts
            routed.ep_dispatch_stage = quantized_dispatch_stage.__get__(routed)
            routed.ep_experts_stage = quantized_experts_stage.__get__(routed)
        layer_param_list = [
            {k: v.detach().clone().requires_grad_(True) for k, v in t.named_parameters()}
            for t in templates
        ]
        x_ref = torch.randn(TOKENS, dim, requires_grad=True)
        grad_out = torch.randn(TOKENS, dim)
        h_ref = x_ref
        for pos, t in enumerate(templates):
            h_ref = torch.func.functional_call(t, layer_param_list[pos], (h_ref,))
        (h_ref * grad_out).sum().backward()
        ref_grads = [
            {k: v.grad.clone() for k, v in lp.items()} for lp in layer_param_list
        ]

        for mode, barriers in ((1, 0), (1, 1), (1, 2), (2, 0)):
            dispatched_rows.clear()
            calls = []
            lp_test = [
                {k: v.detach().clone().requires_grad_(True) for k, v in lp.items()}
                for lp in layer_param_list
            ]
            x_test = x_ref.detach().clone().requires_grad_(True)
            with (
                set_unflatten_seq_len(SEQ_LEN),
                patch.object(
                    layer_stack, "_can_emit_tpu_barrier", return_value=True
                ),
                TestPipelineBarrierDispatch._recording_barrier(calls),
            ):
                plan = layer_stack._prepare_moe_pipeline(
                    templates,
                    x_test,
                    (),
                    pipeline_mode=mode,
                    pipeline_barriers=barriers,
                )
                self.assertIsNotNone(plan)
                h_test = layer_stack._run_moe_pipelined_layers(
                    x_test, (), templates, lambda pos: lp_test[pos], plan,
                    save_outputs=False,
                )
                n_fwd = len(calls)
                (h_test * grad_out).sum().backward()
            msg = f"mode={mode} barriers={barriers}"
            torch.testing.assert_close(h_test, h_ref, rtol=1e-5, atol=1e-5, msg=msg)
            torch.testing.assert_close(
                x_test.grad, x_ref.grad, rtol=1e-5, atol=1e-5, msg=msg
            )
            for pos in range(len(templates)):
                for k in lp_test[pos]:
                    torch.testing.assert_close(
                        lp_test[pos][k].grad, ref_grads[pos][k],
                        rtol=1e-5, atol=1e-5, msg=f"{msg} pos={pos} param={k}",
                    )
            fwd_tied = [t for call in calls[:n_fwd] for t in call]
            self.assertTrue(
                all(0 not in t.stride() for t in fwd_tied if t.ndim), msg
            )
            if mode == 1 and barriers != 0:
                # Each layer's two dispatches (one per microbatch) had their
                # rows tied, not their carriers.
                self.assertEqual(len(dispatched_rows), 2 * len(templates), msg)
                for rows in dispatched_rows:
                    self.assertTrue(any(t is rows for t in fwd_tied), msg)
            else:
                self.assertEqual(calls, [], msg)

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_moe_pipeline_counts_padding_as_the_unpipelined_moe_does(self):
        """The router's counter drops padding; the dispatch counts keep it.

        Without ``skip_padding_tokens`` padded tokens are still dispatched, so
        the counts handed to the dispatch stage cover every token, while the
        real router's ``tokens_per_expert_E`` counts the unpadded tokens only.
        """
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )
        from torchtitan.models.common.activation import Softmax
        from torchtitan.models.common.linear import RouterGateLinear
        from torchtitan.models.common.moe import TokenChoiceTopKRouter

        torch.manual_seed(0)
        dim, num_experts, top_k = 8, 4, 2
        block = self._make_generic_moe_block_cls()(dim, num_experts)
        router = TokenChoiceTopKRouter.Config(
            num_experts=num_experts,
            top_k=top_k,
            gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
            score_func=Softmax.Config(),
        ).build()
        with torch.no_grad():
            router.gate.weight.normal_()
        router.train()
        block.moe.router = router
        params = {k: v.detach().clone() for k, v in block.named_parameters()}
        mask = self._padding_mask()
        num_padded = int(mask.sum())
        x = torch.randn(TOKENS, dim)

        for mode, dispatches in ((1, 2), (2, 4)):
            router.tokens_per_expert_E.zero_()
            routed = block.moe.routed_experts
            with (
                set_unflatten_seq_len(SEQ_LEN),
                patch.object(
                    routed, "ep_dispatch_stage", wraps=routed.ep_dispatch_stage
                ) as dispatch,
            ):
                plan = _prepare_moe_pipeline(
                    [block], x, (), {"padding_mask": mask}, pipeline_mode=mode
                )
                self.assertIsNotNone(plan)
                _run_moe_pipelined_layers(
                    x,
                    (),
                    [block],
                    lambda _pos: params,
                    plan,
                    save_outputs=False,
                    kwargs={"padding_mask": mask},
                )
            self.assertEqual(dispatch.call_count, dispatches, msg=f"mode={mode}")
            dispatched = sum(
                int(call.args[3].sum()) for call in dispatch.call_args_list
            )
            self.assertEqual(dispatched, TOKENS * top_k, msg=f"mode={mode}")
            self.assertEqual(
                int(router.tokens_per_expert_E.sum()),
                (TOKENS - num_padded) * top_k,
                msg=f"mode={mode}",
            )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_moe_pipeline_matches_unsplit_with_sequence_aux_loss(self):
        """Split on whole sequences, the sequence-wise loss keeps its gradient.

        Each microbatch weights its loss by its share of the global batch
        (``num_local_tokens / (global_batch_size * seq_len)``), so the two
        microbatches' router gradients add up to the unsplit one.
        """
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )
        from torchtitan.models.common.activation import Sigmoid
        from torchtitan.models.common.linear import RouterGateLinear
        from torchtitan.models.deepseek_v3.moe import DeepSeekV3Router

        torch.manual_seed(0)
        dim, num_experts, top_k = 8, 8, 2
        block = self._make_generic_moe_block_cls()(dim, num_experts)
        router = DeepSeekV3Router.Config(
            num_experts=num_experts,
            top_k=top_k,
            gate=RouterGateLinear.Config(in_features=dim, out_features=num_experts),
            score_func=Sigmoid.Config(),
            num_expert_groups=4,
            num_limited_groups=2,
            aux_loss=MoELoadBalanceAuxLoss.Config(
                type="sequence_wise",
                top_k=top_k,
                coeff=1.0,
                global_batch_size=TOKENS // SEQ_LEN,
                seq_len=SEQ_LEN,
            ),
        ).build()
        with torch.no_grad():
            router.gate.weight.normal_()
        router.train()
        block.moe.router = router
        params = {k: v.detach().clone() for k, v in block.named_parameters()}
        mask = self._padding_mask()
        x = torch.randn(TOKENS, dim)

        def gate_grad(run_block):
            run_params = {
                k: v.clone().requires_grad_(True) for k, v in params.items()
            }
            # Zero main loss, so the gate gradient is the aux loss's alone.
            (run_block(run_params) * 0).sum().backward()
            return run_params["moe.router.gate.weight"].grad

        want = gate_grad(
            lambda p: torch.func.functional_call(
                block, p, (x,), {"padding_mask": mask}
            )
        )
        # The aux gradient reaches the gate, so a dropped one would show.
        self.assertGreater(want.abs().sum().item(), 0)
        for mode in (1, 2):
            with set_unflatten_seq_len(SEQ_LEN):
                plan = _prepare_moe_pipeline(
                    [block], x, (), {"padding_mask": mask}, pipeline_mode=mode
                )
                self.assertIsNotNone(plan)
                got = gate_grad(
                    lambda p: _run_moe_pipelined_layers(
                        x,
                        (),
                        [block],
                        lambda _pos: p,
                        plan,
                        save_outputs=False,
                        kwargs={"padding_mask": mask},
                    )
                )
            torch.testing.assert_close(
                got, want, rtol=1e-5, atol=1e-5, msg=f"mode={mode}"
            )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_model_agnostic_fullgraph_scan_checkpoint_parity(self):
        """Model-agnostic MoE pipeline traces cleanly under fullgraph scan + checkpoint."""
        from torch._higher_order_ops.scan import scan
        from torch.utils.checkpoint import checkpoint
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )

        block_cls = self._make_generic_moe_block_cls()
        torch.manual_seed(0)
        dim = 8
        prev_skip = (
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint
        )
        torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        try:
            for period in (1, 2):
                templates = [block_cls(dim) for _ in range(period)]
                stacked = [
                    {
                        k: v.unsqueeze(0)
                        .expand(2, *v.shape)
                        .clone()
                        .detach()
                        .requires_grad_(True)
                        for k, v in t.named_parameters()
                    }
                    for t in templates
                ]
                x_ref = torch.randn(TOKENS, dim, requires_grad=True)
                grad_out = torch.randn(TOKENS, dim)

                def _ref_scan(x, ps, _templates=templates):
                    def body(carry, xs):
                        def inner(c, x_i):
                            h = c
                            for pos, tmpl in enumerate(_templates):
                                h = torch.func.functional_call(tmpl, x_i[pos], (h,))
                            return h

                        out = checkpoint(inner, carry, xs, use_reentrant=False)
                        return out, out.clone()

                    return scan(body, x, ps)[0]

                torch._dynamo.reset()
                y_ref = torch.compile(
                    _ref_scan, fullgraph=True, backend="aot_eager"
                )(x_ref, stacked)
                (y_ref * grad_out).sum().backward()
                ref_dx = x_ref.grad.clone()
                ref_grads = [
                    {k: v.grad.clone() for k, v in p.items()} for p in stacked
                ]

                for mode in (1, 2, 3):
                    x_test = x_ref.detach().clone().requires_grad_(True)
                    ps_test = [
                        {k: v.detach().clone().requires_grad_(True) for k, v in p.items()}
                        for p in stacked
                    ]
                    with set_unflatten_seq_len(SEQ_LEN):
                        plan = _prepare_moe_pipeline(
                            templates, x_test.detach(), (), pipeline_mode=mode
                        )
                        self.assertIsNotNone(plan)

                        def _pipe_scan(
                            x, ps, _templates=templates, _plan=plan
                        ):
                            def body(carry, xs):
                                def inner(c, x_i):
                                    return _run_moe_pipelined_layers(
                                        c,
                                        (),
                                        _templates,
                                        lambda pos: x_i[pos],
                                        _plan,
                                        save_outputs=False,
                                    )

                                out = checkpoint(
                                    inner, carry, xs, use_reentrant=False
                                )
                                return out, out.clone()

                            return scan(body, x, ps)[0]

                        torch._dynamo.reset()
                        y_pipe = torch.compile(
                            _pipe_scan, fullgraph=True, backend="aot_eager"
                        )(x_test, ps_test)
                    torch.testing.assert_close(
                        y_pipe, y_ref.detach(), rtol=1e-5, atol=1e-5
                    )
                    (y_pipe * grad_out).sum().backward()
                    torch.testing.assert_close(
                        x_test.grad, ref_dx, rtol=1e-5, atol=1e-5
                    )
                    for pos in range(period):
                        for k in ps_test[pos]:
                            torch.testing.assert_close(
                                ps_test[pos][k].grad,
                                ref_grads[pos][k],
                                rtol=1e-5,
                                atol=1e-5,
                                msg=f"fullgraph period={period} mode={mode} pos={pos} param={k}",
                            )
        finally:
            torch._dynamo.reset()
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
                prev_skip
            )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_moe_pipeline_cp_headtail_segment_ids_parity(self):
        """Under KVAllGather CP, 2-MB MoE pipeline splits local tokens and full segment_ids in interleaved order."""
        from types import SimpleNamespace
        from torchtitan.experiments.tpu.components.unflatten_shim import (
            get_unflatten_seq_len,
        )
        from torchtitan.experiments.tpu.distributed.cp_attention import (
            KVAllGatherCPInnerAttention,
            UlyssesCPInnerAttention,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _prepare_moe_pipeline,
            _run_moe_pipelined_layers,
        )

        class _FakeCPMesh:
            def __init__(self, size: int):
                self._group = SimpleNamespace(size=lambda: size)

            def get_group(self):
                return self._group

        class _FakeKVAllGatherCP(KVAllGatherCPInnerAttention, nn.Module):
            def __init__(self, cp: int):
                nn.Module.__init__(self)
                self._cp_rank_mesh = _FakeCPMesh(cp)

        class _FakeUlyssesCP(UlyssesCPInnerAttention, nn.Module):
            def __init__(self, cp: int):
                nn.Module.__init__(self)
                self._cp_rank_mesh = _FakeCPMesh(cp)

        base_block_cls = self._make_generic_moe_block_cls()

        class _DocSensitiveCPBlock(base_block_cls):
            """Depends on per-sequence full segment_ids so any sequence mis-pairing changes output."""

            def __init__(self, dim: int, cp: int):
                super().__init__(dim)
                self.inner_attention = _FakeKVAllGatherCP(cp)
                self.cp = cp

            def forward(
                self,
                x: torch.Tensor,
                attention_masks=None,
                positions: torch.Tensor | None = None,
                segment_ids: torch.Tensor | None = None,
                *,
                padding_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                del attention_masks
                full_seq = get_unflatten_seq_len()
                assert full_seq is not None
                local_seq = full_seq // self.cp
                bsz = x.shape[0] // local_seq
                assert segment_ids is not None
                seg_2d = segment_ids.reshape(bsz, full_seq).float()
                pos_2d = positions.reshape(bsz, local_seq).float()
                # Sequence-specific scale from each sequence's own full segment_ids + local positions.
                seq_weight = (seg_2d.mean(dim=1, keepdim=True) + 0.1 * pos_2d).reshape(-1, 1)
                h = x + self.attn_proj(x) * seq_weight
                return h + self.moe(h, padding_mask_T=padding_mask)

        torch.manual_seed(7)
        dim, cp, bsz, full_seq = 8, 2, 4, 16
        local_seq = full_seq // cp
        tokens = bsz * local_seq
        block = _DocSensitiveCPBlock(dim, cp=cp)
        params = {k: v.detach().clone().requires_grad_(True) for k, v in block.named_parameters()}
        x_ref = torch.randn(tokens, dim, requires_grad=True)
        grad_out = torch.randn(tokens, dim)
        positions = torch.arange(tokens, dtype=torch.int64)
        # Distinct packed-document patterns per sequence (seqs 0,1,2,3 all differ).
        seg_2d = torch.tensor(
            [
                [0] * 16,
                [0] * 4 + [1] * 12,
                [0] * 2 + [1] * 5 + [2] * 9,
                [0] * 1 + [1] * 3 + [2] * 4 + [3] * 8,
            ],
            dtype=torch.int32,
        )
        seg_1d = seg_2d.reshape(-1)
        pad_mask = torch.zeros(tokens, dtype=torch.bool)
        pad_mask[local_seq - 1 :: local_seq] = True

        for seg_name, seg_tensor in (("folded_1d", seg_1d), ("2d", seg_2d)):
            params_ref = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
            x_r = x_ref.detach().clone().requires_grad_(True)
            with set_unflatten_seq_len(full_seq):
                y_ref = torch.func.functional_call(
                    block, params_ref, (x_r, None, positions, seg_tensor), {"padding_mask": pad_mask}
                )
            (y_ref * grad_out).sum().backward()
            ref_dx = x_r.grad.clone()
            ref_grads = {k: v.grad.clone() for k, v in params_ref.items()}

            for mode in (1, 3):
                params_t = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
                x_t = x_ref.detach().clone().requires_grad_(True)
                with set_unflatten_seq_len(full_seq):
                    plan = _prepare_moe_pipeline(
                        [block],
                        x_t.detach(),
                        (None, positions, seg_tensor),
                        {"padding_mask": pad_mask},
                        pipeline_mode=mode,
                    )
                    self.assertIsNotNone(plan, msg=f"{seg_name} mode={mode}")
                    self.assertEqual(plan.cp_degree, cp)
                    self.assertEqual(plan.seq_len, local_seq)
                    self.assertEqual(plan.full_seq_len, full_seq)
                    y_pipe = _run_moe_pipelined_layers(
                        x_t,
                        (None, positions, seg_tensor),
                        [block],
                        lambda _pos: params_t,
                        plan,
                        save_outputs=False,
                        kwargs={"padding_mask": pad_mask},
                    )
                torch.testing.assert_close(
                    y_pipe, y_ref.detach(), rtol=1e-5, atol=1e-5,
                    msg=f"{seg_name} mode={mode}",
                )
                (y_pipe * grad_out).sum().backward()
                torch.testing.assert_close(x_t.grad, ref_dx, rtol=1e-5, atol=1e-5)
                for k in params_t:
                    torch.testing.assert_close(
                        params_t[k].grad, ref_grads[k], rtol=1e-5, atol=1e-5,
                        msg=f"{seg_name} mode={mode} param={k}",
                    )

        # Also check cp=1 with legacy 2-D (bsz, seq_len) segment_ids.
        blk_cp1 = _DocSensitiveCPBlock(dim, cp=1)
        seg_cp1 = seg_2d[:, :local_seq].contiguous()
        with set_unflatten_seq_len(local_seq):
            plan_cp1 = _prepare_moe_pipeline(
                [blk_cp1],
                x_ref.detach(),
                (None, positions, seg_cp1),
                pipeline_mode=1,
            )
            self.assertIsNotNone(plan_cp1)
            self.assertEqual(plan_cp1.arg_split_modes, ("keep", "local", "full_2d"))

        # Odd/single local sequence (B=1) and Ulysses CP must gate off cleanly.
        with set_unflatten_seq_len(full_seq):
            self.assertIsNone(
                _prepare_moe_pipeline(
                    [block],
                    torch.randn(local_seq, dim),
                    (None, positions[:local_seq], seg_1d[:full_seq]),
                    pipeline_mode=3,
                )
            )
            ulysses_blk = base_block_cls(dim)
            ulysses_blk.inner_attention = _FakeUlyssesCP(cp=2)
            self.assertIsNone(
                _prepare_moe_pipeline(
                    [ulysses_blk], x_ref.detach(), (), pipeline_mode=3
                )
            )
            # Under cp > 1, unrecognized per-token shapes (e.g. 2-D [B, local_seq])
            # must fail closed instead of falling back to "keep".
            unrecognized_local_2d = torch.zeros(bsz, local_seq, dtype=torch.int32)
            self.assertIsNone(
                _prepare_moe_pipeline(
                    [block],
                    x_ref.detach(),
                    (None, positions, unrecognized_local_2d),
                    pipeline_mode=3,
                )
            )
            unrecognized_local_3d = torch.zeros(
                bsz, local_seq, 4, dtype=torch.bfloat16
            )
            self.assertIsNone(
                _prepare_moe_pipeline(
                    [block],
                    x_ref.detach(),
                    (None, positions, unrecognized_local_3d),
                    pipeline_mode=3,
                )
            )
            small_non_seq = torch.zeros(1, 3, dtype=torch.float32)
            self.assertIsNotNone(
                _prepare_moe_pipeline(
                    [block],
                    x_ref.detach(),
                    (None, positions, small_non_seq),
                    pipeline_mode=3,
                )
            )


class _Fp8Experts(nn.Module):
    """Opts in to pre-quantized gathers like FP8 `TpuGroupedExperts`."""

    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.zeros(4, 2))
        self.w3 = nn.Parameter(torch.zeros(4, 2))

    def scan_prequantize_groups(self):
        return {"fp8_w13": ("w1", "w3")}

    @staticmethod
    def scan_prequantize(shard, all_gather, reduce_amax=None):
        del all_gather, reduce_amax
        return shard.to(torch.float8_e4m3fn), shard.abs().amax(0, keepdim=True)


class _RecordingFp8Experts(nn.Module):
    """FP8-opted-in experts that record the pre-quantized weight they get."""

    def __init__(self, seen, position, width):
        super().__init__()
        self.seen, self.position = seen, position
        self.w1 = nn.Parameter(torch.zeros(4, width))
        self.w3 = nn.Parameter(torch.zeros(4, width))
        self.register_buffer("fp8_w13_q", torch.empty(0), persistent=False)
        self.register_buffer("fp8_w13_scale", torch.empty(0), persistent=False)

    def scan_prequantize_groups(self):
        return {"fp8_w13": ("w1", "w3")}

    @staticmethod
    def scan_prequantize(shard, all_gather, reduce_amax=None):
        del all_gather, reduce_amax
        return shard.to(torch.float8_e4m3fn), shard.abs().amax(0, keepdim=True)

    def forward(self, h):
        self.seen.append((self.position, self.fp8_w13_q.detach().float().clone()))
        return h + 0 * (self.w1.sum() + self.w3.sum())


class _RecordingFp8Layer(nn.Module):
    def __init__(self, seen, position, width):
        super().__init__()
        self.moe = _RecordingFp8Experts(seen, position, width)

    def forward(self, h):
        return self.moe(h)


class TestPeriodicPrequantizedGathers(unittest.TestCase):
    """FP8 pre-quantized gathers in a periodic (hybrid-layer) scan body."""

    def _run_recording_stack(self, *, pipelined):
        """Runs a 2-position, 2-row stack through ``_run_periodic``'s scan.

        Each position's experts record the ``fp8_w13_q`` they are called with,
        so a test can check every layer got its own position's and row's FP8
        weights. ``pipelined`` routes the body through the MoE-pipeline path
        (``_params_for_pos``) instead of the plain loop.
        """
        seen = []
        widths = (2, 3)  # Different shapes, so the layers repeat with period 2.
        layers = _toy_layers(
            *(_RecordingFp8Layer(seen, p, widths[p]) for _ in range(2) for p in (0, 1))
        )
        stack = LayerStack(layers, holder=LayerStackHolder())
        stack.unregister_and_allocate()
        self.assertEqual(stack.period, 2)
        torch.manual_seed(0)
        stacks = {}
        for _, name, key in stack.entries:
            param = stack.holder_of(name)._parameters[key]
            with torch.no_grad():
                param.normal_()
            stacks[key] = param.detach().clone()
        stack.fsdp_plan = {key: self._spec() for _, _, key in stack.entries}

        def fake_scan(body, carry, xs, regions, **_kwargs):
            del regions
            n_rows = next(iter(xs.values())).shape[0]
            for row in range(n_rows):
                carry, _ = body(carry, {k: v[row] for k, v in xs.items()})
            return carry, None

        def fake_pipelined(
            carry,
            args,
            templates,
            params_for_pos,
            plan,
            *,
            save_outputs,
            kwargs,
            collect_load_stats=False,
            collect_drop_stats=False,
        ):
            del plan, save_outputs, collect_load_stats, collect_drop_stats
            for position, template in enumerate(templates):
                carry = torch.func.functional_call(
                    template, params_for_pos(position), (carry, *args), kwargs
                )
            return carry

        mod = "torchtitan.experiments.tpu.graph_trainer.layer_stack"
        with (
            patch(f"{mod}.scan_with_remat_policy", side_effect=fake_scan),
            patch(f"{mod}.gather_slice", side_effect=lambda t, spec: t),
            patch(f"{mod}.gather_like", side_effect=lambda t, spec: t),
            patch(
                f"{mod}._prepare_moe_pipeline",
                return_value=object() if pipelined else None,
            ),
            patch(f"{mod}._run_moe_pipelined_layers", side_effect=fake_pipelined),
        ):
            stack._run_periodic(
                torch.zeros(3, 4, requires_grad=True), use_scan=True
            )
        return seen, stacks

    def test_run_periodic_feeds_each_layer_its_own_fp8_weights(self):
        # The scan body must pass `_periodic_prequantized`'s output as `extra`,
        # and `body` must merge position p's dict (not position 0's) into
        # position p's layer, row by row, on both body paths.
        for pipelined in (False, True):
            with self.subTest(pipelined=pipelined):
                seen, stacks = self._run_recording_stack(pipelined=pipelined)
                want = [
                    (
                        p,
                        torch.cat(
                            [
                                stacks[f"p{p}__moe__w1"][row],
                                stacks[f"p{p}__moe__w3"][row],
                            ],
                            dim=-1,
                        ).to(torch.float8_e4m3fn).float(),
                    )
                    for row in range(2)
                    for p in (0, 1)
                ]
                self.assertEqual([p for p, _ in seen], [p for p, _ in want])
                for (_, got), (p, ref) in zip(seen, want):
                    torch.testing.assert_close(got, ref, rtol=0, atol=0, msg=f"pos {p}")

    def test_empty_prequantize_group_is_skipped(self):
        class _EmptyGroup(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.zeros(4, 2))

            def scan_prequantize_groups(self):
                return {"fp8_none": ()}

            @staticmethod
            def scan_prequantize(shard, all_gather, reduce_amax=None):
                del shard, all_gather, reduce_amax
                raise AssertionError("an empty group must not be quantized")

        stack = self._stack({})
        plan = stack._plan_periodic_prequantized_gathers(
            [nn.ModuleDict({"moe": _EmptyGroup()}) for _ in range(2)], {}
        )
        self.assertEqual(plan, [])

    def _spec(self, group_name="edp_shard", sharded=True, gather_dim=0):
        return ScanFSDPSpec(
            group_name=group_name,
            group=object(),
            param_dtype=None,
            reduce_dtype=None,
            sharded=sharded,
            gather_dim=gather_dim,
        )

    def _stack(self, specs):
        stack = LayerStack(nn.ModuleDict(), holder=None)
        stack.entries = [
            (pos, f"moe.{w}", f"p{pos}__moe__{w}")
            for pos in range(2)
            for w in ("w1", "w3")
        ]
        stack.fsdp_plan = specs
        return stack

    def _templates(self):
        return [nn.ModuleDict({"moe": _Fp8Experts()}) for _ in range(2)]

    def test_every_position_gets_its_own_group(self):
        specs = {key: self._spec() for _, _, key in self._stack({}).entries}
        plan = self._stack(specs)._plan_periodic_prequantized_gathers(
            self._templates(), {}
        )
        self.assertEqual(
            [(p, prefix, keys) for p, prefix, keys, *_ in plan],
            [
                (0, "moe.fp8_w13", ["p0__moe__w1", "p0__moe__w3"]),
                (1, "moe.fp8_w13", ["p1__moe__w1", "p1__moe__w3"]),
            ],
        )

    def test_unsharded_flattened_or_mixed_groups_are_skipped(self):
        keys = [key for _, _, key in self._stack({}).entries]
        for name, specs, layer_shapes in (
            ("unsharded", {k: self._spec(sharded=False) for k in keys}, {}),
            ("gather_dim", {k: self._spec(gather_dim=1) for k in keys}, {}),
            (
                "mixed groups",
                {k: self._spec(group_name=k[:2]) for k in keys}
                | {"p0__moe__w3": self._spec(group_name="other")},
                {},
            ),
            (
                "flattened",
                {k: self._spec() for k in keys},
                {"p0__moe__w1": (4, 2)},
            ),
        ):
            with self.subTest(name):
                plan = self._stack(specs)._plan_periodic_prequantized_gathers(
                    self._templates(), layer_shapes
                )
                self.assertNotIn(0, [p[0] for p in plan], name)

    def test_single_template_and_periodic_plans_agree(self):
        # Both scans pick groups with one planner, so a layout one accepts
        # (or skips) is accepted (or skipped) by the other.
        names = ["moe.w1", "moe.w3"]
        for name, spec, flattened in (
            ("sharded", self._spec(), False),
            ("unsharded", self._spec(sharded=False), False),
            ("gather_dim", self._spec(gather_dim=1), False),
            ("flattened", self._spec(), True),
        ):
            with self.subTest(name):
                periodic = self._stack(
                    {key: spec for _, _, key in self._stack({}).entries}
                )
                got_periodic = periodic._plan_periodic_prequantized_gathers(
                    self._templates(),
                    {"p0__moe__w1": (4, 2)} if flattened else {},
                )
                single = LayerStack(nn.ModuleDict(), holder=None)
                single.names = names
                single.fsdp_plan = {"moe__w1": spec, "moe__w3": spec}
                got_single = single._plan_prequantized_gathers(
                    self._templates()[0],
                    {"moe.w1": (4, 2)} if flattened else {},
                )
                self.assertEqual(
                    [(prefix, ns) for prefix, ns, *_ in got_single],
                    [("moe.fp8_w13", names)] if name == "sharded" else [],
                )
                self.assertEqual(
                    0 in [p[0] for p in got_periodic], name == "sharded"
                )

    def test_row_quantizes_each_position_from_its_own_shards(self):
        specs = {key: self._spec() for _, _, key in self._stack({}).entries}
        stack = self._stack(specs)
        plan = stack._plan_periodic_prequantized_gathers(self._templates(), {})
        slices = {key: torch.randn(4, 2) for _, _, key in stack.entries}
        with patch(
            "torchtitan.experiments.tpu.graph_trainer.layer_stack.gather_like"
        ):
            extra = stack._periodic_prequantized(slices, plan)
        self.assertEqual(set(extra), {0, 1})
        for pos in (0, 1):
            self.assertEqual(
                set(extra[pos]), {"moe.fp8_w13_q", "moe.fp8_w13_scale"}
            )
            want = torch.cat(
                [slices[f"p{pos}__moe__w1"], slices[f"p{pos}__moe__w3"]], dim=-1
            )
            torch.testing.assert_close(
                extra[pos]["moe.fp8_w13_q"].float(),
                want.to(torch.float8_e4m3fn).float(),
            )


class TestPipelineBarrierDispatch(unittest.TestCase):
    """`_pipeline_barrier_tie_dispatch` on BF16 and quantized dispatch outputs."""

    def test_bf16_dispatch_matches_plain_tie(self):
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _pipeline_barrier_tie_dispatch,
        )

        x = torch.randn(8, 16, requires_grad=True)
        s = torch.randn(8, 2, requires_grad=True)
        out = _pipeline_barrier_tie_dispatch(2, x, s)
        self.assertEqual(len(out), 2)
        self.assertTrue(torch.equal(out[0], x))
        self.assertTrue(torch.equal(out[1], s))

    def test_quantized_dispatch_routes_carrier_gradient(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            _EpGradReduceScatterCarrier,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _pipeline_barrier_tie_dispatch,
        )

        x = torch.randn(8, 4, 128, dtype=torch.bfloat16, requires_grad=True)
        carrier = _EpGradReduceScatterCarrier.apply(x, None, None)
        self.assertEqual(carrier.shape, x.shape)
        self.assertEqual(carrier.stride(), (0, 0, 0))  # storage-free
        x_q = torch.randn(8, 512).to(torch.float8_e4m3fn)
        x_scale = torch.ones(8)
        scores = torch.randn(8, 2, requires_grad=True)
        normed = torch.randn(8, 512, requires_grad=True)
        for mode in (0, 1, 2):
            (q2, s2, c2), sc2, nb2 = _pipeline_barrier_tie_dispatch(
                mode, (x_q, x_scale, carrier), scores, normed
            )
            self.assertFalse(q2.requires_grad)
            self.assertFalse(s2.requires_grad)
            self.assertTrue(c2.requires_grad)
            self.assertEqual(q2.dtype, torch.float8_e4m3fn)
            self.assertTrue(torch.equal(q2.view(torch.uint8), x_q.view(torch.uint8)))
            g = torch.randn(8, 4, 128, dtype=torch.bfloat16)
            x.grad = scores.grad = normed.grad = None
            torch.autograd.backward(
                [c2, sc2.sum(), nb2.sum()], [g, None, None]
            )
            # With no EP mesh the carrier's reduce-scatter is the identity.
            self.assertTrue(torch.equal(x.grad, g))
            self.assertTrue(torch.equal(scores.grad, torch.ones_like(scores)))
            self.assertTrue(torch.equal(normed.grad, torch.ones_like(normed)))

    def test_carrier_barrier_keeps_a_non_grad_carrier_non_differentiable(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            _EpGradReduceScatterCarrier,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _pipeline_barrier_tie_dispatch,
        )

        # Tokens that need no gradient give a carrier that needs none; the
        # barrier must not turn it into one that does because the other tied
        # tensors (the scores) need gradients.
        x = torch.randn(8, 512, dtype=torch.bfloat16)
        carrier = _EpGradReduceScatterCarrier.apply(x, None, None)
        self.assertFalse(carrier.requires_grad)
        x_q = torch.randn(8, 512).to(torch.float8_e4m3fn)
        scores = torch.randn(8, 2, requires_grad=True)
        for mode in (1, 2):
            (q2, _, c2), sc2 = _pipeline_barrier_tie_dispatch(
                mode, (x_q, torch.ones(8), carrier), scores
            )
            self.assertFalse(c2.requires_grad)
            self.assertEqual(c2.stride(), (0, 0))
            self.assertFalse(q2.requires_grad)
            self.assertTrue(sc2.requires_grad)
            sc2.sum().backward()
            self.assertTrue(torch.equal(scores.grad, torch.ones_like(scores)))
            scores.grad = None

    @staticmethod
    def _recording_barrier(calls):
        """Stand-in for ``torch.tpu.ops.optimization_barrier`` that records."""

        def optimization_barrier(tensors):
            calls.append(list(tensors))
            return list(tensors)

        return patch.object(
            torch,
            "tpu",
            new=type("tpu", (), {"ops": type("ops", (), {
                "optimization_barrier": staticmethod(optimization_barrier)
            })}),
            create=True,
        )

    def _quantized_disp(self, rows=16, dim=256):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            TpuEpDispatchMetadata,
            _EpGradReduceScatterCarrier,
        )

        x = torch.randn(rows, dim, dtype=torch.bfloat16, requires_grad=True)
        carrier = _EpGradReduceScatterCarrier.apply(x, None, None)
        meta = TpuEpDispatchMetadata(
            token_indices_experts_sorted_N=torch.arange(rows),
            valid_count=torch.tensor(rows),
            dropped_count=torch.tensor(0),
            lhs_q_RD=torch.randn(rows, dim).to(torch.float8_e4m3fn),
            lhs_scale_R=torch.rand(rows, 1) + 0.5,
        )
        return x, (carrier, torch.full((4,), rows // 4), meta)

    def test_routed_barrier_ties_quantized_rows_not_the_carrier(self):
        """Pipeline mode 1 ties the e4m3 rows the GEMM reads, never the carrier."""
        from torchtitan.experiments.tpu.graph_trainer import layer_stack

        for mode in (1, 2):
            x, disp = self._quantized_disp()
            carrier, counts, meta = disp
            normed = torch.randn(16, 256, requires_grad=True)
            calls = []
            with (
                patch.object(layer_stack, "_can_emit_tpu_barrier", return_value=True),
                self._recording_barrier(calls),
            ):
                (c2, counts2, meta2), normed2 = (
                    layer_stack._pipeline_barrier_tie_routed(mode, disp, normed)
                )
                # Forward: one barrier over the rows, their scales and the
                # rest; the storage-free carrier is not among them.
                self.assertEqual(len(calls), 1)
                tied = calls[0]
                self.assertIs(tied[0], meta.lhs_q_RD)
                self.assertIs(tied[1], meta.lhs_scale_R)
                self.assertIs(tied[2], normed)
                self.assertTrue(all(0 not in t.stride() for t in tied))
                # The metadata carries the tied rows; the carrier and counts
                # pass through, the carrier still storage-free.
                self.assertIsNot(meta2, meta)
                self.assertEqual(meta2.lhs_q_RD.dtype, torch.float8_e4m3fn)
                self.assertFalse(meta2.lhs_q_RD.requires_grad)
                self.assertFalse(meta2.lhs_scale_R.requires_grad)
                self.assertIs(counts2, counts)
                self.assertEqual(c2.stride(), (0, 0))
                self.assertTrue(c2.requires_grad)
                g = torch.randn(16, 256, dtype=torch.bfloat16)
                torch.autograd.backward([c2, normed2.sum()], [g, None])
            # Backward: mode 2 ties the carrier's gradient with normed's.
            self.assertEqual(len(calls), 2 if mode == 2 else 1)
            if mode == 2:
                self.assertEqual(len(calls[1]), 2)
                self.assertTrue(torch.equal(calls[1][0], g))
            self.assertTrue(torch.equal(x.grad, g))
            self.assertTrue(torch.equal(normed.grad, torch.ones_like(normed)))

    def test_routed_barrier_ties_bf16_routed_rows_as_before(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            TpuEpDispatchMetadata,
        )
        from torchtitan.experiments.tpu.graph_trainer import layer_stack

        routed = torch.randn(16, 256, requires_grad=True)
        meta = TpuEpDispatchMetadata(
            token_indices_experts_sorted_N=torch.arange(16),
            valid_count=torch.tensor(16),
            dropped_count=torch.tensor(0),
        )
        normed = torch.randn(16, 256, requires_grad=True)
        calls = []
        with (
            patch.object(layer_stack, "_can_emit_tpu_barrier", return_value=True),
            self._recording_barrier(calls),
        ):
            (r2, _, meta2), _ = layer_stack._pipeline_barrier_tie_routed(
                1, (routed, None, meta), normed
            )
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], routed)
        self.assertIs(calls[0][1], normed)
        self.assertIs(meta2, meta)
        self.assertTrue(torch.equal(r2, routed))
        # Mode 0 is a no-op.
        disp = (routed, None, meta)
        out_disp, out_normed = layer_stack._pipeline_barrier_tie_routed(
            0, disp, normed
        )
        self.assertIs(out_disp, disp)
        self.assertIs(out_normed, normed)


class _ScanEpStatsTestMixin:
    """Shared traceable EP scan test harness for load and drop stats."""

    def setUp(self):
        torch._dynamo.reset()

    def tearDown(self):
        torch._dynamo.reset()
        import gc
        gc.collect()

    def _make_traceable_ep_components(
        self,
        *,
        dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 2,
        ep_transport: str = "ring_of_experts",
        ep_capacity_factor: float | None = None,
        ep_overflow_mode: str = "drop",
        num_token_chunks: int = 1,
    ):
        """Builds a traceable ``TpuRoutedExperts`` simulating an EP=2 rank.

        Keeps the real ``TpuRoutedExperts`` forward, chunk loop, staged
        pipeline helpers, and ``_update_ep_load_stats`` while using pure
        traceable PyTorch ops inside the dispatcher, so
        ``scan_with_remat_policy`` runs forward and backward on CPU.
        """
        from types import SimpleNamespace
        from torchtitan.experiments.tpu.components import token_dispatcher as td
        from torchtitan.models.common.moe import GroupedExperts

        local_e = num_experts // 2

        class _TraceableEpDispatcher(td.TpuAllToAllTokenDispatcher):
            @dataclasses.dataclass(kw_only=True, slots=True)
            class Config(td.TpuAllToAllTokenDispatcher.Config):
                pass

            def ring_of_experts_unsupported_reason(
                self, device_type: str, hidden_dim: int | None = None
            ) -> str | None:
                del device_type, hidden_dim
                return None

            def _make_meta(self, ids_TK: torch.Tensor, scores_TK: torch.Tensor):
                # Count routes targeting local experts [0, local_e).
                with torch.no_grad():
                    local_mask = ids_TK < local_e
                    routed = local_mask.to(torch.int32).sum(dtype=torch.int32)
                    if self.ep_capacity_factor is not None:
                        routes = ids_TK.shape[0] * self.top_k
                        cap = max(1, int(routes * self.ep_capacity_factor))
                        valid = torch.clamp(routed, max=cap)
                        over = routed - valid
                    else:
                        cap = 0
                        valid = routed
                        over = valid.new_zeros(())
                    if (
                        self.ep_overflow_mode == "chunked"
                        and self.ep_capacity_factor is not None
                    ):
                        dropped = valid.new_zeros(())
                        overflow = SimpleNamespace(count_total=routed, cap=cap)
                    else:
                        dropped = over
                        overflow = None
                return td.TpuEpDispatchMetadata(
                    token_indices_experts_sorted_N=ids_TK,
                    valid_count=valid,
                    dropped_count=dropped,
                    row_scale_R=scores_TK.sum(dim=-1),
                    overflow=overflow,
                )

            def dispatch(
                self,
                x_TD,
                topk_scores_TK,
                topk_expert_ids_TK,
                num_local_tokens_per_expert_E,
            ):
                del num_local_tokens_per_expert_E
                meta = self._make_meta(topk_expert_ids_TK, topk_scores_TK)
                return x_TD, topk_scores_TK, meta

            def combine(self, routed_output_RD, metadata, x_TD):
                del metadata, x_TD
                return routed_output_RD

            def dispatch_roe_ag(self, x_TD, topk_scores_TK, topk_expert_ids_TK):
                return x_TD, topk_scores_TK, topk_expert_ids_TK

            def dispatch_roe_gather(
                self, x_all_GD, scores_all_GK, ids_all_GK, x_TD
            ):
                del x_TD
                meta = self._make_meta(ids_all_GK, scores_all_GK)
                return x_all_GD, scores_all_GK, meta

            def _roe_unsort_only(self, routed_output_RD, metadata, x_TD):
                del metadata, x_TD
                return routed_output_RD

            def combine_roe_rs(self, partial_GD, x_TD):
                del x_TD
                return partial_GD

        class _TraceableInnerExperts(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.empty(dim, hidden_dim))
                self.w2 = nn.Parameter(torch.empty(hidden_dim, dim))

            def overflow_tail_weights(self, pre_unsharded_weights=None):
                del pre_unsharded_weights
                return (self.w1, self.w1, self.w2)

            def forward(self, x_RD, scores_or_counts, row_scale_R=None, **_kw):
                scale = (
                    row_scale_R.unsqueeze(-1)
                    if row_scale_R is not None
                    else scores_or_counts.sum(dim=-1, keepdim=True)
                )
                return (torch.relu(x_RD @ self.w1) @ self.w2) * scale

        routed = td.TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=dim, hidden_dim=hidden_dim, num_experts=local_e
            ),
            token_dispatcher=_TraceableEpDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
                ep_transport=ep_transport,
                ep_capacity_factor=ep_capacity_factor,
                ep_overflow_mode=ep_overflow_mode,
            ),
            scale_before_down_proj=True,
            num_token_chunks=num_token_chunks,
            max_inflight_chunks=2,
        ).build()
        routed.inner_experts = _TraceableInnerExperts()
        fake_ep_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0)
        routed.token_dispatcher.ep_mesh = fake_ep_mesh
        routed._ep_mesh = fake_ep_mesh
        return routed

    def _build_scan_decoder_pair(
        self,
        layer_specs: list[tuple[str, int]],
        *,
        segment_lengths: tuple[int, ...],
        dim: int = 8,
        num_experts: int = 4,
        top_k: int = 2,
        ep_transport: str = "ring_of_experts",
        ep_capacity_factor: float | None = None,
        ep_overflow_mode: str = "drop",
        num_token_chunks: int = 1,
        use_stock_moe: bool = False,
        moe_pipeline: int = 0,
    ):
        """Builds matching (unstacked, stacked_loop, scanned) decoders."""
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            StackedLayers,
        )
        from torchtitan.models.common.moe import _tokens_per_expert, MoE

        make_routed = self._make_traceable_ep_components

        class _DenseBlock(nn.Module):
            def __init__(self, hidden_dim: int):
                super().__init__()
                self.w1 = nn.Linear(dim, hidden_dim, bias=False)
                self.w2 = nn.Linear(hidden_dim, dim, bias=False)

            def forward(self, x):
                return x + 0.1 * self.w2(torch.relu(self.w1(x)))

        class _SimpleRouter(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(dim, num_experts, bias=False)

            def forward(
                self,
                x_TD,
                _expert_bias_E=None,
                *,
                padding_mask_T=None,
                **_kwargs,
            ):
                del _expert_bias_E, padding_mask_T
                logits = self.gate(x_TD)
                scores, ids = torch.topk(
                    torch.softmax(logits, dim=-1), top_k, dim=-1
                )
                counts = _tokens_per_expert(ids, num_experts)
                return scores, ids, counts

        class _StockMoeWrapper(MoE):
            def __init__(self, hidden_dim: int, overflow_mode: str):
                nn.Module.__init__(self)
                self.router = _SimpleRouter()
                self.routed_experts = make_routed(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    ep_transport=ep_transport,
                    ep_capacity_factor=ep_capacity_factor,
                    ep_overflow_mode=overflow_mode,
                    num_token_chunks=num_token_chunks,
                )
                self.shared_experts = nn.Linear(dim, dim, bias=False)
                self.expert_bias_E = None
                self.load_balance_coeff = None
                self.skip_padding_tokens = False
                self.register_buffer(
                    "tokens_per_expert_E",
                    torch.zeros(num_experts, dtype=torch.float32),
                )

        class _MoeBlock(nn.Module):
            def __init__(self, hidden_dim: int, overflow_mode: str):
                super().__init__()
                self.attn = nn.Linear(dim, dim, bias=False)
                if use_stock_moe:
                    self.moe = _StockMoeWrapper(hidden_dim, overflow_mode)
                    self.moe.eval()
                else:
                    self.gate = nn.Linear(dim, num_experts, bias=False)
                    self.routed = make_routed(
                        dim=dim,
                        hidden_dim=hidden_dim,
                        num_experts=num_experts,
                        top_k=top_k,
                        ep_transport=ep_transport,
                        ep_capacity_factor=ep_capacity_factor,
                        ep_overflow_mode=overflow_mode,
                        num_token_chunks=num_token_chunks,
                    )

            def forward(self, x):
                h = x + 0.1 * self.attn(x)
                if use_stock_moe:
                    h_TD = h.reshape(-1, h.shape[-1])
                    return h + self.moe(h_TD).reshape_as(h)
                logits = self.gate(h)
                scores, ids = torch.topk(
                    torch.softmax(logits, dim=-1), top_k, dim=-1
                )
                counts = _tokens_per_expert(ids, num_experts)
                return h + 0.1 * self.routed(h, scores, ids, counts)

        class _MiniDecoder(nn.Module):
            def __init__(self, layers_dict):
                super().__init__()
                self.layers = nn.ModuleDict(layers_dict)

            def init_states(self, **_kwargs):
                pass

            def forward(self, x):
                if isinstance(self.layers, StackedLayers):
                    return self.layers(x)
                for layer in self.layers.values():
                    x = layer(x)
                return x

        def _make_layers():
            return {
                str(i): (
                    _DenseBlock(hdim)
                    if kind == "dense"
                    else _MoeBlock(
                        hdim,
                        "chunked" if kind == "moe_chunked" else ep_overflow_mode,
                    )
                )
                for i, (kind, hdim) in enumerate(layer_specs)
            }

        torch.manual_seed(2026)
        unstacked = _MiniDecoder(_make_layers())
        with torch.no_grad():
            for p in unstacked.parameters():
                p.normal_(std=0.25)

        def _make_stacked(use_scan: bool):
            m = _MiniDecoder(_make_layers())
            keys = list(m.layers.keys())
            stacks, start = [], 0
            for idx, length in enumerate(segment_lengths):
                seg = nn.ModuleDict(
                    {k: m.layers[k] for k in keys[start : start + length]}
                )
                start += length
                holder = LayerStackHolder()
                setattr(m, f"layer_stacks_{idx}", holder)
                stack = LayerStack(seg, holder, moe_pipeline=moe_pipeline)
                stack.unregister_and_allocate()
                with stack.unrolled():
                    for k, mod in seg.items():
                        mod.load_state_dict(unstacked.layers[k].state_dict())
                stack.install(m)
                stacks.append(stack)
            m.layers = StackedLayers(m.layers, stacks, use_scan=use_scan)
            return m

        return unstacked, _make_stacked(False), _make_stacked(True)


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestScanEpLoadStats(_ScanEpStatsTestMixin, unittest.TestCase):
    """Layer-scan parity for ``log_required_ep_capacity_factor``."""

    def test_segmented_scan_ep_load_stats_match_unstacked(self):
        """Segmented scan (1 dense + 3 MoE, as DSv3) matches unstacked."""
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_load_stat_tensors,
            configure_ep_load_stats,
        )
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        layer_specs = [("dense", 12), ("moe", 12), ("moe", 12), ("moe", 12)]
        torch.manual_seed(99)
        x_base = torch.randn(16, 8)
        grad_out = torch.randn(16, 8)

        for transport in ("ring_of_experts", "ragged_all_to_all"):
            for capacity_factor, num_chunks in ((None, 1), (0.75, 2)):
                torch._dynamo.reset()
                unstacked, stacked, scanned = self._build_scan_decoder_pair(
                    layer_specs,
                    segment_lengths=(1, 3),
                    ep_transport=transport,
                    ep_capacity_factor=capacity_factor,
                    num_token_chunks=num_chunks,
                )
                for m in (unstacked, stacked, scanned):
                    self.assertTrue(configure_ep_load_stats([m], enabled=True))

                xs = [x_base.clone().requires_grad_(True) for _ in range(3)]
                ys_shapes: list[tuple[int, ...]] = []
                orig_scan = ls.scan_with_remat_policy

                def _recording_scan(*args, **kwargs):
                    carry, ys = orig_scan(*args, **kwargs)
                    ys_shapes.append(tuple(ys.shape))
                    return carry, ys

                y_ref = unstacked(xs[0])
                (y_ref * grad_out).sum().backward()
                (ref_stats,) = collect_ep_load_stat_tensors([unstacked])

                y_stk = stacked(xs[1])
                (y_stk * grad_out).sum().backward()
                (stk_stats,) = collect_ep_load_stat_tensors([stacked])

                with patch.object(
                    ls, "scan_with_remat_policy", side_effect=_recording_scan
                ):
                    y_scn = scanned(xs[2])
                (y_scn * grad_out).sum().backward()
                (scn_stats,) = collect_ep_load_stat_tensors([scanned])

                msg = (
                    f"transport={transport} cf={capacity_factor} "
                    f"chunks={num_chunks}"
                )
                torch.testing.assert_close(y_stk, y_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(y_scn, y_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    xs[1].grad, xs[0].grad, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    xs[2].grad, xs[0].grad, rtol=1e-5, atol=1e-5
                )
                self.assertEqual(stk_stats.dtype, torch.int32, msg=msg)
                self.assertEqual(scn_stats.dtype, torch.int32, msg=msg)
                self.assertEqual(scn_stats.shape, (3, 2), msg=msg)
                want = ref_stats.tolist()
                self.assertEqual(stk_stats.tolist(), want, msg=msg)
                self.assertEqual(scn_stats.tolist(), want, msg=msg)
                # Dense segment kept scalar y; MoE segment emitted [3, 1, 2].
                self.assertEqual(ys_shapes, [(1,), (3, 1, 2)], msg=msg)
                dense_stack = scanned.layers.stacks[0]
                self.assertIsNone(dense_stack._last_ep_load_stats_L2)

                # Flag off: scan outputs return to 0-D scalars on both segments.
                self.assertFalse(
                    configure_ep_load_stats([scanned], enabled=False)
                )
                ys_shapes.clear()
                x_off = x_base.clone().requires_grad_(True)
                with patch.object(
                    ls, "scan_with_remat_policy", side_effect=_recording_scan
                ):
                    y_off = scanned(x_off)
                (y_off * grad_out).sum().backward()
                torch.testing.assert_close(y_off, y_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    x_off.grad, xs[0].grad, rtol=1e-5, atol=1e-5
                )
                self.assertEqual(ys_shapes, [(1,), (3,)], msg=msg)
                self.assertEqual(collect_ep_load_stat_tensors([scanned]), [])

    def test_periodic_scan_ep_load_stats_match_unstacked(self):
        """Periodic scan (period 2, all-MoE and mixed) matches unstacked."""
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_load_stat_tensors,
            configure_ep_load_stats,
        )
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        torch.manual_seed(101)
        x_base = torch.randn(16, 8)
        grad_out = torch.randn(16, 8)

        layouts = [
            # All-MoE, period 2 (alternating widths), 4 MoE layers.
            (
                "all_moe_p2",
                [("moe", 8), ("moe", 12), ("moe", 8), ("moe", 12)],
                4,
                (2, 2, 2),
            ),
            # Dense and MoE, period 2: MoE layers at indices 1 and 3.
            (
                "mixed_p2",
                [("dense", 8), ("moe", 12), ("dense", 8), ("moe", 12)],
                2,
                (2, 1, 2),
            ),
        ]
        for name, layer_specs, n_moe, expected_ys_shape in layouts:
            for capacity_factor, num_chunks in ((None, 1), (0.75, 2)):
                torch._dynamo.reset()
                unstacked, stacked, scanned = self._build_scan_decoder_pair(
                    layer_specs,
                    segment_lengths=(4,),
                    ep_capacity_factor=capacity_factor,
                    num_token_chunks=num_chunks,
                )
                for m in (unstacked, stacked, scanned):
                    self.assertTrue(configure_ep_load_stats([m], enabled=True))

                xs = [x_base.clone().requires_grad_(True) for _ in range(3)]
                ys_shapes: list[tuple[int, ...]] = []
                orig_scan = ls.scan_with_remat_policy

                def _recording_scan(*args, **kwargs):
                    carry, ys = orig_scan(*args, **kwargs)
                    ys_shapes.append(tuple(ys.shape))
                    return carry, ys

                y_ref = unstacked(xs[0])
                (y_ref * grad_out).sum().backward()
                (ref_stats,) = collect_ep_load_stat_tensors([unstacked])

                y_stk = stacked(xs[1])
                (y_stk * grad_out).sum().backward()
                (stk_stats,) = collect_ep_load_stat_tensors([stacked])

                with patch.object(
                    ls, "scan_with_remat_policy", side_effect=_recording_scan
                ):
                    y_scn = scanned(xs[2])
                (y_scn * grad_out).sum().backward()
                (scn_stats,) = collect_ep_load_stat_tensors([scanned])

                msg = f"{name} cf={capacity_factor} chunks={num_chunks}"
                torch.testing.assert_close(y_stk, y_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(y_scn, y_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    xs[1].grad, xs[0].grad, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    xs[2].grad, xs[0].grad, rtol=1e-5, atol=1e-5
                )
                self.assertEqual(scn_stats.shape, (n_moe, 2), msg=msg)
                self.assertEqual(scn_stats.dtype, torch.int32, msg=msg)
                want = ref_stats.tolist()
                self.assertEqual(stk_stats.tolist(), want, msg=msg)
                self.assertEqual(scn_stats.tolist(), want, msg=msg)
                self.assertEqual(ys_shapes, [expected_ys_shape], msg=msg)

                # Flag off reverts to scalar y.
                self.assertFalse(
                    configure_ep_load_stats([scanned], enabled=False)
                )
                ys_shapes.clear()
                x_off = x_base.clone().requires_grad_(True)
                with patch.object(
                    ls, "scan_with_remat_policy", side_effect=_recording_scan
                ):
                    y_off = scanned(x_off)
                (y_off * grad_out).sum().backward()
                self.assertEqual(ys_shapes, [(2,)], msg=msg)
                self.assertEqual(collect_ep_load_stat_tensors([scanned]), [])

    def test_moe_pipeline_scan_ep_load_stats_modes_1_2_3(self):
        """2-microbatch MoE pipelining (modes 1-3) records each layer."""
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_load_stat_tensors,
            configure_ep_load_stats,
        )

        dynamo_config = torch._dynamo.config
        prev_skip = dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint
        dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        try:
            torch.manual_seed(303)
            # 3D [B=4, S=4, D=8]: divisible by 4 for mode 2 subchunks=2.
            x_base = torch.randn(4, 4, 8)
            grad_out = torch.randn(4, 4, 8)
            for name, layer_specs in (
                ("p1", [("moe", 12), ("moe", 12)]),
                ("p2", [("moe", 8), ("moe", 12), ("moe", 8), ("moe", 12)]),
            ):
                for mode in (1, 2, 3):
                    torch._dynamo.reset()
                    with self.subTest(name=name, mode=mode):
                        unstacked, _, scanned = self._build_scan_decoder_pair(
                            layer_specs,
                            segment_lengths=(len(layer_specs),),
                            ep_transport="ring_of_experts",
                            use_stock_moe=True,
                            moe_pipeline=mode,
                        )
                        self.assertTrue(
                            configure_ep_load_stats([scanned], enabled=True)
                        )
                        # Each layer's routed expert ids, [16, top_k].
                        ref_ids: dict[int, torch.Tensor] = {}

                        def _save_ids(i):
                            def hook(_module, _args, out):
                                ref_ids[i] = out[1].detach()

                            return hook

                        hooks = [
                            layer.moe.router.register_forward_hook(
                                _save_ids(int(k))
                            )
                            for k, layer in unstacked.layers.items()
                        ]
                        x_ref = x_base.clone().requires_grad_(True)
                        try:
                            y_ref = unstacked(x_ref)
                        finally:
                            for hook in hooks:
                                hook.remove()
                        (y_ref * grad_out).sum().backward()

                        x_scn = x_base.clone().requires_grad_(True)
                        y_scn = scanned(x_scn)
                        (y_scn * grad_out).sum().backward()
                        (scn_stats,) = collect_ep_load_stat_tensors([scanned])

                        msg = f"{name} mode={mode}"
                        torch.testing.assert_close(
                            y_scn, y_ref, rtol=1e-5, atol=1e-5, msg=msg
                        )
                        torch.testing.assert_close(
                            x_scn.grad,
                            x_ref.grad,
                            rtol=1e-5,
                            atol=1e-5,
                            msg=msg,
                        )
                        # Expected balanced share per microbatch/subchunk:
                        # total tokens = 16; modes 1 & 3 split into 2 MBs of 8
                        # tokens (balanced = 16); mode 2 into 4 subchunks of 4
                        # tokens (balanced = 8).
                        expected_balanced = 8 if mode == 2 else 16
                        self.assertEqual(
                            scn_stats.shape, (len(layer_specs), 2), msg=msg
                        )
                        self.assertEqual(scn_stats.dtype, torch.int32, msg=msg)
                        # Routed = the most local-expert routes (ids < 2 of
                        # 4 experts on rank 0) in any microbatch/subchunk,
                        # which split the flat tokens contiguously.
                        pieces = 4 if mode == 2 else 2
                        want = [
                            [
                                max(
                                    int((piece < 2).sum())
                                    for piece in ref_ids[i].chunk(pieces, dim=0)
                                ),
                                expected_balanced,
                            ]
                            for i in sorted(ref_ids)
                        ]
                        self.assertEqual(scn_stats.tolist(), want, msg=msg)
        finally:
            torch._dynamo.reset()
            dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
                prev_skip
            )


@patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
class TestScanEpDropStats(_ScanEpStatsTestMixin, unittest.TestCase):
    """Layer-scan parity for ``ep_drop_stats`` (and ``ep_received``)."""

    def test_segmented_scan_ep_drop_stats_match_unstacked(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_load_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
            configure_ep_load_stats,
        )
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        torch.manual_seed(401)
        x_base = torch.randn(4, 4, 8)
        grad_out = torch.randn(4, 4, 8)
        layer_specs = [
            ("dense", 10),
            ("dense", 10),
            ("moe", 12),
            ("moe", 12),
            ("moe", 12),
        ]
        for both_load_and_drop in (False, True):
            for num_chunks in (1, 2):
                torch._dynamo.reset()
                unstacked, stacked_loop, scanned = self._build_scan_decoder_pair(
                    layer_specs,
                    segment_lengths=(2, 3),
                    ep_transport="ring_of_experts",
                    ep_capacity_factor=0.25,
                    num_token_chunks=num_chunks,
                )
                for m in (unstacked, stacked_loop, scanned):
                    self.assertTrue(configure_ep_drop_stats([m], enabled=True))
                    if both_load_and_drop:
                        self.assertTrue(
                            configure_ep_load_stats([m], enabled=True)
                        )
                outs = []
                for m in (unstacked, stacked_loop, scanned):
                    x = x_base.clone().requires_grad_(True)
                    y = m(x)
                    (y * grad_out).sum().backward()
                    outs.append((y.detach(), x.grad.detach()))
                msg = f"both={both_load_and_drop} chunks={num_chunks}"
                for idx in (1, 2):
                    torch.testing.assert_close(
                        outs[idx][0], outs[0][0], rtol=1e-5, atol=1e-5, msg=msg
                    )
                    torch.testing.assert_close(
                        outs[idx][1], outs[0][1], rtol=1e-5, atol=1e-5, msg=msg
                    )
                (ref_drop,) = collect_ep_drop_stat_tensors([unstacked])
                (loop_drop,) = collect_ep_drop_stat_tensors([stacked_loop])
                (scn_drop,) = collect_ep_drop_stat_tensors([scanned])
                (ref_recv,) = collect_ep_received_stat_tensors([unstacked])
                (loop_recv,) = collect_ep_received_stat_tensors([stacked_loop])
                (scn_recv,) = collect_ep_received_stat_tensors([scanned])
                self.assertGreater(int(ref_drop[:, 0].sum()), 0, msg=msg)
                self.assertEqual(scn_drop.dtype, torch.int32, msg=msg)
                self.assertEqual(scn_drop.tolist(), ref_drop.tolist(), msg=msg)
                self.assertEqual(loop_drop.tolist(), ref_drop.tolist(), msg=msg)
                self.assertEqual(scn_recv.tolist(), ref_recv.tolist(), msg=msg)
                self.assertEqual(loop_recv.tolist(), ref_recv.tolist(), msg=msg)
                if both_load_and_drop:
                    (ref_load,) = collect_ep_load_stat_tensors([unstacked])
                    (scn_load,) = collect_ep_load_stat_tensors([scanned])
                    self.assertEqual(
                        scn_load.tolist(), ref_load.tolist(), msg=msg
                    )
                # Dense stack leaves drop stats untouched; scan template does
                # not retain traced tensors on self or its dispatcher.
                dense_stack, moe_stack = scanned.layers.stacks
                self.assertIsNone(dense_stack._last_ep_drop_stats_L2)
                routed_tmpl = moe_stack.template.routed
                self.assertIsNone(routed_tmpl._last_ep_drop_stats_2)
                self.assertIsNone(routed_tmpl.token_dispatcher.last_dropped_count)

                # Turning drop stats off restores scalar scan ys.
                self.assertFalse(
                    configure_ep_drop_stats([scanned], enabled=False)
                )
                if both_load_and_drop:
                    self.assertFalse(
                        configure_ep_load_stats([scanned], enabled=False)
                    )
                orig_scan = ls.scan_with_remat_policy
                ys_types = []

                def _rec_scan(body, init, xs, save_regions, **scan_kwargs):
                    c, ys = orig_scan(
                        body, init, xs, save_regions, **scan_kwargs
                    )
                    ys_types.append(type(ys))
                    return c, ys

                x_off = x_base.clone().requires_grad_(True)
                with patch.object(
                    ls, "scan_with_remat_policy", side_effect=_rec_scan
                ):
                    y_off = scanned(x_off)
                (y_off * grad_out).sum().backward()
                self.assertEqual(ys_types, [torch.Tensor, torch.Tensor], msg=msg)
                self.assertEqual(collect_ep_drop_stat_tensors([scanned]), [])

    def test_periodic_scan_ep_drop_stats_match_unstacked(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_load_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
            configure_ep_load_stats,
        )

        torch.manual_seed(402)
        x_base = torch.randn(4, 4, 8)
        grad_out = torch.randn(4, 4, 8)
        layer_specs = [
            ("dense", 10),
            ("moe", 12),
            ("dense", 10),
            ("moe", 12),
        ]
        for both in (False, True):
            torch._dynamo.reset()
            unstacked, stacked_loop, scanned = self._build_scan_decoder_pair(
                layer_specs,
                segment_lengths=(4,),
                ep_transport="ring_of_experts",
                ep_capacity_factor=0.25,
            )
            for m in (unstacked, stacked_loop, scanned):
                self.assertTrue(configure_ep_drop_stats([m], enabled=True))
                if both:
                    self.assertTrue(configure_ep_load_stats([m], enabled=True))
            for m in (unstacked, stacked_loop, scanned):
                x = x_base.clone().requires_grad_(True)
                y = m(x)
                (y * grad_out).sum().backward()
            (ref_drop,) = collect_ep_drop_stat_tensors([unstacked])
            (loop_drop,) = collect_ep_drop_stat_tensors([stacked_loop])
            (scn_drop,) = collect_ep_drop_stat_tensors([scanned])
            (ref_recv,) = collect_ep_received_stat_tensors([unstacked])
            (scn_recv,) = collect_ep_received_stat_tensors([scanned])
            self.assertGreater(int(ref_drop[:, 0].sum()), 0)
            self.assertEqual(scn_drop.tolist(), ref_drop.tolist())
            self.assertEqual(loop_drop.tolist(), ref_drop.tolist())
            self.assertEqual(scn_recv.tolist(), ref_recv.tolist())
            if both:
                (ref_load,) = collect_ep_load_stat_tensors([unstacked])
                (scn_load,) = collect_ep_load_stat_tensors([scanned])
                self.assertEqual(scn_load.tolist(), ref_load.tolist())

    def test_moe_pipeline_scan_ep_drop_stats_modes_1_2_3(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_load_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
            configure_ep_load_stats,
        )

        dynamo_config = torch._dynamo.config
        prev_skip = dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint
        dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        try:
            torch.manual_seed(403)
            x_base = torch.randn(4, 4, 8)
            grad_out = torch.randn(4, 4, 8)
            for name, layer_specs in (
                ("p1", [("moe", 12), ("moe", 12)]),
                ("p2", [("moe", 8), ("moe", 12), ("moe", 8), ("moe", 12)]),
            ):
                for mode in (1, 2, 3):
                    for both in (False, True):
                        torch._dynamo.reset()
                        with self.subTest(name=name, mode=mode, both=both):
                            unstacked, _, scanned = (
                                self._build_scan_decoder_pair(
                                    layer_specs,
                                    segment_lengths=(len(layer_specs),),
                                    ep_transport="ring_of_experts",
                                    ep_capacity_factor=0.25,
                                    use_stock_moe=True,
                                    moe_pipeline=mode,
                                )
                            )
                            self.assertTrue(
                                configure_ep_drop_stats([scanned], enabled=True)
                            )
                            if both:
                                self.assertTrue(
                                    configure_ep_load_stats(
                                        [scanned], enabled=True
                                    )
                                )
                            ref_ids: dict[int, torch.Tensor] = {}

                            def _save_ids(i):
                                def hook(_module, _args, out):
                                    ref_ids[i] = out[1].detach()

                                return hook

                            hooks = [
                                layer.moe.router.register_forward_hook(
                                    _save_ids(int(k))
                                )
                                for k, layer in unstacked.layers.items()
                            ]
                            x_ref = x_base.clone().requires_grad_(True)
                            try:
                                y_ref = unstacked(x_ref)
                            finally:
                                for hook in hooks:
                                    hook.remove()
                            (y_ref * grad_out).sum().backward()

                            x_scn = x_base.clone().requires_grad_(True)
                            y_scn = scanned(x_scn)
                            (y_scn * grad_out).sum().backward()
                            (scn_drop,) = collect_ep_drop_stat_tensors(
                                [scanned]
                            )
                            (scn_recv,) = collect_ep_received_stat_tensors(
                                [scanned]
                            )

                            msg = f"{name} mode={mode} both={both}"
                            pieces = 4 if mode == 2 else 2
                            piece_routes = (16 // pieces) * 2
                            piece_cap = max(1, int(piece_routes * 0.25))
                            want_drop = []
                            want_recv = []
                            for i in sorted(ref_ids):
                                dropped_i = 0
                                recv_i = 0
                                for piece in ref_ids[i].chunk(pieces, dim=0):
                                    routed = int((piece < 2).sum())
                                    recv_i += routed
                                    dropped_i += max(0, routed - piece_cap)
                                want_drop.append([dropped_i, 32])
                                want_recv.append(recv_i)
                            self.assertGreater(
                                sum(r[0] for r in want_drop), 0, msg=msg
                            )
                            self.assertEqual(
                                scn_drop.tolist(), want_drop, msg=msg
                            )
                            self.assertEqual(
                                scn_recv.tolist(), want_recv, msg=msg
                            )
                            if both:
                                (scn_load,) = collect_ep_load_stat_tensors(
                                    [scanned]
                                )
                                self.assertEqual(
                                    scn_load.shape,
                                    (len(layer_specs), 2),
                                    msg=msg,
                                )
                            # No traced tensor leaked onto dispatcher.
                            for t in list(
                                scanned.layers.stacks[0].layers.values()
                            )[: scanned.layers.stacks[0].period]:
                                self.assertIsNone(
                                    t.moe.routed_experts.token_dispatcher.last_dropped_count,
                                    msg=msg,
                                )
        finally:
            torch._dynamo.reset()
            dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
                prev_skip
            )

    def test_cross_layer_scan_ep_drop_stats_match_pipeline3(self):
        from types import SimpleNamespace
        from torch._dynamo import config as dynamo_config
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        prev_skip = dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint
        dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        try:
            torch.manual_seed(409)
            x_base = torch.randn(4, 4, 8)
            grad_out = torch.randn(4, 4, 8)
            layer_specs = [("moe", 12), ("moe", 12), ("moe", 12)]
            torch._dynamo.reset()
            _, _, scanned_ref = self._build_scan_decoder_pair(
                layer_specs,
                segment_lengths=(len(layer_specs),),
                ep_transport="ring_of_experts",
                ep_capacity_factor=0.25,
                use_stock_moe=True,
                moe_pipeline=3,
            )
            _, _, scanned_xl = self._build_scan_decoder_pair(
                layer_specs,
                segment_lengths=(len(layer_specs),),
                ep_transport="ring_of_experts",
                ep_capacity_factor=0.25,
                use_stock_moe=True,
                moe_pipeline=3,
            )
            scanned_xl.layers.save_regions = (LAYER_OUTPUT,)
            scanned_xl.layers.cross_layer_moe_carry = True
            # `_TraceableEpDispatcher.dispatch_roe_ag` / `combine_roe_rs`
            # return 1x shapes, so set `ep_mesh.size() == 1` to match
            # `_roe_partial_shape` while keeping `local_e = num_experts // 2`
            # and `ep_capacity_factor = 0.25` drops intact.
            unit_ep_mesh = SimpleNamespace(
                size=lambda: 1, get_local_rank=lambda: 0
            )
            for dec in (scanned_ref, scanned_xl):
                for stack in dec.layers.stacks:
                    for layer in stack.layers.values():
                        layer.moe.routed_experts.token_dispatcher.ep_mesh = (
                            unit_ep_mesh
                        )
                        layer.moe.routed_experts._ep_mesh = unit_ep_mesh
            self.assertTrue(
                configure_ep_drop_stats([scanned_ref], enabled=True)
            )
            self.assertTrue(
                configure_ep_drop_stats([scanned_xl], enabled=True)
            )

            x_ref = x_base.clone().requires_grad_(True)
            y_ref = scanned_ref(x_ref)
            (y_ref * grad_out).sum().backward()
            (ref_drop,) = collect_ep_drop_stat_tensors([scanned_ref])
            (ref_recv,) = collect_ep_received_stat_tensors([scanned_ref])

            torch._dynamo.reset()
            x_xl = x_base.clone().requires_grad_(True)
            y_xl = scanned_xl(x_xl)
            (y_xl * grad_out).sum().backward()
            (xl_drop,) = collect_ep_drop_stat_tensors([scanned_xl])
            (xl_recv,) = collect_ep_received_stat_tensors([scanned_xl])

            self.assertGreater(int(ref_drop[:, 0].sum()), 0)
            self.assertEqual(xl_drop.dtype, torch.int32)
            self.assertEqual(xl_drop.tolist(), ref_drop.tolist())
            self.assertEqual(xl_recv.tolist(), ref_recv.tolist())
            torch.testing.assert_close(y_xl, y_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                x_xl.grad, x_ref.grad, rtol=1e-5, atol=1e-5
            )
            for t in list(scanned_xl.layers.stacks[0].layers.values())[:1]:
                self.assertIsNone(
                    t.moe.routed_experts.token_dispatcher.last_dropped_count
                )
        finally:
            torch._dynamo.reset()
            dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
                prev_skip
            )

    def test_prequantized_body_returns_ep_drop_stats_keyed_in_dict(self):
        from torchtitan.experiments.tpu.graph_trainer import layer_stack as ls

        stack = TestPrequantizedScanBody()._stack()
        stack.balanced_moes = ["moe"]
        load_stats = torch.tensor([[12.0, 8.0]])
        drop_stats = torch.tensor([[3.0, 16.0, 0.0, 11.0]])

        def quantize(shard, all_gather, reduce_amax=None):
            return shard.to(torch.float8_e4m3fn), shard.abs().amax(
                0, keepdim=True
            )

        prequant = [
            ("mlp.fp8_w13", ["mlp.w1", "mlp.w3"], None, quantize, None)
        ]
        slices = {
            "mlp__w1": torch.randn(2, 3),
            "mlp__w3": torch.randn(2, 5),
            "moe__expert_bias_E": torch.randn(4),
        }

        # Drop-only: always keyed in dict (never a bare tensor).
        stack_no_bal = TestPrequantizedScanBody()._stack()
        sb_drop_only = stack_no_bal._prequantized_scan_body(
            lambda carry, params: (carry + 1, drop_stats),
            prequant,
            has_load_stats=False,
            has_drop_stats=True,
        )
        _, y_drop = sb_drop_only(
            torch.zeros(2),
            {"mlp__w1": slices["mlp__w1"], "mlp__w3": slices["mlp__w3"]},
        )
        self.assertIsInstance(y_drop, dict)
        self.assertEqual(set(y_drop), {ls._EP_DROP_STATS_Y})
        c0, l0, d0 = ls._split_scan_ys_full(
            y_drop, has_load_stats=False, has_drop_stats=True
        )
        self.assertEqual(c0, {})
        self.assertIsNone(l0)
        self.assertIs(d0, drop_stats)

        # Load + drop + balancer counts together.
        def body_both(carry, params):
            params["moe.router.tokens_per_expert_E"].add_(2.0)
            return carry + 1, load_stats, drop_stats

        sb_both = stack._prequantized_scan_body(
            body_both, prequant, has_load_stats=True, has_drop_stats=True
        )
        _, y_both = sb_both(torch.zeros(2), slices)
        self.assertEqual(
            set(y_both),
            {
                "moe.router.tokens_per_expert_E",
                ls._EP_LOAD_STATS_Y,
                ls._EP_DROP_STATS_Y,
            },
        )
        c1, l1, d1 = ls._split_scan_ys_full(
            y_both, has_load_stats=True, has_drop_stats=True
        )
        self.assertEqual(set(c1), {"moe.router.tokens_per_expert_E"})
        self.assertIs(l1, load_stats)
        self.assertIs(d1, drop_stats)

    def test_scan_chunked_overflow_stats_homogeneous_and_mixed(self):
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_overflow_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
        )

        torch.manual_seed(404)
        x_base = torch.randn(4, 4, 8)
        grad_out = torch.randn(4, 4, 8)

        # 1. Homogeneous chunked segmented scan (all(overflow_mask) fast path).
        torch._dynamo.reset()
        unstacked, stacked_loop, scanned = self._build_scan_decoder_pair(
            [("dense", 10), ("moe", 12), ("moe", 12), ("moe", 12)],
            segment_lengths=(1, 3),
            ep_transport="ring_of_experts",
            ep_capacity_factor=0.25,
            ep_overflow_mode="chunked",
        )
        for m in (unstacked, stacked_loop, scanned):
            self.assertTrue(configure_ep_drop_stats([m], enabled=True))
        dense_stack, moe_stack = scanned.layers.stacks
        self.assertFalse(dense_stack.has_recording_ep_overflow_stats())
        self.assertTrue(moe_stack.has_recording_ep_overflow_stats())
        for m in (unstacked, stacked_loop, scanned):
            x = x_base.clone().requires_grad_(True)
            y = m(x)
            (y * grad_out).sum().backward()
        (ref_drop,) = collect_ep_drop_stat_tensors([unstacked])
        (scn_drop,) = collect_ep_drop_stat_tensors([scanned])
        (ref_ovf,) = collect_ep_overflow_stat_tensors([unstacked])
        (loop_ovf,) = collect_ep_overflow_stat_tensors([stacked_loop])
        (scn_ovf,) = collect_ep_overflow_stat_tensors([scanned])
        (ref_recv,) = collect_ep_received_stat_tensors([unstacked])
        (scn_recv,) = collect_ep_received_stat_tensors([scanned])
        self.assertEqual(int(scn_drop[:, 0].sum()), 0)
        self.assertGreater(int(ref_ovf.sum()), 0)
        self.assertEqual(scn_drop.tolist(), ref_drop.tolist())
        self.assertEqual(scn_ovf.tolist(), ref_ovf.tolist())
        self.assertEqual(loop_ovf.tolist(), ref_ovf.tolist())
        self.assertEqual(scn_recv.tolist(), ref_recv.tolist())
        self.assertIsNone(dense_stack._last_ep_overflow_L)

        # Disabling drop stats turns off overflow stat recording cleanly.
        self.assertFalse(configure_ep_drop_stats([scanned], enabled=False))
        self.assertFalse(moe_stack.has_recording_ep_overflow_stats())
        self.assertEqual(collect_ep_overflow_stat_tensors([scanned]), [])

        # 2. Mixed periodic scan (period=2: pos 0 drop, pos 1 chunked ->
        # exercises the partial any(overflow_mask) branch in _store_ep_drop_stats).
        torch._dynamo.reset()
        unstacked_m, stacked_m, scanned_m = self._build_scan_decoder_pair(
            [
                ("moe", 10),
                ("moe_chunked", 12),
                ("moe", 10),
                ("moe_chunked", 12),
            ],
            segment_lengths=(4,),
            ep_transport="ring_of_experts",
            ep_capacity_factor=0.25,
        )
        self.assertEqual(scanned_m.layers.stacks[0].period, 2)
        for m in (unstacked_m, stacked_m, scanned_m):
            self.assertTrue(configure_ep_drop_stats([m], enabled=True))
        self.assertTrue(
            scanned_m.layers.stacks[0].has_recording_ep_overflow_stats()
        )
        for m in (unstacked_m, stacked_m, scanned_m):
            x = x_base.clone().requires_grad_(True)
            y = m(x)
            (y * grad_out).sum().backward()
        (ref_drop_m,) = collect_ep_drop_stat_tensors([unstacked_m])
        (scn_drop_m,) = collect_ep_drop_stat_tensors([scanned_m])
        (ref_ovf_m,) = collect_ep_overflow_stat_tensors([unstacked_m])
        (loop_ovf_m,) = collect_ep_overflow_stat_tensors([stacked_m])
        (scn_ovf_m,) = collect_ep_overflow_stat_tensors([scanned_m])
        (ref_recv_m,) = collect_ep_received_stat_tensors([unstacked_m])
        (scn_recv_m,) = collect_ep_received_stat_tensors([scanned_m])
        self.assertEqual(scn_ovf_m.shape, (2,))
        self.assertGreater(int(ref_ovf_m.sum()), 0)
        self.assertGreater(int(ref_drop_m[:, 0].sum()), 0)
        self.assertEqual(scn_drop_m.tolist(), ref_drop_m.tolist())
        self.assertEqual(scn_ovf_m.tolist(), ref_ovf_m.tolist())
        self.assertEqual(loop_ovf_m.tolist(), ref_ovf_m.tolist())
        self.assertEqual(scn_recv_m.tolist(), ref_recv_m.tolist())

    def test_moe_pipeline_cp_chunked_overflow_mode3_and_drop_stats(self):
        """KVAllGather CP + capped chunked overflow works on mode 3 with exact stats and parity."""
        from types import SimpleNamespace
        from torchtitan.experiments.tpu.components.token_dispatcher import (
            collect_ep_drop_stat_tensors,
            collect_ep_load_stat_tensors,
            collect_ep_overflow_stat_tensors,
            collect_ep_received_stat_tensors,
            configure_ep_drop_stats,
            configure_ep_load_stats,
        )
        from torchtitan.experiments.tpu.components.unflatten_shim import (
            get_unflatten_seq_len,
        )
        from torchtitan.experiments.tpu.distributed.cp_attention import (
            KVAllGatherCPInnerAttention,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _mangle,
            _prepare_moe_pipeline,
            StackedLayers,
        )
        from torchtitan.models.common.moe import _tokens_per_expert, MoE

        dim, hidden_dim, num_experts, top_k = 8, 12, 4, 2
        cp, bsz, full_seq = 2, 4, 16
        local_seq = full_seq // cp
        tokens = bsz * local_seq
        make_routed = self._make_traceable_ep_components

        class _FakeCPMesh:
            def __init__(self, size: int):
                self._group = SimpleNamespace(size=lambda: size)

            def get_group(self):
                return self._group

        class _FakeKVAllGatherCP(KVAllGatherCPInnerAttention, nn.Module):
            def __init__(self, cp_size: int):
                nn.Module.__init__(self)
                self._cp_rank_mesh = _FakeCPMesh(cp_size)

        class _Router(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(dim, num_experts, bias=False)

            def forward(
                self,
                x_TD,
                _expert_bias_E=None,
                *,
                padding_mask_T=None,
                **_kwargs,
            ):
                del _expert_bias_E
                logits = self.gate(x_TD)
                scores, ids = torch.topk(
                    torch.softmax(logits, dim=-1), top_k, dim=-1
                )
                if padding_mask_T is not None:
                    scores = scores * (~padding_mask_T).unsqueeze(-1)
                counts = _tokens_per_expert(ids, num_experts)
                return scores, ids, counts

        class _ChunkedStockMoe(MoE):
            def __init__(self, *, enable_chunked_tc: bool):
                nn.Module.__init__(self)
                self.router = _Router()
                routed = make_routed(
                    dim=dim,
                    hidden_dim=hidden_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    ep_transport="ring_of_experts",
                    ep_capacity_factor=0.25,
                    ep_overflow_mode="chunked",
                )
                if enable_chunked_tc:
                    routed.inner_experts.overflow_tail_weights_from_params = (
                        lambda params: (params["w1"], params["w1"], params["w2"])
                    )
                    orig_unsort = routed.token_dispatcher._roe_unsort_only

                    def _checked_unsort(routed_output_RD, metadata, x_TD):
                        assert metadata.overflow is not None
                        assert metadata.overflow_weights is not None
                        return orig_unsort(routed_output_RD, metadata, x_TD)

                    routed.token_dispatcher._roe_unsort_only = _checked_unsort
                self.routed_experts = routed
                self.shared_experts = nn.Linear(dim, dim, bias=False)
                self.expert_bias_E = None
                self.load_balance_coeff = None
                self.skip_padding_tokens = False
                self.register_buffer(
                    "tokens_per_expert_E",
                    torch.zeros(num_experts, dtype=torch.float32),
                )

        class _CPChunkedBlock(nn.Module):
            def __init__(self, *, enable_chunked_tc: bool):
                super().__init__()
                self.inner_attention = _FakeKVAllGatherCP(cp)
                self.attn_proj = nn.Linear(dim, dim, bias=False)
                self.moe = _ChunkedStockMoe(
                    enable_chunked_tc=enable_chunked_tc
                )
                self.moe.eval()

            def forward(
                self,
                x: torch.Tensor,
                attention_masks=None,
                positions: torch.Tensor | None = None,
                segment_ids: torch.Tensor | None = None,
                *,
                padding_mask: torch.Tensor | None = None,
            ) -> torch.Tensor:
                del attention_masks
                s_full = get_unflatten_seq_len()
                assert s_full is not None
                s_local = s_full // cp
                b = x.shape[0] // s_local
                assert positions is not None and segment_ids is not None
                seg_2d = segment_ids.reshape(b, s_full).float()
                pos_2d = positions.reshape(b, s_local).float()
                seq_weight = (
                    seg_2d.mean(dim=1, keepdim=True) + 0.1 * pos_2d
                ).reshape(-1, 1)
                h = x + self.attn_proj(x) * seq_weight
                return h + self.moe(h, padding_mask_T=padding_mask)

        class _CPMiniDecoder(nn.Module):
            def __init__(self, layers_dict):
                super().__init__()
                self.layers = nn.ModuleDict(layers_dict)

            def init_states(self, **_kwargs):
                pass

            def forward(
                self, x, attention_masks, positions, segment_ids, *, padding_mask
            ):
                if isinstance(self.layers, StackedLayers):
                    return self.layers(
                        x,
                        attention_masks,
                        positions,
                        segment_ids,
                        padding_mask=padding_mask,
                    )
                for layer in self.layers.values():
                    x = layer(
                        x,
                        attention_masks,
                        positions,
                        segment_ids,
                        padding_mask=padding_mask,
                    )
                return x

        torch.manual_seed(450)
        x_base = torch.randn(tokens, dim)
        grad_out = torch.randn(tokens, dim)
        positions = torch.arange(tokens, dtype=torch.int64)
        seg_2d = torch.tensor(
            [
                [0] * 16,
                [0] * 4 + [1] * 12,
                [0] * 2 + [1] * 5 + [2] * 9,
                [0] * 1 + [1] * 3 + [2] * 4 + [3] * 8,
            ],
            dtype=torch.int32,
        )
        seg_1d = seg_2d.reshape(-1)
        pad_mask = torch.zeros(tokens, dtype=torch.bool)
        pad_mask[local_seq - 1 :: local_seq] = True

        # 1. Verify gating: CP + capped chunked requires pure-SC/TC mode 3 and
        # supports_chunked_pure_tc_stage(h) == True.
        blk_no_tc = _CPChunkedBlock(enable_chunked_tc=False)
        blk_ok = _CPChunkedBlock(enable_chunked_tc=True)
        self.assertFalse(blk_no_tc.moe.routed_experts.supports_chunked_pure_tc_stage(x_base))
        self.assertTrue(blk_ok.moe.routed_experts.supports_chunked_pure_tc_stage(x_base))
        with set_unflatten_seq_len(full_seq):
            self.assertIsNone(
                _prepare_moe_pipeline(
                    [blk_no_tc],
                    x_base,
                    (None, positions, seg_1d),
                    {"padding_mask": pad_mask},
                    pipeline_mode=3,
                )
            )
            for mode in (1, 2):
                self.assertIsNone(
                    _prepare_moe_pipeline(
                        [blk_ok],
                        x_base,
                        (None, positions, seg_1d),
                        {"padding_mask": pad_mask},
                        pipeline_mode=mode,
                    )
                )
            plan = _prepare_moe_pipeline(
                [blk_ok],
                x_base,
                (None, positions, seg_1d),
                {"padding_mask": pad_mask},
                pipeline_mode=3,
            )
            self.assertIsNotNone(plan)
            self.assertTrue(plan.pure_sc_tc)
            self.assertEqual(plan.cp_degree, cp)
            self.assertEqual(plan.seq_len, local_seq)
            self.assertEqual(plan.full_seq_len, full_seq)
            self.assertEqual(plan.arg_split_modes, ("keep", "local", "full_1d"))
            self.assertEqual(plan.kwarg_split_modes, (("padding_mask", "local"),))

        # 2. Full scan forward/backward parity + exact EP drop/overflow/load stats
        # under KVAllGather CP + chunked pipeline-3 for both 1-D and 2-D segment_ids.
        dynamo_config = torch._dynamo.config
        prev_skip = dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint
        try:
            for seg_name, seg_tensor in (("folded_1d", seg_1d), ("2d", seg_2d)):
                torch._dynamo.reset()
                with self.subTest(seg_name=seg_name):
                    torch.manual_seed(4504)
                    unstacked = _CPMiniDecoder(
                        {
                            str(i): _CPChunkedBlock(enable_chunked_tc=True)
                            for i in range(2)
                        }
                    )
                    with torch.no_grad():
                        for p in unstacked.parameters():
                            p.normal_(std=0.25)

                    scanned = _CPMiniDecoder(
                        {
                            str(i): _CPChunkedBlock(enable_chunked_tc=True)
                            for i in range(2)
                        }
                    )
                    holder = LayerStackHolder()
                    scanned.layer_stacks = holder
                    stack = LayerStack(scanned.layers, holder, moe_pipeline=3)
                    stack.unregister_and_allocate()
                    with stack.unrolled():
                        for k, mod in scanned.layers.items():
                            mod.load_state_dict(unstacked.layers[k].state_dict())
                    stack.install(scanned)
                    scanned.layers = StackedLayers(
                        scanned.layers, [stack], use_scan=True
                    )
                    self.assertTrue(
                        configure_ep_drop_stats([scanned], enabled=True)
                    )
                    self.assertTrue(
                        configure_ep_load_stats([scanned], enabled=True)
                    )
                    self.assertTrue(stack.has_recording_ep_overflow_stats())

                    ref_ids: dict[int, torch.Tensor] = {}

                    def _save_ids(layer_idx):
                        def hook(_module, _args, out):
                            ref_ids[layer_idx] = out[1].detach()

                        return hook

                    hooks = [
                        layer.moe.router.register_forward_hook(_save_ids(int(k)))
                        for k, layer in unstacked.layers.items()
                    ]
                    x_ref = x_base.clone().requires_grad_(True)
                    try:
                        with set_unflatten_seq_len(full_seq):
                            y_ref = unstacked(
                                x_ref,
                                None,
                                positions,
                                seg_tensor,
                                padding_mask=pad_mask,
                            )
                    finally:
                        for hook in hooks:
                            hook.remove()
                    (y_ref * grad_out).sum().backward()

                    x_scn = x_base.clone().requires_grad_(True)
                    with set_unflatten_seq_len(full_seq):
                        y_scn = scanned(
                            x_scn,
                            None,
                            positions,
                            seg_tensor,
                            padding_mask=pad_mask,
                        )
                    (y_scn * grad_out).sum().backward()

                    torch.testing.assert_close(
                        y_scn, y_ref, rtol=1e-5, atol=1e-5, msg=seg_name
                    )
                    torch.testing.assert_close(
                        x_scn.grad, x_ref.grad, rtol=1e-5, atol=1e-5, msg=seg_name
                    )
                    for name in stack.names:
                        scn_grad = holder._parameters[_mangle(name)].grad
                        for i in range(2):
                            ref_grad = unstacked.layers[str(i)].get_parameter(name).grad
                            torch.testing.assert_close(
                                scn_grad[i],
                                ref_grad,
                                rtol=1e-5,
                                atol=1e-5,
                                msg=f"{seg_name} layer={i} param={name}",
                            )

                    (scn_drop,) = collect_ep_drop_stat_tensors([scanned])
                    (scn_ovf,) = collect_ep_overflow_stat_tensors([scanned])
                    (scn_recv,) = collect_ep_received_stat_tensors([scanned])
                    (scn_load,) = collect_ep_load_stat_tensors([scanned])

                    mb_routes = (tokens // 2) * top_k
                    mb_cap = max(1, int(mb_routes * 0.25))
                    want_drop = []
                    want_ovf = []
                    want_recv = []
                    want_load = []
                    for i in sorted(ref_ids):
                        ids_seq = ref_ids[i].unflatten(0, (bsz, local_seq))
                        mb0 = ids_seq[0::2].reshape(-1, top_k)
                        mb1 = ids_seq[1::2].reshape(-1, top_k)
                        r0 = int((mb0 < num_experts // 2).sum())
                        r1 = int((mb1 < num_experts // 2).sum())
                        want_drop.append([0, tokens * top_k])
                        want_ovf.append(
                            max(0, r0 - mb_cap) + max(0, r1 - mb_cap)
                        )
                        want_recv.append(r0 + r1)
                        want_load.append([max(r0, r1), mb_routes])

                    self.assertGreater(sum(want_ovf), 0, msg=seg_name)
                    self.assertEqual(scn_drop.tolist(), want_drop, msg=seg_name)
                    self.assertEqual(scn_ovf.tolist(), want_ovf, msg=seg_name)
                    self.assertEqual(scn_recv.tolist(), want_recv, msg=seg_name)
                    self.assertEqual(scn_load.tolist(), want_load, msg=seg_name)
                    template_disp = (
                        stack.template.moe.routed_experts.token_dispatcher
                    )
                    self.assertIsNone(template_disp.last_dropped_count)
                    self.assertIsNone(template_disp.last_overflow_count)
        finally:
            torch._dynamo.reset()
            dynamo_config.skip_fwd_side_effects_in_bwd_under_checkpoint = (
                prev_skip
            )


class TestScanUnderAutocast(unittest.TestCase):
    """Why the fallthrough is needed, and that autocast still casts the body.

    CPU stands in for TPU: ``AutocastCPU`` is made a non-fallthrough key of
    ``scan``, which is what ``AutocastPrivateUse1`` is by default.
    """

    def test_scan_needs_the_fallthrough_and_the_body_is_still_cast(self):
        key = torch._C.DispatchKey.AutocastCPU
        saved = scan_op.non_fallthrough_keys
        scan_op.non_fallthrough_keys = saved.add(key)
        weight = torch.eye(4)

        def body(carry, x):
            y = torch.nn.functional.linear(x, weight)  # autocast casts this
            return carry + y, y

        from torch._higher_order_ops.scan import scan as scan_fn

        run = torch.compile(
            lambda c, xs: scan_fn(body, c, xs), backend="eager", fullgraph=True
        )
        init, xs = torch.zeros(4), torch.ones(3, 4)
        try:
            torch._dynamo.reset()
            with self.assertRaises(Exception):
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    run(init, xs)
            scan_op.fallthrough(key)  # what _apply_stacked_layers does for TPU
            torch._dynamo.reset()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out, ys = run(init, xs)
            self.assertEqual(ys.dtype, torch.bfloat16)
            torch.testing.assert_close(out, torch.full((4,), 3.0))
        finally:
            scan_op.non_fallthrough_keys = saved
            torch._dynamo.reset()


class TestPeriodicFlattenedEpStacks(unittest.TestCase):
    """EP-flattened stacks must reshape to EP-local experts in periodic and plain runs."""

    def setUp(self):
        super().setUp()
        dist.init_process_group(
            "fake", store=FakeStore(), rank=0, world_size=8
        )

    def tearDown(self):
        dist.destroy_process_group()
        super().tearDown()

    @staticmethod
    def _make_layer(seen, position, hidden_dim, num_experts=4, k_dim=64, n_dim=32):
        class _Experts(nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = nn.Parameter(torch.zeros(num_experts, k_dim, n_dim))
                self.w3 = nn.Parameter(torch.zeros(num_experts, k_dim, n_dim))
                self.register_buffer(
                    "fp8_w13_q", torch.empty(0), persistent=False
                )
                self.register_buffer(
                    "fp8_w13_scale", torch.empty(0), persistent=False
                )

            def scan_prequantize_groups(self):
                return {"fp8_w13": ("w1", "w3")}

            @staticmethod
            def scan_prequantize(shard, all_gather, reduce_amax=None):
                del reduce_amax
                return (
                    all_gather(shard.to(torch.float8_e4m3fn)),
                    torch.ones(1, shard.shape[-1]),
                )

            def forward(self, h):
                seen.append(
                    (
                        position,
                        tuple(self.w1.shape),
                        tuple(self.w3.shape),
                        tuple(self.fp8_w13_q.shape),
                    )
                )
                return h + 0 * (self.w1.sum() + self.w3.sum())

        class _Routed(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner_experts = _Experts()

            def forward(self, h):
                return self.inner_experts(h)

        class _MoE(nn.Module):
            def __init__(self):
                super().__init__()
                self.routed_experts = _Routed()

            def forward(self, h):
                return self.routed_experts(h)

        class _Layer(nn.Module):
            def __init__(self):
                super().__init__()
                # Distinct dense weight width per position gives period = 2.
                self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
                self.moe = _MoE()

            def forward(self, h):
                return self.moe(h) + 0 * self.proj.weight.sum()

        return _Layer()

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def _build_sharded_stack(self, *, period):
        seen = []
        if period == 2:
            layers = _toy_layers(
                *(
                    self._make_layer(seen, p, hidden_dim=8 + 8 * p)
                    for _ in range(2)
                    for p in (0, 1)
                )
            )
        else:
            layers = _toy_layers(
                *(self._make_layer(seen, 0, hidden_dim=8) for _ in range(2))
            )
        holder = LayerStackHolder()
        expert_holder = LayerStackHolder()
        stack = LayerStack(
            layers, holder=holder, expert_holder=expert_holder
        )
        stack.unregister_and_allocate()
        self.assertEqual(stack.period, period)

        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _shard_expert_holder,
        )

        parallelism_context = ParallelismContext(
            dp_replicate=1,
            dp_shard=8,
            cp=1,
            tp=1,
            pp=1,
            ep=2,
            world_size=8,
        )
        training = TrainingConfig(
            mixed_precision_param="float32", mixed_precision_reduce="float32"
        )
        _shard_expert_holder(
            expert_holder,
            parallelism_context=parallelism_context,
            training=training,
        )
        # 4 experts < edp_shard(4) * ep(2) = 8 -> flattened [L, 4, 64, 32] -> [L, 256, 32].
        self.assertTrue(expert_holder.layer_shapes)
        for shape in expert_holder.layer_shapes.values():
            self.assertEqual(shape, torch.Size((4, 64, 32)))
        apply_simple_fsdp(
            holder, parallelism_context=parallelism_context, training=training
        )
        return stack, seen

    def test_periodic_and_homogeneous_ep_flattened_stacks_use_local_experts(self):
        """Regression test: 4 experts, ep=2, efsdp=4 (8 ranks) reshapes to 2 local experts."""

        def fake_scan(body, carry, xs, regions, **_kwargs):
            del regions
            n_rows = next(iter(xs.values())).shape[0]
            for row in range(n_rows):
                carry, _ = body(carry, {k: v[row] for k, v in xs.items()})
            return carry, None

        def fake_pipelined(
            carry,
            args,
            templates,
            params_for_pos,
            plan,
            *,
            save_outputs,
            kwargs,
            collect_load_stats=False,
            collect_drop_stats=False,
        ):
            del plan, save_outputs, collect_load_stats, collect_drop_stats
            for position, template in enumerate(templates):
                carry = torch.func.functional_call(
                    template, params_for_pos(position), (carry, *args), kwargs
                )
            return carry

        mod = "torchtitan.experiments.tpu.graph_trainer.layer_stack"
        for period in (2, 1):
            for use_scan, pipelined in (
                (True, False),
                (True, True),
                (False, False),
            ):
                with self.subTest(
                    period=period, use_scan=use_scan, pipelined=pipelined
                ):
                    stack, seen = self._build_sharded_stack(period=period)
                    with (
                        patch(f"{mod}.scan_with_remat_policy", side_effect=fake_scan),
                        patch(
                            f"{mod}._prepare_moe_pipeline",
                            return_value=object() if pipelined else None,
                        ),
                        patch(
                            f"{mod}._run_moe_pipelined_layers",
                            side_effect=fake_pipelined,
                        ),
                    ):
                        stack.run(
                            torch.zeros(2, 8, requires_grad=True),
                            use_scan=use_scan,
                        )
                    self.assertEqual(len(seen), 4 if period == 2 else 2)
                    expected_q = (2, 64, 64) if use_scan else (0,)
                    for _, w1_shape, w3_shape, q_shape in seen:
                        self.assertEqual(w1_shape, (2, 64, 32))
                        self.assertEqual(w3_shape, (2, 64, 32))
                        self.assertEqual(q_shape, expected_q)

    def test_deferred_grad_reduce_refuses_fp8_prequantized_gathers(self):
        """The FP8 body gathers its own pre-quantized weights, with no carry."""
        stack, _ = self._build_sharded_stack(period=1)
        with self.assertRaisesRegex(ValueError, "FP8 pre-quantized"):
            stack.run(
                torch.zeros(2, 8, requires_grad=True),
                use_scan=True,
                deferred_grad_reduce=("moe.routed_experts.inner_experts.w1",),
            )


class TestCrossLayerMoeScan(unittest.TestCase):
    """Uniform N-layer cross-layer 2-MB MoE scan carry parity and guards."""

    @staticmethod
    def _build_pair(
        block_cls,
        n_layers: int,
        dim: int,
        *,
        enable_balancer: bool = False,
        moe_pipeline: int = 3,
        moe_pipeline_barriers: int = 0,
    ):
        torch.manual_seed(17)
        layers_ref = nn.ModuleDict(
            {str(i): block_cls(dim) for i in range(n_layers)}
        )
        layers_test = nn.ModuleDict(
            {str(i): block_cls(dim) for i in range(n_layers)}
        )
        for idx, (blk_r, blk_t) in enumerate(
            zip(layers_ref.values(), layers_test.values(), strict=True)
        ):
            if enable_balancer:
                num_experts = blk_r.moe.router.gate.out_features
                for blk in (blk_r, blk_t):
                    blk.moe.load_balance_coeff = 1e-3
                    if hasattr(blk.moe, "expert_bias_E"):
                        delattr(blk.moe, "expert_bias_E")
                    blk.moe.register_buffer(
                        "expert_bias_E",
                        torch.linspace(-0.2, 0.2, num_experts) * (idx + 1),
                    )
                    blk.moe.router.register_buffer(
                        "tokens_per_expert_E",
                        torch.zeros(num_experts, dtype=torch.float32),
                    )
                    blk.moe.train()
                    orig_router_fwd = blk.moe.router.forward

                    def _balanced_fwd(
                        x_TD,
                        expert_bias_E=None,
                        *,
                        padding_mask_T=None,
                        _orig=orig_router_fwd,
                        _r=blk.moe.router,
                        _E=num_experts,
                        **kw,
                    ):
                        scores, ids, rmap = _orig(
                            x_TD,
                            expert_bias_E,
                            padding_mask_T=padding_mask_T,
                            **kw,
                        )
                        if expert_bias_E is not None:
                            logits = _r.gate(x_TD) + expert_bias_E
                            scores, ids = torch.topk(
                                torch.softmax(logits, dim=-1), k=2, dim=-1
                            )
                        with torch.no_grad():
                            counts = (
                                torch.zeros(
                                    (ids.numel(), _E),
                                    dtype=torch.float32,
                                    device=ids.device,
                                )
                                .scatter_(-1, ids.reshape(-1, 1), 1.0)
                                .sum(dim=0)
                            )
                            _r.tokens_per_expert_E.add_(counts)
                        return scores, ids, rmap

                    blk.moe.router.forward = _balanced_fwd
            else:
                blk_r.moe.load_balance_coeff = None
                blk_t.moe.load_balance_coeff = None

        layers_test.load_state_dict(layers_ref.state_dict())
        pre_ref = nn.Linear(dim, dim, bias=False)
        pre_test = nn.Linear(dim, dim, bias=False)
        pre_test.load_state_dict(pre_ref.state_dict())

        holder_ref = LayerStackHolder()
        stack_ref = LayerStack(
            layers_ref,
            holder_ref,
            moe_pipeline=moe_pipeline,
            moe_pipeline_barriers=moe_pipeline_barriers,
        )
        stack_ref.unregister_and_allocate()

        holder_test = LayerStackHolder()
        stack_test = LayerStack(
            layers_test,
            holder_test,
            moe_pipeline=moe_pipeline,
            moe_pipeline_barriers=moe_pipeline_barriers,
        )
        stack_test.unregister_and_allocate()

        with torch.no_grad():
            for _, pref in holder_ref.named_parameters():
                pref.copy_(torch.randn_like(pref) * 0.1)
        holder_test.load_state_dict(holder_ref.state_dict())
        return (
            layers_ref,
            layers_test,
            pre_ref,
            pre_test,
            holder_ref,
            holder_test,
            stack_ref,
            stack_test,
        )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_parity_and_missing_layer_output_guard(self):
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        n_layers, dim = 3, 8
        for shape, seq_len in (((TOKENS, dim), SEQ_LEN), ((4, 4, dim), None)):
            with self.subTest(shape=shape):
                (
                    _,
                    _,
                    pre_ref,
                    pre_test,
                    holder_ref,
                    holder_test,
                    stack_ref,
                    stack_test,
                ) = self._build_pair(block_cls, n_layers, dim)

                x_ref = torch.randn(*shape, requires_grad=True)
                x_test = x_ref.detach().clone().requires_grad_(True)
                grad_out = torch.randn(*shape)

                def _seq_ctx():
                    return (
                        set_unflatten_seq_len(seq_len)
                        if seq_len is not None
                        else contextlib.nullcontext()
                    )

                with (
                    _seq_ctx(),
                    torch._dynamo.config.patch(
                        skip_fwd_side_effects_in_bwd_under_checkpoint=True
                    ),
                ):
                    torch._dynamo.reset()
                    out_ref = stack_ref.run(
                        pre_ref(x_ref),
                        use_scan=True,
                        cross_layer_moe_carry=False,
                    )
                    (out_ref * grad_out).sum().backward()

                with (
                    _seq_ctx(),
                    torch._dynamo.config.patch(
                        skip_fwd_side_effects_in_bwd_under_checkpoint=True
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "layer_output"):
                        stack_test.run(
                            pre_test(x_test),
                            use_scan=True,
                            save_regions=(),
                            cross_layer_moe_carry=True,
                        )

                with (
                    _seq_ctx(),
                    torch._dynamo.config.patch(
                        skip_fwd_side_effects_in_bwd_under_checkpoint=True
                    ),
                ):
                    torch._dynamo.reset()
                    out_test = stack_test.run(
                        pre_test(x_test),
                        use_scan=True,
                        save_regions=(LAYER_OUTPUT,),
                        cross_layer_moe_carry=True,
                    )
                    (out_test * grad_out).sum().backward()

                torch.testing.assert_close(out_test, out_ref, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(
                    x_test.grad, x_ref.grad, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    pre_test.weight.grad,
                    pre_ref.weight.grad,
                    rtol=1e-5,
                    atol=1e-5,
                )
                for pname, pref in holder_ref.named_parameters():
                    ptest = dict(holder_test.named_parameters())[pname]
                    torch.testing.assert_close(
                        ptest.grad,
                        pref.grad,
                        rtol=1e-5,
                        atol=1e-5,
                        msg=f"grad mismatch on {pname}",
                    )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_balancer_counts_parity(self):
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        (
            layers_ref,
            layers_test,
            pre_ref,
            pre_test,
            holder_ref,
            holder_test,
            stack_ref,
            stack_test,
        ) = self._build_pair(block_cls, 3, 8, enable_balancer=True)
        self.assertEqual(stack_ref.balanced_moes, ["moe"])
        self.assertEqual(stack_test.balanced_moes, ["moe"])

        x_ref = torch.randn(4, 4, 8, requires_grad=True)
        x_test = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(4, 4, 8)

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_ref = stack_ref.run(
                pre_ref(x_ref), use_scan=True, cross_layer_moe_carry=False
            )
            (out_ref * grad_out).sum().backward()

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_test = stack_test.run(
                pre_test(x_test),
                use_scan=True,
                save_regions=(LAYER_OUTPUT,),
                cross_layer_moe_carry=True,
            )
            (out_test * grad_out).sum().backward()

        torch.testing.assert_close(out_test, out_ref, rtol=1e-5, atol=1e-5)
        for i in range(3):
            ref_c = layers_ref[str(i)].moe.router.tokens_per_expert_E
            test_c = layers_test[str(i)].moe.router.tokens_per_expert_E
            self.assertGreater(float(ref_c.sum()), 0.0)
            torch.testing.assert_close(test_c, ref_c, rtol=0, atol=0)
        for pname, pref in holder_ref.named_parameters():
            ptest = dict(holder_test.named_parameters())[pname]
            torch.testing.assert_close(ptest.grad, pref.grad, rtol=1e-5, atol=1e-5)

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_rejects_ep_load_stats(self):
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )

        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        _, _, _, pre_test, _, _, _, stack_test = self._build_pair(
            block_cls, 3, 8
        )
        x_test = torch.randn(4, 4, 8, requires_grad=True)
        with patch(
            "torchtitan.experiments.tpu.graph_trainer.layer_stack._ep_load_stat_paths",
            return_value=["moe"],
        ):
            with self.assertRaisesRegex(
                ValueError, "log_required_ep_capacity_factor"
            ):
                stack_test.run(
                    pre_test(x_test),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_tuple_x_all_with_barriers(self):
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        (
            layers_ref,
            layers_test,
            pre_ref,
            pre_test,
            holder_ref,
            holder_test,
            stack_ref,
            stack_test,
        ) = self._build_pair(
            block_cls, 3, 8, moe_pipeline=3, moe_pipeline_barriers=2
        )

        # Wrap ep_dispatch_ag_stage to return a quantized-style 3-tuple
        # `(x_q, x_scale, carrier)` matching `ep_quantize_token_all_gather`.
        for layers in (layers_ref, layers_test):
            for blk in layers.values():
                routed = blk.moe.routed_experts
                orig_gather = routed.ep_gather_experts_reduce_stage

                def _tuple_dispatch(x_TD, scores_TK, ids_TK):
                    x_scale = torch.ones(
                        x_TD.shape[:-1], dtype=x_TD.dtype, device=x_TD.device
                    )
                    return (x_TD.detach(), x_scale, x_TD), scores_TK, ids_TK

                def _tuple_gather(
                    x_all_GD,
                    scores_all_GK,
                    ids_all_GK,
                    x_TD,
                    *,
                    experts_params=None,
                    _orig=orig_gather,
                ):
                    x_q, x_scale, carrier = x_all_GD
                    # Route gradients via `carrier` just like quantized RoE.
                    x_eff = carrier + (x_q * x_scale.unsqueeze(-1) - carrier.detach())
                    return _orig(
                        x_eff,
                        scores_all_GK,
                        ids_all_GK,
                        x_TD,
                        experts_params=experts_params,
                    )

                routed.ep_dispatch_ag_stage = _tuple_dispatch
                routed.ep_gather_experts_reduce_stage = _tuple_gather

        x_ref = torch.randn(4, 4, 8, requires_grad=True)
        x_test = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(4, 4, 8)

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_ref = stack_ref.run(
                pre_ref(x_ref), use_scan=True, cross_layer_moe_carry=False
            )
            (out_ref * grad_out).sum().backward()

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_test = stack_test.run(
                pre_test(x_test),
                use_scan=True,
                save_regions=(LAYER_OUTPUT,),
                cross_layer_moe_carry=True,
            )
            (out_test * grad_out).sum().backward()

        torch.testing.assert_close(out_test, out_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_test.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        for pname, pref in holder_ref.named_parameters():
            ptest = dict(holder_test.named_parameters())[pname]
            torch.testing.assert_close(ptest.grad, pref.grad, rtol=1e-5, atol=1e-5)

    def test_multi_segment_optional_indexer_mask_only_warns(self):
        import warnings
        from torchtitan.experiments.tpu.components.remat_regions import (
            ATTENTION_INDEXER_MASK,
        )
        from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
            _validate_saved_regions,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _validate_saved_regions(
                (ATTENTION_INDEXER_MASK,),
                set(),
                scope="any scan segment",
            )
        self.assertTrue(
            any(ATTENTION_INDEXER_MASK in str(w.message) for w in caught)
        )

    @staticmethod
    def _make_dense_block_cls():
        class _DenseBlock(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.proj = nn.Linear(dim, dim, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + torch.tanh(self.proj(x))

        return _DenseBlock

    @staticmethod
    def _make_loop_model(layers: nn.ModuleDict) -> nn.Module:
        class _LoopModel(nn.Module):
            runs_tpu_layer_loop = True

            def __init__(self, layer_dict: nn.ModuleDict):
                super().__init__()
                self.layers = layer_dict

            def init_states(self, **kwargs):
                del kwargs

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.layers(x)

        return _LoopModel(layers)

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_rejects_ineligible_routed_stacks(self):
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _apply_stacked_layers,
        )

        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        dense_cls = self._make_dense_block_cls()
        dim = 8
        _, _, _, pre_test, _, _, _, stack_test = self._build_pair(
            block_cls, 3, dim
        )
        x = torch.randn(4, 4, dim, requires_grad=True)

        with self.subTest("pipeline_disabled"):
            _, _, _, pre_0, _, _, _, stack_0 = self._build_pair(
                block_cls, 3, dim, moe_pipeline=0
            )
            with self.assertRaisesRegex(ValueError, "no MoE pipeline plan"):
                stack_0.run(
                    pre_0(x),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

        with self.subTest("pipeline_not_mode_3"):
            _, _, _, pre_p1, _, _, _, stack_p1 = self._build_pair(
                block_cls, 3, dim, moe_pipeline=1
            )
            with self.assertRaisesRegex(ValueError, "not mode=3 pure_sc_tc"):
                stack_p1.run(
                    pre_p1(x),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

        with self.subTest("single_layer_routed_stack"):
            _, _, _, pre_1, _, _, _, stack_1 = self._build_pair(
                block_cls, 1, dim, moe_pipeline=3
            )
            with self.assertRaisesRegex(ValueError, "n_layers=1 < 2"):
                stack_1.run(
                    pre_1(x),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

        with self.subTest("prequant_active"):
            with patch.object(
                LayerStack,
                "_plan_prequantized_gathers",
                return_value=[("moe", ["w"], None, None, None)],
            ):
                with self.assertRaisesRegex(
                    ValueError, "prequantized FP8 weights active"
                ):
                    stack_test.run(
                        pre_test(x),
                        use_scan=True,
                        save_regions=(LAYER_OUTPUT,),
                        cross_layer_moe_carry=True,
                    )

        with self.subTest("ep_disabled_no_ep_mesh"):
            _, layers_no_ep, _, pre_no_ep, _, _, _, stack_no_ep = (
                self._build_pair(block_cls, 3, dim, moe_pipeline=3)
            )
            for blk in layers_no_ep.values():
                blk.moe.routed_experts.token_dispatcher.ep_mesh = None
            with self.assertRaisesRegex(ValueError, "no MoE pipeline plan"):
                stack_no_ep.run(
                    pre_no_ep(x),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

        def _make_moe_block(*args, **kwargs):
            blk = block_cls(*args, **kwargs)
            blk.moe.load_balance_coeff = None
            return blk

        with self.subTest("routed_period_gt_1_run"):
            layers_p2 = nn.ModuleDict({
                "0": _make_moe_block(dim, num_experts=4),
                "1": _make_moe_block(dim, num_experts=6),
                "2": _make_moe_block(dim, num_experts=4),
                "3": _make_moe_block(dim, num_experts=6),
            })
            holder_p2 = LayerStackHolder()
            stack_p2 = LayerStack(layers_p2, holder_p2, moe_pipeline=3)
            stack_p2.unregister_and_allocate()
            self.assertEqual(stack_p2.period, 2)
            with self.assertRaisesRegex(ValueError, "period > 1 routed stacks"):
                stack_p2.run(
                    x,
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )

        with self.subTest("routed_period_gt_1_apply_stacked"):
            model_p2 = self._make_loop_model(
                nn.ModuleDict({
                    "0": _make_moe_block(dim, num_experts=4),
                    "1": _make_moe_block(dim, num_experts=6),
                    "2": _make_moe_block(dim, num_experts=4),
                    "3": _make_moe_block(dim, num_experts=6),
                })
            )
            with self.assertRaisesRegex(ValueError, "period=1 routed MoE"):
                _apply_stacked_layers(
                    model_p2,
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    moe_pipeline=3,
                    cross_layer_moe_carry=True,
                )

        with self.subTest("dense_only_zero_routed_ep_experts"):
            model_dense = self._make_loop_model(
                nn.ModuleDict({"0": dense_cls(dim), "1": dense_cls(dim)})
            )
            with self.assertRaisesRegex(ValueError, "TpuRoutedExperts"):
                _apply_stacked_layers(
                    model_dense,
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    moe_pipeline=3,
                    cross_layer_moe_carry=True,
                )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_multi_segment_dense_plus_moe_parity(self):
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _apply_stacked_layers,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        torch.manual_seed(29)
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        dense_cls = self._make_dense_block_cls()
        dim = 8

        def _make_hybrid_model():
            layers = nn.ModuleDict({
                "0": dense_cls(dim),
                "1": dense_cls(dim),
                "2": block_cls(dim),
                "3": block_cls(dim),
                "4": block_cls(dim),
            })
            for k in ("2", "3", "4"):
                layers[k].moe.load_balance_coeff = None
            return self._make_loop_model(layers)

        model_ref = _make_hybrid_model()
        model_test = _make_hybrid_model()
        pre_ref = nn.Linear(dim, dim, bias=False)
        pre_test = nn.Linear(dim, dim, bias=False)
        pre_test.load_state_dict(pre_ref.state_dict())

        _apply_stacked_layers(
            model_ref,
            use_scan=True,
            save_regions=(),
            segment_lengths=(2, 3),
            moe_pipeline=3,
            cross_layer_moe_carry=False,
        )
        _apply_stacked_layers(
            model_test,
            use_scan=True,
            save_regions=(LAYER_OUTPUT,),
            segment_lengths=(2, 3),
            moe_pipeline=3,
            cross_layer_moe_carry=True,
        )
        self.assertEqual(len(model_test.layers.stacks), 2)
        self.assertTrue(model_test.layers.cross_layer_moe_carry)

        with torch.no_grad():
            ref_params = dict(model_ref.named_parameters())
            test_params = dict(model_test.named_parameters())
            self.assertEqual(set(ref_params), set(test_params))
            for pname, pref in ref_params.items():
                pref.copy_(torch.randn_like(pref) * 0.1)
                test_params[pname].copy_(pref)

        x_ref = torch.randn(4, 4, dim, requires_grad=True)
        x_test = x_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn(4, 4, dim)

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_ref = model_ref(pre_ref(x_ref))
            (out_ref * grad_out).sum().backward()

        with torch._dynamo.config.patch(
            skip_fwd_side_effects_in_bwd_under_checkpoint=True
        ):
            torch._dynamo.reset()
            out_test = model_test(pre_test(x_test))
            (out_test * grad_out).sum().backward()

        torch.testing.assert_close(out_test, out_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_test.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            pre_test.weight.grad, pre_ref.weight.grad, rtol=1e-5, atol=1e-5
        )
        test_params = dict(model_test.named_parameters())
        for pname, pref in model_ref.named_parameters():
            torch.testing.assert_close(
                test_params[pname].grad,
                pref.grad,
                rtol=1e-5,
                atol=1e-5,
                msg=f"grad mismatch on {pname}",
            )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_multi_segment_scan_raises_when_save_region_missing_everywhere(
        self,
    ):
        from torchtitan.experiments.tpu.components.remat_regions import (
            ATTENTION_INNER_ATTENTION,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _apply_stacked_layers,
        )
        from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
            _torch_has_scan_sac_fixes,
        )

        if not _torch_has_scan_sac_fixes():
            self.skipTest("Requires PyTorch scan SAC fixes")
        dense_cls = self._make_dense_block_cls()
        dim = 8
        model = self._make_loop_model(
            nn.ModuleDict({
                "0": dense_cls(dim),
                "1": dense_cls(dim),
                "2": dense_cls(dim),
                "3": dense_cls(dim),
            })
        )
        _apply_stacked_layers(
            model,
            use_scan=True,
            save_regions=(ATTENTION_INNER_ATTENTION,),
            segment_lengths=(2, 2),
        )
        self.assertEqual(len(model.layers.stacks), 2)
        x = torch.randn(4, 4, dim, requires_grad=True)
        torch._dynamo.reset()
        with self.assertRaisesRegex(ValueError, "any scan segment"):
            model(x)

    def test_roe_partial_shape_ep_scaled_2d_and_3d(self):
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _roe_partial_shape,
        )

        class _IntMesh:
            def __init__(self, ep_size: int):
                self._ep_size = ep_size

            def size(self) -> int:
                return self._ep_size

        class _Dispatcher:
            def __init__(self, ep_mesh, resolve_3d=None):
                self.ep_mesh = ep_mesh
                if resolve_3d is not None:
                    self._resolve_roe_3d_tokens = resolve_3d

        class _Routed(nn.Module):
            def __init__(self, dispatcher):
                super().__init__()
                self.token_dispatcher = dispatcher

        h_bf16 = torch.zeros(2, 8, 256, dtype=torch.bfloat16)
        seen_args: list[tuple[int, int]] = []

        def _resolve_false(hidden_dim: int, itemsize: int) -> bool:
            seen_args.append((hidden_dim, itemsize))
            return False

        def _resolve_true(hidden_dim: int, itemsize: int) -> bool:
            seen_args.append((hidden_dim, itemsize))
            return True

        self.assertEqual(
            _roe_partial_shape(_Routed(_Dispatcher(_IntMesh(4), _resolve_false)), h_bf16),
            (64, 256),
        )
        self.assertEqual(
            _roe_partial_shape(_Routed(_Dispatcher(_IntMesh(4), _resolve_true)), h_bf16),
            (64, 2, 128),
        )
        self.assertEqual(seen_args, [(256, 2), (256, 2)])
        # Without `_resolve_roe_3d_tokens`, defaults to 2D `(ep_size * T, D)`.
        self.assertEqual(
            _roe_partial_shape(_Routed(_Dispatcher(_IntMesh(4))), h_bf16),
            (64, 256),
        )
        # Non-int `ep_mesh.size()` or missing mesh falls back to `h_mb.shape`.
        self.assertEqual(
            _roe_partial_shape(_Routed(_Dispatcher(MagicMock())), h_bf16),
            (2, 8, 256),
        )
        self.assertEqual(
            _roe_partial_shape(_Routed(_Dispatcher(None)), h_bf16),
            (2, 8, 256),
        )
        # Real roe_3d_tokens_unpadded at D=7168 diverges between FP32 (3D) and
        # BF16 (2D); passing `dtype=torch.bfloat16` overrides FP32 residual.
        from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
            roe_3d_tokens_unpadded,
        )

        h_d7168_fp32 = torch.zeros(2, 2, 7168, dtype=torch.float32)
        routed_7168 = _Routed(
            _Dispatcher(_IntMesh(4), roe_3d_tokens_unpadded)
        )
        self.assertEqual(
            _roe_partial_shape(routed_7168, h_d7168_fp32), (16, 56, 128)
        )
        self.assertEqual(
            _roe_partial_shape(
                routed_7168, h_d7168_fp32, dtype=torch.bfloat16
            ),
            (16, 7168),
        )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_fp32_residual_bf16_norm_d7168_parity(self):
        """FP32 residual + BF16 ffn_norm/MoE at D=7168 uses BF16 2D carry."""
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components import token_dispatcher as td
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )
        from torchtitan.experiments.tpu.kernels.ragged_gather_tc import (
            roe_3d_tokens_unpadded,
        )
        from torchtitan.models.common.moe import MoE

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        dim = 7168
        ep_size = 2

        class _IntMesh:
            def size(self) -> int:
                return ep_size

        class _RealLayoutDispatcher:
            def __init__(self):
                self.ep_mesh = _IntMesh()
                self.ep_transport = "ring_of_experts"

            def resolve_ep_transport(self, _x):
                return "ring_of_experts"

            def _resolve_roe_3d_tokens(
                self, hidden_dim: int, itemsize: int
            ) -> bool:
                return roe_3d_tokens_unpadded(hidden_dim, itemsize)

        class _DiagRouter(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.scale = nn.Parameter(torch.ones(d, dtype=torch.bfloat16))

            def forward(
                self, x_TD, expert_bias_E=None, *, padding_mask_T=None
            ):
                del expert_bias_E, padding_mask_T
                s = torch.sigmoid((x_TD * self.scale).mean(dim=-1, keepdim=True))
                scores = torch.cat([s, 1.0 - s], dim=-1)
                ids = torch.zeros(
                    scores.shape, dtype=torch.int64, device=x_TD.device
                )
                counts = torch.ones(4, dtype=torch.int64, device=x_TD.device)
                return scores, ids, counts

        class _DiagInnerExperts(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.w = nn.Parameter(
                    torch.full((d,), 0.25, dtype=torch.bfloat16)
                )

            def forward(self, x_TD, scores_TK):
                return x_TD * self.w * scores_TK.sum(dim=-1, keepdim=True).to(
                    x_TD.dtype
                )

        class _DiagRouted(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.token_dispatcher = _RealLayoutDispatcher()
                self.inner_experts = _DiagInnerExperts(d)

            def _apply_routed(self, x_TD, scores_TK, *, experts_params=None):
                if experts_params is not None:
                    return torch.func.functional_call(
                        self.inner_experts, experts_params, (x_TD, scores_TK)
                    )
                return self.inner_experts(x_TD, scores_TK)

            def forward(self, x_TD, scores_TK, ids_TK, counts_E):
                capture = td._ACTIVE_ROUTED_CAPTURE
                if capture is not None and capture[0] is self:
                    capture[2] += 1
                    capture[1] = (x_TD, scores_TK, ids_TK, counts_E)
                    return torch.zeros_like(x_TD)
                return self._apply_routed(x_TD, scores_TK)

            def ep_dispatch_stage(self, x_TD, scores_TK, ids_TK, counts_E):
                return x_TD, counts_E, (scores_TK, ids_TK)

            def ep_dispatch_ag_stage(self, x_TD, scores_TK, ids_TK):
                return x_TD, scores_TK, ids_TK

            def ep_gather_experts_reduce_stage(
                self,
                x_all_GD,
                scores_all_GK,
                _ids_all_GK,
                x_TD,
                *,
                experts_params=None,
            ):
                tokens_3d = self.token_dispatcher._resolve_roe_3d_tokens(
                    x_TD.shape[-1], x_TD.element_size()
                )
                out = self._apply_routed(
                    x_all_GD, scores_all_GK, experts_params=experts_params
                )
                out_2d = out.reshape(-1, dim)
                partial = (out_2d / ep_size).repeat(ep_size, 1)
                if tokens_3d:
                    partial = partial.reshape(partial.shape[0], dim // 128, 128)
                return partial

            def ep_combine_rs_stage(self, partial_GD, x_TD):
                num_tokens = x_TD.numel() // dim
                return (
                    partial_GD.reshape(ep_size, num_tokens, dim)
                    .sum(dim=0)
                    .reshape_as(x_TD)
                )

        class _DiagShared(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.w = nn.Parameter(
                    torch.full((d,), 0.1, dtype=torch.bfloat16)
                )

            def forward(self, x):
                return x * self.w

        class _DiagStockMoE(MoE):
            def __init__(self, d: int):
                nn.Module.__init__(self)
                self.router = _DiagRouter(d)
                self.routed_experts = _DiagRouted(d)
                self.shared_experts = _DiagShared(d)
                self.expert_bias_E = None
                self.load_balance_coeff = None
                self.skip_padding_tokens = False
                self.register_buffer(
                    "tokens_per_expert_E", torch.zeros(4, dtype=torch.float32)
                )

        class _Fp32ResidBf16NormBlock(nn.Module):
            def __init__(self, d: int, *, norm_dtype: torch.dtype):
                super().__init__()
                self.ffn_norm = nn.RMSNorm(d, dtype=norm_dtype)
                self.moe = _DiagStockMoE(d)
                self.moe.eval()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                norm_in = (
                    x.to(self.ffn_norm.weight.dtype)
                    if self.ffn_norm.weight.dtype != x.dtype
                    else x
                )
                normed = self.ffn_norm(norm_in).to(torch.bfloat16)
                return x + self.moe(normed)

        for norm_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(norm_dtype=norm_dtype):
                torch.manual_seed(7168)
                layers_ref = nn.ModuleDict({
                    str(i): _Fp32ResidBf16NormBlock(dim, norm_dtype=norm_dtype)
                    for i in range(2)
                })
                layers_test = nn.ModuleDict({
                    str(i): _Fp32ResidBf16NormBlock(dim, norm_dtype=norm_dtype)
                    for i in range(2)
                })
                layers_test.load_state_dict(layers_ref.state_dict())

                holder_ref = LayerStackHolder()
                stack_ref = LayerStack(layers_ref, holder_ref, moe_pipeline=3)
                stack_ref.unregister_and_allocate()

                holder_test = LayerStackHolder()
                stack_test = LayerStack(layers_test, holder_test, moe_pipeline=3)
                stack_test.unregister_and_allocate()
                with torch.no_grad():
                    for pname, pref in holder_ref.named_parameters():
                        if "ffn_norm" in pname:
                            pref.fill_(1.0)
                        else:
                            pref.copy_(
                                (torch.randn_like(pref.float()) * 0.1).to(
                                    pref.dtype
                                )
                            )
                holder_test.load_state_dict(holder_ref.state_dict())

                x_ref = torch.randn(
                    2, 2, dim, dtype=torch.float32, requires_grad=True
                )
                x_test = x_ref.detach().clone().requires_grad_(True)
                grad_out = torch.randn(2, 2, dim, dtype=torch.float32)

                with torch._dynamo.config.patch(
                    skip_fwd_side_effects_in_bwd_under_checkpoint=True
                ):
                    torch._dynamo.reset()
                    out_ref = stack_ref.run(
                        x_ref, use_scan=True, cross_layer_moe_carry=False
                    )
                    (out_ref * grad_out).sum().backward()

                with torch._dynamo.config.patch(
                    skip_fwd_side_effects_in_bwd_under_checkpoint=True
                ):
                    torch._dynamo.reset()
                    out_test = stack_test.run(
                        x_test,
                        use_scan=True,
                        save_regions=(LAYER_OUTPUT,),
                        cross_layer_moe_carry=True,
                    )
                    (out_test * grad_out).sum().backward()

                self.assertEqual(out_test.dtype, torch.float32)
                torch.testing.assert_close(
                    out_test, out_ref, rtol=1e-4, atol=1e-4
                )
                torch.testing.assert_close(
                    x_test.grad, x_ref.grad, rtol=1e-4, atol=1e-4
                )
                for pname, pref in holder_ref.named_parameters():
                    ptest = dict(holder_test.named_parameters())[pname]
                    torch.testing.assert_close(
                        ptest.grad,
                        pref.grad,
                        rtol=1e-3,
                        atol=1e-3,
                        msg=f"grad mismatch on {pname}",
                    )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_ep_scaled_carry_2d_3d_and_mismatch(self):
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        ep_size = 2
        dim = 128

        class _IntMesh:
            def size(self) -> int:
                return ep_size

        def _configure_ep_routed(
            layers: nn.ModuleDict,
            *,
            tokens_3d: bool,
            bad_shape: bool = False,
            bad_dtype: bool = False,
        ):
            for blk in layers.values():
                routed = blk.moe.routed_experts
                routed.token_dispatcher.ep_mesh = _IntMesh()
                routed.token_dispatcher._resolve_roe_3d_tokens = (
                    lambda _d, _e, _t=tokens_3d: _t
                )
                orig_gather = routed.ep_gather_experts_reduce_stage

                def _ep_gather(
                    x_all_GD,
                    scores_all_GK,
                    ids_all_GK,
                    x_TD,
                    *,
                    experts_params=None,
                    _orig=orig_gather,
                    _t3d=tokens_3d,
                    _bad_shape=bad_shape,
                    _bad_dtype=bad_dtype,
                ):
                    out = _orig(
                        x_all_GD,
                        scores_all_GK,
                        ids_all_GK,
                        x_TD,
                        experts_params=experts_params,
                    )
                    if _bad_shape:
                        return out
                    out_2d = out.reshape(-1, dim)
                    partial = (out_2d / ep_size).repeat(ep_size, 1)
                    if _t3d:
                        partial = partial.reshape(
                            partial.shape[0], dim // 128, 128
                        )
                    if _bad_dtype:
                        partial = partial.to(torch.float64)
                    return partial

                def _ep_combine(partial_GD, x_TD):
                    num_tokens = x_TD.numel() // dim
                    if partial_GD.numel() == x_TD.numel():
                        return partial_GD.reshape_as(x_TD)
                    return (
                        partial_GD.reshape(ep_size, num_tokens, dim)
                        .sum(dim=0)
                        .reshape_as(x_TD)
                    )

                routed.ep_gather_experts_reduce_stage = _ep_gather
                routed.ep_combine_rs_stage = _ep_combine

        # Happy paths: integer ep_mesh.size() for both 2D and 3D partial shapes.
        for tokens_3d in (False, True):
            with self.subTest(tokens_3d=tokens_3d):
                (
                    layers_ref,
                    layers_test,
                    pre_ref,
                    pre_test,
                    holder_ref,
                    holder_test,
                    stack_ref,
                    stack_test,
                ) = self._build_pair(block_cls, 3, dim)
                _configure_ep_routed(layers_ref, tokens_3d=tokens_3d)
                _configure_ep_routed(layers_test, tokens_3d=tokens_3d)

                x_ref = torch.randn(2, 2, dim, requires_grad=True)
                x_test = x_ref.detach().clone().requires_grad_(True)
                grad_out = torch.randn(2, 2, dim)

                with torch._dynamo.config.patch(
                    skip_fwd_side_effects_in_bwd_under_checkpoint=True
                ):
                    torch._dynamo.reset()
                    out_ref = stack_ref.run(
                        pre_ref(x_ref),
                        use_scan=True,
                        cross_layer_moe_carry=False,
                    )
                    (out_ref * grad_out).sum().backward()

                with torch._dynamo.config.patch(
                    skip_fwd_side_effects_in_bwd_under_checkpoint=True
                ):
                    torch._dynamo.reset()
                    out_test = stack_test.run(
                        pre_test(x_test),
                        use_scan=True,
                        save_regions=(LAYER_OUTPUT,),
                        cross_layer_moe_carry=True,
                    )
                    (out_test * grad_out).sum().backward()

                torch.testing.assert_close(
                    out_test, out_ref, rtol=1e-5, atol=1e-5
                )
                torch.testing.assert_close(
                    x_test.grad, x_ref.grad, rtol=1e-5, atol=1e-5
                )
                for pname, pref in holder_ref.named_parameters():
                    ptest = dict(holder_test.named_parameters())[pname]
                    torch.testing.assert_close(
                        ptest.grad, pref.grad, rtol=1e-5, atol=1e-5
                    )

        # Carry shape and dtype mismatch guards in `_run_moe_cross_layer_step`.
        def _eager_scan(body, carry, xs, _regions, **_kwargs):
            n_rows = next(iter(xs.values())).shape[0]
            for row in range(n_rows):
                carry, _ = body(carry, {k: v[row] for k, v in xs.items()})
            return carry, None

        for mode, kw in (
            ("shape_mismatch", {"tokens_3d": False, "bad_shape": True}),
            ("dtype_mismatch", {"tokens_3d": False, "bad_dtype": True}),
        ):
            with self.subTest(mode=mode):
                _, layers_bad, _, pre_bad, _, _, _, stack_bad = (
                    self._build_pair(block_cls, 3, dim)
                )
                _configure_ep_routed(layers_bad, **kw)
                x_bad = torch.randn(2, 2, dim, requires_grad=True)
                with patch(
                    "torchtitan.experiments.tpu.graph_trainer.layer_stack."
                    "scan_with_remat_policy",
                    side_effect=_eager_scan,
                ):
                    with self.assertRaisesRegex(
                        ValueError, "carry shape/dtype mismatch"
                    ):
                        stack_bad.run(
                            pre_bad(x_bad),
                            use_scan=True,
                            save_regions=(LAYER_OUTPUT,),
                            cross_layer_moe_carry=True,
                        )
                with torch._dynamo.config.patch(
                    skip_fwd_side_effects_in_bwd_under_checkpoint=True
                ):
                    torch._dynamo.reset()
                    with self.assertRaisesRegex(
                        (ValueError, torch._dynamo.exc.Unsupported),
                        "carry shape/dtype mismatch",
                    ):
                        stack_bad.run(
                            pre_bad(x_bad),
                            use_scan=True,
                            save_regions=(LAYER_OUTPUT,),
                            cross_layer_moe_carry=True,
                        )

    @patch("torchtitan.distributed.parallelism_context.device_type", "cpu")
    def test_cross_layer_scan_with_deferred_grad_reduce_matches_in_step(self):
        """Cross-layer carry + deferred_grad_reduce matches non-deferred bit-for-bit."""
        from torch.distributed.device_mesh import DeviceMesh
        from torchtitan.experiments.graph_trainer.simple_fsdp import (
            data_parallel,
        )
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.components.remat_regions import (
            LAYER_OUTPUT,
        )
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            _apply_stacked_layers,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        dim = 8
        block_cls = TestPeriodicMoePipeline._make_generic_moe_block_cls()
        started_pg = False
        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method="tcp://localhost:12399",
                world_size=1,
                rank=0,
            )
            started_pg = True
        try:
            mesh = DeviceMesh("cpu", [0])
            (
                _,
                _,
                pre_ref,
                pre_def,
                holder_ref,
                holder_def,
                stack_ref,
                stack_def,
            ) = self._build_pair(block_cls, 3, dim)
            for holder in (holder_ref, holder_def):
                data_parallel(
                    holder,
                    device_mesh=mesh,
                    mode="fully_shard",
                    shard_dim=holder.plan_shard_dims(mesh.size()),
                )
            target_param = stack_def.names[0]
            x_ref = torch.randn(2, 2, dim, requires_grad=True)
            x_def = x_ref.detach().clone().requires_grad_(True)
            grad_out = torch.randn(2, 2, dim)

            with torch._dynamo.config.patch(
                skip_fwd_side_effects_in_bwd_under_checkpoint=True
            ):
                torch._dynamo.reset()
                out_ref = stack_ref.run(
                    pre_ref(x_ref),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    cross_layer_moe_carry=True,
                )
                (out_ref * grad_out).sum().backward()

            with torch._dynamo.config.patch(
                skip_fwd_side_effects_in_bwd_under_checkpoint=True
            ):
                torch._dynamo.reset()
                out_def = stack_def.run(
                    pre_def(x_def),
                    use_scan=True,
                    save_regions=(LAYER_OUTPUT,),
                    deferred_grad_reduce=(target_param,),
                    cross_layer_moe_carry=True,
                )
                (out_def * grad_out).sum().backward()

            torch.testing.assert_close(out_def, out_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(
                x_def.grad, x_ref.grad, rtol=1e-5, atol=1e-5
            )
            for name in stack_ref.names:
                key = name.replace(".", "__")
                want = holder_ref._parameters[key].grad.to_local()
                got = holder_def._parameters[key].grad.to_local()
                torch.testing.assert_close(
                    got, want, rtol=1e-5, atol=1e-5, msg=name
                )

            # _apply_stacked_layers accepts the combination without raising.
            model = self._make_loop_model(
                nn.ModuleDict({str(i): block_cls(dim) for i in range(2)})
            )
            for blk in model.layers.values():
                blk.moe.load_balance_coeff = None
            _apply_stacked_layers(
                model,
                use_scan=True,
                save_regions=(LAYER_OUTPUT,),
                deferred_grad_reduce=(target_param,),
                moe_pipeline=3,
                cross_layer_moe_carry=True,
            )
        finally:
            if started_pg and dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    absltest.main()
