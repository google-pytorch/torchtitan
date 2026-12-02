# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run a model's repeated layers as one loop, with no change to the model.

    scan_layers(model.layers)        in parallelize, like fully_shard
        |  while the graph trainer traces, every op layer i records
        |  (its hooks included) gets the tag scan_layer=i
        v
    traced step -> memory policy, remat -> layer roll -> offload -> compile
                                            one forward and one backward loop

Turned on by ``--compile.scan_layers``. Parameters stay per layer, so names,
state_dict keys, checkpoints and optimizer groups do not change: only the
traced graph does (see ``layer_roll.py``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
import functools

import torch
from torch import nn
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.traceback import annotate

from torchtitan.experiments.graph_trainer.log_activation_memory_policy import (
    log_activation_memory_policy,
)
from torchtitan.experiments.graph_trainer.registry import MEMORY_POLICY_REGISTRY
from torchtitan.experiments.tpu.graph_trainer import layer_roll
from torchtitan.experiments.tpu.graph_trainer.tpu_host_offload import (
    offload_scan_activations,
)
from torchtitan.tools.logging import logger

TAG = "scan_layer"
# The scan offload moves values out of the loops, which exist only after the
# roll; until then these policies tag like their base policy.
OFFLOAD_POLICY_BASE = {
    "full_and_scan_offload": "full",
    "tpu_selective_and_offload": "tpu_selective",
}
_tagged_classes: dict[type, type] = {}
_PRIMITIVES = (int, float, bool, str, type(None))


def _tagged_call(base_call: Callable) -> Callable:
    """``base_call`` run under the layer tag while make_fx traces.

    It wraps ``_call_impl``, not ``forward``, so hooks are tagged too (FSDP
    gathers in a pre-hook land in the loop). ``base_call`` is bound here rather
    than reached with ``super()``: SimpleFSDP subclasses the swapped class
    again, and ``super(type(self), self)`` would then call this forever.
    """

    def _call_impl(self, *args, **kwargs):
        if get_proxy_mode() is None:  # eager, init, checkpoint load
            return base_call(self, *args, **kwargs)
        with annotate({TAG: self._scan_layer}):
            return base_call(self, *args, **kwargs)

    return _call_impl


def _tensor_key(t: torch.Tensor) -> tuple:
    key = (tuple(t.shape), t.dtype, t.requires_grad)
    spec = getattr(t, "_spec", None)
    if spec is not None:  # DTensor
        key += (str(spec.placements), spec.mesh.mesh_dim_names)
    return key


def _layer_signature(layer: nn.Module) -> list[tuple[str, object]]:
    """What must match across layers that share one loop body, by field."""
    state = {
        **dict(layer.named_parameters(remove_duplicate=False)),
        **dict(layer.named_buffers(remove_duplicate=False)),
    }
    tree, hooks = [], []
    for name, sub in layer.named_modules():
        attrs = sorted(
            (k, v) for k, v in vars(sub).items()
            if not k.startswith("_") and isinstance(v, _PRIMITIVES)
        )
        tree.append((name, type(sub).__qualname__, tuple(attrs)))
        for kind in ("_forward_pre_hooks", "_forward_hooks",
                     "_backward_pre_hooks", "_backward_hooks"):
            # By identity: the body runs one layer's hooks for every layer.
            hooks += [(name, kind, id(h)) for h in getattr(sub, kind, {}).values()]
    return [
        ("class", type(layer).__qualname__),
        ("parameter and buffer names", tuple(state)),
        ("parameter and buffer shapes, dtypes, placements",
         tuple(_tensor_key(t) for t in state.values())),
        ("module tree and attributes", tuple(tree)),
        ("hooks", tuple(hooks)),
    ]


def _check_shared_buffers(mods: list[nn.Module], period: int, shared_buffers) -> None:
    """Buffers the loop passes once must hold one value in every layer.

    The values are often not there yet (meta-device init), so the module that
    owns the buffer must also have equal settings (e.g. ``RoPE.config``).
    """
    for name in shared_buffers:
        owner_name, _, buffer_name = name.rpartition(".")
        for i in range(period, len(mods)):
            try:
                ref = mods[i % period].get_submodule(owner_name)
                mod = mods[i].get_submodule(owner_name)
            except AttributeError:
                continue  # this layer kind has no such buffer
            a, b = ref._buffers.get(buffer_name), mod._buffers.get(buffer_name)
            settings = [
                {k: repr(v) for k, v in vars(m).items()
                 if not k.startswith("_") and not isinstance(v, (torch.Tensor, nn.Module))}
                for m in (ref, mod)
            ]
            if a is None or b is None or settings[0] != settings[1] or (
                not a.is_meta and not b.is_meta and not torch.equal(a, b)
            ):
                raise ValueError(
                    f"scan_layers: shared buffer {name} of layer {i} may differ from "
                    f"layer {i % period}'s; remove it from compile.scan_layers_shared_buffers"
                )


def scan_layers(
    layers: nn.ModuleDict | Iterable[nn.Module],
    period: int = 1,
    shared_buffers: tuple[str, ...] = (),
) -> None:
    """Tag ``layers`` so the graph trainer runs them as one loop.

    ``period``: layers per loop step, for layers that repeat with a period
    (Qwen3.5: 3 GatedDeltaNet + 1 attention, period 4). ``shared_buffers``:
    per-layer buffers (FQN after ``layers.<i>.``) the loop will pass once;
    checked to be equal. Raises, naming the field, if layer i differs from
    layer ``i % period``. Each layer's class is swapped for a subclass that
    only adds the tag; parameters are untouched.
    """
    mods = list(layers.values()) if isinstance(layers, nn.ModuleDict) else list(layers)
    if period < 1 or len(mods) < 2 * period or len(mods) % period:
        raise ValueError(
            f"scan_layers: {len(mods)} layers with period {period}; need at "
            "least two periods and a whole number of them"
        )
    for i in range(period, len(mods)):
        ref, sig = _layer_signature(mods[i % period]), _layer_signature(mods[i])
        for (field, a), (_, b) in zip(ref, sig):
            if a != b:
                raise ValueError(
                    f"scan_layers: layer {i} differs from layer {i % period} in "
                    f"{field}: {str(b)[:300]} vs {str(a)[:300]}"
                )
    _check_shared_buffers(mods, period, shared_buffers)
    for i, mod in enumerate(mods):
        cls = type(mod)
        if cls not in _tagged_classes.values():
            if cls not in _tagged_classes:
                _tagged_classes[cls] = type(
                    f"ScanLayer{cls.__name__}",
                    (cls,),
                    {"_call_impl": _tagged_call(cls._call_impl),
                     "__module__": cls.__module__},
                )
            mod.__class__ = _tagged_classes[cls]
        mod._scan_layer = i


def tag_regions(gm: fx.GraphModule) -> dict[tuple[int, str], list[fx.Node]]:
    """Group the graph's nodes by layer: ``{(layer, "fw" | "bw"): nodes}``.

    A node joins the layer in its tag. Autograd copies a forward op's tag to
    its backward ops; only ops with no forward op (the gradient adds where the
    residual stream branches) have no annotation at all. Such a node joins
    layer i if (c) every input it reads is in layer i, or (d) it is the
    incoming gradient: it reads only backward nodes, from layer i and from
    layer i+1 or the loss. Anything else stays outside the loops.
    """
    layer_of: dict[fx.Node, int] = {}
    by_rule = 0
    for node in gm.graph.nodes:  # topological: inputs are decided first
        if node.op != "call_function":
            continue
        layer = (node.meta.get("custom") or {}).get(TAG)
        # Only nodes with no annotation at all: a backward node of another
        # module (final norm, embedding) carries that module's annotation.
        if (
            layer is None
            and node.meta.get("autograd_backward")
            and not node.meta.get("custom")
        ):
            inputs = [a for a in node.all_input_nodes if a.op == "call_function"]
            input_layers = {layer_of.get(a) for a in inputs}
            known_input_layers = input_layers - {None}
            if len(input_layers) == 1 and known_input_layers:  # (c)
                layer = next(iter(known_input_layers))
            elif (
                known_input_layers
                and all(a.meta.get("autograd_backward") for a in inputs)
                and known_input_layers
                <= {min(known_input_layers), min(known_input_layers) + 1}
            ):  # (d)
                layer = min(known_input_layers)
            by_rule += layer is not None
        if layer is not None:
            layer_of[node] = layer
    regions = defaultdict(list)
    for node, layer in layer_of.items():
        role = "bw" if node.meta.get("autograd_backward") else "fw"
        regions[(layer, role)].append(node)
    logger.info(
        f"[scan_layers] {len({k for k, _ in regions})} layers, "
        f"{len(layer_of) - by_rule} tagged nodes, {by_rule} gradient adds "
        "assigned by rule"
    )
    return dict(regions)


def roll_required(compile_config, parallelism) -> str | None:
    """Why the run cannot fall back to unrolled layers, if it cannot."""
    if parallelism.fsdp_reshard_after_forward == "always":
        # Unrolled ZeRO-3 is what the graph trainer refuses: XLA can merge the
        # forward and recomputed all-gathers and keep full weights alive.
        return "ZeRO-3 (fsdp_reshard_after_forward='always') needs the loop"
    if compile_config.memory_policy in OFFLOAD_POLICY_BASE:
        return f"memory_policy={compile_config.memory_policy!r} offloads from the loops"
    return None


def roll_scan_layers(
    gm: fx.GraphModule, example_inputs: tuple, *, required: str | None = None, **roll_kwargs
) -> fx.GraphModule:
    """Roll the tagged layers. If they cannot be rolled: raise when ``required``
    says the run depends on the loop, else train unrolled and say why."""
    try:
        return layer_roll.roll(gm, example_inputs, tag_regions(gm), **roll_kwargs)
    except Exception as e:  # noqa: BLE001 - any refusal falls back to the trace
        if required:
            raise RuntimeError(f"scan_layers could not roll the layers and {required}: {e}") from e
        logger.error(
            "[scan_layers] FALLBACK: training continues unrolled. Reason: "
            f"{type(e).__name__}: {str(e)[:600]}"
        )
        gm.meta["layer_roll"] = {"rolled": 0, "reason": str(e)[:600]}
        return gm


def tag_memory_policy_before_roll(
    gm: fx.GraphModule, example_inputs: tuple | None = None, *, config
) -> fx.GraphModule:
    """The memory policy's tags, without its scan offload (run after the roll)."""
    policy = config.compile.memory_policy
    gm = MEMORY_POLICY_REGISTRY[OFFLOAD_POLICY_BASE.get(policy, policy)](gm, config=config)
    log_activation_memory_policy(gm)
    return gm


def _offload_after_roll(
    gm: fx.GraphModule, example_inputs: tuple, *, names: tuple[str, ...]
) -> fx.GraphModule:
    # The roll raised if it failed (``roll_required``), so the loops exist.
    return offload_scan_activations(gm, names)


def layer_roll_passes(traced_result, config) -> list[Callable]:
    """The roll, then the scan offload if the memory policy asks for it."""
    compile_config = config.compile
    offload = compile_config.memory_policy in OFFLOAD_POLICY_BASE
    passes = [
        functools.partial(
            roll_scan_layers,
            required=roll_required(compile_config, config.parallelism),
            period=compile_config.scan_layers_period,
            state_fqns=traced_result.state_fqns,
            layouts=traced_result.input_subclass_layouts,
            shared_buffers=tuple(compile_config.scan_layers_shared_buffers),
            # The offload reloads one row of a saved stack per backward step,
            # which needs the row picked with index_select inside the body.
            index_saved=offload,
        )
    ]
    if config.compile.enable_remat_barriers:
        from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
            apply_tpu_remat_schedule,
        )

        passes.append(
            functools.partial(
                layer_roll.apply_in_backward_bodies,
                pass_fn=functools.partial(
                    apply_tpu_remat_schedule,
                    num_static_inputs=traced_result.num_static_inputs,
                ),
                num_static_inputs=traced_result.num_static_inputs,
            )
        )
    if offload:
        passes.append(
            functools.partial(
                _offload_after_roll, names=tuple(compile_config.scan_offload)
            )
        )
    return passes
