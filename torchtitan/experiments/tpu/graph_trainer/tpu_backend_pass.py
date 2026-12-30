# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Register and construct the 'tpu' pass pipeline for torchtitan's GraphTrainer."""

from __future__ import annotations

from collections import Counter
import contextlib
import functools
import logging
import operator
import threading
import time
import types
from typing import TYPE_CHECKING, Any, Callable

import torch
from torch._dynamo.utils import detect_fake_mode
from torch.utils import _pytree

from torchtitan.experiments.graph_trainer.cpu_offload import (
    apply_cpu_offload_pass,
)
from torchtitan.experiments.graph_trainer.fsdp_passes import (
    schedule_fsdp_comms_to_dense_regions_pass,
)
from torchtitan.experiments.graph_trainer.memory_policy import (
    tag_with_memory_policy_pass,
)
from torchtitan.experiments.graph_trainer.remove_noop_passes import (
    remove_parameter_gradient_markers_pass,
)
from torchtitan.experiments.graph_trainer.selective_activation_remat import (
    selective_activation_remat_pass,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    apply_tpu_fsdp_rs_deadline_schedule,
    apply_tpu_remat_fsdp_all_gather_schedule,
    apply_tpu_remat_schedule,
)
# Imported for the side effect: they register TPU-only memory policies before
# ``tag_with_memory_policy_pass`` looks them up by name.
import torchtitan.experiments.tpu.graph_trainer.tpu_host_offload  # noqa: F401
import torchtitan.experiments.tpu.graph_trainer.tpu_memory_policy  # noqa: F401

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torchtitan.experiments.graph_trainer.make_fx_tracer import TracedResult
    from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
    from torchtitan.experiments.tpu.graph_trainer.config import (
        DualSparseCoreConfig,
    )


def _import_static_compiler():
    """Lazy import so this module is safe to import across environments."""
    from torch_tpu._internal.compile.compiler import StaticCompiler  # pytype: disable=import-error # noqa: F401
    return StaticCompiler


def _optimization_barrier_fake(
    inputs: list[torch.Tensor],
) -> list[torch.Tensor]:
    outputs = []
    for value in inputs:
        output = torch.empty_strided(
            value.shape,
            value.stride(),
            dtype=value.dtype,
            device=value.device,
            requires_grad=value.requires_grad,
        )
        if value.storage_offset():
            output = output.as_strided(
                value.shape,
                value.stride(),
                value.storage_offset(),
            )
        outputs.append(output)
    return outputs


def _ensure_optimization_barrier_fake() -> None:
    # Temporary compatibility shim for TorchTPU 0.0.42.1. The upstream fix is
    # https://github.com/google-pytorch/torch_tpu/pull/2562.
    op_name = "tpu::_optimization_barrier"
    if torch._C._dispatch_has_kernel_for_dispatch_key(op_name, "Meta"):
        return
    torch.library.register_fake(op_name, _optimization_barrier_fake)


def _tensor_storage_id(value: Any) -> int | None:
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        return None
    return value.untyped_storage()._cdata


def _submodule_outputs(
    submodule: torch.fx.GraphModule,
) -> tuple[torch.fx.Node, ...]:
    output = next(node for node in submodule.graph.nodes if node.op == "output")
    return tuple(
        value
        for value in _pytree.tree_leaves(output.args[0])
        if isinstance(value, torch.fx.Node)
    )


def _producer_output_storage(
    parent: torch.fx.GraphModule,
    source: torch.fx.Node,
) -> int | None:
    """Resolve a parent-graph value to the storage produced by a split child.

    ``split_module`` represents a child output as either its ``call_module``
    node (one output) or ``getitem(call_module, index)`` (multiple outputs).
    Follow that reference into the child GraphModule and read the fake tensor
    storage ID from the corresponding output. Values that are not child
    boundaries, or whose output cannot be identified exactly, return ``None``.
    """
    producer = source
    output_index = 0
    if (
        source.op == "call_function"
        and source.target is operator.getitem
        and len(source.args) == 2
        and isinstance(source.args[0], torch.fx.Node)
        and isinstance(source.args[1], int)
    ):
        producer = source.args[0]
        output_index = source.args[1]
    if producer.op != "call_module":
        return None

    outputs = _submodule_outputs(parent.get_submodule(str(producer.target)))
    if source is producer and len(outputs) != 1:
        return None
    if output_index < 0 or output_index >= len(outputs):
        return None
    return _tensor_storage_id(outputs[output_index].meta.get("val"))


def _donatable_input_positions(
    parent: torch.fx.GraphModule,
    call: torch.fx.Node,
    last_use_by_storage: dict[int, int],
    node_order: dict[torch.fx.Node, int],
    protected_storages: set[int],
) -> tuple[int, ...]:
    """Select child inputs whose storage is dead after this parent-graph call.

    Safety is computed over the whole parent before this function is called:
    ``last_use_by_storage`` records the final parent node that consumes each
    split-boundary storage. An input position is donatable only when this call
    is that final consumer, the storage appears once in the call arguments, it
    is not an original graph input or constant, and the child does not return
    an alias of it. XLA may then reuse the input buffer for this child because
    no later child or graph output can observe its previous contents.
    """
    child = parent.get_submodule(str(call.target))
    output_storages = {
        storage
        for output in _submodule_outputs(child)
        if (storage := _tensor_storage_id(output.meta.get("val"))) is not None
    }
    candidates = []
    for position, source in enumerate(call.args):
        if not isinstance(source, torch.fx.Node):
            continue
        storage = _producer_output_storage(parent, source)
        if (
            storage is None
            or last_use_by_storage.get(storage) != node_order[call]
        ):
            continue
        candidates.append((position, storage))

    storage_counts = Counter(storage for _, storage in candidates)
    return tuple(
        position
        for position, storage in candidates
        if storage_counts[storage] == 1
        and storage not in protected_storages
        and storage not in output_storages
    )


def _annotate_internal_donations(
    gm: torch.fx.GraphModule,
    *,
    donate_internal_buffers: bool = True,
) -> None:
    """Annotate forced donors and safe last-use boundaries between children.

    An internal boundary is a tensor produced by one ``call_module`` child and
    passed to another. The analysis first resolves boundary aliases by fake
    tensor storage ID, then scans the complete parent graph to find each
    storage's final consumer. At that consumer, a boundary is donated only if
    it is uniquely referenced, is not an original input or constant, and is
    not also returned by the consuming child. Missing alias metadata disables
    donation for the graph rather than guessing. Inputs explicitly marked
    ``tpu_force_donate`` are always included; ``donate_internal_buffers`` gates
    only inference of additional ordinary device-buffer donors.
    """
    calls = [node for node in gm.graph.nodes if node.op == "call_module"]
    submodules = [gm.get_submodule(str(call.target)) for call in calls]
    for submodule in submodules:
        submodule.meta.pop("tpu_donated_input_positions", None)

    node_order: dict[torch.fx.Node, int] = {}
    last_use_by_storage: dict[int, int] = {}
    protected_storages: set[int] = set()
    inference_disabled_due_to_metadata = False
    if donate_internal_buffers:
        protected_nodes = [
            node
            for node in gm.graph.nodes
            if node.op in ("placeholder", "get_attr")
        ]
        boundary_outputs = [
            output
            for submodule in submodules
            for output in _submodule_outputs(submodule)
        ]
        missing_values = [
            node.name
            for node in (*protected_nodes, *boundary_outputs)
            if "tensor_meta" in node.meta
            and not isinstance(node.meta.get("val"), torch.Tensor)
        ]
        missing_values.extend(
            node.name for node in boundary_outputs if "val" not in node.meta
        )
        if missing_values:
            logger.warning(
                "Disabling inferred TPU split boundary donation: tensor "
                "metadata lacks values for %s",
                missing_values,
            )
            donate_internal_buffers = False
            inference_disabled_due_to_metadata = True
        else:
            node_order = {
                node: index for index, node in enumerate(gm.graph.nodes)
            }
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target is operator.getitem:
                    continue
                for source in node.all_input_nodes:
                    storage = _producer_output_storage(gm, source)
                    if storage is not None:
                        last_use_by_storage[storage] = node_order[node]

            protected_storages = {
                storage
                for node in protected_nodes
                if (storage := _tensor_storage_id(node.meta.get("val")))
                is not None
            }

    donated_count = 0
    donated_bytes = 0
    for call, submodule in zip(calls, submodules, strict=True):
        inferred_positions = (
            _donatable_input_positions(
                gm,
                call,
                last_use_by_storage,
                node_order,
                protected_storages,
            )
            if donate_internal_buffers
            else ()
        )
        placeholders = [
            node for node in submodule.graph.nodes if node.op == "placeholder"
        ]
        forced_positions = tuple(
            position
            for position, placeholder in enumerate(placeholders)
            if placeholder.meta.get("tpu_force_donate", False)
        )
        if inference_disabled_due_to_metadata and not forced_positions:
            continue
        positions = tuple(dict.fromkeys((*inferred_positions, *forced_positions)))
        # _SubmodCompiler deep-copies children; GraphModule.meta is preserved.
        submodule.meta["tpu_donated_input_positions"] = positions
        for position in positions:
            value = placeholders[position].meta.get("val")
            if isinstance(value, torch.Tensor):
                donated_bytes += value.numel() * value.element_size()
        donated_count += len(positions)
    logger.info(
        "TPU split boundary donation: %d child inputs (%d aggregate bytes)",
        donated_count,
        donated_bytes,
    )


_DUAL_SC_PATCH_LOCK = threading.Lock()
_DUAL_SC_ORIG_TRAVERSE_AND_COMPILE = None
_DUAL_SC_ACTIVE_CONFIG = threading.local()


@contextlib.contextmanager
def _maybe_dual_sc_mlir_rewrite(
    dual_sc_config: "DualSparseCoreConfig | None" = None,
):
    """Installs a thread-safe ``traverse_and_compile`` hook for dual-SC pinning."""
    if dual_sc_config is None or not dual_sc_config.enabled:
        yield
        return

    global _DUAL_SC_ORIG_TRAVERSE_AND_COMPILE
    from torch_tpu._internal.compile import tpu_torch_compile  # pytype: disable=import-error
    from torchtitan.experiments.tpu.graph_trainer.mlir_passes.dual_sc_collectives import (
        rewrite_mlir_module,
    )

    with _DUAL_SC_PATCH_LOCK:
        if _DUAL_SC_ORIG_TRAVERSE_AND_COMPILE is None:
            orig_fn = tpu_torch_compile.traverse_and_compile
            _DUAL_SC_ORIG_TRAVERSE_AND_COMPILE = orig_fn

            def _rewriting_traverse_and_compile(
                result_tensors,
                argument_tensors,
                fast_compile=False,
                build_mlir_module=False,
                use_stablehlo_bounds=False,
                argument_layouts=None,
                donated_inputs=None,
                module_name=None,
            ):
                active_cfg = getattr(_DUAL_SC_ACTIVE_CONFIG, "config", None)
                if active_cfg is None or not active_cfg.enabled or build_mlir_module:
                    # Never intercept `build_mlir_module=True` calls (e.g. scan
                    # body extraction for `dispatch_scan.cc`), because
                    # `PyParseMlirText` cannot preserve C++
                    # `ContextedModule::device_assignment_`. All scan-body
                    # collectives are inlined into the outer `build_mlir_module=False`
                    # executable, where this hook remaps & outlines the full module.
                    return orig_fn(
                        result_tensors=result_tensors,
                        argument_tensors=argument_tensors,
                        fast_compile=fast_compile,
                        build_mlir_module=build_mlir_module,
                        use_stablehlo_bounds=use_stablehlo_bounds,
                        argument_layouts=argument_layouts if argument_layouts is not None else [],
                        donated_inputs=list(donated_inputs) if donated_inputs else [],
                        module_name=module_name,
                    )
                t0 = time.time()
                mod = tpu_torch_compile.build_mlir(
                    result_tensors,
                    argument_tensors,
                    use_stablehlo_bounds=use_stablehlo_bounds,
                )
                mlir_text = tpu_torch_compile.serialize_mlir_text(
                    mod, enable_debug_info=True
                )
                donated = list(donated_inputs) if donated_inputs else []
                rewritten_text, da_info, stats = rewrite_mlir_module(
                    mlir_text,
                    config=active_cfg,
                    donated_inputs=donated,
                    remap_device_assignment=True,
                )
                if not da_info.get("verified", False):
                    logger.warning(
                        "[dual_sc_collectives] Failed to verify resolved_da (%s); "
                        "falling back to default traverse_and_compile.",
                        da_info,
                    )
                    return orig_fn(
                        result_tensors=result_tensors,
                        argument_tensors=argument_tensors,
                        fast_compile=fast_compile,
                        build_mlir_module=build_mlir_module,
                        use_stablehlo_bounds=use_stablehlo_bounds,
                        argument_layouts=argument_layouts if argument_layouts is not None else [],
                        donated_inputs=donated,
                        module_name=module_name,
                    )
                total_pinned = (
                    stats["sc0_ag"]
                    + stats["sc0_rs"]
                    + stats["sc1_ag"]
                    + stats["sc1_rs"]
                    + stats.get("sc_small_ep_rs", 0)
                )
                t_rw = time.time() - t0
                logger.info(
                    "[dual_sc_collectives] rewrote MLIR in %.2fs (len %d -> %d, "
                    "donated=%d, da=%s): %s",
                    t_rw,
                    len(mlir_text),
                    len(rewritten_text),
                    len(donated),
                    da_info,
                    stats,
                )
                if total_pinned == 0:
                    logger.warning(
                        "[dual_sc_collectives] 0 collectives matched; falling back to "
                        "default traverse_and_compile."
                    )
                    return orig_fn(
                        result_tensors=result_tensors,
                        argument_tensors=argument_tensors,
                        fast_compile=fast_compile,
                        build_mlir_module=build_mlir_module,
                        use_stablehlo_bounds=use_stablehlo_bounds,
                        argument_layouts=argument_layouts if argument_layouts is not None else [],
                        donated_inputs=donated,
                        module_name=module_name,
                    )
                layouts_arg: list[list[int]] = []
                if argument_layouts:
                    unsupported_layout = False
                    for entry in argument_layouts:
                        if entry is None or (
                            isinstance(entry, (list, tuple)) and len(entry) == 0
                        ):
                            layouts_arg.append([])
                        elif isinstance(entry, (list, tuple)) and all(
                            isinstance(v, int) and not isinstance(v, bool)
                            for v in entry
                        ):
                            layouts_arg.append(list(entry))
                        else:
                            # PyLayout 3-tuples (minor_to_major, tiles,
                            # element_size_in_bits) or custom layout objects
                            # cannot be passed losslessly to compile_mlir's
                            # vector<vector<int64_t>> argument_layouts.
                            unsupported_layout = True
                            break
                    if unsupported_layout:
                        logger.warning(
                            "[dual_sc_collectives] Unsupported non-flat "
                            "argument_layouts entry; falling back to default "
                            "traverse_and_compile."
                        )
                        return orig_fn(
                            result_tensors=result_tensors,
                            argument_tensors=argument_tensors,
                            fast_compile=fast_compile,
                            build_mlir_module=build_mlir_module,
                            use_stablehlo_bounds=use_stablehlo_bounds,
                            argument_layouts=argument_layouts,
                            donated_inputs=donated,
                            module_name=module_name,
                        )
                new_mod = tpu_torch_compile.parse_mlir_text(rewritten_text)
                exe = tpu_torch_compile.compile_mlir(
                    new_mod,
                    fast_compile=fast_compile,
                    argument_layouts=layouts_arg,
                )
                return types.SimpleNamespace(
                    module=new_mod if build_mlir_module else None,
                    executable=exe,
                )

            tpu_torch_compile.traverse_and_compile = _rewriting_traverse_and_compile

    prev_cfg = getattr(_DUAL_SC_ACTIVE_CONFIG, "config", None)
    _DUAL_SC_ACTIVE_CONFIG.config = dual_sc_config
    try:
        yield
    finally:
        _DUAL_SC_ACTIVE_CONFIG.config = prev_cfg


def tpu_backend_compile_pass(
    gm: torch.fx.GraphModule,
    example_inputs: tuple,
    *,
    is_fwd: bool = True,
    donated_input_positions: tuple[int, ...] = (),
    dual_sc_config: "DualSparseCoreConfig | None" = None,
) -> torch.fx.GraphModule:
    """Terminal pass in the TPU graph pipeline: lowers gm into a static XLA binary.

    This pass inspects the traced GraphModule (`gm`), logs op and collective statistics
    when debug logging is enabled, filters out non-Tensor slots if necessary, and
    compiles the graph using `StaticCompiler` (`lazy PJRT/XLA lowering`). The forward
    method of the module is then rebound to execute the compiled XLA executable directly,
    eliminating per-node host dispatch overhead during training steps.
    """
    StaticCompiler = _import_static_compiler()

    example_inputs = _restore_pinned_host_compile_inputs(gm, example_inputs)

    # Only iterate over nodes and count op/collective statistics when debug logging is enabled.
    if logger.isEnabledFor(logging.DEBUG):
        op_counter: Counter = Counter()
        for n in gm.graph.nodes:
            if n.op == "call_function":
                op_counter[str(n.target)] += 1
        ag = sum(c for t, c in op_counter.items() if "all_gather" in t)
        rs = sum(c for t, c in op_counter.items() if "reduce_scatter" in t)
        wait = sum(c for t, c in op_counter.items() if "wait_tensor" in t)
        ob = sum(c for t, c in op_counter.items() if "optimization_barrier" in t)
        n_nodes = sum(1 for _ in gm.graph.nodes)
        n_call = sum(1 for n in gm.graph.nodes if n.op == "call_function")
        logger.debug(
            f"[tpu_backend_pass] graph in: {n_nodes} nodes "
            f"({n_call} call_function); collectives: {ag} all_gather, "
            f"{rs} reduce_scatter, {wait} wait_tensor; "
            f"optimization_barrier nodes: {ob}"
        )

    output_node = next(n for n in gm.graph.nodes if n.op == "output")
    original_outs = output_node.args[0]
    tensor_outs: list = []
    non_tensor_slots: list[tuple[int, object]] = []
    for i, out in enumerate(original_outs):
        if out is None:
            tensor_outs.append(out)
        elif isinstance(out, torch.fx.Node):
            val = out.meta.get("val")
            if val is None or isinstance(val, torch.Tensor):
                tensor_outs.append(out)
            else:
                non_tensor_slots.append((i, val))
        else:
            non_tensor_slots.append((i, out))
    if non_tensor_slots:
        logger.info(
            f"[tpu_backend_pass] filtering {len(non_tensor_slots)} non-Tensor "
            f"output(s) before TpuBackend lowering: positions "
            f"{[p for p, _ in non_tensor_slots]}"
        )
        output_node.args = (tuple(tensor_outs),)
        gm.graph.lint()
        gm.recompile()

    t0 = time.time()
    logger.info("[tpu_backend_pass] StaticCompiler(gm, example_inputs) ...")
    donated_positions = set(donated_input_positions)
    donated_inputs = []
    tensor_index = 0
    for position, value in enumerate(example_inputs):
        if not isinstance(value, torch.Tensor):
            continue
        if position in donated_positions:
            donated_inputs.append(tensor_index)
        tensor_index += 1
    compiler_kwargs = {"is_fwd": is_fwd}
    if donated_inputs:
        # Added in TorchTPU PR #2800. Keep this keyword conditional so the
        # default no-donation path also works with older TorchTPU builds.
        compiler_kwargs["donated_inputs"] = donated_inputs
    with _maybe_dual_sc_mlir_rewrite(dual_sc_config):
        executable = StaticCompiler()(gm, list(example_inputs), **compiler_kwargs)
    elapsed = time.time() - t0
    logger.info(
        f"[tpu_backend_pass] StaticCompiler ready in {elapsed:.1f}s "
        "(PJRT compile finishes lazily on first execute)"
    )

    gm._tpu_executable = executable

    # StaticCompiler may invoke ``traverse_and_compile`` lazily on first call.
    dual_sc_pending = bool(dual_sc_config is not None and dual_sc_config.enabled)

    def _run_executable(*flat_inputs):
        nonlocal dual_sc_pending
        if dual_sc_pending:
            dual_sc_pending = False
            with _maybe_dual_sc_mlir_rewrite(dual_sc_config):
                return executable(*flat_inputs)
        return executable(*flat_inputs)

    if non_tensor_slots:
        def _compiled_forward(*flat_inputs):
            outs = list(_run_executable(*flat_inputs))
            for pos, val in non_tensor_slots:
                outs.insert(pos, val)
            return tuple(outs)
    else:
        def _compiled_forward(*flat_inputs):
            return _run_executable(*flat_inputs)

    gm.forward = _compiled_forward  # type: ignore[method-assign]
    return gm


def _restore_pinned_host_compile_inputs(
    gm: torch.fx.GraphModule,
    example_inputs: tuple,
) -> tuple:
    """Represent AO host inputs as TPU tensors in PJRT pinned-host memory.

    Forward/backward separation and ``split_module`` propagate an AO host
    output as a CPU fake tensor. Its runtime value is instead a TPU tensor
    backed by PJRT pinned-host memory. StaticCompiler reads that placement from
    a TPU fake tensor's ``_is_pinned_host`` marker, so reconstruct the compiler
    input for both whole and partitioned graphs.
    """
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    pinned_positions = []
    for index, placeholder in enumerate(placeholders):
        metadata_value = placeholder.meta.get("val")
        reload_consumer = any(
            user.op == "call_function"
            and user.target is torch.ops.ao.reload.default
            and user.args
            and user.args[0] is placeholder
            for user in placeholder.users
        )
        if (
            isinstance(metadata_value, torch.Tensor)
            and metadata_value.device.type == "cpu"
            and (placeholder.meta.get("tpu_force_donate") or reload_consumer)
        ):
            pinned_positions.append(index)

    if not pinned_positions:
        return example_inputs
    if len(placeholders) != len(example_inputs):
        raise ValueError(
            "TPU graph input count does not match its placeholders: "
            f"{len(example_inputs)} != {len(placeholders)}"
        )

    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is None:
        fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()
    compile_inputs = list(example_inputs)
    with fake_mode:
        for index in pinned_positions:
            value = compile_inputs[index]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    "TPU pinned-host graph input must have a Tensor example: "
                    f"position {index} is {type(value).__name__}"
                )
            pinned_value = torch.empty_strided(
                value.shape,
                value.stride(),
                dtype=value.dtype,
                device="tpu",
                requires_grad=value.requires_grad,
            )
            pinned_value._is_pinned_host = True
            compile_inputs[index] = pinned_value
    return tuple(compile_inputs)


def tpu_backend_compile_partitioned_pass(
    gm: torch.fx.GraphModule,
    example_inputs: tuple,
    *,
    is_fwd: bool = True,
    donate_internal_buffers: bool = False,
) -> torch.fx.GraphModule:
    """Discover child inputs and compile each split GraphModule independently."""
    # TorchTPU is an optional dependency, so importing its private split helper
    # at module load time would break host-only TorchTitan tests.
    from torch_tpu._internal.compile.split_compiler import _SubmodCompiler

    _ensure_optimization_barrier_fake()
    fake_mode = detect_fake_mode(example_inputs)
    if fake_mode is None:
        fake_mode = torch._subclasses.fake_tensor.FakeTensorMode()

    _annotate_internal_donations(
        gm,
        donate_internal_buffers=donate_internal_buffers,
    )

    def compile_submodule(
        submodule: torch.fx.GraphModule,
        submodule_inputs: list[torch.Tensor],
        *,
        module_name: str | None = None,
    ) -> torch.fx.GraphModule:
        # Newer TorchTPU passes this diagnostic name to the callback, while
        # the canonical build calls it with only the module and inputs.
        del module_name
        return tpu_backend_compile_pass(
            submodule,
            tuple(submodule_inputs),
            is_fwd=is_fwd,
            donated_input_positions=tuple(
                submodule.meta.get("tpu_donated_input_positions", ())
            ),
        )

    compiler = _SubmodCompiler(gm, compile_submodule, fake_mode)
    # ProcessGroups can cross split-module boundaries as opaque inputs. The
    # FakeTensor dispatch cache compares inputs while propagating each child's
    # output shapes, but torchbind ProcessGroups do not implement equality.
    # This setting is scoped to child-output propagation and does not alter
    # graph tracing or TorchTPU executable caches.
    cache_was_enabled = fake_mode.cache_enabled
    fake_mode.cache_enabled = False
    # Match TorchTPU's SplitCompiler: fake execution must not fire user saved-
    # tensor pack/unpack hooks that are intended to run once at runtime.
    with (
        torch._dynamo.utils._disable_saved_tensors_hooks_during_tracing(),
    ):
        try:
            compiler.run(*example_inputs)
        finally:
            fake_mode.cache_enabled = cache_was_enabled
    gm.recompile()
    return gm


# Qualified ``*_fwd_res`` op name -> qualified primal-only ``*_fwd`` op name.
_GDN_RES_TO_PRIMAL: dict[str, str] = {
    "tt_qwen35::tokamax_gdn_fwd_res": "tt_qwen35::tokamax_gdn_fwd",
    "tt_qwen35::tokamax_gdn_segments_fwd_res": (
        "tt_qwen35::tokamax_gdn_segments_fwd"
    ),
    "tt_qwen35::gated_delta_fwd_res": "tt_qwen35::gated_delta_fwd",
    "tt_qwen35::gated_delta_segments_fwd_res": (
        "tt_qwen35::gated_delta_segments_fwd"
    ),
}


def _lookup_op_packet(qualified_name: str) -> Any:
    """``torch.ops.<ns>.<name>`` for ``"<ns>::<name>"``, or ``None``."""
    namespace, name = qualified_name.split("::", 1)
    return getattr(getattr(torch.ops, namespace), name, None)


def _demote_unused_gdn_residuals_pass(
    gm: torch.fx.GraphModule,
    example_inputs: Any = None,
) -> torch.fx.GraphModule:
    """Rewrites Tokamax GDN ``*_fwd_res`` nodes whose residuals are dead.

    After the memory policy decides what backward recomputes, a forward
    ``*_fwd_res`` node whose residual outputs have no users only needs its
    primal output, so it is replaced by the matching primal-only ``*_fwd`` op,
    which skips materializing the residuals. Nodes with any live residual, a
    non-``getitem`` user, or no tensor ``val`` on the primal output are left
    unchanged.
    """
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function":
            continue
        target = node.target
        if not isinstance(target, torch._ops.OpOverload):
            continue
        primal_name = _GDN_RES_TO_PRIMAL.get(target.name())
        if primal_name is None:
            continue
        fwd_only_op = _lookup_op_packet(primal_name)
        if fwd_only_op is None:
            continue
        out_users: list[torch.fx.Node] = []
        dead_users: list[torch.fx.Node] = []
        residuals_live = False
        for u in list(node.users):
            if (
                u.op == "call_function"
                and u.target is operator.getitem
                and len(u.args) == 2
                and isinstance(u.args[1], int)
            ):
                if u.args[1] == 0:
                    out_users.append(u)
                elif len(u.users) == 0:
                    dead_users.append(u)
                else:
                    residuals_live = True
            else:
                residuals_live = True
        if residuals_live or not out_users:
            continue
        primal_val = out_users[0].meta.get("val")
        if not isinstance(primal_val, torch.Tensor):
            continue
        with gm.graph.inserting_before(node):
            primal = gm.graph.call_function(
                fwd_only_op.default, args=node.args, kwargs=node.kwargs
            )
            primal.meta = dict(node.meta)
            primal.meta["val"] = primal_val
        for out_user in out_users:
            out_user.replace_all_uses_with(primal)
            gm.graph.erase_node(out_user)
        for u in dead_users:
            gm.graph.erase_node(u)
        gm.graph.erase_node(node)
        changed = True
    if changed:
        gm.recompile()
    return gm


def construct_tpu_transform_passes(
    traced_result: "TracedResult",
    config: "GraphTrainer.Config",
) -> list[Callable]:
    """Build transforms that must run on the complete joint FX graph.

    Graph splitting consumes remat and FSDP metadata produced here, so these
    transforms run once before partitioning. Compilation is deliberately absent:
    split mode compiles each resulting child graph independently.
    """
    passes: list[Callable] = [remove_parameter_gradient_markers_pass]

    memory_policy = getattr(config.compile, "memory_policy", "none")
    fsdp_barrier_policy = config.compile.fsdp_barrier_policy
    if fsdp_barrier_policy != "none" and (
        memory_policy in (None, "none")
        or not config.compile.enable_remat_barriers
    ):
        raise ValueError(
            "compile.fsdp_barrier_policy requires GraphTrainer "
            "rematerialization and compile.enable_remat_barriers"
        )

    if memory_policy and memory_policy != "none":
        passes.append(
            functools.partial(tag_with_memory_policy_pass, config=config)
        )
        # Same order as the CUDA pipeline in ``graph_trainer/passes.py``: tag,
        # then inject, then remat. A no-op unless the policy tagged something
        # MUST_CPU_OFFLOAD, but without it the offloading policies set their
        # tags and this pipeline drops them -- the run is correct and uses
        # exactly the memory it would have used with offloading off.
        passes.append(
            functools.partial(
                apply_cpu_offload_pass,
                # Split mode places complete H2D pairs by executable after
                # partition ownership is known. Keep the generic pre-split
                # rewrite at the first consumer in that mode.
                prefetch_lookahead=(
                    0
                    if config.compile.graph_split.enabled
                    else config.compile.cpu_offload_prefetch_n_layers
                ),
                defer_n_layers=(
                    0
                    if config.compile.graph_split.enabled
                    else config.compile.cpu_offload_defer_n_layers
                ),
            )
        )
        passes.append(selective_activation_remat_pass)
        passes.append(_demote_unused_gdn_residuals_pass)
        if config.compile.enable_remat_barriers:
            passes.append(
                functools.partial(
                    apply_tpu_remat_schedule,
                    num_static_inputs=traced_result.num_static_inputs,
                )
            )
            if fsdp_barrier_policy != "none":
                passes.append(
                    functools.partial(
                        apply_tpu_remat_fsdp_all_gather_schedule,
                        num_static_inputs=traced_result.num_static_inputs,
                        prefetch_distance=(
                            config.compile.fsdp_barrier_prefetch_distance
                        ),
                    )
                )
        logger.info(
            f"[tpu_backend_pass] activation checkpointing enabled "
            f"(memory_policy={memory_policy!r}); prepended "
            f"tag_with_memory_policy + selective_activation_remat"
        )

    from torchtitan.experiments.tpu.graph_trainer.passes.insert_combine_barriers import (
        apply_combine_barrier_pass,
    )
    from torchtitan.experiments.tpu.graph_trainer.passes.insert_ep_chunk_barriers import (
        apply_ep_chunk_barrier_pass,
    )
    passes.append(apply_combine_barrier_pass)
    passes.append(apply_ep_chunk_barrier_pass)

    if fsdp_barrier_policy != "none":
        model_config = config.model
        n_layers = len(model_config.layers)
        # TransformerBlock.Config exposes ``moe`` independently of the concrete
        # expert implementation, including TPU-converted GroupedExperts.
        moe_layer_ids = frozenset(
            index
            for index, layer in enumerate(model_config.layers)
            if layer.moe is not None
        )
        passes.append(
            functools.partial(
                schedule_fsdp_comms_to_dense_regions_pass,
                moe_layer_ids=moe_layer_ids,
                n_layers=n_layers,
                strict=False,
            )
        )
        if fsdp_barrier_policy == "interleave":
            passes.append(
                functools.partial(
                    apply_tpu_fsdp_rs_deadline_schedule,
                    n_layers=n_layers,
                    strict=False,
                )
            )

    parameter_patterns = config.compile.fsdp_allreduce_slice_parameter_patterns
    if parameter_patterns:
        from torchtitan.experiments.tpu.graph_trainer.passes.reduce_scatter_allreduce import (
            apply_selected_reduce_scatter_allreduce_pass,
        )

        passes.append(
            functools.partial(
                apply_selected_reduce_scatter_allreduce_pass,
                parameter_patterns=parameter_patterns,
                max_input_bytes=(
                    config.compile.fsdp_allreduce_slice_max_input_bytes
                ),
            )
        )
    # Run gradient-accumulation passes before reduce-scatter bucketing so each
    # parameter gradient still has an unbucketed single-input path to its FSDP
    # collective / scan output. `fuse_tgmm_v2_dw_accum` runs first and folds
    # gmm_v2_swiglu dW13 adds into `tgmm_v2(..., partial_sum=...)`;
    # `scan_fuse_fp32_grad_accum` then upgrades the remaining 2-microbatch
    # gradient sums (dW2, dense projections, shared experts, etc.) to FP32.
    if config.compile.fuse_tgmm_v2_dw_accum:
        from torchtitan.experiments.tpu.graph_trainer.passes.fuse_tgmm_v2_dw_accum import (
            apply_fuse_tgmm_v2_dw_accum_pass,
        )

        passes.append(apply_fuse_tgmm_v2_dw_accum_pass)
    if config.compile.scan_fuse_fp32_grad_accum:
        from torchtitan.experiments.tpu.graph_trainer.passes.fuse_fp32_grad_accum import (
            apply_scan_fuse_fp32_grad_accum_pass,
        )

        passes.append(apply_scan_fuse_fp32_grad_accum_pass)
    bucket_bytes = config.compile.scan_bucket_reduce_scatter_max_input_bytes
    if bucket_bytes > 0:
        from torchtitan.experiments.tpu.graph_trainer.passes.bucket_reduce_scatters import (
            apply_scan_reduce_scatter_bucketing_pass,
        )

        passes.append(
            functools.partial(
                apply_scan_reduce_scatter_bucketing_pass,
                max_input_bytes=bucket_bytes,
                max_bucket_bytes=(
                    config.compile.scan_bucket_reduce_scatter_max_bucket_bytes
                ),
                dense_max_chunk_elems=(
                    config.compile.scan_bucket_reduce_scatter_dense_max_chunk_elems
                ),
            )
        )
    ag_bucket_bytes = config.compile.scan_bucket_all_gather_max_output_bytes
    if ag_bucket_bytes > 0:
        from torchtitan.experiments.tpu.graph_trainer.passes.bucket_all_gathers import (
            apply_scan_all_gather_bucketing_pass,
        )

        passes.append(
            functools.partial(
                apply_scan_all_gather_bucketing_pass,
                max_output_bytes=ag_bucket_bytes,
                max_bucket_bytes=(
                    config.compile.scan_bucket_all_gather_max_bucket_bytes
                ),
            )
        )
    if config.compile.scan_expert_all_gathers_under_attn:
        from torchtitan.experiments.tpu.graph_trainer.passes.expert_all_gathers_under_splash import (
            apply_scan_expert_all_gathers_under_attn,
        )

        passes.append(
            functools.partial(
                apply_scan_expert_all_gathers_under_attn,
                include_bwd=(
                    config.compile.scan_expert_all_gathers_under_attn_bwd
                ),
                min_bytes=(
                    config.compile.scan_expert_all_gathers_under_attn_min_bytes
                ),
            )
        )
    if config.compile.scan_backward_weight_prefetch:
        from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
            apply_scan_backward_weight_prefetch,
        )

        passes.append(
            functools.partial(
                apply_scan_backward_weight_prefetch,
                include_copy_views=(
                    config.compile.scan_weight_prefetch_include_copy_views
                ),
                min_1d_bytes=config.compile.scan_weight_prefetch_min_1d_bytes,
            )
        )
    if config.compile.scan_forward_weight_prefetch:
        from torchtitan.experiments.tpu.graph_trainer.passes.scan_forward_weight_prefetch import (
            apply_scan_forward_weight_prefetch,
        )

        passes.append(
            functools.partial(
                apply_scan_forward_weight_prefetch,
                include_copy_views=(
                    config.compile.scan_weight_prefetch_include_copy_views
                ),
                min_1d_bytes=config.compile.scan_weight_prefetch_min_1d_bytes,
            )
        )
    if config.compile.scan_backward_drop_pipeline_ties:
        from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_pipeline_ties import (
            apply_scan_backward_drop_pipeline_ties,
        )

        passes.append(
            functools.partial(
                apply_scan_backward_drop_pipeline_ties,
                fence_gather_inputs=(
                    config.compile.scan_backward_drop_pipeline_ties_fence_gather_inputs
                ),
            )
        )
    if config.compile.scan_backward_ep_prefetch:
        from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_ep_prefetch import (
            apply_scan_backward_ep_prefetch,
        )

        passes.append(
            functools.partial(
                apply_scan_backward_ep_prefetch,
                min_bytes=config.compile.scan_backward_ep_prefetch_min_bytes,
                max_gathers=config.compile.scan_backward_ep_prefetch_max_gathers,
                fence_after_last_use=(
                    config.compile.scan_backward_ep_prefetch_fence
                ),
            )
        )
    return passes


def _tpu_compile_pass(config: "GraphTrainer.Config") -> Callable:
    """The terminal compile pass, with Dual-SparseCore pinning when enabled."""
    if config.compile.dual_sc_collectives.enabled:
        return functools.partial(
            tpu_backend_compile_pass,
            dual_sc_config=config.compile.dual_sc_collectives,
        )
    return tpu_backend_compile_pass


def construct_tpu_pass_pipeline(
    traced_result: "TracedResult",
    config: "GraphTrainer.Config",
) -> list[Callable]:
    """Build the normal unsplit pipeline: joint transforms, then compilation."""
    return [
        *construct_tpu_transform_passes(traced_result, config),
        _tpu_compile_pass(config),
    ]


def construct_tpu_forward_pass_pipeline(
    traced_result: "TracedResult",
    config: "GraphTrainer.Config",
) -> list[Callable]:
    """Pipeline for a forward-only graph (``make_fwd_step``).

    There is no backward, so the memory policy / rematerialization and the
    FSDP backward schedules (reduce-scatter deadlines) do not apply. The EP
    barrier passes and the terminal compiler run as in the training pipeline,
    including Dual-SparseCore pinning when enabled (the forward still has the
    FSDP weight all-gathers and the EP collectives); the compiler donates no
    inputs, so the live parameters stay intact.
    """
    del traced_result
    from torchtitan.experiments.tpu.graph_trainer.passes.insert_combine_barriers import (
        apply_combine_barrier_pass,
    )
    from torchtitan.experiments.tpu.graph_trainer.passes.insert_ep_chunk_barriers import (
        apply_ep_chunk_barrier_pass,
    )

    return [
        remove_parameter_gradient_markers_pass,
        apply_combine_barrier_pass,
        apply_ep_chunk_barrier_pass,
        _tpu_compile_pass(config),
    ]


# Global registry dict so both construct_tpu_pass_pipeline and PASS_PIPELINE_REGISTRY["tpu"] work
PASS_PIPELINE_REGISTRY: dict[str, Callable] = {
    "tpu": construct_tpu_pass_pipeline
}


def register() -> None:
    """Ensure the 'tpu' pipeline is registered."""
    PASS_PIPELINE_REGISTRY["tpu"] = construct_tpu_pass_pipeline


__all__ = [
    "tpu_backend_compile_pass",
    "tpu_backend_compile_partitioned_pass",
    "construct_tpu_transform_passes",
    "construct_tpu_pass_pipeline",
    "construct_tpu_forward_pass_pipeline",
    "register",
    "PASS_PIPELINE_REGISTRY",
]
