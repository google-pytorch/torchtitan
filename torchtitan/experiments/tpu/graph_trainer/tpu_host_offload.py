"""Keep named scan saves on host between the scan's two loops.

The forward scan stacks each value it saves for backward into one
``[n_layers, ...]`` tensor, live until the backward loop ends. This pass adds
one host copy per iteration inside each loop body, so the device holds one
row at a time:

    forward body                      backward body
      x     = layer input               i     = loop counter
      out   = layer(x)                  s     = index_select(stack, i)  # host
      saved = ao.offload(clone(x))      s     = ao.reload(s)            # device
      return (out, saved, ...)          use(s)

Which saves go to host is chosen by name (``compile.scan_offload``):

* ``layer_input``: the body output ``clone(x)``, where ``x`` is the carry
  placeholder. Scan saves a body input this way, so no region label can name it.
* a save region, e.g. ``attention.inner_attention``: the body outputs whose
  op carries that ``remat_region`` label. ``scan_with_remat_policy`` saves it.

Saves not named stay in HBM.

``cpu_offload.apply_cpu_offload_pass`` can't do this: it reloads before the
first backward user, which is the backward scan node, so all rows would land
on device at once.
"""

import logging
import operator
from typing import TYPE_CHECKING

import torch

# Registering ao::offload / ao::reload / ao::wait_tensor is an import side
# effect, and this module inserts them without going through cpu_offload.py.
import torch._functorch._activation_offloading.offload_ops  # noqa: F401
import torch.fx
from torch.fx import Node

from torchtitan.experiments.graph_trainer.common_utils import _is_backward_node
from torchtitan.experiments.graph_trainer.cpu_offload import _is_view, _tensor_bytes
from torchtitan.experiments.graph_trainer.memory_policy import (
    _full_memory_policy_pass,
)
from torchtitan.experiments.graph_trainer.registry import register_memory_policy
from torchtitan.experiments.tpu.components.remat_regions import (
    LAYER_OUTPUT,
    REMAT_REGION,
)

if TYPE_CHECKING:
    from torchtitan.experiments.graph_trainer.trainer import GraphTrainer

logger = logging.getLogger(__name__)

_SCAN_HOP = torch.ops.higher_order.scan
# The ``compile.scan_offload`` name of the saved carry.
SAVED_CARRY = "layer_input"


def _scan_body(gm: torch.fx.GraphModule, scan_node: Node) -> torch.fx.GraphModule:
    """The loop body of ``scan_node``, a submodule of ``gm``."""
    # `trace_scan` registers the body as a submodule of the root graph.
    return getattr(gm, scan_node.args[0].target)


def _outputs(body: torch.fx.GraphModule) -> list:
    """The body's output values, in order."""
    return list(next(iter(body.graph.find_nodes(op="output"))).args[0])


def _placeholder(body: torch.fx.GraphModule, index: int) -> Node:
    """The body's input number ``index``."""
    return body.graph.find_nodes(op="placeholder")[index]


def _unwrap_views(node: object) -> object:
    """Peel pure view/alias ops to find the underlying source node."""
    cur = node
    seen: set[Node] = set()
    while isinstance(cur, Node) and cur not in seen and _is_view(cur) and cur.args:
        seen.add(cur)
        cur = cur.args[0]
    return cur


def _saved_carry_index(
    body: torch.fx.GraphModule, node: object, num_carries: int
) -> int | None:
    """If ``node`` is ``clone([view*(]placeholder k))`` for ``0 <= k < num_carries``, return ``k``."""
    if not (
        isinstance(node, Node)
        and node.target is torch.ops.aten.clone.default
        and node.args
    ):
        return None
    src = _unwrap_views(node.args[0])
    phs = body.graph.find_nodes(op="placeholder")
    for k in range(min(num_carries, len(phs))):
        if src is phs[k]:
            return k
    return None


def _is_saved_carry(body: torch.fx.GraphModule, node: object) -> bool:
    """Whether ``node`` is the saved layer input.

    Scan saves a carried input as ``clone(input)``, and the carry is input 0.
    Match placeholder 0 directly (without unwrapping views) so a saved view-clone
    of carry 0 (e.g. from microbatch splitting) cannot collide with ``layer_input``.
    """
    return (
        isinstance(node, Node)
        and node.target is torch.ops.aten.clone.default
        and node.args[0] is _placeholder(body, 0)
    )


def _is_named_save(body: torch.fx.GraphModule, node: object, name: str) -> bool:
    """Whether ``node`` is the save called ``name``: the saved layer input for
    ``"layer_input"``, else an output labeled with region ``name``."""
    if name == SAVED_CARRY:
        return _is_saved_carry(body, node)
    # Scan returns a saved op output as is, with the op's region label.
    return (
        isinstance(node, Node)
        and (node.meta.get("custom") or {}).get(REMAT_REGION) == name
    )


def _only_read_by(node: Node, scan: Node) -> bool:
    """Whether ``scan`` is the only live reader of ``node`` or its views.

    Any other reader would get host memory. Dead users (unused slices that
    tracing ``scan`` leaves) don't count.
    """
    pending, seen = [node], set()
    while pending:
        for user in pending.pop().users:
            # The graph output has no users but is a real reader.
            if user.op == "output":
                return False
            if user is scan or user in seen or not user.users:
                continue
            seen.add(user)
            if not _is_view(user):
                return False
            pending.append(user)
    return True


def _backward_reader(stack: Node) -> tuple[Node, int]:
    """The backward scan that reads ``stack``, and its body placeholder index.

    Body placeholders are ``(*init, *xs, *additional_inputs)``, the same order
    as the scan's operands.
    """
    pending, seen = [stack], set()
    while pending:
        node = pending.pop()
        for user in node.users:
            if user in seen:
                continue
            seen.add(user)
            if user.target is _SCAN_HOP and _is_backward_node(user):
                operands = [*user.args[1], *user.args[2], *user.args[3]]
                if node in operands:
                    return user, operands.index(node)
            elif _is_view(user):
                pending.append(user)
    raise RuntimeError(f"scan offload: no backward scan reads {stack.name}")


def _offload_body_output(body: torch.fx.GraphModule, index: int) -> None:
    """Emit body output ``index`` on host instead of on device."""
    output = next(iter(body.graph.find_nodes(op="output")))
    outs = _outputs(body)
    produced = outs[index]
    with body.graph.inserting_after(produced):
        offload = body.graph.call_function(
            torch.ops.ao.offload.default, args=(produced,)
        )
        offload.meta["val"] = produced.meta["val"].to("cpu")
    with body.graph.inserting_after(offload):
        # The keepalive argument holds the device storage until the copy is done.
        wait = body.graph.call_function(
            torch.ops.ao.wait_tensor.default, args=(offload, produced, produced)
        )
        wait.meta["val"] = offload.meta["val"]
    outs[index] = wait
    output.args = (tuple(outs),)
    body.graph.lint()
    body.recompile()


def _reload_body_slice(body: torch.fx.GraphModule, index: int) -> None:
    """Reload the row that the body indexes out of host placeholder ``index``.

    The reload goes after the index, not on the placeholder: reloading the
    placeholder would copy the whole stack back every iteration.
    """
    param = _placeholder(body, index)
    # One row of the [n_layers, ...] stack. Compared with the row, not with the
    # whole stack, so a one-layer scan (whose row is the whole stack) still
    # passes, e.g. a model scanned in segments with a single dense layer.
    row = param.meta["val"].numel() // param.meta["val"].shape[0]
    users = list(param.users)
    if not users or any(
        u.meta.get("val") is None or u.meta["val"].numel() > row for u in users
    ):
        raise RuntimeError(
            f"scan offload: the backward body reads {param.name} whole, not one "
            "row per iteration"
        )
    for user in users:
        val = user.meta["val"]
        with body.graph.inserting_after(user):
            reload = body.graph.call_function(
                torch.ops.ao.reload.default,
                args=(user, val.device, list(val.size()), list(val.stride())),
            )
            reload.meta["val"] = val
        with body.graph.inserting_after(reload):
            wait = body.graph.call_function(
                torch.ops.ao.wait_tensor.default, args=(reload, user)
            )
            wait.meta["val"] = val
        for consumer in list(user.users):
            if consumer not in (reload, wait):
                consumer.replace_input_with(user, wait)
        user.meta["val"] = val.to("cpu")
    param.meta["val"] = param.meta["val"].to("cpu")
    body.graph.lint()
    body.recompile()


def _offload_one(
    gm: torch.fx.GraphModule, fwd_scan: Node, index: int, name: str
) -> None:
    """Move output ``index`` of ``fwd_scan`` to host.

    Offloads it in the forward body and reloads one row per step in the
    backward body. Raises if anything but the backward scan reads it.
    """
    # A scan node returns what its body returns, so getitem index = body output.
    stacks = [
        u for u in fwd_scan.users
        if u.target is operator.getitem and u.args[1] == index
    ]
    if len(stacks) != 1:
        raise RuntimeError(
            f"scan offload: expected one reader of {fwd_scan.name}[{index}], "
            f"saw {len(stacks)}"
        )
    (stack,) = stacks
    bwd_scan, param_index = _backward_reader(stack)
    if not _only_read_by(stack, bwd_scan):
        raise RuntimeError(
            f"scan offload: {stack.name} is read outside the backward scan, "
            "which would then read host memory"
        )
    _reload_body_slice(_scan_body(gm, bwd_scan), param_index)
    _offload_body_output(_scan_body(gm, fwd_scan), index)
    # Keep `meta["val"]` of the stack and its views in step with the backend.
    pending = [stack]
    while pending:
        node = pending.pop()
        node.meta["val"] = node.meta["val"].to("cpu")
        pending.extend(u for u in node.users if _is_view(u))
    logger.info(
        "scan offload: %s %s %s -> host inside the loop bodies, %.2f GiB",
        name,
        stack.name,
        tuple(stack.meta["val"].shape),
        _tensor_bytes(stack.meta["val"]) / (1024**3),
    )


def _scan_output_stack(fwd_scan: Node, index: int) -> Node | None:
    stacks = [
        u for u in fwd_scan.users
        if u.target is operator.getitem and u.args[1] == index
    ]
    return stacks[0] if len(stacks) == 1 else None


def offload_scan_activations(
    gm: torch.fx.GraphModule,
    names: tuple[str, ...] = (SAVED_CARRY,),
    *,
    min_bytes: int = 0,
    skip_last_layer_output: bool = False,
) -> torch.fx.GraphModule:
    """Move each forward scan's saves named in ``names`` to host, inside the loops.

    Raises if a name matches no save, or if a forward scan saves no carry:
    asking for the offload and silently not getting it gives a correct run at
    the wrong memory.
    """
    found = dict.fromkeys(names, 0)
    no_carry = []  # Forward scans that save no carry, e.g. one of two segments.
    num_forward_scans = 0
    for node in gm.graph.find_nodes(op="call_function", target=_SCAN_HOP):
        if _is_backward_node(node):
            continue
        num_forward_scans += 1
        body = _scan_body(gm, node)
        outs = _outputs(body)
        num_carries = len(node.args[1])
        # Guard multi-carry scans (e.g. compile.scan_moe_cross_layer): saving
        # extra carry placeholders (k >= 1, such as prev_partial_b) across all
        # layers silently bloats HBM because SAVED_CARRY only offloads carry 0.
        if num_carries > 1:
            for idx in range(num_carries, len(outs)):
                o = outs[idx]
                carry_k = _saved_carry_index(body, o, num_carries)
                if carry_k is not None and carry_k >= 1:
                    val = o.meta.get("val") if isinstance(o, Node) else None
                    shape = tuple(val.shape) if isinstance(val, torch.Tensor) else None
                    raise RuntimeError(
                        f"scan offload: {node.name} saves extra carry "
                        f"placeholder {carry_k} ({o.name} shape={shape}) at "
                        f"body output {idx}; ensure '{LAYER_OUTPUT}' is in "
                        "compile.save_regions so backward does not retain "
                        "carried intermediates in HBM"
                    )
        # Log every forward-scan output beyond carries so logs prove exactly
        # which stacks are saved (offloaded vs resident in HBM).
        for idx in range(num_carries, len(outs)):
            o = outs[idx]
            val = o.meta.get("val") if isinstance(o, Node) else None
            shape = tuple(val.shape) if isinstance(val, torch.Tensor) else None
            dtype = val.dtype if isinstance(val, torch.Tensor) else None
            region = (
                (o.meta.get("custom") or {}).get(REMAT_REGION)
                if isinstance(o, Node)
                else None
            )
            carry_k = _saved_carry_index(body, o, num_carries)
            kind = (
                f"carry[{carry_k}]"
                if carry_k is not None
                else (f"region={region}" if region else "other")
            )
            logger.info(
                "scan offload inventory: %s out[%d] %s shape=%s dtype=%s (%s)",
                node.name,
                idx,
                o.name if isinstance(o, Node) else repr(o),
                shape,
                dtype,
                kind,
            )
        offloaded_indices: set[int] = set()
        for name in names:
            saved = [
                i
                for i in range(num_carries, len(outs))
                if _is_named_save(body, outs[i], name)
            ]
            if name == SAVED_CARRY and len(saved) > 1:
                raise RuntimeError(f"scan offload: {node.name} saves its carry twice")
            if name == SAVED_CARRY and not saved:
                no_carry.append(node.name)
            for pos_in_saved, index in enumerate(saved):
                found[name] += 1
                if (
                    name == LAYER_OUTPUT
                    and skip_last_layer_output
                    and len(saved) > 1
                    and pos_in_saved == len(saved) - 1
                ):
                    logger.info(
                        "scan offload: keeping last %s (idx=%d) in HBM",
                        LAYER_OUTPUT,
                        index,
                    )
                    continue
                if name != SAVED_CARRY and min_bytes > 0:
                    stack = _scan_output_stack(node, index)
                    if stack is not None and isinstance(
                        stack.meta.get("val"), torch.Tensor
                    ):
                        nbytes = _tensor_bytes(stack.meta["val"])
                        if nbytes < min_bytes:
                            logger.info(
                                "scan offload: keeping small %s %s (%.2f MiB < %.2f MiB) in HBM",
                                name,
                                stack.name,
                                nbytes / (1024**2),
                                min_bytes / (1024**2),
                            )
                            continue
                _offload_one(gm, node, index, name)
                offloaded_indices.add(index)
        if num_carries > 1:
            unoffloaded = [
                (idx, outs[idx])
                for idx in range(num_carries, len(outs))
                if _is_named_save(body, outs[idx], LAYER_OUTPUT)
                and idx not in offloaded_indices
            ]
            if unoffloaded:
                details = ", ".join(
                    f"out[{idx}]={o.name if isinstance(o, Node) else repr(o)}"
                    for idx, o in unoffloaded
                )
                raise RuntimeError(
                    f"scan offload: multi-carry scan {node.name} leaves "
                    f"'{LAYER_OUTPUT}' in HBM ({details}); multi-carry scans "
                    f"must offload '{LAYER_OUTPUT}' to host (check "
                    "compile.scan_offload, compile.scan_offload_min_bytes, "
                    "and compile.scan_offload_skip_last_layer_output)"
                )
    if not num_forward_scans:
        raise RuntimeError(
            "scan offload found no forward scan; it needs "
            "--compile.use-scan-layers."
        )
    if found.get(SAVED_CARRY) == 0:
        raise RuntimeError(
            f"scan offload: {num_forward_scans} forward scans, none saves its "
            "carry (is the layer input recomputed instead of saved?)"
        )
    if no_carry:
        raise RuntimeError(
            f"scan offload: forward scan(s) {no_carry} of {num_forward_scans} "
            "save no carry (is the layer input recomputed instead of saved?)"
        )
    missing = [name for name, count in found.items() if not count]
    if missing:
        raise RuntimeError(
            f"scan offload: no forward scan saves region(s) {missing} "
            "(is each one in compile.save_regions?)"
        )
    return gm


@register_memory_policy("full_and_scan_offload")
def _full_and_scan_offload_memory_policy_pass(
    gm: torch.fx.GraphModule,
    *,
    config: "GraphTrainer.Config",
) -> torch.fx.GraphModule:
    """Full recompute, then keep the scan's saved layer input on host.

    ``compile.scan_offload`` can only name ``layer_input`` here: full recompute
    saves no region.
    """
    _full_memory_policy_pass(gm, config=config)
    offload_scan_activations(
        gm,
        tuple(config.compile.scan_offload),
        min_bytes=config.compile.scan_offload_min_bytes,
        skip_last_layer_output=config.compile.scan_offload_skip_last_layer_output,
    )
    return gm
