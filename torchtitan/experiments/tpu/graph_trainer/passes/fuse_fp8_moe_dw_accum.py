"""Fold cross-chunk / cross-microbatch FP8 MoE `dW13` and `dW2` adds into `tgmm_v2` `partial_sum`.

Under EP token chunking (`ep_token_chunks >= 2`) or 2-microbatch MoE pipelining,
each MoE layer calls `tt_experts::fp8_moe_mlp[_fused]_bwd` once per chunk on the
same expert weights, and autograd sums the resulting `dw13` (`getitem(..., 1)`)
and `dw2` (`getitem(..., 2)`) tensors across chunks — either directly via
`aten.add.Tensor` (BF16) or via `_ChunkWeight` + `_Fp32GradAccumulator`
(`to_bf16(add(...add(to_fp32(dw_0), to_fp32(dw_1))...))`).

Because both `dW13` and `dW2` in the FP8 path execute through native
`tokamax_tgmm_v2.tgmm_v2` (which supports in-place `partial_sum` with
`rhs_scale` and FP8 operands), this FX pass chains chunks in topological graph
order through `fp8_moe_mlp[_fused]_bwd_accum[_w13|_w2]`, eliminating both
cross-chunk `add_convert_fusion`s and cutting duplicate weight-gradient HBM.

When `insert_ep_chunk_barriers` (`c >= 4`) attaches a chunk `k` weight gradient
(or its FP32 cast/partial sum) as a dead-end ordering operand to chunk `k + 2`'s
`_optimization_barrier`, the pass threads `(prev_dw, clone(slice(prev_dw)))`
through a local `_optimization_barrier` right after chunk `k` so chunk `k + 2`
still depends strictly on chunk `k` (preserving `max_inflight`) while leaving
`prev_dw` single-consumer for in-place `partial_sum` buffer donation.
"""

from __future__ import annotations

import contextlib
import logging
import operator
from typing import Any

import torch
from torch._guards import detect_fake_mode
import torch.fx as fx

from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)

logger = logging.getLogger(__name__)

_DW13_OUT_IDX = 1
_DW2_OUT_IDX = 2
_DW_OUT_INDICES = (_DW13_OUT_IDX, _DW2_OUT_IDX)

# Maps each supported backward op name to `(family, has_dw13_accum, has_dw2_accum)`.
_OP_STATE: dict[str, tuple[str, bool, bool]] = {
    "tt_experts::fp8_moe_mlp_bwd": ("base", False, False),
    "tt_experts::fp8_moe_mlp_bwd_accum_w13": ("base", True, False),
    "tt_experts::fp8_moe_mlp_bwd_accum_w2": ("base", False, True),
    "tt_experts::fp8_moe_mlp_bwd_accum": ("base", True, True),
    "tt_experts::fp8_moe_mlp_fused_bwd": ("fused", False, False),
    "tt_experts::fp8_moe_mlp_fused_bwd_accum_w13": ("fused", True, False),
    "tt_experts::fp8_moe_mlp_fused_bwd_accum_w2": ("fused", False, True),
    "tt_experts::fp8_moe_mlp_fused_bwd_accum": ("fused", True, True),
    "tt_moe::lineage_moe_bwd": ("lineage", False, False),
    "tt_moe::lineage_moe_bwd_accum_w13": ("lineage", True, False),
    "tt_moe::lineage_moe_bwd_accum_w2": ("lineage", False, True),
    "tt_moe::lineage_moe_bwd_accum": ("lineage", True, True),
}

_STATE_TO_ATTR: dict[tuple[str, bool, bool], str] = {
    ("base", True, False): "fp8_moe_mlp_bwd_accum_w13",
    ("base", False, True): "fp8_moe_mlp_bwd_accum_w2",
    ("base", True, True): "fp8_moe_mlp_bwd_accum",
    ("fused", True, False): "fp8_moe_mlp_fused_bwd_accum_w13",
    ("fused", False, True): "fp8_moe_mlp_fused_bwd_accum_w2",
    ("fused", True, True): "fp8_moe_mlp_fused_bwd_accum",
    ("lineage", True, False): "lineage_moe_bwd_accum_w13",
    ("lineage", False, True): "lineage_moe_bwd_accum_w2",
    ("lineage", True, True): "lineage_moe_bwd_accum",
}


def _op_name(target: object) -> str | None:
    if isinstance(target, torch._ops.OpOverload):
        return target.name()
    return None


def _is_tensor_add(node: fx.Node) -> bool:
    if node.op != "call_function" or len(node.args) != 2:
        return False
    target = node.target
    if target is operator.add or target is torch.add:
        pass
    elif isinstance(target, torch._ops.OpOverload) and target.name() in (
        "aten::add.Tensor",
        "aten::add",
    ):
        pass
    else:
        return False
    return node.kwargs.get("alpha", 1) == 1


def _cast_dtype(node: fx.Node) -> torch.dtype | None:
    """If `node` is a same-device dtype-only cast, returns its target dtype."""
    if node.op != "call_function" or len(node.args) < 1:
        return None
    name = _op_name(node.target)
    if name in ("aten::_to_copy", "aten::_to_copy.default"):
        if any(
            k not in ("dtype", "layout", "device", "pin_memory", "memory_format")
            for k in node.kwargs
        ):
            return None
        dev = node.kwargs.get("device")
        if dev is not None:
            src_val = (
                node.args[0].meta.get("val")
                if isinstance(node.args[0], fx.Node)
                else None
            )
            if not isinstance(src_val, torch.Tensor) or dev != src_val.device:
                return None
        dtype = node.kwargs.get("dtype")
        return dtype if isinstance(dtype, torch.dtype) else None
    if name == "aten::to.dtype" and len(node.args) >= 2:
        dtype = node.args[1]
        return dtype if isinstance(dtype, torch.dtype) else None
    if name in (
        "prims::convert_element_type",
        "prims::convert_element_type.default",
    ) and len(node.args) == 2:
        dtype = node.args[1]
        return dtype if isinstance(dtype, torch.dtype) else None
    return None


def _dw_producer(node: fx.Node) -> tuple[fx.Node, str, int] | None:
    """If `node` is `getitem(fp8_moe_mlp[_fused]_bwd*, 1|2)`, returns `(bwd, name, out_idx)`."""
    if (
        not isinstance(node, fx.Node)
        or node.op != "call_function"
        or node.target is not operator.getitem
        or len(node.args) != 2
        or node.args[1] not in _DW_OUT_INDICES
        or not isinstance(node.args[0], fx.Node)
    ):
        return None
    bwd = node.args[0]
    if bwd.op != "call_function":
        return None
    name = _op_name(bwd.target)
    if name not in _OP_STATE:
        return None
    return bwd, name, int(node.args[1])


def _tensor_meta(node: fx.Node) -> tuple[torch.Size, torch.dtype] | None:
    val = node.meta.get("val")
    if isinstance(val, torch.Tensor):
        return val.shape, val.dtype
    return None


def _is_dead_end_barrier_user(node: fx.Node, user: fx.Node) -> bool:
    """True when `user` is `_optimization_barrier` consuming `node` with no `getitem`."""
    if user.op != "call_function" or user.target is not _optimization_barrier:
        return False
    slots = [i for i, a in enumerate(user.args) if a is node]
    if not slots:
        return False
    read_slots = {
        u.args[1]
        for u in user.users
        if u.op == "call_function"
        and u.target is operator.getitem
        and len(u.args) == 2
        and isinstance(u.args[1], int)
    }
    return all(slot not in read_slots for slot in slots)


def _split_users(
    node: fx.Node, expected_user: fx.Node
) -> list[fx.Node] | None:
    """Validates `node`'s users are `expected_user` plus optional dead-end barriers.

    Returns the list of dead-end `_optimization_barrier` users, or `None` if
    any other consumer exists.
    """
    barriers: list[fx.Node] = []
    saw_expected = False
    for u in node.users:
        if u is expected_user:
            saw_expected = True
        elif _is_dead_end_barrier_user(node, u):
            barriers.append(u)
        else:
            return None
    return barriers if saw_expected else None


def _resolve_upgraded_op(
    bwd_name: str, out_idx: int
) -> tuple[torch._ops.OpOverload, bool, bool] | None:
    """Returns `(new_target, old_has_w13, old_has_w2)` or `None` if already accumulated."""
    from torchtitan.experiments.tpu.kernels import fp8_expert_segment_matmul  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import

    family, has_w13, has_w2 = _OP_STATE[bwd_name]
    if out_idx == _DW13_OUT_IDX:
        if has_w13:
            return None
        new_state = (family, True, has_w2)
    else:
        if has_w2:
            return None
        new_state = (family, has_w13, True)
    attr = _STATE_TO_ATTR[new_state]
    if family == "lineage":
        from torchtitan.experiments.tpu.kernels import lineage_moe_op  # noqa: F401  # pylint: disable=g-import-not-at-top,unused-import

        return getattr(torch.ops.tt_moe, attr).default, has_w13, has_w2
    return getattr(torch.ops.tt_experts, attr).default, has_w13, has_w2


def _collect_add_tree(
    root_add: fx.Node,
    *,
    fp32_widened: bool,
    root_consumer: fx.Node | None,
) -> (
    tuple[
        list[tuple[fx.Node, fx.Node, fx.Node | None]],
        list[fx.Node],
        list[tuple[fx.Node, fx.Node, set[fx.Node]]],
    ]
    | None
):
    """Collects an entire binary `aten.add.Tensor` tree of FP8 dW leaves.

    Returns `(leaves, internal_adds, barrier_refs)` where:
      - `leaves`: list of `(bwd_node, getitem_node, optional_fp32_cast_node)`
      - `internal_adds`: list of `add` nodes in post-order (children before parent)
      - `barrier_refs`: list of `(barrier_node, old_operand_node, covered_bwds)`
        for every dead-end `_optimization_barrier` attached to any node in the tree.
    Returns `None` if any leaf is not a qualifying FP8 dW producer (e.g. mixed
    overflow tail leaves) or if any internal node has non-barrier extra users.
    """
    leaves: list[tuple[fx.Node, fx.Node, fx.Node | None]] = []
    internal_adds: list[fx.Node] = []
    barrier_refs: list[tuple[fx.Node, fx.Node, set[fx.Node]]] = []
    seen_bwds: set[fx.Node] = set()
    expected_out_idx: int | None = None
    expected_meta: tuple[torch.Size, torch.dtype] | None = None

    def _visit(node: fx.Node, parent: fx.Node | None) -> set[fx.Node] | None:
        nonlocal expected_out_idx, expected_meta
        if not isinstance(node, fx.Node):
            return None

        if _is_tensor_add(node):
            if parent is not None:
                barriers = _split_users(node, parent)
                if barriers is None:
                    return None
            else:
                # Top-level direct add: users are downstream consumers, not erased.
                barriers = []
            lhs, rhs = node.args
            lhs_bwds = _visit(lhs, node)
            if lhs_bwds is None:
                return None
            rhs_bwds = _visit(rhs, node)
            if rhs_bwds is None:
                return None
            covered = lhs_bwds | rhs_bwds
            for b in barriers:
                barrier_refs.append((b, node, set(covered)))
            internal_adds.append(node)
            return covered

        # Leaf node.
        if parent is None:
            return None
        cast_node: fx.Node | None = None
        if fp32_widened:
            if _cast_dtype(node) != torch.float32:
                return None
            cast_barriers = _split_users(node, parent)
            if cast_barriers is None:
                return None
            get_node = node.args[0]
            if not isinstance(get_node, fx.Node):
                return None
            get_barriers = _split_users(get_node, node)
            if get_barriers is None:
                return None
            cast_node = node
        else:
            get_node = node
            cast_barriers = []
            get_barriers = _split_users(get_node, parent)
            if get_barriers is None:
                return None

        prod = _dw_producer(get_node)
        if prod is None:
            return None
        bwd_node, _, out_idx = prod
        if bwd_node in seen_bwds:
            return None
        meta = _tensor_meta(get_node)
        if expected_out_idx is None:
            expected_out_idx = out_idx
            expected_meta = meta
        else:
            if out_idx != expected_out_idx or meta != expected_meta:
                return None
        seen_bwds.add(bwd_node)
        leaves.append((bwd_node, get_node, cast_node))
        for b in get_barriers:
            barrier_refs.append((b, get_node, {bwd_node}))
        if cast_node is not None:
            for b in cast_barriers:
                barrier_refs.append((b, cast_node, {bwd_node}))
        return {bwd_node}

    if _visit(root_add, root_consumer) is None:
        return None
    if len(leaves) < 2:
        return None
    return leaves, internal_adds, barrier_refs


def _insert_barrier_token(
    gm: fx.GraphModule,
    dw_node: fx.Node,
    insert_after: fx.Node,
) -> tuple[fx.Node, fx.Node]:
    """Threads `(dw_node, clone(slice(dw_node)))` through a local barrier.

    Returns `(donated_dw, token)` where `donated_dw` is the sole full-tensor
    value for `partial_sum` donation and `token` is a tiny (`<= 256`-byte)
    ordering anchor depending strictly on `dw_node`.
    """
    val = dw_node.meta.get("val")
    is_bwd = bool(dw_node.meta.get("autograd_backward", True))
    with gm.graph.inserting_before(insert_after.next):
        cur = dw_node
        if isinstance(val, torch.Tensor) and val.ndim >= 1:
            slice_shape = []
            for dim, size in enumerate(val.shape):
                end = min(128, size) if dim == val.ndim - 1 else min(1, size)
                slice_shape.append(end)
                cur = gm.graph.call_function(
                    torch.ops.aten.slice.Tensor, args=(cur, dim, 0, end)
                )
                if is_bwd:
                    cur.meta["autograd_backward"] = True
            with detect_fake_mode([val]) or contextlib.nullcontext():
                tok_val = torch.empty(
                    tuple(slice_shape), dtype=val.dtype, device=val.device
                )
            cur.meta["val"] = tok_val
        else:
            tok_val = val

        tok = gm.graph.call_function(torch.ops.aten.clone.default, args=(cur,))
        if tok_val is not None:
            tok.meta["val"] = tok_val
        if is_bwd:
            tok.meta["autograd_backward"] = True

        b_tok = gm.graph.call_function(
            _optimization_barrier, args=(dw_node, tok)
        )
        if val is not None and tok_val is not None:
            b_tok.meta["val"] = (val, tok_val)
        if is_bwd:
            b_tok.meta["autograd_backward"] = True

        donated_dw = gm.graph.call_function(
            operator.getitem, args=(b_tok, 0)
        )
        donated_dw.meta = dict(dw_node.meta)
        tok_out = gm.graph.call_function(operator.getitem, args=(b_tok, 1))
        tok_out.meta = dict(tok.meta)
        return donated_dw, tok_out


def _replace_barrier_operand(
    barrier: fx.Node, old_node: fx.Node, new_node: fx.Node
) -> None:
    """Replaces `old_node` with `new_node` in `barrier` and updates `meta['val']`."""
    new_args = list(barrier.args)
    b_val = barrier.meta.get("val")
    new_vals = list(b_val) if isinstance(b_val, tuple) else None
    new_node_val = new_node.meta.get("val")
    for idx, arg in enumerate(new_args):
        if arg is old_node:
            new_args[idx] = new_node
            if new_vals is not None and idx < len(new_vals):
                new_vals[idx] = new_node_val
    barrier.args = tuple(new_args)
    if new_vals is not None:
        barrier.meta["val"] = tuple(new_vals)


def _rewrite_chain(
    gm: fx.GraphModule,
    *,
    root_to_replace: fx.Node,
    leaves: list[tuple[fx.Node, fx.Node, fx.Node | None]],
    internal_adds: list[fx.Node],
    barrier_refs: list[tuple[fx.Node, fx.Node, set[fx.Node]]],
    extra_erases: list[fx.Node],
    order: dict[fx.Node, int],
) -> int:
    """Chains `leaves` in graph order via `partial_sum`, preserving barrier ordering."""
    ordered = sorted(leaves, key=lambda item: order[item[0]])
    bwd_to_pos = {bwd: idx for idx, (bwd, _, _) in enumerate(ordered)}
    first_prod = _dw_producer(ordered[0][1])
    assert first_prod is not None
    out_idx = first_prod[2]

    # Validate every late bwd op can accept `out_idx` accumulation.
    upgrades: list[tuple[torch._ops.OpOverload, bool, bool]] = []
    for pos in range(1, len(ordered)):
        late_bwd = ordered[pos][0]
        late_name = _op_name(late_bwd.target)
        assert late_name is not None
        upg = _resolve_upgraded_op(late_name, out_idx)
        if upg is None:
            return 0
        upgrades.append(upg)

    # Map every dead-end barrier reference to its latest covered chunk position
    # (`owner_pos`) and verify every barrier sits strictly after `ordered[owner_pos]`.
    barriers_by_owner: dict[int, list[tuple[fx.Node, fx.Node]]] = {}
    for barrier, old_op, covered in barrier_refs:
        owner_pos = max(bwd_to_pos[b] for b in covered)
        owner_bwd = ordered[owner_pos][0]
        if order[barrier] <= order[owner_bwd]:
            return 0
        barriers_by_owner.setdefault(owner_pos, []).append((barrier, old_op))

    # Perform the rewrite sequentially from chunk 0 -> C - 1.
    chain_gets: list[fx.Node] = [ordered[0][1]]
    chain_bwds: list[fx.Node] = [ordered[0][0]]
    # Ensure `get_0` sits immediately after `bwd_0` so subsequent chunks see it.
    if order[ordered[0][1]] > order[ordered[1][0]]:
        ordered[0][0].append(ordered[0][1])

    for pos in range(1, len(ordered)):
        prev_get = chain_gets[pos - 1]
        prev_bwd = chain_bwds[pos - 1]
        late_bwd, late_get, _ = ordered[pos]
        accum_target, _, old_has_w2 = upgrades[pos - 1]

        # If `prev_get` (or an erased cast/partial owned by `pos - 1`) feeds any
        # dead-end barrier, create a local 256-byte barrier token right after
        # `prev_get` so `prev_get` stays single-consumer for in-place donation
        # while the barrier still depends strictly on `prev_bwd`.
        owner_barriers = barriers_by_owner.get(pos - 1, [])
        if owner_barriers:
            # Ensure prev_get is placed right after prev_bwd so the token sits
            # before both `late_bwd` and every barrier after `prev_bwd`.
            prev_bwd.append(prev_get)
            accum_input, tok_out = _insert_barrier_token(
                gm, prev_get, insert_after=prev_get
            )
            for barrier, old_op in owner_barriers:
                _replace_barrier_operand(barrier, old_op, tok_out)
        else:
            accum_input = prev_get

        # Build canonical args for the upgraded op:
        # `*_accum_w13`: (*base, dw13)
        # `*_accum_w2`:  (*base, dw2)
        # `*_accum`:     (*base, dw13, dw2)
        if out_idx == _DW13_OUT_IDX and old_has_w2:
            new_args = (*late_bwd.args[:-1], accum_input, late_bwd.args[-1])
        else:
            new_args = (*late_bwd.args, accum_input)

        with gm.graph.inserting_before(late_bwd):
            new_bwd = gm.graph.call_function(
                accum_target,
                args=new_args,
                kwargs=dict(late_bwd.kwargs),
            )
            new_bwd.meta = dict(late_bwd.meta)

        late_bwd.replace_all_uses_with(new_bwd)
        gm.graph.erase_node(late_bwd)
        # Keep `late_get` immediately after `new_bwd` for the next hop in chain.
        new_bwd.append(late_get)
        chain_bwds.append(new_bwd)
        chain_gets.append(late_get)

    final_get = chain_gets[-1]
    for barrier, old_op in barriers_by_owner.get(len(ordered) - 1, []):
        _replace_barrier_operand(barrier, old_op, final_get)

    root_to_replace.replace_all_uses_with(final_get)

    # Erase all dead nodes in reverse dependency order (root -> internal adds -> leaf casts).
    to_erase: list[fx.Node] = [
        *extra_erases,
        *reversed(internal_adds),
        *(cast for _, _, cast in ordered if cast is not None),
    ]
    seen_erase: set[fx.Node] = set()
    for dead in to_erase:
        if dead in seen_erase:
            continue
        seen_erase.add(dead)
        if not dead.users:
            gm.graph.erase_node(dead)

    return len(ordered) - 1


def _fuse_in_graph(gm: fx.GraphModule, sub_name: str = "") -> int:
    """Folds qualifying FP8 `dW13` and `dW2` adds inside one FX graph."""
    fused_total = 0
    while True:
        order = {n: i for i, n in enumerate(gm.graph.nodes)}
        changed = False

        # Pass A: FP32-widened `_ChunkWeight` + `_Fp32GradAccumulator` chains
        # (`cast_back(bf16, add_tree(cast(fp32, getitem(bwd_k, 1|2))))`).
        for node in list(gm.graph.nodes):
            target_dtype = _cast_dtype(node)
            if target_dtype not in (torch.bfloat16, torch.float16):
                continue
            src = node.args[0]
            if not isinstance(src, fx.Node) or not _is_tensor_add(src):
                continue
            src_meta = _tensor_meta(src)
            if src_meta is not None and src_meta[1] != torch.float32:
                continue
            collected = _collect_add_tree(
                src, fp32_widened=True, root_consumer=node
            )
            if collected is None:
                continue
            leaves, internal_adds, barrier_refs = collected
            leaf_meta = _tensor_meta(leaves[0][1])
            if leaf_meta is not None and leaf_meta[1] != target_dtype:
                continue
            n_fused = _rewrite_chain(
                gm,
                root_to_replace=node,
                leaves=leaves,
                internal_adds=internal_adds,
                barrier_refs=barrier_refs,
                extra_erases=[node],
                order=order,
            )
            if n_fused:
                fused_total += n_fused
                changed = True
                break
        if changed:
            continue

        # Pass B: Direct same-dtype `aten.add.Tensor` trees (e.g. 2-microbatch
        # pipelining or `accumulate_chunk_weight_grads_fp32=False`). Start from
        # topmost adds (whose users are not another qualifying tensor add).
        for node in list(gm.graph.nodes):
            if not _is_tensor_add(node):
                continue
            if any(_is_tensor_add(u) for u in node.users):
                continue
            collected = _collect_add_tree(
                node, fp32_widened=False, root_consumer=None
            )
            if collected is None:
                continue
            leaves, internal_adds, barrier_refs = collected
            n_fused = _rewrite_chain(
                gm,
                root_to_replace=node,
                leaves=leaves,
                internal_adds=internal_adds,
                barrier_refs=barrier_refs,
                extra_erases=[],
                order=order,
            )
            if n_fused:
                fused_total += n_fused
                changed = True
                break
        if not changed:
            break

    if fused_total:
        gm.graph.lint()
        gm.recompile()
        label = f" ({sub_name})" if sub_name else ""
        logger.info(
            "[fuse_fp8_moe_dw_accum]%s: folded %d FP8 dW13/dW2 add(s) into"
            " tgmm_v2 partial_sum",
            label,
            fused_total,
        )
    return fused_total


def apply_fuse_fp8_moe_dw_accum_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Folds FP8 `dW13`/`dW2` cross-chunk adds in `gm` and its `scan` bodies."""
    del example_inputs
    total = _fuse_in_graph(gm)
    seen: set[str] = set()
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target is torch.ops.higher_order.scan
            and node.args
            and isinstance(node.args[0], fx.Node)
            and node.args[0].op == "get_attr"
        ):
            sub_name = str(node.args[0].target)
            if sub_name in seen:
                continue
            seen.add(sub_name)
            sub_gm = getattr(gm, sub_name, None)
            if isinstance(sub_gm, fx.GraphModule):
                total += _fuse_in_graph(sub_gm, sub_name=sub_name)
    if total:
        logger.info(
            "[fuse_fp8_moe_dw_accum] Total: folded %d FP8 dW13/dW2 add(s)",
            total,
        )
    return gm
