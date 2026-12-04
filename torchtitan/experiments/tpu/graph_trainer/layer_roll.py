# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Layer roll: rewrite the L repeated layers of a traced step graph as two loops.

    traced step graph (unrolled)          rolled graph
      embed                                 embed
      L0 fw -> L1 fw -> ... -> Ln fw   =>   scan(fw body) over stacked layer inputs
      loss                                  loss
      Ln bw -> ... -> L1 bw -> L0 bw        scan(bw body), last layer first
      per-layer grads                       per-layer grads = rows of bw outputs

1. ``regions`` (``scan_layers.tag_regions``) give each layer's fw and bw nodes.
2. ``_plan`` checks that every layer's region is the same program (``_canon``)
   and sorts each region input: ``carry`` (the previous layer's output),
   ``perlayer`` (stacked to ``[L, ...]``), ``shared`` (one value for every
   layer) or ``const``.
3. ``_build_body`` copies the first layer's region into a new graph: the body.
4. ``_rolled_fn`` replays the graph and runs one ``scan`` in place of each
   group of regions; ``make_fx`` retraces the replay into the rolled graph.

Anything that does not match raises; the caller then keeps the unrolled graph.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
from dataclasses import dataclass
import difflib
import time

import torch
from torch._dynamo.utils import detect_fake_mode
from torch._guards import tracing, TracingContext
from torch._higher_order_ops.scan import scan_op
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.traceback import annotate, preserve_node_meta

from torchtitan.tools.logging import logger

# torch_tpu runs a scan body that carries this annotation in reverse (step i
# reads and writes row L-1-i), so the backward loop needs no flips.
SCAN_REVERSE_ANNOTATION = "torch_tpu_scan_reverse"
_SCAN = torch.ops.higher_order.scan
_REDUCE_OPS = {0: "sum", 1: "avg", 2: "product", 3: "min", 4: "max"}


def _target_name(target) -> str:
    return str(target) if hasattr(target, "overloadpacket") else repr(target)


def _torchbind_key(gm: fx.GraphModule, target: str) -> tuple:
    """Key a ``get_attr`` by value: make_fx lifts one attribute per call site,
    so the same ProcessGroup or ReduceOp arrives under a new name in each layer."""
    obj = getattr(gm, target, None)
    if not isinstance(obj, torch.ScriptObject):
        return ("attr", target)
    kind = obj._type().qualified_name()
    if kind.endswith("c10d.ProcessGroup"):
        from torch._C._distributed_c10d import ProcessGroup

        return ("process_group", ProcessGroup.unbox(obj).group_name)
    if kind.endswith("c10d.ReduceOp"):
        return ("reduce_op", int(obj.op()))
    return ("object", kind, id(obj))


def _value_key(v) -> object:
    if isinstance(v, torch.ScriptObject):
        return ("S",)
    if isinstance(v, torch.Tensor):
        return ("T", str(v.dtype), tuple(v.shape), tuple(v.stride()))
    if isinstance(v, (tuple, list)):
        return tuple(_value_key(x) for x in v)
    return repr(v)


def _canon(nodes: list[fx.Node], gm: fx.GraphModule):
    """A region as a comparable program: ``(form, inputs, outputs)``.

    ``form`` has one entry per node: target, args with region nodes renumbered
    and outside nodes numbered by first use, the output value's type, and
    whether something outside reads it (so equal forms have their outputs at
    the same positions). ``inputs`` are the outside nodes, ``outputs`` the
    nodes read outside.
    """
    inside = {n: i for i, n in enumerate(nodes)}
    inputs, input_index = [], {}

    def key(a):
        if isinstance(a, fx.Node):
            if a in inside:
                return ("n", inside[a])
            if a.op == "get_attr":
                return _torchbind_key(gm, a.target)
            if a not in input_index:
                input_index[a] = len(inputs)
                inputs.append(a)
            return ("x", input_index[a])
        if isinstance(a, (list, tuple)):
            return tuple(key(x) for x in a)
        if isinstance(a, dict):
            return tuple(sorted((k, key(v)) for k, v in a.items()))
        return repr(a)

    outputs = [n for n in nodes if any(u not in inside for u in n.users)]
    read_outside = set(outputs)
    form = [
        (_target_name(n.target), key(n.args), key(n.kwargs), _value_key(n.meta.get("val")),
         n in read_outside)
        for n in nodes
    ]
    return form, inputs, outputs


def _first_diff(a: list, b: list) -> str | None:
    if len(a) != len(b):
        return f"node count {len(a)} vs {len(b)}"
    for j, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return f"node {j}: {str(x)[:300]} != {str(y)[:300]}"
    return None


def _functional_of(node: fx.Node):
    """The out-of-place overload of an in-place aten op (``add_`` -> ``add``)."""
    t = node.target
    if node.op != "call_function" or not isinstance(t, torch._ops.OpOverload):
        return None
    name = t._schema.name.split("::")[-1]
    first = t._schema.arguments[0] if t._schema.arguments else None
    if not name.endswith("_") or name.startswith("_") or not (
        first is not None and first.alias_info and first.alias_info.is_write
    ):
        return None
    packet = getattr(torch.ops.aten, name[:-1], None)
    return getattr(packet, t._overloadname, None) if packet is not None else None


def _input_mutations(nodes: list[fx.Node], inputs: list[fx.Node]) -> list[tuple]:
    """``[(node index, input index, out-of-place op)]`` for in-place updates of
    a region input (e.g. MoE token counters). The body computes the new value
    out of place; the loop writes it back to the input afterwards."""
    input_index = {e: k for k, e in enumerate(inputs)}
    mutations = []
    for j, n in enumerate(nodes):
        op = _functional_of(n)
        if op is None or not isinstance(n.args[0], fx.Node) or n.args[0] not in input_index:
            continue
        if any(u in nodes[j + 1:] for u in n.args[0].users):
            raise RuntimeError(f"{n.target} updates a region input the region reads again")
        mutations.append((j, input_index[n.args[0]], op))
    return mutations


class _SourceMeta:
    """Carries node meta through the ``make_fx`` retrace.

    make_fx keeps only ``meta["custom"]`` (what ``fx.traceback.annotate`` sets),
    so each replayed node is annotated with the index of its source node, and
    ``restore`` copies the source's meta (recompute tags, ``autograd_backward``,
    ``module_fqn``, ...) back onto the new nodes, scan bodies included. Passes
    after the roll (remat barriers, offload) read it.
    """

    KEY = "_layer_roll_source"
    SKIP = {
        "val", "tensor_meta", "example_value", "stack_trace", "nn_module_stack",
        "source_fn_stack", "from_node", "torch_fn", "original_aten", "custom",
    }

    def __init__(self):
        self.sources: list[fx.Node] = []

    def custom(self, node: fx.Node, extra: dict | None = None) -> dict:
        self.sources.append(node)
        return {
            **(node.meta.get("custom") or {}),
            **(extra or {}),
            self.KEY: len(self.sources) - 1,
        }

    def annotate(self, node: fx.Node):
        return annotate(self.custom(node))

    def restore(self, gm: fx.GraphModule) -> int:
        restored = 0
        modules = [gm, *(m for m in gm.modules() if isinstance(m, fx.GraphModule) and m is not gm)]
        for mod in modules:
            for n in mod.graph.nodes:
                custom = n.meta.get("custom")
                if not custom or self.KEY not in custom:
                    continue
                src = self.sources[custom[self.KEY]]
                for k, v in src.meta.items():
                    if k not in self.SKIP:
                        n.meta[k] = v
                if src.name.endswith("_recomputed"):  # names change in the body
                    n.meta["roll_recomputed"] = True
                new_custom = {**(src.meta.get("custom") or {}), **custom}
                del new_custom[self.KEY]
                if new_custom:
                    n.meta["custom"] = new_custom
                else:
                    n.meta.pop("custom", None)
                restored += 1
        return restored


def _build_body(gm, nodes, inputs, outputs, mutations, meta, reverse) -> fx.GraphModule:
    """Copy one layer's region into a new graph: the loop body.

    Body inputs are the region inputs (ints are baked in); body outputs are
    the region outputs, then the new values of in-place updated inputs.
    """
    g = fx.Graph()
    env = {}
    for k, e in enumerate(inputs):
        if not isinstance(e.meta.get("val"), torch.Tensor):
            env[e] = e.meta["val"]  # an int computed outside, e.g. a size
            continue
        env[e] = g.placeholder(f"in{k}")
        env[e].meta = dict(e.meta)

    def load(a):
        if a not in env and a.op == "get_attr":
            env[a] = g.get_attr(a.target)
            env[a].meta = dict(a.meta)
        return env[a]

    # The reverse annotation goes on every body node: the scan body inherits
    # node custom meta from here, not from the annotate() around the call.
    extra = {SCAN_REVERSE_ANNOTATION: True} if reverse else None
    out_of_place = {j: op for j, _, op in mutations}
    graph_order = {n: i for i, n in enumerate(gm.graph.nodes)}
    for j, n in enumerate(nodes):
        if n.target is torch.ops.c10d.allreduce_.default:
            # A scan body cannot hold the torchbind ProcessGroup / ReduceOp of
            # the in-place c10d all-reduce: use the functional one + wait.
            # The body returns the result as a new value, so the update must
            # have no other reader: refuse a region input (the update would not
            # reach the tensor outside) and any later reader of the tensor.
            (tensors, group, op) = n.args[:3]
            group_key, op_key = _torchbind_key(gm, group.target), _torchbind_key(gm, op.target)
            if len(tensors) != 1 or tensors[0] not in env or tensors[0] in inputs \
                    or any(u is not n and graph_order[u] > graph_order[n] for u in tensors[0].users) \
                    or group_key[0] != "process_group" \
                    or op_key[0] != "reduce_op" or op_key[1] not in _REDUCE_OPS:
                raise RuntimeError(f"cannot rewrite c10d.allreduce_ {n.name} for a loop body")
            reduced = g.call_function(
                torch.ops._c10d_functional.all_reduce.default,
                (load(tensors[0]), _REDUCE_OPS[op_key[1]], group_key[1]),
            )
            waited = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (reduced,))
            for x in (reduced, waited):
                x.meta = dict(tensors[0].meta)
                x.meta["custom"] = meta.custom(n, extra)
            env[n] = ([waited], None)
            continue
        env[n] = g.node_copy(n, load)
        env[n].meta["custom"] = meta.custom(n, extra)
        if j in out_of_place:
            env[n].target = out_of_place[j]
        # Body inputs are rows of stacks, so contiguous even where the tensor
        # they replace was not: a view legal on the old strides can fail.
        if env[n].target is torch.ops.aten.view.default:
            env[n].target = torch.ops.aten.reshape.default
        if env[n].target is torch.ops.aten.as_strided.default:
            raise RuntimeError("as_strided in a layer depends on its input strides")
    g.output(tuple(env[o] for o in outputs) + tuple(env[nodes[j]] for j, _, _ in mutations))

    # The trace's SymInts would become scan inputs; the shapes are static.
    def specialize(a):
        if isinstance(a, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return {torch.SymInt: int, torch.SymFloat: float, torch.SymBool: bool}[type(a)](a)
        if isinstance(a, (list, tuple)):
            return type(a)(specialize(x) for x in a)
        if isinstance(a, dict):
            return {k: specialize(v) for k, v in a.items()}
        return a

    for n in g.nodes:
        n.args, n.kwargs = specialize(n.args), specialize(n.kwargs)
    return fx.GraphModule(gm, g)


def _same_value(a: fx.Node, b: fx.Node, buffer_keys: dict, depth: int = 8) -> bool:
    """Whether ``a`` and ``b`` compute the same value: the same pure op on the
    same inputs. Two graph inputs count as equal only if both are per-layer
    copies of a buffer listed as shared (e.g. each layer's RoPE table)."""
    if a is b:
        return True
    if a.op == "placeholder" and b.op == "placeholder":
        return buffer_keys.get(a) is not None and buffer_keys.get(a) == buffer_keys.get(b)
    t = a.target
    if (
        depth == 0 or a.op != "call_function" or b.op != "call_function" or t != b.target
        or not isinstance(t, torch._ops.OpOverload) or t._schema.is_mutable
        or torch.Tag.nondeterministic_seeded in t.tags
    ):
        return False

    def eq(x, y):
        if isinstance(x, fx.Node) or isinstance(y, fx.Node):
            return isinstance(x, fx.Node) and isinstance(y, fx.Node) \
                and _same_value(x, y, buffer_keys, depth - 1)
        if isinstance(x, (list, tuple, dict)) or isinstance(y, (list, tuple, dict)):
            if type(x) is not type(y) or len(x) != len(y):
                return False
            if isinstance(x, dict):
                return x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
            return all(eq(u, v) for u, v in zip(x, y))
        return type(x) is type(y) and x == y

    return eq(a.args, b.args) and eq(a.kwargs, b.kwargs)


@dataclass
class _Group:
    """One loop: the L regions of one role, and how they map onto a scan."""

    role: str                  # "fw" or "bw"
    forms: list                # _canon of each region, in loop order
    kinds: list                # per region input: ("carry", q) | ("perlayer",) | ("shared",) | ("const",)
    ys_pos: list[int]          # region outputs read outside the loops: stacked per layer
    carry_in_ys: list[int]     # fw only: carry inputs also emitted per layer (bw reads them)
    mutations: list[tuple]     # _input_mutations of the first region
    body: fx.GraphModule
    nodes: set                 # every node of the L regions
    first_node: fx.Node        # where the scan goes in the replay
    hoisted: list[fx.Node]     # late inputs computed before the scan


def _plan(gm, regions, role, units, meta, buffer_keys, *, reverse, other_group=frozenset()):
    """Check the regions of ``role`` match across ``units`` and plan their loop."""
    seq = [(i, role) for i in (units if role == "fw" else reversed(units))]
    num_units = len(seq)
    forms = [_canon(regions[k], gm) for k in seq]
    form0, inputs0, outputs0 = forms[0]
    for (form, inputs, outputs), k in zip(forms[1:], seq[1:]):
        diff = _first_diff(form0, form)
        if diff:
            raise RuntimeError(f"{k} differs from {seq[0]}: {diff}")
        if len(inputs) != len(inputs0) or len(outputs) != len(outputs0):
            raise RuntimeError(f"{k}: region boundary differs from {seq[0]}")

    kinds = []
    for p in range(len(inputs0)):
        column = [forms[j][1][p] for j in range(num_units)]
        vals = [c.meta.get("val") for c in column]
        if not isinstance(vals[0], torch.Tensor):
            if any(isinstance(v, (torch.Tensor, list, tuple)) for v in vals):
                raise RuntimeError(f"{role} input {p} ({column[0].name}) is a multi-output "
                                   "node outside the region")
            if any(v != vals[0] for v in vals):
                raise RuntimeError(f"{role} non-tensor input {p} differs across layers: {vals[:4]}")
            kinds.append(("const",))
        elif all(_same_value(c, column[0], buffer_keys) for c in column):
            kinds.append(("shared",))
        else:
            # A carry: layer j reads layer j-1's output q.
            q = next((q for q in range(len(outputs0))
                      if all(column[j] is forms[j - 1][2][q] for j in range(1, num_units))), None)
            kinds.append(("carry", q) if q is not None else ("perlayer",))

    mutations = _input_mutations(regions[seq[0]], inputs0)
    for (_, inputs, _), k in zip(forms[1:], seq[1:]):
        if [m[:2] for m in _input_mutations(regions[k], inputs)] != [m[:2] for m in mutations]:
            raise RuntimeError(f"{k}: in-place input updates differ from {seq[0]}")

    nodes = {n for k in seq for n in regions[k]}
    # fw: emit each carry input per layer too (layer i's input is what bw
    # layer i reads), so bw reads one stack instead of restacking every step.
    carry_in_ys = [p for p, k in enumerate(kinds) if k[0] == "carry"] if role == "fw" else []
    carry_outs = {k[1] for k in kinds if k[0] == "carry"}
    ys_pos = []
    for q in range(len(outputs0)):
        if q in carry_outs:
            # Rows 0..L-2 come from the carry-input stack and row L-1 is the
            # final carry: stack it only if something else reads a middle row.
            readers = [u for j in range(num_units - 1) for u in forms[j][2][q].users
                       if u not in nodes and u not in other_group]
        else:
            readers = [u for j in range(num_units) for u in forms[j][2][q].users if u not in nodes]
        if readers:
            ys_pos.append(q)

    # Every outside input must exist where the loop runs (at its first node).
    # One computed later from earlier values only (e.g. a value remat
    # recomputes once for all layers) is hoisted to before the loop.
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    first_node = min(nodes, key=order.__getitem__)
    hoisted, seen = [], set()

    def can_hoist(e):
        if e.op != "call_function" or order[e] < order[first_node] or e in seen:
            return True
        t = e.target
        if e in nodes or e in other_group or (isinstance(t, torch._ops.OpOverload) and (
                t._schema.is_mutable or torch.Tag.nondeterministic_seeded in t.tags)):
            return False
        seen.add(e)
        if all(can_hoist(a) for a in e.all_input_nodes):
            hoisted.append(e)
            return True
        return False

    late = [e for _, inputs, _ in forms for e in inputs
            if e.op == "call_function" and e not in nodes and e not in other_group
            and order[e] > order[first_node]]
    stuck = [e for e in dict.fromkeys(late) if not can_hoist(e)]
    if stuck:
        raise RuntimeError(f"{role}: {len(stuck)} loop inputs are computed after the loop "
                           f"starts, e.g. {[(e.name, _target_name(e.target)) for e in stuck[:3]]}")
    body = _build_body(gm, regions[seq[0]], inputs0, outputs0, mutations, meta,
                       reverse=reverse and role == "bw")
    return _Group(role, forms, kinds, ys_pos, carry_in_ys, mutations, body, nodes,
                  first_node, sorted(hoisted, key=order.__getitem__))


def _permutation_to_contiguous(v) -> list[int] | None:
    """Dim order ``p`` with ``v.permute(p)`` contiguous, for a permuted view."""
    if not isinstance(v, torch.Tensor) or v.is_contiguous() or v.dim() < 2:
        return None
    p = sorted(range(v.dim()), key=lambda d: (-v.stride(d), d))
    return p if v.permute(p).is_contiguous() else None


def _inverse(p: list[int]) -> list[int]:
    inv = [0] * len(p)
    for i, d in enumerate(p):
        inv[d] = i
    return inv


def _scan(combine, init: list, xs: list, extra: list, *, reverse: bool):
    """``scan(combine, init, xs)`` through the HOP, which make_fx traces once.

    ``torch._higher_order_ops.scan.scan`` first traces the body with dynamo,
    the larger part of the roll's time; the body is plain ATen already.
    """
    if reverse:
        xs = [x.flip(0) for x in xs]
    n, m = len(init), len(init) + len(xs)

    def body(*a):
        carry, ys = combine(list(a[:n]), list(a[n:m]), list(a[m:]))
        return (*carry, *ys)

    flat = scan_op(body, init, xs, tuple(extra))
    carry, ys = list(flat[:len(init)]), list(flat[len(init):])
    return carry, [y.flip(0) for y in ys] if reverse else ys


def _rolled_fn(gm, groups, meta, *, index_saved, cpu, stats):
    """The graph as a Python function that runs each group as one scan.

    ``fn`` walks the graph in order. At a group's first node it calls
    ``run_group``, which stacks the per-layer inputs, scans the body over
    them and puts each layer's outputs back into ``env`` as rows of the
    stacked outputs; the group's own nodes are skipped. ``make_fx(fn)`` then
    records the rolled graph.
    """
    first = {g.first_node: g for g in groups}
    skip = set().union(*(g.nodes for g in groups))
    nodes = list(gm.graph.nodes)
    stacked_from = {}  # node -> (stack, row, permutation): a row of a scan output
    stack_cache = {}   # tuple of per-layer nodes -> their stack

    def run_group(group: _Group, env: dict):
        kinds, forms = group.kinds, group.forms
        num_units = len(forms)
        backward = group.role == "bw"
        by_layer = forms[::-1] if backward else forms  # forms are in loop order
        carry_in = [p for p, k in enumerate(kinds) if k[0] == "carry"]
        shared = [p for p, k in enumerate(kinds) if k[0] == "shared"]
        per_layer = [p for p, k in enumerate(kinds) if k[0] == "perlayer"]
        mutated_shared = [(t, p) for t, (_, p, _) in enumerate(group.mutations) if kinds[p][0] == "shared"]
        mutated_per_layer = [(t, p) for t, (_, p, _) in enumerate(group.mutations)
                             if kinds[p][0] == "perlayer"]
        if len(mutated_shared) + len(mutated_per_layer) != len(group.mutations):
            raise RuntimeError("in-place update of a carry or constant input")
        init = [env[forms[0][1][p]] for p in carry_in + [p for _, p in mutated_shared]]

        # Each per-layer input reaches the body as a row of a stack: ("xs", i)
        # = a scan xs, sliced by scan; ("idx", stack) = a whole saved stack
        # read with index_select(stack, i), the form the scan offload needs.
        how, row_perm, xs = [], [], []
        for p in per_layer:
            column = [by_layer[k][1][p] for k in range(num_units)]
            rows = [stacked_from.get(n) for n in column]
            saved = all(r is not None and r[0] is rows[0][0] and r[1] == k for k, r in enumerate(rows))
            if saved:  # the rows of one fw output stack: read it as is
                stack, row_perm_p = rows[0][0], rows[0][2]
                stats["reused"] += 1
            else:
                if tuple(column) not in stack_cache:
                    stack_cache[tuple(column)] = torch.stack([env[n] for n in column])
                    stats["stacked"] += 1
                stack, row_perm_p = stack_cache[tuple(column)], None
            row_perm.append(row_perm_p)
            if index_saved and saved:
                how.append(("idx", stack))
            else:
                how.append(("xs", len(xs)))
                xs.append(stack)
        use_index = any(h[0] == "idx" for h in how)
        if use_index:
            # Row k is k in both directions (torch_tpu's reverse loop reads
            # row L-1-i at step i): always the layer being processed.
            xs.append(torch.arange(num_units, dtype=torch.int64, device=(init or xs)[0].device))
        shared_vals = [env[forms[0][1][p]] for p in shared]
        carry_out = [kinds[p][1] for p in carry_in]
        outputs0 = forms[0][2]
        num_out = len(outputs0)
        # scan refuses outputs that alias inputs or each other: clone views
        # and the stacked copy of a value that is also a carry.
        view_outs = {q for q, n in enumerate(outputs0) if getattr(n.target, "is_view", False)}
        cloned = view_outs | set(carry_out)
        # CPU only: stack a saved permuted view in its base layout and permute
        # back when read, so CPU kernels see the unrolled graph's strides
        # (their rounding depends on layout; XLA picks its own layouts).
        ys_perm = [_permutation_to_contiguous(outputs0[q].meta.get("val")) if cpu and not backward
                   else None for q in group.ys_pos]

        # Values the body reads whole (saved stacks read by row, shared
        # inputs) go in as scan's additional_inputs: a tensor the body only
        # closed over would be traced as a constant.
        idx_stacks = [h for way, h in how if way == "idx"]
        extra = idx_stacks + shared_vals

        def combine(carry, x, extra):
            args = [None] * len(kinds)
            idx_vals = iter(extra[:len(idx_stacks)])
            for p, c in zip(carry_in, carry):
                args[p] = c
            if use_index:
                row = x[-1].reshape(1)
            for p, (way, h), perm in zip(per_layer, how, row_perm):
                args[p] = x[h] if way == "xs" else torch.index_select(next(idx_vals), 0, row).squeeze(0)
                if perm is not None:
                    args[p] = args[p].permute(perm)
            for p, v in zip(shared, extra[len(idx_stacks):]):
                args[p] = v
            for (_, p), c in zip(mutated_shared, carry[len(carry_in):]):
                args[p] = c
            ctx = (annotate({SCAN_REVERSE_ANNOTATION: True}) if backward and not cpu
                   else contextlib.nullcontext())
            with ctx:
                # The Interpreter sets each body node's meta as current, so the
                # body make_fx traces keeps it (recompute tags, custom).
                outs = fx.Interpreter(group.body).run(
                    *[a for p, a in enumerate(args) if kinds[p][0] != "const"])
                new_carry = [outs[q].clone() if q in view_outs else outs[q] for q in carry_out]
                new_carry += [outs[num_out + t].to(args[p].dtype) for t, p in mutated_shared]
                ys = [outs[q].permute(perm).clone(memory_format=torch.contiguous_format) if perm is not None
                      else outs[q].clone() if q in cloned else outs[q]
                      for q, perm in zip(group.ys_pos, ys_perm)]
                ys += [args[p].clone() for p in group.carry_in_ys]
                ys += [outs[num_out + t].to(args[p].dtype) for t, p in mutated_per_layer]
            return new_carry, ys

        # The bw loop runs in reverse on torch_tpu (by annotation); on CPU
        # the stacks are flipped instead.
        stats["scan_is_backward"].append(backward)  # in creation order = graph order
        carry, ys = _scan(combine, init, xs, extra, reverse=backward and cpu)

        for t, (q, perm) in enumerate(zip(group.ys_pos, ys_perm)):
            inv = _inverse(perm) if perm is not None else None
            for k in range(num_units):
                n = by_layer[k][2][q]
                row = ys[t][k] if inv is None else ys[t][k].permute(inv)
                # A graph output (a grad) gets its own buffer: a row view would
                # hand the whole [L, ...] stack to the optimizer.
                env[n] = row.clone() if any(u.op == "output" for u in n.users) else row
                stacked_from[n] = (ys[t], k, inv)
        for q, c in zip(carry_out, carry):
            env[forms[-1][2][q]] = c
        for t, p in enumerate(group.carry_in_ys):
            stack = ys[len(group.ys_pos) + t]
            for k in range(num_units):
                env.setdefault(by_layer[k][1][p], stack[k])
                stacked_from[by_layer[k][1][p]] = (stack, k, None)
        # Write in-place updates back to the original inputs, after the loop.
        base = len(group.ys_pos) + len(group.carry_in_ys)
        for i, (_, p) in enumerate(mutated_per_layer):
            for k in range(num_units):
                env[by_layer[k][1][p]].copy_(ys[base + i][k])
        for (_, p), c in zip(mutated_shared, carry[len(carry_in):]):
            env[forms[0][1][p]].copy_(c)
        # A stack of inputs this loop just updated holds old values: a later
        # loop (bw) must stack them again.
        updated = {by_layer[k][1][p] for _, p in mutated_per_layer for k in range(num_units)}
        updated |= {forms[0][1][p] for _, p in mutated_shared}
        for key in [key for key in stack_cache if updated & set(key)]:
            del stack_cache[key]

    def fn(*flat):
        env = {}
        flat_inputs = iter(flat)
        for n in nodes:
            if n.op == "placeholder":
                env[n] = next(flat_inputs)
            elif n.op == "output":
                return fx.node.map_arg(n.args[0], env.__getitem__)
            elif n in first:
                for h in first[n].hoisted:
                    args, kwargs = fx.node.map_arg((h.args, h.kwargs), env.__getitem__)
                    with meta.annotate(h):
                        env[h] = h.target(*args, **kwargs)
                run_group(first[n], env)
            elif n in skip or n in env:
                continue
            elif n.op == "call_function":
                args, kwargs = fx.node.map_arg((n.args, n.kwargs), env.__getitem__)
                with meta.annotate(n):
                    env[n] = n.target(*args, **kwargs)
            elif n.op == "get_attr":
                env[n] = getattr(gm, n.target)
            else:
                raise RuntimeError(f"unexpected node op {n.op}")

    return fn


def _shared_buffer_keys(gm, state_fqns, layouts, shared_buffers) -> dict:
    """Graph inputs that are per-layer copies of a buffer named in
    ``shared_buffers`` (FQN suffix after ``layers.<i>.``) -> that suffix."""
    keys = {}
    if not shared_buffers or state_fqns is None:
        return keys
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    k = 0
    for i, fqn in enumerate(state_fqns):  # graph inputs start with the model state
        num_leaves = layouts[i].num_tensors if layouts and i in layouts else 1
        parts = fqn.split(".")
        suffix = ".".join(parts[2:])
        if num_leaves == 1 and parts[0] == "layers" and parts[1:2] and parts[1].isdigit() \
                and suffix in shared_buffers:
            keys[placeholders[k]] = suffix
        k += num_leaves
    return keys


def _peel_boundary(gm, regions, num_units) -> int:
    """Move untagged boundary nodes out of a unit that has them extra.

    Example (TP with sequence parallel): the gradient leaving layer 0 for the
    embedding is all-gathered on the TP group. The gradient rule puts that
    pair in layer 0, so layer 0 differs from the rest. A unit that differs
    from the most common region only by extra untagged nodes feeding nothing
    but outside nodes gives them to the top level, if it then matches.
    """
    if num_units < 3:
        return 0
    in_region = {n for ns in regions.values() for n in ns}
    moved = 0
    for role in ("fw", "bw"):
        forms = {k: _canon(regions[(k, role)], gm)[0] for k in range(num_units)}
        keys = {k: repr(f) for k, f in forms.items()}
        counts = defaultdict(int)
        for v in keys.values():
            counts[v] += 1
        mode, c = max(counts.items(), key=lambda kv: kv[1])
        if c < 2 or c == num_units or sorted(counts.values())[-2:-1] == [c]:
            continue
        common = [repr(x) for x in forms[next(k for k in range(num_units) if keys[k] == mode)]]
        for k in range(num_units):
            if keys[k] == mode:
                continue
            region, peel = regions[(k, role)], set()
            # Only nodes this unit has on top of the common region qualify.
            matcher = difflib.SequenceMatcher(a=common, b=[repr(x) for x in forms[k]], autojunk=False)
            extra = {region[j] for op, _, _, j1, j2 in matcher.get_opcodes() if op == "insert"
                     for j in range(j1, j2)}
            for n in reversed(region):
                if n in extra and n.users and not n.meta.get("custom") \
                        and all(u in peel or u not in in_region for u in n.users):
                    peel.add(n)
            rest = [n for n in region if n not in peel]
            if peel and repr(_canon(rest, gm)[0]) == mode:
                regions[(k, role)] = rest
                moved += len(peel)
                logger.info(f"[layer_roll] {role} unit {k}: {len(peel)} boundary node(s) moved "
                            f"out: {sorted(_target_name(n.target) for n in peel)}")
    return moved


def _longest_run(signatures: list) -> tuple[int, int]:
    """``(start, end)`` of the longest run of equal consecutive signatures."""
    best, start = (0, 1), 0
    for j in range(1, len(signatures) + 1):
        if j == len(signatures) or signatures[j] != signatures[start]:
            if j - start > best[1] - best[0]:
                best = (start, j)
            start = j
    return best


def roll(
    gm: fx.GraphModule,
    example_inputs: tuple,
    regions: dict[tuple[int, str], list[fx.Node]],
    *,
    period: int = 1,
    state_fqns: list[str] | None = None,
    layouts: dict | None = None,
    shared_buffers: tuple[str, ...] = (),
    index_saved: bool = False,
    cpu: bool = False,
) -> fx.GraphModule:
    """Rewrite the layer regions of ``gm`` as one forward and one backward scan.

    ``period``: layers per loop step. ``shared_buffers``: per-layer buffers
    with the same value in every layer, passed once instead of stacked.
    ``index_saved``: the bw body reads saved fw stacks with index_select (for
    the scan offload). ``cpu``: run on CPU (tests): flip the bw loop with
    scan's ``reverse=`` and keep saved values' strides. Raises if the layers
    cannot be rolled; the graph is then unchanged.
    """
    t0 = time.time()
    layers = sorted({k[0] for k in regions})
    num_layers = len(layers)
    if num_layers < 2 or layers != list(range(num_layers)) or any(
            (i, r) not in regions for i in layers for r in ("fw", "bw")):
        raise RuntimeError(f"expected fw and bw regions for layers 0..L-1, got {sorted(regions)[:8]}")
    if num_layers % period:
        raise RuntimeError(f"{num_layers} layers is not a multiple of the period {period}")
    position = {n: i for i, n in enumerate(gm.graph.nodes)}
    if period > 1:  # a unit = `period` consecutive layers
        regions = {
            (s, r): sorted((n for i in range(s * period, (s + 1) * period) for n in regions[(i, r)]),
                           key=position.__getitem__)
            for s in range(num_layers // period) for r in ("fw", "bw")
        }
    num_units = num_layers // period
    _peel_boundary(gm, regions, num_units)

    # Roll the longest run of identical units; the others stay unrolled.
    canon = {(k, r): _canon(regions[(k, r)], gm) for k in range(num_units) for r in ("fw", "bw")}
    signatures = [tuple((tuple(canon[(k, r)][0]), len(canon[(k, r)][1]), len(canon[(k, r)][2]))
                        for r in ("fw", "bw")) for k in range(num_units)]
    start, end = _longest_run(signatures)
    if end - start < 2:
        k = 1 if start == 0 else 0
        raise RuntimeError(f"no two consecutive units match; unit {k} vs {start}: "
                           f"{_first_diff(canon[(start, 'fw')][0], canon[(k, 'fw')][0]) or 'bw differs'}")
    if end - start < num_units:
        k = next(k for k in range(num_units) if not start <= k < end)
        logger.error(f"[layer_roll] PARTIAL: rolling units {start}..{end - 1} of {num_units}; unit {k} "
                     f"differs: {_first_diff(canon[(start, 'fw')][0], canon[(k, 'fw')][0]) or 'bw'}")
    units = list(range(start, end))

    meta = _SourceMeta()
    buffer_keys = _shared_buffer_keys(gm, state_fqns, layouts, shared_buffers)
    bw_nodes = frozenset(n for k in units for n in regions[(k, "bw")])
    groups = [
        _plan(gm, regions, "fw", units, meta, buffer_keys, reverse=not cpu, other_group=bw_nodes),
        _plan(gm, regions, "bw", units, meta, buffer_keys, reverse=not cpu),
    ]
    stats = {"reused": 0, "stacked": 0, "scan_is_backward": []}
    fn = _rolled_fn(gm, groups, meta, index_saved=index_saved, cpu=cpu, stats=stats)
    fake_mode = detect_fake_mode(example_inputs)
    with fake_mode, tracing(TracingContext(fake_mode)), preserve_node_meta(), \
            torch.autograd.set_multithreading_enabled(False):
        rolled = make_fx(fn, record_stack_traces=False)(*example_inputs)

    # make_fx lifts some Python ints into a scan's additional_inputs as unused
    # body inputs; torch_tpu's scan lowering takes tensors only.
    for n in rolled.graph.find_nodes(op="call_function", target=_SCAN):
        body = getattr(rolled, n.args[0].target)
        extra = list(n.args[3])
        placeholders = [p for p in body.graph.nodes if p.op == "placeholder"]
        keep = []
        for a, ph in zip(extra, placeholders[len(placeholders) - len(extra):]):
            if not isinstance(a, fx.Node) and not ph.users:
                body.graph.erase_node(ph)
            else:
                keep.append(a)
        if len(keep) != len(extra):
            body.recompile()
            n.args = (*n.args[:3], tuple(keep), *n.args[4:])
    rolled.recompile()
    meta.restore(rolled)
    scans = rolled.graph.find_nodes(op="call_function", target=_SCAN)
    assert len(scans) == len(stats["scan_is_backward"]), (len(scans), stats["scan_is_backward"])
    for n, backward in zip(scans, stats["scan_is_backward"]):
        if not backward:
            continue
        n.meta["autograd_backward"] = True  # the scan offload finds the bw loop by it
        body_nodes = getattr(rolled, n.args[0].target).graph.nodes
        if not cpu and not any((b.meta.get("custom") or {}).get(SCAN_REVERSE_ANNOTATION)
                               for b in body_nodes):
            raise RuntimeError(f"bw scan {n.name} lost the reverse annotation")
    rolled.meta.update(gm.meta)
    rolled.meta["layer_roll"] = {"rolled": len(units), "units": num_units}
    logger.info(
        f"[layer_roll] rolled {len(units)} of {num_units} units ({period} layer(s) each) in "
        f"{time.time() - t0:.1f}s: {len(gm.graph.nodes)} -> {len(rolled.graph.nodes)} nodes; "
        f"fw {len(groups[0].forms[0][0])} / bw {len(groups[1].forms[0][0])} nodes per unit; "
        f"{stats['stacked']} inputs stacked, {stats['reused']} saved stacks read; "
        f"{sum(k[0] == 'shared' for g in groups for k in g.kinds)} shared inputs"
    )
    return rolled


def apply_in_backward_bodies(gm, example_inputs, *, pass_fn, num_static_inputs) -> fx.GraphModule:
    """Run a per-layer pass (remat barriers) on the top graph, then in each bw
    loop body, where the body is one layer. In a body, carry inputs (incoming
    gradients) are backward values, and inputs that come only from model
    state (rows of parameter stacks) are static, as parameters are on top."""
    name = getattr(pass_fn, "func", pass_fn).__name__
    try:
        gm = pass_fn(gm, example_inputs, static_placeholders=None)
    except Exception as e:  # noqa: BLE001 - a scheduling pass; values do not change
        logger.error(f"[layer_roll] {name} failed on the top graph, left without it: "
                     f"{type(e).__name__}: {str(e)[:400]}")
    static_top = set(gm.graph.find_nodes(op="placeholder")[:num_static_inputs])
    memo = {}

    def from_model_state(x, depth=12):
        if not isinstance(x, fx.Node):
            return True
        if x in memo:
            return memo[x]
        if x.op in ("placeholder", "get_attr"):
            memo[x] = x.op == "get_attr" or x in static_top
        elif depth == 0:
            return False  # not cached: a shallower query may still reach model state
        else:
            memo[x] = x.op == "call_function" and x.target is not _SCAN and all(
                from_model_state(y, depth - 1) for y in x.all_input_nodes)
        return memo[x]

    for loop in gm.graph.find_nodes(op="call_function", target=_SCAN):
        if not loop.meta.get("autograd_backward"):
            continue
        body = getattr(gm, loop.args[0].target)
        num_carry = len(loop.args[1])
        static = set()
        operands = [*loop.args[1], *loop.args[2], *loop.args[3]]
        for j, (ph, operand) in enumerate(zip(body.graph.find_nodes(op="placeholder"), operands)):
            if j < num_carry:
                ph.meta["autograd_backward"] = True
            elif from_model_state(operand):
                static.add(ph)
        try:
            pass_fn(body, None, static_placeholders=static)
        except Exception as e:  # noqa: BLE001 - the loop already orders the layers
            logger.error(f"[layer_roll] {name} failed in "
                         f"{loop.args[0].target}, body left without it: {type(e).__name__}: {str(e)[:400]}")
    gm.recompile()
    return gm
