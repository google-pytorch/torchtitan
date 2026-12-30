"""What the scan offload does to a forward/backward scan pair.

`_pair()` builds the graph the joint-graph tracer produces for scanned layers:

    fwd body: (carry, x) -> (out, clone(carry), attn)
    layer_stack = getitem(fwd_scan, 1)   # [6, 2, 512, 256]
    attn_stack  = getitem(fwd_scan, 2)   # [6, 2, 1024, 256], larger
    bwd_scan(init=[grad], xs=[counter], additional_inputs=[layer_stack, attn_stack])

`RealScanTest` traces a real `scan` instead, to check the pass finds the
saved carry, and a named save region, after the split. The real llama3 case
is in test_tpu_host_offload_distributed.py.
"""

import operator
from unittest import mock

from absl.testing import absltest, parameterized
import torch

from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer
from torchtitan.experiments.tpu.components import scan_backward_patch
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_host_offload import (
    offload_scan_activations,
)
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    ATTENTION_INNER_ATTENTION,
    LAYER_OUTPUT,
    REMAT_REGION,
)

_SCAN = torch.ops.higher_order.scan
_OFFLOAD = torch.ops.ao.offload.default
_RELOAD = torch.ops.ao.reload.default
_AO = (_OFFLOAD, _RELOAD, torch.ops.ao.wait_tensor.default)

_STACK = (6, 2, 512, 256)  # 6 layers, one [2, 512, 256] layer input each
_ATTN = (6, 2, 1024, 256)  # a larger saved value that must stay on device


def _ao_targets(graph):
    return [n.target for n in graph.nodes if n.target in _AO]


def _body_of(gm, scan_node):
    return getattr(gm, scan_node.args[0].target)


def _ao_nodes(gm, scan_node, target):
    return [n for n in _body_of(gm, scan_node).graph.nodes if n.target is target]


def _op(graph, target, src, shape, *, name=None, region=None, bwd=False):
    node = graph.call_function(target, args=(src, src))
    if name:
        node.name = name
    node.meta["val"] = torch.empty(shape)
    node.meta["autograd_backward"] = bwd
    if region:
        node.meta["custom"] = {REMAT_REGION: region}
    return node


def _mm(graph, src, shape, **kwargs):
    return _op(graph, torch.ops.aten.mm.default, src, shape, **kwargs)


def _fwd_body(saves_carry):
    g = torch.fx.Graph()
    for name in ("carry", "x"):
        g.placeholder(name).meta["val"] = torch.empty(4, 4)
    carry, x = g.nodes
    saved = g.call_function(
        torch.ops.aten.clone.default, args=(carry if saves_carry else x,)
    )
    saved.name = "saved_carry"
    saved.meta["val"] = torch.empty(_STACK[1:])
    attn = _mm(g, carry, _ATTN[1:], name="attn_out", region=ATTENTION_INNER_ATTENTION)
    g.output((_mm(g, carry, (4, 4)), saved, attn))
    return g


def _bwd_body(reads):
    """``(grad, i, stack, attn) -> (grad_out,)``."""
    g = torch.fx.Graph()
    g.placeholder("grad").meta["val"] = torch.empty(4, 4)
    i = g.placeholder("i")
    i.meta["val"] = torch.empty(())
    stack = g.placeholder("stack")
    stack.meta["val"] = torch.empty(_STACK)
    attn = g.placeholder("attn")
    attn.meta["val"] = torch.empty(_ATTN)
    rows = []
    for src, shape in ((stack, _STACK), (attn, _ATTN)):
        if reads == "row" or src is attn:
            row = g.call_function(
                torch.ops.aten.index_select.default, args=(src, 0, i)
            )
            row.meta["val"] = torch.empty(shape[1:])
        else:
            row = _mm(g, src, shape)
        rows.append(row)
    g.output((_mm(g, rows[0], (4, 4)),))
    return g


def _offload(gm, names):
    """Runs the pass with ``names``, or with its default when ``names`` is None."""
    return offload_scan_activations(gm, *(() if names is None else (names,)))


class ScanOffloadTest(parameterized.TestCase):

    def setUp(self):
        super().setUp()
        self.root = torch.nn.Module()
        self.graph = torch.fx.Graph()
        self.x = self.graph.placeholder("x")
        self.x.meta["val"] = torch.empty(8, 8)

    def _gm(self):
        return torch.fx.GraphModule(self.root, self.graph)

    def _attach(self, body):
        """Register a loop body the way ``trace_scan`` does, as a submodule."""
        name = f"scan_combine_graph_{len(list(self.root.children())) + 1}"
        self.root.add_module(name, torch.fx.GraphModule(torch.nn.Module(), body))
        return self.graph.get_attr(name)

    def _pair(self, reads="row", saves_carry=True):
        """Returns the forward scan, ``[layer_stack, attn_stack]``, the backward scan."""
        g = self.graph
        carry = _mm(g, self.x, (4, 4), name="carry_init")
        xs = _mm(g, self.x, (6, 4, 4), name="xs_in")
        fwd = g.call_function(
            _SCAN, args=(self._attach(_fwd_body(saves_carry)), [carry], [xs], ())
        )
        fwd.meta["autograd_backward"] = False
        stacks = []
        for index, (name, shape) in enumerate(
            (("layer_stack", _STACK), ("attn_stack", _ATTN)), start=1
        ):
            node = g.call_function(operator.getitem, args=(fwd, index))
            node.name = name
            node.meta["val"] = torch.empty(shape)
            node.meta["autograd_backward"] = False
            stacks.append(node)
        counter = _mm(g, self.x, (6,), name="arange")
        grad = _mm(g, self.x, (4, 4), name="grad_init")
        bwd = g.call_function(
            _SCAN,
            args=(self._attach(_bwd_body(reads)), [grad], [counter], tuple(stacks)),
        )
        bwd.meta["autograd_backward"] = True
        return fwd, stacks, bwd

    @parameterized.named_parameters(
        # The default: only the saved carry; the larger attention save stays.
        ("default", None, ["saved_carry"], ["stack"]),
        ("layer_input_and_a_region", ("layer_input", ATTENTION_INNER_ATTENTION),
         ["saved_carry", "attn_out"], ["attn", "stack"]),
        ("a_region_alone", (ATTENTION_INNER_ATTENTION,), ["attn_out"], ["attn"]),
    )
    def test_named_saves_go_to_host(self, names, offloaded, reloaded):
        fwd, _, bwd = self._pair()
        self.graph.output(bwd)

        gm = self._gm()
        _offload(gm, names)

        self.assertEqual(_ao_targets(gm.graph), [])
        self.assertEqual(
            [n.args[0].name for n in _ao_nodes(gm, fwd, _OFFLOAD)], offloaded
        )
        # Each reload is on the indexed row, not on the whole stack.
        reloads = _ao_nodes(gm, bwd, _RELOAD)
        for reload in reloads:
            self.assertIs(reload.args[0].target, torch.ops.aten.index_select.default)
        self.assertEqual(sorted(n.args[0].args[0].name for n in reloads), reloaded)

    def test_a_dead_reader_of_the_stack_does_not_block_the_offload(self):
        # Tracing a scan leaves unused element-0 slices of its operands.
        fwd, (stack, _), bwd = self._pair()
        dead = self.graph.call_function(
            torch.ops.aten.select_copy.int, args=(stack, 0, 0)
        )
        dead.meta["val"] = torch.empty(_STACK[1:])
        self.graph.output(bwd)

        gm = self._gm()
        offload_scan_activations(gm)
        self.assertLen(_ao_nodes(gm, fwd, _OFFLOAD), 1)
        self.assertLen(_ao_nodes(gm, bwd, _RELOAD), 1)

    @parameterized.named_parameters(
        # It would silently read host memory.
        ("a_live_second_reader", {}, lambda g, s: [_mm(g, s, _STACK)], None,
         "outside"),
        # The output node has no users, but it is not a dead reader.
        ("the_graph_output", {}, lambda g, s: [s], None, "outside the backward scan"),
        # Reloading the whole stack every iteration is worse than no offload.
        ("a_whole_stack_read", {"reads": "whole"}, lambda g, s: [], None, "whole"),
        ("no_saved_carry", {"saves_carry": False}, lambda g, s: [], None,
         "none saves"),
        ("a_region_no_scan_saves", {}, lambda g, s: [], ("feed_forward.w2",),
         "saves region"),
    )
    def test_raises_and_leaves_the_bodies_untouched(
        self, pair, outputs, names, error
    ):
        fwd, (stack, _), bwd = self._pair(**pair)
        self.graph.output((bwd, *outputs(self.graph, stack)))

        gm = self._gm()
        with self.assertRaisesRegex(RuntimeError, error):
            _offload(gm, names)
        self.assertEqual(_ao_targets(_body_of(gm, fwd).graph), [])
        self.assertEqual(_ao_targets(_body_of(gm, bwd).graph), [])

    def test_a_scan_that_saves_no_carry_raises_beside_one_that_does(self):
        # Two segment scans: the one that saves its carry must not hide the other.
        self._pair()
        second, _, bwd = self._pair(saves_carry=False)
        self.graph.output(bwd)

        with self.assertRaisesRegex(RuntimeError, rf"\['{second.name}'\] of 2"):
            offload_scan_activations(self._gm())

    def test_a_graph_with_no_scan_raises(self):
        big = _mm(self.graph, self.x, (4096, 2048), name="log_softmax")
        self.graph.output(_mm(self.graph, big, (4096, 2048), bwd=True))

        with self.assertRaisesRegex(RuntimeError, "use-scan-layers"):
            offload_scan_activations(self._gm())

    def test_min_bytes_skips_small_region_but_keeps_carry_offloaded(self):
        fwd, (_, attn_stack), bwd = self._pair()
        self.graph.output(bwd)
        # Larger than both _STACK and _ATTN: attn_out stays in HBM, while
        # SAVED_CARRY is never skipped by min_bytes.
        attn_bytes = attn_stack.meta["val"].numel() * attn_stack.meta["val"].element_size()

        gm = self._gm()
        offload_scan_activations(
            gm,
            ("layer_input", ATTENTION_INNER_ATTENTION),
            min_bytes=attn_bytes + 1,
        )
        self.assertEqual(
            [n.args[0].name for n in _ao_nodes(gm, fwd, _OFFLOAD)],
            ["saved_carry"],
        )
        self.assertEqual(
            [n.args[0].args[0].name for n in _ao_nodes(gm, bwd, _RELOAD)],
            ["stack"],
        )

    def test_skip_last_layer_output_keeps_final_layer_output_in_hbm(self):
        # Build a multi-layer scan body saving two layer_output tensors.
        fwd_g = torch.fx.Graph()
        carry = fwd_g.placeholder("carry")
        carry.meta["val"] = torch.empty(4, 4)
        fwd_g.placeholder("x").meta["val"] = torch.empty(4, 4)
        saved_carry = fwd_g.call_function(torch.ops.aten.clone.default, args=(carry,))
        saved_carry.name = "saved_carry"
        saved_carry.meta["val"] = torch.empty(_STACK[1:])
        out0 = _mm(fwd_g, carry, _STACK[1:], name="layer_out_0", region=LAYER_OUTPUT)
        out1 = _mm(fwd_g, carry, _STACK[1:], name="layer_out_1", region=LAYER_OUTPUT)
        fwd_g.output((_mm(fwd_g, carry, (4, 4)), saved_carry, out0, out1))

        bwd_g = torch.fx.Graph()
        bwd_g.placeholder("grad").meta["val"] = torch.empty(4, 4)
        i = bwd_g.placeholder("i")
        i.meta["val"] = torch.empty(())
        rows = []
        for pname in ("stack", "lo0", "lo1"):
            p = bwd_g.placeholder(pname)
            p.meta["val"] = torch.empty(_STACK)
            row = bwd_g.call_function(torch.ops.aten.index_select.default, args=(p, 0, i))
            row.meta["val"] = torch.empty(_STACK[1:])
            rows.append(row)
        bwd_g.output((_mm(bwd_g, rows[0], (4, 4)),))

        g = self.graph
        c_init = _mm(g, self.x, (4, 4), name="carry_init")
        xs = _mm(g, self.x, (6, 4, 4), name="xs_in")
        fwd = g.call_function(_SCAN, args=(self._attach(fwd_g), [c_init], [xs], ()))
        fwd.meta["autograd_backward"] = False
        stacks = []
        for idx, name in enumerate(("layer_stack", "lo0_stack", "lo1_stack"), start=1):
            node = g.call_function(operator.getitem, args=(fwd, idx))
            node.name = name
            node.meta["val"] = torch.empty(_STACK)
            node.meta["autograd_backward"] = False
            stacks.append(node)
        counter = _mm(g, self.x, (6,), name="arange")
        grad = _mm(g, self.x, (4, 4), name="grad_init")
        bwd = g.call_function(
            _SCAN,
            args=(self._attach(bwd_g), [grad], [counter], tuple(stacks)),
        )
        bwd.meta["autograd_backward"] = True
        g.output(bwd)

        gm = self._gm()
        offload_scan_activations(
            gm,
            ("layer_input", LAYER_OUTPUT),
            skip_last_layer_output=True,
        )
        self.assertEqual(
            [n.args[0].name for n in _ao_nodes(gm, fwd, _OFFLOAD)],
            ["saved_carry", "layer_out_0"],
        )
        self.assertEqual(
            sorted(n.args[0].args[0].name for n in _ao_nodes(gm, bwd, _RELOAD)),
            ["lo0", "stack"],
        )

    def _multi_carry_pair(self, num_layer_outputs: int = 1):
        """Returns a 3-carry scan pair saving carry[0] and ``layer_output``."""
        fwd_g = torch.fx.Graph()
        c0 = fwd_g.placeholder("c0")
        c1 = fwd_g.placeholder("c1")
        c2 = fwd_g.placeholder("c2")
        for p in (c0, c1, c2):
            p.meta["val"] = torch.empty(4, 4)
        fwd_g.placeholder("x").meta["val"] = torch.empty(4, 4)
        saved_carry = fwd_g.call_function(
            torch.ops.aten.clone.default, args=(c0,)
        )
        saved_carry.name = "saved_carry"
        saved_carry.meta["val"] = torch.empty(_STACK[1:])
        layer_outs = [
            _mm(
                fwd_g,
                c0,
                _STACK[1:],
                name=f"layer_out_{idx}",
                region=LAYER_OUTPUT,
            )
            for idx in range(num_layer_outputs)
        ]
        fwd_g.output(
            (
                _mm(fwd_g, c0, (4, 4)),
                _mm(fwd_g, c1, (4, 4)),
                _mm(fwd_g, c2, (4, 4)),
                saved_carry,
                *layer_outs,
            )
        )

        bwd_g = torch.fx.Graph()
        bwd_g.placeholder("grad").meta["val"] = torch.empty(4, 4)
        i = bwd_g.placeholder("i")
        i.meta["val"] = torch.empty(())
        rows = []
        for pname in (
            "stack",
            *(f"lo{idx}" for idx in range(num_layer_outputs)),
        ):
            p = bwd_g.placeholder(pname)
            p.meta["val"] = torch.empty(_STACK)
            row = bwd_g.call_function(
                torch.ops.aten.index_select.default, args=(p, 0, i)
            )
            row.meta["val"] = torch.empty(_STACK[1:])
            rows.append(row)
        bwd_g.output((_mm(bwd_g, rows[0], (4, 4)),))

        g = self.graph
        c_inits = [
            _mm(g, self.x, (4, 4), name=f"carry_init_{k}") for k in range(3)
        ]
        xs = _mm(g, self.x, (6, 4, 4), name="xs_in")
        fwd = g.call_function(
            _SCAN, args=(self._attach(fwd_g), c_inits, [xs], ())
        )
        fwd.meta["autograd_backward"] = False
        stacks = []
        for out_idx, name in (
            (3, "layer_stack"),
            *(
                (4 + idx, f"lo{idx}_stack")
                for idx in range(num_layer_outputs)
            ),
        ):
            node = g.call_function(operator.getitem, args=(fwd, out_idx))
            node.name = name
            node.meta["val"] = torch.empty(_STACK)
            node.meta["autograd_backward"] = False
            stacks.append(node)
        counter = _mm(g, self.x, (6,), name="arange")
        grad = _mm(g, self.x, (4, 4), name="grad_init")
        bwd = g.call_function(
            _SCAN,
            args=(self._attach(bwd_g), [grad], [counter], tuple(stacks)),
        )
        bwd.meta["autograd_backward"] = True
        g.output(bwd)
        return fwd, stacks, bwd

    def test_multi_carry_offloads_layer_output_when_configured(self):
        fwd, _, bwd = self._multi_carry_pair(num_layer_outputs=1)
        gm = self._gm()
        offload_scan_activations(gm, ("layer_input", LAYER_OUTPUT))
        self.assertEqual(
            [n.args[0].name for n in _ao_nodes(gm, fwd, _OFFLOAD)],
            ["saved_carry", "layer_out_0"],
        )
        self.assertEqual(
            sorted(n.args[0].args[0].name for n in _ao_nodes(gm, bwd, _RELOAD)),
            ["lo0", "stack"],
        )

    def test_multi_carry_requires_layer_output_in_offload_names(self):
        self._multi_carry_pair(num_layer_outputs=1)
        gm = self._gm()
        with self.assertRaisesRegex(RuntimeError, "compile.scan_offload"):
            offload_scan_activations(gm, ("layer_input",))

    def test_multi_carry_rejects_layer_output_skipped_by_min_bytes(self):
        _, stacks, _ = self._multi_carry_pair(num_layer_outputs=1)
        lo_val = stacks[1].meta["val"]
        lo_bytes = lo_val.numel() * lo_val.element_size()
        gm = self._gm()
        with self.assertRaisesRegex(RuntimeError, "scan_offload_min_bytes"):
            offload_scan_activations(
                gm,
                ("layer_input", LAYER_OUTPUT),
                min_bytes=lo_bytes + 1,
            )

    def test_multi_carry_rejects_skip_last_layer_output(self):
        self._multi_carry_pair(num_layer_outputs=2)
        gm = self._gm()
        with self.assertRaisesRegex(
            RuntimeError, "scan_offload_skip_last_layer_output"
        ):
            offload_scan_activations(
                gm,
                ("layer_input", LAYER_OUTPUT),
                skip_last_layer_output=True,
            )


_LAYERS, _TOKENS, _DIM = 3, 16, 8


def _plain_layer(h, w):
    return torch.tanh(h @ w)


def _attention_layer(h, w):
    q = h @ w
    with annotate_region(ATTENTION_INNER_ATTENTION):
        a = torch.sigmoid(torch.cat([q, q], -1))
    return torch.tanh(h + a[:, :_DIM] * a[:, _DIM:])


class RealScanTest(parameterized.TestCase):
    """The pass finds the saved carry, ``clone(carry)``, and a saved region,
    after ``scan``'s split."""

    def _trace(self, layer, save_regions, n_layers=_LAYERS):
        """Returns the traced step and its forward and backward scan nodes."""
        def step(h, w):
            out, _ = scan_with_remat_policy(
                lambda c, ww: (layer(c, ww), c.new_zeros(())), h, w, save_regions
            )
            return torch.autograd.grad(out.square().sum(), (h, w))

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        torch._dynamo.reset()
        h = torch.randn(_TOKENS, _DIM, requires_grad=True)
        w = torch.randn(n_layers, _DIM, _DIM, requires_grad=True)
        # Trace the reverse-by-index backward that TPU runs.
        with mock.patch.object(scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu"):
            gm = minimal_fx_tracer(step)(h, w).gm
        (fwd,), (bwd,) = (
            [
                n for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
                if bool(n.meta.get("autograd_backward")) is backward
            ]
            for backward in (False, True)
        )
        return gm, fwd, bwd

    @parameterized.named_parameters(
        ("plain_layer", _plain_layer, frozenset(), None),
        ("saved_attention", _attention_layer, {ATTENTION_INNER_ATTENTION}, None),
        ("saved_attention_by_name", _attention_layer, {ATTENTION_INNER_ATTENTION},
         (ATTENTION_INNER_ATTENTION,)),
    )
    def test_the_named_save_goes_to_host(self, layer, save_regions, names):
        gm, fwd, bwd = self._trace(layer, save_regions)
        body = _body_of(gm, fwd).graph
        carry = body.find_nodes(op="placeholder")[0]
        outputs = list(body.find_nodes(op="output")[0].args[0])
        saved_carry = [
            o for o in outputs
            if o.target is torch.ops.aten.clone.default and o.args[0] is carry
        ]
        tagged = [
            o for o in outputs
            if (o.meta.get("custom") or {}).get(REMAT_REGION)
            == ATTENTION_INNER_ATTENTION
        ]
        self.assertLen(saved_carry, 1)
        self.assertEqual(bool(tagged), bool(save_regions))

        _offload(gm, names)
        self.assertEqual(
            [n.args[0] for n in _ao_nodes(gm, fwd, _OFFLOAD)],
            saved_carry if names is None else tagged,
        )
        self.assertTrue(_ao_nodes(gm, bwd, _RELOAD))

    def test_a_one_layer_scan_offloads_its_carry(self):
        """A segment of one layer: its one row is the whole saved stack."""
        gm, fwd, bwd = self._trace(_plain_layer, frozenset(), n_layers=1)
        _offload(gm, None)
        self.assertLen(_ao_nodes(gm, fwd, _OFFLOAD), 1)
        self.assertLen(_ao_nodes(gm, bwd, _RELOAD), 1)

    def test_an_unsaved_region_raises(self):
        gm, _, _ = self._trace(_attention_layer, frozenset())
        with self.assertRaisesRegex(RuntimeError, "saves region"):
            offload_scan_activations(gm, (ATTENTION_INNER_ATTENTION,))

    def test_multi_carry_offload_and_extra_carry_guard(self):
        """3-carry cross-layer scan offloads carry[0] + layer_output and rejects saving carry[1/2]."""
        def run_multi(save_regions):
            def step(h, w):
                h_a0, h_b0 = h.chunk(2, dim=0)
                z = h_b0.new_zeros(h_b0.shape).requires_grad_(True)

                def body(carry, wi):
                    ha, prev_p, prev_b = carry
                    hb = prev_b + prev_p
                    with annotate_region(LAYER_OUTPUT):
                        hb = hb.clone()
                    ha_next = torch.tanh(ha @ wi)
                    pb_next = torch.sin(hb @ wi)
                    return (ha_next, pb_next, hb), ha_next.new_zeros(())

                (ha_l, pb_l, bb_l), _ = scan_with_remat_policy(
                    body,
                    (h_a0, z, h_b0),
                    w,
                    save_regions,
                    require_all=bool(save_regions),
                )
                out = torch.cat([ha_l, bb_l + pb_l], dim=0)
                return torch.autograd.grad(out.square().sum(), (h, w))

            self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
            torch._dynamo.reset()
            h = torch.randn(_TOKENS, _DIM, requires_grad=True)
            w = torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
            with mock.patch.object(
                scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu"
            ):
                return minimal_fx_tracer(step)(h, w).gm

        gm_ok = run_multi(frozenset({LAYER_OUTPUT}))
        offload_scan_activations(gm_ok, ("layer_input", LAYER_OUTPUT))
        fwd_ok = [
            n
            for n in gm_ok.graph.find_nodes(op="call_function", target=_SCAN)
            if not n.meta.get("autograd_backward")
        ][0]
        self.assertLen(_ao_nodes(gm_ok, fwd_ok, _OFFLOAD), 2)

        gm_bad = run_multi(frozenset())
        with self.assertRaisesRegex(RuntimeError, "saves extra carry placeholder"):
            offload_scan_activations(gm_bad, ("layer_input",))

    @parameterized.named_parameters(
        ("clone_of_view", "clone_of_view"),
        ("bare_placeholder", "bare_placeholder"),
        ("view_of_placeholder", "view_of_placeholder"),
        ("view_of_clone", "view_of_clone"),
    )
    def test_extra_carry_guard_unwraps_views_and_clones(self, pattern: str):
        """Guard catches extra carry placeholder 1 regardless of clone/view order."""
        g = torch.fx.Graph()
        x = g.placeholder("x")
        x.meta["val"] = torch.empty(4, 4)

        fwd_g = torch.fx.Graph()
        p0 = fwd_g.placeholder("c0")
        p1 = fwd_g.placeholder("c1")
        px = fwd_g.placeholder("xi")
        for p in (p0, p1, px):
            p.meta["val"] = torch.empty(4, 4)
        c0_clone = fwd_g.call_function(torch.ops.aten.clone.default, args=(p0,))
        c0_clone.meta["val"] = torch.empty(4, 4)

        if pattern == "bare_placeholder":
            saved_c1 = p1
        elif pattern == "view_of_placeholder":
            saved_c1 = fwd_g.call_function(
                torch.ops.aten.view.default, args=(p1, [16])
            )
            saved_c1.meta["val"] = torch.empty(16)
        elif pattern == "clone_of_view":
            v1 = fwd_g.call_function(
                torch.ops.aten.view.default, args=(p1, [16])
            )
            v1.meta["val"] = torch.empty(16)
            saved_c1 = fwd_g.call_function(
                torch.ops.aten.clone.default, args=(v1,)
            )
            saved_c1.meta["val"] = torch.empty(16)
        elif pattern == "view_of_clone":
            cl1 = fwd_g.call_function(torch.ops.aten.clone.default, args=(p1,))
            cl1.meta["val"] = torch.empty(4, 4)
            saved_c1 = fwd_g.call_function(
                torch.ops.aten.view.default, args=(cl1, [16])
            )
            saved_c1.meta["val"] = torch.empty(16)
        else:
            raise AssertionError(f"unexpected pattern {pattern}")

        fwd_g.output((_mm(fwd_g, p0, (4, 4)), _mm(fwd_g, p1, (4, 4)), c0_clone, saved_c1))

        root = torch.nn.Module()
        root.add_module("fwd_body", torch.fx.GraphModule(torch.nn.Module(), fwd_g))
        body_attr = g.get_attr("fwd_body")
        c0 = _mm(g, x, (4, 4))
        c1 = _mm(g, x, (4, 4))
        xs = _mm(g, x, (3, 4, 4))
        fwd = g.call_function(_SCAN, args=(body_attr, [c0, c1], [xs], ()))
        fwd.meta["autograd_backward"] = False
        g.output(fwd)
        gm = torch.fx.GraphModule(root, g)
        with self.assertRaisesRegex(RuntimeError, "saves extra carry placeholder 1"):
            offload_scan_activations(gm, ("layer_input",))

    def test_multi_carry_scan_without_saved_extra_carry_or_layer_output_passes(
        self,
    ):
        """Multi-carry scans like deferred grad reduce (carry 1 unread in fwd) pass."""

        class _UseWDropCarry(torch.autograd.Function):

            @staticmethod
            def forward(ctx, wi, pending):
                del ctx, pending
                return wi.clone()

            @staticmethod
            def backward(ctx, grad):
                del ctx
                return None, grad

        def step(h, w):
            pending0 = w.new_zeros((_DIM, _DIM), requires_grad=True)

            def body(carry, wi):
                hi, pending = carry
                w_eff = _UseWDropCarry.apply(wi, pending)
                hi_next = torch.tanh(hi @ w_eff)
                next_pending = w.new_zeros((_DIM, _DIM)) + 0.0 * wi
                return (hi_next, next_pending), hi_next.new_zeros(())

            (out, _), _ = scan_with_remat_policy(
                body, (h, pending0), w, frozenset()
            )
            return torch.autograd.grad(out.square().sum(), (h, w))

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        torch._dynamo.reset()
        h = torch.randn(_TOKENS, _DIM, requires_grad=True)
        w = torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
        with mock.patch.object(
            scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu"
        ):
            gm = minimal_fx_tracer(step)(h, w).gm
        offload_scan_activations(gm, ("layer_input",))
        fwd = [
            n
            for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
            if not n.meta.get("autograd_backward")
        ][0]
        self.assertLen(_ao_nodes(gm, fwd, _OFFLOAD), 1)

    def test_cross_layer_nested_deferred_carry_offloads_layer_input_and_output(
        self,
    ):
        """Nested ((h_a, partial_b, base_b), pending) carry offloads cleanly."""
        class _UseWDropCarry(torch.autograd.Function):

            @staticmethod
            def forward(ctx, wi, pending):
                del ctx, pending
                return wi.clone()

            @staticmethod
            def backward(ctx, grad):
                del ctx
                return None, grad

        def step(h_a, h_b, w):
            partial0 = h_b.new_zeros((_TOKENS, _DIM), requires_grad=True)
            pending0 = w.new_zeros((_DIM, _DIM), requires_grad=True)

            def body(carry, wi):
                (ha, prev_p, prev_base), pending = carry
                w_eff = _UseWDropCarry.apply(wi, pending)
                ha_next = torch.tanh(ha @ w_eff)
                with annotate_region(LAYER_OUTPUT):
                    hb_prev = prev_base + prev_p
                hb_next = torch.tanh(hb_prev @ w_eff)
                next_pending = w.new_zeros((_DIM, _DIM)) + 0.0 * wi
                return (
                    (ha_next, hb_next, hb_prev),
                    next_pending,
                ), ha_next.new_zeros(())

            ((ha_last, p_last, b_last), _), _ = scan_with_remat_policy(
                body,
                ((h_a, partial0, h_b), pending0),
                w,
                frozenset({LAYER_OUTPUT}),
            )
            out = ha_last + p_last + b_last
            return torch.autograd.grad(out.square().sum(), (h_a, h_b, w))

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        torch._dynamo.reset()
        h_a = torch.randn(_TOKENS, _DIM, requires_grad=True)
        h_b = torch.randn(_TOKENS, _DIM, requires_grad=True)
        w = torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
        with mock.patch.object(
            scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu"
        ):
            gm = minimal_fx_tracer(step)(h_a, h_b, w).gm
        offload_scan_activations(gm, ("layer_input", LAYER_OUTPUT))
        fwd = [
            n
            for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
            if not n.meta.get("autograd_backward")
        ][0]
        # Both carry 0 (layer_input) and LAYER_OUTPUT are offloaded to host.
        self.assertLen(_ao_nodes(gm, fwd, _OFFLOAD), 2)


if __name__ == "__main__":
    absltest.main()
