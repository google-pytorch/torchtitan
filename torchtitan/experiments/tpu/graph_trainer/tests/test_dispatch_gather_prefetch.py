# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What ``prefetch_saved_dispatch_gathers`` does to a traced scan pair.

The layer quantizes its input (saved, region ``moe.ep_dispatch_q`` with the
first-pipeline-chunk key), all-gathers it with a stand-in collective, and uses the gathered
rows. After the pass the backward body reads the gathered rows from a carry,
gathers the next step's row itself, and the step's gradients do not change.
"""

import operator
from unittest import mock

from absl.testing import absltest, parameterized
import torch
from torch.fx.traceback import annotate

from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer
from torchtitan.experiments.tpu.components import scan_backward_patch
from torchtitan.experiments.tpu.components.remat_regions import (
    annotate_region,
    FIRST_PIPELINE_CHUNK,
    MOE_EP_DISPATCH_Q,
)
from torchtitan.experiments.tpu.graph_trainer.dispatch_gather_prefetch import (
    prefetch_saved_dispatch_gathers,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import _optimization_barrier
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)

_SCAN = torch.ops.higher_order.scan
_LAYERS, _TOKENS, _DIM, _EP = 4, 8, 16, 2


@torch.library.custom_op("dispatch_prefetch_test::all_gather", mutates_args=())
def _all_gather(x: torch.Tensor) -> torch.Tensor:
    """Stand-in for the EP all-gather: _EP copies of the rows, each scaled."""
    return torch.cat([x * (k + 1) for k in range(_EP)])


@_all_gather.register_fake
def _(x):
    return x.new_empty((_EP * x.shape[0], *x.shape[1:]))


# Not differentiable, like the real token all-gather of detached FP8 rows.
_all_gather.register_autograd(lambda ctx, grad: grad[: grad.shape[0] // _EP] * 0)


def _layer(h, w, view_copy=False):
    with annotate({FIRST_PIPELINE_CHUNK: True}), annotate_region(MOE_EP_DISPATCH_Q):
        q = torch.round(h.detach() * 8) / 8  # the "quantize": not differentiable
    if view_copy:  # the real graph has a functional alias_copy between the row and the all-gather
        q = torch.ops.aten.alias_copy(q)
    x = _all_gather(q)
    return torch.tanh(h @ w + x[:_TOKENS] + 0.25 * x[_TOKENS:])


def _trace(view_copy=False):
    def step(h, w):
        out, _ = scan_with_remat_policy(
            lambda c, ww: (_layer(c, ww, view_copy), c.new_zeros(())), h, w,
            frozenset({MOE_EP_DISPATCH_Q}),
        )
        return torch.autograd.grad(out.square().sum(), (h, w))

    assert scan_backward_patch.apply_scan_reverse_backward_patch()
    torch._dynamo.reset()
    h = torch.randn(_TOKENS, _DIM, requires_grad=True)
    w = torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True) * 0.3
    # The CPU form of the reversed backward (a forward loop over a descending
    # index): eager CPU runs it in the right order. The TPU form (a reverse loop
    # over an ascending index) only runs right on TPU. Both read row i at step i
    # and row i - 1 at the next step, which is what the pass relies on.
    gm = minimal_fx_tracer(step)(h, w).gm
    return gm, h.detach(), w.detach()


def _gathers(gm, backward):
    out = []
    for scan in gm.graph.find_nodes(op="call_function", target=_SCAN):
        if bool(scan.meta.get("autograd_backward")) is backward:
            body = getattr(gm, scan.args[0].target)
            out += [n for n in body.graph.nodes if "all_gather" in str(n.target)]
    return out


class DispatchGatherPrefetchTest(parameterized.TestCase):

    @parameterized.parameters(False, True)
    def test_backward_reads_the_prefetched_rows_and_grads_match(self, view_copy):
        gm, h, w = _trace(view_copy)
        ref = [g.clone() for g in gm(h.clone().requires_grad_(), w.clone().requires_grad_())]
        # Sanity: the traced step is right before the pass (unrolled layers).
        hh, ww = h.clone().requires_grad_(), w.clone().requires_grad_()
        c = hh
        for k in range(_LAYERS):
            c = _layer(c, ww[k], view_copy)
        for a, b in zip(ref, torch.autograd.grad(c.square().sum(), (hh, ww))):
            torch.testing.assert_close(a, b)
        (bwd,) = [
            n for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
            if n.meta.get("autograd_backward")
        ]
        n_init = len(bwd.args[1])
        bwd_gathers_before = _gathers(gm, True)
        self.assertLen(bwd_gathers_before, 1)

        prefetch_saved_dispatch_gathers(gm)

        self.assertLen(bwd.args[1], n_init + 1)  # one more carry
        body = getattr(gm, bwd.args[0].target)
        (gather,) = _gathers(gm, True)
        outs = list(body.graph.find_nodes(op="output")[0].args[0])
        self.assertIs(outs[n_init], gather)  # the body's new gather is the new carry
        carry = body.graph.find_nodes(op="placeholder")[n_init]
        self.assertTrue(carry.users)  # the step reads the prefetched rows
        got = gm(h.clone().requires_grad_(), w.clone().requires_grad_())
        # Same rows, same ops; CPU matmuls on the carried copy round in the last
        # bit (max 7e-7 abs on grads of ~8), so default fp32 tolerances, not 0.
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b)

    def test_tie_holds_the_early_gather_behind_the_anchor(self):
        gm, h, w = _trace()
        ref = [g.clone() for g in gm(h.clone().requires_grad_(), w.clone().requires_grad_())]
        is_mm = lambda n: n.op == "call_function" and n.target is torch.ops.aten.mm.default
        prefetch_saved_dispatch_gathers(gm, tie=True, is_anchor=is_mm)
        (bwd,) = [
            n for n in gm.graph.find_nodes(op="call_function", target=_SCAN)
            if n.meta.get("autograd_backward")
        ]
        body = getattr(gm, bwd.args[0].target)
        (gather,) = _gathers(gm, True)
        node = gather
        # Walk the gather's input chain up to the barrier output.
        while node.target is not operator.getitem:
            node = node.all_input_nodes[0]
        barrier = node.args[0]
        self.assertIs(barrier.target, _optimization_barrier)
        self.assertIs(barrier.args[0], next(n for n in body.graph.nodes if is_mm(n)))
        self.assertIn(
            barrier.args[1].target,
            (torch.ops.aten.index_select.default, torch.ops.aten.select.int),
        )
        for a, b in zip(gm(h.clone().requires_grad_(), w.clone().requires_grad_()), ref):
            torch.testing.assert_close(a, b)

    def test_tie_raises_without_an_anchor(self):
        gm, _, _ = _trace()
        with self.assertRaisesRegex(RuntimeError, "no attention backward output"):
            prefetch_saved_dispatch_gathers(gm, tie=True, is_anchor=lambda n: False)

    def test_raises_without_the_save(self):
        def step(h, w):
            out, _ = scan_with_remat_policy(
                lambda c, ww: (torch.tanh(c @ ww), c.new_zeros(())), h, w, frozenset()
            )
            return torch.autograd.grad(out.square().sum(), (h, w))

        torch._dynamo.reset()
        h = torch.randn(_TOKENS, _DIM, requires_grad=True)
        w = torch.randn(_LAYERS, _DIM, _DIM, requires_grad=True)
        with mock.patch.object(scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu"):
            gm = minimal_fx_tracer(step)(h, w).gm
        with self.assertRaisesRegex(RuntimeError, "no forward scan saves"):
            prefetch_saved_dispatch_gathers(gm)


if __name__ == "__main__":
    absltest.main()
