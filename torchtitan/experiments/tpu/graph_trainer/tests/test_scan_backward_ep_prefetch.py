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

"""Unit tests for 1-step backward MoE EP dispatch token all-gather prefetch."""

import contextlib
from unittest import mock

from absl.testing import absltest
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F

from torchtitan.experiments.graph_trainer.make_fx_tracer import (
    minimal_fx_tracer,
    run_traced,
)
from torchtitan.experiments.tpu.components import scan_backward_patch
from torchtitan.experiments.tpu.components.remat_regions import (
    ATTENTION_WO,
    LAYER_OUTPUT,
    annotate_region,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_ep_prefetch import (
    apply_scan_backward_ep_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.passes.scan_backward_weight_prefetch import (
    apply_scan_backward_weight_prefetch,
)
from torchtitan.experiments.tpu.graph_trainer.remat_schedule import (
    _optimization_barrier,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    ScanFSDPSpec,
    gather_slice,
)
from torchtitan.experiments.tpu.graph_trainer.scan_remat_policy import (
    scan_with_remat_policy,
)
from torchtitan.experiments.tpu.graph_trainer.tpu_host_offload import (
    offload_scan_activations,
)

_AG = torch.ops._c10d_functional.all_gather_into_tensor.default
_RELOAD = torch.ops.ao.reload.default
_SCAN = torch.ops.higher_order.scan
_SUB = torch.ops.aten.sub.Tensor
_LAYERS = 4
_TOKENS = 8
_DIM = 16


def _ancestors(node):
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(n.all_input_nodes)
    return seen


def _trace_cross_layer_ep_step(*, with_offload: bool = True, reverse: bool = False):
    """Models cross-layer 2-MB MoE scan with offloaded h_a/h_b and saved wo."""
    pg = dist.group.WORLD
    spec = ScanFSDPSpec(
        group_name=pg.group_name,
        group=pg,
        param_dtype=None,
        reduce_dtype=None,
        sharded=True,
    )

    def step(h_a, h_b, w_wo, w_norm, w_moe, scores_small):
        partial0 = h_b.new_zeros((_TOKENS, _DIM), requires_grad=True)

        def body(carry, row_inputs):
            ha, prev_p, prev_base = carry
            wwo_s, wn, wm_s, sc = row_inputs
            wwo = gather_slice(wwo_s, spec)
            wm = gather_slice(wm_s, spec)

            with annotate_region(LAYER_OUTPUT):
                hb = prev_base + prev_p
            with annotate_region(ATTENTION_WO):
                wo_a = torch.tanh(ha @ wwo)
            base_a = ha + wo_a
            normed_a = F.rms_norm(base_a, (_DIM,), wn, 1e-6)
            fenced_a = _optimization_barrier(normed_a)[0]
            x_all_a = funcol.all_gather_tensor(fenced_a.view(_TOKENS, 2, 8), 0, pg)
            # Small scores gather (< min_bytes) must stay in the body.
            sc_all = funcol.all_gather_tensor(sc, 0, pg)

            with annotate_region(ATTENTION_WO):
                wo_b = torch.tanh(hb @ wwo)
            base_b = hb + wo_b
            normed_b = F.rms_norm(base_b, (_DIM,), wn, 1e-6)
            fenced_b = _optimization_barrier(normed_b)[0]
            x_all_b = funcol.all_gather_tensor(fenced_b.view(_TOKENS, 2, 8), 0, pg)

            pa = torch.tanh(x_all_a.reshape(_TOKENS, _DIM) @ wm) * sc_all.mean()
            comb_a = funcol.reduce_scatter_tensor(pa, "sum", 0, pg)
            ha_next = base_a + comb_a

            pb = torch.tanh(x_all_b.reshape(_TOKENS, _DIM) @ wm)
            return (ha_next, pb, base_b), ha_next.new_zeros(())

        (ha_f, pb_f, bb_f), _ = scan_with_remat_policy(
            body,
            (h_a, partial0, h_b),
            (w_wo, w_norm, w_moe, scores_small),
            frozenset({LAYER_OUTPUT, ATTENTION_WO}),
        )
        loss = (ha_f + pb_f + bb_f).square().sum()
        return torch.autograd.grad(
            loss, (h_a, h_b, w_wo, w_norm, w_moe, scores_small)
        )

    torch._dynamo.reset()
    torch.manual_seed(0)
    h_a = torch.randn(_TOKENS, _DIM, dtype=torch.bfloat16, requires_grad=True)
    h_b = torch.randn(_TOKENS, _DIM, dtype=torch.bfloat16, requires_grad=True)
    w_wo = torch.randn(_LAYERS, _DIM, _DIM, dtype=torch.bfloat16, requires_grad=True)
    w_norm = torch.randn(_LAYERS, _DIM, dtype=torch.bfloat16, requires_grad=True)
    w_moe = torch.randn(_LAYERS, _DIM, _DIM, dtype=torch.bfloat16, requires_grad=True)
    scores_small = torch.randn(_LAYERS, _TOKENS, 2, dtype=torch.float32, requires_grad=True)

    with (
        mock.patch.object(scan_backward_patch, "_REVERSE_SCAN_DEVICE_TYPE", "cpu")
        if reverse
        else contextlib.nullcontext()
    ):
        traced = minimal_fx_tracer(step)(
            h_a, h_b, w_wo, w_norm, w_moe, scores_small
        )
    if with_offload:
        offload_scan_activations(traced.gm, ("layer_input", LAYER_OUTPUT))
    (bwd,) = [
        n
        for n in traced.gm.graph.find_nodes(op="call_function", target=_SCAN)
        if n.meta.get("autograd_backward")
    ]
    return traced, (h_a, h_b, w_wo, w_norm, w_moe, scores_small), bwd


def _strip_ao_for_cpu_eager(gm: torch.fx.GraphModule) -> None:
    """Replaces ao::offload / ao::reload / ao::wait_tensor with identity for CPU eager."""
    ao_ops = {
        torch.ops.ao.offload.default,
        torch.ops.ao.reload.default,
        torch.ops.ao.wait_tensor.default,
    }
    for sub in [gm, *gm.children()]:
        if not isinstance(sub, torch.fx.GraphModule):
            continue
        changed = False
        for node in list(sub.graph.nodes):
            if node.op == "call_function" and node.target in ao_ops:
                node.replace_all_uses_with(node.args[0])
                sub.graph.erase_node(node)
                changed = True
        if changed:
            sub.graph.lint()
            sub.recompile()


class ScanBackwardEpPrefetchTest(absltest.TestCase):

    def setUp(self):
        super().setUp()
        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())
        dist.init_process_group(
            "gloo", init_method="tcp://localhost:12491", rank=0, world_size=1
        )

    def tearDown(self):
        dist.destroy_process_group()
        super().tearDown()

    def test_ep_gathers_and_host_reloads_carried_with_fences_and_exact_grads(self):
        ref_traced, inputs, _ = _trace_cross_layer_ep_step(with_offload=False)
        expected = run_traced(ref_traced)(*inputs)

        traced, _, bwd = _trace_cross_layer_ep_step(with_offload=True)
        apply_scan_backward_weight_prefetch(traced.gm, include_copy_views=True)
        body_gm = getattr(traced.gm, bwd.args[0].target)
        reloads_before = body_gm.graph.find_nodes(op="call_function", target=_RELOAD)
        self.assertLen(reloads_before, 2)
        n_init_after_wp = len(bwd.args[1])

        # x_all_a / x_all_b are bf16[8, 2, 8] = 256 bytes; scores_small is f32[8, 2] = 64 bytes.
        apply_scan_backward_ep_prefetch(
            traced.gm,
            min_bytes=128,
            max_gathers=2,
            fence_after_last_use=True,
        )

        # 2 EP gathers + 2 feeding host reloads carried; no duplicate host reloads!
        self.assertLen(bwd.args[1], n_init_after_wp + 4)
        reloads_after = body_gm.graph.find_nodes(op="call_function", target=_RELOAD)
        self.assertLen(reloads_after, 2)
        for rl in reloads_after:
            self.assertTrue(any(n.target is _SUB for n in _ancestors(rl)))
            self.assertTrue(
                any(n.target is _optimization_barrier for n in _ancestors(rl))
            )

        # Outer graph stays free of optimization barriers for mark_activation_checkpoints.
        from torch_tpu._internal.compile.fx_passes import mark_activation_checkpoints

        mark_activation_checkpoints.apply(traced.gm)
        self.assertEmpty(
            traced.gm.graph.find_nodes(
                op="call_function",
                target=torch.ops.tpu._optimization_barrier.default,
            )
        )

        # Strip CPU-unsupported ao::* stream ops and verify bit-exact gradient parity!
        _strip_ao_for_cpu_eager(traced.gm)
        actual = run_traced(traced)(*inputs)
        for a, e in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, e, rtol=0, atol=0)


if __name__ == "__main__":
    absltest.main()
