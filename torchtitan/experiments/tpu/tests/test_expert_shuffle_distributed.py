# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed parity tests for EP expert weight shuffling & dynamic LPT."""

import os
import socket

from absl.testing import absltest, parameterized
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
import torch.multiprocessing as mp

from torchtitan.experiments.tpu.components.expert_shuffle import (
    inverse_permutation,
    remap_group_sizes,
    shuffle_expert_weights,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    TpuRoutedExperts,
    collect_ep_expert_load_tensors,
    configure_ep_expert_permutation_load_collection,
    update_ep_expert_permutations,
)
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    LayerStack,
    LayerStackHolder,
    StackedLayers,
)
from torchtitan.experiments.tpu.testing.roe_reference import (
    ReferenceRoETokenDispatcher,
)
from torchtitan.models.common.moe import GroupedExperts


class _ToyUnshardedExperts(nn.Module):
  """Minimal local grouped experts with ``unshard_weights()`` for CPU EP tests."""

  def __init__(self, local_experts: int, dim: int, hidden: int):
    super().__init__()
    self.w1 = nn.Parameter(torch.randn(local_experts, dim, hidden))
    self.w2 = nn.Parameter(torch.randn(local_experts, hidden, dim))

  def unshard_weights(self) -> tuple[torch.Tensor, ...]:
    return (self.w1, self.w2)

  def forward(
      self,
      x_RD: torch.Tensor,
      num_tokens_per_expert_e: torch.Tensor,
      *,
      row_scale_R: torch.Tensor | None = None,
      pre_unsharded_weights: tuple[torch.Tensor, ...] | None = None,
  ) -> torch.Tensor:
    w1, w2 = (
        pre_unsharded_weights
        if pre_unsharded_weights is not None
        else self.unshard_weights()
    )
    pieces = []
    offset = 0
    for e in range(w1.shape[0]):
      n = int(num_tokens_per_expert_e[e].item())
      if n > 0:
        h = torch.nn.functional.silu(x_RD[offset : offset + n] @ w1[e])
        if row_scale_R is not None:
          h = h * row_scale_R[offset : offset + n].unsqueeze(-1).to(h.dtype)
        pieces.append(h @ w2[e])
        offset += n
    if offset < x_RD.shape[0]:
      pieces.append(x_RD.new_zeros((x_RD.shape[0] - offset, x_RD.shape[1])))
    return torch.cat(pieces, dim=0)


def _run_weight_shuffle_roundtrip(rank: int, world_size: int, port: int):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=world_size)
  try:
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    pg = ep_mesh.get_group()
    num_experts = world_size * 2
    local_e = 2

    torch.manual_seed(10)
    full_w = torch.randn(num_experts, 4, 6, dtype=torch.float32)
    perm = torch.randperm(num_experts, dtype=torch.int32)
    inv = inverse_permutation(perm)

    local_w = (
        full_w[rank * local_e : (rank + 1) * local_e]
        .clone()
        .requires_grad_(True)
    )
    (shuf_w,) = shuffle_expert_weights(
        (local_w,), perm, ep_mesh=ep_mesh, pg=pg, shard_index=rank
    )
    # Forward: physical position p = rank * local_e + s holds logical inv[p].
    want_shuf = full_w[inv[rank * local_e : (rank + 1) * local_e].to(torch.int64)]
    assert torch.equal(shuf_w, want_shuf)

    # Backward: physical grad g_p returns to logical expert inv[p].
    torch.manual_seed(20)
    full_grad = torch.randn(num_experts, 4, 6, dtype=torch.float32)
    local_grad = full_grad[rank * local_e : (rank + 1) * local_e]
    shuf_w.backward(local_grad)

    want_grad = full_grad[perm[rank * local_e : (rank + 1) * local_e].to(torch.int64)]
    assert torch.equal(local_w.grad, want_grad)
  finally:
    dist.destroy_process_group()


def _run_moe_layer_permutation_parity(
    rank: int, world_size: int, port: int, num_chunks: int
):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=world_size)
  try:
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    num_experts = world_size * 2
    local_e = 2
    top_k = 2
    num_tokens = 8
    dim, hidden = 8, 12

    torch.manual_seed(42)
    full_w1 = torch.randn(num_experts, dim, hidden)
    full_w2 = torch.randn(num_experts, hidden, dim)

    g = torch.Generator().manual_seed(100 + rank)
    x_base = torch.randn(num_tokens, dim, generator=g)
    scores_base = 0.1 + torch.rand(num_tokens, top_k, generator=g)
    ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=g)
    counts = torch.bincount(ids.reshape(-1), minlength=num_experts).to(torch.int32)
    grad_out = torch.randn(num_tokens, dim, generator=g)

    # Non-identity permutation moving every expert to a different shard/slot.
    perm = torch.tensor(
        [(e * 3 + 1) % num_experts for e in range(num_experts)],
        dtype=torch.int32,
    )

    def _run(mode: str, custom_perm: torch.Tensor | None):
      routed = TpuRoutedExperts.Config(
          inner_experts=GroupedExperts.Config(
              dim=dim, hidden_dim=hidden, num_experts=local_e
          ),
          token_dispatcher=ReferenceRoETokenDispatcher.Config(
              num_experts=num_experts,
              top_k=top_k,
              ep_transport="ring_of_experts",
          ),
          scale_before_down_proj=True,
          num_token_chunks=num_chunks,
          accumulate_chunk_weight_grads_fp32=False,
          expert_permutation=mode,
      ).build()
      experts = _ToyUnshardedExperts(local_e, dim, hidden)
      with torch.no_grad():
        experts.w1.copy_(full_w1[rank * local_e : (rank + 1) * local_e])
        experts.w2.copy_(full_w2[rank * local_e : (rank + 1) * local_e])
      routed.inner_experts = experts
      routed.token_dispatcher.ep_mesh = ep_mesh
      routed.register_buffer(
          "_ep_local_rank", torch.tensor([rank], dtype=torch.long), persistent=False
      )
      routed.token_dispatcher.bind_ep_rank_holder(routed)
      if custom_perm is not None:
        routed.register_buffer(
            "_expert_perm_E", custom_perm.clone(), persistent=False
        )
      configure_ep_expert_permutation_load_collection([routed], enabled=(mode != "none"))

      x = x_base.clone().requires_grad_(True)
      scores = scores_base.clone().requires_grad_(True)
      out = routed(x, scores, ids, counts)
      out.backward(grad_out)
      loads = (
          collect_ep_expert_load_tensors([routed])[0]
          if mode != "none"
          else None
      )
      return (
          out.detach(),
          x.grad.detach(),
          scores.grad.detach(),
          experts.w1.grad.detach(),
          experts.w2.grad.detach(),
          loads,
          routed,
      )

    ref = _run("none", None)
    got = _run("lpt", perm)
    for r, g_t in zip(ref[:5], got[:5], strict=True):
      torch.testing.assert_close(g_t, r, rtol=1e-5, atol=1e-5)

    # Recorded loads must be in logical expert order (matching `counts`).
    assert torch.equal(got[5][0], counts)

    # Simulate dynamic LPT update from skewed global loads and verify the
    # updated permutation balances shard loads AND preserves exact math.
    skewed = torch.tensor([[500, 400, 10, 20]], dtype=torch.int32)
    routed_lpt = got[6]
    update_ep_expert_permutations([routed_lpt], skewed, ep_size=world_size)
    new_perm = routed_lpt._expert_perm_E.clone()
    phys_loads = remap_group_sizes(skewed[0], new_perm).reshape(world_size, local_e).sum(1)
    assert int(phys_loads.max()) <= 510

    got2 = _run("lpt", new_perm)
    for r, g_t in zip(ref[:5], got2[:5], strict=True):
      torch.testing.assert_close(g_t, r, rtol=1e-5, atol=1e-5)
  finally:
    dist.destroy_process_group()


class _ScanBlock(nn.Module):
  """Minimal transformer-like block wrapping a ``TpuRoutedExperts`` for scan tests."""

  def __init__(self, routed: TpuRoutedExperts):
    super().__init__()
    self.routed = routed

  def forward(self, h, scores, ids, counts):
    return h + self.routed(h, scores, ids, counts)


def _run_stacked_scan_lpt_parity(rank: int, world_size: int, port: int):
  os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  dist.init_process_group("gloo", rank=rank, world_size=world_size)
  try:
    ep_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("ep",))
    num_layers = 2
    num_experts = world_size * 2
    local_e = 2
    top_k = 2
    num_tokens = 6
    dim, hidden = 8, 12

    torch.manual_seed(77)
    full_w1 = [torch.randn(num_experts, dim, hidden) for _ in range(num_layers)]
    full_w2 = [torch.randn(num_experts, hidden, dim) for _ in range(num_layers)]

    g = torch.Generator().manual_seed(200 + rank)
    x_base = torch.randn(num_tokens, dim, generator=g)
    scores_base = 0.1 + torch.rand(num_tokens, top_k, generator=g)
    ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=g)
    counts = torch.bincount(ids.reshape(-1), minlength=num_experts).to(torch.int32)
    grad_out = torch.randn(num_tokens, dim, generator=g)

    def _build_stacked(mode: str):
      layers = nn.ModuleDict()
      for i in range(num_layers):
        routed = TpuRoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=dim, hidden_dim=hidden, num_experts=local_e
            ),
            token_dispatcher=ReferenceRoETokenDispatcher.Config(
                num_experts=num_experts,
                top_k=top_k,
                ep_transport="ring_of_experts",
            ),
            scale_before_down_proj=True,
            expert_permutation=mode,
        ).build()
        experts = _ToyUnshardedExperts(local_e, dim, hidden)
        routed.inner_experts = experts
        routed.token_dispatcher.ep_mesh = ep_mesh
        routed.register_buffer(
            "_ep_local_rank",
            torch.tensor([rank], dtype=torch.long),
            persistent=False,
        )
        routed.token_dispatcher.bind_ep_rank_holder(routed)
        layers[str(i)] = _ScanBlock(routed)
      holder = LayerStackHolder()
      stack = LayerStack(layers, holder)
      stack.unregister_and_allocate()
      with stack.unrolled(), torch.no_grad():
        for i in range(num_layers):
          experts = layers[str(i)].routed.inner_experts
          experts.w1.copy_(full_w1[i][rank * local_e : (rank + 1) * local_e])
          experts.w2.copy_(full_w2[i][rank * local_e : (rank + 1) * local_e])
      wrapped = StackedLayers(layers, [stack], use_scan=False)
      return wrapped, holder, stack

    ref_mod, ref_holder, _ = _build_stacked("none")
    lpt_mod, lpt_holder, lpt_stack = _build_stacked("lpt")
    assert configure_ep_expert_permutation_load_collection([lpt_mod], enabled=True)

    # Give each layer a DIFFERENT non-identity permutation in the stacked buffer.
    per_layer_perms = torch.tensor(
        [[3, 1, 0, 2], [2, 3, 1, 0]], dtype=torch.int32
    )
    lpt_holder._buffers["_stacked_expert_perm_0"].copy_(per_layer_perms)

    x_ref = x_base.clone().requires_grad_(True)
    s_ref = scores_base.clone().requires_grad_(True)
    out_ref = ref_mod(x_ref, s_ref, ids, counts)
    out_ref.backward(grad_out)

    x_lpt = x_base.clone().requires_grad_(True)
    s_lpt = scores_base.clone().requires_grad_(True)
    out_lpt = lpt_mod(x_lpt, s_lpt, ids, counts)
    out_lpt.backward(grad_out)

    torch.testing.assert_close(out_lpt, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x_lpt.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(s_lpt.grad, s_ref.grad, rtol=1e-5, atol=1e-5)
    for name, p_ref in ref_holder.named_parameters():
      p_lpt = dict(lpt_holder.named_parameters())[name]
      torch.testing.assert_close(p_lpt.grad, p_ref.grad, rtol=1e-5, atol=1e-5)

    # Collect per-layer loads from the stack and update per-layer permutations.
    (loads_LE,) = collect_ep_expert_load_tensors([lpt_mod])
    assert loads_LE.shape == (num_layers, num_experts)
    assert torch.equal(loads_LE[0], counts)
    assert torch.equal(loads_LE[1], counts)

    skewed = torch.tensor(
        [[900, 800, 10, 20], [10, 20, 900, 800]], dtype=torch.int32
    )
    update_ep_expert_permutations([lpt_mod], skewed, ep_size=world_size)
    updated = lpt_holder._buffers["_stacked_expert_perm_0"]
    # Layer 0 and layer 1 have opposite hot experts, so their permutations differ.
    assert not torch.equal(updated[0], updated[1])
  finally:
    dist.destroy_process_group()


class ExpertShuffleDistributedTest(parameterized.TestCase):

  def _free_port(self) -> int:
    with socket.socket() as s:
      s.bind(("127.0.0.1", 0))
      return s.getsockname()[1]

  @parameterized.parameters(2, 4)
  def test_weight_shuffle_roundtrip_and_vjp(self, world_size: int):
    mp.spawn(
        _run_weight_shuffle_roundtrip,
        args=(world_size, self._free_port()),
        nprocs=world_size,
    )

  @parameterized.parameters(1, 2)
  def test_moe_layer_permutation_parity_and_lpt_update(self, num_chunks: int):
    mp.spawn(
        _run_moe_layer_permutation_parity,
        args=(2, self._free_port(), num_chunks),
        nprocs=2,
    )

  def test_stacked_layers_per_layer_permutation_parity_and_lpt_update(self):
    mp.spawn(
        _run_stacked_scan_lpt_parity,
        args=(2, self._free_port()),
        nprocs=2,
    )


if __name__ == "__main__":
  absltest.main()
