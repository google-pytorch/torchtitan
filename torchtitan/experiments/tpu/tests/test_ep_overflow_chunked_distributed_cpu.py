# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``ep_overflow_mode="chunked"`` (no-drop capacity chunking).

Multi-process CPU (gloo) tests run ``ReferenceRoETokenDispatcher`` with a
capacity small enough to overflow (including several overflow windows) and
check that the chunked overflow tail reproduces the dropless EP=1 result in
forward and backward. A single-process test checks the TPU tail's pure-JAX
``lax.while_loop`` implementation against the PyTorch reference.
"""

from dataclasses import replace
import inspect
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
import torch.nn.functional as F

from torchtitan.experiments.tpu.components.ep_overflow import (
    EpOverflowRouting,
    overflow_tail_reference,
)
from torchtitan.experiments.tpu.components import token_dispatcher as td
from torchtitan.experiments.tpu.components.expert_parallel import (
    use_expert_parallel,
)
from torchtitan.experiments.tpu.components.token_dispatcher import (
    collect_ep_drop_stat_tensors,
    collect_ep_overflow_stat_tensors,
    configure_ep_drop_stats,
    TpuAllToAllTokenDispatcher,
    TpuRoutedExperts,
)
from torchtitan.experiments.tpu.distributed import (
    accelerator_device_type as device_type,
)
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.testing.roe_reference import (
    local_routing,
    ReferenceRoETokenDispatcher,
)
from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.config_utils import (
    make_moe_config,
    make_router_config,
)
from torchtitan.models.common.moe import GroupedExperts, RoutedExperts


class _SwiGLUExperts(torch.nn.Module):
  """Per-row SwiGLU experts; rows past ``sum(counts)`` are ignored."""

  def __init__(self, w1_EDF, w3_EDF, w2_EFD):
    super().__init__()
    self.w1_EDF = torch.nn.Parameter(w1_EDF)
    self.w3_EDF = torch.nn.Parameter(w3_EDF)
    self.w2_EFD = torch.nn.Parameter(w2_EFD)

  def overflow_tail_weights(self, pre_unsharded_weights=None):
    del pre_unsharded_weights
    return self.w1_EDF, self.w3_EDF, self.w2_EFD

  def forward(self, x_RD, num_tokens_per_expert_E, row_scale_R=None, **kwargs):
    del kwargs
    counts = num_tokens_per_expert_E.to(torch.long)
    valid_rows = int(counts.sum().item())
    expert_R = torch.repeat_interleave(
        torch.arange(len(counts), device=x_RD.device), counts
    )
    x_valid = x_RD[:valid_rows]
    gate = F.silu(torch.einsum("rd,rdf->rf", x_valid, self.w1_EDF[expert_R]))
    hidden = gate * torch.einsum("rd,rdf->rf", x_valid, self.w3_EDF[expert_R])
    if row_scale_R is not None:
      hidden = (hidden.float() * row_scale_R[:valid_rows].reshape(-1, 1)).to(
          hidden.dtype
      )
    out_valid = torch.einsum("rf,rfd->rd", hidden, self.w2_EFD[expert_R])
    # Touch every weight so all of them get (possibly zero) gradients.
    zero = (self.w1_EDF.sum() + self.w3_EDF.sum() + self.w2_EFD.sum()) * 0.0
    return F.pad(out_valid, (0, 0, 0, x_RD.shape[0] - valid_rows)) + zero


def _run_chunked_overflow(
    device,
    rank,
    world_size,
    routing,
    scale_before_w2,
    num_token_chunks,
    capacity_factor=0.5,
):
  # capacity_factor 0.5: cap = 8 rows (4 per chunk with 2 token chunks).
  # capacity_factor >= world_size: every chunk is uncapped (no overflow tail),
  # and the chunked layer must still record a zero overflow count.
  num_experts, top_k, tokens_per_rank, dim, hidden = 8, 2, 8, 8, 12
  total_tokens = tokens_per_rank * world_size
  local_e = num_experts // world_size
  torch.manual_seed(1234)
  w1_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
  w3_full = 0.2 * torch.randn(num_experts, dim, hidden, device=device)
  w2_full = 0.2 * torch.randn(num_experts, hidden, dim, device=device)
  global_x = torch.randn(total_tokens, dim, device=device)
  global_scores = 0.1 + torch.rand(total_tokens, top_k, device=device)
  if routing == "skewed":
    # Every route goes to rank 0's experts: ep_size * T * top_k rows there,
    # several overflow windows past the capacity.
    global_ids = torch.randint(0, local_e, (total_tokens, top_k), device=device)
  else:
    global_ids = torch.randint(
        0, num_experts, (total_tokens, top_k), device=device
    )

  s = rank * tokens_per_rank
  e = s + tokens_per_rank
  local_x = global_x[s:e].clone().requires_grad_()
  local_scores = global_scores[s:e].clone().requires_grad_()
  local_ids = global_ids[s:e]
  local_counts = torch.bincount(local_ids.reshape(-1), minlength=num_experts)

  routed = TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(
          dim=dim, hidden_dim=hidden, num_experts=local_e
      ),
      token_dispatcher=ReferenceRoETokenDispatcher.Config(
          num_experts=num_experts,
          top_k=top_k,
          ep_transport="ring_of_experts",
          ep_capacity_factor=capacity_factor,
          ep_overflow_mode="chunked",
      ),
      scale_before_down_proj=scale_before_w2,
      num_token_chunks=num_token_chunks,
  ).build()
  routed.inner_experts = _SwiGLUExperts(
      w1_full[rank * local_e : (rank + 1) * local_e].clone(),
      w3_full[rank * local_e : (rank + 1) * local_e].clone(),
      w2_full[rank * local_e : (rank + 1) * local_e].clone(),
  )
  ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
  routed.token_dispatcher.ep_mesh = ep_mesh
  routed.register_buffer(
      "_ep_local_rank",
      torch.tensor([rank], dtype=torch.long, device=device),
      persistent=False,
  )
  routed.token_dispatcher.bind_ep_rank_holder(routed)

  routed._ep_mesh = ep_mesh  # As TpuRoutedExperts.parallelize does.
  assert configure_ep_drop_stats([routed], enabled=True)
  if num_token_chunks == 1 and capacity_factor < world_size:
    # FSDP2-wrapped experts are rejected even without `unshard_weights`
    # (_SwiGLUExperts has none): FSDP2 would hand the tail sharded weights.
    assert not hasattr(routed.inner_experts, "unshard_weights")
    with mock.patch.object(td, "FSDPModule", _SwiGLUExperts):
      try:
        routed(local_x, local_scores, local_ids, local_counts)
      except NotImplementedError as err:
        assert "SimpleFSDP" in str(err), err
      else:
        raise AssertionError("chunked overflow with FSDP2 experts must raise")
  out = routed(local_x, local_scores, local_ids, local_counts)
  # Nothing was dropped although the capacity overflowed.
  assert int(routed.token_dispatcher.last_dropped_count.item()) == 0
  # The overflow stat: this rank's local routes past each chunk's cap.
  chunk_tokens = tokens_per_rank // num_token_chunks
  chunk_cap = routed.token_dispatcher._ep_buffer_capacity(
      chunk_tokens * top_k, world_size
  )
  want_overflow = 0
  for c in range(num_token_chunks):
    chunk_ids = global_ids.reshape(world_size, tokens_per_rank, top_k)[
        :, c * chunk_tokens : (c + 1) * chunk_tokens
    ]
    num_local = int(((chunk_ids // local_e) == rank).sum())
    want_overflow += max(num_local - chunk_cap, 0)
  (overflow_L,) = collect_ep_overflow_stat_tensors([routed])
  assert overflow_L.tolist() == [want_overflow], (overflow_L, want_overflow)
  (stats_L2,) = collect_ep_drop_stat_tensors([routed])
  assert int(stats_L2[0, 0]) == 0
  if routing == "skewed" and rank == 0 and capacity_factor < world_size:
    assert want_overflow > 0
  if capacity_factor >= world_size:
    assert want_overflow == 0
  torch.manual_seed(300 + rank)
  local_grad = torch.randn_like(out)
  out.backward(local_grad)

  ref_routed = TpuRoutedExperts.Config(
      inner_experts=GroupedExperts.Config(
          dim=dim, hidden_dim=hidden, num_experts=num_experts
      ),
      token_dispatcher=TpuAllToAllTokenDispatcher.Config(
          num_experts=num_experts, top_k=top_k
      ),
      scale_before_down_proj=scale_before_w2,
  ).build()
  ref_routed.inner_experts = _SwiGLUExperts(
      w1_full.clone(), w3_full.clone(), w2_full.clone()
  )
  ref_x = global_x.clone().requires_grad_()
  ref_scores = global_scores.clone().requires_grad_()
  ref_counts = torch.bincount(global_ids.reshape(-1), minlength=num_experts)
  ref_out = ref_routed(ref_x, ref_scores, global_ids, ref_counts)
  global_grad = torch.zeros_like(ref_out)
  global_grad[s:e] = local_grad
  dist.all_reduce(global_grad)
  ref_out.backward(global_grad)

  tol = dict(rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(out, ref_out[s:e], **tol)
  torch.testing.assert_close(local_x.grad, ref_x.grad[s:e], **tol)
  torch.testing.assert_close(local_scores.grad, ref_scores.grad[s:e], **tol)
  es, ee = rank * local_e, (rank + 1) * local_e
  for name in ("w1_EDF", "w3_EDF", "w2_EFD"):
    torch.testing.assert_close(
        getattr(routed.inner_experts, name).grad,
        getattr(ref_routed.inner_experts, name).grad[es:ee],
        **tol,
    )


class ChunkedOverflowParityTest(parameterized.TestCase):

  @parameterized.parameters(
      (2, "skewed", True, 1, 0.5),
      (2, "skewed", False, 1, 0.5),
      (2, "random", True, 2, 0.5),
      (4, "skewed", True, 2, 0.5),
      (4, "random", False, 1, 0.5),
      # Uncapped chunks under token chunking: overflow count 0, not None.
      (2, "skewed", False, 2, 2.0),
      (4, "random", True, 2, 4.0),
  )
  def test_chunked_overflow_matches_dropless_ep1(
      self, ep_size, routing, scale_before_w2, num_token_chunks, capacity_factor
  ):
    distributed.run_distributed(
        ep_size,
        device_type.AcceleratorDeviceType.CPU,
        _run_chunked_overflow,
        routing,
        scale_before_w2,
        num_token_chunks,
        capacity_factor,
    )


def _padding_moe(
    dim, hidden, num_experts, top_k, dispatcher_cfg, w, gate_w, num_chunks=1
):
  """MoE with ``_SwiGLUExperts`` holding ``w`` and router gate ``gate_w``."""
  moe_config = make_moe_config(
      num_experts=num_experts,
      router=make_router_config(
          dim=dim,
          num_experts=num_experts,
          gate_param_init={"weight": torch.nn.init.zeros_},
          top_k=top_k,
          score_func=Softmax.Config(),
      ),
      routed_experts=TpuRoutedExperts.Config(
          inner_experts=GroupedExperts.Config(
              dim=dim, hidden_dim=hidden, num_experts=w[0].shape[0]
          ),
          token_dispatcher=dispatcher_cfg,
          num_token_chunks=num_chunks,
      ),
      load_balance_coeff=None,
  )
  # The padding skip (sentinel expert id, zeroed rows) is opt-in.
  moe_config.skip_padding_tokens = True
  moe = moe_config.build()
  with torch.no_grad():
    moe.router.gate.weight.copy_(gate_w)
  moe.routed_experts.inner_experts = _SwiGLUExperts(*(t.clone() for t in w))
  return moe


def _run_padding_mask_roe(
    device, rank, world_size, padding, ep_overflow_mode, num_token_chunks
):
  num_experts, top_k, tokens_per_rank, dim, hidden = 8, 2, 8, 8, 12
  local_e = num_experts // world_size
  torch.manual_seed(4321)
  w_full = (
      0.2 * torch.randn(num_experts, dim, hidden, device=device),
      0.2 * torch.randn(num_experts, dim, hidden, device=device),
      0.2 * torch.randn(num_experts, hidden, dim, device=device),
  )
  gate_w = torch.randn(num_experts, dim, device=device)
  global_x = torch.randn(world_size, tokens_per_rank, dim, device=device)
  # Few real tokens: even if every real route lands on one rank (or, with 2
  # token chunks, in one chunk) they fit in cap = T * top_k rows per chunk,
  # while the padded routes alone would exceed it if they took window slots.
  num_real = {
      "partial": [1 + r % 2 for r in range(world_size)],
      "one_rank_all_padded": [0] + [2] * (world_size - 1),
      "all_padded": [0] * world_size,
  }[padding]
  global_pad = torch.ones(world_size, tokens_per_rank, dtype=torch.bool)
  for r, n in enumerate(num_real):
    # Real tokens at varying positions, not only a leading prefix.
    global_pad[r, torch.randperm(tokens_per_rank)[:n]] = False
  global_pad = global_pad.to(device)

  ep_w = tuple(t[rank * local_e : (rank + 1) * local_e] for t in w_full)
  moe = _padding_moe(
      dim,
      hidden,
      num_experts,
      top_k,
      ReferenceRoETokenDispatcher.Config(
          num_experts=num_experts,
          top_k=top_k,
          ep_transport="ring_of_experts",
          ep_capacity_factor=1.0,
          ep_overflow_mode=ep_overflow_mode,
      ),
      ep_w,
      gate_w,
      num_token_chunks,
  )
  routed = moe.routed_experts
  ep_mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("ep",))
  routed.token_dispatcher.ep_mesh = ep_mesh
  routed.register_buffer(
      "_ep_local_rank",
      torch.tensor([rank], dtype=torch.long, device=device),
      persistent=False,
  )
  routed.token_dispatcher.bind_ep_rank_holder(routed)
  routed._ep_mesh = ep_mesh  # As TpuRoutedExperts.parallelize does.
  assert configure_ep_drop_stats([routed], enabled=True)

  local_x = global_x[rank].clone().requires_grad_()
  local_pad = global_pad[rank]
  out = moe(local_x, padding_mask_T=local_pad)
  # Padded routes take no capacity: nothing dropped and no overflow tail.
  assert int(routed.token_dispatcher.last_dropped_count.item()) == 0
  (stats_L2,) = collect_ep_drop_stat_tensors([routed])
  assert int(stats_L2[0, 0]) == 0
  if ep_overflow_mode == "chunked":
    (overflow_L,) = collect_ep_overflow_stat_tensors([routed])
    assert overflow_L.tolist() == [0], overflow_L
  torch.manual_seed(500 + rank)
  local_grad = torch.randn_like(out)
  out.backward(local_grad)
  assert torch.isfinite(out).all()
  assert torch.isfinite(local_x.grad).all()
  assert torch.all(out[local_pad] == 0)
  assert torch.all(local_x.grad[local_pad] == 0)

  # Reference: EP=1 (local dispatch) on only the real tokens of every rank.
  ref = _padding_moe(
      dim,
      hidden,
      num_experts,
      top_k,
      TpuAllToAllTokenDispatcher.Config(num_experts=num_experts, top_k=top_k),
      w_full,
      gate_w,
  )
  keep = ~global_pad.reshape(-1)
  ref_x = global_x.reshape(-1, dim)[keep].clone().requires_grad_()
  global_grad = torch.zeros(world_size, tokens_per_rank, dim, device=device)
  global_grad[rank] = local_grad
  dist.all_reduce(global_grad)
  ref_out = ref(ref_x)
  ref_out.backward(global_grad.reshape(-1, dim)[keep])

  real_rows = keep.reshape(world_size, tokens_per_rank)[rank]
  ref_slice = slice(
      sum(num_real[:rank]), sum(num_real[:rank]) + num_real[rank]
  )
  tol = dict(rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(out[real_rows], ref_out[ref_slice], **tol)
  torch.testing.assert_close(
      local_x.grad[real_rows], ref_x.grad[ref_slice], **tol
  )
  es, ee = rank * local_e, (rank + 1) * local_e
  for name in ("w1_EDF", "w3_EDF", "w2_EFD"):
    torch.testing.assert_close(
        getattr(routed.inner_experts, name).grad,
        getattr(ref.routed_experts.inner_experts, name).grad[es:ee],
        **tol,
    )
  # Each rank's router gradient covers its own tokens; the sum is the global.
  gate_grad = moe.router.gate.weight.grad.clone()
  dist.all_reduce(gate_grad)
  torch.testing.assert_close(gate_grad, ref.router.gate.weight.grad, **tol)


class PaddingMaskRoEParityTest(parameterized.TestCase):
  """``padding_mask_T`` under Ring-of-Experts EP matches EP=1 on real tokens."""

  @parameterized.parameters(
      (2, "partial", "drop", 1),
      (2, "partial", "chunked", 2),
      (2, "one_rank_all_padded", "chunked", 1),
      (2, "all_padded", "drop", 1),
      (4, "partial", "chunked", 1),
      (4, "one_rank_all_padded", "drop", 1),
  )
  def test_padding_mask_roe_matches_unpadded_ep1(
      self, ep_size, padding, ep_overflow_mode, num_token_chunks
  ):
    distributed.run_distributed(
        ep_size,
        device_type.AcceleratorDeviceType.CPU,
        _run_padding_mask_roe,
        padding,
        ep_overflow_mode,
        num_token_chunks,
    )


def _random_overflow_case(seed, *, g=12, top_k=3, e=4, dim=8, hidden=6, cap=5):
  gen = torch.Generator().manual_seed(seed)
  m = g * top_k
  ids = torch.randint(0, 2 * e, (m,), generator=gen)
  slot_order, gs, count = local_routing(ids, torch.tensor([0]), e)
  x_all = torch.randn(g, dim, generator=gen)
  scores = torch.rand(m, generator=gen) + 0.1
  w1 = 0.3 * torch.randn(e, dim, hidden, generator=gen)
  w3 = 0.3 * torch.randn(e, dim, hidden, generator=gen)
  w2 = 0.3 * torch.randn(e, hidden, dim, generator=gen)
  partial = torch.randn(g, dim, generator=gen)
  return (
      partial,
      x_all,
      scores,
      (w1, w3, w2),
      slot_order,
      gs,
      count,
      cap,
      top_k,
  )


def _assert_close_rel(np, got, want, tol):
  """``|got - want| <= tol * |want|`` in the L2 norm (BF16-level checks)."""
  got = np.asarray(got, dtype=np.float32)
  want = np.asarray(want, dtype=np.float32)
  err = np.linalg.norm(got - want)
  scale = max(np.linalg.norm(want), 1e-6)
  assert err <= tol * scale, f"relative error {err / scale:.3g} > {tol}"


def _quantize_e4m3_cols(w):
  """``(e4m3 w, FP32 scale [1, N])`` with one scale per last-axis column."""
  fp8_max = torch.finfo(torch.float8_e4m3fn).max
  scale = (w.abs().amax(dim=(0, 1)) / fp8_max).clamp(min=1e-12)
  scale = scale.reshape(1, -1)
  return (w / scale.reshape(1, 1, -1)).to(torch.float8_e4m3fn), scale


def _dequantize_e4m3_cols(q, scale):
  """FP32 ``q * scale``, written apart from the code the tests check."""
  return q.float() * scale.reshape(1, 1, -1)


_SCHEMA_LIB = None


def _schema_checked_overflow_ops(jax, np, tc):
  """CPU torch ops with the overflow jax_op schemas that run the JAX code."""
  global _SCHEMA_LIB
  ns = "tt_moe_overflow_cputest"
  if _SCHEMA_LIB is None:
    lib = torch.library.Library(ns, "DEF")
    type_names = {jax.Array: "Tensor", int: "int", bool: "bool", str: "str"}
    for name, fn in (
        ("roe_overflow_fwd", tc._roe_overflow_fwd_jax),
        ("roe_overflow_bwd", tc._roe_overflow_bwd_jax),
    ):
      sig = inspect.signature(fn)
      args = ", ".join(
          f"{type_names[p.annotation]} {n}" for n, p in sig.parameters.items()
      )
      ret = sig.return_annotation
      rets = (
          "Tensor"
          if ret is jax.Array
          else "(" + ", ".join(["Tensor"] * len(ret.__args__)) + ")"
      )
      lib.define(f"{name}({args}) -> {rets}")

      def to_j(v):
        if not isinstance(v, torch.Tensor):
          return v
        if v.dtype == torch.bfloat16:  # NumPy has no BF16: go through FP32.
          return jax.numpy.asarray(v.detach().float().numpy()).astype(
              jax.numpy.bfloat16
          )
        return jax.numpy.asarray(v.detach().numpy())

      def to_t(o):
        if o.dtype == jax.numpy.bfloat16:
          return torch.from_numpy(np.array(o.astype(np.float32))).bfloat16()
        return torch.from_numpy(np.array(o))

      def impl(*a, _fn=fn):
        j = [to_j(v) for v in a]
        out = _fn(*j)
        return (
            to_t(out)
            if not isinstance(out, tuple)
            else tuple(to_t(o) for o in out)
        )

      lib.impl(name, impl, "CPU")
    _SCHEMA_LIB = lib
  ops = getattr(torch.ops, ns)
  return ops.roe_overflow_fwd, ops.roe_overflow_bwd


class _HighestJaxMatmulPrecision(parameterized.TestCase):
  """Runs JAX float32 matmuls at full precision in every test.

  On a TPU host JAX defaults to the TPU backend, where float32 dots
  (``ragged_dot``, ``einsum``) use ``Precision.DEFAULT``: a single bfloat16
  pass. The tail, chunk 0 and the references then differ by bfloat16
  rounding (~0.5% relative), far above the 1e-4 tolerances these parity
  checks need to catch a dropped or duplicated route. Pinning ``highest``
  keeps the tolerances tight on TPU and is a no-op on CPU.
  """

  def setUp(self):
    super().setUp()
    try:
      import jax
    except ImportError:  # pragma: no cover - env without JAX
      return
    self.enter_context(jax.default_matmul_precision("highest"))


class OverflowTailTest(_HighestJaxMatmulPrecision):

  def test_local_routing_orders_local_slots_first_by_expert(self):
    ids = torch.tensor([3, 0, 5, 1, 0, 2, 7, 1])
    slot_order, gs, count = local_routing(ids, torch.tensor([0]), 4)
    assert int(count) == 6
    assert gs.tolist() == [2, 2, 1, 1]
    assert slot_order[:6].tolist() == [1, 4, 3, 7, 5, 0]

  def test_reference_tail_adds_exactly_the_routes_past_cap(self):
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(0)
    )
    routing = EpOverflowRouting(
        x_all_G=x_all,
        scores_flat_M=scores,
        slot_order_M=slot_order,
        group_sizes_e=gs,
        count_total=count,
        cap=cap,
        top_k=top_k,
    )
    out = overflow_tail_reference(partial, routing, w)
    # Brute force: every local route past `cap` in sorted order.
    expected = partial.clone()
    ends = gs.cumsum(0)
    for s in range(cap, int(count)):
      slot = int(slot_order[s])
      j = int(torch.searchsorted(ends, torch.tensor(s), right=True))
      row = x_all[slot // top_k]
      h = F.silu(row @ w[0][j]) * (row @ w[1][j]) * scores[slot]
      expected[slot // top_k] += h @ w[2][j]
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    # No overflow: the tail is the identity.
    routing0 = EpOverflowRouting(
        x_all_G=x_all,
        scores_flat_M=scores,
        slot_order_M=slot_order,
        group_sizes_e=gs,
        count_total=count,
        cap=int(count),
        top_k=top_k,
    )
    assert overflow_tail_reference(partial, routing0, w) is partial

  @parameterized.parameters(0, 1, 2)
  def test_jax_while_loop_tail_matches_reference(self, seed):
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover - env without JAX/torch_tpu
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    jax.config.update("jax_enable_x64", False)
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(seed)
    )
    leaves = [x_all, scores, *w]
    leaves = [t.clone().requires_grad_() for t in leaves]
    routing = EpOverflowRouting(
        x_all_G=leaves[0],
        scores_flat_M=leaves[1],
        slot_order_M=slot_order,
        group_sizes_e=gs,
        count_total=count,
        cap=cap,
        top_k=top_k,
    )
    ref_out = overflow_tail_reference(partial, routing, tuple(leaves[2:]))
    grad_out = torch.randn_like(ref_out)
    ref_grads = torch.autograd.grad(ref_out, leaves, grad_out)

    j = lambda t: jax.numpy.asarray(t.detach().numpy())
    args = (
        j(x_all),
        j(scores),
        *[j(t) for t in w],
        j(slot_order),
        j(gs.to(torch.int32)),
        j(count.reshape(1).to(torch.int32)),
    )
    kw = dict(cap=cap, top_k=top_k, activation="silu")
    out = jax.jit(lambda p, *a: tc.overflow_fwd_impl(p, *a, **kw))(
        j(partial), *args
    )
    grads = jax.jit(lambda g, *a: tc.overflow_bwd_impl(g, *a, **kw))(
        j(grad_out), *args
    )
    np.testing.assert_allclose(
        np.asarray(out), ref_out.detach().numpy(), rtol=1e-4, atol=1e-4
    )
    for got, ref in zip(grads, ref_grads):
      np.testing.assert_allclose(
          np.asarray(got), ref.numpy(), rtol=1e-4, atol=1e-4
      )
    # No overflow: zero iterations, partial unchanged, zero gradients.
    args0 = args[:-1] + (j(torch.tensor([cap - 1], dtype=torch.int32)),)
    out0 = tc.overflow_fwd_impl(j(partial), *args0, **kw)
    np.testing.assert_array_equal(np.asarray(out0), partial.numpy())
    for got in tc.overflow_bwd_impl(j(grad_out), *args0, **kw):
      assert not np.asarray(got).any()

  @parameterized.parameters(("silu", 0), ("gelu_tanh", 5))
  def test_tpu_autograd_tail_through_schema_checked_ops(
      self, activation, start_offset
  ):
    """Runs ``roe_overflow_tail`` end to end through real torch op schemas.

    The jax_op schemas are rebuilt from the JAX functions' annotations
    (``jax.Array`` -> ``Tensor``, ``int``, ``bool``) and registered as CPU
    torch ops running the JAX code, so a wrong argument type (e.g. a str
    for a bool) fails here exactly as on TPU, and the autograd wrapper's
    forward and backward are checked against the PyTorch reference.
    """
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover - env without JAX/torch_tpu
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    fwd_op, bwd_op = _schema_checked_overflow_ops(jax, np, tc)

    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(7)
    )
    if start_offset > 0:
      slot_order = torch.cat(
          [torch.zeros(start_offset, dtype=slot_order.dtype), slot_order]
      )
      offset_tensor = torch.tensor(start_offset, dtype=torch.int32)
    else:
      offset_tensor = None
    leaves = [t.clone().requires_grad_() for t in (x_all, scores, *w)]
    part = partial.clone().requires_grad_()

    def routing(xa, sc):
      return EpOverflowRouting(
          x_all_G=xa,
          scores_flat_M=sc,
          slot_order_M=slot_order,
          group_sizes_e=gs,
          count_total=count,
          cap=cap,
          top_k=top_k,
          start_offset=offset_tensor,
      )

    with (
        mock.patch.object(tc, "_roe_overflow_fwd", fwd_op),
        mock.patch.object(tc, "_roe_overflow_bwd", bwd_op),
    ):
      out = tc.roe_overflow_tail(
          part.clone(),
          routing(leaves[0], leaves[1]),
          tuple(leaves[2:]),
          activation,
      )
      grad_out = torch.randn_like(out)
      grads = torch.autograd.grad(out, [part, *leaves], grad_out)

    ref_leaves = [t.detach().clone().requires_grad_() for t in leaves]
    ref_part = partial.clone().requires_grad_()
    ref = overflow_tail_reference(
        ref_part,
        routing(ref_leaves[0], ref_leaves[1]),
        tuple(ref_leaves[2:]),
        activation,
    )
    ref_grads = torch.autograd.grad(ref, [ref_part, *ref_leaves], grad_out)
    tol = dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out, ref, **tol)
    for got, want in zip(grads, ref_grads):
      torch.testing.assert_close(got, want, **tol)

    # A str where the schema says bool is rejected, as on TPU.
    with self.assertRaisesRegex(RuntimeError, "bool"):
      fwd_op(
          partial,
          x_all,
          scores,
          *w,
          slot_order,
          gs,
          count.reshape(1),
          torch.zeros((1,), dtype=torch.int32),
          cap,
          top_k,
          "silu",
          False,
      )

  def test_tpu_autograd_tail_sends_fp32_weight_grads_to_sinks(self):
    """With gradient sinks, the tail's weight gradients stay FP32.

    The sinks stand in for the EP chunk loop's FP32 accumulators: they get
    the jax_op's FP32 window sum exactly (no BF16 round trip), and the BF16
    weights get it once, rounded by the accumulator's backward.
    """
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover - env without JAX/torch_tpu
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    # pylint: disable-next=g-import-not-at-top
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        _Fp32GradAccumulator,
    )

    fwd_op, bwd_op = _schema_checked_overflow_ops(jax, np, tc)
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(11)
    )
    assert int(count) > 2 * cap  # several overflow windows
    weights = tuple(t.bfloat16().requires_grad_() for t in w)
    sinks = tuple(_Fp32GradAccumulator.apply(t) for t in weights)
    sink_grads = [None] * 3
    for i, sink in enumerate(sinks):
      sink.register_hook(lambda g, i=i: sink_grads.__setitem__(i, g))
    routing = EpOverflowRouting(
        x_all_G=x_all,
        scores_flat_M=scores,
        slot_order_M=slot_order,
        group_sizes_e=gs,
        count_total=count,
        cap=cap,
        top_k=top_k,
    )
    grad_out = torch.randn_like(partial)
    with (
        mock.patch.object(tc, "_roe_overflow_fwd", fwd_op),
        mock.patch.object(tc, "_roe_overflow_bwd", bwd_op),
    ):
      out = tc.roe_overflow_tail(
          partial.clone(), routing, weights, "silu", sinks
      )
      out.backward(grad_out)

    j = lambda t: jax.numpy.asarray(t.detach().float().numpy())
    jb = lambda t: jax.numpy.asarray(t.detach().float().numpy()).astype(
        jax.numpy.bfloat16
    )
    _, _, *want_fp32 = tc.overflow_bwd_impl(
        j(grad_out),
        j(x_all),
        j(scores),
        *[jb(t) for t in weights],
        j(slot_order),
        j(gs.to(torch.int32)),
        j(count.reshape(1).to(torch.int32)),
        cap=cap,
        top_k=top_k,
        activation="silu",
        fp32_weight_grads=True,
    )
    for got, want, weight in zip(sink_grads, want_fp32, weights):
      self.assertEqual(got.dtype, torch.float32)
      np.testing.assert_allclose(
          got.numpy(), np.asarray(want, np.float32), rtol=1e-6, atol=1e-6
      )
      # The weight's gradient is the FP32 sum rounded once.
      torch.testing.assert_close(
          weight.grad, got.to(torch.bfloat16), rtol=0, atol=0
      )
    for partial_sinks in (
        (sinks[0], None, None),
        (None, sinks[1], None),
        (None, None, sinks[2]),
        (None, sinks[1], sinks[2]),
    ):
      with self.assertRaisesRegex(ValueError, "all three"):
        with (
            mock.patch.object(tc, "_roe_overflow_fwd", fwd_op),
            mock.patch.object(tc, "_roe_overflow_bwd", bwd_op),
        ):
          tc.roe_overflow_tail(
              partial.clone(), routing, weights, "silu", partial_sinks
          )

  def test_pallas_gmm_tail_matches_reference_in_interpret_mode(self):
    """The TPU (megablox Pallas gmm/tgmm) path, run in interpret mode."""
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover - env without JAX/torch_tpu
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    # 128-aligned shapes for the Pallas tiles; ~192 local routes for a
    # 128-slot capacity: one partial overflow window.
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(
            5, g=96, top_k=4, e=2, dim=128, hidden=128, cap=128
        )
    )
    assert cap < int(count) < 2 * cap
    j = lambda t: jax.numpy.asarray(t.detach().numpy())
    args = (
        j(x_all),
        j(scores),
        *[j(t) for t in w],
        j(slot_order),
        j(gs.to(torch.int32)),
        j(count.reshape(1).to(torch.int32)),
    )
    grad_out = torch.randn_like(partial)
    worst = max(-(-(slot_order.shape[0] - cap) // cap), 0)
    outs = {}
    # (use_pallas, fori, tiles): the while/fori loops and explicit tiles.
    for key in (
        (False, False, (0, 0, 0)),
        (True, False, (0, 0, 0)),
        (True, True, (128, 128, 128)),
        (False, True, (0, 0, 0)),
    ):
      use_pallas, fori, tiles = key
      kw = dict(
          cap=cap,
          top_k=top_k,
          activation="silu",
          use_pallas=use_pallas,
          interpret=use_pallas,
          fori=fori,
          max_windows=worst,
          tiles=tiles,
      )
      outs[key] = (
          tc.overflow_fwd_impl(j(partial), *args, **kw),
          tc.overflow_bwd_impl(j(grad_out), *args, **kw),
      )
    # The Pallas path runs its matmuls on BF16 operands (as chunk 0 does), so
    # it matches the FP32 ragged_dot reference to BF16 accuracy, and the two
    # Pallas loop variants match each other tightly.
    for key, (out, grads) in outs.items():
      ref_key = (
          (True, False, (0, 0, 0)) if key[0] else (False, False, (0, 0, 0))
      )
      ref_out, ref_grads = outs[ref_key]
      for got, want in zip((out, *grads), (ref_out, *ref_grads)):
        assert np.isfinite(np.asarray(got)).all(), key
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(want), rtol=1e-4, atol=1e-4
        )
    f32_out, f32_grads = outs[(False, False, (0, 0, 0))]
    bf16_out, bf16_grads = outs[(True, False, (0, 0, 0))]
    for got, want in zip((bf16_out, *bf16_grads), (f32_out, *f32_grads)):
      _assert_close_rel(np, got, want, 2e-2)

  def test_pallas_tail_casts_fp32_weights_to_bf16(self):
    """FP32 expert weights: BF16 gmm operands, FP32 dW, FP32-accumulated dx."""
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover - env without JAX/torch_tpu
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    jnp = jax.numpy
    # Several overflow windows, so dx sums rows across windows.
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(
            11, g=192, top_k=4, e=2, dim=128, hidden=128, cap=128
        )
    )
    assert int(count) > 2 * cap
    j = lambda t, dt=None: jnp.asarray(t.detach().numpy(), dtype=dt)
    tail = (
        j(slot_order),
        j(gs.to(torch.int32)),
        j(count.reshape(1).to(torch.int32)),
    )
    kw = dict(cap=cap, top_k=top_k, activation="silu")
    pallas_kw = dict(kw, use_pallas=True, interpret=True)
    # BF16 activations and FP32 weights, as with FP32 expert parameters.
    args = (j(x_all, jnp.bfloat16), j(scores), *[j(t) for t in w], *tail)
    grad_out = torch.randn_like(partial)
    operand_dtypes = set()
    real_gmm = tc.megablox_ops.gmm

    def recording_gmm(lhs, rhs, *rest):
      operand_dtypes.add((str(lhs.dtype), str(rhs.dtype)))
      return real_gmm(lhs, rhs, *rest)

    with mock.patch.object(tc.megablox_ops, "gmm", recording_gmm):
      out = tc.overflow_fwd_impl(j(partial, jnp.bfloat16), *args, **pallas_kw)
      dx, ds, dw1, dw3, dw2 = tc.overflow_bwd_impl(
          j(grad_out, jnp.bfloat16), *args, **pallas_kw
      )
    self.assertEqual(operand_dtypes, {("bfloat16", "bfloat16")})
    self.assertEqual(out.dtype, jnp.bfloat16)
    self.assertEqual(dx.dtype, jnp.bfloat16)
    self.assertEqual(ds.dtype, jnp.float32)
    for dw in (dw1, dw3, dw2):
      self.assertEqual(dw.dtype, jnp.float32)
    # FP32 reference on the same (BF16-rounded) activations.
    ref_args = (
        j(x_all, jnp.bfloat16).astype(jnp.float32),
        j(scores),
        *[j(t) for t in w],
        *tail,
    )
    ref_out = tc.overflow_fwd_impl(
        j(partial, jnp.bfloat16).astype(jnp.float32), *ref_args, **kw
    )
    ref_grads = tc.overflow_bwd_impl(
        j(grad_out, jnp.bfloat16).astype(jnp.float32), *ref_args, **kw
    )
    for got, want in zip((out, dx, ds, dw1, dw3, dw2), (ref_out, *ref_grads)):
      assert np.isfinite(np.asarray(got, dtype=np.float32)).all()
      _assert_close_rel(np, got, want, 2e-2)

  def test_fori_fallback_matches_while_and_skips_empty_windows(self):
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    partial, x_all, scores, w, slot_order, gs, count, cap, top_k = (
        _random_overflow_case(3)
    )
    j = lambda t: jax.numpy.asarray(t.detach().numpy())
    grad_out = torch.randn_like(partial)
    worst = max(-(-(slot_order.shape[0] - cap) // cap), 0)
    for cnt in (int(count), cap - 1, 0):  # overflow, none, empty
      args = (
          j(x_all),
          j(scores),
          *[j(t) for t in w],
          j(slot_order),
          j(gs.to(torch.int32)),
          j(torch.tensor([cnt], dtype=torch.int32)),
      )
      res = []
      for fori in (False, True):
        kw = dict(
            cap=cap,
            top_k=top_k,
            activation="silu",
            fori=fori,
            max_windows=worst,
        )
        res.append((
            tc.overflow_fwd_impl(j(partial), *args, **kw),
            *tc.overflow_bwd_impl(j(grad_out), *args, **kw),
        ))
      for a, b in zip(*res):
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5
        )

  def test_overflow_tiling(self):
    try:
      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    # Requested tiles are kept where they divide; otherwise auto.
    assert tc._tiling(8192, 4096, 1024, (0, 0, 0)) == (512, 512, 512)
    assert tc._tiling(8192, 4096, 1024, (1024, 256, 128)) == (
        1024,
        256,
        128,
    )
    assert tc._tiling(1024, 4096, 1024, (2048, 384, 0)) == (512, 512, 512)
    assert tc._tiling(1024, 1024, 4096, (256, 1024, 1024)) == (
        256,
        1024,
        1024,
    )
    # D and F must be multiples of 128 (the smallest megablox lane tile).
    with self.assertRaisesRegex(ValueError, "multiples of 128"):
      tc._tiling(1024, 4096, 1000, (0, 0, 0))
    with self.assertRaisesRegex(ValueError, "multiples of 128"):
      tc._tiling(1024, 96, 1024, (0, 0, 0))

  def test_fp8_overflow_tail_weights_and_prequantized(self):
    from torchtitan.experiments.tpu.components.ep_overflow import (
        overflow_tail_prequantized_weights,
        overflow_tail_weights,
    )
    from torchtitan.experiments.tpu.components.grouped_experts import (
        TpuGroupedExperts,
    )

    experts = TpuGroupedExperts.Config(
        dim=128,
        hidden_dim=128,
        num_experts=2,
        use_pallas_grouped_mm=True,
        use_kernel_native_weight_layout=True,
        use_fp8_grouped_mm=True,
        fp8_gather_quantized_weights=True,
    ).build()
    (w1, w3, w2), act = overflow_tail_weights(experts)
    self.assertEqual(act, "silu")
    self.assertIs(w1, experts.w1_EDF)
    self.assertIs(w3, experts.w3_EDF)
    self.assertIs(w2, experts.w2_EFD)
    # Placeholders stay empty outside the scan, so prequantized weights are None.
    self.assertIsNone(overflow_tail_prequantized_weights(experts))

    # Populate pre-quantized buffers as the scan body does.
    w13_q = torch.ones((2, 128, 256), dtype=torch.float8_e4m3fn)
    w13_scale = torch.ones((1, 256), dtype=torch.float32)
    w2_q = torch.ones((2, 128, 128), dtype=torch.float8_e4m3fn)
    w2_scale = torch.ones((1, 128), dtype=torch.float32)
    experts.fp8_w13_q = w13_q
    experts.fp8_w13_scale = w13_scale
    experts.fp8_w2_q = w2_q
    experts.fp8_w2_scale = w2_scale
    got_pre = overflow_tail_prequantized_weights(experts)
    self.assertIsNotNone(got_pre)
    for got, want in zip(got_pre, (w13_q, w13_scale, w2_q, w2_scale)):
      self.assertIs(got, want)

  def test_fp8_prequantized_overflow_impl_matches_dequantized_reference(self):
    """The FP8 impls match the BF16 impls on independently dequantized weights.

    The reference weights are dequantized here in PyTorch, not with
    ``_dequantize_fp8_weights``, so a dropped scale or a W1/W3 swap fails.
    """
    try:
      import jax
      import numpy as np

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    jnp = jax.numpy
    torch.manual_seed(7)
    e, d, f, g, top_k = 2, 16, 16, 12, 2
    m = g * top_k
    partial = torch.randn(g, d).bfloat16()
    x_all = torch.randn(g, d).bfloat16()
    scores = torch.rand(m)
    grad_out = torch.randn(g, d).bfloat16()
    w13_q, w13_scale = _quantize_e4m3_cols(torch.randn(e, d, 2 * f) * 0.1)
    w2_q, w2_scale = _quantize_e4m3_cols(torch.randn(e, f, d) * 0.1)
    # The BF16 weights the FP8 impls should see: W13 dequantized and split
    # at F (W1 first), W2 dequantized, both rounded to BF16.
    w13_dq = _dequantize_e4m3_cols(w13_q, w13_scale).bfloat16()
    ref_weights = (
        w13_dq[..., :f],
        w13_dq[..., f:],
        _dequantize_e4m3_cols(w2_q, w2_scale).bfloat16(),
    )
    jnp_dtype = {
        torch.bfloat16: jnp.bfloat16,
        torch.float8_e4m3fn: jnp.float8_e4m3fn,
        torch.float32: jnp.float32,
    }

    def j(t):
      # Through FP32, which holds BF16 and e4m3 values exactly.
      return jnp.asarray(t.float().numpy()).astype(jnp_dtype[t.dtype])

    def to_torch(a):
      return torch.from_numpy(np.asarray(a.astype(jnp.float32)))

    prequantized = tuple(j(t) for t in (w13_q, w13_scale, w2_q, w2_scale))
    ref_w = tuple(j(t) for t in ref_weights)
    slot_order = jnp.arange(m, dtype=jnp.int32)

    for label, gs_vals, cap in (
        ("no_overflow", [4, 4], 8),
        ("two_windows", [10, 10], 8),
    ):
      with self.subTest(label):
        tail = (
            slot_order,
            jnp.asarray(gs_vals, dtype=jnp.int32),
            jnp.asarray([sum(gs_vals)], dtype=jnp.int32),
        )
        kw = dict(cap=cap, top_k=top_k, activation="silu")
        out_pre = tc.overflow_fwd_pre_impl(
            j(partial),
            j(x_all),
            j(scores),
            *prequantized,
            *tail,
            **kw,
        )
        out_ref = tc.overflow_fwd_impl(
            j(partial),
            j(x_all),
            j(scores),
            *ref_w,
            *tail,
            **kw,
        )
        torch.testing.assert_close(
            to_torch(out_pre), to_torch(out_ref), rtol=0, atol=0
        )
        if label == "no_overflow":
          torch.testing.assert_close(
              to_torch(out_pre), partial.float(), rtol=0, atol=0
          )
        for fp32_wg in (False, True):
          bwd_pre = tc.overflow_bwd_pre_impl(
              j(grad_out),
              j(x_all),
              j(scores),
              *prequantized,
              *tail,
              fp32_weight_grads=fp32_wg,
              **kw,
          )
          bwd_ref = tc.overflow_bwd_impl(
              j(grad_out),
              j(x_all),
              j(scores),
              *ref_w,
              *tail,
              fp32_weight_grads=fp32_wg,
              **kw,
          )
          names = ("dx", "d_scores", "dw1", "dw3", "dw2")
          for name, got, want in zip(names, bwd_pre, bwd_ref):
            self.assertEqual(got.dtype, want.dtype, name)
            torch.testing.assert_close(
                to_torch(got), to_torch(want), rtol=0, atol=0, msg=name
            )

  def test_fp8_prequantized_overflow_loop_is_under_overflow_cond(self):
    """The FP8 impls run their loop, and so the dequant, only on overflow.

    XLA may hoist the loop-invariant dequantization out of the while body;
    under the ``count > cap`` cond it then still runs only on overflow.
    """
    try:
      import jax

      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    jnp = jax.numpy
    e, d, f, g, top_k, cap = 2, 16, 16, 12, 2, 8
    m = g * top_k
    args = (
        jnp.zeros((g, d), jnp.bfloat16),
        jnp.zeros((g, d), jnp.bfloat16),
        jnp.zeros((m,), jnp.float32),
        jnp.zeros((e, d, 2 * f), jnp.float8_e4m3fn),
        jnp.ones((1, 2 * f), jnp.float32),
        jnp.zeros((e, f, d), jnp.float8_e4m3fn),
        jnp.ones((1, d), jnp.float32),
        jnp.arange(m, dtype=jnp.int32),
        jnp.asarray([10, 10], dtype=jnp.int32),
        jnp.asarray([20], dtype=jnp.int32),
    )
    for impl in (tc.overflow_fwd_pre_impl, tc.overflow_bwd_pre_impl):
      with self.subTest(impl.__name__):
        jaxpr = jax.make_jaxpr(
            lambda *a, impl=impl: impl(
                *a, cap=cap, top_k=top_k, activation="silu"
            )
        )(*args).jaxpr
        top = [eqn.primitive.name for eqn in jaxpr.eqns]
        self.assertIn("cond", top)
        self.assertNotIn("while", top)

  def test_fp8_prequantized_overflow_tail_cpu_matches_reference(self):
    """CPU ``overflow_tail`` on FP8 weights matches the reference on them.

    The reference runs ``overflow_tail_reference`` on FP32 leaves dequantized
    here (``q * scale``, W13 split at F). The BF16 weights passed alongside
    the FP8 ones are NaN, so the forward must not read them, and their
    gradients must match the reference's dequantized-weight gradients.
    """
    from torchtitan.experiments.tpu.components.ep_overflow import (
        overflow_tail,
    )

    torch.manual_seed(11)
    e, d, f, g, top_k, cap = 2, 8, 8, 6, 2, 4
    m = g * top_k
    w13_q, w13_scale = _quantize_e4m3_cols(torch.randn(e, d, 2 * f) * 0.1)
    w2_q, w2_scale = _quantize_e4m3_cols(torch.randn(e, f, d) * 0.1)
    # The CPU path dequantizes to the BF16 weights' dtype; round the same way.
    w13_dq = _dequantize_e4m3_cols(w13_q, w13_scale).bfloat16().float()
    ref_weights = (
        w13_dq[..., :f],
        w13_dq[..., f:],
        _dequantize_e4m3_cols(w2_q, w2_scale).bfloat16().float(),
    )
    nan_weights = tuple(
        torch.full(shape, float("nan"), dtype=torch.bfloat16)
        for shape in ((e, d, f), (e, d, f), (e, f, d))
    )
    activations = (torch.randn(g, d), torch.randn(g, d), torch.rand(m))
    grad_out = torch.randn(g, d)

    def run(weights, prequantized_weights):
      leaves = [
          t.clone().requires_grad_() for t in (*activations, *weights)
      ]
      routing = EpOverflowRouting(
          x_all_G=leaves[1],
          scores_flat_M=leaves[2],
          slot_order_M=torch.arange(m, dtype=torch.int32),
          group_sizes_e=torch.tensor([5, 5], dtype=torch.int32),
          count_total=torch.tensor(10, dtype=torch.int32),
          cap=cap,
          top_k=top_k,
      )
      if prequantized_weights is None:
        out = overflow_tail_reference(
            leaves[0], routing, tuple(leaves[3:]), "silu"
        )
      else:
        out = overflow_tail(
            leaves[0],
            routing,
            tuple(leaves[3:]),
            "silu",
            prequantized_weights=prequantized_weights,
        )
      return out, torch.autograd.grad(out, leaves, grad_out)

    out, grads = run(nan_weights, (w13_q, w13_scale, w2_q, w2_scale))
    ref_out, ref_grads = run(ref_weights, None)
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    names = ("d_partial", "dx", "d_scores", "dw1", "dw3", "dw2")
    for name, got, want in zip(names[:3], grads[:3], ref_grads[:3]):
      torch.testing.assert_close(got, want, rtol=0, atol=0, msg=name)
    # The BF16 weights get BF16 gradients, summed over windows in BF16.
    for name, got, want in zip(names[3:], grads[3:], ref_grads[3:]):
      self.assertEqual(got.dtype, torch.bfloat16, name)
      torch.testing.assert_close(
          got.float(),
          want.bfloat16().float(),
          rtol=1.6e-2,
          atol=1e-3,
          msg=name,
      )

  def test_invalid_overflow_mode_raises(self):
    with self.assertRaisesRegex(ValueError, "ep_overflow_mode"):
      TpuAllToAllTokenDispatcher.Config(
          num_experts=8,
          top_k=2,
          ep_overflow_mode="spill",  # type: ignore[arg-type]
      ).build()

  def test_chunked_ragged_all_to_all_raises(self):
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=4,
        top_k=2,
        ep_transport="ragged_all_to_all",
        ep_capacity_factor=0.5,
        ep_overflow_mode="chunked",
    ).build()
    ep_mesh = mock.Mock()
    ep_mesh.size.return_value = 2
    dispatcher.ep_mesh = ep_mesh

    class _Holder(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("_ep_local_rank", torch.tensor([0]))

    holder = _Holder()
    dispatcher.bind_ep_rank_holder(holder)
    with self.assertRaisesRegex(NotImplementedError, "ring_of_experts.* only"):
      dispatcher.dispatch(
          torch.randn(4, 8),
          torch.rand(4, 2),
          torch.zeros(4, 2, dtype=torch.long),
          torch.tensor([8, 0, 0, 0]),
      )

  def test_use_expert_parallel_sets_overflow_mode(self):
    class _ModelCfg:

      def __init__(self, routed):
        self.routed = routed

      def traverse(self, config_type):
        if isinstance(self.routed, config_type):
          yield "routed", self.routed, self, "routed"
        if isinstance(self.routed.token_dispatcher, config_type):
          yield (
              "routed.token_dispatcher",
              self.routed.token_dispatcher,
              self.routed,
              "token_dispatcher",
          )

    cfg = _ModelCfg(
        RoutedExperts.Config(
            inner_experts=GroupedExperts.Config(
                dim=16, hidden_dim=16, num_experts=8
            ),
            token_dispatcher=TpuAllToAllTokenDispatcher.Config(
                num_experts=8, top_k=2
            ),
        )
    )
    use_expert_parallel(cfg, ep_degree=2, ep_capacity_factor=1.5)
    assert cfg.routed.token_dispatcher.ep_overflow_mode == "drop"
    use_expert_parallel(cfg, ep_degree=2, ep_overflow_mode="chunked")
    assert cfg.routed.token_dispatcher.ep_overflow_mode == "chunked"
    assert cfg.routed.token_dispatcher.ep_capacity_factor == 1.5


class PallasRoutingOverflowTest(_HighestJaxMatmulPrecision):
  """Window routing (chunk 0) plus the overflow tail in JAX.

  Runs the TPU path's coordinate conventions end to end: the routing comes
  from ``_roe_window_routing_metadata(with_overflow=True)``; chunk 0 uses
  its window-relative tables (``start == 0``, clamped group sizes) and the
  tail indexes the full sorted slot order from the absolute window start.
  Forward and backward must equal a dropless (no-capacity) reference.
  """

  @parameterized.parameters(
      dict(rank=0, routing="skewed", cap=16, x_3d=False),
      dict(rank=1, routing="skewed", cap=16, x_3d=False),
      dict(rank=2, routing="random", cap=8, x_3d=True),
      dict(rank=3, routing="random", cap=24, x_3d=False),
      dict(rank=1, routing="random", cap=512, x_3d=True),  # no overflow
  )
  def test_chunk0_plus_tail_matches_dropless(self, rank, routing, cap, x_3d):
    try:
      import jax
      import jax.numpy as jnp
      import numpy as np

      from torchtitan.experiments.tpu.kernels import ragged_gather_tc
      from torchtitan.experiments.tpu.kernels import roe_overflow_tc as tc
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    num_experts, ep_size, top_k, g, dim, hidden = 16, 4, 2, 64, 8, 6
    e = num_experts // ep_size
    rng = np.random.default_rng(rank)
    if routing == "skewed":
      # Ranks 0 and 1 get every route: several overflow windows, and
      # rank 1's window starts past rank 0's routes (start > 0).
      ids = rng.integers(0, 2 * e, size=(g, top_k))
    else:
      ids = rng.integers(0, num_experts, size=(g, top_k))
    ids = jnp.asarray(ids.reshape(-1).astype(np.int32))
    x_shape = (g, 2, dim // 2) if x_3d else (g, dim)
    x_all = jnp.asarray(rng.standard_normal(x_shape), jnp.float32)
    scores = jnp.asarray(rng.random(g * top_k) + 0.1, jnp.float32)
    w1 = jnp.asarray(0.3 * rng.standard_normal((e, dim, hidden)))
    w3 = jnp.asarray(0.3 * rng.standard_normal((e, dim, hidden)))
    w2 = jnp.asarray(0.3 * rng.standard_normal((e, hidden, dim)))
    w1, w3, w2 = (w.astype(jnp.float32) for w in (w1, w3, w2))

    (
        sizes_e,
        tok_cap,
        slot_cap,
        start_count_2,
        _,
        _,
        _,
        slot_order_M,
        unclamped_sizes_e,
        overflow_start_count_2,
    ) = ragged_gather_tc._roe_window_routing_metadata(
        ids,
        jnp.asarray([rank], jnp.int32),
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g,
        cap=cap,
        reduce_block_size=48,
        with_overflow=True,
    )
    self.assertEqual(int(start_count_2[0]), 0)
    count = int(start_count_2[1])
    total = int(overflow_start_count_2[1])
    rel = np.asarray(ids) - rank * e
    self.assertEqual(total, int(((rel >= 0) & (rel < e)).sum()))
    self.assertEqual(count, min(total, cap))
    if routing == "skewed":
      self.assertGreater(total, 2 * cap)  # Several tail windows.
    if rank == 1 and routing == "skewed":
      self.assertGreater(int(overflow_start_count_2[0]), 0)

    def chunk0(x, sc, a, b, c):
      # The capped buffer: rows [0, count) of the window, as the TPU
      # gather / grouped matmuls / unsort-combine compute them.
      valid = jnp.arange(cap) < count
      rows = jnp.where(valid[:, None], x.reshape(g, -1)[tok_cap], 0.0)
      w_rows = jnp.where(valid, sc[slot_cap], 0.0)
      mm = lambda lhs, rhs: jax.lax.ragged_dot(lhs, rhs, sizes_e)
      h = jax.nn.silu(mm(rows, a)) * mm(rows, b) * w_rows[:, None]
      y = jnp.where(valid[:, None], mm(h, c), 0.0)
      dst = jnp.where(valid, tok_cap, g)
      out = jnp.zeros((g, dim), jnp.float32)
      return out.at[dst].add(y, mode="drop").reshape(x.shape)

    tail_args = (
        slot_order_M,
        unclamped_sizes_e,
        overflow_start_count_2[1:],
    )
    kw = dict(
        cap=cap,
        top_k=top_k,
        activation="silu",
        start_offset=overflow_start_count_2[0],
    )

    def dropless(x, sc, a, b, c):
      x2 = x.reshape(g, -1)
      rel_m = ids - rank * e
      local = (rel_m >= 0) & (rel_m < e)
      eid = jnp.clip(rel_m, 0, e - 1)
      rows = x2[jnp.arange(g * top_k) // top_k]
      gate = jnp.einsum("md,mdf->mf", rows, a[eid])
      up = jnp.einsum("md,mdf->mf", rows, b[eid])
      h = jax.nn.silu(gate) * up * sc[:, None]
      y = jnp.einsum("mf,mfd->md", h, c[eid])
      y = jnp.where(local[:, None], y, 0.0)
      return y.reshape(g, top_k, dim).sum(1).reshape(x.shape)

    leaves = (x_all, scores, w1, w3, w2)
    out0, vjp0 = jax.vjp(chunk0, *leaves)
    out = tc.overflow_fwd_impl(out0, *leaves, *tail_args, **kw)
    ref, vjp_ref = jax.vjp(dropless, *leaves)
    tol = dict(rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref), **tol)

    grad = jnp.asarray(rng.standard_normal(ref.shape), jnp.float32)
    tail_grads = tc.overflow_bwd_impl(grad, *leaves, *tail_args, **kw)
    for got0, got_tail, want in zip(vjp0(grad), tail_grads, vjp_ref(grad)):
      np.testing.assert_allclose(
          np.asarray(got0 + got_tail), np.asarray(want), **tol
      )


def _ref_segment_mm(lhs, rhs, group_sizes, *, transpose_rhs=False, **unused):
  """CPU stand-in for the Pallas grouped matmul: ``lhs @ rhs[group]``.

  ``rhs`` is ``[E, K, N]`` (``[E, N, K]`` with ``transpose_rhs``); rows past
  ``sum(group_sizes)`` are zero.
  """
  del unused
  rhs_ekn = rhs.transpose(-2, -1) if transpose_rhs else rhs
  gs = group_sizes.to(torch.long)
  n = int(gs.sum())
  expert_r = torch.repeat_interleave(torch.arange(gs.numel()), gs)
  out = lhs.new_zeros((lhs.shape[0], rhs_ekn.shape[-1]), dtype=torch.float32)
  out[:n] = torch.einsum(
      "rk,rkn->rn", lhs[:n].float(), rhs_ekn[expert_r].float()
  )
  return out.to(lhs.dtype)


def _ref_paired_segment_mm(lhs, rhs1, rhs3, group_sizes, **unused):
  del unused
  return (
      _ref_segment_mm(lhs, rhs1, group_sizes),
      _ref_segment_mm(lhs, rhs3, group_sizes),
  )


def _ref_grouped_mm(self, *, A, weight_EOI, offs):
  """CPU stand-in for ``GroupedExperts._grouped_mm`` (``A @ W^T`` per group)."""
  del self
  gs = torch.diff(offs.to(torch.long), prepend=offs.new_zeros(1))
  return _ref_segment_mm(A, weight_EOI.transpose(-2, -1), gs)


class OverflowTailWeightsLayoutTest(parameterized.TestCase):
  """``overflow_tail_weights()`` matches the weights ``forward`` multiplies.

  For each ``TpuGroupedExperts`` weight layout, ``forward`` runs with CPU
  stand-ins for its grouped matmuls (which receive the weights exactly as on
  TPU), and its output must equal the overflow tail's math on the tail
  weights: ``(act(x w1[e]) * (x w3[e]) * s) w2[e]`` with ``w1``/``w3``
  ``[e, D, F]`` and ``w2`` ``[e, F, D]``. ``D != F`` so a transposed weight
  fails by shape as well as by value.
  """

  @parameterized.named_parameters(
      dict(testcase_name="canonical", pallas=False),
      dict(
          testcase_name="canonical_gelu", pallas=False, activation="gelu_tanh"
      ),
      dict(testcase_name="pallas_transposed", pallas=True),
      dict(testcase_name="pallas_paired", pallas=True, paired=True),
      dict(testcase_name="pallas_w2_rhs_t", pallas=True, w2_rhs_t=True),
      dict(testcase_name="kernel_native", pallas=True, native=True),
      dict(
          testcase_name="kernel_native_w2_rhs_t",
          pallas=True,
          native=True,
          w2_rhs_t=True,
      ),
  )
  def test_tail_weights_match_forward(
      self,
      pallas,
      paired=False,
      w2_rhs_t=False,
      native=False,
      activation="silu",
  ):
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components import grouped_experts as ge
    from torchtitan.experiments.tpu.components.ep_overflow import (
        overflow_tail_weights,
    )

    e, dim, hidden = 3, 128, 256
    experts = ge.TpuGroupedExperts.Config(
        dim=dim,
        hidden_dim=hidden,
        num_experts=e,
        activation=activation,
        use_pallas_grouped_mm=pallas,
        use_pallas_paired_grouped_mm=paired,
        use_kernel_native_weight_layout=native,
        # The paired kernel needs a full-N TGMM tile.
        pallas_grouped_mm_tgmm_tiling=(128, 128, 0),
    ).build()
    # pylint: disable-next=protected-access
    experts._use_transposed_w2_rhs = w2_rhs_t
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
      for p in experts.parameters():
        p.copy_(0.1 * torch.randn(p.shape, generator=gen))
    counts = torch.tensor([5, 0, 7])
    num_rows = 16  # 4 stale rows past sum(counts), as in an EP buffer.
    x = torch.randn(num_rows, dim, generator=gen).bfloat16()
    scale = torch.rand(num_rows, generator=gen) + 0.5
    row_scale = scale if pallas else None

    patches = (
        mock.patch.object(ge, "segment_matmul_pallas_2d", _ref_segment_mm),
        mock.patch.object(
            ge, "paired_segment_matmul_pallas_2d", _ref_paired_segment_mm
        ),
        mock.patch.object(GroupedExperts, "_grouped_mm", _ref_grouped_mm),
    )
    with patches[0], patches[1], patches[2], torch.no_grad():
      for pre in (None, experts.unshard_weights()):
        kwargs = {} if pre is None else {"pre_unsharded_weights": pre}
        if row_scale is not None:
          kwargs["row_scale_R"] = row_scale
        got = experts(x, counts, **kwargs).float()
        (w1, w3, w2), act = overflow_tail_weights(experts, pre)
        self.assertEqual(act, activation)
        self.assertEqual(tuple(w1.shape), (e, dim, hidden))
        self.assertEqual(tuple(w3.shape), (e, dim, hidden))
        self.assertEqual(tuple(w2.shape), (e, hidden, dim))
        n = int(counts.sum())
        expert_r = torch.repeat_interleave(torch.arange(e), counts)
        xf = x[:n].float()
        gate = torch.einsum("rd,rdf->rf", xf, w1[expert_r].float())
        up = torch.einsum("rd,rdf->rf", xf, w3[expert_r].float())
        gate = (
            F.gelu(gate, approximate="tanh")
            if activation == "gelu_tanh"
            else F.silu(gate)
        )
        h = gate * up
        if row_scale is not None:
          h = h * row_scale[:n, None]
        want = torch.einsum("rf,rfd->rd", h, w2[expert_r].float())
        torch.testing.assert_close(got[:n], want, rtol=3e-2, atol=3e-2)


class OverflowTailGradSinksLayoutTest(parameterized.TestCase):
  """FP32 gradient sinks map to the unsharded weights like the tail weights.

  ``_attach_overflow_weights`` builds the sinks by applying
  ``overflow_tail_weights``' layout transform to the chunk loop's FP32
  accumulators; a gradient sent to the sinks must reach each unsharded
  weight exactly as one sent through the tail weights.
  """

  @parameterized.named_parameters(
      dict(testcase_name="pallas_transposed", paired=False),
      dict(testcase_name="pallas_paired", paired=True),
      dict(testcase_name="pallas_w2_rhs_t", w2_rhs_t=True),
      dict(testcase_name="kernel_native", native=True),
      dict(testcase_name="kernel_native_w2_rhs_t", native=True, w2_rhs_t=True),
  )
  def test_sinks_route_like_tail_weights(
      self, paired=False, w2_rhs_t=False, native=False
  ):
    # pylint: disable=g-import-not-at-top
    from torchtitan.experiments.tpu.components import grouped_experts as ge
    from torchtitan.experiments.tpu.components.ep_overflow import (
        overflow_tail_weights,
    )
    from torchtitan.experiments.tpu.components.token_dispatcher import (
        _Fp32GradAccumulator,
    )

    e, dim, hidden = 3, 128, 256
    experts = ge.TpuGroupedExperts.Config(
        dim=dim,
        hidden_dim=hidden,
        num_experts=e,
        use_pallas_grouped_mm=True,
        use_pallas_paired_grouped_mm=paired,
        use_kernel_native_weight_layout=native,
        pallas_grouped_mm_tgmm_tiling=(128, 128, 0),
    ).build()
    # pylint: disable-next=protected-access
    experts._use_transposed_w2_rhs = w2_rhs_t
    with torch.no_grad():
      pre = tuple(t.bfloat16() for t in experts.unshard_weights())
    gen = torch.Generator().manual_seed(0)

    via_weights = tuple(t.clone().requires_grad_() for t in pre)
    tail_w, _ = overflow_tail_weights(experts, via_weights)
    grads = tuple(torch.randn(t.shape, generator=gen) for t in tail_w)
    torch.autograd.backward(tail_w, tuple(g.bfloat16() for g in grads))

    via_sinks = tuple(t.clone().requires_grad_() for t in pre)
    accs = tuple(_Fp32GradAccumulator.apply(t) for t in via_sinks)
    sinks, _ = overflow_tail_weights(experts, accs)
    for sink, w in zip(sinks, tail_w):
      self.assertEqual(sink.shape, w.shape)
      self.assertEqual(sink.dtype, torch.float32)
    torch.autograd.backward(sinks, grads)
    for a, b in zip(via_weights, via_sinks):
      torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


class RoEDispatchOverflowBranchTest(_HighestJaxMatmulPrecision):
  """The ``use_overflow`` branch of ``_dispatch_ring_of_experts`` on CPU.

  The routing is the real JAX ``_roe_window_routing_metadata(
  with_overflow=True)`` (standing in for its jax_op); the collectives and
  the chunk-0 gather/combine kernels are mocked (two EP ranks holding the
  same tokens). Checks the unpacking of the 10 routing outputs into the
  overflow routing (``start_offset``, unclamped sizes and count), the
  recorded overflow count, and that combine adds exactly the routes past
  ``cap`` (brute force over the local routes in expert order). Runs both
  token layouts: with ``roe_3d_tokens=True`` the overflow tail reads the
  ``[G, D // 128, 128]`` all-gathered tokens and adds into a 3D partial sum
  before the reduce-scatter; ``None`` (automatic) picks 2D for FP32
  ``D = 128`` (``D // 128 = 1`` rows would pad to the 8-row tile).
  """

  @parameterized.named_parameters(
      dict(testcase_name="rank0_skewed_3d", rank=0, roe_3d_tokens=True),
      dict(testcase_name="rank0_skewed_2d", rank=0, roe_3d_tokens=False),
      dict(testcase_name="rank0_skewed_auto", rank=0, roe_3d_tokens=None),
      dict(testcase_name="rank1_start_offset_3d", rank=1, roe_3d_tokens=True),
      dict(testcase_name="rank1_start_offset_2d", rank=1, roe_3d_tokens=False),
  )
  def test_overflow_branch_routing_and_combine(self, rank, roe_3d_tokens):
    try:
      import jax.numpy as jnp
      import numpy as np

      from torchtitan.experiments.tpu.kernels import ragged_gather_tc as rgt
    except ImportError as exc:  # pragma: no cover
      self.skipTest(f"needs JAX and torch_tpu: {exc}")
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    ep_size, num_experts, top_k, tokens, dim, hidden = 2, 4, 2, 512, 128, 128
    e = num_experts // ep_size
    gen = torch.Generator().manual_seed(rank)
    if rank == 0:
      # Every route on rank 0's experts: 2048 local routes for cap 1024.
      ids_TK = torch.randint(0, e, (tokens, top_k), generator=gen)
    else:
      # A quarter of the routes on rank 0 (start > 0), the rest on rank 1.
      ids_TK = torch.randint(e, num_experts, (tokens, top_k), generator=gen)
      ids_TK[: tokens // 4] = torch.randint(
          0, e, (tokens // 4, top_k), generator=gen
      )
    x_TD = torch.randn(tokens, dim, generator=gen)
    scores_TK = torch.rand(tokens, top_k, generator=gen) + 0.1

    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=num_experts,
        top_k=top_k,
        ep_transport="ring_of_experts",
        ep_capacity_factor=0.5,
        ep_overflow_mode="chunked",
        roe_3d_tokens=roe_3d_tokens,
    ).build()
    tokens_3d = bool(roe_3d_tokens)  # Automatic: 2D at FP32 D = 128.

    def token_shape(n):
      return (n, dim // 128, 128) if tokens_3d else (n, dim)

    ep_mesh = mock.Mock()
    ep_mesh.size.return_value = ep_size
    dispatcher.ep_mesh = ep_mesh

    class _Holder(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.register_buffer("_ep_local_rank", torch.tensor([rank]))

    holder = _Holder()
    dispatcher.bind_ep_rank_holder(holder)

    gather_all = lambda t, *unused: torch.cat([t] * ep_size, dim=0)
    routing_calls = []

    def routing_with_overflow(ids_flat, rank_1, **kw):
      routing_calls.append(kw)
      # pylint: disable-next=protected-access
      outs = rgt._roe_window_routing_metadata(
          jnp.asarray(ids_flat.numpy()),
          jnp.asarray(rank_1.numpy()),
          with_overflow=True,
          **kw,
      )
      return tuple(torch.from_numpy(np.array(o)) for o in outs)

    def no_drop_routing(*unused, **unused_kw):
      raise AssertionError("chunked overflow must use the overflow routing")

    sort_gather_calls = []

    def fake_sort_gather(x_all, tok, start_count_2, *rest, cap, **kw):
      del rest, kw
      sort_gather_calls.append((x_all, start_count_2))
      return x_all.new_zeros((cap, dim))

    all_gather_fn = mock.Mock(apply=gather_all)
    with (
        mock.patch.object(td, "_ep_all_gather_impl", gather_all),
        mock.patch.object(td, "_EpAllGather", all_gather_fn),
        mock.patch.object(
            rgt, "roe_compute_routing_with_overflow", routing_with_overflow
        ),
        mock.patch.object(rgt, "roe_compute_routing", no_drop_routing),
        mock.patch.object(rgt, "roe_sort_gather", fake_sort_gather),
    ):
      routed, sizes_e, metadata = dispatcher._dispatch_ring_of_experts(
          x_TD, scores_TK, ids_TK
      )

    g = ep_size * tokens
    m = g * top_k
    (kw,) = routing_calls
    cap = kw["cap"]
    self.assertEqual(cap, 1024)
    self.assertEqual(tuple(routed.shape), (cap, dim))
    ids_all = torch.cat([ids_TK] * ep_size).reshape(-1)
    rel = ids_all - rank * e
    local = (rel >= 0) & (rel < e)
    total = int(local.sum())
    self.assertGreater(total, cap)
    ov = metadata.overflow
    self.assertIsNotNone(ov)
    self.assertEqual(ov.cap, cap)
    self.assertEqual(ov.top_k, top_k)
    self.assertEqual(int(ov.count_total), total)
    torch.testing.assert_close(
        ov.group_sizes_e.long(), torch.bincount(rel[local], minlength=e)
    )
    self.assertEqual(int(sizes_e.sum()), cap)  # Chunk 0: clamped sizes.
    self.assertEqual(tuple(ov.slot_order_M.shape), (m,))
    self.assertIs(metadata.tokens_3d, tokens_3d)
    self.assertIs(ov.x_all_G, sort_gather_calls[0][0])
    self.assertEqual(tuple(ov.x_all_G.shape), token_shape(g))
    torch.testing.assert_close(
        ov.scores_flat_M, scores_TK.repeat(2, 1).flatten()
    )
    # Chunk 0 is window-relative; the tail starts at the absolute offset.
    start_count_2 = sort_gather_calls[0][1]
    self.assertEqual(int(start_count_2[0]), 0)
    self.assertEqual(int(start_count_2[1]), cap)
    start = int(ov.start_offset)
    self.assertEqual(start, int((ids_all < rank * e).sum()))
    if rank == 1:
      self.assertGreater(start, 0)
    # Local slots in local expert order (stable), as the tail reads them.
    want_order = torch.argsort(
        torch.where(local, rel, torch.full_like(rel, e)), stable=True
    )[:total]
    torch.testing.assert_close(
        ov.slot_order_M[start : start + total].long(), want_order
    )
    self.assertEqual(int(metadata.dropped_count), 0)
    self.assertEqual(int(dispatcher.last_overflow_count), total - cap)

    # Combine: chunk 0's partial is zeros, so the result is the tail alone.
    w = tuple(
        0.1 * torch.randn(s, generator=gen)
        for s in ((e, dim, hidden), (e, dim, hidden), (e, hidden, dim))
    )
    metadata = replace(metadata, overflow_weights=w)
    scattered = []

    def fake_reduce_scatter(p, *unused):
      scattered.append(tuple(p.shape))
      return p[rank * tokens : (rank + 1) * tokens]

    unsort_out_3d = []

    def fake_unsort_combine(routed_out, *a, num_out_tokens, out_3d, **kw):
      del a, kw
      unsort_out_3d.append(out_3d)
      shape = (
          (num_out_tokens, dim // 128, 128) if out_3d else (num_out_tokens, dim)
      )
      return routed_out.new_zeros(shape)

    # Combine follows the layout dispatch resolved (on the metadata), not the
    # dispatcher's current setting.
    dispatcher.roe_3d_tokens = not tokens_3d
    with (
        mock.patch.object(rgt, "roe_unsort_combine", fake_unsort_combine),
        mock.patch.object(
            td, "_EpReduceScatter", mock.Mock(apply=fake_reduce_scatter)
        ),
    ):
      out = dispatcher._combine_ring_of_experts(routed, metadata, x_TD)
    self.assertEqual(unsort_out_3d, [tokens_3d])
    # The overflow tail adds into the partial in the kernels' layout, and
    # combine reduce-scatters it in that layout.
    self.assertEqual(scattered, [token_shape(g)])
    self.assertEqual(tuple(out.shape), (tokens, dim))
    x_all = torch.cat([x_TD] * ep_size)
    scores_flat = scores_TK.repeat(2, 1).flatten()
    want = torch.zeros(g, dim)
    for slot in want_order[cap:].tolist():
      j = int(rel[slot])
      row = x_all[slot // top_k]
      h = F.silu(row @ w[0][j]) * (row @ w[1][j]) * scores_flat[slot]
      want[slot // top_k] += h @ w[2][j]
    torch.testing.assert_close(
        out.reshape(tokens, dim),
        want[rank * tokens : (rank + 1) * tokens],
        rtol=1e-4,
        atol=1e-4,
    )

  def test_drop_mode_has_no_overflow_count(self):
    dispatcher = TpuAllToAllTokenDispatcher.Config(
        num_experts=4, top_k=2, ep_capacity_factor=0.5
    ).build()
    x = torch.zeros(2, 4)
    dispatcher._record_dropped_count(x, torch.tensor(3))
    self.assertEqual(int(dispatcher.last_dropped_count), 3)
    self.assertIsNone(dispatcher.last_overflow_count)


if __name__ == "__main__":
  absltest.main()
