"""Unit and accelerator tests for TensorCore ragged gather / gather-reduce kernels."""

from absl.testing import absltest
from absl.testing import parameterized
import jax.numpy as jnp
import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.testing import base_device_test
from torchtitan.experiments.tpu.kernels import ragged_gather_tc


def _relative_l2_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
  return float(
      (actual.double() - expected.double()).norm()
      / expected.double().norm().clamp_min(1e-12)
  )


def _roe_reference(
    x_all_GD: torch.Tensor,
    ids_flat_M: torch.Tensor,
    scores_flat_M: torch.Tensor,
    *,
    ep_rank: int,
    num_experts: int,
    ep_size: int,
    top_k: int,
    weighted: bool,
) -> torch.Tensor:
  """Pure-PyTorch FP32 reference for one EP rank's gather + (weighted) reduce."""
  g_tokens, d_dim = x_all_GD.shape
  e_local = num_experts // ep_size
  lo = ep_rank * e_local
  hi = lo + e_local
  out_f32 = torch.zeros(
      (g_tokens, d_dim), device=x_all_GD.device, dtype=torch.float32
  )
  token_ids_M = (
      torch.arange(ids_flat_M.numel(), device=x_all_GD.device, dtype=torch.long)
      // top_k
  )
  is_local_M = (ids_flat_M >= lo) & (ids_flat_M < hi)
  for slot in is_local_M.nonzero(as_tuple=False).flatten().tolist():
    tok = int(token_ids_M[slot].item())
    row = x_all_GD[tok].float()
    if weighted:
      row = row * scores_flat_M[slot].float()
    out_f32[tok] = out_f32[tok] + row
  return out_f32.to(x_all_GD.dtype)


def _full_index_routing_tables(
    ids_flat_M: np.ndarray,
    *,
    ep_rank: int,
    num_experts: int,
    ep_size: int,
    top_k: int,
    num_out_tokens: int,
    cap: int,
    reduce_block_size: int,
) -> tuple[tuple[np.ndarray, ...], int, int]:
  """One EP rank's routing tables as before window routing.

  The token ids cover all ``M`` stably sorted slots and ``start`` is the rank's
  global offset into them; the slot-order window is the ``cap``-row index
  gather ``slot_order_M[start + i]``, with rows past ``count`` holding
  ``slot_order_M[0]``. Returns the tables in ``roe_compute_routing``'s order
  (without the expert sizes), plus ``start`` and ``count``.
  """
  slot_order_M = np.argsort(ids_flat_M, kind="stable").astype(np.int32)
  e_local = num_experts // ep_size
  lo, hi = ep_rank * e_local, (ep_rank + 1) * e_local
  start = int((ids_flat_M < lo).sum())
  count = min(int(((ids_flat_M >= lo) & (ids_flat_M < hi)).sum()), cap)
  token_ids_sorted_M = slot_order_M // top_k
  iota_cap = np.arange(cap)
  window_slot_order_cap = np.where(
      iota_cap < count,
      slot_order_M[np.minimum(start + iota_cap, slot_order_M.size - 1)],
      slot_order_M[0],
  ).astype(np.int32)
  meta = ragged_gather_tc.ragged_gather_reduce_tc_metadata(
      jnp.asarray(token_ids_sorted_M),
      start,
      count,
      top_k=top_k,
      block_size=reduce_block_size,
      num_out_tokens=num_out_tokens,
  )
  tables = (
      token_ids_sorted_M,
      window_slot_order_cap,
      np.array([start, count], dtype=np.int32),
      np.array(meta.src_rows),
      np.array(meta.tokens),
      np.array(meta.blocks),
  )
  return tables, start, count


class RaggedGatherTcTest(base_device_test.BaseAcceleratorDeviceTest):

  def _require_tpu(self) -> None:
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Pallas ragged_gather_tc kernels require TPU.")

  def test_packed_stable_sort_packed_and_wide_key_fallback(self):
    # Empty and singleton inputs.
    empty_k, empty_p = ragged_gather_tc.packed_stable_sort(
        jnp.zeros((0,), dtype=jnp.int32), max_key=7
    )
    self.assertEqual(empty_k.shape, (0,))
    self.assertEqual(empty_p.shape, (0,))

    single_k, single_p = ragged_gather_tc.packed_stable_sort(
        jnp.array([5], dtype=jnp.int32), max_key=7
    )
    np.testing.assert_array_equal(np.asarray(single_k), np.array([5]))
    np.testing.assert_array_equal(np.asarray(single_p), np.array([0]))

    # 1) Packed <= 32-bit path (pos_bits=6, key_bits=3 -> 9 <= 32).
    rng = np.random.default_rng(0)
    keys_small = rng.integers(0, 8, size=64, dtype=np.int32)
    payload_small = rng.standard_normal(64).astype(np.float32)
    sorted_k, sorted_p, sorted_pl = ragged_gather_tc.packed_stable_sort(
        jnp.asarray(keys_small), max_key=7, payload=jnp.asarray(payload_small)
    )
    expected_p = np.argsort(keys_small, kind="stable")
    np.testing.assert_array_equal(np.asarray(sorted_p), expected_p)
    np.testing.assert_array_equal(np.asarray(sorted_k), keys_small[expected_p])
    np.testing.assert_array_equal(
        np.asarray(sorted_pl), payload_small[expected_p]
    )

    # 2) Wide > 32-bit fallback (pos_bits=6, key_bits=29 -> 35 > 32).
    max_wide = (1 << 28) + 7
    palette = np.array([0, 13, 1 << 27, max_wide], dtype=np.int32)
    keys_wide = palette[rng.integers(0, len(palette), size=48)]
    payload_wide = rng.standard_normal(48).astype(np.float32)
    sorted_wk, sorted_wp, sorted_wpl = ragged_gather_tc.packed_stable_sort(
        jnp.asarray(keys_wide),
        max_key=int(max_wide),
        payload=jnp.asarray(payload_wide),
    )
    expected_wp = np.argsort(keys_wide, kind="stable")
    np.testing.assert_array_equal(np.asarray(sorted_wp), expected_wp)
    np.testing.assert_array_equal(np.asarray(sorted_wk), keys_wide[expected_wp])
    np.testing.assert_array_equal(
        np.asarray(sorted_wpl), payload_wide[expected_wp]
    )

    with self.assertRaisesRegex(ValueError, "block_size .* must be > top_k"):
      ragged_gather_tc._ragged_gather_reduce_tc_layout(
          num_indices=64, top_k=8, block_size=8
      )
    empty_meta = ragged_gather_tc.ragged_gather_reduce_tc_metadata(
        jnp.zeros((0,), dtype=jnp.int32),
        0,
        0,
        top_k=4,
        block_size=128,
        num_out_tokens=8,
    )
    self.assertEqual(empty_meta.num_indices, 0)

  def test_sort_slots_by_expert_sorts_padding_last_without_key_overflow(self):
    # 2**20 experts and 4096 slots: max_key = E - 1 fits the 32-bit packed key
    # (20 + 12 bits), but the padding id E + 1 needs 21 bits and, packed with
    # max_key = E - 1, wraps onto expert 1. This is the same carry as 512
    # experts with 2**22 < M <= 2**23 slots (e.g. EP16 x 32K tokens x top-10).
    num_experts = 1 << 20
    rng = np.random.default_rng(0)
    ids = rng.integers(0, num_experts, size=4096).astype(np.int32)
    ids[rng.random(4096) < 0.25] = num_experts + 1
    sorted_ids, order = ragged_gather_tc._sort_slots_by_expert(
        jnp.asarray(ids), num_experts
    )
    key = np.minimum(ids, num_experts)
    expected = np.argsort(key, kind="stable")
    np.testing.assert_array_equal(np.asarray(order), expected)
    np.testing.assert_array_equal(np.asarray(sorted_ids), key[expected])
    # Every padding route sorts after every real route.
    num_real = int((ids < num_experts).sum())
    self.assertTrue(
        bool((np.asarray(sorted_ids)[num_real:] == num_experts).all())
    )

    # The old key (max_key = E - 1) put padding routes among the real experts.
    _, old_order = ragged_gather_tc.packed_stable_sort(
        jnp.asarray(ids), num_experts - 1
    )
    self.assertFalse(np.array_equal(np.asarray(old_order), expected))

    # Also test a case that stays on the 32-bit packed sort path with padding
    # (E = 512 -> key_bits = 10, M = 4096 -> pos_bits = 12, total 22 <= 32).
    packed_e = 512
    packed_m = 4096
    self.assertLessEqual(
        packed_e.bit_length() + (packed_m - 1).bit_length(), 32
    )
    packed_ids = rng.integers(0, packed_e, size=packed_m).astype(np.int32)
    packed_ids[rng.random(packed_m) < 0.25] = packed_e + 1
    packed_sorted, packed_order = ragged_gather_tc._sort_slots_by_expert(
        jnp.asarray(packed_ids), packed_e
    )
    packed_key = np.minimum(packed_ids, packed_e)
    packed_expected = np.argsort(packed_key, kind="stable")
    np.testing.assert_array_equal(np.asarray(packed_order), packed_expected)
    np.testing.assert_array_equal(
        np.asarray(packed_sorted), packed_key[packed_expected]
    )
    packed_real = int((packed_ids < packed_e).sum())
    self.assertTrue(
        bool((np.asarray(packed_sorted)[packed_real:] == packed_e).all())
    )

  def test_sort_slots_by_expert_matches_old_sort_for_real_ids(self):
    rng = np.random.default_rng(1)
    for num_experts, m in ((8, 64), (512, 4096), (1 << 20, 4096)):
      ids = rng.integers(0, num_experts, size=m).astype(np.int32)
      new_ids, new_order = ragged_gather_tc._sort_slots_by_expert(
          jnp.asarray(ids), num_experts
      )
      old_ids, old_order = ragged_gather_tc.packed_stable_sort(
          jnp.asarray(ids), num_experts - 1
      )
      np.testing.assert_array_equal(
          np.asarray(new_order), np.asarray(old_order)
      )
      np.testing.assert_array_equal(np.asarray(new_ids), np.asarray(old_ids))

  def test_multi_block_gather_and_four_buffer_reduce_ring(self):
    """Exercises >= 6 gather steps, >= 8 reduce blocks (4-buffer wrap), and rem > 0."""
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(42)

    num_experts = 8
    ep_size = 2
    top_k = 4
    num_out_tokens = 320
    d_dim = 256
    gather_block_size = 128
    reduce_block_size = 128

    # Bias ~65% of slots to rank 0 (experts 0..3) so count ~ 830 (> 6 * 128 = 768)
    # and reduce blocks >= 8 (> 4-buffer ring).
    M = num_out_tokens * top_k  # 1280
    ids_list = []
    for t in range(num_out_tokens):
      if t % 3 == 0:
        ids_list.append([0, 1, 2, 3])
      elif t % 3 == 1:
        ids_list.append([0, 2, 4, 6])
      else:
        ids_list.append([1, 3, 5, 7])
    ids_flat_M = torch.tensor(ids_list, device=dev, dtype=torch.int32).reshape(
        -1
    )
    ep_rank_1 = torch.zeros((1,), device=dev, dtype=torch.int32)

    # Cap = 950 leaves rem = 950 % 128 = 54 != 0 and count < cap.
    cap = 950
    (
        local_group_sizes_e,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=reduce_block_size,
    )
    count = int(start_count_2[1].item())
    self.assertGreaterEqual(count, 6 * gather_block_size + 1)
    self.assertLess(count, cap)
    self.assertEqual(int(local_group_sizes_e.sum().item()), count)
    # Window routing: the tables cover this rank's `[cap]` window of the stable
    # expert sort and `start` is window-relative. Rank 0's experts sort first,
    # so its window starts at sorted slot 0; rows past count hold the next
    # shard's slots, which every consumer masks.
    self.assertEqual(int(start_count_2[0].item()), 0)
    self.assertEqual(tuple(token_ids_sorted_cap.shape), (cap,))
    slot_order_M = np.argsort(ids_flat_M.cpu().numpy(), kind="stable")
    np.testing.assert_array_equal(
        window_slot_order_cap.cpu().numpy()[:count], slot_order_M[:count]
    )
    np.testing.assert_array_equal(
        token_ids_sorted_cap.cpu().numpy()[:count], slot_order_M[:count] // top_k
    )
    # Verify >= 6 active reduce blocks so the 4-buffer ring wraps around.
    num_active_blocks = int((blocks[1::4] > 0).sum().item())
    self.assertGreaterEqual(num_active_blocks, 6)

    x_ref = (
        torch.randn(num_out_tokens, d_dim, device=dev, dtype=torch.bfloat16)
        * 0.25
    ).requires_grad_()
    scores_ref = (
        0.1 + torch.rand(M, device=dev, dtype=torch.float32)
    ).requires_grad_()
    grad_out = (
        torch.randn(num_out_tokens, d_dim, device=dev, dtype=torch.bfloat16)
        * 0.25
    )

    # 1) Weighted gather -> identity -> roe_unsort_combine (with NaN tail rows).
    out_ref = _roe_reference(
        x_ref,
        ids_flat_M,
        scores_ref,
        ep_rank=0,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        weighted=True,
    )
    dx_ref, dscores_ref = torch.autograd.grad(
        out_ref, (x_ref, scores_ref), grad_out
    )

    x = x_ref.detach().clone().requires_grad_(True)
    scores = scores_ref.detach().clone().requires_grad_(True)
    gathered_RD = ragged_gather_tc.roe_sort_gather(
        x,
        token_ids_sorted_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        cap=cap,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    # Inject NaNs into [count : cap) while preserving autograd on [:count].
    nan_tail = torch.full(
        (cap - count, d_dim), float("nan"), device=dev, dtype=torch.bfloat16
    )
    routed_with_nan_tail = torch.cat([gathered_RD[:count], nan_tail], dim=0)
    out = ragged_gather_tc.roe_unsort_combine(
        routed_with_nan_tail,
        scores,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    dx, dscores = torch.autograd.grad(out, (x, scores), grad_out)
    self.assertTrue(bool(torch.isfinite(out).all()))
    self.assertTrue(bool(torch.isfinite(dx).all()))
    self.assertTrue(bool(torch.isfinite(dscores).all()))
    self.assertLessEqual(_relative_l2_error(out, out_ref), 1e-2)
    self.assertLessEqual(_relative_l2_error(dx, dx_ref), 1e-2)
    self.assertLessEqual(_relative_l2_error(dscores, dscores_ref), 1e-2)

    # 2) Unweighted roe_unsort_reduce (4-buffer ring without weights + NaN tail).
    x_u_ref = x_ref.detach().clone().requires_grad_(True)
    out_u_ref = _roe_reference(
        x_u_ref,
        ids_flat_M,
        scores_ref.detach(),
        ep_rank=0,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        weighted=False,
    )
    (dx_u_ref,) = torch.autograd.grad(out_u_ref, (x_u_ref,), grad_out)

    x_u = x_ref.detach().clone().requires_grad_(True)
    gathered_u = ragged_gather_tc.roe_sort_gather(
        x_u,
        token_ids_sorted_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        cap=cap,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    routed_u = torch.cat([gathered_u[:count], nan_tail], dim=0)
    out_u = ragged_gather_tc.roe_unsort_reduce(
        routed_u,
        token_ids_sorted_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    (dx_u,) = torch.autograd.grad(out_u, (x_u,), grad_out)
    self.assertTrue(bool(torch.isfinite(out_u).all()))
    self.assertTrue(bool(torch.isfinite(dx_u).all()))
    self.assertLessEqual(_relative_l2_error(out_u, out_u_ref), 1e-2)
    self.assertLessEqual(_relative_l2_error(dx_u, dx_u_ref), 1e-2)

    # 3) Exact count == cap with non-multiple rem (count % 128 != 0) hits the
    # last-block `step_idx == num_blocks - 1` remainder branch in ragged_gather_tc.
    self.assertNotEqual(count % gather_block_size, 0)
    (
        _,
        tok_exact,
        _,
        sc_exact,
        sr_exact,
        tk_exact,
        blk_exact,
    ) = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=count,
        reduce_block_size=reduce_block_size,
    )
    gathered_exact = ragged_gather_tc.roe_sort_gather(
        x_ref.detach(),
        tok_exact,
        sc_exact,
        sr_exact,
        tk_exact,
        blk_exact,
        cap=count,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    torch.testing.assert_close(
        gathered_exact, gathered_RD.detach()[:count], rtol=0, atol=0
    )

  def test_window_routing_matches_full_index_tables(self):
    """Window routing gives the full-M index tables' results bit for bit.

    Before window routing, the gather and reduce read `M`-row token ids at the
    rank's global `start`, and the slot-order window was a `cap`-row index
    gather. Window routing passes `[cap]` tables with `start == 0` instead.
    For a window in the middle of the sorted slots, one past their end (on
    the 3D gather path), a capped rank (count == cap, routes past the cap
    dropped) and an empty rank whose window holds another rank's slots, the
    gather, weighted combine and unweighted reduce, forward and backward, must
    match the full-M tables exactly, and the FP32 reference within tolerance.
    """
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(11)
    rng = np.random.default_rng(11)
    num_experts, ep_size, top_k = 16, 4, 4
    e_local = num_experts // ep_size
    gather_block_size = reduce_block_size = 128

    def random_ids(num_tokens: int, experts: np.ndarray) -> np.ndarray:
      return np.stack(
          [rng.choice(experts, top_k, replace=False) for _ in range(num_tokens)]
      ).astype(np.int32)

    experts = np.arange(num_experts)
    rank2_experts = np.arange(2 * e_local, 3 * e_local, dtype=np.int32)
    # (name, [G, top_k] expert ids, rank, cap, hidden size)
    cases = [
        # start ~ 640 and start + cap < M = 2560.
        ("mid_buffer", random_ids(640, experts), 1, 1024, 256),
        # The last rank: start + cap > M. cap % 16 != 0 takes the 3D gather.
        ("past_end_3d_gather", random_ids(320, experts), ep_size - 1, 950, 256),
        # 1,024 routes to rank 2 from the first 256 tokens alone: capped.
        (
            "capped",
            np.concatenate(
                [np.tile(rank2_experts, (256, 1)), random_ids(256, experts)]
            ),
            2,
            1024,
            512,
        ),
        # No route to rank 0: start == 0, count == 0, and its window holds
        # rank 1's slots.
        ("empty", random_ids(320, experts[e_local:]), 0, 1024, 256),
    ]
    kernel_kwargs = dict(
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )

    def run(tables, x, scores, grad_out, *, cap, weighted):
      token_ids, window_slot_order, start_count, src_rows, tokens, blocks = (
          tables
      )
      g_tokens = x.shape[0]
      x_in = x.clone().requires_grad_(True)
      scores_in = scores.clone().requires_grad_(True)
      gathered = ragged_gather_tc.roe_sort_gather(
          x_in,
          token_ids,
          start_count,
          src_rows,
          tokens,
          blocks,
          cap=cap,
          top_k=top_k,
          **kernel_kwargs,
      )
      routed = gathered * 2.0
      if weighted:
        out = ragged_gather_tc.roe_unsort_combine(
            routed,
            scores_in,
            token_ids,
            window_slot_order,
            start_count,
            src_rows,
            tokens,
            blocks,
            num_out_tokens=g_tokens,
            top_k=top_k,
            **kernel_kwargs,
        )
        grads = torch.autograd.grad(out, (x_in, scores_in), grad_out)
      else:
        out = ragged_gather_tc.roe_unsort_reduce(
            routed,
            token_ids,
            start_count,
            src_rows,
            tokens,
            blocks,
            num_out_tokens=g_tokens,
            top_k=top_k,
            **kernel_kwargs,
        )
        grads = torch.autograd.grad(out, (x_in,), grad_out)
      return gathered.detach(), out.detach(), grads

    for name, ids_GK, rank, cap, d_dim in cases:
      with self.subTest(case=name):
        g_tokens = ids_GK.shape[0]
        ids_np = ids_GK.reshape(-1)
        ids_flat_M = torch.from_numpy(ids_np).to(dev)
        (
            _,
            token_ids_w,
            window_w,
            start_count_w,
            src_rows_w,
            tokens_w,
            blocks_w,
        ) = ragged_gather_tc.roe_compute_routing(
            ids_flat_M,
            torch.tensor([rank], device=dev, dtype=torch.int32),
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=g_tokens,
            cap=cap,
            reduce_block_size=reduce_block_size,
        )
        full_np, start, count = _full_index_routing_tables(
            ids_np,
            ep_rank=rank,
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=g_tokens,
            cap=cap,
            reduce_block_size=reduce_block_size,
        )
        routed_to_rank = int(
            ((ids_np >= rank * e_local) & (ids_np < (rank + 1) * e_local)).sum()
        )
        # The cases cover what they claim.
        if name == "mid_buffer":
          self.assertLess(start + cap, ids_np.size)
        elif name == "past_end_3d_gather":
          self.assertGreater(start + cap, ids_np.size)
          self.assertFalse(ragged_gather_tc.roe_gather_out_2d(cap, 2, False))
        elif name == "capped":
          self.assertGreater(routed_to_rank, cap)
          self.assertEqual(count, cap)
        else:
          self.assertEqual((start, count), (0, 0))
        self.assertEqual(start_count_w.cpu().tolist(), [0, count])
        self.assertEqual(tuple(token_ids_w.shape), (cap,))
        np.testing.assert_array_equal(
            window_w.cpu().numpy()[:count], full_np[1][:count]
        )
        tables_w = (
            token_ids_w,
            window_w,
            start_count_w,
            src_rows_w,
            tokens_w,
            blocks_w,
        )
        tables_full = tuple(torch.from_numpy(t).to(dev) for t in full_np)

        # Routes past the cap are dropped in sorted-slot order: the
        # reference sees only this rank's first `count` sorted slots.
        ids_kept = ids_np.copy()
        slot_order_M = np.argsort(ids_np, kind="stable")
        ids_kept[slot_order_M[start + count : start + routed_to_rank]] = -1
        x = (
            torch.randn(g_tokens, d_dim, device=dev, dtype=torch.bfloat16)
            * 0.25
        )
        scores = 0.1 + torch.rand(
            g_tokens * top_k, device=dev, dtype=torch.float32
        )
        grad_out = (
            torch.randn(g_tokens, d_dim, device=dev, dtype=torch.bfloat16)
            * 0.25
        )
        for weighted in (True, False):
          with self.subTest(weighted=weighted):
            gathered_w, out_w, grads_w = run(
                tables_w, x, scores, grad_out, cap=cap, weighted=weighted
            )
            gathered_f, out_f, grads_f = run(
                tables_full, x, scores, grad_out, cap=cap, weighted=weighted
            )
            torch.testing.assert_close(
                gathered_w[:count], gathered_f[:count], rtol=0, atol=0
            )
            torch.testing.assert_close(out_w, out_f, rtol=0, atol=0)
            for g_w, g_f in zip(grads_w, grads_f, strict=True):
              torch.testing.assert_close(g_w, g_f, rtol=0, atol=0)
            self.assertTrue(bool(torch.isfinite(out_w).all()))
            for g_w in grads_w:
              self.assertTrue(bool(torch.isfinite(g_w).all()))
            if count == 0:
              # Nothing is routed here, so everything is exactly zero (and the
              # reference below would have no gradient to compare).
              self.assertTrue(bool((out_w == 0).all()))
              for g_w in grads_w:
                self.assertTrue(bool((g_w == 0).all()))
              continue

            # The FP32 reference loops over slots, so it runs on the CPU.
            x_ref = x.detach().cpu().requires_grad_(True)
            scores_ref = scores.detach().cpu().requires_grad_(True)
            out_ref = _roe_reference(
                x_ref * 2.0,
                torch.from_numpy(ids_kept),
                scores_ref,
                ep_rank=rank,
                num_experts=num_experts,
                ep_size=ep_size,
                top_k=top_k,
                weighted=weighted,
            )
            ref_inputs = (x_ref, scores_ref) if weighted else (x_ref,)
            grads_ref = torch.autograd.grad(
                out_ref, ref_inputs, grad_out.cpu()
            )
            self.assertLessEqual(_relative_l2_error(out_w.cpu(), out_ref), 1e-2)
            for g_w, g_ref in zip(grads_w, grads_ref, strict=True):
              self.assertLessEqual(_relative_l2_error(g_w.cpu(), g_ref), 1e-2)

  def test_pallas_scale_and_dscore_full_and_partial_blocks_mask_tail_nans(self):
    """Exercises Pallas _ragged_scale_and_dscore_tc _full_block + _partial_block."""
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(7)

    # cap = 2048 (multiple of 1024) enables the Pallas _scale_dscore_kernel.
    # Route exactly 1337 slots to rank 0 so block 0 (0..1024) runs _full_block
    # and block 1 (1024..1337) runs _partial_block with NaNs in [1337:2048).
    cap = 2048
    num_out_tokens = 512
    top_k = 4
    num_experts = 8
    ep_size = 2
    d_dim = 256
    target_count = 1337

    M = num_out_tokens * top_k  # 2048
    ids_np = np.full(M, 4, dtype=np.int32)  # rank 1 expert
    ids_np[:target_count] = np.arange(target_count, dtype=np.int32) % 4
    # Permute within each token's top_k=4 so no token has duplicate expert IDs
    # if we construct per-token distinct choices: 334 tokens get 4 local experts
    # (1336) and token 334 gets 1 local + 3 remote experts (total = 1337).
    ids_grid = np.zeros((num_out_tokens, top_k), dtype=np.int32)
    ids_grid[:334] = np.array([0, 1, 2, 3], dtype=np.int32)
    ids_grid[334] = np.array([0, 4, 5, 6], dtype=np.int32)
    ids_grid[335:] = np.array([4, 5, 6, 7], dtype=np.int32)
    del ids_np
    ids_flat_M = torch.tensor(
        ids_grid.reshape(-1), device=dev, dtype=torch.int32
    )
    ep_rank_1 = torch.zeros((1,), device=dev, dtype=torch.int32)

    (
        _,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=896,
    )
    self.assertEqual(int(start_count_2[1].item()), target_count)

    valid_routed = (
        torch.randn(target_count, d_dim, device=dev, dtype=torch.bfloat16) * 0.3
    )
    nan_tail = torch.full(
        (cap - target_count, d_dim),
        float("nan"),
        device=dev,
        dtype=torch.bfloat16,
    )
    routed = torch.cat([valid_routed, nan_tail], dim=0).requires_grad_()
    routed_clean = torch.cat(
        [valid_routed, torch.zeros_like(nan_tail)], dim=0
    ).requires_grad_()

    scores = (
        0.1 + torch.rand(M, device=dev, dtype=torch.float32)
    ).requires_grad_()
    scores_ref = scores.detach().clone().requires_grad_(True)
    grad_out = (
        torch.randn(num_out_tokens, d_dim, device=dev, dtype=torch.bfloat16)
        * 0.3
    )

    out = ragged_gather_tc.roe_unsort_combine(
        routed,
        scores,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        zero_pad_tail=False,
    )
    drouted, dscores = torch.autograd.grad(out, (routed, scores), grad_out)

    # Compare against zero_pad_tail=True (pure-JAX reference branch in
    # _ragged_scale_and_dscore_tc) on zero-padded clean inputs.
    out_ref = ragged_gather_tc.roe_unsort_combine(
        routed_clean,
        scores_ref,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        zero_pad_tail=True,
    )
    drouted_ref, dscores_ref = torch.autograd.grad(
        out_ref, (routed_clean, scores_ref), grad_out
    )

    self.assertTrue(bool(torch.isfinite(out).all()))
    self.assertTrue(bool(torch.isfinite(drouted[:target_count]).all()))
    self.assertTrue(bool(torch.isfinite(dscores).all()))
    torch.testing.assert_close(out, out_ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        drouted[:target_count], drouted_ref[:target_count], rtol=1e-3, atol=1e-3
    )
    self.assertLessEqual(_relative_l2_error(dscores, dscores_ref), 1e-4)

  def test_roe_gather_row_scales_parity_nan_masking_and_fx_trace(self):
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(99)

    M = 64
    cap = 128
    count = 37
    perm = torch.randperm(M, device=dev, dtype=torch.int32)
    window_slot_order_cap = torch.zeros(cap, device=dev, dtype=torch.int32)
    window_slot_order_cap[:count] = perm[:count]
    start_count_2 = torch.tensor([0, count], device=dev, dtype=torch.int32)

    for score_dtype in (torch.float32, torch.bfloat16):
      with self.subTest(score_dtype=score_dtype):
        scores = (
            0.2 + torch.rand(M, device=dev, dtype=score_dtype)
        ).requires_grad_()
        scores_ref = scores.detach().clone().requires_grad_(True)

        row_scales = ragged_gather_tc.roe_gather_row_scales(
            scores, window_slot_order_cap, start_count_2
        )
        self.assertEqual(row_scales.dtype, torch.float32)
        self.assertEqual(row_scales.shape, (cap,))

        valid_mask = torch.arange(cap, device=dev) < count
        expected_scales = torch.where(
            valid_mask,
            scores_ref.float().index_select(0, window_slot_order_cap.long()),
            torch.zeros((), device=dev, dtype=torch.float32),
        )
        torch.testing.assert_close(row_scales, expected_scales, rtol=0, atol=0)

        grad_valid = torch.randn(count, device=dev, dtype=torch.float32)
        grad_with_nan = torch.cat(
            [
                grad_valid,
                torch.full(
                    (cap - count,),
                    float("nan"),
                    device=dev,
                    dtype=torch.float32,
                ),
            ],
            dim=0,
        )
        grad_clean = torch.cat(
            [
                grad_valid,
                torch.zeros(cap - count, device=dev, dtype=torch.float32),
            ],
            dim=0,
        )
        (dscores,) = torch.autograd.grad(row_scales, (scores,), grad_with_nan)
        (dscores_ref,) = torch.autograd.grad(
            expected_scales, (scores_ref,), grad_clean
        )
        self.assertEqual(dscores.dtype, score_dtype)
        self.assertTrue(bool(torch.isfinite(dscores).all()))
        torch.testing.assert_close(dscores, dscores_ref, rtol=0, atol=0)

    # Zero valid rows (count == 0).
    zero_sc = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    scores_z = torch.ones(
        M, device=dev, dtype=torch.float32, requires_grad=True
    )
    scales_z = ragged_gather_tc.roe_gather_row_scales(
        scores_z, window_slot_order_cap, zero_sc
    )
    (dscores_z,) = torch.autograd.grad(
        scales_z,
        (scores_z,),
        torch.full((cap,), float("nan"), device=dev, dtype=torch.float32),
    )
    torch.testing.assert_close(
        scales_z, torch.zeros_like(scales_z), rtol=0, atol=0
    )
    torch.testing.assert_close(
        dscores_z, torch.zeros_like(dscores_z), rtol=0, atol=0
    )

    # Verify make_fx fake-tensor trace lowers cleanly with zero index_add ops.
    def _step(s, w, sc):
      r = ragged_gather_tc.roe_gather_row_scales(s, w, sc)
      (ds,) = torch.autograd.grad(r.sum(), (s,))
      return r, ds

    gm = make_fx(_step, tracing_mode="fake")(
        scores_z, window_slot_order_cap, start_count_2
    )
    op_names = [
        str(n.target) for n in gm.graph.nodes if n.op == "call_function"
    ]
    self.assertFalse(any("index_add" in name for name in op_names))
    self.assertFalse(any("local_scalar_dense" in name for name in op_names))

  @parameterized.parameters(
      dict(cap_factor=1.5, rank=0, scores_dtype=torch.float32),
      dict(cap_factor=0.6, rank=1, scores_dtype=torch.float32),  # capped
      dict(cap_factor=1.5, rank=0, scores_dtype=torch.bfloat16),
      dict(cap_factor=0.6, rank=1, scores_dtype=torch.bfloat16),  # capped
  )
  def test_roe_row_scales_from_window_matches_gather(
      self, cap_factor, rank, scores_dtype
  ):
    """``roe_sorted_row_scales`` on vs off: same tables, scales and grads.

    Bitwise: the sort moves the score values without arithmetic (BF16 scores
    widen to FP32 exactly), and both backwards are ``_roe_row_scale_bwd``
    cast back to the scores dtype.
    """
    self._require_tpu()
    dev = self.accelerator_device
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 256
    rng = np.random.default_rng(20 + rank)
    ids = torch.from_numpy(
        _make_ids(rng, g_tokens, num_experts, top_k).reshape(-1)
    ).to(dev)
    scores = torch.from_numpy(
        rng.random(g_tokens * top_k).astype(np.float32)
    ).to(dev, scores_dtype)
    cap = int(np.ceil(cap_factor * g_tokens * top_k / ep_size / 8) * 8)
    kw = dict(
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap,
        reduce_block_size=48,
    )
    ep_rank_1 = torch.tensor([rank], device=dev, dtype=torch.int32)
    base = ragged_gather_tc.roe_compute_routing(ids, ep_rank_1, **kw)
    with_scores = ragged_gather_tc.roe_compute_routing(
        ids, ep_rank_1, scores_flat_M=scores, **kw
    )
    self.assertLen(with_scores, 8)
    for a, b in zip(base, with_scores[:7]):
      torch.testing.assert_close(b, a, rtol=0, atol=0)
    window_slot_order_cap, start_count_2 = base[2], base[3]

    grad_R = torch.randn(cap, device=dev, dtype=torch.float32)
    scores_off = scores.clone().requires_grad_()
    scales_off = ragged_gather_tc.roe_gather_row_scales(
        scores_off, window_slot_order_cap, start_count_2
    )
    (dscores_off,) = torch.autograd.grad(scales_off, (scores_off,), grad_R)
    scores_on = scores.clone().requires_grad_()
    scales_on = ragged_gather_tc.roe_row_scales_from_window(
        scores_on, with_scores[7], window_slot_order_cap, start_count_2
    )
    (dscores_on,) = torch.autograd.grad(scales_on, (scores_on,), grad_R)
    torch.testing.assert_close(scales_on, scales_off, rtol=0, atol=0)
    torch.testing.assert_close(dscores_on, dscores_off, rtol=0, atol=0)
    self.assertEqual(dscores_on.dtype, scores_dtype)

  def test_packed_row_tile_and_2d_gather_selection(self):
    self.assertEqual(ragged_gather_tc._packed_row_tile(4), 8)
    self.assertEqual(ragged_gather_tc._packed_row_tile(2), 16)
    self.assertEqual(ragged_gather_tc._packed_row_tile(1), 32)

    # The 2D store needs cap to be a multiple of the dtype's row tile, and a
    # zero-padded tail keeps the 3D gather.
    self.assertTrue(ragged_gather_tc.roe_gather_out_2d(1024, 2, False))
    self.assertFalse(ragged_gather_tc.roe_gather_out_2d(1024, 2, True))
    self.assertFalse(ragged_gather_tc.roe_gather_out_2d(1000, 2, False))
    self.assertTrue(ragged_gather_tc.roe_gather_out_2d(1000, 4, False))
    self.assertFalse(ragged_gather_tc.roe_gather_out_2d(8, 2, False))

    # The 2D gather stages each block twice in VMEM, so it fits fewer rows per
    # block, and its block stays a multiple of the row tile.
    for hidden_dim in (4096, 16384, 65536):
      for itemsize in (4, 2):
        with self.subTest(hidden_dim=hidden_dim, itemsize=itemsize):
          block_3d = ragged_gather_tc.safe_gather_block_size(
              hidden_dim, itemsize, 1024
          )
          block_2d = ragged_gather_tc.safe_gather_block_size(
              hidden_dim, itemsize, 1024, out_2d=True
          )
          self.assertLessEqual(block_2d, block_3d)
          self.assertEqual(
              block_2d % ragged_gather_tc._packed_row_tile(itemsize), 0
          )

  @parameterized.parameters(False, True)
  def test_roe_gather_keeps_float8_rows_bit_exact(self, zero_pad_tail):
    """e4m3 token rows gather as ``float8_e4m3fn``, bit-equal to the int8 path.

    ``cap = 1024`` with ``zero_pad_tail=False`` takes the 2D store, which
    repacks 1-byte floats as their int8 bits in VMEM; ``zero_pad_tail=True``
    keeps the DMA-only 3D gather and zero-fills the tail in XLA.
    """
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(6)
    num_experts, ep_size, top_k, num_out_tokens, d_dim = 8, 2, 4, 320, 256
    ids_list = []
    for t in range(num_out_tokens):
      if t % 3 == 0:
        ids_list.append([0, 1, 2, 3])
      elif t % 3 == 1:
        ids_list.append([0, 2, 4, 6])
      else:
        ids_list.append([1, 3, 5, 7])
    ids_flat_M = torch.tensor(ids_list, device=dev, dtype=torch.int32).reshape(
        -1
    )
    ep_rank_1 = torch.zeros((1,), device=dev, dtype=torch.int32)
    cap = 1024
    self.assertEqual(
        ragged_gather_tc.roe_gather_out_2d(cap, 1, zero_pad_tail),
        not zero_pad_tail,
    )
    (_, token_ids_sorted_cap, _, start_count_2, *_) = (
        ragged_gather_tc.roe_compute_routing(
            ids_flat_M,
            ep_rank_1,
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=num_out_tokens,
            cap=cap,
            reduce_block_size=128,
        )
    )
    start = int(start_count_2[0].item())
    count = int(start_count_2[1].item())
    sorted_tokens = token_ids_sorted_cap[start : start + count].long().cpu()
    block = ragged_gather_tc.safe_gather_block_size(
        d_dim,
        1,
        128,
        out_2d=ragged_gather_tc.roe_gather_out_2d(cap, 1, zero_pad_tail),
    )
    x_q = (torch.randn(num_out_tokens, d_dim) * 4).to(torch.float8_e4m3fn)

    def gather(x):
      return ragged_gather_tc._roe_gather_fwd(
          x.to(dev), token_ids_sorted_cap, start_count_2, cap, block,
          zero_pad_tail,
      ).cpu()

    got = gather(x_q)
    self.assertEqual(got.dtype, torch.float8_e4m3fn)
    got_bits = got.view(torch.uint8)
    want_bits = x_q.view(torch.uint8)[sorted_tokens]
    torch.testing.assert_close(got_bits[:count], want_bits, rtol=0, atol=0)
    # The same bytes as gathering their int8 bitcast.
    i8_bits = gather(x_q.view(torch.int8)).view(torch.uint8)
    torch.testing.assert_close(got_bits[:count], i8_bits[:count], rtol=0, atol=0)
    tail_end = cap if zero_pad_tail else -(-count // block) * block
    self.assertTrue(bool((got_bits[count:tail_end] == 0).all()))

  def test_2d_gather_path_matches_reference_and_ignores_tail_rows(self):
    """cap = 1024 takes the 2D gathers and the valid-prefix 2D -> 3D repack."""
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(5)

    num_experts = 8
    ep_size = 2
    top_k = 4
    num_out_tokens = 320
    d_dim = 256
    gather_block_size = 128
    reduce_block_size = 128
    ids_list = []
    for t in range(num_out_tokens):
      if t % 3 == 0:
        ids_list.append([0, 1, 2, 3])
      elif t % 3 == 1:
        ids_list.append([0, 2, 4, 6])
      else:
        ids_list.append([1, 3, 5, 7])
    ids_flat_M = torch.tensor(ids_list, device=dev, dtype=torch.int32).reshape(
        -1
    )
    ep_rank_1 = torch.zeros((1,), device=dev, dtype=torch.int32)

    # cap = 1024 is a multiple of the bf16 row tile (2D gathers) and of the
    # 512-row repack block. count = 854 ends inside a gather block, inside a
    # row tile of that block.
    cap = 1024
    self.assertTrue(ragged_gather_tc.roe_gather_out_2d(cap, 2, False))
    (
        _,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=reduce_block_size,
    )
    start = int(start_count_2[0].item())
    count = int(start_count_2[1].item())
    self.assertEqual(count, 854)
    self.assertNotEqual(count % 16, 0)
    sorted_tokens = token_ids_sorted_cap[start : start + count].long()

    x = (
        torch.randn(num_out_tokens, d_dim, device=dev, dtype=torch.bfloat16)
        * 0.25
    )
    gather_kwargs = dict(
        cap=cap,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    routing = (token_ids_sorted_cap, start_count_2, src_rows, tokens, blocks)
    nan_tail = torch.full(
        (cap - count, d_dim), float("nan"), device=dev, dtype=torch.bfloat16
    )

    # 1) Gather: the routed rows are exact copies, the same as the 3D gather
    # (zero_pad_tail=True keeps the 3D path), and the rest of the last gather
    # block is zero.
    x_2d = x.clone().requires_grad_(True)
    gathered_2d = ragged_gather_tc.roe_sort_gather(
        x_2d, *routing, **gather_kwargs
    )
    gathered_3d = ragged_gather_tc.roe_sort_gather(
        x, *routing, zero_pad_tail=True, **gather_kwargs
    )
    torch.testing.assert_close(
        gathered_2d[:count], x[sorted_tokens], rtol=0, atol=0
    )
    torch.testing.assert_close(
        gathered_2d[:count], gathered_3d[:count], rtol=0, atol=0
    )
    block_end = -(-count // gather_block_size) * gather_block_size
    self.assertTrue(bool((gathered_2d[count:block_end] == 0).all()))

    # 2) Gather backward repacks only the valid prefix: NaN gradient rows past
    # count must not reach the input gradient.
    grad_valid = (
        torch.randn(count, d_dim, device=dev, dtype=torch.bfloat16) * 0.25
    )
    (dx_2d,) = torch.autograd.grad(
        gathered_2d, (x_2d,), torch.cat([grad_valid, nan_tail], dim=0)
    )
    dx_expected = torch.zeros(
        num_out_tokens, d_dim, device=dev, dtype=torch.float32
    ).index_add_(0, sorted_tokens, grad_valid.float())
    self.assertTrue(bool(torch.isfinite(dx_2d).all()))
    self.assertLessEqual(_relative_l2_error(dx_2d, dx_expected), 1e-2)

    # 3) Combine (valid-prefix repack forward, 2D gather backward) and the
    # unweighted reduce, with NaN rows past count, against the FP32 reference.
    scores = 0.1 + torch.rand(
        num_out_tokens * top_k, device=dev, dtype=torch.float32
    )
    grad_out = (
        torch.randn(num_out_tokens, d_dim, device=dev, dtype=torch.bfloat16)
        * 0.25
    )
    for weighted in (True, False):
      with self.subTest(weighted=weighted):
        x_ref = x.clone().requires_grad_(True)
        scores_ref = scores.clone().requires_grad_(True)
        out_ref = _roe_reference(
            x_ref,
            ids_flat_M,
            scores_ref,
            ep_rank=0,
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            weighted=weighted,
        )
        x_k = x.clone().requires_grad_(True)
        scores_k = scores.clone().requires_grad_(True)
        gathered = ragged_gather_tc.roe_sort_gather(
            x_k, *routing, **gather_kwargs
        )
        routed = torch.cat([gathered[:count], nan_tail], dim=0)
        if weighted:
          out = ragged_gather_tc.roe_unsort_combine(
              routed,
              scores_k,
              token_ids_sorted_cap,
              window_slot_order_cap,
              start_count_2,
              src_rows,
              tokens,
              blocks,
              num_out_tokens=num_out_tokens,
              top_k=top_k,
              gather_block_size=gather_block_size,
              reduce_block_size=reduce_block_size,
          )
          dx, dscores = torch.autograd.grad(out, (x_k, scores_k), grad_out)
          dx_ref, dscores_ref = torch.autograd.grad(
              out_ref, (x_ref, scores_ref), grad_out
          )
          self.assertTrue(bool(torch.isfinite(dscores).all()))
          self.assertLessEqual(
              _relative_l2_error(dscores, dscores_ref), 1e-2
          )
        else:
          out = ragged_gather_tc.roe_unsort_reduce(
              routed,
              token_ids_sorted_cap,
              start_count_2,
              src_rows,
              tokens,
              blocks,
              num_out_tokens=num_out_tokens,
              top_k=top_k,
              gather_block_size=gather_block_size,
              reduce_block_size=reduce_block_size,
          )
          (dx,) = torch.autograd.grad(out, (x_k,), grad_out)
          (dx_ref,) = torch.autograd.grad(out_ref, (x_ref,), grad_out)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(bool(torch.isfinite(dx).all()))
        self.assertLessEqual(_relative_l2_error(out, out_ref), 1e-2)
        self.assertLessEqual(_relative_l2_error(dx, dx_ref), 1e-2)

  # BF16 D = 2048 (16 rows of 128) and FP32 D = 1024 (8 rows of 128) are each
  # one whole packed row tile, so automatic `roe_3d_tokens` sends them to 3D;
  # BF16 D = 256 resolves to 2D. At block 128 the 4-buffer reduce ring holds
  # 4 * 128 * 4 KiB = 2 MiB of VMEM for both 3D shapes, well under every
  # generation's limit, and the gather clamps its own block.
  @parameterized.parameters(
      (256, torch.bfloat16, False),
      (2048, torch.bfloat16, True),
      (1024, torch.float32, True),
  )
  def test_3d_token_layout_matches_2d_bit_exactly(self, d_dim, dtype, auto_3d):
    """`[G, D // 128, 128]` token inputs/outputs give the 2D results exactly."""
    self.assertEqual(
        ragged_gather_tc.roe_3d_tokens_unpadded(
            d_dim, torch.empty((), dtype=dtype).element_size()
        ),
        auto_3d,
    )
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(7)
    num_experts, ep_size, top_k = 8, 2, 4
    num_out_tokens, cap = 320, 1024
    gather_block_size = reduce_block_size = 128
    ids_flat_M = torch.randint(
        0, num_experts, (num_out_tokens * top_k,), device=dev, dtype=torch.int32
    )
    ep_rank_1 = torch.zeros((1,), device=dev, dtype=torch.int32)
    (
        _,
        token_ids_sorted_cap,
        window_slot_order_cap,
        start_count_2,
        src_rows,
        tokens,
        blocks,
    ) = ragged_gather_tc.roe_compute_routing(
        ids_flat_M,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=reduce_block_size,
    )
    routing = (token_ids_sorted_cap, start_count_2, src_rows, tokens, blocks)
    kwargs = dict(
        num_out_tokens=num_out_tokens,
        top_k=top_k,
        gather_block_size=gather_block_size,
        reduce_block_size=reduce_block_size,
    )
    x = torch.randn(num_out_tokens, d_dim, device=dev, dtype=dtype)
    scores = 0.1 + torch.rand(
        num_out_tokens * top_k, device=dev, dtype=torch.float32
    )
    grad_out = torch.randn(num_out_tokens, d_dim, device=dev, dtype=dtype)

    def run(three_d: bool, weighted: bool):
      x_in = x.clone()
      if three_d:
        x_in = x_in.reshape(num_out_tokens, d_dim // 128, 128)
      x_in.requires_grad_(True)
      scores_in = scores.clone().requires_grad_(True)
      routed = ragged_gather_tc.roe_sort_gather(
          x_in,
          *routing,
          cap=cap,
          top_k=top_k,
          gather_block_size=gather_block_size,
          reduce_block_size=reduce_block_size,
      )
      routed = routed * 2.0
      if weighted:
        out = ragged_gather_tc.roe_unsort_combine(
            routed,
            scores_in,
            token_ids_sorted_cap,
            window_slot_order_cap,
            *routing[1:],
            out_3d=three_d,
            **kwargs,
        )
      else:
        out = ragged_gather_tc.roe_unsort_reduce(
            routed, *routing, out_3d=three_d, **kwargs
        )
      if three_d:
        self.assertEqual(tuple(out.shape), (num_out_tokens, d_dim // 128, 128))
      out = out.reshape(num_out_tokens, d_dim)
      inputs = (x_in, scores_in) if weighted else (x_in,)
      grads = torch.autograd.grad(out, inputs, grad_out)
      return out, [g.reshape(g.shape[0], -1) for g in grads]

    for weighted in (False, True):
      with self.subTest(weighted=weighted):
        out_2d, grads_2d = run(False, weighted)
        out_3d, grads_3d = run(True, weighted)
        torch.testing.assert_close(out_3d, out_2d, rtol=0, atol=0)
        for g3, g2 in zip(grads_3d, grads_2d):
          torch.testing.assert_close(g3, g2, rtol=0, atol=0)

  def test_roe_kernels_exclude_padding_sentinel(self):
    """Padded sentinel ids (E + 1) do not affect RoE kernel outputs or grads."""
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(13)

    num_experts = 8
    ep_size = 2
    top_k = 4
    d_dim = 256
    gather_block_size = 128
    reduce_block_size = 128
    sentinel_id = num_experts + 1
    # Use the last EP rank (experts 4..7) so padding sentinels sit immediately
    # after this rank's local expert slots in sorted order.
    ep_rank = ep_size - 1
    ep_rank_1 = torch.tensor([ep_rank], device=dev, dtype=torch.int32)
    e_local = num_experts // ep_size
    lo = ep_rank * e_local
    hi = lo + e_local

    def _run_step(
        x_in: torch.Tensor,
        ids_in: torch.Tensor,
        scores_in: torch.Tensor,
        grad_out_in: torch.Tensor,
        *,
        cap: int,
        use_row_scales: bool,
    ):
      num_out_tokens = x_in.shape[0]
      (
          local_group_sizes_e,
          token_ids_sorted_cap,
          window_slot_order_cap,
          start_count_2,
          src_rows,
          tokens,
          blocks,
      ) = ragged_gather_tc.roe_compute_routing(
          ids_in,
          ep_rank_1,
          num_experts=num_experts,
          ep_size=ep_size,
          top_k=top_k,
          num_out_tokens=num_out_tokens,
          cap=cap,
          reduce_block_size=reduce_block_size,
      )
      x_leaf = x_in.detach().clone().requires_grad_(True)
      scores_leaf = scores_in.detach().clone().requires_grad_(True)
      routed = ragged_gather_tc.roe_sort_gather(
          x_leaf,
          token_ids_sorted_cap,
          start_count_2,
          src_rows,
          tokens,
          blocks,
          cap=cap,
          top_k=top_k,
          gather_block_size=gather_block_size,
          reduce_block_size=reduce_block_size,
      )
      routed = routed * 1.5
      if use_row_scales:
        row_scales = ragged_gather_tc.roe_gather_row_scales(
            scores_leaf, window_slot_order_cap, start_count_2
        )
        routed = (routed.float() * row_scales.unsqueeze(-1)).to(routed.dtype)
        out = ragged_gather_tc.roe_unsort_reduce(
            routed,
            token_ids_sorted_cap,
            start_count_2,
            src_rows,
            tokens,
            blocks,
            num_out_tokens=num_out_tokens,
            top_k=top_k,
            gather_block_size=gather_block_size,
            reduce_block_size=reduce_block_size,
        )
      else:
        out = ragged_gather_tc.roe_unsort_combine(
            routed,
            scores_leaf,
            token_ids_sorted_cap,
            window_slot_order_cap,
            start_count_2,
            src_rows,
            tokens,
            blocks,
            num_out_tokens=num_out_tokens,
            top_k=top_k,
            gather_block_size=gather_block_size,
            reduce_block_size=reduce_block_size,
        )
      dx, dscores = torch.autograd.grad(out, (x_leaf, scores_leaf), grad_out_in)
      return local_group_sizes_e, start_count_2, out, dx, dscores

    total_tokens = 192
    # Three regimes: uncapped (cap fits real routes, but not real + padded),
    # capped (cap < real local routes), and all_padded (0 real routes).
    cases = (
        ("uncapped", 128, 384),
        ("capped", 128, 160),
        ("all_padded", 0, 256),
    )
    rng = np.random.default_rng(17)
    for case_name, real_tokens, cap in cases:
      pad_tokens = total_tokens - real_tokens
      real_slots = real_tokens * top_k
      if real_tokens > 0:
        real_ids_np = _make_ids(rng, real_tokens, num_experts, top_k).reshape(
            -1
        )
        ids_real = torch.tensor(real_ids_np, device=dev, dtype=torch.int32)
        real_local_count = int(((real_ids_np >= lo) & (real_ids_np < hi)).sum())
        if case_name == "uncapped":
          self.assertLess(real_local_count, cap)
          self.assertGreater(real_local_count + pad_tokens * top_k, cap)
        else:
          self.assertGreater(real_local_count, cap)
        expected_count = min(real_local_count, cap)

        x_real = (
            torch.randn(real_tokens, d_dim, device=dev, dtype=torch.bfloat16)
            * 0.25
        )
        scores_real = 0.1 + torch.rand(
            real_slots, device=dev, dtype=torch.float32
        )
        grad_real = (
            torch.randn(real_tokens, d_dim, device=dev, dtype=torch.bfloat16)
            * 0.25
        )
      else:
        ids_real = torch.empty((0,), device=dev, dtype=torch.int32)
        expected_count = 0
        x_real = torch.empty((0, d_dim), device=dev, dtype=torch.bfloat16)
        scores_real = torch.empty((0,), device=dev, dtype=torch.float32)
        grad_real = torch.empty((0, d_dim), device=dev, dtype=torch.bfloat16)

      ids_pad = torch.full(
          (pad_tokens * top_k,), sentinel_id, device=dev, dtype=torch.int32
      )
      # Large finite values on padded inputs/grads so any leakage is obvious.
      x_pad = torch.full(
          (pad_tokens, d_dim), 1e3, device=dev, dtype=torch.bfloat16
      )
      scores_pad = torch.zeros(
          (pad_tokens * top_k,), device=dev, dtype=torch.float32
      )
      grad_pad = torch.full(
          (pad_tokens, d_dim), -5e2, device=dev, dtype=torch.bfloat16
      )

      ids_full = torch.cat([ids_real, ids_pad], dim=0)
      x_full = torch.cat([x_real, x_pad], dim=0)
      scores_full = torch.cat([scores_real, scores_pad], dim=0)
      grad_full = torch.cat([grad_real, grad_pad], dim=0)

      for use_row_scales in (False, True):
        with self.subTest(case=case_name, use_row_scales=use_row_scales):
          sizes_p, sc2_p, out_p, dx_p, dscores_p = _run_step(
              x_full,
              ids_full,
              scores_full,
              grad_full,
              cap=cap,
              use_row_scales=use_row_scales,
          )
          self.assertEqual(int(sc2_p[0].item()), 0)
          self.assertEqual(int(sc2_p[1].item()), expected_count)
          self.assertTrue(bool(torch.isfinite(out_p).all()))
          self.assertTrue(bool(torch.isfinite(dx_p).all()))
          self.assertTrue(bool(torch.isfinite(dscores_p).all()))

          # Padded rows must produce exact zero outputs and gradients.
          torch.testing.assert_close(
              out_p[real_tokens:],
              torch.zeros_like(out_p[real_tokens:]),
              rtol=0,
              atol=0,
          )
          torch.testing.assert_close(
              dx_p[real_tokens:],
              torch.zeros_like(dx_p[real_tokens:]),
              rtol=0,
              atol=0,
          )
          torch.testing.assert_close(
              dscores_p[real_slots:],
              torch.zeros_like(dscores_p[real_slots:]),
              rtol=0,
              atol=0,
          )

          if real_tokens == 0:
            torch.testing.assert_close(
                sizes_p, torch.zeros_like(sizes_p), rtol=0, atol=0
            )
          else:
            sizes_r, sc2_r, out_r, dx_r, dscores_r = _run_step(
                x_real,
                ids_real,
                scores_real,
                grad_real,
                cap=cap,
                use_row_scales=use_row_scales,
            )
            torch.testing.assert_close(sizes_p, sizes_r, rtol=0, atol=0)
            torch.testing.assert_close(sc2_p, sc2_r, rtol=0, atol=0)
            torch.testing.assert_close(
                out_p[:real_tokens], out_r, rtol=0, atol=0
            )
            torch.testing.assert_close(dx_p[:real_tokens], dx_r, rtol=0, atol=0)
            torch.testing.assert_close(
                dscores_p[:real_slots], dscores_r, rtol=0, atol=0
            )

  def test_presorted_routing_tpu_pallas_matches_full_m(self):
    """End-to-end TPU Pallas ``roe_presort_and_pack_routing`` + ``roe_compute_routing_presorted``."""
    self._require_tpu()
    dev = self.accelerator_device
    torch.manual_seed(11)
    num_experts, ep_size, num_tokens, top_k, d_dim = 512, 16, 128, 10, 512
    cap = 1536
    ids = torch.randint(0, num_experts, (ep_size, num_tokens, top_k), device=dev, dtype=torch.int32)
    scores = torch.randn(ep_size, num_tokens, top_k, device=dev, dtype=torch.float32)
    _, _, _, _, _, _, pad_rows = ragged_gather_tc.presort_routing_layout(
        num_tokens, d_dim, top_k, ep_size, scores.element_size()
    )
    packed = torch.stack(
        [
            ragged_gather_tc.roe_presort_and_pack_routing(
                ids[r],
                scores[r],
                num_experts=num_experts,
                ep_size=ep_size,
                num_pad_rows=pad_rows,
                row_shape=(d_dim // 128, 128),
                dtype=torch.bfloat16,
            )
            for r in range(ep_size)
        ],
        dim=0,
    )
    num_out_tokens = ep_size * (num_tokens + pad_rows)
    ep_rank_1 = torch.tensor([5], device=dev, dtype=torch.int32)
    ref = ragged_gather_tc.roe_compute_routing(
        ids.reshape(-1),
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=256,
        scores_flat_M=scores.reshape(-1),
        rank_pad_rows=pad_rows,
    )
    got = ragged_gather_tc.roe_compute_routing_presorted(
        packed,
        ep_rank_1,
        num_experts=num_experts,
        ep_size=ep_size,
        num_tokens_per_rank=num_tokens,
        top_k=top_k,
        num_out_tokens=num_out_tokens,
        cap=cap,
        reduce_block_size=256,
        rank_pad_rows=pad_rows,
        scores_dtype=scores.dtype,
    )
    count = int(ref[3][1].item())
    self.assertEqual(int(got[3][1].item()), count)
    torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
    torch.testing.assert_close(got[1][:count], ref[1][:count], rtol=0, atol=0)
    torch.testing.assert_close(got[2][:count], ref[2][:count], rtol=0, atol=0)
    torch.testing.assert_close(got[7], ref[7], rtol=0, atol=0)


_BLOCK_FIELDS = ragged_gather_tc._RAGGED_GATHER_REDUCE_TC_BLOCK_FIELDS


def _reduce_with_tables(x, src_rows, tokens, blocks, num_out_tokens, d):
  """Emulates ragged_gather_reduce_tc's block table in numpy (FP32 sums)."""
  out = np.zeros((num_out_tokens, d), np.float32)
  num_blocks = int(blocks[0])
  covered = np.zeros((num_out_tokens,), np.int32)
  for b in range(num_blocks):
    slot_start, num_slots, token_start, num_tokens = (
        int(v)
        for v in blocks[1 + _BLOCK_FIELDS * b : 1 + _BLOCK_FIELDS * (b + 1)]
    )
    covered[token_start : token_start + num_tokens] += 1
    for i in range(slot_start, slot_start + num_slots):
      t = int(tokens[i])
      assert token_start <= t < token_start + num_tokens
      out[t] += x[int(src_rows[i])]
  assert (covered == 1).all(), "every output token is written exactly once"
  return out


def _make_ids(rng, g_tokens, num_experts, top_k):
  return np.stack(
      [rng.choice(num_experts, top_k, replace=False) for _ in range(g_tokens)]
  ).astype(np.int32)


class RoeWindowRoutingTest(parameterized.TestCase):

  @parameterized.parameters(
      dict(cap_factor=1.5, rank=0),
      dict(cap_factor=1.5, rank=3),
      dict(cap_factor=0.6, rank=1),  # capped: count < routed slots
      dict(cap_factor=4.0, rank=2),  # dropless: cap >= M
  )
  def test_window_matches_full(self, cap_factor, rank):
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 256
    block_size, d = 48, 8
    rng = np.random.default_rng(rank)
    ids = jnp.asarray(_make_ids(rng, g_tokens, num_experts, top_k).reshape(-1))
    ep_rank = jnp.asarray([rank], jnp.int32)
    expected_local = g_tokens * top_k // ep_size
    cap = int(np.ceil(cap_factor * expected_local / 8) * 8)
    kw = dict(
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap,
        reduce_block_size=block_size,
    )

    # Full-M reference routing (pre-window behavior).
    sorted_e, slot_order = ragged_gather_tc.packed_stable_sort(
        ids, num_experts - 1
    )
    offs = ragged_gather_tc._sorted_expert_offsets(sorted_e, num_experts)
    e_loc = num_experts // ep_size
    loc = offs[rank * e_loc : (rank + 1) * e_loc + 1]
    start = loc[0]
    clamped = jnp.minimum(loc, start + cap)
    count = int(clamped[-1] - start)
    tok_full = slot_order // top_k
    meta_full = ragged_gather_tc.ragged_gather_reduce_tc_metadata(
        tok_full,
        start,
        count,
        top_k=top_k,
        block_size=block_size,
        num_out_tokens=g_tokens,
    )

    sizes, tok_w, slot_w, sc2, src_w, toks_w, blocks_w = (
        ragged_gather_tc._roe_window_routing_metadata(ids, ep_rank, **kw)
    )
    self.assertEqual(int(sc2[0]), 0)
    self.assertEqual(int(sc2[1]), count)
    np.testing.assert_array_equal(
        np.asarray(sizes), np.diff(np.asarray(clamped))
    )
    self.assertEqual(tok_w.shape, (cap,))
    s = int(start)
    np.testing.assert_array_equal(
        np.asarray(tok_w[:count]), np.asarray(tok_full[s : s + count])
    )
    np.testing.assert_array_equal(
        np.asarray(slot_w[:count]), np.asarray(slot_order[s : s + count])
    )
    # Compacted slots: identical (src row relative to the window, token).
    np.testing.assert_array_equal(
        np.asarray(src_w[:count]), np.asarray(meta_full.src_rows[:count])
    )
    np.testing.assert_array_equal(
        np.asarray(toks_w[:count]), np.asarray(meta_full.tokens[:count])
    )
    nb = int(blocks_w[0])
    self.assertEqual(nb, int(meta_full.blocks[0]))
    np.testing.assert_array_equal(
        np.asarray(blocks_w[: 1 + _BLOCK_FIELDS * nb]),
        np.asarray(meta_full.blocks[: 1 + _BLOCK_FIELDS * nb]),
    )

    # End to end: the reduce tables give the reference combine.
    x = rng.standard_normal((cap, d)).astype(np.float32)
    out = _reduce_with_tables(
        x,
        np.asarray(src_w),
        np.asarray(toks_w),
        np.asarray(blocks_w),
        g_tokens,
        d,
    )
    ref = np.zeros((g_tokens, d), np.float32)
    for i in range(count):
      ref[int(tok_w[i])] += x[i]
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

  @parameterized.parameters(
      dict(cap_factor=0.6, rank=1, skewed=False),  # capped: overflow
      dict(cap_factor=0.25, rank=1, skewed=True),  # several overflow windows
      dict(cap_factor=0.25, rank=3, skewed=True),  # no local routes
      dict(cap_factor=4.0, rank=2, skewed=False),  # dropless: cap >= M
  )
  def test_overflow_variant_matches_window_routing(
      self, cap_factor, rank, skewed
  ):
    """``with_overflow=True`` keeps chunk 0 and adds the tail's tables."""
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 256
    rng = np.random.default_rng(10 + rank)
    ids_np = _make_ids(rng, g_tokens, num_experts, top_k).reshape(-1)
    if skewed:
      ids_np = ids_np % 16  # Only ranks 0 and 1 have local experts.
    ids = jnp.asarray(ids_np)
    ep_rank = jnp.asarray([rank], jnp.int32)
    expected_local = g_tokens * top_k // ep_size
    cap = int(np.ceil(cap_factor * expected_local / 8) * 8)
    kw = dict(
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap,
        reduce_block_size=48,
    )
    base = ragged_gather_tc._roe_window_routing_metadata(ids, ep_rank, **kw)
    full = ragged_gather_tc._roe_window_routing_metadata(
        ids, ep_rank, with_overflow=True, **kw
    )
    self.assertLen(base, 7)
    self.assertLen(full, 10)
    for got, want in zip(full[:7], base):
      np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    slot_order, unclamped_sizes, overflow_sc2 = full[7:]
    key = np.minimum(ids_np, num_experts)
    np.testing.assert_array_equal(
        np.asarray(slot_order), np.argsort(key, kind="stable")
    )
    e_loc = num_experts // ep_size
    local_counts = np.bincount(key, minlength=num_experts + 1)
    local_counts = local_counts[rank * e_loc : (rank + 1) * e_loc]
    np.testing.assert_array_equal(np.asarray(unclamped_sizes), local_counts)
    start = int((key < rank * e_loc).sum())
    total = int(local_counts.sum())
    self.assertEqual(int(overflow_sc2[0]), start)
    self.assertEqual(int(overflow_sc2[1]), total)
    count = int(base[3][1])
    self.assertEqual(count, min(total, cap))
    # Chunk 0's window is the head of this rank's slice of the slot order.
    np.testing.assert_array_equal(
        np.asarray(base[2][:count]),
        np.asarray(slot_order[start : start + count]),
    )

  @parameterized.parameters(
      dict(cap_factor=1.5, rank=0),
      dict(cap_factor=0.6, rank=1),  # capped
      dict(cap_factor=4.0, rank=2),  # dropless: cap >= M
  )
  def test_window_scores_match_gather(self, cap_factor, rank):
    """The sort-carried window scores equal the row-scale gather, bitwise."""
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 256
    rng = np.random.default_rng(10 + rank)
    ids = jnp.asarray(_make_ids(rng, g_tokens, num_experts, top_k).reshape(-1))
    scores = jnp.asarray(
        rng.standard_normal(g_tokens * top_k).astype(np.float32)
    )
    ep_rank = jnp.asarray([rank], jnp.int32)
    cap = int(np.ceil(cap_factor * g_tokens * top_k / ep_size / 8) * 8)
    kw = dict(
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        num_out_tokens=g_tokens,
        cap=cap,
        reduce_block_size=48,
    )
    base = ragged_gather_tc._roe_window_routing_metadata(ids, ep_rank, **kw)
    with_scores = ragged_gather_tc._roe_window_routing_metadata(
        ids, ep_rank, scores_flat_M=scores, **kw
    )
    self.assertLen(base, 7)
    self.assertLen(with_scores, 8)
    for a, b in zip(base, with_scores[:7]):
      np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    count = int(base[3][1])
    ref = np.zeros((cap,), np.float32)
    ref[:count] = np.asarray(scores)[np.asarray(base[2][:count])]
    np.testing.assert_array_equal(np.asarray(with_scores[7]), ref)

  @parameterized.parameters(
      dict(cap_factor=1.5, rank=0, with_scores=False),
      dict(cap_factor=0.6, rank=1, with_scores=True),  # capped
      dict(cap_factor=4.0, rank=3, with_scores=False),  # dropless
  )
  def test_rank_pad_rows_skips_routing_rows(
      self, cap_factor, rank, with_scores
  ):
    """`rank_pad_rows` moves every token index past the earlier ranks' pad rows.

    The tables address a buffer of `ep_size * (T + pad)` rows; the reduce
    gives the unpadded result at the token rows and zeros at the pad rows.
    """
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 256
    tokens_per_rank, pad, d = g_tokens // ep_size, 5, 8
    rng = np.random.default_rng(20 + rank)
    ids = jnp.asarray(_make_ids(rng, g_tokens, num_experts, top_k).reshape(-1))
    ep_rank = jnp.asarray([rank], jnp.int32)
    cap = int(np.ceil(cap_factor * g_tokens * top_k / ep_size / 8) * 8)
    kw = dict(
        num_experts=num_experts,
        ep_size=ep_size,
        top_k=top_k,
        cap=cap,
        reduce_block_size=48,
    )
    if with_scores:
      kw["scores_flat_M"] = jnp.asarray(
          rng.standard_normal(g_tokens * top_k).astype(np.float32)
      )
    g_rows = ep_size * (tokens_per_rank + pad)
    base = ragged_gather_tc._roe_window_routing_metadata(
        ids, ep_rank, num_out_tokens=g_tokens, **kw
    )
    padded = ragged_gather_tc._roe_window_routing_metadata(
        ids, ep_rank, num_out_tokens=g_rows, rank_pad_rows=pad, **kw
    )
    count = int(base[3][1])
    self.assertGreater(count, 0)
    # Sizes, slot order, window and (with scores) the window scores match.
    for i in (0, 2, 3, *range(7, len(base))):
      np.testing.assert_array_equal(np.asarray(padded[i]), np.asarray(base[i]))
    tok = np.asarray(base[1][:count])
    np.testing.assert_array_equal(
        np.asarray(padded[1][:count]), tok + (tok // tokens_per_rank) * pad
    )

    x = rng.standard_normal((cap, d)).astype(np.float32)
    out_base = _reduce_with_tables(
        x, *(np.asarray(t) for t in base[4:7]), g_tokens, d
    )
    out_padded = _reduce_with_tables(
        x, *(np.asarray(t) for t in padded[4:7]), g_rows, d
    ).reshape(ep_size, tokens_per_rank + pad, d)
    np.testing.assert_array_equal(
        out_padded[:, :tokens_per_rank].reshape(g_tokens, d), out_base
    )
    np.testing.assert_array_equal(
        out_padded[:, tokens_per_rank:], np.zeros((ep_size, pad, d))
    )

  def test_rank_pad_rows_rejects_bad_shapes(self):
    ids = jnp.zeros((64 * 4,), jnp.int32)
    kw = dict(
        num_experts=8, ep_size=4, top_k=4, cap=64, reduce_block_size=48,
        rank_pad_rows=2,
    )
    ep_rank = jnp.asarray([0], jnp.int32)
    with self.assertRaisesRegex(ValueError, "num_out_tokens"):
      ragged_gather_tc._roe_window_routing_metadata(
          ids, ep_rank, num_out_tokens=64, **kw
      )
    with self.assertRaisesRegex(ValueError, "with_overflow"):
      ragged_gather_tc._roe_window_routing_metadata(
          ids, ep_rank, num_out_tokens=72, with_overflow=True, **kw
      )

  def test_window_scores_with_overflow_raises(self):
    """Scores with overflow outputs would shift the overflow outputs."""
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 64
    rng = np.random.default_rng(0)
    ids = jnp.asarray(_make_ids(rng, g_tokens, num_experts, top_k).reshape(-1))
    scores = jnp.zeros((g_tokens * top_k,), jnp.float32)
    with self.assertRaisesRegex(
        ValueError, "with_overflow=True does not support scores_flat_M"
    ):
      ragged_gather_tc._roe_window_routing_metadata(
          ids,
          jnp.asarray([0], jnp.int32),
          num_experts=num_experts,
          ep_size=ep_size,
          top_k=top_k,
          num_out_tokens=g_tokens,
          cap=64,
          reduce_block_size=48,
          with_overflow=True,
          scores_flat_M=scores,
      )

  def test_window_zero_count_and_empty(self):
    """Handles count == 0 (start == M) and m == 0 without OOB slices."""
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 64
    block_size, cap = 48, 64
    # All tokens route to expert 0 (rank 0), so rank 3 has start == M, count 0.
    ids = jnp.zeros((g_tokens * top_k,), dtype=jnp.int32)
    sizes, tok_w, _, sc2, _, _, _ = (
        ragged_gather_tc._roe_window_routing_metadata(
            ids,
            jnp.asarray([3], jnp.int32),
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=g_tokens,
            cap=cap,
            reduce_block_size=block_size,
        )
    )
    self.assertEqual(int(sc2[0]), 0)
    self.assertEqual(int(sc2[1]), 0)
    self.assertEqual(tok_w.shape, (cap,))
    np.testing.assert_array_equal(
        np.asarray(sizes), np.zeros(8, dtype=np.int32)
    )

    # Empty input (m == 0).
    sizes_e, tok_e, _, sc2_e, _, _, _ = (
        ragged_gather_tc._roe_window_routing_metadata(
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.asarray([0], jnp.int32),
            num_experts=num_experts,
            ep_size=ep_size,
            top_k=top_k,
            num_out_tokens=g_tokens,
            cap=cap,
            reduce_block_size=block_size,
        )
    )
    self.assertEqual(int(sc2_e[0]), 0)
    self.assertEqual(int(sc2_e[1]), 0)
    self.assertEqual(tok_e.shape, (cap,))
    np.testing.assert_array_equal(
        np.asarray(sizes_e), np.zeros(8, dtype=np.int32)
    )

  def test_window_zero_count_before_routed_shard(self):
    """count == 0 with start == 0: the window holds another shard's slots.

    All routes go to the last expert (rank 3), so ranks 0-2 have start == 0
    and count == 0 while their `[cap]` window is full of rank 3's slots. Every
    table must still be masked: the reduce tables write zeros to each token.
    """
    num_experts, ep_size, top_k, g_tokens = 32, 4, 4, 64
    block_size, cap, d = 48, 64, 8
    ids = jnp.full((g_tokens * top_k,), num_experts - 1, dtype=jnp.int32)
    x = np.random.default_rng(0).standard_normal((cap, d)).astype(np.float32)
    for rank in range(ep_size - 1):
      with self.subTest(rank=rank):
        sizes, tok_w, slot_w, sc2, src_w, toks_w, blocks_w = (
            ragged_gather_tc._roe_window_routing_metadata(
                ids,
                jnp.asarray([rank], jnp.int32),
                num_experts=num_experts,
                ep_size=ep_size,
                top_k=top_k,
                num_out_tokens=g_tokens,
                cap=cap,
                reduce_block_size=block_size,
            )
        )
        self.assertEqual(int(sc2[0]), 0)
        self.assertEqual(int(sc2[1]), 0)
        self.assertEqual(tok_w.shape, (cap,))
        np.testing.assert_array_equal(
            np.asarray(sizes), np.zeros(8, dtype=np.int32)
        )
        # The unmasked window really holds rank 3's first `cap` slots.
        np.testing.assert_array_equal(np.asarray(slot_w), np.arange(cap))
        out = _reduce_with_tables(
            x,
            np.asarray(src_w),
            np.asarray(toks_w),
            np.asarray(blocks_w),
            g_tokens,
            d,
        )
        np.testing.assert_array_equal(out, np.zeros((g_tokens, d), np.float32))

  @parameterized.named_parameters(
      dict(
          testcase_name="f32_balanced_drop",
          num_experts=64,
          ep_size=4,
          num_tokens=32,
          top_k=4,
          d_dim=256,
          cap=128,
          scores_dtype=torch.float32,
          skew_rank=None,
          with_padding=False,
      ),
      dict(
          testcase_name="bf16_balanced_uncapped",
          num_experts=32,
          ep_size=4,
          num_tokens=16,
          top_k=4,
          d_dim=256,
          cap=256,
          scores_dtype=torch.bfloat16,
          skew_rank=None,
          with_padding=False,
      ),
      dict(
          testcase_name="f32_padding_routes",
          num_experts=32,
          ep_size=4,
          num_tokens=24,
          top_k=4,
          d_dim=256,
          cap=128,
          scores_dtype=torch.float32,
          skew_rank=None,
          with_padding=True,
      ),
      dict(
          testcase_name="f32_odd_t_d128_drop",
          num_experts=16,
          ep_size=2,
          num_tokens=13,
          top_k=4,
          d_dim=128,
          cap=48,
          scores_dtype=torch.float32,
          skew_rank=None,
          with_padding=False,
      ),
      dict(
          testcase_name="f32_extreme_skew_fallback",
          num_experts=32,
          ep_size=4,
          num_tokens=128,
          top_k=4,
          d_dim=256,
          cap=256,
          scores_dtype=torch.float32,
          skew_rank=2,
          with_padding=False,
      ),
  )
  def test_presorted_routing_matches_full_m_bit_exactly(
      self,
      num_experts,
      ep_size,
      num_tokens,
      top_k,
      d_dim,
      cap,
      scores_dtype,
      skew_rank,
      with_padding,
  ):
    """Pre-sorted fused routing matches full-M ``_roe_window_routing_metadata`` bit for bit."""
    rng = np.random.default_rng(42)
    e_local = num_experts // ep_size
    if skew_rank is not None:
      # Send 100% of routes to skew_rank's experts to exercise overflow/drop
      # and verify non-skew ranks see count == 0.
      ids_np = rng.integers(
          skew_rank * e_local,
          (skew_rank + 1) * e_local,
          size=(ep_size, num_tokens, top_k),
          dtype=np.int32,
      )
    else:
      ids_np = rng.integers(
          0, num_experts, size=(ep_size, num_tokens, top_k), dtype=np.int32
      )
    if with_padding:
      mask = rng.random(ids_np.shape) < 0.2
      ids_np[mask] = num_experts + 1

    scores_t = torch.from_numpy(
        rng.standard_normal((ep_size, num_tokens, top_k)).astype(np.float32)
    ).to(scores_dtype)
    # Include exact negative zeros / negative values to exercise sign-bit pack.
    scores_t[0, 0, 0] = -0.0
    scores_itemsize = scores_t.element_size()
    _, _, _, _, _, _, pad_rows = ragged_gather_tc.presort_routing_layout(
        num_tokens, d_dim, top_k, ep_size, scores_itemsize
    )
    scores_dtype_code = ragged_gather_tc._scores_dtype_to_code(scores_dtype)
    jax_scores_dtype = ragged_gather_tc._code_to_jax_scores_dtype(
        scores_dtype_code
    )
    scores_jax = jnp.asarray(scores_t.float().numpy(), dtype=jax_scores_dtype)

    # Also verify pure-PyTorch pack matches JAX pack bit-for-bit.
    from torchtitan.experiments.tpu.components import token_dispatcher as td

    packed_ranks = []
    for r in range(ep_size):
      rows_jax = ragged_gather_tc._presort_and_pack_routing_jax(
          jnp.asarray(ids_np[r]),
          scores_jax[r],
          num_experts=num_experts,
          ep_size=ep_size,
          num_pad_rows=pad_rows,
          row_elems=d_dim,
          out_is_bf16=True,
      )
      rows_pt = td.pack_presorted_routing_rows(
          scores_t[r],
          torch.from_numpy(ids_np[r]),
          pad_rows,
          (d_dim,),
          torch.bfloat16,
          num_experts=num_experts,
          ep_size=ep_size,
      )
      np.testing.assert_array_equal(
          np.asarray(rows_jax.view(jnp.int16)),
          rows_pt.view(torch.int16).numpy(),
      )
      packed_ranks.append(rows_jax)

    routing_rows_all = jnp.stack(packed_ranks, axis=0)
    num_out_tokens = ep_size * (num_tokens + pad_rows)
    reduce_block_size = 64

    ids_flat_M = jnp.asarray(ids_np.reshape(-1), dtype=jnp.int32)
    scores_flat_M = scores_jax.reshape(-1)
    for rank in range(ep_size):
      ep_rank_1 = jnp.asarray([rank], dtype=jnp.int32)
      ref = ragged_gather_tc._roe_window_routing_metadata(
          ids_flat_M,
          ep_rank_1,
          num_experts=num_experts,
          ep_size=ep_size,
          top_k=top_k,
          num_out_tokens=num_out_tokens,
          cap=cap,
          reduce_block_size=reduce_block_size,
          scores_flat_M=scores_flat_M,
          rank_pad_rows=pad_rows,
      )
      got = ragged_gather_tc._roe_presorted_routing_metadata(
          routing_rows_all,
          ep_rank_1,
          num_experts=num_experts,
          ep_size=ep_size,
          num_tokens_per_rank=num_tokens,
          top_k=top_k,
          num_out_tokens=num_out_tokens,
          cap=cap,
          reduce_block_size=reduce_block_size,
          rank_pad_rows=pad_rows,
          scores_dtype_code=scores_dtype_code,
      )
      count = int(ref[3][1])
      self.assertEqual(int(got[3][0]), 0)
      self.assertEqual(int(got[3][1]), count)
      # Unclamped local count matches exact filter count.
      lo, hi = rank * e_local, (rank + 1) * e_local
      expected_unclamped = int(((ids_np >= lo) & (ids_np < hi)).sum())
      self.assertEqual(int(got[8]), expected_unclamped)
      # Expert group sizes, valid token ids, valid slot order, reduce tables,
      # and window scores are all bit-exact.
      np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(ref[0]))
      np.testing.assert_array_equal(
          np.asarray(got[1])[:count], np.asarray(ref[1])[:count]
      )
      np.testing.assert_array_equal(
          np.asarray(got[2])[:count], np.asarray(ref[2])[:count]
      )
      np.testing.assert_array_equal(np.asarray(got[4]), np.asarray(ref[4]))
      np.testing.assert_array_equal(np.asarray(got[5]), np.asarray(ref[5]))
      np.testing.assert_array_equal(np.asarray(got[6]), np.asarray(ref[6]))
      np.testing.assert_array_equal(np.asarray(got[7]), np.asarray(ref[7]))

  def test_presort_pack_uses_scalar_pad_not_zeros_broadcast(self):
    """Two-microbatch presort packs must not share a large zeros broadcast
    (which lets XLA MultiOutputFusion couple MB0 and MB1 token all-gathers)."""
    import jax

    num_experts, ep_size, num_tokens, top_k, d_dim = 64, 4, 32, 4, 256
    _, _, _, _, _, _, pad_rows = ragged_gather_tc.presort_routing_layout(
        num_tokens, d_dim, top_k, ep_size, 4
    )
    ids0 = jnp.zeros((num_tokens, top_k), dtype=jnp.int32)
    sc0 = jnp.ones((num_tokens, top_k), dtype=jnp.float32)
    ids1 = jnp.ones((num_tokens, top_k), dtype=jnp.int32)
    sc1 = jnp.ones((num_tokens, top_k), dtype=jnp.float32)

    def _two_mb(a, b, c, d):
      kw = dict(
          num_experts=num_experts,
          ep_size=ep_size,
          num_pad_rows=pad_rows,
          row_elems=d_dim,
          out_is_bf16=True,
      )
      return (
          ragged_gather_tc._presort_and_pack_routing_jax(a, b, **kw),
          ragged_gather_tc._presort_and_pack_routing_jax(c, d, **kw),
      )

    hlo = jax.jit(_two_mb).lower(ids0, sc0, ids1, sc1).as_text("hlo")
    # Tail zeroing must be a scalar `pad`, not a broadcast of the tail rows.
    self.assertNotIn("s16[", "\n".join(
        line for line in hlo.splitlines() if "broadcast(" in line
    ))


if __name__ == "__main__":
  absltest.main()
