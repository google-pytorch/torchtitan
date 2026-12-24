"""Unit tests for fused_rope_pallas (interpret-mode Pallas body + validation)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import torch

from absl.testing import absltest

from torchtitan.experiments.tpu.kernels import fused_rope_pallas as frp
from torchtitan.models.common.rope import CosSinRoPE


class FusedRopePallasTest(absltest.TestCase):

  def _make_cossin(self, t: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    freqs = rng.uniform(0.0, 6.2831853, size=(t, 32)).astype(np.float32)
    theta = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(theta), np.sin(theta)

  def _ref_partial_cossin(self, q_np: np.ndarray, cos_np: np.ndarray, sin_np: np.ndarray):
    q_t = torch.from_numpy(q_np.astype(np.float32)).to(torch.bfloat16)
    rope_cache = torch.from_numpy(
        np.concatenate([cos_np, sin_np], axis=-1)[:, None, :]
    )
    q_pe, q_nope = torch.split(q_t, [64, 64], dim=-1)
    q_pe_out = CosSinRoPE.apply_rotary_emb(q_pe, None, rope_cache)
    return torch.cat([q_pe_out, q_nope], dim=-1)

  def test_partial_cossin_rope_fwd_and_bwd_interpret_exact(self):
    for t, h in ((128, 16), (256, 32), (512, 64)):
      with self.subTest(t=t, h=h):
        rng = np.random.default_rng(t + h)
        q_np = rng.standard_normal((t, h, 128)).astype(np.float32)
        dy_np = rng.standard_normal((t, h, 128)).astype(np.float32)
        cos_np, sin_np = self._make_cossin(t, seed=t)

        # Forward parity (executes real Pallas body via interpret=True).
        q_j = jnp.asarray(q_np, dtype=jnp.bfloat16)
        cos_j = jnp.asarray(cos_np, dtype=jnp.float32)
        sin_j = jnp.asarray(sin_np, dtype=jnp.float32)
        out_j = frp.partial_cossin_rope_jax(q_j, cos_j, sin_j, interpret=True)
        # Passthrough lanes [64:] must be 100% bit-exact.
        np.testing.assert_array_equal(
            np.asarray(out_j[..., 64:], dtype=np.float32),
            np.asarray(q_j[..., 64:], dtype=np.float32),
        )
        # Rotated lanes [:64]: XLA:CPU FMA vs non-FMA PyTorch CPU differs by
        # <= 1 fp32 rounding step (~1e-7), i.e. rel_l2 < 1e-5 and <= 1 bf16 ulp
        # away from near-zero cancellation.
        ref_t = self._ref_partial_cossin(q_np, cos_np, sin_np)
        got_f = np.asarray(out_j, dtype=np.float32)
        ref_f = ref_t.float().numpy()
        rel_f = np.linalg.norm(got_f - ref_f) / (np.linalg.norm(ref_f) + 1e-8)
        self.assertLess(rel_f, 1e-5)
        gb_f = np.asarray(out_j.astype(jnp.bfloat16)).view(np.uint16).astype(np.int32)
        rb_f = ref_t.to(torch.bfloat16).view(torch.uint16).numpy().astype(np.int32)
        ulp_f = np.abs(gb_f - rb_f)
        non_cancel_f = np.abs(ref_f) > 1e-4
        self.assertLessEqual(int(ulp_f[non_cancel_f].max()), 1)
        self.assertLessEqual(float((ulp_f > 0).mean()), 1e-4)

        # Backward parity via PyTorch autograd reference.
        q_pt = torch.from_numpy(q_np).to(torch.bfloat16).requires_grad_(True)
        rope_cache = torch.from_numpy(
            np.concatenate([cos_np, sin_np], axis=-1)[:, None, :]
        )
        q_pe, q_nope = torch.split(q_pt, [64, 64], dim=-1)
        out_pt = torch.cat(
            [CosSinRoPE.apply_rotary_emb(q_pe, None, rope_cache), q_nope], dim=-1
        )
        dy_pt = torch.from_numpy(dy_np).to(torch.bfloat16)
        out_pt.backward(dy_pt)
        ref_dq = q_pt.grad.float().numpy()

        dq_j = frp.partial_cossin_rope_jax(
            jnp.asarray(dy_np, dtype=jnp.bfloat16),
            cos_j,
            sin_j,
            inverse=True,
            interpret=True,
        )
        got_dq = np.asarray(dq_j, dtype=np.float32)
        # Passthrough lanes [64:] must be 100% bit-exact in backward too.
        np.testing.assert_array_equal(got_dq[..., 64:], ref_dq[..., 64:])
        rel_b = np.linalg.norm(got_dq - ref_dq) / (np.linalg.norm(ref_dq) + 1e-8)
        self.assertLess(rel_b, 1e-5)
        gb = np.asarray(dq_j.astype(jnp.bfloat16)).view(np.uint16).astype(np.int32)
        rb = (
            q_pt.grad.to(torch.bfloat16)
            .view(torch.uint16)
            .numpy()
            .astype(np.int32)
        )
        ulp = np.abs(gb - rb)
        non_cancel_b = np.abs(ref_dq) > 1e-4
        self.assertLessEqual(int(ulp[non_cancel_b].max()), 1)
        self.assertLessEqual(float((ulp > 0).mean()), 1e-4)

  def test_partial_cossin_rope_validation(self):
    cos = jnp.ones((128, 64), jnp.float32)
    sin = jnp.zeros((128, 64), jnp.float32)
    with self.assertRaises(ValueError):
      frp.partial_cossin_rope_jax(
          jnp.zeros((128, 16, 64), jnp.bfloat16), cos, sin, interpret=True
      )
    with self.assertRaises(ValueError):
      frp.partial_cossin_rope_jax(
          jnp.zeros((64, 16, 128), jnp.bfloat16),
          jnp.ones((64, 64), jnp.float32),
          jnp.zeros((64, 64), jnp.float32),
          interpret=True,
      )
    with self.assertRaises(ValueError):
      frp.partial_cossin_rope_jax(
          jnp.zeros((128, 8, 128), jnp.bfloat16), cos, sin, interpret=True
      )


if __name__ == "__main__":
  absltest.main()
