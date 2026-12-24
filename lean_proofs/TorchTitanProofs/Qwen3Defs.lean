import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted TorchTitan Qwen3 Definitions
Auto-generated from unmodified `torchtitan.models.qwen3.Qwen3Model` (`TpuQwen3Config`,
`attn_backend='sdpa'`, `CosSinRoPE`, `qwen3_tiny` dims `D=64, M=176, H=4, KV=2, HD=16, L=2`).
All 7 targets passed live PyTorch eager validation (`max_abs_err <= 4.73e-7`). -/

namespace TorchTitanProofs.Qwen3

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def tt_qwen3_rmsnorm {B S : ℕ} (p_weight : Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (x i0 i1 i2) ^ 2
  let t1 : Fin B → Fin S → ℝ := fun i0 i1 => (∑ (r0 : Fin 64), t0 i0 i1 r0)
  let t2 : Fin B → Fin S → ℝ := fun i0 i1 => (64 : ℝ)
  let t3 : Fin B → Fin S → ℝ := fun i0 i1 => (t1 i0 i1 / t2 i0 i1)
  let t4 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => t3 i0 i1
  let t5 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => (t4 i0 i1 i2 + t5 i0 i1 i2)
  let t7 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t6 i0 i1 i2)
  let t8 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => t7 i0 i1 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (x i0 i1 i2 * t8 i0 i1 i2)
  let t10 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => p_weight i2
  let t11 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t9 i0 i1 i2 * t10 i0 i1 i2)
  t11

noncomputable def tt_qwen3_rmsnorm_head {B S : ℕ} (p_weight : Fin 16 → ℝ) (x : Fin B → Fin S → Fin 4 → Fin 16 → ℝ) : Fin B → Fin S → Fin 4 → Fin 16 → ℝ :=
  let t0 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (x i0 i1 i2 i3) ^ 2
  let t1 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r0 : Fin 16), t0 i0 i1 i2 r0)
  let t2 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t1 i0 i1 i2 / t2 i0 i1 i2)
  let t4 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t3 i0 i1 i2
  let t5 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t4 i0 i1 i2 i3 + t5 i0 i1 i2 i3)
  let t7 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t6 i0 i1 i2 i3)
  let t8 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t7 i0 i1 i2 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (x i0 i1 i2 i3 * t8 i0 i1 i2 i3)
  let t10 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_weight i3
  let t11 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t9 i0 i1 i2 i3 * t10 i0 i1 i2 i3)
  t11

noncomputable def tt_qwen3_mlp {B S : ℕ} (p_w13_weight : Fin 352 → Fin 64 → ℝ) (p_w2_weight : Fin 64 → Fin 176 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_w13_weight i1 i0
  let t1 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin B) => flatRead (fun (r1 : Fin S) => x r0 r1 i1) (i0.val % S)) (i0.val / S)
  let t2 : Fin (S * B) → Fin 352 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t1 i0 k2 * t0 k2 i1))
  let t3 : Fin B → Fin S → Fin 352 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin (S * B)) => t2 r3 i2) (i0.val * S + i1.val)
  let t4 : Fin B → Fin S → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r4 : Fin 352) => t3 i0 i1 r4) (i2.val * 2 + i3.val)
  let t5 : Fin B → Fin S → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r5 : Fin 2) => t4 i0 i1 i2 r5) i3
  let t6 : Fin B → Fin S → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r6 : Fin 2) => t4 i0 i1 i2 r6) i3
  let t7 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => t5 i0 i1 i2 (0 : Fin 1)
  let t8 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => silu (t7 i0 i1 i2)
  let t9 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => t6 i0 i1 i2 (0 : Fin 1)
  let t10 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => (t8 i0 i1 i2 * t9 i0 i1 i2)
  let t11 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_w2_weight i1 i0
  let t12 : Fin (S * B) → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r7 : Fin B) => flatRead (fun (r8 : Fin S) => t10 r7 r8 i1) (i0.val % S)) (i0.val / S)
  let t13 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => (∑ (k9 : Fin 176), (t12 i0 k9 * t11 k9 i1))
  let t14 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r10 : Fin (S * B)) => t13 r10 i2) (i0.val * S + i1.val)
  t14

noncomputable def tt_qwen3_apply_rope (q : Fin 8 → Fin 4 → Fin 16 → ℝ) (k : Fin 8 → Fin 2 → Fin 16 → ℝ) (rope_cache : Fin 8 → Fin 1 → Fin 32 → ℝ) : (Fin 8 → Fin 4 → Fin 16 → ℝ) × (Fin 8 → Fin 2 → Fin 16 → ℝ) :=
  let t0 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r0 : Fin 32) => rope_cache i0 i1 r0) i2
  let t1 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r1 : Fin 32) => rope_cache i0 i1 r1) i2
  let t2 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t0 i0 (0 : Fin 1) i2
  let t3 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (q i0 i1 i2 * t2 i0 i1 i2)
  let t4 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r2 : Fin 16) => q i0 i1 r2) i2
  let t5 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r3 : Fin 16) => q i0 i1 r3) i2
  let t6 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => -(t5 i0 i1 i2)
  let t7 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r4 : Fin 8) => t6 i0 i1 r4) (fun (r5 : Fin 8) => t4 i0 i1 r5)) i2
  let t8 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t1 i0 (0 : Fin 1) i2
  let t9 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 * t8 i0 i1 i2)
  let t10 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t3 i0 i1 i2 + t9 i0 i1 i2)
  let t11 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t0 i0 (0 : Fin 1) i2
  let t12 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (k i0 i1 i2 * t11 i0 i1 i2)
  let t13 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r6 : Fin 16) => k i0 i1 r6) i2
  let t14 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r7 : Fin 16) => k i0 i1 r7) i2
  let t15 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => -(t14 i0 i1 i2)
  let t16 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r8 : Fin 8) => t15 i0 i1 r8) (fun (r9 : Fin 8) => t13 i0 i1 r9)) i2
  let t17 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t1 i0 (0 : Fin 1) i2
  let t18 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t16 i0 i1 i2 * t17 i0 i1 i2)
  let t19 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t12 i0 i1 i2 + t18 i0 i1 i2)
  (t10, t19)

noncomputable def tt_qwen3_attention (p_inner_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_q_norm_weight : Fin 16 → ℝ) (p_inner_k_norm_weight : Fin 16 → ℝ) (b_inner_rope_cache : Fin 64 → Fin 32 → ℝ) (x : Fin 8 → Fin 64 → ℝ) : Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_qkv_linear_wqkv_weight i1 i0
  let t1 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k0 : Fin 64), (x i0 k0 * t0 k0 i1))
  let t2 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r1 : Fin 128) => t1 i0 r1) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t3 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r2 : Fin 4) => t2 i0 i1 r2 i3) i2
  let t4 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r3 : Fin 4) => t2 i0 i1 r3 i3) i2
  let t5 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r4 : Fin 4) => t2 i0 i1 r4 i3) i2
  let t6 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r5 : Fin 2) => flatRead (fun (r6 : Fin 2) => t3 i0 r5 r6 i2) (i1.val % 2)) (i1.val / 2)
  let t7 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 1) => t4 i0 i1 r7 i2) 0
  let t8 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r8 : Fin 1) => t5 i0 i1 r8 i2) 0
  let t9 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t6 i0 i1 i2) ^ 2
  let t10 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (∑ (r9 : Fin 16), t9 i0 i1 r9)
  let t11 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (16 : ℝ)
  let t12 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (t10 i0 i1 / t11 i0 i1)
  let t13 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t12 i0 i1
  let t14 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t15 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t13 i0 i1 i2 + t14 i0 i1 i2)
  let t16 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t15 i0 i1 i2)
  let t17 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t16 i0 i1 (0 : Fin 1)
  let t18 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t6 i0 i1 i2 * t17 i0 i1 i2)
  let t19 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_q_norm_weight i2
  let t20 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t18 i0 i1 i2 * t19 i0 i1 i2)
  let t21 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2) ^ 2
  let t22 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (∑ (r10 : Fin 16), t21 i0 i1 r10)
  let t23 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (16 : ℝ)
  let t24 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t22 i0 i1 / t23 i0 i1)
  let t25 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => t24 i0 i1
  let t26 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t27 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2 + t26 i0 i1 i2)
  let t28 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t27 i0 i1 i2)
  let t29 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t28 i0 i1 (0 : Fin 1)
  let t30 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 * t29 i0 i1 i2)
  let t31 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_k_norm_weight i2
  let t32 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t30 i0 i1 i2 * t31 i0 i1 i2)
  let t33 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r11 : Fin 64) => b_inner_rope_cache r11 i1) i0
  let t34 : Fin 8 → Fin 1 → Fin 32 → ℝ := fun i0 i1 i2 => t33 i0 i2
  let t35 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r12 : Fin 32) => t34 i0 i1 r12) i2
  let t36 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r13 : Fin 32) => t34 i0 i1 r13) i2
  let t37 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t35 i0 (0 : Fin 1) i2
  let t38 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t20 i0 i1 i2 * t37 i0 i1 i2)
  let t39 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r14 : Fin 16) => t20 i0 i1 r14) i2
  let t40 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r15 : Fin 16) => t20 i0 i1 r15) i2
  let t41 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => -(t40 i0 i1 i2)
  let t42 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r16 : Fin 8) => t41 i0 i1 r16) (fun (r17 : Fin 8) => t39 i0 i1 r17)) i2
  let t43 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t36 i0 (0 : Fin 1) i2
  let t44 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t42 i0 i1 i2 * t43 i0 i1 i2)
  let t45 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t38 i0 i1 i2 + t44 i0 i1 i2)
  let t46 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t35 i0 (0 : Fin 1) i2
  let t47 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t32 i0 i1 i2 * t46 i0 i1 i2)
  let t48 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r18 : Fin 16) => t32 i0 i1 r18) i2
  let t49 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r19 : Fin 16) => t32 i0 i1 r19) i2
  let t50 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => -(t49 i0 i1 i2)
  let t51 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r20 : Fin 8) => t50 i0 i1 r20) (fun (r21 : Fin 8) => t48 i0 i1 r21)) i2
  let t52 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t36 i0 (0 : Fin 1) i2
  let t53 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t51 i0 i1 i2 * t52 i0 i1 i2)
  let t54 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t47 i0 i1 i2 + t53 i0 i1 i2)
  let t55 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t45 i1 i2 i3
  let t56 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t55 i0 i2 i1 i3
  let t57 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t8 i1 i2 i3
  let t58 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t57 i0 i2 i1 i3
  let t59 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t54 i1 i2 i3
  let t60 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t59 i0 i2 i1 i3
  let t61 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t60 i0 i1 i3 i4
  let t62 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r22 : Fin 2) => flatRead (fun (r23 : Fin 2) => t61 i0 r22 r23 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t63 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t58 i0 i1 i3 i4
  let t64 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r24 : Fin 2) => flatRead (fun (r25 : Fin 2) => t63 i0 r24 r25 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t65 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k26 : Fin 16), (t56 i0 i1 i2 k26 * t62 i0 i1 i3 k26))
  let t66 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t67 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t65 i0 i1 i2 i3 * t66 i0 i1 i2 i3)
  let t68 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t69 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t70 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t68 i0 i1) ≥ (t69 i0 i1)))
  let t71 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t70 i2 i3
  let t72 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r27 : Fin 8) => t67 i0 i1 i2 r27) (fun (r28 : Fin 8) => t71 i0 i1 i2 r28) i3
  let t73 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k29 : Fin 8), (t72 i0 i1 i2 k29 * t64 i0 i1 k29 i3))
  let t74 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t73 i0 i2 i1 i3
  let t75 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r30 : Fin 1) => t74 r30 i0 i1 i2) 0
  let t76 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r31 : Fin 4) => flatRead (fun (r32 : Fin 16) => t75 i0 r31 r32) (i1.val % 16)) (i1.val / 16)
  let t77 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_wo_weight i1 i0
  let t78 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k33 : Fin 64), (t76 i0 k33 * t77 k33 i1))
  t78

noncomputable def tt_qwen3_decoder_layer (p_inner_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_attention_q_norm_weight : Fin 16 → ℝ) (p_inner_attention_k_norm_weight : Fin 16 → ℝ) (p_inner_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_attention_norm_weight : Fin 64 → ℝ) (p_inner_ffn_norm_weight : Fin 64 → ℝ) (b_inner_attention_rope_cache : Fin 64 → Fin 32 → ℝ) (x : Fin 8 → Fin 64 → ℝ) : Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (x i0 i1) ^ 2
  let t1 : Fin 8 → ℝ := fun i0 => (∑ (r0 : Fin 64), t0 i0 r0)
  let t2 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t3 : Fin 8 → ℝ := fun i0 => (t1 i0 / t2 i0)
  let t4 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t3 i0
  let t5 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t6 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t4 i0 i1 + t5 i0 i1)
  let t7 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t6 i0 i1)
  let t8 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t7 i0 (0 : Fin 1)
  let t9 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (x i0 i1 * t8 i0 i1)
  let t10 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_attention_norm_weight i1
  let t11 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t9 i0 i1 * t10 i0 i1)
  let t12 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_attention_qkv_linear_wqkv_weight i1 i0
  let t13 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k1 : Fin 64), (t11 i0 k1 * t12 k1 i1))
  let t14 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r2 : Fin 128) => t13 i0 r2) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t15 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r3 : Fin 4) => t14 i0 i1 r3 i3) i2
  let t16 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r4 : Fin 4) => t14 i0 i1 r4 i3) i2
  let t17 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r5 : Fin 4) => t14 i0 i1 r5 i3) i2
  let t18 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r6 : Fin 2) => flatRead (fun (r7 : Fin 2) => t15 i0 r6 r7 i2) (i1.val % 2)) (i1.val / 2)
  let t19 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r8 : Fin 1) => t16 i0 i1 r8 i2) 0
  let t20 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r9 : Fin 1) => t17 i0 i1 r9 i2) 0
  let t21 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t18 i0 i1 i2) ^ 2
  let t22 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (∑ (r10 : Fin 16), t21 i0 i1 r10)
  let t23 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (16 : ℝ)
  let t24 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (t22 i0 i1 / t23 i0 i1)
  let t25 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t24 i0 i1
  let t26 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t27 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2 + t26 i0 i1 i2)
  let t28 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t27 i0 i1 i2)
  let t29 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t28 i0 i1 (0 : Fin 1)
  let t30 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t18 i0 i1 i2 * t29 i0 i1 i2)
  let t31 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_attention_q_norm_weight i2
  let t32 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t30 i0 i1 i2 * t31 i0 i1 i2)
  let t33 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t19 i0 i1 i2) ^ 2
  let t34 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (∑ (r11 : Fin 16), t33 i0 i1 r11)
  let t35 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (16 : ℝ)
  let t36 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t34 i0 i1 / t35 i0 i1)
  let t37 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => t36 i0 i1
  let t38 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t39 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (t37 i0 i1 i2 + t38 i0 i1 i2)
  let t40 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t39 i0 i1 i2)
  let t41 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t40 i0 i1 (0 : Fin 1)
  let t42 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t19 i0 i1 i2 * t41 i0 i1 i2)
  let t43 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_attention_k_norm_weight i2
  let t44 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t42 i0 i1 i2 * t43 i0 i1 i2)
  let t45 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r12 : Fin 64) => b_inner_attention_rope_cache r12 i1) i0
  let t46 : Fin 8 → Fin 1 → Fin 32 → ℝ := fun i0 i1 i2 => t45 i0 i2
  let t47 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r13 : Fin 32) => t46 i0 i1 r13) i2
  let t48 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r14 : Fin 32) => t46 i0 i1 r14) i2
  let t49 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t47 i0 (0 : Fin 1) i2
  let t50 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t32 i0 i1 i2 * t49 i0 i1 i2)
  let t51 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r15 : Fin 16) => t32 i0 i1 r15) i2
  let t52 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r16 : Fin 16) => t32 i0 i1 r16) i2
  let t53 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => -(t52 i0 i1 i2)
  let t54 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r17 : Fin 8) => t53 i0 i1 r17) (fun (r18 : Fin 8) => t51 i0 i1 r18)) i2
  let t55 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t48 i0 (0 : Fin 1) i2
  let t56 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t54 i0 i1 i2 * t55 i0 i1 i2)
  let t57 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t50 i0 i1 i2 + t56 i0 i1 i2)
  let t58 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t47 i0 (0 : Fin 1) i2
  let t59 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t44 i0 i1 i2 * t58 i0 i1 i2)
  let t60 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r19 : Fin 16) => t44 i0 i1 r19) i2
  let t61 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r20 : Fin 16) => t44 i0 i1 r20) i2
  let t62 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => -(t61 i0 i1 i2)
  let t63 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r21 : Fin 8) => t62 i0 i1 r21) (fun (r22 : Fin 8) => t60 i0 i1 r22)) i2
  let t64 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t48 i0 (0 : Fin 1) i2
  let t65 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t63 i0 i1 i2 * t64 i0 i1 i2)
  let t66 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t59 i0 i1 i2 + t65 i0 i1 i2)
  let t67 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t57 i1 i2 i3
  let t68 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t67 i0 i2 i1 i3
  let t69 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i1 i2 i3
  let t70 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t69 i0 i2 i1 i3
  let t71 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t66 i1 i2 i3
  let t72 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t71 i0 i2 i1 i3
  let t73 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t72 i0 i1 i3 i4
  let t74 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r23 : Fin 2) => flatRead (fun (r24 : Fin 2) => t73 i0 r23 r24 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t75 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t70 i0 i1 i3 i4
  let t76 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r25 : Fin 2) => flatRead (fun (r26 : Fin 2) => t75 i0 r25 r26 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t77 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k27 : Fin 16), (t68 i0 i1 i2 k27 * t74 i0 i1 i3 k27))
  let t78 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t79 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t77 i0 i1 i2 i3 * t78 i0 i1 i2 i3)
  let t80 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t81 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t82 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t80 i0 i1) ≥ (t81 i0 i1)))
  let t83 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t82 i2 i3
  let t84 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r28 : Fin 8) => t79 i0 i1 i2 r28) (fun (r29 : Fin 8) => t83 i0 i1 i2 r29) i3
  let t85 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k30 : Fin 8), (t84 i0 i1 i2 k30 * t76 i0 i1 k30 i3))
  let t86 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t85 i0 i2 i1 i3
  let t87 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r31 : Fin 1) => t86 r31 i0 i1 i2) 0
  let t88 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r32 : Fin 4) => flatRead (fun (r33 : Fin 16) => t87 i0 r32 r33) (i1.val % 16)) (i1.val / 16)
  let t89 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_attention_wo_weight i1 i0
  let t90 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k34 : Fin 64), (t88 i0 k34 * t89 k34 i1))
  let t91 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (x i0 i1 + t90 i0 i1)
  let t92 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t91 i0 i1) ^ 2
  let t93 : Fin 8 → ℝ := fun i0 => (∑ (r35 : Fin 64), t92 i0 r35)
  let t94 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t95 : Fin 8 → ℝ := fun i0 => (t93 i0 / t94 i0)
  let t96 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t95 i0
  let t97 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t98 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t96 i0 i1 + t97 i0 i1)
  let t99 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t98 i0 i1)
  let t100 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t99 i0 (0 : Fin 1)
  let t101 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t91 i0 i1 * t100 i0 i1)
  let t102 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_ffn_norm_weight i1
  let t103 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t101 i0 i1 * t102 i0 i1)
  let t104 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_feed_forward_w13_weight i1 i0
  let t105 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k36 : Fin 64), (t103 i0 k36 * t104 k36 i1))
  let t106 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r37 : Fin 352) => t105 i0 r37) (i1.val * 2 + i2.val)
  let t107 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r38 : Fin 2) => t106 i0 i1 r38) i2
  let t108 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r39 : Fin 2) => t106 i0 i1 r39) i2
  let t109 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t107 i0 i1 (0 : Fin 1)
  let t110 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t109 i0 i1)
  let t111 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t108 i0 i1 (0 : Fin 1)
  let t112 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t110 i0 i1 * t111 i0 i1)
  let t113 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_feed_forward_w2_weight i1 i0
  let t114 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k40 : Fin 176), (t112 i0 k40 * t113 k40 i1))
  let t115 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t91 i0 i1 + t114 i0 i1)
  t115

noncomputable def tt_qwen3_causal_lm (p_inner_tok_embeddings_weight : Fin 256 → Fin 64 → ℝ) (p_inner_layers_0_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_layers_0_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_layers_0_attention_q_norm_weight : Fin 16 → ℝ) (p_inner_layers_0_attention_k_norm_weight : Fin 16 → ℝ) (p_inner_layers_0_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_layers_0_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_layers_0_attention_norm_weight : Fin 64 → ℝ) (p_inner_layers_0_ffn_norm_weight : Fin 64 → ℝ) (p_inner_layers_1_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_layers_1_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_layers_1_attention_q_norm_weight : Fin 16 → ℝ) (p_inner_layers_1_attention_k_norm_weight : Fin 16 → ℝ) (p_inner_layers_1_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_layers_1_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_layers_1_attention_norm_weight : Fin 64 → ℝ) (p_inner_layers_1_ffn_norm_weight : Fin 64 → ℝ) (p_inner_norm_weight : Fin 64 → ℝ) (p_inner_lm_head_weight : Fin 256 → Fin 64 → ℝ) (b_inner_layers_0_attention_rope_cache : Fin 64 → Fin 32 → ℝ) (b_inner_layers_1_attention_rope_cache : Fin 64 → Fin 32 → ℝ) (tokens : Fin 8 → ℤ) : Fin 8 → Fin 256 → ℝ :=
  let t0 : Fin 8 → ℤ := fun i0 => (0 : ℤ)
  let t1 : Fin 8 → ℤ := fun i0 => (256 : ℤ)
  let t2 : Fin 8 → Bool := fun i0 => (decide ((tokens i0) < (t0 i0)))
  let t3 : Fin 8 → ℤ := fun i0 => (tokens i0 + t1 i0)
  let t4 : Fin 8 → ℤ := fun i0 => (if t2 i0 then t3 i0 else tokens i0)
  let t5 : Fin 8 → Fin 1 → ℤ := fun i0 i1 => t4 i0
  let t6 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => gather1d (fun (g0 : Fin 256) => p_inner_lm_head_weight g0 i1) (t5 i0 (0 : Fin 1))
  let t7 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t6 i0 i1) ^ 2
  let t8 : Fin 8 → ℝ := fun i0 => (∑ (r1 : Fin 64), t7 i0 r1)
  let t9 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t10 : Fin 8 → ℝ := fun i0 => (t8 i0 / t9 i0)
  let t11 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t10 i0
  let t12 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t13 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t11 i0 i1 + t12 i0 i1)
  let t14 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t13 i0 i1)
  let t15 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t14 i0 (0 : Fin 1)
  let t16 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t6 i0 i1 * t15 i0 i1)
  let t17 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_attention_norm_weight i1
  let t18 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t16 i0 i1 * t17 i0 i1)
  let t19 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_layers_0_attention_qkv_linear_wqkv_weight i1 i0
  let t20 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t18 i0 k2 * t19 k2 i1))
  let t21 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r3 : Fin 128) => t20 i0 r3) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t22 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r4 : Fin 4) => t21 i0 i1 r4 i3) i2
  let t23 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r5 : Fin 4) => t21 i0 i1 r5 i3) i2
  let t24 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r6 : Fin 4) => t21 i0 i1 r6 i3) i2
  let t25 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 2) => flatRead (fun (r8 : Fin 2) => t22 i0 r7 r8 i2) (i1.val % 2)) (i1.val / 2)
  let t26 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r9 : Fin 1) => t23 i0 i1 r9 i2) 0
  let t27 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r10 : Fin 1) => t24 i0 i1 r10 i2) 0
  let t28 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2) ^ 2
  let t29 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (∑ (r11 : Fin 16), t28 i0 i1 r11)
  let t30 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (16 : ℝ)
  let t31 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (t29 i0 i1 / t30 i0 i1)
  let t32 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t31 i0 i1
  let t33 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t34 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t32 i0 i1 i2 + t33 i0 i1 i2)
  let t35 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t34 i0 i1 i2)
  let t36 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t35 i0 i1 (0 : Fin 1)
  let t37 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2 * t36 i0 i1 i2)
  let t38 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_layers_0_attention_q_norm_weight i2
  let t39 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t37 i0 i1 i2 * t38 i0 i1 i2)
  let t40 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t26 i0 i1 i2) ^ 2
  let t41 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (∑ (r12 : Fin 16), t40 i0 i1 r12)
  let t42 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (16 : ℝ)
  let t43 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t41 i0 i1 / t42 i0 i1)
  let t44 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => t43 i0 i1
  let t45 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t46 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (t44 i0 i1 i2 + t45 i0 i1 i2)
  let t47 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t46 i0 i1 i2)
  let t48 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t47 i0 i1 (0 : Fin 1)
  let t49 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t26 i0 i1 i2 * t48 i0 i1 i2)
  let t50 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_layers_0_attention_k_norm_weight i2
  let t51 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t49 i0 i1 i2 * t50 i0 i1 i2)
  let t52 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r13 : Fin 64) => b_inner_layers_0_attention_rope_cache r13 i1) i0
  let t53 : Fin 8 → Fin 1 → Fin 32 → ℝ := fun i0 i1 i2 => t52 i0 i2
  let t54 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r14 : Fin 32) => t53 i0 i1 r14) i2
  let t55 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r15 : Fin 32) => t53 i0 i1 r15) i2
  let t56 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t54 i0 (0 : Fin 1) i2
  let t57 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t39 i0 i1 i2 * t56 i0 i1 i2)
  let t58 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r16 : Fin 16) => t39 i0 i1 r16) i2
  let t59 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r17 : Fin 16) => t39 i0 i1 r17) i2
  let t60 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => -(t59 i0 i1 i2)
  let t61 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r18 : Fin 8) => t60 i0 i1 r18) (fun (r19 : Fin 8) => t58 i0 i1 r19)) i2
  let t62 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t55 i0 (0 : Fin 1) i2
  let t63 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t61 i0 i1 i2 * t62 i0 i1 i2)
  let t64 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t57 i0 i1 i2 + t63 i0 i1 i2)
  let t65 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t54 i0 (0 : Fin 1) i2
  let t66 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t51 i0 i1 i2 * t65 i0 i1 i2)
  let t67 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r20 : Fin 16) => t51 i0 i1 r20) i2
  let t68 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r21 : Fin 16) => t51 i0 i1 r21) i2
  let t69 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => -(t68 i0 i1 i2)
  let t70 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r22 : Fin 8) => t69 i0 i1 r22) (fun (r23 : Fin 8) => t67 i0 i1 r23)) i2
  let t71 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t55 i0 (0 : Fin 1) i2
  let t72 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t70 i0 i1 i2 * t71 i0 i1 i2)
  let t73 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t66 i0 i1 i2 + t72 i0 i1 i2)
  let t74 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t64 i1 i2 i3
  let t75 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t74 i0 i2 i1 i3
  let t76 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t27 i1 i2 i3
  let t77 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t76 i0 i2 i1 i3
  let t78 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t73 i1 i2 i3
  let t79 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t78 i0 i2 i1 i3
  let t80 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t79 i0 i1 i3 i4
  let t81 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r24 : Fin 2) => flatRead (fun (r25 : Fin 2) => t80 i0 r24 r25 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t82 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t77 i0 i1 i3 i4
  let t83 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r26 : Fin 2) => flatRead (fun (r27 : Fin 2) => t82 i0 r26 r27 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t84 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k28 : Fin 16), (t75 i0 i1 i2 k28 * t81 i0 i1 i3 k28))
  let t85 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t86 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t84 i0 i1 i2 i3 * t85 i0 i1 i2 i3)
  let t87 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t88 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t89 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t87 i0 i1) ≥ (t88 i0 i1)))
  let t90 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t89 i2 i3
  let t91 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r29 : Fin 8) => t86 i0 i1 i2 r29) (fun (r30 : Fin 8) => t90 i0 i1 i2 r30) i3
  let t92 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k31 : Fin 8), (t91 i0 i1 i2 k31 * t83 i0 i1 k31 i3))
  let t93 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t92 i0 i2 i1 i3
  let t94 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r32 : Fin 1) => t93 r32 i0 i1 i2) 0
  let t95 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r33 : Fin 4) => flatRead (fun (r34 : Fin 16) => t94 i0 r33 r34) (i1.val % 16)) (i1.val / 16)
  let t96 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_attention_wo_weight i1 i0
  let t97 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k35 : Fin 64), (t95 i0 k35 * t96 k35 i1))
  let t98 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t6 i0 i1 + t97 i0 i1)
  let t99 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t98 i0 i1) ^ 2
  let t100 : Fin 8 → ℝ := fun i0 => (∑ (r36 : Fin 64), t99 i0 r36)
  let t101 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t102 : Fin 8 → ℝ := fun i0 => (t100 i0 / t101 i0)
  let t103 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t102 i0
  let t104 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t105 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t103 i0 i1 + t104 i0 i1)
  let t106 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t105 i0 i1)
  let t107 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t106 i0 (0 : Fin 1)
  let t108 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t98 i0 i1 * t107 i0 i1)
  let t109 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_ffn_norm_weight i1
  let t110 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t108 i0 i1 * t109 i0 i1)
  let t111 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_layers_0_feed_forward_w13_weight i1 i0
  let t112 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k37 : Fin 64), (t110 i0 k37 * t111 k37 i1))
  let t113 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r38 : Fin 352) => t112 i0 r38) (i1.val * 2 + i2.val)
  let t114 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r39 : Fin 2) => t113 i0 i1 r39) i2
  let t115 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r40 : Fin 2) => t113 i0 i1 r40) i2
  let t116 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t114 i0 i1 (0 : Fin 1)
  let t117 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t116 i0 i1)
  let t118 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t115 i0 i1 (0 : Fin 1)
  let t119 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t117 i0 i1 * t118 i0 i1)
  let t120 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_feed_forward_w2_weight i1 i0
  let t121 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k41 : Fin 176), (t119 i0 k41 * t120 k41 i1))
  let t122 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t98 i0 i1 + t121 i0 i1)
  let t123 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t122 i0 i1) ^ 2
  let t124 : Fin 8 → ℝ := fun i0 => (∑ (r42 : Fin 64), t123 i0 r42)
  let t125 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t126 : Fin 8 → ℝ := fun i0 => (t124 i0 / t125 i0)
  let t127 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t126 i0
  let t128 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t129 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t127 i0 i1 + t128 i0 i1)
  let t130 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t129 i0 i1)
  let t131 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t130 i0 (0 : Fin 1)
  let t132 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t122 i0 i1 * t131 i0 i1)
  let t133 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_attention_norm_weight i1
  let t134 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t132 i0 i1 * t133 i0 i1)
  let t135 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_layers_1_attention_qkv_linear_wqkv_weight i1 i0
  let t136 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k43 : Fin 64), (t134 i0 k43 * t135 k43 i1))
  let t137 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r44 : Fin 128) => t136 i0 r44) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t138 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r45 : Fin 4) => t137 i0 i1 r45 i3) i2
  let t139 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r46 : Fin 4) => t137 i0 i1 r46 i3) i2
  let t140 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r47 : Fin 4) => t137 i0 i1 r47 i3) i2
  let t141 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r48 : Fin 2) => flatRead (fun (r49 : Fin 2) => t138 i0 r48 r49 i2) (i1.val % 2)) (i1.val / 2)
  let t142 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r50 : Fin 1) => t139 i0 i1 r50 i2) 0
  let t143 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r51 : Fin 1) => t140 i0 i1 r51 i2) 0
  let t144 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t141 i0 i1 i2) ^ 2
  let t145 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (∑ (r52 : Fin 16), t144 i0 i1 r52)
  let t146 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (16 : ℝ)
  let t147 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => (t145 i0 i1 / t146 i0 i1)
  let t148 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t147 i0 i1
  let t149 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t150 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t148 i0 i1 i2 + t149 i0 i1 i2)
  let t151 : Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t150 i0 i1 i2)
  let t152 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t151 i0 i1 (0 : Fin 1)
  let t153 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t141 i0 i1 i2 * t152 i0 i1 i2)
  let t154 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_layers_1_attention_q_norm_weight i2
  let t155 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t153 i0 i1 i2 * t154 i0 i1 i2)
  let t156 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t142 i0 i1 i2) ^ 2
  let t157 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (∑ (r53 : Fin 16), t156 i0 i1 r53)
  let t158 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (16 : ℝ)
  let t159 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t157 i0 i1 / t158 i0 i1)
  let t160 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => t159 i0 i1
  let t161 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t162 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (t160 i0 i1 i2 + t161 i0 i1 i2)
  let t163 : Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t162 i0 i1 i2)
  let t164 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t163 i0 i1 (0 : Fin 1)
  let t165 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t142 i0 i1 i2 * t164 i0 i1 i2)
  let t166 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => p_inner_layers_1_attention_k_norm_weight i2
  let t167 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t165 i0 i1 i2 * t166 i0 i1 i2)
  let t168 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r54 : Fin 64) => b_inner_layers_1_attention_rope_cache r54 i1) i0
  let t169 : Fin 8 → Fin 1 → Fin 32 → ℝ := fun i0 i1 i2 => t168 i0 i2
  let t170 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r55 : Fin 32) => t169 i0 i1 r55) i2
  let t171 : Fin 8 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r56 : Fin 32) => t169 i0 i1 r56) i2
  let t172 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t170 i0 (0 : Fin 1) i2
  let t173 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t155 i0 i1 i2 * t172 i0 i1 i2)
  let t174 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r57 : Fin 16) => t155 i0 i1 r57) i2
  let t175 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r58 : Fin 16) => t155 i0 i1 r58) i2
  let t176 : Fin 8 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => -(t175 i0 i1 i2)
  let t177 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r59 : Fin 8) => t176 i0 i1 r59) (fun (r60 : Fin 8) => t174 i0 i1 r60)) i2
  let t178 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t171 i0 (0 : Fin 1) i2
  let t179 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t177 i0 i1 i2 * t178 i0 i1 i2)
  let t180 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t173 i0 i1 i2 + t179 i0 i1 i2)
  let t181 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t170 i0 (0 : Fin 1) i2
  let t182 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t167 i0 i1 i2 * t181 i0 i1 i2)
  let t183 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r61 : Fin 16) => t167 i0 i1 r61) i2
  let t184 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 8 1 (fun (r62 : Fin 16) => t167 i0 i1 r62) i2
  let t185 : Fin 8 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => -(t184 i0 i1 i2)
  let t186 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r63 : Fin 8) => t185 i0 i1 r63) (fun (r64 : Fin 8) => t183 i0 i1 r64)) i2
  let t187 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t171 i0 (0 : Fin 1) i2
  let t188 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t186 i0 i1 i2 * t187 i0 i1 i2)
  let t189 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t182 i0 i1 i2 + t188 i0 i1 i2)
  let t190 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t180 i1 i2 i3
  let t191 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t190 i0 i2 i1 i3
  let t192 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t143 i1 i2 i3
  let t193 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t192 i0 i2 i1 i3
  let t194 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t189 i1 i2 i3
  let t195 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t194 i0 i2 i1 i3
  let t196 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t195 i0 i1 i3 i4
  let t197 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r65 : Fin 2) => flatRead (fun (r66 : Fin 2) => t196 i0 r65 r66 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t198 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t193 i0 i1 i3 i4
  let t199 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r67 : Fin 2) => flatRead (fun (r68 : Fin 2) => t198 i0 r67 r68 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t200 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k69 : Fin 16), (t191 i0 i1 i2 k69 * t197 i0 i1 i3 k69))
  let t201 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t202 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t200 i0 i1 i2 i3 * t201 i0 i1 i2 i3)
  let t203 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t204 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t205 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t203 i0 i1) ≥ (t204 i0 i1)))
  let t206 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t205 i2 i3
  let t207 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r70 : Fin 8) => t202 i0 i1 i2 r70) (fun (r71 : Fin 8) => t206 i0 i1 i2 r71) i3
  let t208 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k72 : Fin 8), (t207 i0 i1 i2 k72 * t199 i0 i1 k72 i3))
  let t209 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t208 i0 i2 i1 i3
  let t210 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r73 : Fin 1) => t209 r73 i0 i1 i2) 0
  let t211 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r74 : Fin 4) => flatRead (fun (r75 : Fin 16) => t210 i0 r74 r75) (i1.val % 16)) (i1.val / 16)
  let t212 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_attention_wo_weight i1 i0
  let t213 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k76 : Fin 64), (t211 i0 k76 * t212 k76 i1))
  let t214 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t122 i0 i1 + t213 i0 i1)
  let t215 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t214 i0 i1) ^ 2
  let t216 : Fin 8 → ℝ := fun i0 => (∑ (r77 : Fin 64), t215 i0 r77)
  let t217 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t218 : Fin 8 → ℝ := fun i0 => (t216 i0 / t217 i0)
  let t219 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t218 i0
  let t220 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t221 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t219 i0 i1 + t220 i0 i1)
  let t222 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t221 i0 i1)
  let t223 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t222 i0 (0 : Fin 1)
  let t224 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t214 i0 i1 * t223 i0 i1)
  let t225 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_ffn_norm_weight i1
  let t226 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t224 i0 i1 * t225 i0 i1)
  let t227 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_layers_1_feed_forward_w13_weight i1 i0
  let t228 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k78 : Fin 64), (t226 i0 k78 * t227 k78 i1))
  let t229 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r79 : Fin 352) => t228 i0 r79) (i1.val * 2 + i2.val)
  let t230 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r80 : Fin 2) => t229 i0 i1 r80) i2
  let t231 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r81 : Fin 2) => t229 i0 i1 r81) i2
  let t232 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t230 i0 i1 (0 : Fin 1)
  let t233 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t232 i0 i1)
  let t234 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t231 i0 i1 (0 : Fin 1)
  let t235 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t233 i0 i1 * t234 i0 i1)
  let t236 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_feed_forward_w2_weight i1 i0
  let t237 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k82 : Fin 176), (t235 i0 k82 * t236 k82 i1))
  let t238 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t214 i0 i1 + t237 i0 i1)
  let t239 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t238 i0 i1) ^ 2
  let t240 : Fin 8 → ℝ := fun i0 => (∑ (r83 : Fin 64), t239 i0 r83)
  let t241 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t242 : Fin 8 → ℝ := fun i0 => (t240 i0 / t241 i0)
  let t243 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t242 i0
  let t244 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-06 : ℝ)
  let t245 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t243 i0 i1 + t244 i0 i1)
  let t246 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t245 i0 i1)
  let t247 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t246 i0 (0 : Fin 1)
  let t248 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t238 i0 i1 * t247 i0 i1)
  let t249 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_norm_weight i1
  let t250 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t248 i0 i1 * t249 i0 i1)
  let t251 : Fin 64 → Fin 256 → ℝ := fun i0 i1 => p_inner_lm_head_weight i1 i0
  let t252 : Fin 8 → Fin 256 → ℝ := fun i0 i1 => (∑ (k84 : Fin 64), (t250 i0 k84 * t251 k84 i1))
  t252

end

end TorchTitanProofs.Qwen3
