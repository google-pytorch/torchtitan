import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted TorchTitan TPU Qwen3.5 Definitions
Auto-generated from unmodified TorchTitan TPU Qwen3.5 modules
(`OffsetRMSNorm`, `TpuRMSNormGated`, `SigmoidGatedFeedForward`, `tpu_gdn._causal_conv`,
`TpuQwen35Attention`, GDN gates, `TpuTokenChoiceTopKRouter`, and `TpuGatedDeltaKernel`
chunked WY GDN at `qwen3_5_tiny` dims).
All 8 targets passed live PyTorch eager validation (`max_abs_err <= 5.39e-7`). -/

namespace TorchTitanProofs.Qwen35

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def tt_qwen35_rmsnorm_offset {B S : ℕ} (p_weight : Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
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
  let t10 : Fin 64 → ℝ := fun i0 => (1 : ℝ)
  let t11 : Fin 64 → ℝ := fun i0 => (p_weight i0 + t10 i0)
  let t12 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => t11 i2
  let t13 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t12 i0 i1 i2 * t9 i0 i1 i2)
  t13

noncomputable def tt_qwen35_rmsnorm_gated {B S : ℕ} (p_weight : Fin 4 → ℝ) (x : Fin B → Fin S → Fin 4 → Fin 4 → ℝ) (gate : Fin B → Fin S → Fin 4 → Fin 4 → ℝ) : Fin B → Fin S → Fin 4 → Fin 4 → ℝ :=
  let t0 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (x i0 i1 i2 i3) ^ 2
  let t1 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r0 : Fin 4), t0 i0 i1 i2 r0)
  let t2 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (4 : ℝ)
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t1 i0 i1 i2 / t2 i0 i1 i2)
  let t4 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t3 i0 i1 i2
  let t5 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t4 i0 i1 i2 i3 + t5 i0 i1 i2 i3)
  let t7 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t6 i0 i1 i2 i3)
  let t8 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t7 i0 i1 i2 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (x i0 i1 i2 i3 * t8 i0 i1 i2 i3)
  let t10 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => p_weight i3
  let t11 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t10 i0 i1 i2 i3 * t9 i0 i1 i2 i3)
  let t12 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => silu (gate i0 i1 i2 i3)
  let t13 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t11 i0 i1 i2 i3 * t12 i0 i1 i2 i3)
  t13

noncomputable def tt_qwen35_shared_expert {B S : ℕ} (p_w13_weight : Fin 64 → Fin 64 → ℝ) (p_w2_weight : Fin 64 → Fin 32 → ℝ) (p_gate_weight : Fin 1 → Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_w13_weight i1 i0
  let t1 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin B) => flatRead (fun (r1 : Fin S) => x r0 r1 i1) (i0.val % S)) (i0.val / S)
  let t2 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t1 i0 k2 * t0 k2 i1))
  let t3 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin (S * B)) => t2 r3 i2) (i0.val * S + i1.val)
  let t4 : Fin B → Fin S → Fin 32 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r4 : Fin 64) => t3 i0 i1 r4) (i2.val * 2 + i3.val)
  let t5 : Fin B → Fin S → Fin 32 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r5 : Fin 2) => t4 i0 i1 i2 r5) i3
  let t6 : Fin B → Fin S → Fin 32 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r6 : Fin 2) => t4 i0 i1 i2 r6) i3
  let t7 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => t5 i0 i1 i2 (0 : Fin 1)
  let t8 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => silu (t7 i0 i1 i2)
  let t9 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => t6 i0 i1 i2 (0 : Fin 1)
  let t10 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => (t8 i0 i1 i2 * t9 i0 i1 i2)
  let t11 : Fin 32 → Fin 64 → ℝ := fun i0 i1 => p_w2_weight i1 i0
  let t12 : Fin (S * B) → Fin 32 → ℝ := fun i0 i1 => flatRead (fun (r7 : Fin B) => flatRead (fun (r8 : Fin S) => t10 r7 r8 i1) (i0.val % S)) (i0.val / S)
  let t13 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => (∑ (k9 : Fin 32), (t12 i0 k9 * t11 k9 i1))
  let t14 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r10 : Fin (S * B)) => t13 r10 i2) (i0.val * S + i1.val)
  let t15 : Fin 64 → Fin 1 → ℝ := fun i0 i1 => p_gate_weight i1 i0
  let t16 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r11 : Fin B) => flatRead (fun (r12 : Fin S) => x r11 r12 i1) (i0.val % S)) (i0.val / S)
  let t17 : Fin (S * B) → Fin 1 → ℝ := fun i0 i1 => (∑ (k13 : Fin 64), (t16 i0 k13 * t15 k13 i1))
  let t18 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => flatRead (fun (r14 : Fin (S * B)) => t17 r14 i2) (i0.val * S + i1.val)
  let t19 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => sigmoid (t18 i0 i1 i2)
  let t20 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => t19 i0 i1 (0 : Fin 1)
  let t21 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t20 i0 i1 i2 * t14 i0 i1 i2)
  t21

noncomputable def tt_qwen35_causal_conv1d (p_weight : Fin 32 → Fin 1 → Fin 4 → ℝ) (x_bsc : Fin 2 → Fin 4 → Fin 32 → ℝ) : Fin 2 → Fin 4 → Fin 32 → ℝ :=
  let t0 : Fin 2 → Fin 7 → Fin 32 → ℝ := fun i0 i1 i2 => padAxis (3 : ℤ) 0 ((0 : ℝ)) (fun (r0 : Fin 4) => x_bsc i0 r0 i2) i1
  let t1 : Fin 32 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => p_weight i0 i1 i2
  let t2 : Fin 32 → Fin 4 → ℝ := fun i0 i1 => t1 i0 (0 : Fin 1) i1
  let t3 : Fin 32 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r1 : Fin 4) => t2 i0 r1) i1
  let t4 : Fin 32 → ℝ := fun i0 => t3 i0 (0 : Fin 1)
  let t5 : Fin 32 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 1 1 (fun (r2 : Fin 4) => t2 i0 r2) i1
  let t6 : Fin 32 → ℝ := fun i0 => t5 i0 (0 : Fin 1)
  let t7 : Fin 32 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 2 1 (fun (r3 : Fin 4) => t2 i0 r3) i1
  let t8 : Fin 32 → ℝ := fun i0 => t7 i0 (0 : Fin 1)
  let t9 : Fin 32 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 3 1 (fun (r4 : Fin 4) => t2 i0 r4) i1
  let t10 : Fin 32 → ℝ := fun i0 => t9 i0 (0 : Fin 1)
  let t11 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r5 : Fin 7) => t0 i0 r5 i2) i1
  let t12 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => t4 i2
  let t13 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t11 i0 i1 i2 * t12 i0 i1 i2)
  let t14 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r6 : Fin 7) => t0 i0 r6 i2) i1
  let t15 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => t6 i2
  let t16 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t14 i0 i1 i2 * t15 i0 i1 i2)
  let t17 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t13 i0 i1 i2 + t16 i0 i1 i2)
  let t18 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r7 : Fin 7) => t0 i0 r7 i2) i1
  let t19 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => t8 i2
  let t20 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t18 i0 i1 i2 * t19 i0 i1 i2)
  let t21 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t17 i0 i1 i2 + t20 i0 i1 i2)
  let t22 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r8 : Fin 7) => t0 i0 r8 i2) i1
  let t23 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => t10 i2
  let t24 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t22 i0 i1 i2 * t23 i0 i1 i2)
  let t25 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => (t21 i0 i1 i2 + t24 i0 i1 i2)
  t25

noncomputable def tt_qwen35_gated_attention (p_inner_wq_weight : Fin 128 → Fin 64 → ℝ) (p_inner_wk_weight : Fin 32 → Fin 64 → ℝ) (p_inner_wv_weight : Fin 32 → Fin 64 → ℝ) (p_inner_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_q_norm_weight : Fin 16 → ℝ) (p_inner_k_norm_weight : Fin 16 → ℝ) (b_inner_rope_cache : Fin 64 → Fin 8 → ℝ) (x : Fin 4 → Fin 64 → ℝ) : Fin 4 → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_wq_weight i1 i0
  let t1 : Fin 4 → Fin 128 → ℝ := fun i0 i1 => (∑ (k0 : Fin 64), (x i0 k0 * t0 k0 i1))
  let t2 : Fin 4 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r1 : Fin 128) => t1 i0 r1) (i1.val * 32 + i2.val)
  let t3 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r2 : Fin 32) => t2 i0 i1 r2) i2
  let t4 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => sliceAxis 16 1 (fun (r3 : Fin 32) => t2 i0 i1 r3) i2
  let t5 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_wk_weight i1 i0
  let t6 : Fin 4 → Fin 32 → ℝ := fun i0 i1 => (∑ (k4 : Fin 64), (x i0 k4 * t5 k4 i1))
  let t7 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r5 : Fin 32) => t6 i0 r5) (i1.val * 16 + i2.val)
  let t8 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_wv_weight i1 i0
  let t9 : Fin 4 → Fin 32 → ℝ := fun i0 i1 => (∑ (k6 : Fin 64), (x i0 k6 * t8 k6 i1))
  let t10 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 32) => t9 i0 r7) (i1.val * 16 + i2.val)
  let t11 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t3 i0 i1 i2) ^ 2
  let t12 : Fin 4 → Fin 4 → ℝ := fun i0 i1 => (∑ (r8 : Fin 16), t11 i0 i1 r8)
  let t13 : Fin 4 → Fin 4 → ℝ := fun i0 i1 => (16 : ℝ)
  let t14 : Fin 4 → Fin 4 → ℝ := fun i0 i1 => (t12 i0 i1 / t13 i0 i1)
  let t15 : Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t14 i0 i1
  let t16 : Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t17 : Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t15 i0 i1 i2 + t16 i0 i1 i2)
  let t18 : Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t17 i0 i1 i2)
  let t19 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t18 i0 i1 (0 : Fin 1)
  let t20 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t3 i0 i1 i2 * t19 i0 i1 i2)
  let t21 : Fin 16 → ℝ := fun i0 => (1 : ℝ)
  let t22 : Fin 16 → ℝ := fun i0 => (p_inner_q_norm_weight i0 + t21 i0)
  let t23 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => t22 i2
  let t24 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t23 i0 i1 i2 * t20 i0 i1 i2)
  let t25 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2) ^ 2
  let t26 : Fin 4 → Fin 2 → ℝ := fun i0 i1 => (∑ (r9 : Fin 16), t25 i0 i1 r9)
  let t27 : Fin 4 → Fin 2 → ℝ := fun i0 i1 => (16 : ℝ)
  let t28 : Fin 4 → Fin 2 → ℝ := fun i0 i1 => (t26 i0 i1 / t27 i0 i1)
  let t29 : Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => t28 i0 i1
  let t30 : Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t31 : Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => (t29 i0 i1 i2 + t30 i0 i1 i2)
  let t32 : Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t31 i0 i1 i2)
  let t33 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t32 i0 i1 (0 : Fin 1)
  let t34 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 * t33 i0 i1 i2)
  let t35 : Fin 16 → ℝ := fun i0 => (1 : ℝ)
  let t36 : Fin 16 → ℝ := fun i0 => (p_inner_k_norm_weight i0 + t35 i0)
  let t37 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => t36 i2
  let t38 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => (t37 i0 i1 i2 * t34 i0 i1 i2)
  let t39 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r10 : Fin 16) => t24 i0 i1 r10) i2
  let t40 : Fin 4 → Fin 4 → Fin 12 → ℝ := fun i0 i1 i2 => sliceAxis 4 1 (fun (r11 : Fin 16) => t24 i0 i1 r11) i2
  let t41 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r12 : Fin 16) => t38 i0 i1 r12) i2
  let t42 : Fin 4 → Fin 2 → Fin 12 → ℝ := fun i0 i1 i2 => sliceAxis 4 1 (fun (r13 : Fin 16) => t38 i0 i1 r13) i2
  let t43 : Fin 4 → Fin 8 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r14 : Fin 64) => b_inner_rope_cache r14 i1) i0
  let t44 : Fin 4 → Fin 1 → Fin 8 → ℝ := fun i0 i1 i2 => t43 i0 i2
  let t45 : Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r15 : Fin 8) => t44 i0 i1 r15) i2
  let t46 : Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => sliceAxis 4 1 (fun (r16 : Fin 8) => t44 i0 i1 r16) i2
  let t47 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t45 i0 (0 : Fin 1) i2
  let t48 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t39 i0 i1 i2 * t47 i0 i1 i2)
  let t49 : Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r17 : Fin 4) => t39 i0 i1 r17) i2
  let t50 : Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r18 : Fin 4) => t39 i0 i1 r18) i2
  let t51 : Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => -(t50 i0 i1 i2)
  let t52 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r19 : Fin 2) => t51 i0 i1 r19) (fun (r20 : Fin 2) => t49 i0 i1 r20)) i2
  let t53 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t46 i0 (0 : Fin 1) i2
  let t54 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t52 i0 i1 i2 * t53 i0 i1 i2)
  let t55 : Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t48 i0 i1 i2 + t54 i0 i1 i2)
  let t56 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => t45 i0 (0 : Fin 1) i2
  let t57 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => (t41 i0 i1 i2 * t56 i0 i1 i2)
  let t58 : Fin 4 → Fin 2 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r21 : Fin 4) => t41 i0 i1 r21) i2
  let t59 : Fin 4 → Fin 2 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r22 : Fin 4) => t41 i0 i1 r22) i2
  let t60 : Fin 4 → Fin 2 → Fin 2 → ℝ := fun i0 i1 i2 => -(t59 i0 i1 i2)
  let t61 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r23 : Fin 2) => t60 i0 i1 r23) (fun (r24 : Fin 2) => t58 i0 i1 r24)) i2
  let t62 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => t46 i0 (0 : Fin 1) i2
  let t63 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => (t61 i0 i1 i2 * t62 i0 i1 i2)
  let t64 : Fin 4 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 => (t57 i0 i1 i2 + t63 i0 i1 i2)
  let t65 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r25 : Fin 4) => t55 i0 i1 r25) (fun (r26 : Fin 12) => t40 i0 i1 r26)) i2
  let t66 : Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r27 : Fin 4) => t64 i0 i1 r27) (fun (r28 : Fin 12) => t42 i0 i1 r28)) i2
  let t67 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t65 i1 i2 i3
  let t68 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t67 i0 i2 i1 i3
  let t69 : Fin 1 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t10 i1 i2 i3
  let t70 : Fin 1 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t69 i0 i2 i1 i3
  let t71 : Fin 1 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t66 i1 i2 i3
  let t72 : Fin 1 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t71 i0 i2 i1 i3
  let t73 : Fin 1 → Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t72 i0 i1 i3 i4
  let t74 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 2) => t73 i0 r29 r30 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t75 : Fin 1 → Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t70 i0 i1 i3 i4
  let t76 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r31 : Fin 2) => flatRead (fun (r32 : Fin 2) => t75 i0 r31 r32 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t77 : Fin 1 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (∑ (k33 : Fin 16), (t68 i0 i1 i2 k33 * t74 i0 i1 i3 k33))
  let t78 : Fin 1 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t79 : Fin 1 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t77 i0 i1 i2 i3 * t78 i0 i1 i2 i3)
  let t80 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t81 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t82 : Fin 4 → Fin 4 → Bool := fun i0 i1 => (decide ((t80 i0 i1) ≥ (t81 i0 i1)))
  let t83 : Fin 1 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => t82 i2 i3
  let t84 : Fin 1 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r34 : Fin 4) => t79 i0 i1 i2 r34) (fun (r35 : Fin 4) => t83 i0 i1 i2 r35) i3
  let t85 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k36 : Fin 4), (t84 i0 i1 i2 k36 * t76 i0 i1 k36 i3))
  let t86 : Fin 1 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t85 i0 i2 i1 i3
  let t87 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r37 : Fin 1) => t86 r37 i0 i1 i2) 0
  let t88 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => sigmoid (t4 i0 i1 i2)
  let t89 : Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (t87 i0 i1 i2 * t88 i0 i1 i2)
  let t90 : Fin 4 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r38 : Fin 4) => flatRead (fun (r39 : Fin 16) => t89 i0 r38 r39) (i1.val % 16)) (i1.val / 16)
  let t91 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_wo_weight i1 i0
  let t92 : Fin 4 → Fin 64 → ℝ := fun i0 i1 => (∑ (k40 : Fin 64), (t90 i0 k40 * t91 k40 i1))
  t92

noncomputable def tt_qwen35_gdn_gates {B S : ℕ} (p_dt_bias : Fin 4 → ℝ) (p_A_log : Fin 4 → ℝ) (a : Fin B → Fin S → Fin 4 → ℝ) (b_in : Fin B → Fin S → Fin 4 → ℝ) : (Fin B → Fin S → Fin 4 → ℝ) × (Fin B → Fin S → Fin 4 → ℝ) :=
  let t0 : Fin 4 → ℝ := fun i0 => Real.exp (p_A_log i0)
  let t1 : Fin 4 → ℝ := fun i0 => -(t0 i0)
  let t2 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => p_dt_bias i2
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (a i0 i1 i2 + t2 i0 i1 i2)
  let t4 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => sigmoid (b_in i0 i1 i2)
  let t5 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => softplus (t3 i0 i1 i2)
  let t6 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => t1 i2
  let t7 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t6 i0 i1 i2 * t5 i0 i1 i2)
  (t4, t7)

noncomputable def tt_qwen35_topk_router (p_inner_gate_weight : Fin 8 → Fin 64 → ℝ) (b_inner_tokens_per_expert_E : Fin 8 → ℝ) (x_td : Fin 8 → Fin 64 → ℝ) : (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 2 → ℤ) :=
  let t0 : Fin 64 → Fin 8 → ℝ := fun i0 i1 => p_inner_gate_weight i1 i0
  let t1 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (∑ (k0 : Fin 64), (x_td i0 k0 * t0 k0 i1))
  let t2 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => softmaxLast (fun (r1 : Fin 8) => t1 i0 r1) i1
  let t3 : (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 2 → ℤ) := (fun i2 j3 => (topK 2 (fun (r4 : Fin 8) => t2 i2 r4)).1 j3, fun i2 j3 => (topK 2 (fun (r4 : Fin 8) => t2 i2 r4)).2 j3)
  let t4 : Fin 8 → Fin 2 → ℤ := t3.2
  let t5 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (0 : ℤ)
  let t6 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (8 : ℤ)
  let t7 : Fin 8 → Fin 2 → Bool := fun i0 i1 => (decide ((t4 i0 i1) < (t5 i0 i1)))
  let t8 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (t4 i0 i1 + t6 i0 i1)
  let t9 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (if t7 i0 i1 then t8 i0 i1 else t4 i0 i1)
  let t10 : Fin 8 → Fin 2 → Fin 1 → ℤ := fun i0 i1 i2 => t9 i0 i1
  let t11 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => gather1d (fun (g5 : Fin 8) => t2 i0 g5) (t10 i0 i1 (0 : Fin 1))
  let t12 : Fin 8 → ℝ := fun i0 => (∑ (r6 : Fin 2), t11 i0 r6)
  let t13 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t12 i0
  let t14 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (0 : ℝ)
  let t15 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t13 i0 i1 + t14 i0 i1)
  let t16 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => t15 i0 (0 : Fin 1)
  let t17 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t11 i0 i1 / t16 i0 i1)
  let t18 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (1 : ℝ)
  let t19 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t17 i0 i1 * t18 i0 i1)
  (t19, t4)

noncomputable def tt_qwen35_gdn_chunked (q : Fin 2 → Fin 4 → Fin 2 → Fin 4 → ℝ) (k : Fin 2 → Fin 4 → Fin 2 → Fin 4 → ℝ) (v : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ) (g : Fin 2 → Fin 4 → Fin 4 → ℝ) (beta : Fin 2 → Fin 4 → Fin 4 → ℝ) : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => q i0 i1 i2 i4
  let t1 : Fin 2 → Fin 4 → Fin 2 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t0 i0 i1 i2 (0 : Fin 1) i4
  let t2 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => k i0 i1 i2 i4
  let t3 : Fin 2 → Fin 4 → Fin 2 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t2 i0 i1 i2 (0 : Fin 1) i4
  let t4 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 2) => t1 i0 i1 r0 r1 i3) (i2.val % 2)) (i2.val / 2)
  let t5 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t4 i0 i2 i1 i3
  let t6 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r2 : Fin 2) => flatRead (fun (r3 : Fin 2) => t3 i0 i1 r2 r3 i3) (i2.val % 2)) (i2.val / 2)
  let t7 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t6 i0 i2 i1 i3
  let t8 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => v i0 i2 i1 i3
  let t9 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => g i0 i2 i1
  let t10 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => beta i0 i2 i1
  let t11 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t12 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t13 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t14 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t15 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t16 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t17 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t18 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 * t5 i0 i1 i2 i3)
  let t19 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 * t7 i0 i1 i2 i3)
  let t20 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r4 : Fin 4), t18 i0 i1 i2 r4)
  let t21 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t20 i0 i1 i2
  let t22 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t23 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t21 i0 i1 i2 i3 + t22 i0 i1 i2 i3)
  let t24 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t23 i0 i1 i2 i3)
  let t25 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t24 i0 i1 i2 (0 : Fin 1)
  let t26 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 * t25 i0 i1 i2 i3)
  let t27 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0.5 : ℝ)
  let t28 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t26 i0 i1 i2 i3 * t27 i0 i1 i2 i3)
  let t29 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r5 : Fin 4), t19 i0 i1 i2 r5)
  let t30 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t29 i0 i1 i2
  let t31 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t32 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t30 i0 i1 i2 i3 + t31 i0 i1 i2 i3)
  let t33 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t32 i0 i1 i2 i3)
  let t34 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t33 i0 i1 i2 (0 : Fin 1)
  let t35 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 * t34 i0 i1 i2 i3)
  let t36 : Fin 1 → Fin 4 → ℤ := fun i0 i1 => t11 i1
  let t37 : Fin 4 → Fin 1 → ℤ := fun i0 i1 => t12 i0
  let t38 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t36 (0 : Fin 1) i1
  let t39 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t37 i0 (0 : Fin 1)
  let t40 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (t38 i0 i1 - t39 i0 i1)
  let t41 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (0 : ℤ)
  let t42 : Fin 4 → Fin 4 → Bool := fun i0 i1 => (decide ((t40 i0 i1) ≤ (t41 i0 i1)))
  let t43 : Fin 1 → Fin 4 → ℤ := fun i0 i1 => t13 i1
  let t44 : Fin 4 → Fin 1 → ℤ := fun i0 i1 => t14 i0
  let t45 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t43 (0 : Fin 1) i1
  let t46 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t44 i0 (0 : Fin 1)
  let t47 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (t45 i0 i1 - t46 i0 i1)
  let t48 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (0 : ℤ)
  let t49 : Fin 4 → Fin 4 → Bool := fun i0 i1 => (decide ((t47 i0 i1) ≤ (t48 i0 i1)))
  let t50 : Fin 1 → Fin 4 → ℤ := fun i0 i1 => t15 i1
  let t51 : Fin 4 → Fin 1 → ℤ := fun i0 i1 => t16 i0
  let t52 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t50 (0 : Fin 1) i1
  let t53 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => t51 i0 (0 : Fin 1)
  let t54 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (t52 i0 i1 - t53 i0 i1)
  let t55 : Fin 4 → Fin 4 → ℤ := fun i0 i1 => (-1 : ℤ)
  let t56 : Fin 4 → Fin 4 → Bool := fun i0 i1 => (decide ((t54 i0 i1) ≤ (t55 i0 i1)))
  let t57 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t8 i0 i1 i3 i4
  let t58 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t9 i0 i1 i3
  let t59 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => cumsum (fun (r6 : Fin 4) => t58 i0 i1 i2 r6) i3
  let t60 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => Real.exp (t59 i0 i1 i2 i3)
  let t61 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 i4 => t59 i0 i1 i2 i3
  let t62 : Fin 2 → Fin 4 → Fin 1 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t59 i0 i1 i2 i4
  let t63 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t61 i0 i1 i2 i3 (0 : Fin 1)
  let t64 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t62 i0 i1 i2 (0 : Fin 1) i4
  let t65 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t63 i0 i1 i2 i3 i4 - t64 i0 i1 i2 i3 i4)
  let t66 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 i4 => t60 i0 i1 i2 i3
  let t67 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 i4 => t60 i0 i1 i2 i3
  let t68 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 i4 => flatRead (fun (r7 : Fin 4) => t10 i0 i1 r7) ((i2.val * 4 + i3.val) * 1 + i4.val)
  let t69 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t68 i0 i1 i2 i3 (0 : Fin 1)
  let t70 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t57 i0 i1 i2 i3 i4 * t69 i0 i1 i2 i3 i4)
  let t71 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r8 : Fin 2) => flatRead (fun (r9 : Fin 4) => t17 r8 r9 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t72 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t28 i0 i1 i3 i4
  let t73 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t67 i0 i1 i2 i3 (0 : Fin 1)
  let t74 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t72 i0 i1 i2 i3 i4 * t73 i0 i1 i2 i3 i4)
  let t75 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t35 i0 i1 i3 i4
  let t76 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t68 i0 i1 i2 i3 (0 : Fin 1)
  let t77 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t75 i0 i1 i2 i3 i4 * t76 i0 i1 i2 i3 i4)
  let t78 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t66 i0 i1 i2 i3 (0 : Fin 1)
  let t79 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t77 i0 i1 i2 i3 i4 * t78 i0 i1 i2 i3 i4)
  let t80 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 i3 i4 => fitAxis (concatAxis (fun (r10 : Fin 4) => t79 i0 i1 i2 i3 r10) (fun (r11 : Fin 4) => t70 i0 i1 i2 i3 r11)) i4
  let t81 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t75 i0 i1 i2 i4 i3
  let t82 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t75 i0 i1 i2 i4 i3
  let t83 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r12 : Fin 2) => flatRead (fun (r13 : Fin 4) => flatRead (fun (r14 : Fin 1) => t72 r12 r13 r14 i1 i2) (i0.val % 1)) (i0.val % 4)) (i0.val / (4 * 1))
  let t84 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r15 : Fin 2) => flatRead (fun (r16 : Fin 4) => flatRead (fun (r17 : Fin 1) => t77 r15 r16 r17 i1 i2) (i0.val % 1)) (i0.val % 4)) (i0.val / (4 * 1))
  let t85 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r18 : Fin 2) => flatRead (fun (r19 : Fin 4) => flatRead (fun (r20 : Fin 1) => t81 r18 r19 r20 i1 i2) (i0.val % 1)) (i0.val % 4)) (i0.val / (4 * 1))
  let t86 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (k21 : Fin 4), (t84 i0 i1 k21 * t85 i0 k21 i2))
  let t87 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r22 : Fin 2) => flatRead (fun (r23 : Fin 4) => flatRead (fun (r24 : Fin 1) => t82 r22 r23 r24 i1 i2) (i0.val % 1)) (i0.val % 4)) (i0.val / (4 * 1))
  let t88 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (k25 : Fin 4), (t83 i0 i1 k25 * t87 i0 k25 i2))
  let t89 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => flatRead (fun (r26 : Fin 8) => t86 r26 i3 i4) ((i0.val * 4 + i1.val) * 1 + i2.val)
  let t90 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => flatRead (fun (r27 : Fin 8) => t88 r27 i3 i4) ((i0.val * 4 + i1.val) * 1 + i2.val)
  let t91 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 i4 => t42 i3 i4
  let t92 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (0 : ℝ)
  let t93 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (if t91 i0 i1 i2 i3 i4 then t65 i0 i1 i2 i3 i4 else t92 i0 i1 i2 i3 i4)
  let t94 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => Real.exp (t93 i0 i1 i2 i3 i4)
  let t95 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 i4 => t49 i3 i4
  let t96 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (0 : ℝ)
  let t97 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (if t95 i0 i1 i2 i3 i4 then t94 i0 i1 i2 i3 i4 else t96 i0 i1 i2 i3 i4)
  let t98 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t89 i0 i1 i2 i3 i4 * t97 i0 i1 i2 i3 i4)
  let t99 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (t90 i0 i1 i2 i3 i4 * t97 i0 i1 i2 i3 i4)
  let t100 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t99 i0 i1 i2 i3 i4
  let t101 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t100 i0 i1 (0 : Fin 1) i2 i3
  let t102 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r28 : Fin 2) => flatRead (fun (r29 : Fin 4) => t101 r28 r29 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t103 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 i4 => t56 i3 i4
  let t104 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (0 : ℝ)
  let t105 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => (if t103 i0 i1 i2 i3 i4 then t98 i0 i1 i2 i3 i4 else t104 i0 i1 i2 i3 i4)
  let t106 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 i3 i4 => triangularSolve true true false true (fun (r30 : Fin 4) (c31 : Fin 4) => t105 i0 i1 i2 r30 c31) (fun (r32 : Fin 4) (c33 : Fin 8) => t80 i0 i1 i2 r32 c33) i3 i4
  let t107 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => sliceAxis 0 1 (fun (r34 : Fin 8) => t106 i0 i1 i2 i3 r34) i4
  let t108 : Fin 2 → Fin 4 → Fin 1 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => fitAxis (concatAxis (fun (r35 : Fin 4) => t107 i0 i1 i2 r35 i4) (fun (r36 : Fin 4) => t74 i0 i1 i2 r36 i4)) i3
  let t109 : Fin 2 → Fin 4 → Fin 1 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t108 i0 i1 i2 i3 i4
  let t110 : Fin 2 → Fin 4 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t109 i0 i1 (0 : Fin 1) i2 i3
  let t111 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => sliceAxis 4 1 (fun (r37 : Fin 8) => t106 i0 i1 i2 i3 r37) i4
  let t112 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t111 i0 i1 i2 i3 i4
  let t113 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t112 i0 i1 (0 : Fin 1) i2 i3
  let t114 : Fin 8 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r38 : Fin 2) => flatRead (fun (r39 : Fin 4) => t110 r38 r39 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t115 : Fin 8 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (k40 : Fin 4), (t114 i0 i1 k40 * t71 i0 k40 i2))
  let t116 : Fin 2 → Fin 4 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r41 : Fin 8) => t115 r41 i2 i3) (i0.val * 4 + i1.val)
  let t117 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r42 : Fin 8) => t116 i0 i1 r42 i3) i2
  let t118 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 4 1 (fun (r43 : Fin 8) => t116 i0 i1 r43 i3) i2
  let t119 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t113 i0 i1 i2 i3 - t117 i0 i1 i2 i3)
  let t120 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r44 : Fin 2) => flatRead (fun (r45 : Fin 4) => t119 r44 r45 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t121 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (k46 : Fin 4), (t102 i0 i1 k46 * t120 i0 k46 i2))
  let t122 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r47 : Fin 8) => t121 r47 i2 i3) (i0.val * 4 + i1.val)
  let t123 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t118 i0 i1 i2 i3 + t122 i0 i1 i2 i3)
  let t124 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t123 i0 i1 i3 i4
  let t125 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r48 : Fin 1) => t124 i0 i1 r48 i2 i3) 0
  let t126 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t125 i0 i2 i1 i3
  t126

end

end TorchTitanProofs.Qwen35
