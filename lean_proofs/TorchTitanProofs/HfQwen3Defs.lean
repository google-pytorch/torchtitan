import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted HuggingFace Qwen3 Definitions
Auto-generated from unmodified `transformers.models.qwen3` (`qwen3_tiny` dims
`D=64, M=176, H=4, KV=2, HD=16, L=2`). All targets passed PyTorch eager validation. -/

namespace TorchTitanProofs.HF.Qwen3

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def hf_qwen3_rmsnorm {B S : ℕ} (p_weight : Fin 64 → ℝ) (hidden_states : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2) ^ 2
  let t1 : Fin B → Fin S → ℝ := fun i0 i1 => (∑ (r0 : Fin 64), t0 i0 i1 r0)
  let t2 : Fin B → Fin S → ℝ := fun i0 i1 => (64 : ℝ)
  let t3 : Fin B → Fin S → ℝ := fun i0 i1 => (t1 i0 i1 / t2 i0 i1)
  let t4 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => t3 i0 i1
  let t5 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => (t4 i0 i1 i2 + t5 i0 i1 i2)
  let t7 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t6 i0 i1 i2)
  let t8 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => t7 i0 i1 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2 * t8 i0 i1 i2)
  let t10 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => p_weight i2
  let t11 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t10 i0 i1 i2 * t9 i0 i1 i2)
  t11


noncomputable def hf_qwen3_rmsnorm_head {B S : ℕ} (p_weight : Fin 16 → ℝ) (hidden_states : Fin B → Fin S → Fin 4 → Fin 16 → ℝ) : Fin B → Fin S → Fin 4 → Fin 16 → ℝ :=
  let t0 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (hidden_states i0 i1 i2 i3) ^ 2
  let t1 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r0 : Fin 16), t0 i0 i1 i2 r0)
  let t2 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t1 i0 i1 i2 / t2 i0 i1 i2)
  let t4 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t3 i0 i1 i2
  let t5 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t4 i0 i1 i2 i3 + t5 i0 i1 i2 i3)
  let t7 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t6 i0 i1 i2 i3)
  let t8 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t7 i0 i1 i2 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (hidden_states i0 i1 i2 i3 * t8 i0 i1 i2 i3)
  let t10 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_weight i3
  let t11 : Fin B → Fin S → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t10 i0 i1 i2 i3 * t9 i0 i1 i2 i3)
  t11


noncomputable def hf_qwen3_mlp {B S : ℕ} (p_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_down_proj_weight : Fin 64 → Fin 176 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_gate_proj_weight i1 i0
  let t1 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin B) => flatRead (fun (r1 : Fin S) => x r0 r1 i1) (i0.val % S)) (i0.val / S)
  let t2 : Fin (S * B) → Fin 176 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t1 i0 k2 * t0 k2 i1))
  let t3 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin (S * B)) => t2 r3 i2) (i0.val * S + i1.val)
  let t4 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => silu (t3 i0 i1 i2)
  let t5 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_up_proj_weight i1 i0
  let t6 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r4 : Fin B) => flatRead (fun (r5 : Fin S) => x r4 r5 i1) (i0.val % S)) (i0.val / S)
  let t7 : Fin (S * B) → Fin 176 → ℝ := fun i0 i1 => (∑ (k6 : Fin 64), (t6 i0 k6 * t5 k6 i1))
  let t8 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin (S * B)) => t7 r7 i2) (i0.val * S + i1.val)
  let t9 : Fin B → Fin S → Fin 176 → ℝ := fun i0 i1 i2 => (t4 i0 i1 i2 * t8 i0 i1 i2)
  let t10 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_down_proj_weight i1 i0
  let t11 : Fin (S * B) → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r8 : Fin B) => flatRead (fun (r9 : Fin S) => t9 r8 r9 i1) (i0.val % S)) (i0.val / S)
  let t12 : Fin (S * B) → Fin 64 → ℝ := fun i0 i1 => (∑ (k10 : Fin 176), (t11 i0 k10 * t10 k10 i1))
  let t13 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r11 : Fin (S * B)) => t12 r11 i2) (i0.val * S + i1.val)
  t13


noncomputable def hf_qwen3_apply_rope (q : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) (k : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) : (Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) × (Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ) :=
  let t0 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t1 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t2 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (q i0 i1 i2 i3 * t1 i0 i1 i2 i3)
  let t3 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t4 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (k i0 i1 i2 i3 * t3 i0 i1 i2 i3)
  let t5 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r0 : Fin 16) => q i0 i1 i2 r0) i3
  let t6 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r1 : Fin 16) => q i0 i1 i2 r1) i3
  let t7 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t6 i0 i1 i2 i3)
  let t8 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r2 : Fin 8) => t7 i0 i1 i2 r2) (fun (r3 : Fin 8) => t5 i0 i1 i2 r3)) i3
  let t9 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r4 : Fin 16) => k i0 i1 i2 r4) i3
  let t10 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r5 : Fin 16) => k i0 i1 i2 r5) i3
  let t11 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t10 i0 i1 i2 i3)
  let t12 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r6 : Fin 8) => t11 i0 i1 i2 r6) (fun (r7 : Fin 8) => t9 i0 i1 i2 r7)) i3
  let t13 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t14 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t13 i0 (0 : Fin 1) i2 i3
  let t15 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t8 i0 i1 i2 i3 * t14 i0 i1 i2 i3)
  let t16 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t2 i0 i1 i2 i3 + t15 i0 i1 i2 i3)
  let t17 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t13 i0 (0 : Fin 1) i2 i3
  let t18 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t12 i0 i1 i2 i3 * t17 i0 i1 i2 i3)
  let t19 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t4 i0 i1 i2 i3 + t18 i0 i1 i2 i3)
  (t16, t19)

/-! ## From `hf_qwen3_attention.lean` -/

/-- Domain side-conditions (auto-collected from IR):
    - [nonzero] `div`: `t8 != 0`
    - [pos] `rsqrt`: `t12 > 0`
    - [nonzero] `div`: `t26 != 0`
    - [pos] `rsqrt`: `t30 > 0`
    - [pos] `mean`: `dim(16) > 0`
-/
noncomputable def hf_qwen3_attention (p_inner_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_q_norm_weight : Fin 16 → ℝ) (p_inner_k_norm_weight : Fin 16 → ℝ) (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_q_proj_weight i1 i0
  let t2 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 8) => hidden_states r0 r1 i1) (i0.val % 8)) (i0.val / 8)
  let t3 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t2 i0 k2 * t1 k2 i1))
  let t4 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin 16) => t3 r3 i2) (i0.val * 8 + i1.val)
  let t5 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r4 : Fin 64) => t4 i0 i1 r4) (i2.val * 16 + i3.val)
  let t6 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3) ^ 2
  let t7 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r5 : Fin 16), t6 i0 i1 i2 r5)
  let t8 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t9 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 / t8 i0 i1 i2)
  let t10 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t9 i0 i1 i2
  let t11 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t12 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t10 i0 i1 i2 i3 + t11 i0 i1 i2 i3)
  let t13 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t12 i0 i1 i2 i3)
  let t14 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t13 i0 i1 i2 (0 : Fin 1)
  let t15 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 * t14 i0 i1 i2 i3)
  let t16 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_q_norm_weight i3
  let t17 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t16 i0 i1 i2 i3 * t15 i0 i1 i2 i3)
  let t18 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t17 i0 i2 i1 i3
  let t19 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_k_proj_weight i1 i0
  let t20 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r6 : Fin 2) => flatRead (fun (r7 : Fin 8) => hidden_states r6 r7 i1) (i0.val % 8)) (i0.val / 8)
  let t21 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k8 : Fin 64), (t20 i0 k8 * t19 k8 i1))
  let t22 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r9 : Fin 16) => t21 r9 i2) (i0.val * 8 + i1.val)
  let t23 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r10 : Fin 32) => t22 i0 i1 r10) (i2.val * 16 + i3.val)
  let t24 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t23 i0 i1 i2 i3) ^ 2
  let t25 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (∑ (r11 : Fin 16), t24 i0 i1 i2 r11)
  let t26 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t27 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2 / t26 i0 i1 i2)
  let t28 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t27 i0 i1 i2
  let t29 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t30 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t28 i0 i1 i2 i3 + t29 i0 i1 i2 i3)
  let t31 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t30 i0 i1 i2 i3)
  let t32 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t31 i0 i1 i2 (0 : Fin 1)
  let t33 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t23 i0 i1 i2 i3 * t32 i0 i1 i2 i3)
  let t34 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_k_norm_weight i3
  let t35 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t34 i0 i1 i2 i3 * t33 i0 i1 i2 i3)
  let t36 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t35 i0 i2 i1 i3
  let t37 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_v_proj_weight i1 i0
  let t38 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r12 : Fin 2) => flatRead (fun (r13 : Fin 8) => hidden_states r12 r13 i1) (i0.val % 8)) (i0.val / 8)
  let t39 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k14 : Fin 64), (t38 i0 k14 * t37 k14 i1))
  let t40 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r15 : Fin 16) => t39 r15 i2) (i0.val * 8 + i1.val)
  let t41 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r16 : Fin 32) => t40 i0 i1 r16) (i2.val * 16 + i3.val)
  let t42 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t41 i0 i2 i1 i3
  let t43 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r17 : Fin 16) => t18 i0 i1 i2 r17) i3
  let t44 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r18 : Fin 16) => t18 i0 i1 i2 r18) i3
  let t45 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t44 i0 i1 i2 i3)
  let t46 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r19 : Fin 8) => t45 i0 i1 i2 r19) (fun (r20 : Fin 8) => t43 i0 i1 i2 r20)) i3
  let t47 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r21 : Fin 16) => t36 i0 i1 i2 r21) i3
  let t48 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r22 : Fin 16) => t36 i0 i1 i2 r22) i3
  let t49 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t48 i0 i1 i2 i3)
  let t50 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r23 : Fin 8) => t49 i0 i1 i2 r23) (fun (r24 : Fin 8) => t47 i0 i1 i2 r24)) i3
  let t51 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t52 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t51 i0 (0 : Fin 1) i2 i3
  let t53 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 * t52 i0 i1 i2 i3)
  let t54 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t51 i0 (0 : Fin 1) i2 i3
  let t55 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t36 i0 i1 i2 i3 * t54 i0 i1 i2 i3)
  let t56 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t57 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t56 i0 (0 : Fin 1) i2 i3
  let t58 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t46 i0 i1 i2 i3 * t57 i0 i1 i2 i3)
  let t59 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 + t58 i0 i1 i2 i3)
  let t60 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t56 i0 (0 : Fin 1) i2 i3
  let t61 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t50 i0 i1 i2 i3 * t60 i0 i1 i2 i3)
  let t62 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t55 i0 i1 i2 i3 + t61 i0 i1 i2 i3)
  let t63 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t42 i0 i1 i3 i4
  let t64 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t63 i0 i1 (0 : Fin 1) i3 i4
  let t65 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t62 i0 i1 i3 i4
  let t66 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t65 i0 i1 (0 : Fin 1) i3 i4
  let t67 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r25 : Fin 2) => flatRead (fun (r26 : Fin 4) => t59 r25 r26 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t68 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r27 : Fin 2) => flatRead (fun (r28 : Fin 2) => t64 i0 r27 r28 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t69 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 2) => t66 i0 r29 r30 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t70 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t69 i0 i1 i3 i2
  let t71 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r31 : Fin 2) => flatRead (fun (r32 : Fin 4) => t70 r31 r32 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t72 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k33 : Fin 16), (t67 i0 i1 k33 * t71 i0 k33 i2))
  let t73 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r34 : Fin 8) => t72 r34 i2 i3) (i0.val * 4 + i1.val)
  let t74 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t75 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t73 i0 i1 i2 i3 * t74 i0 i1 i2 i3)
  let t76 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r35 : Fin 8) => t75 i0 i1 i2 r35) (fun (r36 : Fin 8) => t0 i0 i1 i2 r36) i3
  let t77 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r37 : Fin 2) => flatRead (fun (r38 : Fin 4) => t68 r37 r38 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t78 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r39 : Fin 2) => flatRead (fun (r40 : Fin 4) => t76 r39 r40 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t79 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k41 : Fin 8), (t78 i0 i1 k41 * t77 i0 k41 i2))
  let t80 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r42 : Fin 8) => t79 r42 i2 i3) (i0.val * 4 + i1.val)
  let t81 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t80 i0 i2 i1 i3
  let t82 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r43 : Fin 4) => flatRead (fun (r44 : Fin 16) => t81 i0 i1 r43 r44) (i2.val % 16)) (i2.val / 16)
  let t83 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_o_proj_weight i1 i0
  let t84 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r45 : Fin 2) => flatRead (fun (r46 : Fin 8) => t82 r45 r46 i1) (i0.val % 8)) (i0.val / 8)
  let t85 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k47 : Fin 64), (t84 i0 k47 * t83 k47 i1))
  let t86 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r48 : Fin 16) => t85 r48 i2) (i0.val * 8 + i1.val)
  t86


noncomputable def hf_qwen3_decoder_layer (p_inner_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_self_attn_q_norm_weight : Fin 16 → ℝ) (p_inner_self_attn_k_norm_weight : Fin 16 → ℝ) (p_inner_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_input_layernorm_weight : Fin 64 → ℝ) (p_inner_post_attention_layernorm_weight : Fin 64 → ℝ) (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2) ^ 2
  let t2 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r0 : Fin 64), t1 i0 i1 r0)
  let t3 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t4 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t2 i0 i1 / t3 i0 i1)
  let t5 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t4 i0 i1
  let t6 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t7 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t5 i0 i1 i2 + t6 i0 i1 i2)
  let t8 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t7 i0 i1 i2)
  let t9 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t8 i0 i1 (0 : Fin 1)
  let t10 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2 * t9 i0 i1 i2)
  let t11 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_input_layernorm_weight i2
  let t12 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t11 i0 i1 i2 * t10 i0 i1 i2)
  let t13 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_self_attn_q_proj_weight i1 i0
  let t14 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r1 : Fin 2) => flatRead (fun (r2 : Fin 8) => t12 r1 r2 i1) (i0.val % 8)) (i0.val / 8)
  let t15 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k3 : Fin 64), (t14 i0 k3 * t13 k3 i1))
  let t16 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r4 : Fin 16) => t15 r4 i2) (i0.val * 8 + i1.val)
  let t17 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r5 : Fin 64) => t16 i0 i1 r5) (i2.val * 16 + i3.val)
  let t18 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t17 i0 i1 i2 i3) ^ 2
  let t19 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r6 : Fin 16), t18 i0 i1 i2 r6)
  let t20 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t21 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (t19 i0 i1 i2 / t20 i0 i1 i2)
  let t22 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t21 i0 i1 i2
  let t23 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t24 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t22 i0 i1 i2 i3 + t23 i0 i1 i2 i3)
  let t25 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t24 i0 i1 i2 i3)
  let t26 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t25 i0 i1 i2 (0 : Fin 1)
  let t27 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t17 i0 i1 i2 i3 * t26 i0 i1 i2 i3)
  let t28 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_self_attn_q_norm_weight i3
  let t29 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t28 i0 i1 i2 i3 * t27 i0 i1 i2 i3)
  let t30 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t29 i0 i2 i1 i3
  let t31 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_self_attn_k_proj_weight i1 i0
  let t32 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r7 : Fin 2) => flatRead (fun (r8 : Fin 8) => t12 r7 r8 i1) (i0.val % 8)) (i0.val / 8)
  let t33 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k9 : Fin 64), (t32 i0 k9 * t31 k9 i1))
  let t34 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r10 : Fin 16) => t33 r10 i2) (i0.val * 8 + i1.val)
  let t35 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r11 : Fin 32) => t34 i0 i1 r11) (i2.val * 16 + i3.val)
  let t36 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t35 i0 i1 i2 i3) ^ 2
  let t37 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (∑ (r12 : Fin 16), t36 i0 i1 i2 r12)
  let t38 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t39 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (t37 i0 i1 i2 / t38 i0 i1 i2)
  let t40 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t39 i0 i1 i2
  let t41 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t42 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t40 i0 i1 i2 i3 + t41 i0 i1 i2 i3)
  let t43 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t42 i0 i1 i2 i3)
  let t44 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t43 i0 i1 i2 (0 : Fin 1)
  let t45 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t35 i0 i1 i2 i3 * t44 i0 i1 i2 i3)
  let t46 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_self_attn_k_norm_weight i3
  let t47 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t46 i0 i1 i2 i3 * t45 i0 i1 i2 i3)
  let t48 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t47 i0 i2 i1 i3
  let t49 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_self_attn_v_proj_weight i1 i0
  let t50 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r13 : Fin 2) => flatRead (fun (r14 : Fin 8) => t12 r13 r14 i1) (i0.val % 8)) (i0.val / 8)
  let t51 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k15 : Fin 64), (t50 i0 k15 * t49 k15 i1))
  let t52 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r16 : Fin 16) => t51 r16 i2) (i0.val * 8 + i1.val)
  let t53 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r17 : Fin 32) => t52 i0 i1 r17) (i2.val * 16 + i3.val)
  let t54 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t53 i0 i2 i1 i3
  let t55 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r18 : Fin 16) => t30 i0 i1 i2 r18) i3
  let t56 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r19 : Fin 16) => t30 i0 i1 i2 r19) i3
  let t57 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t56 i0 i1 i2 i3)
  let t58 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r20 : Fin 8) => t57 i0 i1 i2 r20) (fun (r21 : Fin 8) => t55 i0 i1 i2 r21)) i3
  let t59 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r22 : Fin 16) => t48 i0 i1 i2 r22) i3
  let t60 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r23 : Fin 16) => t48 i0 i1 i2 r23) i3
  let t61 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t60 i0 i1 i2 i3)
  let t62 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r24 : Fin 8) => t61 i0 i1 i2 r24) (fun (r25 : Fin 8) => t59 i0 i1 i2 r25)) i3
  let t63 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t64 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t63 i0 (0 : Fin 1) i2 i3
  let t65 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t30 i0 i1 i2 i3 * t64 i0 i1 i2 i3)
  let t66 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t63 i0 (0 : Fin 1) i2 i3
  let t67 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t48 i0 i1 i2 i3 * t66 i0 i1 i2 i3)
  let t68 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t69 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t68 i0 (0 : Fin 1) i2 i3
  let t70 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t58 i0 i1 i2 i3 * t69 i0 i1 i2 i3)
  let t71 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t65 i0 i1 i2 i3 + t70 i0 i1 i2 i3)
  let t72 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t68 i0 (0 : Fin 1) i2 i3
  let t73 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t62 i0 i1 i2 i3 * t72 i0 i1 i2 i3)
  let t74 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t67 i0 i1 i2 i3 + t73 i0 i1 i2 i3)
  let t75 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t54 i0 i1 i3 i4
  let t76 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t75 i0 i1 (0 : Fin 1) i3 i4
  let t77 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t74 i0 i1 i3 i4
  let t78 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t77 i0 i1 (0 : Fin 1) i3 i4
  let t79 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r26 : Fin 2) => flatRead (fun (r27 : Fin 4) => t71 r26 r27 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t80 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r28 : Fin 2) => flatRead (fun (r29 : Fin 2) => t76 i0 r28 r29 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t81 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r30 : Fin 2) => flatRead (fun (r31 : Fin 2) => t78 i0 r30 r31 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t82 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t81 i0 i1 i3 i2
  let t83 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r32 : Fin 2) => flatRead (fun (r33 : Fin 4) => t82 r32 r33 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t84 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k34 : Fin 16), (t79 i0 i1 k34 * t83 i0 k34 i2))
  let t85 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r35 : Fin 8) => t84 r35 i2 i3) (i0.val * 4 + i1.val)
  let t86 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t87 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t85 i0 i1 i2 i3 * t86 i0 i1 i2 i3)
  let t88 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r36 : Fin 8) => t87 i0 i1 i2 r36) (fun (r37 : Fin 8) => t0 i0 i1 i2 r37) i3
  let t89 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r38 : Fin 2) => flatRead (fun (r39 : Fin 4) => t80 r38 r39 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t90 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r40 : Fin 2) => flatRead (fun (r41 : Fin 4) => t88 r40 r41 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t91 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k42 : Fin 8), (t90 i0 i1 k42 * t89 i0 k42 i2))
  let t92 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r43 : Fin 8) => t91 r43 i2 i3) (i0.val * 4 + i1.val)
  let t93 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t92 i0 i2 i1 i3
  let t94 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r44 : Fin 4) => flatRead (fun (r45 : Fin 16) => t93 i0 i1 r44 r45) (i2.val % 16)) (i2.val / 16)
  let t95 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_self_attn_o_proj_weight i1 i0
  let t96 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r46 : Fin 2) => flatRead (fun (r47 : Fin 8) => t94 r46 r47 i1) (i0.val % 8)) (i0.val / 8)
  let t97 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k48 : Fin 64), (t96 i0 k48 * t95 k48 i1))
  let t98 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r49 : Fin 16) => t97 r49 i2) (i0.val * 8 + i1.val)
  let t99 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2 + t98 i0 i1 i2)
  let t100 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t99 i0 i1 i2) ^ 2
  let t101 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r50 : Fin 64), t100 i0 i1 r50)
  let t102 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t103 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t101 i0 i1 / t102 i0 i1)
  let t104 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t103 i0 i1
  let t105 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t106 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t104 i0 i1 i2 + t105 i0 i1 i2)
  let t107 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t106 i0 i1 i2)
  let t108 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t107 i0 i1 (0 : Fin 1)
  let t109 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t99 i0 i1 i2 * t108 i0 i1 i2)
  let t110 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_post_attention_layernorm_weight i2
  let t111 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t110 i0 i1 i2 * t109 i0 i1 i2)
  let t112 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_mlp_gate_proj_weight i1 i0
  let t113 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r51 : Fin 2) => flatRead (fun (r52 : Fin 8) => t111 r51 r52 i1) (i0.val % 8)) (i0.val / 8)
  let t114 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k53 : Fin 64), (t113 i0 k53 * t112 k53 i1))
  let t115 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r54 : Fin 16) => t114 r54 i2) (i0.val * 8 + i1.val)
  let t116 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t115 i0 i1 i2)
  let t117 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_mlp_up_proj_weight i1 i0
  let t118 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r55 : Fin 2) => flatRead (fun (r56 : Fin 8) => t111 r55 r56 i1) (i0.val % 8)) (i0.val / 8)
  let t119 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k57 : Fin 64), (t118 i0 k57 * t117 k57 i1))
  let t120 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r58 : Fin 16) => t119 r58 i2) (i0.val * 8 + i1.val)
  let t121 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t116 i0 i1 i2 * t120 i0 i1 i2)
  let t122 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_mlp_down_proj_weight i1 i0
  let t123 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r59 : Fin 2) => flatRead (fun (r60 : Fin 8) => t121 r59 r60 i1) (i0.val % 8)) (i0.val / 8)
  let t124 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k61 : Fin 176), (t123 i0 k61 * t122 k61 i1))
  let t125 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r62 : Fin 16) => t124 r62 i2) (i0.val * 8 + i1.val)
  let t126 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t99 i0 i1 i2 + t125 i0 i1 i2)
  t126

noncomputable def hf_qwen3_causal_lm_exact (p_inner_model_embed_tokens_weight : Fin 256 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_q_norm_weight : Fin 16 → ℝ) (p_inner_model_layers_0_self_attn_k_norm_weight : Fin 16 → ℝ) (p_inner_model_layers_0_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_0_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_0_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_model_layers_0_input_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_0_post_attention_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_q_norm_weight : Fin 16 → ℝ) (p_inner_model_layers_1_self_attn_k_norm_weight : Fin 16 → ℝ) (p_inner_model_layers_1_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_1_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_1_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_model_layers_1_input_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_1_post_attention_layernorm_weight : Fin 64 → ℝ) (p_inner_model_norm_weight : Fin 64 → ℝ) (p_inner_lm_head_weight : Fin 256 → Fin 64 → ℝ) (b_inner_model_rotary_emb_inv_freq : Fin 8 → ℝ) (b_inner_model_rotary_emb_original_inv_freq : Fin 8 → ℝ) (input_ids : Fin 2 → Fin 8 → ℤ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 256 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (0 : ℤ)
  let t2 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (256 : ℤ)
  let t3 : Fin 2 → Fin 8 → Bool := fun i0 i1 => (decide ((input_ids i0 i1) < (t1 i0 i1)))
  let t4 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (input_ids i0 i1 + t2 i0 i1)
  let t5 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (if t3 i0 i1 then t4 i0 i1 else input_ids i0 i1)
  let t6 : Fin 2 → Fin 8 → Fin 1 → ℤ := fun i0 i1 i2 => t5 i0 i1
  let t7 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => gather1d (fun (g0 : Fin 256) => p_inner_lm_head_weight g0 i2) (t6 i0 i1 (0 : Fin 1))
  let t8 : Fin 8 → ℤ := fun i0 => (i0.val : ℤ)
  let t9 : Fin 8 → ℤ := fun i0 => (0 : ℤ)
  let t10 : Fin 8 → ℤ := fun i0 => (t8 i0 + t9 i0)
  let t11 : Fin 1 → Fin 8 → ℤ := fun i0 i1 => t10 i1
  let t12 : Fin 1 → Fin 8 → Fin 1 → ℤ := fun i0 i1 i2 => t11 i0 i1
  let t13 : Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => intToReal (t12 i0 i1 i2)
  let t14 : Fin 1 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => t13 i0 i1 (0 : Fin 1)
  let t15 : Fin 1 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => b_inner_model_rotary_emb_inv_freq i2
  let t16 : Fin 1 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (t14 i0 i1 i2 * t15 i0 i1 i2)
  let t17 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => fitAxis (concatAxis (fun (r1 : Fin 8) => t16 i0 i1 r1) (fun (r2 : Fin 8) => t16 i0 i1 r2)) i2
  let t18 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => Real.cos (t17 i0 i1 i2)
  let t19 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (1 : ℝ)
  let t20 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (t18 i0 i1 i2 * t19 i0 i1 i2)
  let t21 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => Real.sin (t17 i0 i1 i2)
  let t22 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (1 : ℝ)
  let t23 : Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (t21 i0 i1 i2 * t22 i0 i1 i2)
  let t24 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2) ^ 2
  let t25 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r3 : Fin 64), t24 i0 i1 r3)
  let t26 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t27 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t25 i0 i1 / t26 i0 i1)
  let t28 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t27 i0 i1
  let t29 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t30 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t28 i0 i1 i2 + t29 i0 i1 i2)
  let t31 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t30 i0 i1 i2)
  let t32 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t31 i0 i1 (0 : Fin 1)
  let t33 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 * t32 i0 i1 i2)
  let t34 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_0_input_layernorm_weight i2
  let t35 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t34 i0 i1 i2 * t33 i0 i1 i2)
  let t36 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_q_proj_weight i1 i0
  let t37 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r4 : Fin 2) => flatRead (fun (r5 : Fin 8) => t35 r4 r5 i1) (i0.val % 8)) (i0.val / 8)
  let t38 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k6 : Fin 64), (t37 i0 k6 * t36 k6 i1))
  let t39 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 16) => t38 r7 i2) (i0.val * 8 + i1.val)
  let t40 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r8 : Fin 64) => t39 i0 i1 r8) (i2.val * 16 + i3.val)
  let t41 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t40 i0 i1 i2 i3) ^ 2
  let t42 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r9 : Fin 16), t41 i0 i1 i2 r9)
  let t43 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t44 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (t42 i0 i1 i2 / t43 i0 i1 i2)
  let t45 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t44 i0 i1 i2
  let t46 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t47 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t45 i0 i1 i2 i3 + t46 i0 i1 i2 i3)
  let t48 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t47 i0 i1 i2 i3)
  let t49 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t48 i0 i1 i2 (0 : Fin 1)
  let t50 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t40 i0 i1 i2 i3 * t49 i0 i1 i2 i3)
  let t51 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_model_layers_0_self_attn_q_norm_weight i3
  let t52 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t51 i0 i1 i2 i3 * t50 i0 i1 i2 i3)
  let t53 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t52 i0 i2 i1 i3
  let t54 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_k_proj_weight i1 i0
  let t55 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r10 : Fin 2) => flatRead (fun (r11 : Fin 8) => t35 r10 r11 i1) (i0.val % 8)) (i0.val / 8)
  let t56 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k12 : Fin 64), (t55 i0 k12 * t54 k12 i1))
  let t57 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r13 : Fin 16) => t56 r13 i2) (i0.val * 8 + i1.val)
  let t58 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r14 : Fin 32) => t57 i0 i1 r14) (i2.val * 16 + i3.val)
  let t59 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t58 i0 i1 i2 i3) ^ 2
  let t60 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (∑ (r15 : Fin 16), t59 i0 i1 i2 r15)
  let t61 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t62 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (t60 i0 i1 i2 / t61 i0 i1 i2)
  let t63 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t62 i0 i1 i2
  let t64 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t65 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t63 i0 i1 i2 i3 + t64 i0 i1 i2 i3)
  let t66 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t65 i0 i1 i2 i3)
  let t67 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t66 i0 i1 i2 (0 : Fin 1)
  let t68 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t58 i0 i1 i2 i3 * t67 i0 i1 i2 i3)
  let t69 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_model_layers_0_self_attn_k_norm_weight i3
  let t70 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t69 i0 i1 i2 i3 * t68 i0 i1 i2 i3)
  let t71 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t70 i0 i2 i1 i3
  let t72 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_v_proj_weight i1 i0
  let t73 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r16 : Fin 2) => flatRead (fun (r17 : Fin 8) => t35 r16 r17 i1) (i0.val % 8)) (i0.val / 8)
  let t74 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k18 : Fin 64), (t73 i0 k18 * t72 k18 i1))
  let t75 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r19 : Fin 16) => t74 r19 i2) (i0.val * 8 + i1.val)
  let t76 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r20 : Fin 32) => t75 i0 i1 r20) (i2.val * 16 + i3.val)
  let t77 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t76 i0 i2 i1 i3
  let t78 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r21 : Fin 16) => t53 i0 i1 i2 r21) i3
  let t79 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r22 : Fin 16) => t53 i0 i1 i2 r22) i3
  let t80 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t79 i0 i1 i2 i3)
  let t81 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r23 : Fin 8) => t80 i0 i1 i2 r23) (fun (r24 : Fin 8) => t78 i0 i1 i2 r24)) i3
  let t82 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r25 : Fin 16) => t71 i0 i1 i2 r25) i3
  let t83 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r26 : Fin 16) => t71 i0 i1 i2 r26) i3
  let t84 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t83 i0 i1 i2 i3)
  let t85 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r27 : Fin 8) => t84 i0 i1 i2 r27) (fun (r28 : Fin 8) => t82 i0 i1 i2 r28)) i3
  let t86 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i0 i2 i3
  let t87 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t86 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t88 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 * t87 i0 i1 i2 i3)
  let t89 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t86 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t90 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t71 i0 i1 i2 i3 * t89 i0 i1 i2 i3)
  let t91 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t23 i0 i2 i3
  let t92 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t91 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t93 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t81 i0 i1 i2 i3 * t92 i0 i1 i2 i3)
  let t94 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t88 i0 i1 i2 i3 + t93 i0 i1 i2 i3)
  let t95 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t91 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t96 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t85 i0 i1 i2 i3 * t95 i0 i1 i2 i3)
  let t97 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t90 i0 i1 i2 i3 + t96 i0 i1 i2 i3)
  let t98 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t77 i0 i1 i3 i4
  let t99 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t98 i0 i1 (0 : Fin 1) i3 i4
  let t100 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t97 i0 i1 i3 i4
  let t101 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t100 i0 i1 (0 : Fin 1) i3 i4
  let t102 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 4) => t94 r29 r30 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t103 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r31 : Fin 2) => flatRead (fun (r32 : Fin 2) => t99 i0 r31 r32 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t104 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r33 : Fin 2) => flatRead (fun (r34 : Fin 2) => t101 i0 r33 r34 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t105 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t104 i0 i1 i3 i2
  let t106 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r35 : Fin 2) => flatRead (fun (r36 : Fin 4) => t105 r35 r36 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t107 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k37 : Fin 16), (t102 i0 i1 k37 * t106 i0 k37 i2))
  let t108 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r38 : Fin 8) => t107 r38 i2 i3) (i0.val * 4 + i1.val)
  let t109 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t110 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t108 i0 i1 i2 i3 * t109 i0 i1 i2 i3)
  let t111 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r39 : Fin 8) => t110 i0 i1 i2 r39) (fun (r40 : Fin 8) => t0 i0 i1 i2 r40) i3
  let t112 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r41 : Fin 2) => flatRead (fun (r42 : Fin 4) => t103 r41 r42 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t113 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r43 : Fin 2) => flatRead (fun (r44 : Fin 4) => t111 r43 r44 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t114 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k45 : Fin 8), (t113 i0 i1 k45 * t112 i0 k45 i2))
  let t115 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r46 : Fin 8) => t114 r46 i2 i3) (i0.val * 4 + i1.val)
  let t116 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t115 i0 i2 i1 i3
  let t117 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r47 : Fin 4) => flatRead (fun (r48 : Fin 16) => t116 i0 i1 r47 r48) (i2.val % 16)) (i2.val / 16)
  let t118 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_o_proj_weight i1 i0
  let t119 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r49 : Fin 2) => flatRead (fun (r50 : Fin 8) => t117 r49 r50 i1) (i0.val % 8)) (i0.val / 8)
  let t120 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k51 : Fin 64), (t119 i0 k51 * t118 k51 i1))
  let t121 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r52 : Fin 16) => t120 r52 i2) (i0.val * 8 + i1.val)
  let t122 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 + t121 i0 i1 i2)
  let t123 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t122 i0 i1 i2) ^ 2
  let t124 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r53 : Fin 64), t123 i0 i1 r53)
  let t125 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t126 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t124 i0 i1 / t125 i0 i1)
  let t127 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t126 i0 i1
  let t128 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t129 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t127 i0 i1 i2 + t128 i0 i1 i2)
  let t130 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t129 i0 i1 i2)
  let t131 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t130 i0 i1 (0 : Fin 1)
  let t132 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t122 i0 i1 i2 * t131 i0 i1 i2)
  let t133 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_0_post_attention_layernorm_weight i2
  let t134 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t133 i0 i1 i2 * t132 i0 i1 i2)
  let t135 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_gate_proj_weight i1 i0
  let t136 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r54 : Fin 2) => flatRead (fun (r55 : Fin 8) => t134 r54 r55 i1) (i0.val % 8)) (i0.val / 8)
  let t137 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k56 : Fin 64), (t136 i0 k56 * t135 k56 i1))
  let t138 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r57 : Fin 16) => t137 r57 i2) (i0.val * 8 + i1.val)
  let t139 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t138 i0 i1 i2)
  let t140 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_up_proj_weight i1 i0
  let t141 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r58 : Fin 2) => flatRead (fun (r59 : Fin 8) => t134 r58 r59 i1) (i0.val % 8)) (i0.val / 8)
  let t142 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k60 : Fin 64), (t141 i0 k60 * t140 k60 i1))
  let t143 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r61 : Fin 16) => t142 r61 i2) (i0.val * 8 + i1.val)
  let t144 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t139 i0 i1 i2 * t143 i0 i1 i2)
  let t145 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_down_proj_weight i1 i0
  let t146 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r62 : Fin 2) => flatRead (fun (r63 : Fin 8) => t144 r62 r63 i1) (i0.val % 8)) (i0.val / 8)
  let t147 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k64 : Fin 176), (t146 i0 k64 * t145 k64 i1))
  let t148 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r65 : Fin 16) => t147 r65 i2) (i0.val * 8 + i1.val)
  let t149 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t122 i0 i1 i2 + t148 i0 i1 i2)
  let t150 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t149 i0 i1 i2) ^ 2
  let t151 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r66 : Fin 64), t150 i0 i1 r66)
  let t152 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t153 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t151 i0 i1 / t152 i0 i1)
  let t154 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t153 i0 i1
  let t155 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t156 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t154 i0 i1 i2 + t155 i0 i1 i2)
  let t157 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t156 i0 i1 i2)
  let t158 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t157 i0 i1 (0 : Fin 1)
  let t159 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t149 i0 i1 i2 * t158 i0 i1 i2)
  let t160 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_1_input_layernorm_weight i2
  let t161 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t160 i0 i1 i2 * t159 i0 i1 i2)
  let t162 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_q_proj_weight i1 i0
  let t163 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r67 : Fin 2) => flatRead (fun (r68 : Fin 8) => t161 r67 r68 i1) (i0.val % 8)) (i0.val / 8)
  let t164 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k69 : Fin 64), (t163 i0 k69 * t162 k69 i1))
  let t165 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r70 : Fin 16) => t164 r70 i2) (i0.val * 8 + i1.val)
  let t166 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r71 : Fin 64) => t165 i0 i1 r71) (i2.val * 16 + i3.val)
  let t167 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t166 i0 i1 i2 i3) ^ 2
  let t168 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r72 : Fin 16), t167 i0 i1 i2 r72)
  let t169 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t170 : Fin 2 → Fin 8 → Fin 4 → ℝ := fun i0 i1 i2 => (t168 i0 i1 i2 / t169 i0 i1 i2)
  let t171 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t170 i0 i1 i2
  let t172 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t173 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t171 i0 i1 i2 i3 + t172 i0 i1 i2 i3)
  let t174 : Fin 2 → Fin 8 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t173 i0 i1 i2 i3)
  let t175 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t174 i0 i1 i2 (0 : Fin 1)
  let t176 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t166 i0 i1 i2 i3 * t175 i0 i1 i2 i3)
  let t177 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_model_layers_1_self_attn_q_norm_weight i3
  let t178 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t177 i0 i1 i2 i3 * t176 i0 i1 i2 i3)
  let t179 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t178 i0 i2 i1 i3
  let t180 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_k_proj_weight i1 i0
  let t181 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r73 : Fin 2) => flatRead (fun (r74 : Fin 8) => t161 r73 r74 i1) (i0.val % 8)) (i0.val / 8)
  let t182 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k75 : Fin 64), (t181 i0 k75 * t180 k75 i1))
  let t183 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r76 : Fin 16) => t182 r76 i2) (i0.val * 8 + i1.val)
  let t184 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r77 : Fin 32) => t183 i0 i1 r77) (i2.val * 16 + i3.val)
  let t185 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t184 i0 i1 i2 i3) ^ 2
  let t186 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (∑ (r78 : Fin 16), t185 i0 i1 i2 r78)
  let t187 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t188 : Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => (t186 i0 i1 i2 / t187 i0 i1 i2)
  let t189 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t188 i0 i1 i2
  let t190 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t191 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t189 i0 i1 i2 i3 + t190 i0 i1 i2 i3)
  let t192 : Fin 2 → Fin 8 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t191 i0 i1 i2 i3)
  let t193 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t192 i0 i1 i2 (0 : Fin 1)
  let t194 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t184 i0 i1 i2 i3 * t193 i0 i1 i2 i3)
  let t195 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => p_inner_model_layers_1_self_attn_k_norm_weight i3
  let t196 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t195 i0 i1 i2 i3 * t194 i0 i1 i2 i3)
  let t197 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t196 i0 i2 i1 i3
  let t198 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_v_proj_weight i1 i0
  let t199 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r79 : Fin 2) => flatRead (fun (r80 : Fin 8) => t161 r79 r80 i1) (i0.val % 8)) (i0.val / 8)
  let t200 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k81 : Fin 64), (t199 i0 k81 * t198 k81 i1))
  let t201 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r82 : Fin 16) => t200 r82 i2) (i0.val * 8 + i1.val)
  let t202 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r83 : Fin 32) => t201 i0 i1 r83) (i2.val * 16 + i3.val)
  let t203 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t202 i0 i2 i1 i3
  let t204 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r84 : Fin 16) => t179 i0 i1 i2 r84) i3
  let t205 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r85 : Fin 16) => t179 i0 i1 i2 r85) i3
  let t206 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t205 i0 i1 i2 i3)
  let t207 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r86 : Fin 8) => t206 i0 i1 i2 r86) (fun (r87 : Fin 8) => t204 i0 i1 i2 r87)) i3
  let t208 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r88 : Fin 16) => t197 i0 i1 i2 r88) i3
  let t209 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r89 : Fin 16) => t197 i0 i1 i2 r89) i3
  let t210 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t209 i0 i1 i2 i3)
  let t211 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r90 : Fin 8) => t210 i0 i1 i2 r90) (fun (r91 : Fin 8) => t208 i0 i1 i2 r91)) i3
  let t212 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i0 i2 i3
  let t213 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t212 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t214 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t179 i0 i1 i2 i3 * t213 i0 i1 i2 i3)
  let t215 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t212 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t216 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t197 i0 i1 i2 i3 * t215 i0 i1 i2 i3)
  let t217 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t23 i0 i2 i3
  let t218 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t217 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t219 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t207 i0 i1 i2 i3 * t218 i0 i1 i2 i3)
  let t220 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t214 i0 i1 i2 i3 + t219 i0 i1 i2 i3)
  let t221 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t217 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t222 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t211 i0 i1 i2 i3 * t221 i0 i1 i2 i3)
  let t223 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t216 i0 i1 i2 i3 + t222 i0 i1 i2 i3)
  let t224 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t203 i0 i1 i3 i4
  let t225 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t224 i0 i1 (0 : Fin 1) i3 i4
  let t226 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t223 i0 i1 i3 i4
  let t227 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t226 i0 i1 (0 : Fin 1) i3 i4
  let t228 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r92 : Fin 2) => flatRead (fun (r93 : Fin 4) => t220 r92 r93 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t229 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r94 : Fin 2) => flatRead (fun (r95 : Fin 2) => t225 i0 r94 r95 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t230 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r96 : Fin 2) => flatRead (fun (r97 : Fin 2) => t227 i0 r96 r97 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t231 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t230 i0 i1 i3 i2
  let t232 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r98 : Fin 2) => flatRead (fun (r99 : Fin 4) => t231 r98 r99 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t233 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k100 : Fin 16), (t228 i0 i1 k100 * t232 i0 k100 i2))
  let t234 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r101 : Fin 8) => t233 r101 i2 i3) (i0.val * 4 + i1.val)
  let t235 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t236 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t234 i0 i1 i2 i3 * t235 i0 i1 i2 i3)
  let t237 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r102 : Fin 8) => t236 i0 i1 i2 r102) (fun (r103 : Fin 8) => t0 i0 i1 i2 r103) i3
  let t238 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r104 : Fin 2) => flatRead (fun (r105 : Fin 4) => t229 r104 r105 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t239 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r106 : Fin 2) => flatRead (fun (r107 : Fin 4) => t237 r106 r107 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t240 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k108 : Fin 8), (t239 i0 i1 k108 * t238 i0 k108 i2))
  let t241 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r109 : Fin 8) => t240 r109 i2 i3) (i0.val * 4 + i1.val)
  let t242 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t241 i0 i2 i1 i3
  let t243 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r110 : Fin 4) => flatRead (fun (r111 : Fin 16) => t242 i0 i1 r110 r111) (i2.val % 16)) (i2.val / 16)
  let t244 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_o_proj_weight i1 i0
  let t245 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r112 : Fin 2) => flatRead (fun (r113 : Fin 8) => t243 r112 r113 i1) (i0.val % 8)) (i0.val / 8)
  let t246 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k114 : Fin 64), (t245 i0 k114 * t244 k114 i1))
  let t247 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r115 : Fin 16) => t246 r115 i2) (i0.val * 8 + i1.val)
  let t248 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t149 i0 i1 i2 + t247 i0 i1 i2)
  let t249 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t248 i0 i1 i2) ^ 2
  let t250 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r116 : Fin 64), t249 i0 i1 r116)
  let t251 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t252 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t250 i0 i1 / t251 i0 i1)
  let t253 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t252 i0 i1
  let t254 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t255 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t253 i0 i1 i2 + t254 i0 i1 i2)
  let t256 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t255 i0 i1 i2)
  let t257 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t256 i0 i1 (0 : Fin 1)
  let t258 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t248 i0 i1 i2 * t257 i0 i1 i2)
  let t259 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_1_post_attention_layernorm_weight i2
  let t260 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t259 i0 i1 i2 * t258 i0 i1 i2)
  let t261 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_gate_proj_weight i1 i0
  let t262 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r117 : Fin 2) => flatRead (fun (r118 : Fin 8) => t260 r117 r118 i1) (i0.val % 8)) (i0.val / 8)
  let t263 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k119 : Fin 64), (t262 i0 k119 * t261 k119 i1))
  let t264 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r120 : Fin 16) => t263 r120 i2) (i0.val * 8 + i1.val)
  let t265 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t264 i0 i1 i2)
  let t266 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_up_proj_weight i1 i0
  let t267 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r121 : Fin 2) => flatRead (fun (r122 : Fin 8) => t260 r121 r122 i1) (i0.val % 8)) (i0.val / 8)
  let t268 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k123 : Fin 64), (t267 i0 k123 * t266 k123 i1))
  let t269 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r124 : Fin 16) => t268 r124 i2) (i0.val * 8 + i1.val)
  let t270 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t265 i0 i1 i2 * t269 i0 i1 i2)
  let t271 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_down_proj_weight i1 i0
  let t272 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r125 : Fin 2) => flatRead (fun (r126 : Fin 8) => t270 r125 r126 i1) (i0.val % 8)) (i0.val / 8)
  let t273 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k127 : Fin 176), (t272 i0 k127 * t271 k127 i1))
  let t274 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r128 : Fin 16) => t273 r128 i2) (i0.val * 8 + i1.val)
  let t275 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t248 i0 i1 i2 + t274 i0 i1 i2)
  let t276 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t275 i0 i1 i2) ^ 2
  let t277 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r129 : Fin 64), t276 i0 i1 r129)
  let t278 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t279 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t277 i0 i1 / t278 i0 i1)
  let t280 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t279 i0 i1
  let t281 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t282 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t280 i0 i1 i2 + t281 i0 i1 i2)
  let t283 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t282 i0 i1 i2)
  let t284 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t283 i0 i1 (0 : Fin 1)
  let t285 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t275 i0 i1 i2 * t284 i0 i1 i2)
  let t286 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_norm_weight i2
  let t287 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t286 i0 i1 i2 * t285 i0 i1 i2)
  let t288 : Fin 64 → Fin 256 → ℝ := fun i0 i1 => p_inner_lm_head_weight i1 i0
  let t289 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r130 : Fin 2) => flatRead (fun (r131 : Fin 8) => t287 r130 r131 i1) (i0.val % 8)) (i0.val / 8)
  let t290 : Fin 16 → Fin 256 → ℝ := fun i0 i1 => (∑ (k132 : Fin 64), (t289 i0 k132 * t288 k132 i1))
  let t291 : Fin 2 → Fin 8 → Fin 256 → ℝ := fun i0 i1 i2 => flatRead (fun (r133 : Fin 16) => t290 r133 i2) (i0.val * 8 + i1.val)
  t291

end

end TorchTitanProofs.HF.Qwen3
