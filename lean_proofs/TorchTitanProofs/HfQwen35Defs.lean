import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted HuggingFace Qwen3.5 Definitions
Auto-generated from unmodified `transformers.models.qwen3_5_moe.modeling_qwen3_5_moe`
(`qwen3_5_tiny` dims `D=64, M=32, H=4, KV=2, HD=16, rot=4, S=4, C=32, K=4, E=8, topk=2, dk=4, dv=4`).
All targets passed live PyTorch eager validation (`max_abs_err <= 5.09e-7`). -/

namespace TorchTitanProofs.HF.Qwen35

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def hf_qwen35_rmsnorm_offset {B S : ℕ} (p_weight : Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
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
  let t13 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t9 i0 i1 i2 * t12 i0 i1 i2)
  t13

noncomputable def hf_qwen35_rmsnorm_gated {B S : ℕ} (p_weight : Fin 4 → ℝ) (hidden_states : Fin B → Fin S → Fin 4 → Fin 4 → ℝ) (gate : Fin B → Fin S → Fin 4 → Fin 4 → ℝ) : Fin B → Fin S → Fin 4 → Fin 4 → ℝ :=
  let t0 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (hidden_states i0 i1 i2 i3) ^ 2
  let t1 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r0 : Fin 4), t0 i0 i1 i2 r0)
  let t2 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (4 : ℝ)
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t1 i0 i1 i2 / t2 i0 i1 i2)
  let t4 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t3 i0 i1 i2
  let t5 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t6 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t4 i0 i1 i2 i3 + t5 i0 i1 i2 i3)
  let t7 : Fin B → Fin S → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t6 i0 i1 i2 i3)
  let t8 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t7 i0 i1 i2 (0 : Fin 1)
  let t9 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (hidden_states i0 i1 i2 i3 * t8 i0 i1 i2 i3)
  let t10 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => p_weight i3
  let t11 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t10 i0 i1 i2 i3 * t9 i0 i1 i2 i3)
  let t12 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => silu (gate i0 i1 i2 i3)
  let t13 : Fin B → Fin S → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t11 i0 i1 i2 i3 * t12 i0 i1 i2 i3)
  t13

noncomputable def hf_qwen35_shared_expert {B S : ℕ} (p_shared_expert_gate_proj_weight : Fin 32 → Fin 64 → ℝ) (p_shared_expert_up_proj_weight : Fin 32 → Fin 64 → ℝ) (p_shared_expert_down_proj_weight : Fin 64 → Fin 32 → ℝ) (p_shared_expert_gate_weight : Fin 1 → Fin 64 → ℝ) (hidden_states : Fin B → Fin S → Fin 64 → ℝ) : Fin B → Fin S → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_shared_expert_gate_proj_weight i1 i0
  let t1 : Fin (B * S) → Fin 64 → ℝ := fun i0 i1 => flatten2 (fun (r0 : Fin B) (r1 : Fin S) => hidden_states r0 r1 i1) i0
  let t2 : Fin (B * S) → Fin 32 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t1 i0 k2 * t0 k2 i1))
  let t3 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => unflatten2 (fun (r3 : Fin (B * S)) => t2 r3 i2) i0 i1
  let t4 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => silu (t3 i0 i1 i2)
  let t5 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_shared_expert_up_proj_weight i1 i0
  let t6 : Fin (B * S) → Fin 64 → ℝ := fun i0 i1 => flatten2 (fun (r4 : Fin B) (r5 : Fin S) => hidden_states r4 r5 i1) i0
  let t7 : Fin (B * S) → Fin 32 → ℝ := fun i0 i1 => (∑ (k6 : Fin 64), (t6 i0 k6 * t5 k6 i1))
  let t8 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => unflatten2 (fun (r7 : Fin (B * S)) => t7 r7 i2) i0 i1
  let t9 : Fin B → Fin S → Fin 32 → ℝ := fun i0 i1 i2 => (t4 i0 i1 i2 * t8 i0 i1 i2)
  let t10 : Fin 32 → Fin 64 → ℝ := fun i0 i1 => p_shared_expert_down_proj_weight i1 i0
  let t11 : Fin (B * S) → Fin 32 → ℝ := fun i0 i1 => flatten2 (fun (r8 : Fin B) (r9 : Fin S) => t9 r8 r9 i1) i0
  let t12 : Fin (B * S) → Fin 64 → ℝ := fun i0 i1 => (∑ (k10 : Fin 32), (t11 i0 k10 * t10 k10 i1))
  let t13 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => unflatten2 (fun (r11 : Fin (B * S)) => t12 r11 i2) i0 i1
  let t14 : Fin 64 → Fin 1 → ℝ := fun i0 i1 => p_shared_expert_gate_weight i1 i0
  let t15 : Fin (B * S) → Fin 64 → ℝ := fun i0 i1 => flatten2 (fun (r12 : Fin B) (r13 : Fin S) => hidden_states r12 r13 i1) i0
  let t16 : Fin (B * S) → Fin 1 → ℝ := fun i0 i1 => (∑ (k14 : Fin 64), (t15 i0 k14 * t14 k14 i1))
  let t17 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => unflatten2 (fun (r15 : Fin (B * S)) => t16 r15 i2) i0 i1
  let t18 : Fin B → Fin S → Fin 1 → ℝ := fun i0 i1 i2 => sigmoid (t17 i0 i1 i2)
  let t19 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => t18 i0 i1 (0 : Fin 1)
  let t20 : Fin B → Fin S → Fin 64 → ℝ := fun i0 i1 i2 => (t19 i0 i1 i2 * t13 i0 i1 i2)
  t20

noncomputable def hf_qwen35_causal_conv1d (p_conv1d_weight : Fin 32 → Fin 1 → Fin 4 → ℝ) (hidden_states : Fin 2 → Fin 32 → Fin 4 → ℝ) : Fin 2 → Fin 32 → Fin 4 → ℝ :=
  let t0 : Fin 32 → Fin 4 → ℝ := fun i0 i1 => p_conv1d_weight i0 (0 : Fin 1) i1
  let t1 : Fin 32 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => t0 i0 i2
  let t2 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => hidden_states i0 i2 i1
  let t3 : Fin 4 → Fin 1 → Fin 32 → ℝ := fun i0 i1 i2 => t1 i2 i1 i0
  let t4 : Fin 2 → Fin 4 → Fin 32 → ℝ := causalConv1d t2 (fun k0 c1 => t3 k0 (0 : Fin 1) c1)
  let t5 : Fin 2 → Fin 32 → Fin 4 → ℝ := fun i0 i1 i2 => t4 i0 i2 i1
  let t6 : Fin 2 → Fin 32 → Fin 4 → ℝ := fun i0 i1 i2 => silu (t5 i0 i1 i2)
  t6

noncomputable def hf_qwen35_gated_attention (p_attn_q_proj_weight : Fin 128 → Fin 64 → ℝ) (p_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_attn_q_norm_weight : Fin 16 → ℝ) (p_attn_k_norm_weight : Fin 16 → ℝ) (hidden_states : Fin 2 → Fin 4 → Fin 64 → ℝ) (cos : Fin 2 → Fin 4 → Fin 4 → ℝ) (sin : Fin 2 → Fin 4 → Fin 4 → ℝ) (causal_mask : Fin 2 → Fin 1 → Fin 4 → Fin 4 → Bool) : Fin 2 → Fin 4 → Fin 64 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_attn_q_proj_weight i1 i0
  let t2 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 4) => hidden_states r0 r1 i1) (i0.val % 4)) (i0.val / 4)
  let t3 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t2 i0 k2 * t1 k2 i1))
  let t4 : Fin 2 → Fin 4 → Fin 128 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin 8) => t3 r3 i2) (i0.val * 4 + i1.val)
  let t5 : Fin 2 → Fin 4 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r4 : Fin 128) => t4 i0 i1 r4) (i2.val * 32 + i3.val)
  let t6 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r5 : Fin 32) => t5 i0 i1 i2 r5) i3
  let t7 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 16 1 (fun (r6 : Fin 32) => t5 i0 i1 i2 r6) i3
  let t8 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 4) => flatRead (fun (r8 : Fin 16) => t7 i0 i1 r7 r8) (i2.val % 16)) (i2.val / 16)
  let t9 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t6 i0 i1 i2 i3) ^ 2
  let t10 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r9 : Fin 16), t9 i0 i1 i2 r9)
  let t11 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t12 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t10 i0 i1 i2 / t11 i0 i1 i2)
  let t13 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t12 i0 i1 i2
  let t14 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t15 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t13 i0 i1 i2 i3 + t14 i0 i1 i2 i3)
  let t16 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t15 i0 i1 i2 i3)
  let t17 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t16 i0 i1 i2 (0 : Fin 1)
  let t18 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t6 i0 i1 i2 i3 * t17 i0 i1 i2 i3)
  let t19 : Fin 16 → ℝ := fun i0 => (1 : ℝ)
  let t20 : Fin 16 → ℝ := fun i0 => (p_attn_q_norm_weight i0 + t19 i0)
  let t21 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i3
  let t22 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 * t21 i0 i1 i2 i3)
  let t23 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t22 i0 i2 i1 i3
  let t24 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_attn_k_proj_weight i1 i0
  let t25 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r10 : Fin 2) => flatRead (fun (r11 : Fin 4) => hidden_states r10 r11 i1) (i0.val % 4)) (i0.val / 4)
  let t26 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => (∑ (k12 : Fin 64), (t25 i0 k12 * t24 k12 i1))
  let t27 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r13 : Fin 8) => t26 r13 i2) (i0.val * 4 + i1.val)
  let t28 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r14 : Fin 32) => t27 i0 i1 r14) (i2.val * 16 + i3.val)
  let t29 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t28 i0 i1 i2 i3) ^ 2
  let t30 : Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => (∑ (r15 : Fin 16), t29 i0 i1 i2 r15)
  let t31 : Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => (16 : ℝ)
  let t32 : Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 => (t30 i0 i1 i2 / t31 i0 i1 i2)
  let t33 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t32 i0 i1 i2
  let t34 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t35 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t33 i0 i1 i2 i3 + t34 i0 i1 i2 i3)
  let t36 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t35 i0 i1 i2 i3)
  let t37 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t36 i0 i1 i2 (0 : Fin 1)
  let t38 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t28 i0 i1 i2 i3 * t37 i0 i1 i2 i3)
  let t39 : Fin 16 → ℝ := fun i0 => (1 : ℝ)
  let t40 : Fin 16 → ℝ := fun i0 => (p_attn_k_norm_weight i0 + t39 i0)
  let t41 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t40 i3
  let t42 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t38 i0 i1 i2 i3 * t41 i0 i1 i2 i3)
  let t43 : Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t42 i0 i2 i1 i3
  let t44 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_attn_v_proj_weight i1 i0
  let t45 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r16 : Fin 2) => flatRead (fun (r17 : Fin 4) => hidden_states r16 r17 i1) (i0.val % 4)) (i0.val / 4)
  let t46 : Fin 8 → Fin 32 → ℝ := fun i0 i1 => (∑ (k18 : Fin 64), (t45 i0 k18 * t44 k18 i1))
  let t47 : Fin 2 → Fin 4 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r19 : Fin 8) => t46 r19 i2) (i0.val * 4 + i1.val)
  let t48 : Fin 2 → Fin 4 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r20 : Fin 32) => t47 i0 i1 r20) (i2.val * 16 + i3.val)
  let t49 : Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t48 i0 i2 i1 i3
  let t50 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r21 : Fin 16) => t23 i0 i1 i2 r21) i3
  let t51 : Fin 2 → Fin 4 → Fin 4 → Fin 12 → ℝ := fun i0 i1 i2 i3 => sliceAxis 4 1 (fun (r22 : Fin 16) => t23 i0 i1 i2 r22) i3
  let t52 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r23 : Fin 16) => t43 i0 i1 i2 r23) i3
  let t53 : Fin 2 → Fin 2 → Fin 4 → Fin 12 → ℝ := fun i0 i1 i2 i3 => sliceAxis 4 1 (fun (r24 : Fin 16) => t43 i0 i1 i2 r24) i3
  let t54 : Fin 2 → Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r25 : Fin 4) => t50 i0 i1 i2 r25) i3
  let t55 : Fin 2 → Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r26 : Fin 4) => t50 i0 i1 i2 r26) i3
  let t56 : Fin 2 → Fin 4 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => -(t55 i0 i1 i2 i3)
  let t57 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r27 : Fin 2) => t56 i0 i1 i2 r27) (fun (r28 : Fin 2) => t54 i0 i1 i2 r28)) i3
  let t58 : Fin 2 → Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r29 : Fin 4) => t52 i0 i1 i2 r29) i3
  let t59 : Fin 2 → Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r30 : Fin 4) => t52 i0 i1 i2 r30) i3
  let t60 : Fin 2 → Fin 2 → Fin 4 → Fin 2 → ℝ := fun i0 i1 i2 i3 => -(t59 i0 i1 i2 i3)
  let t61 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r31 : Fin 2) => t60 i0 i1 i2 r31) (fun (r32 : Fin 2) => t58 i0 i1 i2 r32)) i3
  let t62 : Fin 2 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t63 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t62 i0 (0 : Fin 1) i2 i3
  let t64 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t50 i0 i1 i2 i3 * t63 i0 i1 i2 i3)
  let t65 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t62 i0 (0 : Fin 1) i2 i3
  let t66 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t52 i0 i1 i2 i3 * t65 i0 i1 i2 i3)
  let t67 : Fin 2 → Fin 1 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t68 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t67 i0 (0 : Fin 1) i2 i3
  let t69 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t57 i0 i1 i2 i3 * t68 i0 i1 i2 i3)
  let t70 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t64 i0 i1 i2 i3 + t69 i0 i1 i2 i3)
  let t71 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r33 : Fin 4) => t70 i0 i1 i2 r33) (fun (r34 : Fin 12) => t51 i0 i1 i2 r34)) i3
  let t72 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t67 i0 (0 : Fin 1) i2 i3
  let t73 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t61 i0 i1 i2 i3 * t72 i0 i1 i2 i3)
  let t74 : Fin 2 → Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t66 i0 i1 i2 i3 + t73 i0 i1 i2 i3)
  let t75 : Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r35 : Fin 4) => t74 i0 i1 i2 r35) (fun (r36 : Fin 12) => t53 i0 i1 i2 r36)) i3
  let t76 : Fin 2 → Fin 2 → Fin 1 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t49 i0 i1 i3 i4
  let t77 : Fin 2 → Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t76 i0 i1 (0 : Fin 1) i3 i4
  let t78 : Fin 2 → Fin 2 → Fin 1 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t75 i0 i1 i3 i4
  let t79 : Fin 2 → Fin 2 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t78 i0 i1 (0 : Fin 1) i3 i4
  let t80 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r37 : Fin 2) => flatRead (fun (r38 : Fin 4) => t71 r37 r38 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t81 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r39 : Fin 2) => flatRead (fun (r40 : Fin 2) => t77 i0 r39 r40 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t82 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r41 : Fin 2) => flatRead (fun (r42 : Fin 2) => t79 i0 r41 r42 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t83 : Fin 2 → Fin 4 → Fin 16 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t82 i0 i1 i3 i2
  let t84 : Fin 8 → Fin 16 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r43 : Fin 2) => flatRead (fun (r44 : Fin 4) => t83 r43 r44 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t85 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (k45 : Fin 16), (t80 i0 i1 k45 * t84 i0 k45 i2))
  let t86 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r46 : Fin 8) => t85 r46 i2 i3) (i0.val * 4 + i1.val)
  let t87 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t88 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t86 i0 i1 i2 i3 * t87 i0 i1 i2 i3)
  let t89 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r47 : Fin 4) => t88 i0 i1 i2 r47) (fun (r48 : Fin 4) => t0 i0 i1 i2 r48) i3
  let t90 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => sigmoid (t8 i0 i1 i2)
  let t91 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r49 : Fin 2) => flatRead (fun (r50 : Fin 4) => t81 r49 r50 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t92 : Fin 8 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => flatRead (fun (r51 : Fin 2) => flatRead (fun (r52 : Fin 4) => t89 r51 r52 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t93 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k53 : Fin 4), (t92 i0 i1 k53 * t91 i0 k53 i2))
  let t94 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r54 : Fin 8) => t93 r54 i2 i3) (i0.val * 4 + i1.val)
  let t95 : Fin 2 → Fin 4 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t94 i0 i2 i1 i3
  let t96 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r55 : Fin 4) => flatRead (fun (r56 : Fin 16) => t95 i0 i1 r55 r56) (i2.val % 16)) (i2.val / 16)
  let t97 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (t96 i0 i1 i2 * t90 i0 i1 i2)
  let t98 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_attn_o_proj_weight i1 i0
  let t99 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r57 : Fin 2) => flatRead (fun (r58 : Fin 4) => t97 r57 r58 i1) (i0.val % 4)) (i0.val / 4)
  let t100 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k59 : Fin 64), (t99 i0 k59 * t98 k59 i1))
  let t101 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r60 : Fin 8) => t100 r60 i2) (i0.val * 4 + i1.val)
  t101

noncomputable def hf_qwen35_gdn_gates {B S : ℕ} (p_dt_bias : Fin 4 → ℝ) (p_A_log : Fin 4 → ℝ) (a : Fin B → Fin S → Fin 4 → ℝ) (b_in : Fin B → Fin S → Fin 4 → ℝ) : (Fin B → Fin S → Fin 4 → ℝ) × (Fin B → Fin S → Fin 4 → ℝ) :=
  let t0 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => sigmoid (b_in i0 i1 i2)
  let t1 : Fin 4 → ℝ := fun i0 => Real.exp (p_A_log i0)
  let t2 : Fin 4 → ℝ := fun i0 => -(t1 i0)
  let t3 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => p_dt_bias i2
  let t4 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (a i0 i1 i2 + t3 i0 i1 i2)
  let t5 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => softplus (t4 i0 i1 i2)
  let t6 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => t2 i2
  let t7 : Fin B → Fin S → Fin 4 → ℝ := fun i0 i1 i2 => (t6 i0 i1 i2 * t5 i0 i1 i2)
  (t0, t7)

noncomputable def hf_qwen35_topk_router (p_weight : Fin 8 → Fin 64 → ℝ) (hidden_states : Fin 2 → Fin 4 → Fin 64 → ℝ) : (Fin 8 → Fin 8 → ℝ) × (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 2 → ℤ) :=
  let t0 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 4) => hidden_states r0 r1 i1) (i0.val % 4)) (i0.val / 4)
  let t1 : Fin 64 → Fin 8 → ℝ := fun i0 i1 => p_weight i1 i0
  let t2 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t0 i0 k2 * t1 k2 i1))
  let t3 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => softmaxLast (fun (r3 : Fin 8) => t2 i0 r3) i1
  let t4 : (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 2 → ℤ) := (fun i4 j5 => (topK 2 (fun (r6 : Fin 8) => t3 i4 r6)).1 j5, fun i4 j5 => (topK 2 (fun (r6 : Fin 8) => t3 i4 r6)).2 j5)
  let t5 : Fin 8 → Fin 2 → ℝ := t4.1
  let t6 : Fin 8 → Fin 2 → ℤ := t4.2
  let t7 : Fin 8 → ℝ := fun i0 => (∑ (r7 : Fin 2), t5 i0 r7)
  let t8 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t7 i0
  let t9 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => t8 i0 (0 : Fin 1)
  let t10 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => (t5 i0 i1 / t9 i0 i1)
  (t2, t10, t6)

noncomputable def hf_qwen35_gdn_recurrent (q : Fin 2 → Fin 4 → Fin 2 → Fin 4 → ℝ) (k : Fin 2 → Fin 4 → Fin 2 → Fin 4 → ℝ) (v : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ) (g : Fin 2 → Fin 4 → Fin 4 → ℝ) (beta : Fin 2 → Fin 4 → Fin 4 → ℝ) : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => q i0 i1 i2 i4
  let t1 : Fin 2 → Fin 4 → Fin 2 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t0 i0 i1 i2 (0 : Fin 1) i4
  let t2 : Fin 2 → Fin 4 → Fin 2 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => k i0 i1 i2 i4
  let t3 : Fin 2 → Fin 4 → Fin 2 → Fin 2 → Fin 4 → ℝ := fun i0 i1 i2 i3 i4 => t2 i0 i1 i2 (0 : Fin 1) i4
  let t4 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 2) => t1 i0 i1 r0 r1 i3) (i2.val % 2)) (i2.val / 2)
  let t5 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t4 i0 i2 i1 i3
  let t6 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r2 : Fin 2) => flatRead (fun (r3 : Fin 2) => t3 i0 i1 r2 r3 i3) (i2.val % 2)) (i2.val / 2)
  let t7 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t6 i0 i2 i1 i3
  let t8 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => v i0 i2 i1 i3
  let t9 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => beta i0 i2 i1
  let t10 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => g i0 i2 i1
  let t11 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t12 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t13 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t14 : Fin 4 → ℤ := fun i0 => (i0.val : ℤ)
  let t15 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t16 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t17 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 * t5 i0 i1 i2 i3)
  let t18 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 * t7 i0 i1 i2 i3)
  let t19 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r4 : Fin 4) => t8 i0 i1 r4 i3) i2
  let t20 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t19 i0 i1 (0 : Fin 1) i2
  let t21 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r5 : Fin 4) => t8 i0 i1 r5 i3) i2
  let t22 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t21 i0 i1 (0 : Fin 1) i2
  let t23 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r6 : Fin 4) => t8 i0 i1 r6 i3) i2
  let t24 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t23 i0 i1 (0 : Fin 1) i2
  let t25 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r7 : Fin 4) => t8 i0 i1 r7 i3) i2
  let t26 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t25 i0 i1 (0 : Fin 1) i2
  let t27 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r8 : Fin 4) => t9 i0 i1 r8) i2
  let t28 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t27 i0 i1 (0 : Fin 1)
  let t29 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r9 : Fin 4) => t9 i0 i1 r9) i2
  let t30 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t29 i0 i1 (0 : Fin 1)
  let t31 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r10 : Fin 4) => t9 i0 i1 r10) i2
  let t32 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t31 i0 i1 (0 : Fin 1)
  let t33 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r11 : Fin 4) => t9 i0 i1 r11) i2
  let t34 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t33 i0 i1 (0 : Fin 1)
  let t35 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r12 : Fin 4) => t10 i0 i1 r12) i2
  let t36 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t35 i0 i1 (0 : Fin 1)
  let t37 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => Real.exp (t36 i0 i1)
  let t38 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r13 : Fin 4) => t10 i0 i1 r13) i2
  let t39 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t38 i0 i1 (0 : Fin 1)
  let t40 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => Real.exp (t39 i0 i1)
  let t41 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r14 : Fin 4) => t10 i0 i1 r14) i2
  let t42 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t41 i0 i1 (0 : Fin 1)
  let t43 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => Real.exp (t42 i0 i1)
  let t44 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r15 : Fin 4) => t10 i0 i1 r15) i2
  let t45 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => t44 i0 i1 (0 : Fin 1)
  let t46 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => Real.exp (t45 i0 i1)
  let t47 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r16 : Fin 4), t17 i0 i1 i2 r16)
  let t48 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t47 i0 i1 i2
  let t49 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t50 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t48 i0 i1 i2 i3 + t49 i0 i1 i2 i3)
  let t51 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t50 i0 i1 i2 i3)
  let t52 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t51 i0 i1 i2 (0 : Fin 1)
  let t53 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 * t52 i0 i1 i2 i3)
  let t54 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (2 : ℝ)
  let t55 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 / t54 i0 i1 i2 i3)
  let t56 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r17 : Fin 4) => t55 i0 i1 r17 i3) i2
  let t57 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t56 i0 i1 (0 : Fin 1) i2
  let t58 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r18 : Fin 4) => t55 i0 i1 r18 i3) i2
  let t59 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t58 i0 i1 (0 : Fin 1) i2
  let t60 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r19 : Fin 4) => t55 i0 i1 r19 i3) i2
  let t61 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t60 i0 i1 (0 : Fin 1) i2
  let t62 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r20 : Fin 4) => t55 i0 i1 r20 i3) i2
  let t63 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t62 i0 i1 (0 : Fin 1) i2
  let t64 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r21 : Fin 4), t18 i0 i1 i2 r21)
  let t65 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t64 i0 i1 i2
  let t66 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (1e-06 : ℝ)
  let t67 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t65 i0 i1 i2 i3 + t66 i0 i1 i2 i3)
  let t68 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => rsqrt (t67 i0 i1 i2 i3)
  let t69 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t68 i0 i1 i2 (0 : Fin 1)
  let t70 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 * t69 i0 i1 i2 i3)
  let t71 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r22 : Fin 4) => t70 i0 i1 r22 i3) i2
  let t72 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t71 i0 i1 (0 : Fin 1) i2
  let t73 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r23 : Fin 4) => t70 i0 i1 r23 i3) i2
  let t74 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t73 i0 i1 (0 : Fin 1) i2
  let t75 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r24 : Fin 4) => t70 i0 i1 r24 i3) i2
  let t76 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t75 i0 i1 (0 : Fin 1) i2
  let t77 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r25 : Fin 4) => t70 i0 i1 r25 i3) i2
  let t78 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t77 i0 i1 (0 : Fin 1) i2
  let t79 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t28 i0 i1
  let t80 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t30 i0 i1
  let t81 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t32 i0 i1
  let t82 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t34 i0 i1
  let t83 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t37 i0 i1
  let t84 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t40 i0 i1
  let t85 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t43 i0 i1
  let t86 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t46 i0 i1
  let t87 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t57 i0 i1 i2
  let t88 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t59 i0 i1 i2
  let t89 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t61 i0 i1 i2
  let t90 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t63 i0 i1 i2
  let t91 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t72 i0 i1 i2
  let t92 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t72 i0 i1 i2
  let t93 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t74 i0 i1 i2
  let t94 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t74 i0 i1 i2
  let t95 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t76 i0 i1 i2
  let t96 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t76 i0 i1 i2
  let t97 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t78 i0 i1 i2
  let t98 : Fin 2 → Fin 4 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t78 i0 i1 i2
  let t99 : Fin 2 → Fin 4 → Fin 1 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t83 i0 i1 i2
  let t100 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t99 i0 i1 (0 : Fin 1) (0 : Fin 1)
  let t101 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t15 i0 i1 i2 i3 * t100 i0 i1 i2 i3)
  let t102 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t91 i0 i1 i2 (0 : Fin 1)
  let t103 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t101 i0 i1 i2 i3 * t102 i0 i1 i2 i3)
  let t104 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r26 : Fin 4), t103 i0 i1 r26 i2)
  let t105 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t20 i0 i1 i2 - t104 i0 i1 i2)
  let t106 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t79 i0 i1 (0 : Fin 1)
  let t107 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t105 i0 i1 i2 * t106 i0 i1 i2)
  let t108 : Fin 2 → Fin 4 → Fin 1 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t84 i0 i1 i2
  let t109 : Fin 2 → Fin 4 → Fin 1 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t85 i0 i1 i2
  let t110 : Fin 2 → Fin 4 → Fin 1 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t86 i0 i1 i2
  let t111 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t107 i0 i1 i3
  let t112 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t92 i0 i1 i2 (0 : Fin 1)
  let t113 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t111 i0 i1 (0 : Fin 1) i3
  let t114 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t112 i0 i1 i2 i3 * t113 i0 i1 i2 i3)
  let t115 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t101 i0 i1 i2 i3 + t114 i0 i1 i2 i3)
  let t116 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t87 i0 i1 i2 (0 : Fin 1)
  let t117 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t115 i0 i1 i2 i3 * t116 i0 i1 i2 i3)
  let t118 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t108 i0 i1 (0 : Fin 1) (0 : Fin 1)
  let t119 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t115 i0 i1 i2 i3 * t118 i0 i1 i2 i3)
  let t120 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t93 i0 i1 i2 (0 : Fin 1)
  let t121 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t119 i0 i1 i2 i3 * t120 i0 i1 i2 i3)
  let t122 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r27 : Fin 4), t117 i0 i1 r27 i2)
  let t123 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r28 : Fin 4), t121 i0 i1 r28 i2)
  let t124 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t22 i0 i1 i2 - t123 i0 i1 i2)
  let t125 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t80 i0 i1 (0 : Fin 1)
  let t126 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t124 i0 i1 i2 * t125 i0 i1 i2)
  let t127 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t122 i0 i1 i3
  let t128 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t127 i0 i1 (0 : Fin 1) i3
  let t129 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t126 i0 i1 i3
  let t130 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t94 i0 i1 i2 (0 : Fin 1)
  let t131 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t129 i0 i1 (0 : Fin 1) i3
  let t132 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t130 i0 i1 i2 i3 * t131 i0 i1 i2 i3)
  let t133 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t119 i0 i1 i2 i3 + t132 i0 i1 i2 i3)
  let t134 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t88 i0 i1 i2 (0 : Fin 1)
  let t135 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t133 i0 i1 i2 i3 * t134 i0 i1 i2 i3)
  let t136 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t109 i0 i1 (0 : Fin 1) (0 : Fin 1)
  let t137 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t133 i0 i1 i2 i3 * t136 i0 i1 i2 i3)
  let t138 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t95 i0 i1 i2 (0 : Fin 1)
  let t139 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t137 i0 i1 i2 i3 * t138 i0 i1 i2 i3)
  let t140 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r29 : Fin 4), t135 i0 i1 r29 i2)
  let t141 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r30 : Fin 4), t139 i0 i1 r30 i2)
  let t142 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t24 i0 i1 i2 - t141 i0 i1 i2)
  let t143 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t81 i0 i1 (0 : Fin 1)
  let t144 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t142 i0 i1 i2 * t143 i0 i1 i2)
  let t145 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t144 i0 i1 i3
  let t146 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t96 i0 i1 i2 (0 : Fin 1)
  let t147 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t145 i0 i1 (0 : Fin 1) i3
  let t148 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t146 i0 i1 i2 i3 * t147 i0 i1 i2 i3)
  let t149 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t137 i0 i1 i2 i3 + t148 i0 i1 i2 i3)
  let t150 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t89 i0 i1 i2 (0 : Fin 1)
  let t151 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t149 i0 i1 i2 i3 * t150 i0 i1 i2 i3)
  let t152 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t110 i0 i1 (0 : Fin 1) (0 : Fin 1)
  let t153 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t149 i0 i1 i2 i3 * t152 i0 i1 i2 i3)
  let t154 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t97 i0 i1 i2 (0 : Fin 1)
  let t155 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t153 i0 i1 i2 i3 * t154 i0 i1 i2 i3)
  let t156 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r31 : Fin 4), t151 i0 i1 r31 i2)
  let t157 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r32 : Fin 4), t155 i0 i1 r32 i2)
  let t158 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t26 i0 i1 i2 - t157 i0 i1 i2)
  let t159 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => t82 i0 i1 (0 : Fin 1)
  let t160 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (t158 i0 i1 i2 * t159 i0 i1 i2)
  let t161 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t160 i0 i1 i3
  let t162 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t98 i0 i1 i2 (0 : Fin 1)
  let t163 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t161 i0 i1 (0 : Fin 1) i3
  let t164 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t162 i0 i1 i2 i3 * t163 i0 i1 i2 i3)
  let t165 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t153 i0 i1 i2 i3 + t164 i0 i1 i2 i3)
  let t166 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t90 i0 i1 i2 (0 : Fin 1)
  let t167 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (t165 i0 i1 i2 i3 * t166 i0 i1 i2 i3)
  let t168 : Fin 2 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 => (∑ (r33 : Fin 4), t167 i0 i1 r33 i2)
  let t169 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => flatRead (fun (r34 : Fin 4) => t11 r34) (((i0.val * 1 + i1.val) * 4 + i2.val) * 1 + i3.val)
  let t170 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => (0 : ℤ)
  let t171 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → Bool := fun i0 i1 i2 i3 => (decide ((t169 i0 i1 i2 i3) = (t170 i0 i1 i2 i3)))
  let t172 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => flatRead (fun (r35 : Fin 4) => t12 r35) (((i0.val * 1 + i1.val) * 4 + i2.val) * 1 + i3.val)
  let t173 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => (1 : ℤ)
  let t174 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → Bool := fun i0 i1 i2 i3 => (decide ((t172 i0 i1 i2 i3) = (t173 i0 i1 i2 i3)))
  let t175 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => flatRead (fun (r36 : Fin 4) => t13 r36) (((i0.val * 1 + i1.val) * 4 + i2.val) * 1 + i3.val)
  let t176 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => (2 : ℤ)
  let t177 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → Bool := fun i0 i1 i2 i3 => (decide ((t175 i0 i1 i2 i3) = (t176 i0 i1 i2 i3)))
  let t178 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => flatRead (fun (r37 : Fin 4) => t14 r37) (((i0.val * 1 + i1.val) * 4 + i2.val) * 1 + i3.val)
  let t179 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → ℤ := fun i0 i1 i2 i3 => (3 : ℤ)
  let t180 : Fin 1 → Fin 1 → Fin 4 → Fin 1 → Bool := fun i0 i1 i2 i3 => (decide ((t178 i0 i1 i2 i3) = (t179 i0 i1 i2 i3)))
  let t181 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => t171 (0 : Fin 1) (0 : Fin 1) i2 (0 : Fin 1)
  let t182 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (if t181 i0 i1 i2 i3 then t128 i0 i1 i2 i3 else t16 i0 i1 i2 i3)
  let t183 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t140 i0 i1 i3
  let t184 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t183 i0 i1 (0 : Fin 1) i3
  let t185 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => t174 (0 : Fin 1) (0 : Fin 1) i2 (0 : Fin 1)
  let t186 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (if t185 i0 i1 i2 i3 then t184 i0 i1 i2 i3 else t182 i0 i1 i2 i3)
  let t187 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t156 i0 i1 i3
  let t188 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t187 i0 i1 (0 : Fin 1) i3
  let t189 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => t177 (0 : Fin 1) (0 : Fin 1) i2 (0 : Fin 1)
  let t190 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (if t189 i0 i1 i2 i3 then t188 i0 i1 i2 i3 else t186 i0 i1 i2 i3)
  let t191 : Fin 2 → Fin 4 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t168 i0 i1 i3
  let t192 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t191 i0 i1 (0 : Fin 1) i3
  let t193 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → Bool := fun i0 i1 i2 i3 => t180 (0 : Fin 1) (0 : Fin 1) i2 (0 : Fin 1)
  let t194 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => (if t193 i0 i1 i2 i3 then t192 i0 i1 i2 i3 else t190 i0 i1 i2 i3)
  let t195 : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ := fun i0 i1 i2 i3 => t194 i0 i2 i1 i3
  t195

end

end TorchTitanProofs.HF.Qwen35
