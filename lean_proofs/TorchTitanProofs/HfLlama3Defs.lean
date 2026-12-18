import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted HuggingFace Llama 3 Definitions
Auto-generated from unmodified `transformers.models.llama.modeling_llama`
(`LlamaForCausalLM`, `llama3_tiny` dims `D=64, M=176, H=4, KV=2, HD=16, L=2, V=256, eps=1e-5`,
untied `lm_head`). All 4 targets passed live PyTorch eager validation (`max_abs_err <= 3.04e-7`). -/

namespace TorchTitanProofs.HF.Llama3

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def hf_llama3_apply_rope (q : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) (k : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) : (Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) × (Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ) :=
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

noncomputable def hf_llama3_attention (p_inner_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_o_proj_weight : Fin 64 → Fin 64 → ℝ) (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_q_proj_weight i1 i0
  let t2 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r0 : Fin 2) => flatRead (fun (r1 : Fin 8) => hidden_states r0 r1 i1) (i0.val % 8)) (i0.val / 8)
  let t3 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k2 : Fin 64), (t2 i0 k2 * t1 k2 i1))
  let t4 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r3 : Fin 16) => t3 r3 i2) (i0.val * 8 + i1.val)
  let t5 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r4 : Fin 64) => t4 i0 i1 r4) (i2.val * 16 + i3.val)
  let t6 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t5 i0 i2 i1 i3
  let t7 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_k_proj_weight i1 i0
  let t8 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r5 : Fin 2) => flatRead (fun (r6 : Fin 8) => hidden_states r5 r6 i1) (i0.val % 8)) (i0.val / 8)
  let t9 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k7 : Fin 64), (t8 i0 k7 * t7 k7 i1))
  let t10 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r8 : Fin 16) => t9 r8 i2) (i0.val * 8 + i1.val)
  let t11 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r9 : Fin 32) => t10 i0 i1 r9) (i2.val * 16 + i3.val)
  let t12 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t11 i0 i2 i1 i3
  let t13 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_v_proj_weight i1 i0
  let t14 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r10 : Fin 2) => flatRead (fun (r11 : Fin 8) => hidden_states r10 r11 i1) (i0.val % 8)) (i0.val / 8)
  let t15 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k12 : Fin 64), (t14 i0 k12 * t13 k12 i1))
  let t16 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r13 : Fin 16) => t15 r13 i2) (i0.val * 8 + i1.val)
  let t17 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r14 : Fin 32) => t16 i0 i1 r14) (i2.val * 16 + i3.val)
  let t18 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t17 i0 i2 i1 i3
  let t19 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r15 : Fin 16) => t6 i0 i1 i2 r15) i3
  let t20 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r16 : Fin 16) => t6 i0 i1 i2 r16) i3
  let t21 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t20 i0 i1 i2 i3)
  let t22 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r17 : Fin 8) => t21 i0 i1 i2 r17) (fun (r18 : Fin 8) => t19 i0 i1 i2 r18)) i3
  let t23 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r19 : Fin 16) => t12 i0 i1 i2 r19) i3
  let t24 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r20 : Fin 16) => t12 i0 i1 i2 r20) i3
  let t25 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t24 i0 i1 i2 i3)
  let t26 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r21 : Fin 8) => t25 i0 i1 i2 r21) (fun (r22 : Fin 8) => t23 i0 i1 i2 r22)) i3
  let t27 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t28 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t27 i0 (0 : Fin 1) i2 i3
  let t29 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t6 i0 i1 i2 i3 * t28 i0 i1 i2 i3)
  let t30 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t27 i0 (0 : Fin 1) i2 i3
  let t31 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t12 i0 i1 i2 i3 * t30 i0 i1 i2 i3)
  let t32 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t33 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t32 i0 (0 : Fin 1) i2 i3
  let t34 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t22 i0 i1 i2 i3 * t33 i0 i1 i2 i3)
  let t35 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t29 i0 i1 i2 i3 + t34 i0 i1 i2 i3)
  let t36 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t32 i0 (0 : Fin 1) i2 i3
  let t37 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t26 i0 i1 i2 i3 * t36 i0 i1 i2 i3)
  let t38 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t31 i0 i1 i2 i3 + t37 i0 i1 i2 i3)
  let t39 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t18 i0 i1 i3 i4
  let t40 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t39 i0 i1 (0 : Fin 1) i3 i4
  let t41 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t38 i0 i1 i3 i4
  let t42 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t41 i0 i1 (0 : Fin 1) i3 i4
  let t43 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r23 : Fin 2) => flatRead (fun (r24 : Fin 4) => t35 r23 r24 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t44 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r25 : Fin 2) => flatRead (fun (r26 : Fin 2) => t40 i0 r25 r26 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t45 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r27 : Fin 2) => flatRead (fun (r28 : Fin 2) => t42 i0 r27 r28 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t46 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t45 i0 i1 i3 i2
  let t47 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 4) => t46 r29 r30 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t48 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k31 : Fin 16), (t43 i0 i1 k31 * t47 i0 k31 i2))
  let t49 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r32 : Fin 8) => t48 r32 i2 i3) (i0.val * 4 + i1.val)
  let t50 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t51 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t49 i0 i1 i2 i3 * t50 i0 i1 i2 i3)
  let t52 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r33 : Fin 8) => t51 i0 i1 i2 r33) (fun (r34 : Fin 8) => t0 i0 i1 i2 r34) i3
  let t53 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r35 : Fin 2) => flatRead (fun (r36 : Fin 4) => t44 r35 r36 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t54 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r37 : Fin 2) => flatRead (fun (r38 : Fin 4) => t52 r37 r38 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t55 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k39 : Fin 8), (t54 i0 i1 k39 * t53 i0 k39 i2))
  let t56 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r40 : Fin 8) => t55 r40 i2 i3) (i0.val * 4 + i1.val)
  let t57 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t56 i0 i2 i1 i3
  let t58 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r41 : Fin 4) => flatRead (fun (r42 : Fin 16) => t57 i0 i1 r41 r42) (i2.val % 16)) (i2.val / 16)
  let t59 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_o_proj_weight i1 i0
  let t60 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r43 : Fin 2) => flatRead (fun (r44 : Fin 8) => t58 r43 r44 i1) (i0.val % 8)) (i0.val / 8)
  let t61 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k45 : Fin 64), (t60 i0 k45 * t59 k45 i1))
  let t62 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r46 : Fin 16) => t61 r46 i2) (i0.val * 8 + i1.val)
  t62

noncomputable def hf_llama3_decoder_layer (p_inner_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_input_layernorm_weight : Fin 64 → ℝ) (p_inner_post_attention_layernorm_weight : Fin 64 → ℝ) (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ) (cos : Fin 2 → Fin 8 → Fin 16 → ℝ) (sin : Fin 2 → Fin 8 → Fin 16 → ℝ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2) ^ 2
  let t2 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r0 : Fin 64), t1 i0 i1 r0)
  let t3 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t4 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t2 i0 i1 / t3 i0 i1)
  let t5 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t4 i0 i1
  let t6 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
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
  let t18 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t17 i0 i2 i1 i3
  let t19 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_self_attn_k_proj_weight i1 i0
  let t20 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r6 : Fin 2) => flatRead (fun (r7 : Fin 8) => t12 r6 r7 i1) (i0.val % 8)) (i0.val / 8)
  let t21 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k8 : Fin 64), (t20 i0 k8 * t19 k8 i1))
  let t22 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r9 : Fin 16) => t21 r9 i2) (i0.val * 8 + i1.val)
  let t23 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r10 : Fin 32) => t22 i0 i1 r10) (i2.val * 16 + i3.val)
  let t24 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t23 i0 i2 i1 i3
  let t25 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_self_attn_v_proj_weight i1 i0
  let t26 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r11 : Fin 2) => flatRead (fun (r12 : Fin 8) => t12 r11 r12 i1) (i0.val % 8)) (i0.val / 8)
  let t27 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k13 : Fin 64), (t26 i0 k13 * t25 k13 i1))
  let t28 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r14 : Fin 16) => t27 r14 i2) (i0.val * 8 + i1.val)
  let t29 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r15 : Fin 32) => t28 i0 i1 r15) (i2.val * 16 + i3.val)
  let t30 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t29 i0 i2 i1 i3
  let t31 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r16 : Fin 16) => t18 i0 i1 i2 r16) i3
  let t32 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r17 : Fin 16) => t18 i0 i1 i2 r17) i3
  let t33 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t32 i0 i1 i2 i3)
  let t34 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r18 : Fin 8) => t33 i0 i1 i2 r18) (fun (r19 : Fin 8) => t31 i0 i1 i2 r19)) i3
  let t35 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r20 : Fin 16) => t24 i0 i1 i2 r20) i3
  let t36 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r21 : Fin 16) => t24 i0 i1 i2 r21) i3
  let t37 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t36 i0 i1 i2 i3)
  let t38 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r22 : Fin 8) => t37 i0 i1 i2 r22) (fun (r23 : Fin 8) => t35 i0 i1 i2 r23)) i3
  let t39 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => cos i0 i2 i3
  let t40 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t39 i0 (0 : Fin 1) i2 i3
  let t41 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 * t40 i0 i1 i2 i3)
  let t42 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t39 i0 (0 : Fin 1) i2 i3
  let t43 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t24 i0 i1 i2 i3 * t42 i0 i1 i2 i3)
  let t44 : Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sin i0 i2 i3
  let t45 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t44 i0 (0 : Fin 1) i2 i3
  let t46 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t34 i0 i1 i2 i3 * t45 i0 i1 i2 i3)
  let t47 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t41 i0 i1 i2 i3 + t46 i0 i1 i2 i3)
  let t48 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t44 i0 (0 : Fin 1) i2 i3
  let t49 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t38 i0 i1 i2 i3 * t48 i0 i1 i2 i3)
  let t50 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t43 i0 i1 i2 i3 + t49 i0 i1 i2 i3)
  let t51 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t30 i0 i1 i3 i4
  let t52 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t51 i0 i1 (0 : Fin 1) i3 i4
  let t53 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t50 i0 i1 i3 i4
  let t54 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t53 i0 i1 (0 : Fin 1) i3 i4
  let t55 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r24 : Fin 2) => flatRead (fun (r25 : Fin 4) => t47 r24 r25 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t56 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r26 : Fin 2) => flatRead (fun (r27 : Fin 2) => t52 i0 r26 r27 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t57 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r28 : Fin 2) => flatRead (fun (r29 : Fin 2) => t54 i0 r28 r29 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t58 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t57 i0 i1 i3 i2
  let t59 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r30 : Fin 2) => flatRead (fun (r31 : Fin 4) => t58 r30 r31 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t60 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k32 : Fin 16), (t55 i0 i1 k32 * t59 i0 k32 i2))
  let t61 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r33 : Fin 8) => t60 r33 i2 i3) (i0.val * 4 + i1.val)
  let t62 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t63 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t61 i0 i1 i2 i3 * t62 i0 i1 i2 i3)
  let t64 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r34 : Fin 8) => t63 i0 i1 i2 r34) (fun (r35 : Fin 8) => t0 i0 i1 i2 r35) i3
  let t65 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r36 : Fin 2) => flatRead (fun (r37 : Fin 4) => t56 r36 r37 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t66 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r38 : Fin 2) => flatRead (fun (r39 : Fin 4) => t64 r38 r39 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t67 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k40 : Fin 8), (t66 i0 i1 k40 * t65 i0 k40 i2))
  let t68 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r41 : Fin 8) => t67 r41 i2 i3) (i0.val * 4 + i1.val)
  let t69 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t68 i0 i2 i1 i3
  let t70 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r42 : Fin 4) => flatRead (fun (r43 : Fin 16) => t69 i0 i1 r42 r43) (i2.val % 16)) (i2.val / 16)
  let t71 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_self_attn_o_proj_weight i1 i0
  let t72 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r44 : Fin 2) => flatRead (fun (r45 : Fin 8) => t70 r44 r45 i1) (i0.val % 8)) (i0.val / 8)
  let t73 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k46 : Fin 64), (t72 i0 k46 * t71 k46 i1))
  let t74 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r47 : Fin 16) => t73 r47 i2) (i0.val * 8 + i1.val)
  let t75 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (hidden_states i0 i1 i2 + t74 i0 i1 i2)
  let t76 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t75 i0 i1 i2) ^ 2
  let t77 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r48 : Fin 64), t76 i0 i1 r48)
  let t78 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t79 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t77 i0 i1 / t78 i0 i1)
  let t80 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t79 i0 i1
  let t81 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
  let t82 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t80 i0 i1 i2 + t81 i0 i1 i2)
  let t83 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t82 i0 i1 i2)
  let t84 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t83 i0 i1 (0 : Fin 1)
  let t85 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t75 i0 i1 i2 * t84 i0 i1 i2)
  let t86 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_post_attention_layernorm_weight i2
  let t87 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t86 i0 i1 i2 * t85 i0 i1 i2)
  let t88 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_mlp_gate_proj_weight i1 i0
  let t89 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r49 : Fin 2) => flatRead (fun (r50 : Fin 8) => t87 r49 r50 i1) (i0.val % 8)) (i0.val / 8)
  let t90 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k51 : Fin 64), (t89 i0 k51 * t88 k51 i1))
  let t91 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r52 : Fin 16) => t90 r52 i2) (i0.val * 8 + i1.val)
  let t92 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t91 i0 i1 i2)
  let t93 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_mlp_up_proj_weight i1 i0
  let t94 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r53 : Fin 2) => flatRead (fun (r54 : Fin 8) => t87 r53 r54 i1) (i0.val % 8)) (i0.val / 8)
  let t95 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k55 : Fin 64), (t94 i0 k55 * t93 k55 i1))
  let t96 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r56 : Fin 16) => t95 r56 i2) (i0.val * 8 + i1.val)
  let t97 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t92 i0 i1 i2 * t96 i0 i1 i2)
  let t98 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_mlp_down_proj_weight i1 i0
  let t99 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r57 : Fin 2) => flatRead (fun (r58 : Fin 8) => t97 r57 r58 i1) (i0.val % 8)) (i0.val / 8)
  let t100 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k59 : Fin 176), (t99 i0 k59 * t98 k59 i1))
  let t101 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r60 : Fin 16) => t100 r60 i2) (i0.val * 8 + i1.val)
  let t102 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t75 i0 i1 i2 + t101 i0 i1 i2)
  t102

noncomputable def hf_llama3_causal_lm (p_inner_model_embed_tokens_weight : Fin 256 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_0_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_0_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_0_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_0_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_model_layers_0_input_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_0_post_attention_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_q_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_k_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_v_proj_weight : Fin 32 → Fin 64 → ℝ) (p_inner_model_layers_1_self_attn_o_proj_weight : Fin 64 → Fin 64 → ℝ) (p_inner_model_layers_1_mlp_gate_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_1_mlp_up_proj_weight : Fin 176 → Fin 64 → ℝ) (p_inner_model_layers_1_mlp_down_proj_weight : Fin 64 → Fin 176 → ℝ) (p_inner_model_layers_1_input_layernorm_weight : Fin 64 → ℝ) (p_inner_model_layers_1_post_attention_layernorm_weight : Fin 64 → ℝ) (p_inner_model_norm_weight : Fin 64 → ℝ) (p_inner_lm_head_weight : Fin 256 → Fin 64 → ℝ) (b_inner_model_rotary_emb_inv_freq : Fin 8 → ℝ) (b_inner_model_rotary_emb_original_inv_freq : Fin 8 → ℝ) (input_ids : Fin 2 → Fin 8 → ℤ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool) : Fin 2 → Fin 8 → Fin 256 → ℝ :=
  let t0 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => causal_mask i0 (0 : Fin 1) i2 i3
  let t1 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (0 : ℤ)
  let t2 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (256 : ℤ)
  let t3 : Fin 2 → Fin 8 → Bool := fun i0 i1 => (decide ((input_ids i0 i1) < (t1 i0 i1)))
  let t4 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (input_ids i0 i1 + t2 i0 i1)
  let t5 : Fin 2 → Fin 8 → ℤ := fun i0 i1 => (if t3 i0 i1 then t4 i0 i1 else input_ids i0 i1)
  let t6 : Fin 2 → Fin 8 → Fin 1 → ℤ := fun i0 i1 i2 => t5 i0 i1
  let t7 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => gather1d (fun (g0 : Fin 256) => p_inner_model_embed_tokens_weight g0 i2) (t6 i0 i1 (0 : Fin 1))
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
  let t29 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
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
  let t41 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t40 i0 i2 i1 i3
  let t42 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_k_proj_weight i1 i0
  let t43 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r9 : Fin 2) => flatRead (fun (r10 : Fin 8) => t35 r9 r10 i1) (i0.val % 8)) (i0.val / 8)
  let t44 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k11 : Fin 64), (t43 i0 k11 * t42 k11 i1))
  let t45 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r12 : Fin 16) => t44 r12 i2) (i0.val * 8 + i1.val)
  let t46 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r13 : Fin 32) => t45 i0 i1 r13) (i2.val * 16 + i3.val)
  let t47 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t46 i0 i2 i1 i3
  let t48 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_v_proj_weight i1 i0
  let t49 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r14 : Fin 2) => flatRead (fun (r15 : Fin 8) => t35 r14 r15 i1) (i0.val % 8)) (i0.val / 8)
  let t50 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k16 : Fin 64), (t49 i0 k16 * t48 k16 i1))
  let t51 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r17 : Fin 16) => t50 r17 i2) (i0.val * 8 + i1.val)
  let t52 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r18 : Fin 32) => t51 i0 i1 r18) (i2.val * 16 + i3.val)
  let t53 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t52 i0 i2 i1 i3
  let t54 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r19 : Fin 16) => t41 i0 i1 i2 r19) i3
  let t55 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r20 : Fin 16) => t41 i0 i1 i2 r20) i3
  let t56 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t55 i0 i1 i2 i3)
  let t57 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r21 : Fin 8) => t56 i0 i1 i2 r21) (fun (r22 : Fin 8) => t54 i0 i1 i2 r22)) i3
  let t58 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r23 : Fin 16) => t47 i0 i1 i2 r23) i3
  let t59 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r24 : Fin 16) => t47 i0 i1 i2 r24) i3
  let t60 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t59 i0 i1 i2 i3)
  let t61 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r25 : Fin 8) => t60 i0 i1 i2 r25) (fun (r26 : Fin 8) => t58 i0 i1 i2 r26)) i3
  let t62 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i0 i2 i3
  let t63 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t62 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t64 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t41 i0 i1 i2 i3 * t63 i0 i1 i2 i3)
  let t65 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t62 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t66 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t47 i0 i1 i2 i3 * t65 i0 i1 i2 i3)
  let t67 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t23 i0 i2 i3
  let t68 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t67 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t69 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t57 i0 i1 i2 i3 * t68 i0 i1 i2 i3)
  let t70 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t64 i0 i1 i2 i3 + t69 i0 i1 i2 i3)
  let t71 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t67 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t72 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t61 i0 i1 i2 i3 * t71 i0 i1 i2 i3)
  let t73 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t66 i0 i1 i2 i3 + t72 i0 i1 i2 i3)
  let t74 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t53 i0 i1 i3 i4
  let t75 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t74 i0 i1 (0 : Fin 1) i3 i4
  let t76 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t73 i0 i1 i3 i4
  let t77 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t76 i0 i1 (0 : Fin 1) i3 i4
  let t78 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r27 : Fin 2) => flatRead (fun (r28 : Fin 4) => t70 r27 r28 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t79 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 2) => t75 i0 r29 r30 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t80 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r31 : Fin 2) => flatRead (fun (r32 : Fin 2) => t77 i0 r31 r32 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t81 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t80 i0 i1 i3 i2
  let t82 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r33 : Fin 2) => flatRead (fun (r34 : Fin 4) => t81 r33 r34 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t83 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k35 : Fin 16), (t78 i0 i1 k35 * t82 i0 k35 i2))
  let t84 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r36 : Fin 8) => t83 r36 i2 i3) (i0.val * 4 + i1.val)
  let t85 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t86 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t84 i0 i1 i2 i3 * t85 i0 i1 i2 i3)
  let t87 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r37 : Fin 8) => t86 i0 i1 i2 r37) (fun (r38 : Fin 8) => t0 i0 i1 i2 r38) i3
  let t88 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r39 : Fin 2) => flatRead (fun (r40 : Fin 4) => t79 r39 r40 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t89 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r41 : Fin 2) => flatRead (fun (r42 : Fin 4) => t87 r41 r42 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t90 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k43 : Fin 8), (t89 i0 i1 k43 * t88 i0 k43 i2))
  let t91 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r44 : Fin 8) => t90 r44 i2 i3) (i0.val * 4 + i1.val)
  let t92 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t91 i0 i2 i1 i3
  let t93 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r45 : Fin 4) => flatRead (fun (r46 : Fin 16) => t92 i0 i1 r45 r46) (i2.val % 16)) (i2.val / 16)
  let t94 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_0_self_attn_o_proj_weight i1 i0
  let t95 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r47 : Fin 2) => flatRead (fun (r48 : Fin 8) => t93 r47 r48 i1) (i0.val % 8)) (i0.val / 8)
  let t96 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k49 : Fin 64), (t95 i0 k49 * t94 k49 i1))
  let t97 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r50 : Fin 16) => t96 r50 i2) (i0.val * 8 + i1.val)
  let t98 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t7 i0 i1 i2 + t97 i0 i1 i2)
  let t99 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t98 i0 i1 i2) ^ 2
  let t100 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r51 : Fin 64), t99 i0 i1 r51)
  let t101 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t102 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t100 i0 i1 / t101 i0 i1)
  let t103 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t102 i0 i1
  let t104 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
  let t105 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t103 i0 i1 i2 + t104 i0 i1 i2)
  let t106 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t105 i0 i1 i2)
  let t107 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t106 i0 i1 (0 : Fin 1)
  let t108 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t98 i0 i1 i2 * t107 i0 i1 i2)
  let t109 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_0_post_attention_layernorm_weight i2
  let t110 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t109 i0 i1 i2 * t108 i0 i1 i2)
  let t111 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_gate_proj_weight i1 i0
  let t112 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r52 : Fin 2) => flatRead (fun (r53 : Fin 8) => t110 r52 r53 i1) (i0.val % 8)) (i0.val / 8)
  let t113 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k54 : Fin 64), (t112 i0 k54 * t111 k54 i1))
  let t114 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r55 : Fin 16) => t113 r55 i2) (i0.val * 8 + i1.val)
  let t115 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t114 i0 i1 i2)
  let t116 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_up_proj_weight i1 i0
  let t117 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r56 : Fin 2) => flatRead (fun (r57 : Fin 8) => t110 r56 r57 i1) (i0.val % 8)) (i0.val / 8)
  let t118 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k58 : Fin 64), (t117 i0 k58 * t116 k58 i1))
  let t119 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r59 : Fin 16) => t118 r59 i2) (i0.val * 8 + i1.val)
  let t120 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t115 i0 i1 i2 * t119 i0 i1 i2)
  let t121 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_0_mlp_down_proj_weight i1 i0
  let t122 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r60 : Fin 2) => flatRead (fun (r61 : Fin 8) => t120 r60 r61 i1) (i0.val % 8)) (i0.val / 8)
  let t123 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k62 : Fin 176), (t122 i0 k62 * t121 k62 i1))
  let t124 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r63 : Fin 16) => t123 r63 i2) (i0.val * 8 + i1.val)
  let t125 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t98 i0 i1 i2 + t124 i0 i1 i2)
  let t126 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t125 i0 i1 i2) ^ 2
  let t127 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r64 : Fin 64), t126 i0 i1 r64)
  let t128 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t129 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t127 i0 i1 / t128 i0 i1)
  let t130 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t129 i0 i1
  let t131 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
  let t132 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t130 i0 i1 i2 + t131 i0 i1 i2)
  let t133 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t132 i0 i1 i2)
  let t134 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t133 i0 i1 (0 : Fin 1)
  let t135 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t125 i0 i1 i2 * t134 i0 i1 i2)
  let t136 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_1_input_layernorm_weight i2
  let t137 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t136 i0 i1 i2 * t135 i0 i1 i2)
  let t138 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_q_proj_weight i1 i0
  let t139 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r65 : Fin 2) => flatRead (fun (r66 : Fin 8) => t137 r65 r66 i1) (i0.val % 8)) (i0.val / 8)
  let t140 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k67 : Fin 64), (t139 i0 k67 * t138 k67 i1))
  let t141 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r68 : Fin 16) => t140 r68 i2) (i0.val * 8 + i1.val)
  let t142 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r69 : Fin 64) => t141 i0 i1 r69) (i2.val * 16 + i3.val)
  let t143 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t142 i0 i2 i1 i3
  let t144 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_k_proj_weight i1 i0
  let t145 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r70 : Fin 2) => flatRead (fun (r71 : Fin 8) => t137 r70 r71 i1) (i0.val % 8)) (i0.val / 8)
  let t146 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k72 : Fin 64), (t145 i0 k72 * t144 k72 i1))
  let t147 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r73 : Fin 16) => t146 r73 i2) (i0.val * 8 + i1.val)
  let t148 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r74 : Fin 32) => t147 i0 i1 r74) (i2.val * 16 + i3.val)
  let t149 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t148 i0 i2 i1 i3
  let t150 : Fin 64 → Fin 32 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_v_proj_weight i1 i0
  let t151 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r75 : Fin 2) => flatRead (fun (r76 : Fin 8) => t137 r75 r76 i1) (i0.val % 8)) (i0.val / 8)
  let t152 : Fin 16 → Fin 32 → ℝ := fun i0 i1 => (∑ (k77 : Fin 64), (t151 i0 k77 * t150 k77 i1))
  let t153 : Fin 2 → Fin 8 → Fin 32 → ℝ := fun i0 i1 i2 => flatRead (fun (r78 : Fin 16) => t152 r78 i2) (i0.val * 8 + i1.val)
  let t154 : Fin 2 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r79 : Fin 32) => t153 i0 i1 r79) (i2.val * 16 + i3.val)
  let t155 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t154 i0 i2 i1 i3
  let t156 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r80 : Fin 16) => t143 i0 i1 i2 r80) i3
  let t157 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r81 : Fin 16) => t143 i0 i1 i2 r81) i3
  let t158 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t157 i0 i1 i2 i3)
  let t159 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r82 : Fin 8) => t158 i0 i1 i2 r82) (fun (r83 : Fin 8) => t156 i0 i1 i2 r83)) i3
  let t160 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r84 : Fin 16) => t149 i0 i1 i2 r84) i3
  let t161 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r85 : Fin 16) => t149 i0 i1 i2 r85) i3
  let t162 : Fin 2 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t161 i0 i1 i2 i3)
  let t163 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r86 : Fin 8) => t162 i0 i1 i2 r86) (fun (r87 : Fin 8) => t160 i0 i1 i2 r87)) i3
  let t164 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i0 i2 i3
  let t165 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t164 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t166 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t143 i0 i1 i2 i3 * t165 i0 i1 i2 i3)
  let t167 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t164 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t168 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t149 i0 i1 i2 i3 * t167 i0 i1 i2 i3)
  let t169 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t23 i0 i2 i3
  let t170 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t169 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t171 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t159 i0 i1 i2 i3 * t170 i0 i1 i2 i3)
  let t172 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t166 i0 i1 i2 i3 + t171 i0 i1 i2 i3)
  let t173 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t169 (0 : Fin 1) (0 : Fin 1) i2 i3
  let t174 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t163 i0 i1 i2 i3 * t173 i0 i1 i2 i3)
  let t175 : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t168 i0 i1 i2 i3 + t174 i0 i1 i2 i3)
  let t176 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t155 i0 i1 i3 i4
  let t177 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t176 i0 i1 (0 : Fin 1) i3 i4
  let t178 : Fin 2 → Fin 2 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t175 i0 i1 i3 i4
  let t179 : Fin 2 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t178 i0 i1 (0 : Fin 1) i3 i4
  let t180 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r88 : Fin 2) => flatRead (fun (r89 : Fin 4) => t172 r88 r89 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t181 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r90 : Fin 2) => flatRead (fun (r91 : Fin 2) => t177 i0 r90 r91 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t182 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r92 : Fin 2) => flatRead (fun (r93 : Fin 2) => t179 i0 r92 r93 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t183 : Fin 2 → Fin 4 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t182 i0 i1 i3 i2
  let t184 : Fin 8 → Fin 16 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r94 : Fin 2) => flatRead (fun (r95 : Fin 4) => t183 r94 r95 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t185 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => (∑ (k96 : Fin 16), (t180 i0 i1 k96 * t184 i0 k96 i2))
  let t186 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r97 : Fin 8) => t185 r97 i2 i3) (i0.val * 4 + i1.val)
  let t187 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (0.25 : ℝ)
  let t188 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t186 i0 i1 i2 i3 * t187 i0 i1 i2 i3)
  let t189 : Fin 2 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r98 : Fin 8) => t188 i0 i1 i2 r98) (fun (r99 : Fin 8) => t0 i0 i1 i2 r99) i3
  let t190 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r100 : Fin 2) => flatRead (fun (r101 : Fin 4) => t181 r100 r101 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t191 : Fin 8 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 => flatRead (fun (r102 : Fin 2) => flatRead (fun (r103 : Fin 4) => t189 r102 r103 i1 i2) (i0.val % 4)) (i0.val / 4)
  let t192 : Fin 8 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 => (∑ (k104 : Fin 8), (t191 i0 i1 k104 * t190 i0 k104 i2))
  let t193 : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r105 : Fin 8) => t192 r105 i2 i3) (i0.val * 4 + i1.val)
  let t194 : Fin 2 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t193 i0 i2 i1 i3
  let t195 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r106 : Fin 4) => flatRead (fun (r107 : Fin 16) => t194 i0 i1 r106 r107) (i2.val % 16)) (i2.val / 16)
  let t196 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_self_attn_o_proj_weight i1 i0
  let t197 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r108 : Fin 2) => flatRead (fun (r109 : Fin 8) => t195 r108 r109 i1) (i0.val % 8)) (i0.val / 8)
  let t198 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k110 : Fin 64), (t197 i0 k110 * t196 k110 i1))
  let t199 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r111 : Fin 16) => t198 r111 i2) (i0.val * 8 + i1.val)
  let t200 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t125 i0 i1 i2 + t199 i0 i1 i2)
  let t201 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t200 i0 i1 i2) ^ 2
  let t202 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r112 : Fin 64), t201 i0 i1 r112)
  let t203 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t204 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t202 i0 i1 / t203 i0 i1)
  let t205 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t204 i0 i1
  let t206 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
  let t207 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t205 i0 i1 i2 + t206 i0 i1 i2)
  let t208 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t207 i0 i1 i2)
  let t209 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t208 i0 i1 (0 : Fin 1)
  let t210 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t200 i0 i1 i2 * t209 i0 i1 i2)
  let t211 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_layers_1_post_attention_layernorm_weight i2
  let t212 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t211 i0 i1 i2 * t210 i0 i1 i2)
  let t213 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_gate_proj_weight i1 i0
  let t214 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r113 : Fin 2) => flatRead (fun (r114 : Fin 8) => t212 r113 r114 i1) (i0.val % 8)) (i0.val / 8)
  let t215 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k115 : Fin 64), (t214 i0 k115 * t213 k115 i1))
  let t216 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r116 : Fin 16) => t215 r116 i2) (i0.val * 8 + i1.val)
  let t217 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => silu (t216 i0 i1 i2)
  let t218 : Fin 64 → Fin 176 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_up_proj_weight i1 i0
  let t219 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r117 : Fin 2) => flatRead (fun (r118 : Fin 8) => t212 r117 r118 i1) (i0.val % 8)) (i0.val / 8)
  let t220 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => (∑ (k119 : Fin 64), (t219 i0 k119 * t218 k119 i1))
  let t221 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => flatRead (fun (r120 : Fin 16) => t220 r120 i2) (i0.val * 8 + i1.val)
  let t222 : Fin 2 → Fin 8 → Fin 176 → ℝ := fun i0 i1 i2 => (t217 i0 i1 i2 * t221 i0 i1 i2)
  let t223 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_model_layers_1_mlp_down_proj_weight i1 i0
  let t224 : Fin 16 → Fin 176 → ℝ := fun i0 i1 => flatRead (fun (r121 : Fin 2) => flatRead (fun (r122 : Fin 8) => t222 r121 r122 i1) (i0.val % 8)) (i0.val / 8)
  let t225 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => (∑ (k123 : Fin 176), (t224 i0 k123 * t223 k123 i1))
  let t226 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => flatRead (fun (r124 : Fin 16) => t225 r124 i2) (i0.val * 8 + i1.val)
  let t227 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t200 i0 i1 i2 + t226 i0 i1 i2)
  let t228 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t227 i0 i1 i2) ^ 2
  let t229 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (∑ (r125 : Fin 64), t228 i0 i1 r125)
  let t230 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (64 : ℝ)
  let t231 : Fin 2 → Fin 8 → ℝ := fun i0 i1 => (t229 i0 i1 / t230 i0 i1)
  let t232 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => t231 i0 i1
  let t233 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-05 : ℝ)
  let t234 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => (t232 i0 i1 i2 + t233 i0 i1 i2)
  let t235 : Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t234 i0 i1 i2)
  let t236 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => t235 i0 i1 (0 : Fin 1)
  let t237 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t227 i0 i1 i2 * t236 i0 i1 i2)
  let t238 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => p_inner_model_norm_weight i2
  let t239 : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 => (t238 i0 i1 i2 * t237 i0 i1 i2)
  let t240 : Fin 64 → Fin 256 → ℝ := fun i0 i1 => p_inner_lm_head_weight i1 i0
  let t241 : Fin 16 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r126 : Fin 2) => flatRead (fun (r127 : Fin 8) => t239 r126 r127 i1) (i0.val % 8)) (i0.val / 8)
  let t242 : Fin 16 → Fin 256 → ℝ := fun i0 i1 => (∑ (k128 : Fin 64), (t241 i0 k128 * t240 k128 i1))
  let t243 : Fin 2 → Fin 8 → Fin 256 → ℝ := fun i0 i1 i2 => flatRead (fun (r129 : Fin 16) => t242 r129 i2) (i0.val * 8 + i1.val)
  t243

end

end TorchTitanProofs.HF.Llama3
