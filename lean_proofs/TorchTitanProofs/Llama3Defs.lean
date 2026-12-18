import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted TorchTitan TPU Llama 3 Definitions
Auto-generated from unmodified `torchtitan.models.llama3.Llama3Model` with TPU's
`TpuRealArithmeticComplexRoPE` (real-valued
cache view, bit-identical `max_abs=0.000e+00`) at `llama3_tiny` dims
(`D=64, M=176, H=4, KV=2, HD=16, L=2, V=256, eps=1e-5, theta=500000`, untied `lm_head`).
All 4 targets passed live PyTorch eager validation (`max_abs_err <= 8.55e-7`). -/

namespace TorchTitanProofs.Llama3

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def tt_llama3_apply_rope (q : Fin 8 → Fin 4 → Fin 16 → ℝ) (k : Fin 8 → Fin 2 → Fin 16 → ℝ) (rope_cache : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ) : (Fin 8 → Fin 4 → Fin 16 → ℝ) × (Fin 8 → Fin 2 → Fin 16 → ℝ) :=
  let t0 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r0 : Fin 2) => rope_cache i0 i1 i2 r0) i3
  let t1 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r1 : Fin 2) => rope_cache i0 i1 i2 r1) i3
  let t2 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r2 : Fin 16) => q i0 i1 r2) (i2.val * 2 + i3.val)
  let t3 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r3 : Fin 2) => t2 i0 i1 i2 r3) i3
  let t4 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t5 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t3 i0 i1 i2 i3 * t4 i0 i1 i2 i3)
  let t6 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t1 i0 (0 : Fin 1) i2 i3
  let t7 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t3 i0 i1 i2 i3 * t6 i0 i1 i2 i3)
  let t8 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r4 : Fin 2) => t2 i0 i1 i2 r4) i3
  let t9 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t10 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t8 i0 i1 i2 i3 * t9 i0 i1 i2 i3)
  let t11 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 + t10 i0 i1 i2 i3)
  let t12 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t1 i0 (0 : Fin 1) i2 i3
  let t13 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t8 i0 i1 i2 i3 * t12 i0 i1 i2 i3)
  let t14 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t5 i0 i1 i2 i3 - t13 i0 i1 i2 i3)
  let t15 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r5 : Fin 1) => t14 i0 i1 i2 r5) (fun (r6 : Fin 1) => t11 i0 i1 i2 r6)) i3
  let t16 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 8) => flatRead (fun (r8 : Fin 2) => t15 i0 i1 r7 r8) (i2.val % 2)) (i2.val / 2)
  let t17 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r9 : Fin 16) => k i0 i1 r9) (i2.val * 2 + i3.val)
  let t18 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r10 : Fin 2) => t17 i0 i1 i2 r10) i3
  let t19 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t20 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 * t19 i0 i1 i2 i3)
  let t21 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t1 i0 (0 : Fin 1) i2 i3
  let t22 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 * t21 i0 i1 i2 i3)
  let t23 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r11 : Fin 2) => t17 i0 i1 i2 r11) i3
  let t24 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t25 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t23 i0 i1 i2 i3 * t24 i0 i1 i2 i3)
  let t26 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t22 i0 i1 i2 i3 + t25 i0 i1 i2 i3)
  let t27 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t1 i0 (0 : Fin 1) i2 i3
  let t28 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t23 i0 i1 i2 i3 * t27 i0 i1 i2 i3)
  let t29 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t20 i0 i1 i2 i3 - t28 i0 i1 i2 i3)
  let t30 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r12 : Fin 1) => t29 i0 i1 i2 r12) (fun (r13 : Fin 1) => t26 i0 i1 i2 r13)) i3
  let t31 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r14 : Fin 8) => flatRead (fun (r15 : Fin 2) => t30 i0 i1 r14 r15) (i2.val % 2)) (i2.val / 2)
  (t16, t31)

noncomputable def tt_llama3_attention (p_inner_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_wo_weight : Fin 64 → Fin 64 → ℝ) (b_inner_rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (x : Fin 8 → Fin 64 → ℝ) : Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_qkv_linear_wqkv_weight i1 i0
  let t1 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k0 : Fin 64), (x i0 k0 * t0 k0 i1))
  let t2 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r1 : Fin 128) => t1 i0 r1) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t3 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r2 : Fin 4) => t2 i0 i1 r2 i3) i2
  let t4 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r3 : Fin 4) => t2 i0 i1 r3 i3) i2
  let t5 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r4 : Fin 4) => t2 i0 i1 r4 i3) i2
  let t6 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r5 : Fin 2) => flatRead (fun (r6 : Fin 2) => t3 i0 r5 r6 i2) (i1.val % 2)) (i1.val / 2)
  let t7 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r7 : Fin 1) => t4 i0 i1 r7 i2) 0
  let t8 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r8 : Fin 1) => t5 i0 i1 r8 i2) 0
  let t9 : Fin 8 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r9 : Fin 64) => b_inner_rope_cache r9 i1 i2) i0
  let t10 : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t9 i0 i2 i3
  let t11 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r10 : Fin 2) => t10 i0 i1 i2 r10) i3
  let t12 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r11 : Fin 2) => t10 i0 i1 i2 r11) i3
  let t13 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r12 : Fin 16) => t6 i0 i1 r12) (i2.val * 2 + i3.val)
  let t14 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r13 : Fin 2) => t13 i0 i1 i2 r13) i3
  let t15 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t11 i0 (0 : Fin 1) i2 i3
  let t16 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t14 i0 i1 i2 i3 * t15 i0 i1 i2 i3)
  let t17 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t12 i0 (0 : Fin 1) i2 i3
  let t18 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t14 i0 i1 i2 i3 * t17 i0 i1 i2 i3)
  let t19 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r14 : Fin 2) => t13 i0 i1 i2 r14) i3
  let t20 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t11 i0 (0 : Fin 1) i2 i3
  let t21 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t19 i0 i1 i2 i3 * t20 i0 i1 i2 i3)
  let t22 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 + t21 i0 i1 i2 i3)
  let t23 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t12 i0 (0 : Fin 1) i2 i3
  let t24 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t19 i0 i1 i2 i3 * t23 i0 i1 i2 i3)
  let t25 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t16 i0 i1 i2 i3 - t24 i0 i1 i2 i3)
  let t26 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r15 : Fin 1) => t25 i0 i1 i2 r15) (fun (r16 : Fin 1) => t22 i0 i1 i2 r16)) i3
  let t27 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r17 : Fin 8) => flatRead (fun (r18 : Fin 2) => t26 i0 i1 r17 r18) (i2.val % 2)) (i2.val / 2)
  let t28 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r19 : Fin 16) => t7 i0 i1 r19) (i2.val * 2 + i3.val)
  let t29 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r20 : Fin 2) => t28 i0 i1 i2 r20) i3
  let t30 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t11 i0 (0 : Fin 1) i2 i3
  let t31 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t29 i0 i1 i2 i3 * t30 i0 i1 i2 i3)
  let t32 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t12 i0 (0 : Fin 1) i2 i3
  let t33 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t29 i0 i1 i2 i3 * t32 i0 i1 i2 i3)
  let t34 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r21 : Fin 2) => t28 i0 i1 i2 r21) i3
  let t35 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t11 i0 (0 : Fin 1) i2 i3
  let t36 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t34 i0 i1 i2 i3 * t35 i0 i1 i2 i3)
  let t37 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t33 i0 i1 i2 i3 + t36 i0 i1 i2 i3)
  let t38 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t12 i0 (0 : Fin 1) i2 i3
  let t39 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t34 i0 i1 i2 i3 * t38 i0 i1 i2 i3)
  let t40 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t31 i0 i1 i2 i3 - t39 i0 i1 i2 i3)
  let t41 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r22 : Fin 1) => t40 i0 i1 i2 r22) (fun (r23 : Fin 1) => t37 i0 i1 i2 r23)) i3
  let t42 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r24 : Fin 8) => flatRead (fun (r25 : Fin 2) => t41 i0 i1 r24 r25) (i2.val % 2)) (i2.val / 2)
  let t43 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t27 i1 i2 i3
  let t44 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t43 i0 i2 i1 i3
  let t45 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t8 i1 i2 i3
  let t46 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t45 i0 i2 i1 i3
  let t47 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t42 i1 i2 i3
  let t48 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t47 i0 i2 i1 i3
  let t49 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t48 i0 i1 i3 i4
  let t50 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r26 : Fin 2) => flatRead (fun (r27 : Fin 2) => t49 i0 r26 r27 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t51 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t46 i0 i1 i3 i4
  let t52 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r28 : Fin 2) => flatRead (fun (r29 : Fin 2) => t51 i0 r28 r29 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t53 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k30 : Fin 16), (t44 i0 i1 i2 k30 * t50 i0 i1 i3 k30))
  let t54 : ℝ := (16 : ℝ)
  let t55 : ℝ := rsqrt (t54)
  let t56 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t55
  let t57 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 * t56 i0 i1 i2 i3)
  let t58 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t59 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t60 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t58 i0 i1) ≥ (t59 i0 i1)))
  let t61 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t60 i2 i3
  let t62 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r31 : Fin 8) => t57 i0 i1 i2 r31) (fun (r32 : Fin 8) => t61 i0 i1 i2 r32) i3
  let t63 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k33 : Fin 8), (t62 i0 i1 i2 k33 * t52 i0 i1 k33 i3))
  let t64 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t63 i0 i2 i1 i3
  let t65 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r34 : Fin 1) => t64 r34 i0 i1 i2) 0
  let t66 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r35 : Fin 4) => flatRead (fun (r36 : Fin 16) => t65 i0 r35 r36) (i1.val % 16)) (i1.val / 16)
  let t67 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_wo_weight i1 i0
  let t68 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k37 : Fin 64), (t66 i0 k37 * t67 k37 i1))
  t68

noncomputable def tt_llama3_decoder_layer (p_inner_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_attention_norm_weight : Fin 64 → ℝ) (p_inner_ffn_norm_weight : Fin 64 → ℝ) (b_inner_attention_rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (x : Fin 8 → Fin 64 → ℝ) : Fin 8 → Fin 64 → ℝ :=
  let t0 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (x i0 i1) ^ 2
  let t1 : Fin 8 → ℝ := fun i0 => (∑ (r0 : Fin 64), t0 i0 r0)
  let t2 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t3 : Fin 8 → ℝ := fun i0 => (t1 i0 / t2 i0)
  let t4 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t3 i0
  let t5 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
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
  let t21 : Fin 8 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r10 : Fin 64) => b_inner_attention_rope_cache r10 i1 i2) i0
  let t22 : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t21 i0 i2 i3
  let t23 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r11 : Fin 2) => t22 i0 i1 i2 r11) i3
  let t24 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r12 : Fin 2) => t22 i0 i1 i2 r12) i3
  let t25 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r13 : Fin 16) => t18 i0 i1 r13) (i2.val * 2 + i3.val)
  let t26 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r14 : Fin 2) => t25 i0 i1 i2 r14) i3
  let t27 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t23 i0 (0 : Fin 1) i2 i3
  let t28 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t26 i0 i1 i2 i3 * t27 i0 i1 i2 i3)
  let t29 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t24 i0 (0 : Fin 1) i2 i3
  let t30 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t26 i0 i1 i2 i3 * t29 i0 i1 i2 i3)
  let t31 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r15 : Fin 2) => t25 i0 i1 i2 r15) i3
  let t32 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t23 i0 (0 : Fin 1) i2 i3
  let t33 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t31 i0 i1 i2 i3 * t32 i0 i1 i2 i3)
  let t34 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t30 i0 i1 i2 i3 + t33 i0 i1 i2 i3)
  let t35 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t24 i0 (0 : Fin 1) i2 i3
  let t36 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t31 i0 i1 i2 i3 * t35 i0 i1 i2 i3)
  let t37 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t28 i0 i1 i2 i3 - t36 i0 i1 i2 i3)
  let t38 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r16 : Fin 1) => t37 i0 i1 i2 r16) (fun (r17 : Fin 1) => t34 i0 i1 i2 r17)) i3
  let t39 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r18 : Fin 8) => flatRead (fun (r19 : Fin 2) => t38 i0 i1 r18 r19) (i2.val % 2)) (i2.val / 2)
  let t40 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r20 : Fin 16) => t19 i0 i1 r20) (i2.val * 2 + i3.val)
  let t41 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r21 : Fin 2) => t40 i0 i1 i2 r21) i3
  let t42 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t23 i0 (0 : Fin 1) i2 i3
  let t43 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t41 i0 i1 i2 i3 * t42 i0 i1 i2 i3)
  let t44 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t24 i0 (0 : Fin 1) i2 i3
  let t45 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t41 i0 i1 i2 i3 * t44 i0 i1 i2 i3)
  let t46 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r22 : Fin 2) => t40 i0 i1 i2 r22) i3
  let t47 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t23 i0 (0 : Fin 1) i2 i3
  let t48 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t46 i0 i1 i2 i3 * t47 i0 i1 i2 i3)
  let t49 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t45 i0 i1 i2 i3 + t48 i0 i1 i2 i3)
  let t50 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t24 i0 (0 : Fin 1) i2 i3
  let t51 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t46 i0 i1 i2 i3 * t50 i0 i1 i2 i3)
  let t52 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t43 i0 i1 i2 i3 - t51 i0 i1 i2 i3)
  let t53 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r23 : Fin 1) => t52 i0 i1 i2 r23) (fun (r24 : Fin 1) => t49 i0 i1 i2 r24)) i3
  let t54 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r25 : Fin 8) => flatRead (fun (r26 : Fin 2) => t53 i0 i1 r25 r26) (i2.val % 2)) (i2.val / 2)
  let t55 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t39 i1 i2 i3
  let t56 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t55 i0 i2 i1 i3
  let t57 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t20 i1 i2 i3
  let t58 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t57 i0 i2 i1 i3
  let t59 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t54 i1 i2 i3
  let t60 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t59 i0 i2 i1 i3
  let t61 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t60 i0 i1 i3 i4
  let t62 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r27 : Fin 2) => flatRead (fun (r28 : Fin 2) => t61 i0 r27 r28 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t63 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t58 i0 i1 i3 i4
  let t64 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r29 : Fin 2) => flatRead (fun (r30 : Fin 2) => t63 i0 r29 r30 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t65 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k31 : Fin 16), (t56 i0 i1 i2 k31 * t62 i0 i1 i3 k31))
  let t66 : ℝ := (16 : ℝ)
  let t67 : ℝ := rsqrt (t66)
  let t68 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t67
  let t69 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t65 i0 i1 i2 i3 * t68 i0 i1 i2 i3)
  let t70 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t71 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t72 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t70 i0 i1) ≥ (t71 i0 i1)))
  let t73 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t72 i2 i3
  let t74 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r32 : Fin 8) => t69 i0 i1 i2 r32) (fun (r33 : Fin 8) => t73 i0 i1 i2 r33) i3
  let t75 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k34 : Fin 8), (t74 i0 i1 i2 k34 * t64 i0 i1 k34 i3))
  let t76 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t75 i0 i2 i1 i3
  let t77 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r35 : Fin 1) => t76 r35 i0 i1 i2) 0
  let t78 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r36 : Fin 4) => flatRead (fun (r37 : Fin 16) => t77 i0 r36 r37) (i1.val % 16)) (i1.val / 16)
  let t79 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_attention_wo_weight i1 i0
  let t80 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k38 : Fin 64), (t78 i0 k38 * t79 k38 i1))
  let t81 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (x i0 i1 + t80 i0 i1)
  let t82 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t81 i0 i1) ^ 2
  let t83 : Fin 8 → ℝ := fun i0 => (∑ (r39 : Fin 64), t82 i0 r39)
  let t84 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t85 : Fin 8 → ℝ := fun i0 => (t83 i0 / t84 i0)
  let t86 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t85 i0
  let t87 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
  let t88 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t86 i0 i1 + t87 i0 i1)
  let t89 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t88 i0 i1)
  let t90 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t89 i0 (0 : Fin 1)
  let t91 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t81 i0 i1 * t90 i0 i1)
  let t92 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_ffn_norm_weight i1
  let t93 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t91 i0 i1 * t92 i0 i1)
  let t94 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_feed_forward_w13_weight i1 i0
  let t95 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k40 : Fin 64), (t93 i0 k40 * t94 k40 i1))
  let t96 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r41 : Fin 352) => t95 i0 r41) (i1.val * 2 + i2.val)
  let t97 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r42 : Fin 2) => t96 i0 i1 r42) i2
  let t98 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r43 : Fin 2) => t96 i0 i1 r43) i2
  let t99 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t97 i0 i1 (0 : Fin 1)
  let t100 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t99 i0 i1)
  let t101 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t98 i0 i1 (0 : Fin 1)
  let t102 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t100 i0 i1 * t101 i0 i1)
  let t103 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_feed_forward_w2_weight i1 i0
  let t104 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k44 : Fin 176), (t102 i0 k44 * t103 k44 i1))
  let t105 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t81 i0 i1 + t104 i0 i1)
  t105

noncomputable def tt_llama3_causal_lm (p_inner_tok_embeddings_weight : Fin 256 → Fin 64 → ℝ) (p_inner_layers_0_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_layers_0_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_layers_0_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_layers_0_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_layers_0_attention_norm_weight : Fin 64 → ℝ) (p_inner_layers_0_ffn_norm_weight : Fin 64 → ℝ) (p_inner_layers_1_attention_qkv_linear_wqkv_weight : Fin 128 → Fin 64 → ℝ) (p_inner_layers_1_attention_wo_weight : Fin 64 → Fin 64 → ℝ) (p_inner_layers_1_feed_forward_w13_weight : Fin 352 → Fin 64 → ℝ) (p_inner_layers_1_feed_forward_w2_weight : Fin 64 → Fin 176 → ℝ) (p_inner_layers_1_attention_norm_weight : Fin 64 → ℝ) (p_inner_layers_1_ffn_norm_weight : Fin 64 → ℝ) (p_inner_norm_weight : Fin 64 → ℝ) (p_inner_lm_head_weight : Fin 256 → Fin 64 → ℝ) (b_inner_layers_0_attention_rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (b_inner_layers_1_attention_rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (tokens : Fin 8 → ℤ) : Fin 8 → Fin 256 → ℝ :=
  let t0 : Fin 8 → ℤ := fun i0 => (0 : ℤ)
  let t1 : Fin 8 → ℤ := fun i0 => (256 : ℤ)
  let t2 : Fin 8 → Bool := fun i0 => (decide ((tokens i0) < (t0 i0)))
  let t3 : Fin 8 → ℤ := fun i0 => (tokens i0 + t1 i0)
  let t4 : Fin 8 → ℤ := fun i0 => (if t2 i0 then t3 i0 else tokens i0)
  let t5 : Fin 8 → Fin 1 → ℤ := fun i0 i1 => t4 i0
  let t6 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => gather1d (fun (g0 : Fin 256) => p_inner_tok_embeddings_weight g0 i1) (t5 i0 (0 : Fin 1))
  let t7 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t6 i0 i1) ^ 2
  let t8 : Fin 8 → ℝ := fun i0 => (∑ (r1 : Fin 64), t7 i0 r1)
  let t9 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t10 : Fin 8 → ℝ := fun i0 => (t8 i0 / t9 i0)
  let t11 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t10 i0
  let t12 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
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
  let t28 : Fin 8 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r11 : Fin 64) => b_inner_layers_0_attention_rope_cache r11 i1 i2) i0
  let t29 : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t28 i0 i2 i3
  let t30 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r12 : Fin 2) => t29 i0 i1 i2 r12) i3
  let t31 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r13 : Fin 2) => t29 i0 i1 i2 r13) i3
  let t32 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r14 : Fin 16) => t25 i0 i1 r14) (i2.val * 2 + i3.val)
  let t33 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r15 : Fin 2) => t32 i0 i1 i2 r15) i3
  let t34 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t30 i0 (0 : Fin 1) i2 i3
  let t35 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t33 i0 i1 i2 i3 * t34 i0 i1 i2 i3)
  let t36 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t31 i0 (0 : Fin 1) i2 i3
  let t37 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t33 i0 i1 i2 i3 * t36 i0 i1 i2 i3)
  let t38 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r16 : Fin 2) => t32 i0 i1 i2 r16) i3
  let t39 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t30 i0 (0 : Fin 1) i2 i3
  let t40 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t38 i0 i1 i2 i3 * t39 i0 i1 i2 i3)
  let t41 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t37 i0 i1 i2 i3 + t40 i0 i1 i2 i3)
  let t42 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t31 i0 (0 : Fin 1) i2 i3
  let t43 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t38 i0 i1 i2 i3 * t42 i0 i1 i2 i3)
  let t44 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t35 i0 i1 i2 i3 - t43 i0 i1 i2 i3)
  let t45 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r17 : Fin 1) => t44 i0 i1 i2 r17) (fun (r18 : Fin 1) => t41 i0 i1 i2 r18)) i3
  let t46 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r19 : Fin 8) => flatRead (fun (r20 : Fin 2) => t45 i0 i1 r19 r20) (i2.val % 2)) (i2.val / 2)
  let t47 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r21 : Fin 16) => t26 i0 i1 r21) (i2.val * 2 + i3.val)
  let t48 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r22 : Fin 2) => t47 i0 i1 i2 r22) i3
  let t49 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t30 i0 (0 : Fin 1) i2 i3
  let t50 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t48 i0 i1 i2 i3 * t49 i0 i1 i2 i3)
  let t51 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t31 i0 (0 : Fin 1) i2 i3
  let t52 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t48 i0 i1 i2 i3 * t51 i0 i1 i2 i3)
  let t53 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r23 : Fin 2) => t47 i0 i1 i2 r23) i3
  let t54 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t30 i0 (0 : Fin 1) i2 i3
  let t55 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 * t54 i0 i1 i2 i3)
  let t56 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t52 i0 i1 i2 i3 + t55 i0 i1 i2 i3)
  let t57 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t31 i0 (0 : Fin 1) i2 i3
  let t58 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t53 i0 i1 i2 i3 * t57 i0 i1 i2 i3)
  let t59 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t50 i0 i1 i2 i3 - t58 i0 i1 i2 i3)
  let t60 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r24 : Fin 1) => t59 i0 i1 i2 r24) (fun (r25 : Fin 1) => t56 i0 i1 i2 r25)) i3
  let t61 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r26 : Fin 8) => flatRead (fun (r27 : Fin 2) => t60 i0 i1 r26 r27) (i2.val % 2)) (i2.val / 2)
  let t62 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t46 i1 i2 i3
  let t63 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t62 i0 i2 i1 i3
  let t64 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t27 i1 i2 i3
  let t65 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t64 i0 i2 i1 i3
  let t66 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t61 i1 i2 i3
  let t67 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t66 i0 i2 i1 i3
  let t68 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t67 i0 i1 i3 i4
  let t69 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r28 : Fin 2) => flatRead (fun (r29 : Fin 2) => t68 i0 r28 r29 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t70 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t65 i0 i1 i3 i4
  let t71 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r30 : Fin 2) => flatRead (fun (r31 : Fin 2) => t70 i0 r30 r31 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t72 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k32 : Fin 16), (t63 i0 i1 i2 k32 * t69 i0 i1 i3 k32))
  let t73 : ℝ := (16 : ℝ)
  let t74 : ℝ := rsqrt (t73)
  let t75 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t74
  let t76 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t72 i0 i1 i2 i3 * t75 i0 i1 i2 i3)
  let t77 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t78 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t79 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t77 i0 i1) ≥ (t78 i0 i1)))
  let t80 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t79 i2 i3
  let t81 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r33 : Fin 8) => t76 i0 i1 i2 r33) (fun (r34 : Fin 8) => t80 i0 i1 i2 r34) i3
  let t82 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k35 : Fin 8), (t81 i0 i1 i2 k35 * t71 i0 i1 k35 i3))
  let t83 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t82 i0 i2 i1 i3
  let t84 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r36 : Fin 1) => t83 r36 i0 i1 i2) 0
  let t85 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r37 : Fin 4) => flatRead (fun (r38 : Fin 16) => t84 i0 r37 r38) (i1.val % 16)) (i1.val / 16)
  let t86 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_attention_wo_weight i1 i0
  let t87 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k39 : Fin 64), (t85 i0 k39 * t86 k39 i1))
  let t88 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t6 i0 i1 + t87 i0 i1)
  let t89 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t88 i0 i1) ^ 2
  let t90 : Fin 8 → ℝ := fun i0 => (∑ (r40 : Fin 64), t89 i0 r40)
  let t91 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t92 : Fin 8 → ℝ := fun i0 => (t90 i0 / t91 i0)
  let t93 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t92 i0
  let t94 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
  let t95 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t93 i0 i1 + t94 i0 i1)
  let t96 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t95 i0 i1)
  let t97 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t96 i0 (0 : Fin 1)
  let t98 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t88 i0 i1 * t97 i0 i1)
  let t99 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_ffn_norm_weight i1
  let t100 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t98 i0 i1 * t99 i0 i1)
  let t101 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_layers_0_feed_forward_w13_weight i1 i0
  let t102 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k41 : Fin 64), (t100 i0 k41 * t101 k41 i1))
  let t103 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r42 : Fin 352) => t102 i0 r42) (i1.val * 2 + i2.val)
  let t104 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r43 : Fin 2) => t103 i0 i1 r43) i2
  let t105 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r44 : Fin 2) => t103 i0 i1 r44) i2
  let t106 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t104 i0 i1 (0 : Fin 1)
  let t107 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t106 i0 i1)
  let t108 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t105 i0 i1 (0 : Fin 1)
  let t109 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t107 i0 i1 * t108 i0 i1)
  let t110 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_0_feed_forward_w2_weight i1 i0
  let t111 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k45 : Fin 176), (t109 i0 k45 * t110 k45 i1))
  let t112 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t88 i0 i1 + t111 i0 i1)
  let t113 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t112 i0 i1) ^ 2
  let t114 : Fin 8 → ℝ := fun i0 => (∑ (r46 : Fin 64), t113 i0 r46)
  let t115 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t116 : Fin 8 → ℝ := fun i0 => (t114 i0 / t115 i0)
  let t117 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t116 i0
  let t118 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
  let t119 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t117 i0 i1 + t118 i0 i1)
  let t120 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t119 i0 i1)
  let t121 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t120 i0 (0 : Fin 1)
  let t122 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t112 i0 i1 * t121 i0 i1)
  let t123 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_attention_norm_weight i1
  let t124 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t122 i0 i1 * t123 i0 i1)
  let t125 : Fin 64 → Fin 128 → ℝ := fun i0 i1 => p_inner_layers_1_attention_qkv_linear_wqkv_weight i1 i0
  let t126 : Fin 8 → Fin 128 → ℝ := fun i0 i1 => (∑ (k47 : Fin 64), (t124 i0 k47 * t125 k47 i1))
  let t127 : Fin 8 → Fin 2 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r48 : Fin 128) => t126 i0 r48) ((i1.val * 4 + i2.val) * 16 + i3.val)
  let t128 : Fin 8 → Fin 2 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r49 : Fin 4) => t127 i0 i1 r49 i3) i2
  let t129 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 2 1 (fun (r50 : Fin 4) => t127 i0 i1 r50 i3) i2
  let t130 : Fin 8 → Fin 2 → Fin 1 → Fin 16 → ℝ := fun i0 i1 i2 i3 => sliceAxis 3 1 (fun (r51 : Fin 4) => t127 i0 i1 r51 i3) i2
  let t131 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r52 : Fin 2) => flatRead (fun (r53 : Fin 2) => t128 i0 r52 r53 i2) (i1.val % 2)) (i1.val / 2)
  let t132 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r54 : Fin 1) => t129 i0 i1 r54 i2) 0
  let t133 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r55 : Fin 1) => t130 i0 i1 r55 i2) 0
  let t134 : Fin 8 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r56 : Fin 64) => b_inner_layers_1_attention_rope_cache r56 i1 i2) i0
  let t135 : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t134 i0 i2 i3
  let t136 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r57 : Fin 2) => t135 i0 i1 i2 r57) i3
  let t137 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r58 : Fin 2) => t135 i0 i1 i2 r58) i3
  let t138 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r59 : Fin 16) => t131 i0 i1 r59) (i2.val * 2 + i3.val)
  let t139 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r60 : Fin 2) => t138 i0 i1 i2 r60) i3
  let t140 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t136 i0 (0 : Fin 1) i2 i3
  let t141 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t139 i0 i1 i2 i3 * t140 i0 i1 i2 i3)
  let t142 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t137 i0 (0 : Fin 1) i2 i3
  let t143 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t139 i0 i1 i2 i3 * t142 i0 i1 i2 i3)
  let t144 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r61 : Fin 2) => t138 i0 i1 i2 r61) i3
  let t145 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t136 i0 (0 : Fin 1) i2 i3
  let t146 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t144 i0 i1 i2 i3 * t145 i0 i1 i2 i3)
  let t147 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t143 i0 i1 i2 i3 + t146 i0 i1 i2 i3)
  let t148 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t137 i0 (0 : Fin 1) i2 i3
  let t149 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t144 i0 i1 i2 i3 * t148 i0 i1 i2 i3)
  let t150 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t141 i0 i1 i2 i3 - t149 i0 i1 i2 i3)
  let t151 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r62 : Fin 1) => t150 i0 i1 i2 r62) (fun (r63 : Fin 1) => t147 i0 i1 i2 r63)) i3
  let t152 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r64 : Fin 8) => flatRead (fun (r65 : Fin 2) => t151 i0 i1 r64 r65) (i2.val % 2)) (i2.val / 2)
  let t153 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r66 : Fin 16) => t132 i0 i1 r66) (i2.val * 2 + i3.val)
  let t154 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r67 : Fin 2) => t153 i0 i1 i2 r67) i3
  let t155 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t136 i0 (0 : Fin 1) i2 i3
  let t156 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t154 i0 i1 i2 i3 * t155 i0 i1 i2 i3)
  let t157 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t137 i0 (0 : Fin 1) i2 i3
  let t158 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t154 i0 i1 i2 i3 * t157 i0 i1 i2 i3)
  let t159 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r68 : Fin 2) => t153 i0 i1 i2 r68) i3
  let t160 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t136 i0 (0 : Fin 1) i2 i3
  let t161 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t159 i0 i1 i2 i3 * t160 i0 i1 i2 i3)
  let t162 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t158 i0 i1 i2 i3 + t161 i0 i1 i2 i3)
  let t163 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t137 i0 (0 : Fin 1) i2 i3
  let t164 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t159 i0 i1 i2 i3 * t163 i0 i1 i2 i3)
  let t165 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t156 i0 i1 i2 i3 - t164 i0 i1 i2 i3)
  let t166 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r69 : Fin 1) => t165 i0 i1 i2 r69) (fun (r70 : Fin 1) => t162 i0 i1 i2 r70)) i3
  let t167 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r71 : Fin 8) => flatRead (fun (r72 : Fin 2) => t166 i0 i1 r71 r72) (i2.val % 2)) (i2.val / 2)
  let t168 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t152 i1 i2 i3
  let t169 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t168 i0 i2 i1 i3
  let t170 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t133 i1 i2 i3
  let t171 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t170 i0 i2 i1 i3
  let t172 : Fin 1 → Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t167 i1 i2 i3
  let t173 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t172 i0 i2 i1 i3
  let t174 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t173 i0 i1 i3 i4
  let t175 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r73 : Fin 2) => flatRead (fun (r74 : Fin 2) => t174 i0 r73 r74 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t176 : Fin 1 → Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 i4 => t171 i0 i1 i3 i4
  let t177 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r75 : Fin 2) => flatRead (fun (r76 : Fin 2) => t176 i0 r75 r76 i2 i3) (i1.val % 2)) (i1.val / 2)
  let t178 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (∑ (k77 : Fin 16), (t169 i0 i1 i2 k77 * t175 i0 i1 i3 k77))
  let t179 : ℝ := (16 : ℝ)
  let t180 : ℝ := rsqrt (t179)
  let t181 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => t180
  let t182 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => (t178 i0 i1 i2 i3 * t181 i0 i1 i2 i3)
  let t183 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i0.val : ℤ)
  let t184 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => (i1.val : ℤ)
  let t185 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t183 i0 i1) ≥ (t184 i0 i1)))
  let t186 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → Bool := fun i0 i1 i2 i3 => t185 i2 i3
  let t187 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => maskedSoftmaxLast (fun (r78 : Fin 8) => t182 i0 i1 i2 r78) (fun (r79 : Fin 8) => t186 i0 i1 i2 r79) i3
  let t188 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (∑ (k80 : Fin 8), (t187 i0 i1 i2 k80 * t177 i0 i1 k80 i3))
  let t189 : Fin 1 → Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t188 i0 i2 i1 i3
  let t190 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r81 : Fin 1) => t189 r81 i0 i1 i2) 0
  let t191 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => flatRead (fun (r82 : Fin 4) => flatRead (fun (r83 : Fin 16) => t190 i0 r82 r83) (i1.val % 16)) (i1.val / 16)
  let t192 : Fin 64 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_attention_wo_weight i1 i0
  let t193 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k84 : Fin 64), (t191 i0 k84 * t192 k84 i1))
  let t194 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t112 i0 i1 + t193 i0 i1)
  let t195 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t194 i0 i1) ^ 2
  let t196 : Fin 8 → ℝ := fun i0 => (∑ (r85 : Fin 64), t195 i0 r85)
  let t197 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t198 : Fin 8 → ℝ := fun i0 => (t196 i0 / t197 i0)
  let t199 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t198 i0
  let t200 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
  let t201 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t199 i0 i1 + t200 i0 i1)
  let t202 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t201 i0 i1)
  let t203 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t202 i0 (0 : Fin 1)
  let t204 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t194 i0 i1 * t203 i0 i1)
  let t205 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_ffn_norm_weight i1
  let t206 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t204 i0 i1 * t205 i0 i1)
  let t207 : Fin 64 → Fin 352 → ℝ := fun i0 i1 => p_inner_layers_1_feed_forward_w13_weight i1 i0
  let t208 : Fin 8 → Fin 352 → ℝ := fun i0 i1 => (∑ (k86 : Fin 64), (t206 i0 k86 * t207 k86 i1))
  let t209 : Fin 8 → Fin 176 → Fin 2 → ℝ := fun i0 i1 i2 => flatRead (fun (r87 : Fin 352) => t208 i0 r87) (i1.val * 2 + i2.val)
  let t210 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r88 : Fin 2) => t209 i0 i1 r88) i2
  let t211 : Fin 8 → Fin 176 → Fin 1 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r89 : Fin 2) => t209 i0 i1 r89) i2
  let t212 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t210 i0 i1 (0 : Fin 1)
  let t213 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => silu (t212 i0 i1)
  let t214 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => t211 i0 i1 (0 : Fin 1)
  let t215 : Fin 8 → Fin 176 → ℝ := fun i0 i1 => (t213 i0 i1 * t214 i0 i1)
  let t216 : Fin 176 → Fin 64 → ℝ := fun i0 i1 => p_inner_layers_1_feed_forward_w2_weight i1 i0
  let t217 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k90 : Fin 176), (t215 i0 k90 * t216 k90 i1))
  let t218 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t194 i0 i1 + t217 i0 i1)
  let t219 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t218 i0 i1) ^ 2
  let t220 : Fin 8 → ℝ := fun i0 => (∑ (r91 : Fin 64), t219 i0 r91)
  let t221 : Fin 8 → ℝ := fun i0 => (64 : ℝ)
  let t222 : Fin 8 → ℝ := fun i0 => (t220 i0 / t221 i0)
  let t223 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t222 i0
  let t224 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (1e-05 : ℝ)
  let t225 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => (t223 i0 i1 + t224 i0 i1)
  let t226 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => rsqrt (t225 i0 i1)
  let t227 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t226 i0 (0 : Fin 1)
  let t228 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t218 i0 i1 * t227 i0 i1)
  let t229 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => p_inner_norm_weight i1
  let t230 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (t228 i0 i1 * t229 i0 i1)
  let t231 : Fin 64 → Fin 256 → ℝ := fun i0 i1 => p_inner_lm_head_weight i1 i0
  let t232 : Fin 8 → Fin 256 → ℝ := fun i0 i1 => (∑ (k92 : Fin 64), (t230 i0 k92 * t231 k92 i1))
  t232

end

end TorchTitanProofs.Llama3
