import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted TorchTitan TPU Backward Definitions
Auto-generated from unmodified TorchTitan PyTorch backward passes (including hand-written
custom `torch.autograd.Function.backward` implementations):

1. `tt_router_gate_linear_bwd` — `_RouterGateLinearFunction.backward` (`models/common/linear.py`,
   live parity vs HF `0.000e+00`, `max_abs_err = 1.082e-06`)
2. `tt_distinct_row_gather_bwd` — `_DistinctRowGather.backward` (`router.py` scatter-free VPU
   one-hot `where` masks, live parity vs HF `0.000e+00`, `max_abs_err = 2.980e-08`)
3. `tt_llama3_rope_bwd` — `TpuRealArithmeticComplexRoPE` backward (interleaved `(2j, 2j+1)`,
   live parity vs HF `0.000e+00`, `max_abs_err = 3.946e-07`)
4. `tt_rmsnorm_offset_bwd` — `OffsetRMSNorm` backward (live parity vs HF `0.000e+00`,
   `max_abs_err = 4.989e-07`)
5. `tt_causal_conv_silu_bwd` — `_CausalConvSilu.backward` (`gated_delta.py` end-padded
   shifted-slice TPU backward + `silu_backward`, live parity vs HF `dx = 0.000e+00`,
   `dw = 2.384e-07`, `max_abs_err = 4.807e-07`) -/

namespace TorchTitanProofs.Backward

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def tt_router_gate_linear_bwd (arg0_1 : Fin 8 → Fin 64 → ℝ) (arg1_1 : Fin 8 → Fin 64 → ℝ) (arg2_1 : Fin 8 → Fin 8 → ℝ) : (Fin 8 → Fin 64 → ℝ) × (Fin 8 → Fin 64 → ℝ) :=
  let t0 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k0 : Fin 8), (arg2_1 i0 k0 * arg1_1 k0 i1))
  let t1 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => arg2_1 i1 i0
  let t2 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k1 : Fin 8), (t1 i0 k1 * arg0_1 k1 i1))
  (t0, t2)

noncomputable def tt_distinct_row_gather_bwd (arg0_1 : Fin 8 → Fin 8 → ℝ) (arg1_1 : Fin 8 → Fin 2 → ℤ) (arg2_1 : Fin 8 → Fin 2 → ℝ) : (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 8 → ℝ) :=
  let t0 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (0 : ℤ)
  let t1 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (8 : ℤ)
  let t2 : Fin 8 → Fin 2 → Bool := fun i0 i1 => (decide ((arg1_1 i0 i1) < (t0 i0 i1)))
  let t3 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (arg1_1 i0 i1 + t1 i0 i1)
  let t4 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (if t2 i0 i1 then t3 i0 i1 else arg1_1 i0 i1)
  let t5 : Fin 8 → Fin 2 → Fin 1 → ℤ := fun i0 i1 i2 => t4 i0 i1
  let t6 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => gather1d (fun (g0 : Fin 8) => arg0_1 i0 g0) (t5 i0 i1 (0 : Fin 1))
  let t7 : Fin 8 → ℤ := fun i0 => (i0.val : ℤ)
  let t8 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r1 : Fin 2) => arg2_1 i0 r1) i1
  let t9 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 1 1 (fun (r2 : Fin 2) => arg2_1 i0 r2) i1
  let t10 : Fin 8 → Fin 1 → ℤ := fun i0 i1 => sliceAxis 0 1 (fun (r3 : Fin 2) => arg1_1 i0 r3) i1
  let t11 : Fin 8 → Fin 1 → ℤ := fun i0 i1 => sliceAxis 1 1 (fun (r4 : Fin 2) => arg1_1 i0 r4) i1
  let t12 : Fin 1 → Fin 8 → ℤ := fun i0 i1 => t7 i1
  let t13 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => t10 i0 (0 : Fin 1)
  let t14 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => t12 (0 : Fin 1) i1
  let t15 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t13 i0 i1) = (t14 i0 i1)))
  let t16 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => t11 i0 (0 : Fin 1)
  let t17 : Fin 8 → Fin 8 → ℤ := fun i0 i1 => t12 (0 : Fin 1) i1
  let t18 : Fin 8 → Fin 8 → Bool := fun i0 i1 => (decide ((t16 i0 i1) = (t17 i0 i1)))
  let t19 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => t8 i0 (0 : Fin 1)
  let t20 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (0 : ℝ)
  let t21 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (if t15 i0 i1 then t19 i0 i1 else t20 i0 i1)
  let t22 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => t9 i0 (0 : Fin 1)
  let t23 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (0 : ℝ)
  let t24 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (if t18 i0 i1 then t22 i0 i1 else t23 i0 i1)
  let t25 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (t21 i0 i1 + t24 i0 i1)
  (t6, t25)

noncomputable def tt_llama3_rope_bwd (arg0_1 : Fin 8 → Fin 4 → Fin 16 → ℝ) (arg1_1 : Fin 8 → Fin 2 → Fin 16 → ℝ) (arg2_1 : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ) (arg3_1 : Fin 8 → Fin 4 → Fin 16 → ℝ) (arg4_1 : Fin 8 → Fin 2 → Fin 16 → ℝ) : (Fin 8 → Fin 4 → Fin 16 → ℝ) × (Fin 8 → Fin 2 → Fin 16 → ℝ) :=
  let t0 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r0 : Fin 2) => arg2_1 i0 i1 i2 r0) i3
  let t1 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t2 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t3 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t4 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t5 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r1 : Fin 2) => arg2_1 i0 i1 i2 r1) i3
  let t6 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r2 : Fin 16) => arg3_1 i0 i1 r2) (i2.val * 2 + i3.val)
  let t7 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r3 : Fin 2) => t6 i0 i1 i2 r3) i3
  let t8 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t9 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t7 i0 i1 i2 i3 * t8 i0 i1 i2 i3)
  let t10 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => -(t7 i0 i1 i2 i3)
  let t11 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t5 i0 (0 : Fin 1) i2 i3
  let t12 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t10 i0 i1 i2 i3 * t11 i0 i1 i2 i3)
  let t13 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r4 : Fin 2) => t6 i0 i1 i2 r4) i3
  let t14 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t15 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t13 i0 i1 i2 i3 * t14 i0 i1 i2 i3)
  let t16 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t15 i0 i1 i2 i3 + t12 i0 i1 i2 i3)
  let t17 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t5 i0 (0 : Fin 1) i2 i3
  let t18 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t13 i0 i1 i2 i3 * t17 i0 i1 i2 i3)
  let t19 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t18 i0 i1 i2 i3 + t9 i0 i1 i2 i3)
  let t20 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r5 : Fin 2) => t3 i0 i1 i2 r5) i3
  let t21 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r6 : Fin 1) => t20 i0 i1 i2 r6) (fun (r7 : Fin 1) => t16 i0 i1 i2 r7)) i3
  let t22 : Fin 8 → Fin 4 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r8 : Fin 2) => t4 i0 i1 i2 r8) i3
  let t23 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r9 : Fin 1) => t19 i0 i1 i2 r9) (fun (r10 : Fin 1) => t22 i0 i1 i2 r10)) i3
  let t24 : Fin 8 → Fin 4 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (t21 i0 i1 i2 i3 + t23 i0 i1 i2 i3)
  let t25 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun (r11 : Fin 16) => arg4_1 i0 i1 r11) (i2.val * 2 + i3.val)
  let t26 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r12 : Fin 2) => t25 i0 i1 i2 r12) i3
  let t27 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t28 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t26 i0 i1 i2 i3 * t27 i0 i1 i2 i3)
  let t29 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => -(t26 i0 i1 i2 i3)
  let t30 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t5 i0 (0 : Fin 1) i2 i3
  let t31 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t29 i0 i1 i2 i3 * t30 i0 i1 i2 i3)
  let t32 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r13 : Fin 2) => t25 i0 i1 i2 r13) i3
  let t33 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t34 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t32 i0 i1 i2 i3 * t33 i0 i1 i2 i3)
  let t35 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t34 i0 i1 i2 i3 + t31 i0 i1 i2 i3)
  let t36 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => t5 i0 (0 : Fin 1) i2 i3
  let t37 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t32 i0 i1 i2 i3 * t36 i0 i1 i2 i3)
  let t38 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => (t37 i0 i1 i2 i3 + t28 i0 i1 i2 i3)
  let t39 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r14 : Fin 2) => t1 i0 i1 i2 r14) i3
  let t40 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r15 : Fin 1) => t39 i0 i1 i2 r15) (fun (r16 : Fin 1) => t35 i0 i1 i2 r16)) i3
  let t41 : Fin 8 → Fin 2 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun (r17 : Fin 2) => t2 i0 i1 i2 r17) i3
  let t42 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r18 : Fin 1) => t38 i0 i1 i2 r18) (fun (r19 : Fin 1) => t41 i0 i1 i2 r19)) i3
  let t43 : Fin 8 → Fin 2 → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => (t40 i0 i1 i2 i3 + t42 i0 i1 i2 i3)
  let t44 : Fin 8 → Fin 4 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r20 : Fin 8) => flatRead (fun (r21 : Fin 2) => t24 i0 i1 r20 r21) (i2.val % 2)) (i2.val / 2)
  let t45 : Fin 8 → Fin 2 → Fin 16 → ℝ := fun i0 i1 i2 => flatRead (fun (r22 : Fin 8) => flatRead (fun (r23 : Fin 2) => t43 i0 i1 r22 r23) (i2.val % 2)) (i2.val / 2)
  (t44, t45)

noncomputable def tt_rmsnorm_offset_bwd (arg0_1 : Fin 2 → Fin 4 → Fin 64 → ℝ) (arg1_1 : Fin 64 → ℝ) (arg2_1 : Fin 2 → Fin 4 → Fin 64 → ℝ) : (Fin 2 → Fin 4 → Fin 64 → ℝ) × (Fin 64 → ℝ) :=
  let t0 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (arg0_1 i0 i1 i2) ^ 2
  let t1 : Fin 64 → ℝ := fun i0 => (1 : ℝ)
  let t2 : Fin 64 → ℝ := fun i0 => (arg1_1 i0 + t1 i0)
  let t3 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => (∑ (r0 : Fin 64), t0 i0 i1 r0)
  let t4 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => (64 : ℝ)
  let t5 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => (t3 i0 i1 / t4 i0 i1)
  let t6 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t5 i0 i1
  let t7 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (1e-06 : ℝ)
  let t8 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t6 i0 i1 i2 + t7 i0 i1 i2)
  let t9 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => t2 i2
  let t10 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (arg2_1 i0 i1 i2 * t9 i0 i1 i2)
  let t11 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (t10 i0 i1 i2 * arg0_1 i0 i1 i2)
  let t12 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (2 : ℝ)
  let t13 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (arg0_1 i0 i1 i2 * t12 i0 i1 i2)
  let t14 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => rsqrt (t8 i0 i1 i2)
  let t15 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => t14 i0 i1 (0 : Fin 1)
  let t16 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (arg0_1 i0 i1 i2 * t15 i0 i1 i2)
  let t17 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (arg2_1 i0 i1 i2 * t16 i0 i1 i2)
  let t18 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => t14 i0 i1 (0 : Fin 1)
  let t19 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (t10 i0 i1 i2 * t18 i0 i1 i2)
  let t20 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (3 : ℝ)
  let t21 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (Real.rpow (t14 i0 i1 i2) (t20 i0 i1 i2))
  let t22 : Fin 2 → Fin 4 → ℝ := fun i0 i1 => (∑ (r1 : Fin 64), t11 i0 i1 r1)
  let t23 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => t22 i0 i1
  let t24 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (-0.5 : ℝ)
  let t25 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t23 i0 i1 i2 * t24 i0 i1 i2)
  let t26 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t25 i0 i1 i2 * t21 i0 i1 i2)
  let t27 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (64 : ℝ)
  let t28 : Fin 2 → Fin 4 → Fin 1 → ℝ := fun i0 i1 i2 => (t26 i0 i1 i2 / t27 i0 i1 i2)
  let t29 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => t28 i0 i1 (0 : Fin 1)
  let t30 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (t29 i0 i1 i2 * t13 i0 i1 i2)
  let t31 : Fin 2 → Fin 4 → Fin 64 → ℝ := fun i0 i1 i2 => (t19 i0 i1 i2 + t30 i0 i1 i2)
  let t32 : Fin 64 → ℝ := fun i0 => (∑ (r2 : Fin 2), ∑ (r3 : Fin 4), t17 r2 r3 i0)
  let t33 : Fin 1 → Fin 1 → Fin 64 → ℝ := fun i0 i1 i2 => t32 i2
  let t34 : Fin 64 → ℝ := fun i0 => flatRead (fun (r4 : Fin 1) => flatRead (fun (r5 : Fin 1) => t33 r4 r5 i0) (0 % 1)) 0
  (t31, t34)

noncomputable def tt_causal_conv_silu_bwd (arg0_1 : Fin 2 → Fin 4 → Fin 8 → ℝ) (arg1_1 : Fin 8 → Fin 1 → Fin 4 → ℝ) (arg2_1 : Fin 2 → Fin 4 → Fin 8 → ℝ) : (Fin 2 → Fin 4 → Fin 8 → ℝ) × (Fin 8 → Fin 1 → Fin 4 → ℝ) :=
  let t0 : Fin 2 → Fin 7 → Fin 8 → ℝ := fun i0 i1 i2 => padAxis (3 : ℤ) 0 ((0 : ℝ)) (fun (r0 : Fin 4) => arg0_1 i0 r0 i2) i1
  let t1 : Fin 8 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => arg1_1 i0 i1 i2
  let t2 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => t1 i0 (0 : Fin 1) i1
  let t3 : Fin 8 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => arg1_1 i0 i1 i2
  let t4 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => t3 i0 (0 : Fin 1) i1
  let t5 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r1 : Fin 4) => t2 i0 r1) i1
  let t6 : Fin 8 → ℝ := fun i0 => t5 i0 (0 : Fin 1)
  let t7 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 1 1 (fun (r2 : Fin 4) => t2 i0 r2) i1
  let t8 : Fin 8 → ℝ := fun i0 => t7 i0 (0 : Fin 1)
  let t9 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 2 1 (fun (r3 : Fin 4) => t2 i0 r3) i1
  let t10 : Fin 8 → ℝ := fun i0 => t9 i0 (0 : Fin 1)
  let t11 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 3 1 (fun (r4 : Fin 4) => t2 i0 r4) i1
  let t12 : Fin 8 → ℝ := fun i0 => t11 i0 (0 : Fin 1)
  let t13 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 0 1 (fun (r5 : Fin 4) => t4 i0 r5) i1
  let t14 : Fin 8 → ℝ := fun i0 => t13 i0 (0 : Fin 1)
  let t15 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 1 1 (fun (r6 : Fin 4) => t4 i0 r6) i1
  let t16 : Fin 8 → ℝ := fun i0 => t15 i0 (0 : Fin 1)
  let t17 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 2 1 (fun (r7 : Fin 4) => t4 i0 r7) i1
  let t18 : Fin 8 → ℝ := fun i0 => t17 i0 (0 : Fin 1)
  let t19 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => sliceAxis 3 1 (fun (r8 : Fin 4) => t4 i0 r8) i1
  let t20 : Fin 8 → ℝ := fun i0 => t19 i0 (0 : Fin 1)
  let t21 : Fin 2 → Fin 1 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r9 : Fin 4) => arg0_1 i0 r9 i2) i1
  let t22 : Fin 2 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r10 : Fin 4) => arg0_1 i0 r10 i2) i1
  let t23 : Fin 2 → Fin 3 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r11 : Fin 4) => arg0_1 i0 r11 i2) i1
  let t24 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 0 1 (fun (r12 : Fin 7) => t0 i0 r12 i2) i1
  let t25 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t6 i2
  let t26 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t24 i0 i1 i2 * t25 i0 i1 i2)
  let t27 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r13 : Fin 7) => t0 i0 r13 i2) i1
  let t28 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t8 i2
  let t29 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t27 i0 i1 i2 * t28 i0 i1 i2)
  let t30 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t26 i0 i1 i2 + t29 i0 i1 i2)
  let t31 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r14 : Fin 7) => t0 i0 r14 i2) i1
  let t32 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t10 i2
  let t33 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t31 i0 i1 i2 * t32 i0 i1 i2)
  let t34 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t30 i0 i1 i2 + t33 i0 i1 i2)
  let t35 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r15 : Fin 7) => t0 i0 r15 i2) i1
  let t36 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t12 i2
  let t37 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t35 i0 i1 i2 * t36 i0 i1 i2)
  let t38 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t34 i0 i1 i2 + t37 i0 i1 i2)
  let t39 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sigmoid (t38 i0 i1 i2)
  let t40 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (arg2_1 i0 i1 i2 * t39 i0 i1 i2)
  let t41 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (1 : ℝ)
  let t42 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t41 i0 i1 i2 - t39 i0 i1 i2)
  let t43 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t38 i0 i1 i2 * t42 i0 i1 i2)
  let t44 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (1 : ℝ)
  let t45 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t43 i0 i1 i2 + t44 i0 i1 i2)
  let t46 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t40 i0 i1 i2 * t45 i0 i1 i2)
  let t47 : Fin 2 → Fin 7 → Fin 8 → ℝ := fun i0 i1 i2 => padAxis (0 : ℤ) 0 ((0 : ℝ)) (fun (r16 : Fin 4) => t46 i0 r16 i2) i1
  let t48 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (arg0_1 i0 i1 i2 * t46 i0 i1 i2)
  let t49 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t20 i2
  let t50 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t46 i0 i1 i2 * t49 i0 i1 i2)
  let t51 : Fin 2 → Fin 1 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r17 : Fin 4) => t46 i0 r17 i2) i1
  let t52 : Fin 2 → Fin 1 → Fin 8 → ℝ := fun i0 i1 i2 => (t21 i0 i1 i2 * t51 i0 i1 i2)
  let t53 : Fin 2 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r18 : Fin 4) => t46 i0 r18 i2) i1
  let t54 : Fin 2 → Fin 2 → Fin 8 → ℝ := fun i0 i1 i2 => (t22 i0 i1 i2 * t53 i0 i1 i2)
  let t55 : Fin 2 → Fin 3 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r19 : Fin 4) => t46 i0 r19 i2) i1
  let t56 : Fin 2 → Fin 3 → Fin 8 → ℝ := fun i0 i1 i2 => (t23 i0 i1 i2 * t55 i0 i1 i2)
  let t57 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 3 1 (fun (r20 : Fin 7) => t47 i0 r20 i2) i1
  let t58 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t14 i2
  let t59 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t57 i0 i1 i2 * t58 i0 i1 i2)
  let t60 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 2 1 (fun (r21 : Fin 7) => t47 i0 r21 i2) i1
  let t61 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t16 i2
  let t62 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t60 i0 i1 i2 * t61 i0 i1 i2)
  let t63 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t59 i0 i1 i2 + t62 i0 i1 i2)
  let t64 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => sliceAxis 1 1 (fun (r22 : Fin 7) => t47 i0 r22 i2) i1
  let t65 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => t18 i2
  let t66 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t64 i0 i1 i2 * t65 i0 i1 i2)
  let t67 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t63 i0 i1 i2 + t66 i0 i1 i2)
  let t68 : Fin 2 → Fin 4 → Fin 8 → ℝ := fun i0 i1 i2 => (t67 i0 i1 i2 + t50 i0 i1 i2)
  let t69 : Fin 8 → ℝ := fun i0 => (∑ (r23 : Fin 2), ∑ (r24 : Fin 4), t48 r23 r24 i0)
  let t70 : Fin 8 → ℝ := fun i0 => (∑ (r25 : Fin 2), ∑ (r26 : Fin 1), t52 r25 r26 i0)
  let t71 : Fin 8 → ℝ := fun i0 => (∑ (r27 : Fin 2), ∑ (r28 : Fin 2), t54 r27 r28 i0)
  let t72 : Fin 8 → ℝ := fun i0 => (∑ (r29 : Fin 2), ∑ (r30 : Fin 3), t56 r29 r30 i0)
  let t73 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t69 i0
  let t74 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t70 i0
  let t75 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t71 i0
  let t76 : Fin 8 → Fin 1 → ℝ := fun i0 i1 => t72 i0
  let t77 : Fin 8 → Fin 4 → ℝ := fun i0 i1 => fitAxis (concatAxis (concatAxis (concatAxis (fun (r31 : Fin 1) => t74 i0 r31) (fun (r32 : Fin 1) => t75 i0 r32)) (fun (r33 : Fin 1) => t76 i0 r33)) (fun (r34 : Fin 1) => t73 i0 r34)) i1
  let t78 : Fin 8 → Fin 1 → Fin 4 → ℝ := fun i0 i1 i2 => t77 i0 i2
  (t68, t78)

end
end TorchTitanProofs.Backward
