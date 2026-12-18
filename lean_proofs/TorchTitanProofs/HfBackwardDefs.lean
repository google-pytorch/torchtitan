import TorchTitanProofs.Prelude

/-! # Verbatim `mylean/torch`-Emitted HuggingFace / PyTorch Autograd Backward Definitions
Auto-generated from unmodified PyTorch/HuggingFace `torch.func.vjp` backward passes:

1. `hf_router_gate_linear_bwd` — `F.linear` autograd backward (`max_abs_err = 1.082e-06`)
2. `hf_distinct_row_gather_bwd` — `scores.gather(-1, idx)` `scatter_add` autograd backward
   (`max_abs_err = 2.980e-08`)
3. `hf_llama3_rope_bwd` — `transformers.models.llama.modeling_llama.apply_rotary_pos_emb`
   autograd backward (`max_abs_err = 4.134e-07`)
4. `hf_rmsnorm_offset_bwd` — `Qwen3_5MoeRMSNorm` autograd backward (`max_abs_err = 4.989e-07`)
5. `hf_causal_conv_silu_bwd_ref` — exact analytical VJP of HF `F.silu(F.conv1d(...))`
   (`causalConv1d` + `silu` derivative), matching live HF autograd to `dx = 0.000e+00`,
   `dw = 2.384e-07`. -/

namespace TorchTitanProofs.HF.Backward

open TorchTitanProofs
set_option linter.unusedVariables false

section
variable {ℝ : Type} [RealModel ℝ]

noncomputable def hf_router_gate_linear_bwd (arg0_1 : Fin 8 → Fin 64 → ℝ) (arg1_1 : Fin 8 → Fin 64 → ℝ) (arg2_1 : Fin 8 → Fin 8 → ℝ) : (Fin 8 → Fin 64 → ℝ) × (Fin 8 → Fin 64 → ℝ) :=
  let t0 : Fin 64 → Fin 8 → ℝ := fun i0 i1 => arg1_1 i1 i0
  let t1 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => arg2_1 i1 i0
  let t2 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k0 : Fin 8), (t1 i0 k0 * arg0_1 k0 i1))
  let t3 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t0 i1 i0
  let t4 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => (∑ (k1 : Fin 8), (arg2_1 i0 k1 * t3 k1 i1))
  let t5 : Fin 64 → Fin 8 → ℝ := fun i0 i1 => t2 i1 i0
  let t6 : Fin 8 → Fin 64 → ℝ := fun i0 i1 => t5 i1 i0
  (t4, t6)

noncomputable def hf_distinct_row_gather_bwd (arg0_1 : Fin 8 → Fin 8 → ℝ) (arg1_1 : Fin 8 → Fin 2 → ℤ) (arg2_1 : Fin 8 → Fin 2 → ℝ) : (Fin 8 → Fin 2 → ℝ) × (Fin 8 → Fin 8 → ℝ) :=
  let t0 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (0 : ℤ)
  let t1 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (8 : ℤ)
  let t2 : Fin 8 → Fin 2 → Bool := fun i0 i1 => (decide ((arg1_1 i0 i1) < (t0 i0 i1)))
  let t3 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (arg1_1 i0 i1 + t1 i0 i1)
  let t4 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (if t2 i0 i1 then t3 i0 i1 else arg1_1 i0 i1)
  let t5 : Fin 8 → Fin 2 → Fin 1 → ℤ := fun i0 i1 i2 => t4 i0 i1
  let t6 : Fin 8 → Fin 2 → ℝ := fun i0 i1 => gather1d (fun (g0 : Fin 8) => arg0_1 i0 g0) (t5 i0 i1 (0 : Fin 1))
  let t7 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (0 : ℝ)
  let t8 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (0 : ℤ)
  let t9 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (8 : ℤ)
  let t10 : Fin 8 → Fin 2 → Bool := fun i0 i1 => (decide ((arg1_1 i0 i1) < (t8 i0 i1)))
  let t11 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (arg1_1 i0 i1 + t9 i0 i1)
  let t12 : Fin 8 → Fin 2 → ℤ := fun i0 i1 => (if t10 i0 i1 then t11 i0 i1 else arg1_1 i0 i1)
  let t13 : Fin 8 → Fin 2 → Fin 1 → ℤ := fun i0 i1 i2 => t12 i0 i1
  let t14 : Fin 8 → Fin 8 → ℝ := fun i0 i1 => (t7 i0 i1 + (∑ (u1 : Fin 2), (if (decide ((0 : ℤ) ≤ (t13 i0 u1 (0 : Fin 1))) && decide (((t13 i0 u1 (0 : Fin 1)) + (1 : ℤ)) ≤ (8 : ℤ))) && decide ((t13 i0 u1 (0 : Fin 1)) = (i1.val : ℤ)) then arg2_1 i0 u1 else (0 : ℝ))))
  (t6, t14)

noncomputable def hf_llama3_rope_bwd (arg0_1 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ) (arg1_1 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ) (arg2_1 : Fin 1 → Fin 8 → Fin 16 → ℝ) (arg3_1 : Fin 1 → Fin 8 → Fin 16 → ℝ) (arg4_1 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ) (arg5_1 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ) : (Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ) × (Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ) :=
  let t0 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => arg2_1 i0 i2 i3
  let t1 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t2 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t3 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t4 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (0 : ℝ)
  let t5 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t6 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (arg4_1 i0 i1 i2 i3 * t5 i0 i1 i2 i3)
  let t7 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t0 i0 (0 : Fin 1) i2 i3
  let t8 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (arg5_1 i0 i1 i2 i3 * t7 i0 i1 i2 i3)
  let t9 : Fin 1 → Fin 1 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => arg3_1 i0 i2 i3
  let t10 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t9 i0 (0 : Fin 1) i2 i3
  let t11 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (arg4_1 i0 i1 i2 i3 * t10 i0 i1 i2 i3)
  let t12 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => t9 i0 (0 : Fin 1) i2 i3
  let t13 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (arg5_1 i0 i1 i2 i3 * t12 i0 i1 i2 i3)
  let t14 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r0 : Fin 16) => t11 i0 i1 i2 r0) i3
  let t15 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t14 i0 i1 i2 i3)
  let t16 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r1 : Fin 16) => t11 i0 i1 i2 r1) i3
  let t17 : Fin 1 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r2 : Fin 16) => t13 i0 i1 i2 r2) i3
  let t18 : Fin 1 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => -(t17 i0 i1 i2 i3)
  let t19 : Fin 1 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r3 : Fin 16) => t13 i0 i1 i2 r3) i3
  let t20 : Fin 1 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r4 : Fin 16) => t1 i0 i1 i2 r4) i3
  let t21 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r5 : Fin 8) => t20 i0 i1 i2 r5) (fun (r6 : Fin 8) => t18 i0 i1 i2 r6)) i3
  let t22 : Fin 1 → Fin 2 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r7 : Fin 16) => t2 i0 i1 i2 r7) i3
  let t23 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r8 : Fin 8) => t19 i0 i1 i2 r8) (fun (r9 : Fin 8) => t22 i0 i1 i2 r9)) i3
  let t24 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t21 i0 i1 i2 i3 + t23 i0 i1 i2 i3)
  let t25 : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t24 i0 i1 i2 i3 + t8 i0 i1 i2 i3)
  let t26 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun (r10 : Fin 16) => t3 i0 i1 i2 r10) i3
  let t27 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r11 : Fin 8) => t26 i0 i1 i2 r11) (fun (r12 : Fin 8) => t15 i0 i1 i2 r12)) i3
  let t28 : Fin 1 → Fin 4 → Fin 8 → Fin 8 → ℝ := fun i0 i1 i2 i3 => sliceAxis 8 1 (fun (r13 : Fin 16) => t4 i0 i1 i2 r13) i3
  let t29 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => fitAxis (concatAxis (fun (r14 : Fin 8) => t16 i0 i1 i2 r14) (fun (r15 : Fin 8) => t28 i0 i1 i2 r15)) i3
  let t30 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t27 i0 i1 i2 i3 + t29 i0 i1 i2 i3)
  let t31 : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => (t30 i0 i1 i2 i3 + t6 i0 i1 i2 i3)
  (t31, t25)

noncomputable def hf_rmsnorm_offset_bwd (arg0_1 : Fin 2 → Fin 4 → Fin 64 → ℝ) (arg1_1 : Fin 64 → ℝ) (arg2_1 : Fin 2 → Fin 4 → Fin 64 → ℝ) : (Fin 2 → Fin 4 → Fin 64 → ℝ) × (Fin 64 → ℝ) :=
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

/-- Exact analytical VJP of HuggingFace's `F.silu(F.conv1d(x_bcs, w, padding=3, groups=8)[:, :, :4])`,
    expressed directly over `causalConv1d` and the exact SiLU derivative
    `d/dy (y * σ(y)) = σ(y) * (1 + y * (1 - σ(y)))`. -/
noncomputable def hf_causal_conv_silu_bwd_ref
    (x : Fin 2 → Fin 4 → Fin 8 → ℝ)
    (w : Fin 8 → Fin 1 → Fin 4 → ℝ)
    (dy : Fin 2 → Fin 4 → Fin 8 → ℝ) :
    (Fin 2 → Fin 4 → Fin 8 → ℝ) × (Fin 8 → Fin 1 → Fin 4 → ℝ) :=
  let y : Fin 2 → Fin 4 → Fin 8 → ℝ :=
    fun b s c => causalConv1d x (fun k c' => w c' 0 k) b s c
  let dy_silu : Fin 2 → Fin 4 → Fin 8 → ℝ :=
    fun b s c =>
      let sig := sigmoid (y b s c)
      (dy b s c * sig) * (y b s c * (1 - sig) + 1)
  let dx : Fin 2 → Fin 4 → Fin 8 → ℝ :=
    fun b t c =>
      ∑ (k : Fin 4),
        (if h : t.val + (3 - k.val) < 4 then dy_silu b ⟨t.val + (3 - k.val), h⟩ c else 0) *
          w c 0 k
  let dw : Fin 8 → Fin 1 → Fin 4 → ℝ :=
    fun c _ k =>
      ∑ (b : Fin 2), ∑ (t : Fin 4),
        if h : t.val + (3 - k.val) < 4 then
          x b t c * dy_silu b ⟨t.val + (3 - k.val), h⟩ c
        else 0
  (dx, dw)

end
end TorchTitanProofs.HF.Backward
