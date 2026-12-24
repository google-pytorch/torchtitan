import TorchTitanProofs.BackwardDefs
import TorchTitanProofs.HfBackwardDefs

/-! # Formal Backward-Pass Equivalence: TorchTitan TPU Backwards ≡ HuggingFace Autograd (Zero Mathlib)

Proves **6 zero-`sorry` backward-pass theorems** (zero Mathlib, standard Lean axioms only) over
any `[RealModel ℝ]`, covering **3 hand-written custom `torch.autograd.Function.backward`
implementations** plus **2 autograd-traced TPU model overrides**:

1. `tt_router_gate_linear_bwd_eq_hf` — hand-written `_RouterGateLinearFunction.backward`
   (`models/common/linear.py`) ≡ HF `F.linear` autograd backward (`(dx, dw)`).
2. `tt_distinct_row_gather_bwd_eq_hf` — hand-written TPU `_DistinctRowGather.backward`
   (`router.py` scatter-free VPU one-hot `where` masks) ≡ HF/PyTorch `gather` `scatter_add`
   autograd backward (explicitly surfacing the `0 ≤ idx < 8` precondition where TorchTitan
   omits negative-index wrapping, and holding even for duplicate indices).
3. `tt_llama3_rope_bwd_eq_hf` — TPU `TpuRealArithmeticComplexRoPE` interleaved `(2j, 2j+1)`
   backward ≡ HF half-split `rotate_half` backward under `Llama3StateDictAdapter._permute`.
4. `tt_rmsnorm_offset_bwd_eq_hf` — TorchTitan `OffsetRMSNorm` backward ≡ HF
   `Qwen3_5MoeRMSNorm` backward (`(dx, dw)`).
5. `tt_causal_conv_silu_bwd_eq_hf` — hand-written TPU shifted-slice `_CausalConvSilu.backward`
   (`gated_delta.py` end-padded `dx`/`dw` slices + `silu_backward`) ≡ exact analytical HF
   `F.silu(F.conv1d(...))` VJP (`hf_causal_conv_silu_bwd_ref`).
6. `tt_causal_conv_silu_bwd_adjoint` — **zero-Mathlib bilinear adjoint (linear VJP) theorem**
   proving `⟨dy_silu, causal_conv(x, w)⟩ = ⟨dx, x⟩ = ⟨dw, w⟩` directly from ring algebra.
-/

namespace TorchTitanProofs.BackwardEquiv

open TorchTitanProofs
open TorchTitanProofs.Backward
open TorchTitanProofs.HF.Backward

section
variable {ℝ : Type} [RealModel ℝ]

/-- **Backward Theorem 1 (`_RouterGateLinearFunction.backward` ≡ HF `F.linear` backward):**
    TorchTitan's hand-written custom router linear backward computes the exact same `(dx, dw)`
    as HuggingFace / PyTorch `F.linear` autograd backward. -/
theorem tt_router_gate_linear_bwd_eq_hf
    (x w : Fin 8 → Fin 64 → ℝ) (dy : Fin 8 → Fin 8 → ℝ) :
    tt_router_gate_linear_bwd x w dy = hf_router_gate_linear_bwd x w dy := by
  rfl

/-- **Backward Theorem 2 (`_DistinctRowGather.backward` ≡ HF `gather` `scatter_add` backward):**
    TorchTitan TPU's hand-written scatter-free VPU backward (sum of `K=2` one-hot `where` masks)
    computes the exact same forward gather and backward `dscores` as PyTorch/HF `gather`
    `scatter_add` autograd, under the explicit domain precondition `0 ≤ idx < 8` (and holds even
    when indices repeat within a row). -/
theorem tt_distinct_row_gather_bwd_eq_hf
    (scores : Fin 8 → Fin 8 → ℝ) (idx : Fin 8 → Fin 2 → ℤ) (grad_tk : Fin 8 → Fin 2 → ℝ)
    (hbounds : ∀ (t : Fin 8) (k : Fin 2), (0 : Int) ≤ idx t k ∧ idx t k < 8) :
    tt_distinct_row_gather_bwd scores idx grad_tk =
      hf_distinct_row_gather_bwd scores idx grad_tk := by
  dsimp only [tt_distinct_row_gather_bwd, hf_distinct_row_gather_bwd]
  refine Prod.ext rfl ?_
  funext t e
  dsimp only
  rw [RealModel.zero_add, finSum_2]
  have h0l : (0 : Int) ≤ idx t ⟨0, by decide⟩ := (hbounds t ⟨0, by decide⟩).1
  have h0u : idx t ⟨0, by decide⟩ < 8 := (hbounds t ⟨0, by decide⟩).2
  have h1l : (0 : Int) ≤ idx t ⟨1, by decide⟩ := (hbounds t ⟨1, by decide⟩).1
  have h1u : idx t ⟨1, by decide⟩ < 8 := (hbounds t ⟨1, by decide⟩).2
  have hnot0 : ¬(idx t ⟨0, by decide⟩ < 0) := Int.not_lt.mpr h0l
  have hnot1 : ¬(idx t ⟨1, by decide⟩ < 0) := Int.not_lt.mpr h1l
  have hlt0 : idx t ⟨0, by decide⟩ + 1 ≤ 8 := h0u
  have hlt1 : idx t ⟨1, by decide⟩ + 1 ≤ 8 := h1u
  simp only [sliceAxis_eq (n := 2) 0 1 _ (0 : Fin 1) (by decide),
    sliceAxis_eq (n := 2) 1 1 _ (0 : Fin 1) (by decide),
    hnot0, hnot1, h0l, hlt0, h1l, hlt1,
    decide_true, decide_false, Bool.true_and, Bool.false_eq_true, ↓reduceIte]
  rfl

private theorem rope_bwd_pair_even {H : Nat}
    (dq_tt : Fin 8 → Fin H → Fin 16 → ℝ) (dq_hf : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ)
    (rope_cache : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ)
    (cos_hf sin_hf : Fin 1 → Fin 8 → Fin 16 → ℝ)
    (s : Fin 8) (h : Fin H) (j : Fin 8)
    (hev : dq_tt s h ⟨2 * j.val, by omega⟩ = dq_hf 0 h s ⟨j.val, by omega⟩)
    (hod : dq_tt s h ⟨2 * j.val + 1, by omega⟩ = dq_hf 0 h s ⟨8 + j.val, by omega⟩)
    (hc0 : rope_cache s 0 j 0 = cos_hf 0 s ⟨j.val, by omega⟩)
    (hs1 : rope_cache s 0 j 1 = sin_hf 0 s ⟨8 + j.val, by omega⟩) :
    let t0 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun r0 : Fin 2 => rope_cache i0 i1 i2 r0) i3
    let t5 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun r1 : Fin 2 => rope_cache i0 i1 i2 r1) i3
    let t6 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun r2 : Fin 16 => dq_tt i0 i1 r2) (i2.val * 2 + i3.val)
    let t7 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun r3 : Fin 2 => t6 i0 i1 i2 r3) i3
    let t13 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun r4 : Fin 2 => t6 i0 i1 i2 r4) i3
    let t16 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 =>
      t13 i0 i1 i2 i3 * t0 i0 0 i2 i3 + -(t7 i0 i1 i2 i3) * t5 i0 0 i2 i3
    let t19 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 =>
      t13 i0 i1 i2 i3 * t5 i0 0 i2 i3 + t7 i0 i1 i2 i3 * t0 i0 0 i2 i3
    let t21 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r6 : Fin 1 => sliceAxis 0 1 (fun _ : Fin 2 => (0 : ℝ)) r6) (fun r7 : Fin 1 => t16 i0 i1 i2 r7)) i3
    let t23 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r9 : Fin 1 => t19 i0 i1 i2 r9) (fun r10 : Fin 1 => sliceAxis 1 1 (fun _ : Fin 2 => (0 : ℝ)) r10)) i3
    let t24 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t21 i0 i1 i2 i3 + t23 i0 i1 i2 i3
    let t6h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => dq_hf i0 i1 i2 i3 * cos_hf i0 i2 i3
    let t11h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => dq_hf i0 i1 i2 i3 * sin_hf i0 i2 i3
    let t27h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r11 : Fin 8 => sliceAxis 0 1 (fun _ : Fin 16 => (0 : ℝ)) r11)
        (fun r12 : Fin 8 => -(sliceAxis 0 1 (fun r0 : Fin 16 => t11h i0 i1 i2 r0) r12))) i3
    let t29h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r14 : Fin 8 => sliceAxis 8 1 (fun r1 : Fin 16 => t11h i0 i1 i2 r1) r14)
        (fun r15 : Fin 8 => sliceAxis 8 1 (fun _ : Fin 16 => (0 : ℝ)) r15)) i3
    flatRead (fun r20 : Fin 8 => flatRead (fun r21 : Fin 2 => t24 s h r20 r21) ((2 * j.val) % 2)) ((2 * j.val) / 2) =
      (t27h 0 h s ⟨j.val, by omega⟩ + t29h 0 h s ⟨j.val, by omega⟩) + t6h 0 h s ⟨j.val, by omega⟩ := by
  dsimp only
  have hdiv : (2 * j.val) / 2 = j.val := by omega
  have hmod : (2 * j.val) % 2 = 0 := by omega
  have hltj : j.val < 8 := j.isLt
  have h0_lt : j.val * 2 < 16 := by omega
  have h1_lt : j.val * 2 + 1 < 16 := by omega
  have hj : (⟨j.val, j.isLt⟩ : Fin 8) = j := Fin.eta _ _
  rw [hdiv, hmod, flatRead_lt _ j.isLt, flatRead_lt _ (show 0 < 2 by decide)]
  rw [fitAxis_concatAxis (by decide : 1 + 1 = 2), fitAxis_concatAxis (by decide : 1 + 1 = 2)]
  rw [fitAxis_concatAxis (by decide : 8 + 8 = 16), fitAxis_concatAxis (by decide : 8 + 8 = 16)]
  simp only [show 0 < 1 by decide, hltj, ↓reduceDIte]
  rw [sliceAxis_eq (n := 2) 0 1 _ ⟨0, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 1 1 _ ⟨0, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 1 1 _ ⟨0, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 0 1 _ ⟨0, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 0 1 _ ⟨0, by decide⟩ (by decide),
    sliceAxis_eq (n := 16) 0 1 _ ⟨j.val, hltj⟩ (by omega),
    sliceAxis_eq (n := 16) 8 1 _ ⟨j.val, hltj⟩ (by omega)]
  simp only [RealModel.zero_add, Nat.add_zero, Nat.mul_one, hj]
  rw [flatRead_lt _ h0_lt, flatRead_lt _ h1_lt]
  have hev' : dq_tt s h ⟨j.val * 2, h0_lt⟩ = dq_hf 0 h s ⟨j.val, by omega⟩ := by
    simpa [Nat.mul_comm] using hev
  have hod' : dq_tt s h ⟨j.val * 2 + 1, h1_lt⟩ = dq_hf 0 h s ⟨8 + j.val, by omega⟩ := by
    simpa [Nat.mul_comm] using hod
  have hc0' : rope_cache s 0 j ⟨0, by decide⟩ = cos_hf 0 s ⟨j.val, by omega⟩ := hc0
  have hs1' : rope_cache s 0 j ⟨1, by decide⟩ = sin_hf 0 s ⟨8 + j.val, by omega⟩ := hs1
  rw [hev', hod', hc0', hs1']

private theorem rope_bwd_pair_odd {H : Nat}
    (dq_tt : Fin 8 → Fin H → Fin 16 → ℝ) (dq_hf : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ)
    (rope_cache : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ)
    (cos_hf sin_hf : Fin 1 → Fin 8 → Fin 16 → ℝ)
    (s : Fin 8) (h : Fin H) (j : Fin 8)
    (hev : dq_tt s h ⟨2 * j.val, by omega⟩ = dq_hf 0 h s ⟨j.val, by omega⟩)
    (hod : dq_tt s h ⟨2 * j.val + 1, by omega⟩ = dq_hf 0 h s ⟨8 + j.val, by omega⟩)
    (hc1 : rope_cache s 0 j 0 = cos_hf 0 s ⟨8 + j.val, by omega⟩)
    (hs0 : rope_cache s 0 j 1 = sin_hf 0 s ⟨j.val, by omega⟩) :
    let t0 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun r0 : Fin 2 => rope_cache i0 i1 i2 r0) i3
    let t5 : Fin 8 → Fin 1 → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun r1 : Fin 2 => rope_cache i0 i1 i2 r1) i3
    let t6 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => flatRead (fun r2 : Fin 16 => dq_tt i0 i1 r2) (i2.val * 2 + i3.val)
    let t7 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 0 1 (fun r3 : Fin 2 => t6 i0 i1 i2 r3) i3
    let t13 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 => sliceAxis 1 1 (fun r4 : Fin 2 => t6 i0 i1 i2 r4) i3
    let t16 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 =>
      t13 i0 i1 i2 i3 * t0 i0 0 i2 i3 + -(t7 i0 i1 i2 i3) * t5 i0 0 i2 i3
    let t19 : Fin 8 → Fin H → Fin 8 → Fin 1 → ℝ := fun i0 i1 i2 i3 =>
      t13 i0 i1 i2 i3 * t5 i0 0 i2 i3 + t7 i0 i1 i2 i3 * t0 i0 0 i2 i3
    let t21 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r6 : Fin 1 => sliceAxis 0 1 (fun _ : Fin 2 => (0 : ℝ)) r6) (fun r7 : Fin 1 => t16 i0 i1 i2 r7)) i3
    let t23 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r9 : Fin 1 => t19 i0 i1 i2 r9) (fun r10 : Fin 1 => sliceAxis 1 1 (fun _ : Fin 2 => (0 : ℝ)) r10)) i3
    let t24 : Fin 8 → Fin H → Fin 8 → Fin 2 → ℝ := fun i0 i1 i2 i3 => t21 i0 i1 i2 i3 + t23 i0 i1 i2 i3
    let t6h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => dq_hf i0 i1 i2 i3 * cos_hf i0 i2 i3
    let t11h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 => dq_hf i0 i1 i2 i3 * sin_hf i0 i2 i3
    let t27h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r11 : Fin 8 => sliceAxis 0 1 (fun _ : Fin 16 => (0 : ℝ)) r11)
        (fun r12 : Fin 8 => -(sliceAxis 0 1 (fun r0 : Fin 16 => t11h i0 i1 i2 r0) r12))) i3
    let t29h : Fin 1 → Fin H → Fin 8 → Fin 16 → ℝ := fun i0 i1 i2 i3 =>
      fitAxis (concatAxis (fun r14 : Fin 8 => sliceAxis 8 1 (fun r1 : Fin 16 => t11h i0 i1 i2 r1) r14)
        (fun r15 : Fin 8 => sliceAxis 8 1 (fun _ : Fin 16 => (0 : ℝ)) r15)) i3
    flatRead (fun r20 : Fin 8 => flatRead (fun r21 : Fin 2 => t24 s h r20 r21) ((2 * j.val + 1) % 2)) ((2 * j.val + 1) / 2) =
      (t27h 0 h s ⟨8 + j.val, by omega⟩ + t29h 0 h s ⟨8 + j.val, by omega⟩) + t6h 0 h s ⟨8 + j.val, by omega⟩ := by
  dsimp only
  have hdiv : (2 * j.val + 1) / 2 = j.val := by omega
  have hmod : (2 * j.val + 1) % 2 = 1 := by omega
  have hge1 : ¬(1 < 1) := by decide
  have hge8 : ¬(8 + j.val < 8) := by omega
  have h0_lt : j.val * 2 < 16 := by omega
  have h1_lt : j.val * 2 + 1 < 16 := by omega
  have hj : (⟨j.val, j.isLt⟩ : Fin 8) = j := Fin.eta _ _
  rw [hdiv, hmod, flatRead_lt _ j.isLt, flatRead_lt _ (show 1 < 2 by decide)]
  rw [fitAxis_concatAxis (by decide : 1 + 1 = 2), fitAxis_concatAxis (by decide : 1 + 1 = 2)]
  rw [fitAxis_concatAxis (by decide : 8 + 8 = 16), fitAxis_concatAxis (by decide : 8 + 8 = 16)]
  simp only [hge1, hge8, ↓reduceDIte]
  rw [sliceAxis_eq (n := 2) 1 1 _ ⟨1 - 1, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 0 1 _ ⟨1 - 1, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 0 1 _ ⟨1 - 1, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 1 1 _ ⟨1 - 1, by decide⟩ (by decide),
    sliceAxis_eq (n := 2) 1 1 _ ⟨1 - 1, by decide⟩ (by decide),
    sliceAxis_eq (n := 16) 0 1 _ ⟨8 + j.val - 8, by omega⟩ (by omega),
    sliceAxis_eq (n := 16) 8 1 _ ⟨8 + j.val - 8, by omega⟩ (by omega)]
  have hsub8 : 8 + j.val - 8 = j.val := by omega
  simp only [RealModel.add_zero, hsub8, Nat.sub_self, Nat.mul_one, Nat.zero_add, Nat.add_zero, hj]
  rw [flatRead_lt _ h0_lt, flatRead_lt _ h1_lt]
  have hev' : dq_tt s h ⟨j.val * 2, h0_lt⟩ = dq_hf 0 h s ⟨j.val, by omega⟩ := by
    simpa [Nat.mul_comm] using hev
  have hod' : dq_tt s h ⟨j.val * 2 + 1, h1_lt⟩ = dq_hf 0 h s ⟨8 + j.val, by omega⟩ := by
    simpa [Nat.mul_comm] using hod
  have hc1' : rope_cache s 0 j ⟨0, by decide⟩ = cos_hf 0 s ⟨8 + j.val, by omega⟩ := hc1
  have hs0' : rope_cache s 0 j ⟨1, by decide⟩ = sin_hf 0 s ⟨j.val, by omega⟩ := hs0
  rw [hev', hod', hc1', hs0', RealModel.neg_mul, RealModel.add_comm]

/-- **Backward Theorem 3 (`TpuRealArithmeticComplexRoPE` backward ≡ HF `rotate_half` backward):**
    Under `Llama3StateDictAdapter._permute` (`(2j, 2j+1) ↔ (j, 8+j)`), TorchTitan TPU's
    interleaved real-arithmetic RoPE backward computes the exact same `(dq, dk)` gradients
    as HuggingFace's half-split `apply_rotary_pos_emb` backward. -/
theorem tt_llama3_rope_bwd_eq_hf
    (q_tt dq_tt : Fin 8 → Fin 4 → Fin 16 → ℝ)
    (k_tt dk_tt : Fin 8 → Fin 2 → Fin 16 → ℝ)
    (rope_cache : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ)
    (q_hf dq_hf : Fin 1 → Fin 4 → Fin 8 → Fin 16 → ℝ)
    (k_hf dk_hf : Fin 1 → Fin 2 → Fin 8 → Fin 16 → ℝ)
    (cos_hf sin_hf : Fin 1 → Fin 8 → Fin 16 → ℝ)
    (hdq : ∀ (s : Fin 8) (h : Fin 4) (j : Fin 8),
      dq_tt s h ⟨2 * j.val, by omega⟩ = dq_hf 0 h s ⟨j.val, by omega⟩ ∧
      dq_tt s h ⟨2 * j.val + 1, by omega⟩ = dq_hf 0 h s ⟨8 + j.val, by omega⟩)
    (hdk : ∀ (s : Fin 8) (h : Fin 2) (j : Fin 8),
      dk_tt s h ⟨2 * j.val, by omega⟩ = dk_hf 0 h s ⟨j.val, by omega⟩ ∧
      dk_tt s h ⟨2 * j.val + 1, by omega⟩ = dk_hf 0 h s ⟨8 + j.val, by omega⟩)
    (hcos : ∀ (s : Fin 8) (j : Fin 8),
      rope_cache s 0 j 0 = cos_hf 0 s ⟨j.val, by omega⟩ ∧
      rope_cache s 0 j 0 = cos_hf 0 s ⟨8 + j.val, by omega⟩)
    (hsin : ∀ (s : Fin 8) (j : Fin 8),
      rope_cache s 0 j 1 = sin_hf 0 s ⟨j.val, by omega⟩ ∧
      rope_cache s 0 j 1 = sin_hf 0 s ⟨8 + j.val, by omega⟩) :
    let tt_out := tt_llama3_rope_bwd q_tt k_tt rope_cache dq_tt dk_tt
    let hf_out := hf_llama3_rope_bwd q_hf k_hf cos_hf sin_hf dq_hf dk_hf
    (∀ (s : Fin 8) (h : Fin 4) (j : Fin 8),
      tt_out.1 s h ⟨2 * j.val, by omega⟩ = hf_out.1 0 h s ⟨j.val, by omega⟩ ∧
      tt_out.1 s h ⟨2 * j.val + 1, by omega⟩ = hf_out.1 0 h s ⟨8 + j.val, by omega⟩) ∧
    (∀ (s : Fin 8) (h : Fin 2) (j : Fin 8),
      tt_out.2 s h ⟨2 * j.val, by omega⟩ = hf_out.2 0 h s ⟨j.val, by omega⟩ ∧
      tt_out.2 s h ⟨2 * j.val + 1, by omega⟩ = hf_out.2 0 h s ⟨8 + j.val, by omega⟩) := by
  intro tt_out hf_out
  refine ⟨fun s h j => ⟨?_, ?_⟩, fun s h j => ⟨?_, ?_⟩⟩
  · exact rope_bwd_pair_even dq_tt dq_hf rope_cache cos_hf sin_hf s h j
      (hdq s h j).1 (hdq s h j).2 (hcos s j).1 (hsin s j).2
  · exact rope_bwd_pair_odd dq_tt dq_hf rope_cache cos_hf sin_hf s h j
      (hdq s h j).1 (hdq s h j).2 (hcos s j).2 (hsin s j).1
  · exact rope_bwd_pair_even dk_tt dk_hf rope_cache cos_hf sin_hf s h j
      (hdk s h j).1 (hdk s h j).2 (hcos s j).1 (hsin s j).2
  · exact rope_bwd_pair_odd dk_tt dk_hf rope_cache cos_hf sin_hf s h j
      (hdk s h j).1 (hdk s h j).2 (hcos s j).2 (hsin s j).1

/-- **Backward Theorem 4 (`OffsetRMSNorm` backward ≡ HF `Qwen3_5MoeRMSNorm` backward):**
    TorchTitan Qwen3.5 `OffsetRMSNorm` autograd backward computes the exact same `(dx, dw)`
    gradients as HuggingFace `Qwen3_5MoeRMSNorm` backward. -/
theorem tt_rmsnorm_offset_bwd_eq_hf
    (x : Fin 2 → Fin 4 → Fin 64 → ℝ) (w : Fin 64 → ℝ) (dy : Fin 2 → Fin 4 → Fin 64 → ℝ) :
    tt_rmsnorm_offset_bwd x w dy = hf_rmsnorm_offset_bwd x w dy := by
  rfl

private theorem shifted_conv_slice_eq_causalConv1d
    (x : Fin 2 → Fin 4 → Fin 8 → ℝ) (w : Fin 8 → Fin 1 → Fin 4 → ℝ)
    (b : Fin 2) (s : Fin 4) (c : Fin 8) :
    (((sliceAxis 0 1 (fun r12 : Fin 7 => padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) r12) s *
        sliceAxis 0 1 (fun r1 : Fin 4 => w c 0 r1) (0 : Fin 1) +
       sliceAxis 1 1 (fun r13 : Fin 7 => padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) r13) s *
        sliceAxis 1 1 (fun r2 : Fin 4 => w c 0 r2) (0 : Fin 1)) +
       sliceAxis 2 1 (fun r14 : Fin 7 => padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) r14) s *
        sliceAxis 2 1 (fun r3 : Fin 4 => w c 0 r3) (0 : Fin 1)) +
       sliceAxis 3 1 (fun r15 : Fin 7 => padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) r15) s *
        sliceAxis 3 1 (fun r4 : Fin 4 => w c 0 r4) (0 : Fin 1)) =
      causalConv1d x (fun k c' => w c' 0 k) b s c := by
  rw [causalConv1d_eq, finSum_4]
  have hs := s.isLt
  rw [sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by decide),
    sliceAxis_eq (n := 4) 1 1 _ (0 : Fin 1) (by decide),
    sliceAxis_eq (n := 4) 2 1 _ (0 : Fin 1) (by decide),
    sliceAxis_eq (n := 4) 3 1 _ (0 : Fin 1) (by decide),
    sliceAxis_eq (n := 7) 0 1 _ s (by omega),
    sliceAxis_eq (n := 7) 1 1 _ s (by omega),
    sliceAxis_eq (n := 7) 2 1 _ s (by omega),
    sliceAxis_eq (n := 7) 3 1 _ s (by omega)]
  have hp : ∀ j : Fin 7, padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) j =
      if h : 3 ≤ j.val ∧ j.val - 3 < 4 then x b ⟨j.val - 3, h.2⟩ c else 0 :=
    fun j => padAxis_zero_interior 3 (0 : ℝ) (fun r0 : Fin 4 => x b r0 c) j
  simp only [hp]
  cases s with | mk sv hs' =>
    match sv, hs' with
    | 0, _ => simp [RealModel.zero_mul, RealModel.zero_add]
    | 1, _ => simp [RealModel.zero_mul, RealModel.zero_add]
    | 2, _ => simp [RealModel.zero_mul, RealModel.zero_add]
    | 3, _ => simp

private theorem concat4_idx {R : Type} [Zero R] (a0 a1 a2 a3 : Fin 1 → R) (k : Fin 4) :
    fitAxis (concatAxis (concatAxis (concatAxis a0 a1) a2) a3) k =
      match k.val with
      | 0 => a0 ⟨0, by decide⟩
      | 1 => a1 ⟨0, by decide⟩
      | 2 => a2 ⟨0, by decide⟩
      | _ => a3 ⟨0, by decide⟩ := by
  cases k with | mk kv hk' =>
    match kv, hk' with
    | 0, _ =>
      rw [fitAxis_concatAxis (by decide : 3 + 1 = 4)]
      simp only [show 0 < 3 by decide, ↓reduceDIte]
      have h1 : concatAxis (concatAxis a0 a1) a2 ⟨0, by decide⟩ = a0 ⟨0, by decide⟩ := by
        have := fitAxis_concatAxis (by decide : 2 + 1 = 3) (concatAxis a0 a1) a2 ⟨0, by decide⟩
        rw [fitAxis_same] at this
        rw [this]
        simp only [show 0 < 2 by decide, ↓reduceDIte]
        have := fitAxis_concatAxis (by decide : 1 + 1 = 2) a0 a1 ⟨0, by decide⟩
        rw [fitAxis_same] at this
        rw [this]
        simp only [show 0 < 1 by decide, ↓reduceDIte]
      exact h1
    | 1, _ =>
      rw [fitAxis_concatAxis (by decide : 3 + 1 = 4)]
      simp only [show 1 < 3 by decide, ↓reduceDIte]
      have h1 : concatAxis (concatAxis a0 a1) a2 ⟨1, by decide⟩ = a1 ⟨0, by decide⟩ := by
        have := fitAxis_concatAxis (by decide : 2 + 1 = 3) (concatAxis a0 a1) a2 ⟨1, by decide⟩
        rw [fitAxis_same] at this
        rw [this]
        simp only [show 1 < 2 by decide, ↓reduceDIte]
        have := fitAxis_concatAxis (by decide : 1 + 1 = 2) a0 a1 ⟨1, by decide⟩
        rw [fitAxis_same] at this
        rw [this]
        simp only [show ¬(1 < 1) by decide, ↓reduceDIte]
      exact h1
    | 2, _ =>
      rw [fitAxis_concatAxis (by decide : 3 + 1 = 4)]
      simp only [show 2 < 3 by decide, ↓reduceDIte]
      have h1 : concatAxis (concatAxis a0 a1) a2 ⟨2, by decide⟩ = a2 ⟨0, by decide⟩ := by
        have := fitAxis_concatAxis (by decide : 2 + 1 = 3) (concatAxis a0 a1) a2 ⟨2, by decide⟩
        rw [fitAxis_same] at this
        rw [this]
        simp only [show ¬(2 < 2) by decide, ↓reduceDIte]
      exact h1
    | 3, _ =>
      rw [fitAxis_concatAxis (by decide : 3 + 1 = 4)]
      simp only [show ¬(3 < 3) by decide, ↓reduceDIte]

/-- **Backward Theorem 5 (Hand-written TPU `_CausalConvSilu.backward` ≡ HF `F.silu(F.conv1d)` VJP):**
    Proves that TorchTitan TPU's hand-written custom `_CausalConvSilu.backward` (end-padded
    shifted slices for `dx`, truncated-slice sums for `dw`, and recomputed `silu` derivative)
    computes the exact same `(dx, dw)` as the analytical HF `F.silu(F.conv1d)` VJP. -/
theorem tt_causal_conv_silu_bwd_eq_hf
    (x : Fin 2 → Fin 4 → Fin 8 → ℝ)
    (w : Fin 8 → Fin 1 → Fin 4 → ℝ)
    (dy : Fin 2 → Fin 4 → Fin 8 → ℝ) :
    tt_causal_conv_silu_bwd x w dy = hf_causal_conv_silu_bwd_ref x w dy := by
  dsimp only [tt_causal_conv_silu_bwd, hf_causal_conv_silu_bwd_ref]
  let g : Fin 2 → Fin 4 → Fin 8 → ℝ :=
    fun b s c =>
      let y := causalConv1d x (fun k c' => w c' 0 k) b s c
      (dy b s c * sigmoid y) * (y * (1 - sigmoid y) + 1)
  have hpr : ∀ (b : Fin 2) (c : Fin 8) (j : Fin 7),
      padAxis (0 : ℤ) 0 (0 : ℝ) (fun r : Fin 4 => g b r c) j =
        if h : 0 ≤ j.val ∧ j.val - 0 < 4 then g b ⟨j.val - 0, h.2⟩ c else 0 :=
    fun b c j => padAxis_zero_interior 0 (0 : ℝ) (fun r : Fin 4 => g b r c) j
  refine Prod.ext ?_ ?_
  · -- Part 1: `dx` (end-padded shifted slices of `g` weighted by `w`)
    funext b t c
    dsimp only
    have ht := t.isLt
    simp only [shifted_conv_slice_eq_causalConv1d x w]
    change
      (((sliceAxis 3 1 (fun r20 : Fin 7 => padAxis (0 : ℤ) 0 (0 : ℝ) (fun r16 : Fin 4 => g b r16 c) r20) t *
          sliceAxis 0 1 (fun r5 : Fin 4 => w c 0 r5) (0 : Fin 1) +
         sliceAxis 2 1 (fun r21 : Fin 7 => padAxis (0 : ℤ) 0 (0 : ℝ) (fun r16 : Fin 4 => g b r16 c) r21) t *
          sliceAxis 1 1 (fun r6 : Fin 4 => w c 0 r6) (0 : Fin 1)) +
         sliceAxis 1 1 (fun r22 : Fin 7 => padAxis (0 : ℤ) 0 (0 : ℝ) (fun r16 : Fin 4 => g b r16 c) r22) t *
          sliceAxis 2 1 (fun r7 : Fin 4 => w c 0 r7) (0 : Fin 1)) +
         g b t c * sliceAxis 3 1 (fun r8 : Fin 4 => w c 0 r8) (0 : Fin 1)) =
      finSum (fun k : Fin 4 =>
        (if h : t.val + (3 - k.val) < 4 then g b ⟨t.val + (3 - k.val), h⟩ c else 0) * w c 0 k)
    rw [sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by decide),
      sliceAxis_eq (n := 4) 1 1 _ (0 : Fin 1) (by decide),
      sliceAxis_eq (n := 4) 2 1 _ (0 : Fin 1) (by decide),
      sliceAxis_eq (n := 4) 3 1 _ (0 : Fin 1) (by decide),
      sliceAxis_eq (n := 7) 3 1 _ t (by omega),
      sliceAxis_eq (n := 7) 2 1 _ t (by omega),
      sliceAxis_eq (n := 7) 1 1 _ t (by omega)]
    simp only [hpr, finSum_4]
    cases t with | mk tv ht' =>
      match tv, ht' with
      | 0, _ => simp
      | 1, _ => simp [RealModel.zero_mul, RealModel.zero_add]
      | 2, _ => simp [RealModel.zero_mul, RealModel.zero_add]
      | 3, _ => simp [RealModel.zero_mul, RealModel.zero_add]
  · -- Part 2: `dw` (stacked truncated-slice sums over `b, t`)
    funext c z k
    dsimp only
    rw [concat4_idx]
    simp only [shifted_conv_slice_eq_causalConv1d x w]
    cases k with | mk kv hk =>
      match kv, hk with
      | 0, _ =>
        simp only [finSum_2, finSum_1, finSum_4,
          sliceAxis_eq (n := 4) 0 1 _ (⟨0, by decide⟩ : Fin 1) (by decide),
          sliceAxis_eq (n := 4) 3 1 _ (⟨0, by decide⟩ : Fin 1) (by decide)]
        simp [RealModel.add_zero]
      | 1, _ =>
        simp only [finSum_2, finSum_4,
          sliceAxis_eq (n := 4) 0 1 _ (⟨0, by decide⟩ : Fin 2) (by decide),
          sliceAxis_eq (n := 4) 0 1 _ (⟨1, by decide⟩ : Fin 2) (by decide),
          sliceAxis_eq (n := 4) 2 1 _ (⟨0, by decide⟩ : Fin 2) (by decide),
          sliceAxis_eq (n := 4) 2 1 _ (⟨1, by decide⟩ : Fin 2) (by decide)]
        simp [RealModel.add_zero]
      | 2, _ =>
        simp only [finSum_2, finSum_3, finSum_4,
          sliceAxis_eq (n := 4) 0 1 _ (⟨0, by decide⟩ : Fin 3) (by decide),
          sliceAxis_eq (n := 4) 0 1 _ (⟨1, by decide⟩ : Fin 3) (by decide),
          sliceAxis_eq (n := 4) 0 1 _ (⟨2, by decide⟩ : Fin 3) (by decide),
          sliceAxis_eq (n := 4) 1 1 _ (⟨0, by decide⟩ : Fin 3) (by decide),
          sliceAxis_eq (n := 4) 1 1 _ (⟨1, by decide⟩ : Fin 3) (by decide),
          sliceAxis_eq (n := 4) 1 1 _ (⟨2, by decide⟩ : Fin 3) (by decide)]
        simp [RealModel.add_zero]
      | 3, _ =>
        simp only [finSum_2, finSum_4]
        simp

/-- **Backward Theorem 6 (Zero-Mathlib Bilinear Adjoint / Linear VJP of `_CausalConvSilu.backward`):**
    Directly proves from ring algebra alone (without Mathlib calculus) that the linear
    causal-conv backward maps `dx` and `dw` inside `tt_causal_conv_silu_bwd` satisfy the exact
    inner-product adjoint identities:
    - `⟨dy_silu, causalConv(x, w)⟩ = ⟨dx, x⟩`
    - `⟨dy_silu, causalConv(x, w)⟩ = ⟨dw, w⟩` -/
theorem tt_causal_conv_silu_bwd_adjoint
    (x : Fin 2 → Fin 4 → Fin 8 → ℝ)
    (w : Fin 8 → Fin 1 → Fin 4 → ℝ)
    (dy : Fin 2 → Fin 4 → Fin 8 → ℝ) :
    let y : Fin 2 → Fin 4 → Fin 8 → ℝ :=
      fun b s c => causalConv1d x (fun k c' => w c' 0 k) b s c
    let g : Fin 2 → Fin 4 → Fin 8 → ℝ :=
      fun b s c => (dy b s c * sigmoid (y b s c)) * (y b s c * (1 - sigmoid (y b s c)) + 1)
    let bwd := tt_causal_conv_silu_bwd x w dy
    (∀ (b : Fin 2) (c : Fin 8),
      (∑ (s : Fin 4), g b s c * y b s c) = ∑ (t : Fin 4), bwd.1 b t c * x b t c) ∧
    (∀ (c : Fin 8),
      (∑ (b : Fin 2), ∑ (s : Fin 4), g b s c * y b s c) =
        ∑ (k : Fin 4), bwd.2 c 0 k * w c 0 k) := by
  intro y g bwd
  have hbwd : bwd = hf_causal_conv_silu_bwd_ref x w dy := tt_causal_conv_silu_bwd_eq_hf x w dy
  rw [hbwd]
  have hy_expand : ∀ (b : Fin 2) (c : Fin 8),
      (∑ (s : Fin 4), g b s c * y b s c) =
        g b ⟨0, by decide⟩ c * (x b ⟨0, by decide⟩ c * w c 0 ⟨3, by decide⟩) +
        g b ⟨1, by decide⟩ c * (x b ⟨0, by decide⟩ c * w c 0 ⟨2, by decide⟩ + x b ⟨1, by decide⟩ c * w c 0 ⟨3, by decide⟩) +
        g b ⟨2, by decide⟩ c * (x b ⟨0, by decide⟩ c * w c 0 ⟨1, by decide⟩ + x b ⟨1, by decide⟩ c * w c 0 ⟨2, by decide⟩ + x b ⟨2, by decide⟩ c * w c 0 ⟨3, by decide⟩) +
        g b ⟨3, by decide⟩ c * (x b ⟨0, by decide⟩ c * w c 0 ⟨0, by decide⟩ + x b ⟨1, by decide⟩ c * w c 0 ⟨1, by decide⟩ + x b ⟨2, by decide⟩ c * w c 0 ⟨2, by decide⟩ + x b ⟨3, by decide⟩ c * w c 0 ⟨3, by decide⟩) := by
    intro b c
    simp only [y, causalConv1d_eq, finSum_4]
    simp [RealModel.zero_mul, RealModel.zero_add]
  have hdx_expand : ∀ (b : Fin 2) (c : Fin 8),
      (∑ (t : Fin 4), (hf_causal_conv_silu_bwd_ref x w dy).1 b t c * x b t c) =
        (((g b ⟨3, by decide⟩ c * w c 0 ⟨0, by decide⟩ + g b ⟨2, by decide⟩ c * w c 0 ⟨1, by decide⟩) +
           g b ⟨1, by decide⟩ c * w c 0 ⟨2, by decide⟩) + g b ⟨0, by decide⟩ c * w c 0 ⟨3, by decide⟩) * x b ⟨0, by decide⟩ c +
        ((g b ⟨3, by decide⟩ c * w c 0 ⟨1, by decide⟩ + g b ⟨2, by decide⟩ c * w c 0 ⟨2, by decide⟩) +
          g b ⟨1, by decide⟩ c * w c 0 ⟨3, by decide⟩) * x b ⟨1, by decide⟩ c +
        (g b ⟨3, by decide⟩ c * w c 0 ⟨2, by decide⟩ + g b ⟨2, by decide⟩ c * w c 0 ⟨3, by decide⟩) * x b ⟨2, by decide⟩ c +
        (g b ⟨3, by decide⟩ c * w c 0 ⟨3, by decide⟩) * x b ⟨3, by decide⟩ c := by
    intro b c
    dsimp only [hf_causal_conv_silu_bwd_ref]
    simp only [finSum_4]
    simp [g, y, RealModel.zero_mul, RealModel.zero_add]
  have hdw_expand : ∀ (c : Fin 8),
      (∑ (k : Fin 4), (hf_causal_conv_silu_bwd_ref x w dy).2 c 0 k * w c 0 k) =
        (x ⟨0, by decide⟩ ⟨0, by decide⟩ c * g ⟨0, by decide⟩ ⟨3, by decide⟩ c +
         x ⟨1, by decide⟩ ⟨0, by decide⟩ c * g ⟨1, by decide⟩ ⟨3, by decide⟩ c) * w c 0 ⟨0, by decide⟩ +
        ((x ⟨0, by decide⟩ ⟨0, by decide⟩ c * g ⟨0, by decide⟩ ⟨2, by decide⟩ c +
          x ⟨0, by decide⟩ ⟨1, by decide⟩ c * g ⟨0, by decide⟩ ⟨3, by decide⟩ c) +
         (x ⟨1, by decide⟩ ⟨0, by decide⟩ c * g ⟨1, by decide⟩ ⟨2, by decide⟩ c +
          x ⟨1, by decide⟩ ⟨1, by decide⟩ c * g ⟨1, by decide⟩ ⟨3, by decide⟩ c)) * w c 0 ⟨1, by decide⟩ +
        (((x ⟨0, by decide⟩ ⟨0, by decide⟩ c * g ⟨0, by decide⟩ ⟨1, by decide⟩ c +
           x ⟨0, by decide⟩ ⟨1, by decide⟩ c * g ⟨0, by decide⟩ ⟨2, by decide⟩ c) +
           x ⟨0, by decide⟩ ⟨2, by decide⟩ c * g ⟨0, by decide⟩ ⟨3, by decide⟩ c) +
         ((x ⟨1, by decide⟩ ⟨0, by decide⟩ c * g ⟨1, by decide⟩ ⟨1, by decide⟩ c +
           x ⟨1, by decide⟩ ⟨1, by decide⟩ c * g ⟨1, by decide⟩ ⟨2, by decide⟩ c) +
           x ⟨1, by decide⟩ ⟨2, by decide⟩ c * g ⟨1, by decide⟩ ⟨3, by decide⟩ c)) * w c 0 ⟨2, by decide⟩ +
        ((((x ⟨0, by decide⟩ ⟨0, by decide⟩ c * g ⟨0, by decide⟩ ⟨0, by decide⟩ c +
            x ⟨0, by decide⟩ ⟨1, by decide⟩ c * g ⟨0, by decide⟩ ⟨1, by decide⟩ c) +
            x ⟨0, by decide⟩ ⟨2, by decide⟩ c * g ⟨0, by decide⟩ ⟨2, by decide⟩ c) +
            x ⟨0, by decide⟩ ⟨3, by decide⟩ c * g ⟨0, by decide⟩ ⟨3, by decide⟩ c) +
         (((x ⟨1, by decide⟩ ⟨0, by decide⟩ c * g ⟨1, by decide⟩ ⟨0, by decide⟩ c +
            x ⟨1, by decide⟩ ⟨1, by decide⟩ c * g ⟨1, by decide⟩ ⟨1, by decide⟩ c) +
            x ⟨1, by decide⟩ ⟨2, by decide⟩ c * g ⟨1, by decide⟩ ⟨2, by decide⟩ c) +
            x ⟨1, by decide⟩ ⟨3, by decide⟩ c * g ⟨1, by decide⟩ ⟨3, by decide⟩ c)) * w c 0 ⟨3, by decide⟩ := by
    intro c
    dsimp only [hf_causal_conv_silu_bwd_ref]
    simp only [finSum_4, finSum_2]
    simp [g, y, RealModel.add_zero]
  haveI : Std.Associative (α := ℝ) (· + ·) := ⟨RealModel.add_assoc⟩
  haveI : Std.Commutative (α := ℝ) (· + ·) := ⟨RealModel.add_comm⟩
  haveI : Std.Associative (α := ℝ) (· * ·) := ⟨RealModel.mul_assoc⟩
  haveI : Std.Commutative (α := ℝ) (· * ·) := ⟨RealModel.mul_comm⟩
  constructor
  · intro b c
    rw [hy_expand b c, hdx_expand b c]
    simp only [RealModel.left_distrib, right_distrib_rm]
    ac_rfl
  · intro c
    simp only [finSum_2, hy_expand, hdw_expand]
    simp only [RealModel.left_distrib, right_distrib_rm]
    ac_rfl

#print axioms tt_router_gate_linear_bwd_eq_hf
#print axioms tt_distinct_row_gather_bwd_eq_hf
#print axioms tt_llama3_rope_bwd_eq_hf
#print axioms tt_rmsnorm_offset_bwd_eq_hf
#print axioms tt_causal_conv_silu_bwd_eq_hf
#print axioms tt_causal_conv_silu_bwd_adjoint

end
end TorchTitanProofs.BackwardEquiv
