import TorchTitanProofs.Qwen35Defs
import TorchTitanProofs.HfQwen35Defs

/-! # Formal Equivalence: TorchTitan TPU Chunked WY GDN ≡ HF Recurrent GDN (Zero Mathlib)

Proves `tt_qwen35_gdn_chunked_eq_hf`: unmodified TorchTitan TPU `TpuGatedDeltaKernel`
(`chunked_gated_delta` with `cumsum`, causal `exp(g_i - g_j)` decay matrix,
`torch.linalg.solve_triangular` UT/WY transform, and batched matmuls) computes the
**exact same forward math** as unmodified HuggingFace `torch_recurrent_gated_delta_rule`
(sequential state recurrence `S_t = exp(g_t) S_{t-1} + k_t ⊗ β_t (v_t - exp(g_t) S_{t-1}^T k_t)`),
over any `[RealModel ℝ]` with `∀ x, x * 0.5 = x / 2` (zero Mathlib, zero `sorry`).
-/

namespace TorchTitanProofs.Qwen35GDNEquiv

open TorchTitanProofs
open TorchTitanProofs.Qwen35
open TorchTitanProofs.HF.Qwen35

section
variable {ℝ : Type} [RealModel ℝ]

private theorem mul_comm_3 (a b c : ℝ) : (a * b) * c = (a * c) * b := by
  rw [RealModel.mul_assoc, RealModel.mul_comm b c, ← RealModel.mul_assoc]

private theorem dot4_rank1 (k q : Fin 4 → ℝ) (u : ℝ) :
    finSum (fun r : Fin 4 => (k r * u) * q r) =
      finSum (fun r : Fin 4 => q r * k r) * u := by
  have h1 : finSum (fun r : Fin 4 => (k r * u) * q r) =
      finSum (fun r : Fin 4 => (q r * k r) * u) := by
    apply finSum_congr; intro r
    rw [mul_comm_3, RealModel.mul_comm (k r) (q r)]
  rw [h1, finSum_mul_right]

private theorem dot4_rank1_scale (k q : Fin 4 → ℝ) (u s : ℝ) :
    finSum (fun r : Fin 4 => ((k r * u) * s) * q r) =
      (finSum (fun r : Fin 4 => q r * k r) * s) * u := by
  have h1 : finSum (fun r : Fin 4 => ((k r * u) * s) * q r) =
      finSum (fun r : Fin 4 => (q r * k r) * (s * u)) := by
    apply finSum_congr; intro r
    calc ((k r * u) * s) * q r
        = (k r * (u * s)) * q r := by rw [RealModel.mul_assoc (k r) u s]
      _ = (k r * (s * u)) * q r := by rw [RealModel.mul_comm u s]
      _ = (k r * q r) * (s * u) := mul_comm_3 (k r) (s * u) (q r)
      _ = (q r * k r) * (s * u) := by rw [RealModel.mul_comm (k r) (q r)]
  rw [h1, finSum_mul_right, ← RealModel.mul_assoc]

private theorem dot4_beta_scale (k q : Fin 4 → ℝ) (u s β : ℝ) :
    finSum (fun r : Fin 4 => ((k r * u) * s) * q r) * β =
      (finSum (fun r : Fin 4 => (q r * β) * k r) * s) * u := by
  have hq : finSum (fun r : Fin 4 => (q r * β) * k r) =
      finSum (fun r : Fin 4 => q r * k r) * β := by
    have h : finSum (fun r : Fin 4 => (q r * β) * k r) =
        finSum (fun r : Fin 4 => (q r * k r) * β) :=
      finSum_congr fun r => mul_comm_3 (q r) β (k r)
    rw [h, finSum_mul_right]
  rw [dot4_rank1_scale, hq]
  calc ((finSum (fun r => q r * k r) * s) * u) * β
      = ((finSum (fun r => q r * k r) * s) * β) * u := mul_comm_3 _ u β
    _ = ((finSum (fun r => q r * k r) * β) * s) * u := by rw [mul_comm_3 _ s β]

/-- Algebraic heart: for any single `(b, h)` slice of length 4 and head dim 4,
    the chunked WY triangular-solve formula (`tt_qwen35_gdn_chunked`) equals
    the 4-step sequential state recurrence (`hf_qwen35_gdn_recurrent`). -/
private theorem chunked_eq_recurrent_4
    (Q K V : Fin 4 → Fin 4 → ℝ) (G B : Fin 4 → ℝ) :
    let gc : Fin 4 → ℝ := fun i => cumsum G i
    let dec : Fin 4 → Fin 4 → ℝ := fun i j =>
      if decide ((j.val : ℤ) - (i.val : ℤ) ≤ 0) then
        Real.exp (if decide ((j.val : ℤ) - (i.val : ℤ) ≤ 0) then gc i - gc j else 0)
      else 0
    let A : Fin 4 → Fin 4 → ℝ := fun i j =>
      if decide ((j.val : ℤ) - (i.val : ℤ) ≤ -1) then
        finSum (fun r : Fin 4 => (K i r * B i) * K j r) * dec i j
      else 0
    let rhs : Fin 4 → Fin 4 → ℝ := fun i d => V i d * B i
    let U : Fin 4 → Fin 4 → ℝ := fun i d => triangularSolve true true false true A rhs i d
    let qk : Fin 4 → Fin 4 → ℝ := fun i j =>
      finSum (fun r : Fin 4 => Q i r * K j r) * dec i j
    let outChunk : Fin 4 → Fin 4 → ℝ := fun t d =>
      finSum (fun j : Fin 4 => qk t j * U j d)
    let e0 := Real.exp (G ⟨0, by decide⟩)
    let e1 := Real.exp (G ⟨1, by decide⟩)
    let e2 := Real.exp (G ⟨2, by decide⟩)
    let e3 := Real.exp (G ⟨3, by decide⟩)
    let S0_pre : Fin 4 → Fin 4 → ℝ := fun _ _ => (0 : ℝ) * e0
    let delta0 : Fin 4 → ℝ := fun d => (V ⟨0, by decide⟩ d - finSum (fun r => S0_pre r d * K ⟨0, by decide⟩ r)) * B ⟨0, by decide⟩
    let S0 : Fin 4 → Fin 4 → ℝ := fun r d => S0_pre r d + K ⟨0, by decide⟩ r * delta0 d
    let y0 : Fin 4 → ℝ := fun d => finSum (fun r => S0 r d * Q ⟨0, by decide⟩ r)
    let S1_pre : Fin 4 → Fin 4 → ℝ := fun r d => S0 r d * e1
    let delta1 : Fin 4 → ℝ := fun d => (V ⟨1, by decide⟩ d - finSum (fun r => S1_pre r d * K ⟨1, by decide⟩ r)) * B ⟨1, by decide⟩
    let S1 : Fin 4 → Fin 4 → ℝ := fun r d => S1_pre r d + K ⟨1, by decide⟩ r * delta1 d
    let y1 : Fin 4 → ℝ := fun d => finSum (fun r => S1 r d * Q ⟨1, by decide⟩ r)
    let S2_pre : Fin 4 → Fin 4 → ℝ := fun r d => S1 r d * e2
    let delta2 : Fin 4 → ℝ := fun d => (V ⟨2, by decide⟩ d - finSum (fun r => S2_pre r d * K ⟨2, by decide⟩ r)) * B ⟨2, by decide⟩
    let S2 : Fin 4 → Fin 4 → ℝ := fun r d => S2_pre r d + K ⟨2, by decide⟩ r * delta2 d
    let y2 : Fin 4 → ℝ := fun d => finSum (fun r => S2 r d * Q ⟨2, by decide⟩ r)
    let S3_pre : Fin 4 → Fin 4 → ℝ := fun r d => S2 r d * e3
    let delta3 : Fin 4 → ℝ := fun d => (V ⟨3, by decide⟩ d - finSum (fun r => S3_pre r d * K ⟨3, by decide⟩ r)) * B ⟨3, by decide⟩
    let S3 : Fin 4 → Fin 4 → ℝ := fun r d => S3_pre r d + K ⟨3, by decide⟩ r * delta3 d
    let y3 : Fin 4 → ℝ := fun d => finSum (fun r => S3 r d * Q ⟨3, by decide⟩ r)
    (∀ d, outChunk ⟨0, by decide⟩ d = y0 d) ∧
    (∀ d, outChunk ⟨1, by decide⟩ d = y1 d) ∧
    (∀ d, outChunk ⟨2, by decide⟩ d = y2 d) ∧
    (∀ d, outChunk ⟨3, by decide⟩ d = y3 d) := by
  intro gc dec A rhs U qk outChunk e0 e1 e2 e3 S0_pre delta0 S0 y0 S1_pre delta1 S1 y1 S2_pre delta2 S2 y2 S3_pre delta3 S3 y3
  let f0 : Fin 4 := ⟨0, by decide⟩
  let f1 : Fin 4 := ⟨1, by decide⟩
  let f2 : Fin 4 := ⟨2, by decide⟩
  let f3 : Fin 4 := ⟨3, by decide⟩
  -- 1. Evaluate causal decay entries `dec i j`
  have hdec_diag : ∀ (i : Fin 4), dec i i = 1 := by
    intro i; dsimp only [dec]; simp [sub_self_rm, Real.exp_zero]
  have hdec01 : dec f0 f1 = 0 := by
    have h : decide ((f1.val : ℤ) - (f0.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec02 : dec f0 f2 = 0 := by
    have h : decide ((f2.val : ℤ) - (f0.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec03 : dec f0 f3 = 0 := by
    have h : decide ((f3.val : ℤ) - (f0.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec12 : dec f1 f2 = 0 := by
    have h : decide ((f2.val : ℤ) - (f1.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec13 : dec f1 f3 = 0 := by
    have h : decide ((f3.val : ℤ) - (f1.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec23 : dec f2 f3 = 0 := by
    have h : decide ((f3.val : ℤ) - (f2.val : ℤ) ≤ 0) = false := rfl
    simp only [dec, h, Bool.false_eq_true, ↓reduceIte]
  have hdec10 : dec f1 f0 = e1 := by
    dsimp only [dec, gc, e1, f1, f0]
    have hle : decide (((0 : Nat) : ℤ) - ((1 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_1, cumsum_4_0, add_sub_cancel_left_rm]
  have hdec21 : dec f2 f1 = e2 := by
    dsimp only [dec, gc, e2, f2, f1]
    have hle : decide (((1 : Nat) : ℤ) - ((2 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_2, cumsum_4_1, add_sub_cancel_left_rm]
  have hdec32 : dec f3 f2 = e3 := by
    dsimp only [dec, gc, e3, f3, f2]
    have hle : decide (((2 : Nat) : ℤ) - ((3 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_3, cumsum_4_2, add_sub_cancel_left_rm]
  have hdec20 : dec f2 f0 = e1 * e2 := by
    dsimp only [dec, gc, e1, e2, f2, f0]
    have hle : decide (((0 : Nat) : ℤ) - ((2 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_2, cumsum_4_0]
    rw [RealModel.add_assoc, add_sub_cancel_left_rm, Real.exp_add]
  have hdec31 : dec f3 f1 = e2 * e3 := by
    dsimp only [dec, gc, e2, e3, f3, f1]
    have hle : decide (((1 : Nat) : ℤ) - ((3 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_3, cumsum_4_1]
    rw [RealModel.add_assoc, add_sub_cancel_left_rm, Real.exp_add]
  have hdec30 : dec f3 f0 = (e1 * e2) * e3 := by
    dsimp only [dec, gc, e1, e2, e3, f3, f0]
    have hle : decide (((0 : Nat) : ℤ) - ((3 : Nat) : ℤ) ≤ 0) = true := by decide
    simp only [hle, ↓reduceIte, cumsum_4_3, cumsum_4_0]
    rw [RealModel.add_assoc (G ⟨0, by decide⟩) (G ⟨1, by decide⟩) (G ⟨2, by decide⟩),
        RealModel.add_assoc (G ⟨0, by decide⟩) (G ⟨1, by decide⟩ + G ⟨2, by decide⟩) (G ⟨3, by decide⟩),
        add_sub_cancel_left_rm, Real.exp_add, Real.exp_add]
  -- 2. Row 0
  have hS0_pre : ∀ r d, S0_pre r d = 0 := fun _ _ => RealModel.zero_mul _
  have hU0 : ∀ d, U f0 d = delta0 d := by
    intro d
    dsimp only [U, delta0, f0]
    rw [triangularSolve_unit_row0 (by decide) A rhs d]
    have hsum0 : finSum (fun r : Fin 4 => S0_pre r d * K ⟨0, by decide⟩ r) = 0 := by
      have : (fun r : Fin 4 => S0_pre r d * K ⟨0, by decide⟩ r) = (fun _ => 0) := by
        funext r; rw [hS0_pre r d, RealModel.zero_mul]
      rw [this, finSum_zero]
    rw [hsum0, sub_zero_rm]
  have hS0 : ∀ r d, S0 r d = K f0 r * U f0 d := by
    intro r d
    dsimp only [S0, f0]
    rw [hS0_pre r d, RealModel.zero_add, hU0 d]
  have hy0 : ∀ d, outChunk f0 d = y0 d := by
    intro d
    dsimp only [outChunk, y0, qk]
    rw [finSum_4]
    change (((finSum (fun r => Q f0 r * K f0 r) * dec f0 f0) * U f0 d +
             (finSum (fun r => Q f0 r * K f1 r) * dec f0 f1) * U f1 d) +
            (finSum (fun r => Q f0 r * K f2 r) * dec f0 f2) * U f2 d) +
           (finSum (fun r => Q f0 r * K f3 r) * dec f0 f3) * U f3 d =
           finSum (fun r => S0 r d * Q f0 r)
    rw [hdec_diag f0, hdec01, hdec02, hdec03]
    simp only [RealModel.mul_one, mul_zero_rm, RealModel.zero_mul, RealModel.add_zero]
    have h : finSum (fun r : Fin 4 => S0 r d * Q f0 r) =
        finSum (fun r : Fin 4 => (K f0 r * U f0 d) * Q f0 r) :=
      finSum_congr fun r => by rw [hS0 r d]
    rw [h, dot4_rank1]
  -- 3. Row 1
  have hU1 : ∀ d, U f1 d = delta1 d := by
    intro d
    dsimp only [U, delta1, f1]
    rw [triangularSolve_unit_row1 (by decide) A rhs d]
    rw [sub_mul_rm]
    congr 1
    change A f1 f0 * U f0 d = finSum (fun r => S1_pre r d * K f1 r) * B f1
    dsimp only [A]
    have hlt10 : decide ((f0.val : ℤ) - (f1.val : ℤ) ≤ -1) = true := rfl
    simp only [hlt10, ↓reduceIte, hdec10]
    have h : finSum (fun r : Fin 4 => S1_pre r d * K f1 r) =
        finSum (fun r : Fin 4 => ((K f0 r * U f0 d) * e1) * K f1 r) :=
      finSum_congr fun r => by dsimp only [S1_pre]; rw [hS0 r d]
    rw [h, dot4_beta_scale]
  have hS1 : ∀ r d, S1 r d = (K f0 r * U f0 d) * e1 + K f1 r * U f1 d := by
    intro r d
    dsimp only [S1, S1_pre]
    rw [hS0 r d, hU1 d]
  have hy1 : ∀ d, outChunk f1 d = y1 d := by
    intro d
    dsimp only [outChunk, y1, qk]
    rw [finSum_4]
    change (((finSum (fun r => Q f1 r * K f0 r) * dec f1 f0) * U f0 d +
             (finSum (fun r => Q f1 r * K f1 r) * dec f1 f1) * U f1 d) +
            (finSum (fun r => Q f1 r * K f2 r) * dec f1 f2) * U f2 d) +
           (finSum (fun r => Q f1 r * K f3 r) * dec f1 f3) * U f3 d =
           finSum (fun r => S1 r d * Q f1 r)
    rw [hdec10, hdec_diag f1, hdec12, hdec13]
    simp only [RealModel.mul_one, mul_zero_rm, RealModel.zero_mul, RealModel.add_zero]
    have h : finSum (fun r : Fin 4 => S1 r d * Q f1 r) =
        finSum (fun r : Fin 4 => ((K f0 r * U f0 d) * e1) * Q f1 r + (K f1 r * U f1 d) * Q f1 r) :=
      finSum_congr fun r => by rw [hS1 r d, right_distrib_rm]
    rw [h, finSum_add, dot4_rank1_scale, dot4_rank1]
  -- 4. Row 2
  have hU2 : ∀ d, U f2 d = delta2 d := by
    intro d
    dsimp only [U, delta2, f2]
    rw [triangularSolve_unit_row2 (by decide) A rhs d]
    rw [sub_mul_rm]
    congr 1
    change (A f2 f0 * U f0 d + A f2 f1 * U f1 d) = finSum (fun r => S2_pre r d * K f2 r) * B f2
    dsimp only [A]
    have hlt20 : decide ((f0.val : ℤ) - (f2.val : ℤ) ≤ -1) = true := rfl
    have hlt21 : decide ((f1.val : ℤ) - (f2.val : ℤ) ≤ -1) = true := rfl
    simp only [hlt20, hlt21, ↓reduceIte, hdec20, hdec21]
    have h : finSum (fun r : Fin 4 => S2_pre r d * K f2 r) =
        finSum (fun r : Fin 4 =>
          ((K f0 r * U f0 d) * (e1 * e2)) * K f2 r + ((K f1 r * U f1 d) * e2) * K f2 r) :=
      finSum_congr fun r => by
        dsimp only [S2_pre]
        rw [hS1 r d, right_distrib_rm, right_distrib_rm, RealModel.mul_assoc (K f0 r * U f0 d) e1 e2]
    rw [h, finSum_add, right_distrib_rm, dot4_beta_scale, dot4_beta_scale]
  have hS2 : ∀ r d, S2 r d =
      ((K f0 r * U f0 d) * (e1 * e2) + (K f1 r * U f1 d) * e2) + K f2 r * U f2 d := by
    intro r d
    dsimp only [S2, S2_pre]
    rw [hS1 r d, right_distrib_rm, RealModel.mul_assoc (K f0 r * U f0 d) e1 e2, hU2 d]
  have hy2 : ∀ d, outChunk f2 d = y2 d := by
    intro d
    dsimp only [outChunk, y2, qk]
    rw [finSum_4]
    change (((finSum (fun r => Q f2 r * K f0 r) * dec f2 f0) * U f0 d +
             (finSum (fun r => Q f2 r * K f1 r) * dec f2 f1) * U f1 d) +
            (finSum (fun r => Q f2 r * K f2 r) * dec f2 f2) * U f2 d) +
           (finSum (fun r => Q f2 r * K f3 r) * dec f2 f3) * U f3 d =
           finSum (fun r => S2 r d * Q f2 r)
    rw [hdec20, hdec21, hdec_diag f2, hdec23]
    simp only [RealModel.mul_one, mul_zero_rm, RealModel.zero_mul, RealModel.add_zero]
    have h : finSum (fun r : Fin 4 => S2 r d * Q f2 r) =
        finSum (fun r : Fin 4 =>
          (((K f0 r * U f0 d) * (e1 * e2)) * Q f2 r + ((K f1 r * U f1 d) * e2) * Q f2 r) +
            (K f2 r * U f2 d) * Q f2 r) :=
      finSum_congr fun r => by rw [hS2 r d, right_distrib_rm, right_distrib_rm]
    rw [h, finSum_add, finSum_add, dot4_rank1_scale, dot4_rank1_scale, dot4_rank1]
  -- 5. Row 3
  have hU3 : ∀ d, U f3 d = delta3 d := by
    intro d
    dsimp only [U, delta3, f3]
    rw [triangularSolve_unit_row3 (by decide) A rhs d]
    rw [sub_mul_rm]
    congr 1
    change ((A f3 f0 * U f0 d + A f3 f1 * U f1 d) + A f3 f2 * U f2 d) =
           finSum (fun r => S3_pre r d * K f3 r) * B f3
    dsimp only [A]
    have hlt30 : decide ((f0.val : ℤ) - (f3.val : ℤ) ≤ -1) = true := rfl
    have hlt31 : decide ((f1.val : ℤ) - (f3.val : ℤ) ≤ -1) = true := rfl
    have hlt32 : decide ((f2.val : ℤ) - (f3.val : ℤ) ≤ -1) = true := rfl
    simp only [hlt30, hlt31, hlt32, ↓reduceIte, hdec30, hdec31, hdec32]
    have h : finSum (fun r : Fin 4 => S3_pre r d * K f3 r) =
        finSum (fun r : Fin 4 =>
          (((K f0 r * U f0 d) * ((e1 * e2) * e3)) * K f3 r +
           ((K f1 r * U f1 d) * (e2 * e3)) * K f3 r) +
          ((K f2 r * U f2 d) * e3) * K f3 r) :=
      finSum_congr fun r => by
        dsimp only [S3_pre]
        rw [hS2 r d, right_distrib_rm, right_distrib_rm, right_distrib_rm, right_distrib_rm,
            RealModel.mul_assoc (K f0 r * U f0 d) (e1 * e2) e3,
            RealModel.mul_assoc (K f1 r * U f1 d) e2 e3]
    rw [h, finSum_add, finSum_add, right_distrib_rm, right_distrib_rm,
        dot4_beta_scale, dot4_beta_scale, dot4_beta_scale]
  have hS3 : ∀ r d, S3 r d =
      (((K f0 r * U f0 d) * ((e1 * e2) * e3) + (K f1 r * U f1 d) * (e2 * e3)) +
       (K f2 r * U f2 d) * e3) + K f3 r * U f3 d := by
    intro r d
    dsimp only [S3, S3_pre]
    rw [hS2 r d, right_distrib_rm, right_distrib_rm,
        RealModel.mul_assoc (K f0 r * U f0 d) (e1 * e2) e3,
        RealModel.mul_assoc (K f1 r * U f1 d) e2 e3, hU3 d]
  have hy3 : ∀ d, outChunk f3 d = y3 d := by
    intro d
    dsimp only [outChunk, y3, qk]
    rw [finSum_4]
    change (((finSum (fun r => Q f3 r * K f0 r) * dec f3 f0) * U f0 d +
             (finSum (fun r => Q f3 r * K f1 r) * dec f3 f1) * U f1 d) +
            (finSum (fun r => Q f3 r * K f2 r) * dec f3 f2) * U f2 d) +
           (finSum (fun r => Q f3 r * K f3 r) * dec f3 f3) * U f3 d =
           finSum (fun r => S3 r d * Q f3 r)
    rw [hdec30, hdec31, hdec32, hdec_diag f3]
    simp only [RealModel.mul_one]
    have h : finSum (fun r : Fin 4 => S3 r d * Q f3 r) =
        finSum (fun r : Fin 4 =>
          ((((K f0 r * U f0 d) * ((e1 * e2) * e3)) * Q f3 r +
            ((K f1 r * U f1 d) * (e2 * e3)) * Q f3 r) +
           ((K f2 r * U f2 d) * e3) * Q f3 r) +
          (K f3 r * U f3 d) * Q f3 r) :=
      finSum_congr fun r => by
        rw [hS3 r d, right_distrib_rm, right_distrib_rm, right_distrib_rm]
    rw [h, finSum_add, finSum_add, finSum_add,
        dot4_rank1_scale, dot4_rank1_scale, dot4_rank1_scale, dot4_rank1]
  exact ⟨hy0, hy1, hy2, hy3⟩

/-- Helper: column `4 + d` of `triangularSolve` on `[4, 8]` depends only on column `4 + d`. -/
private theorem triSolve_col_4_8 (M_L : Fin 4 → Fin 4 → ℝ) (B8 : Fin 4 → Fin 8 → ℝ)
    (B4 : Fin 4 → Fin 4 → ℝ) (d : Fin 4) (h4d : 4 + d.val < 8)
    (hB : ∀ i, B8 i ⟨4 + d.val, h4d⟩ = B4 i d) (i : Fin 4) :
    triangularSolve true true false true M_L B8 i ⟨4 + d.val, h4d⟩ =
      triangularSolve true true false true M_L B4 i d := by
  match i with
  | ⟨0, _⟩ =>
    rw [triangularSolve_unit_row0 (by decide), triangularSolve_unit_row0 (by decide), hB]
  | ⟨1, _⟩ =>
    rw [triangularSolve_unit_row1 (by decide), triangularSolve_unit_row1 (by decide),
        triangularSolve_unit_row0 (by decide), triangularSolve_unit_row0 (by decide), hB, hB]
  | ⟨2, _⟩ =>
    rw [triangularSolve_unit_row2 (by decide), triangularSolve_unit_row2 (by decide),
        triangularSolve_unit_row1 (by decide), triangularSolve_unit_row1 (by decide),
        triangularSolve_unit_row0 (by decide), triangularSolve_unit_row0 (by decide), hB, hB, hB]
  | ⟨3, _⟩ =>
    rw [triangularSolve_unit_row3 (by decide), triangularSolve_unit_row3 (by decide),
        triangularSolve_unit_row2 (by decide), triangularSolve_unit_row2 (by decide),
        triangularSolve_unit_row1 (by decide), triangularSolve_unit_row1 (by decide),
        triangularSolve_unit_row0 (by decide), triangularSolve_unit_row0 (by decide), hB, hB, hB, hB]

/-- **Main Theorem:** Unmodified TorchTitan TPU `TpuGatedDeltaKernel` (`chunked_gated_delta`
    with `cumsum`, causal `exp`, `torch.linalg.solve_triangular` WY transform, and batched matmuls)
    equals unmodified HuggingFace `torch_recurrent_gated_delta_rule` (sequential state recurrence)
    across all batch/sequence/head/dim indices, over any `[RealModel ℝ]` with `x * 0.5 = x / 2`. -/
theorem tt_qwen35_gdn_chunked_eq_hf
    (q k : Fin 2 → Fin 4 → Fin 2 → Fin 4 → ℝ)
    (v : Fin 2 → Fin 4 → Fin 4 → Fin 4 → ℝ)
    (g beta : Fin 2 → Fin 4 → Fin 4 → ℝ)
    (h_half : ∀ x : ℝ, x * (0.5 : ℝ) = x / (2 : ℝ))
    (b : Fin 2) (s : Fin 4) (h : Fin 4) (d : Fin 4) :
    tt_qwen35_gdn_chunked q k v g beta b s h d =
      hf_qwen35_gdn_recurrent q k v g beta b s h d := by
  have hbh : b.val * 4 + h.val < 8 := by omega
  have hbh_div : (b.val * 4 + h.val) / 4 = b.val := by omega
  have hbh_mod : (b.val * 4 + h.val) % 4 = h.val := by omega
  -- Shared L2-normalized Q and K (for fixed b, h)
  let qRep : Fin 4 → Fin 4 → ℝ := fun t' r =>
    flatRead (fun r0 : Fin 2 => flatRead (fun _ : Fin 2 => q b t' r0 r) (h.val % 2)) (h.val / 2)
  let kRep : Fin 4 → Fin 4 → ℝ := fun t' r =>
    flatRead (fun r0 : Fin 2 => flatRead (fun _ : Fin 2 => k b t' r0 r) (h.val % 2)) (h.val / 2)
  let Q : Fin 4 → Fin 4 → ℝ := fun t' r =>
    (qRep t' r * rsqrt (finSum (fun r4 : Fin 4 => qRep t' r4 * qRep t' r4) + (1e-06 : ℝ))) * (0.5 : ℝ)
  let K : Fin 4 → Fin 4 → ℝ := fun t' r =>
    kRep t' r * rsqrt (finSum (fun r5 : Fin 4 => kRep t' r5 * kRep t' r5) + (1e-06 : ℝ))
  let V : Fin 4 → Fin 4 → ℝ := fun t' r => v b t' h r
  let G : Fin 4 → ℝ := fun t' => g b t' h
  let B : Fin 4 → ℝ := fun t' => beta b t' h
  -- 1. Reduce LHS (`tt_qwen35_gdn_chunked`) directly to `outChunk s d`
  have hLHS : tt_qwen35_gdn_chunked q k v g beta b s h d =
      finSum (fun j : Fin 4 =>
        (finSum (fun r : Fin 4 => Q s r * K j r) *
          (if decide ((j.val : ℤ) - (s.val : ℤ) ≤ 0) then
            Real.exp (if decide ((j.val : ℤ) - (s.val : ℤ) ≤ 0) then cumsum G s - cumsum G j else 0)
           else 0)) *
        triangularSolve true true false true
          (fun i j =>
            if decide ((j.val : ℤ) - (i.val : ℤ) ≤ -1) then
              finSum (fun r : Fin 4 => (K i r * B i) * K j r) *
                (if decide ((j.val : ℤ) - (i.val : ℤ) ≤ 0) then
                  Real.exp (if decide ((j.val : ℤ) - (i.val : ℤ) ≤ 0) then cumsum G i - cumsum G j else 0)
                 else 0)
            else 0)
          (fun i r => V i r * B i) j d) := by
    unfold tt_qwen35_gdn_chunked
    dsimp only
    have h0_lt : 0 < 1 := by decide
    simp only [flatRead_lt _ h0_lt, flatRead_lt _ hbh, hbh_div, hbh_mod, flatRead_fin,
               sliceAxis_eq (n := 8) 4 1 _ s (by omega),
               mul_zero_rm, finSum_zero, RealModel.zero_add]
    apply finSum_congr; intro j
    congr 1
    · simp only [Nat.mul_one, Fin.val_zero, Nat.add_zero, Nat.mod_one,
                 flatRead_lt _ hbh, flatRead_lt _ h0_lt, hbh_div, hbh_mod, flatRead_fin]
      rfl
    · simp only [sliceAxis_eq (n := 8) 0 1 _ j (by omega), sub_zero_rm,
                 sliceAxis_eq (n := 8) 4 1 _ d (by omega), Nat.mul_one]
      have htri := triSolve_col_4_8
        (fun r30 c31 =>
          if decide ((c31.val : ℤ) - (r30.val : ℤ) ≤ -1) then
            finSum (fun r : Fin 4 => (K r30 r * B r30) * K c31 r) *
              (if decide ((c31.val : ℤ) - (r30.val : ℤ) ≤ 0) then
                Real.exp (if decide ((c31.val : ℤ) - (r30.val : ℤ) ≤ 0) then cumsum G r30 - cumsum G c31 else 0)
               else 0)
          else 0)
        (fun r32 c33 =>
          fitAxis (concatAxis
            (fun r10 : Fin 4 => (K r32 r10 * B r32) * Real.exp (cumsum G r32))
            (fun r11 : Fin 4 => V r32 r11 * B r32)) c33)
        (fun i r => V i r * B i) d (by omega)
        (fun i => by
          rw [fitAxis_concatAxis rfl]
          have hge4 : ¬ (4 + d.val < 4) := by omega
          rw [dite_eq_right_of_eq_false (eq_false hge4)]
          congr 1; congr 1; apply Fin.ext; dsimp only; omega)
        j
      rw [← htri]
      congr 1
      · funext r30 c31
        simp only [Fin.val_zero, Nat.add_zero, Nat.mod_one, Nat.zero_mul, Nat.zero_add,
                   flatRead_lt _ hbh, flatRead_lt _ h0_lt, hbh_div, hbh_mod, flatRead_fin]
        rfl
      · funext r32 c33
        simp only [Nat.zero_mul, Nat.zero_add, Fin.val_zero, Nat.add_zero, flatRead_fin]
        rfl
  rw [hLHS]
  -- 2. Apply `chunked_eq_recurrent_4` and match RHS (`hf_qwen35_gdn_recurrent`) per `s : Fin 4`
  rcases chunked_eq_recurrent_4 Q K V G B with ⟨hy0, hy1, hy2, hy3⟩
  dsimp only at hy0 hy1 hy2 hy3
  have hQ_div : ∀ (t' r : Fin 4),
      (qRep t' r * rsqrt (finSum (fun r4 : Fin 4 => qRep t' r4 * qRep t' r4) + (1e-06 : ℝ))) / (2 : ℝ) =
      Q t' r := fun t' r => (h_half _).symm
  match s with
  | ⟨0, _⟩ =>
    rw [hy0 d]
    unfold hf_qwen35_gdn_recurrent; dsimp only
    simp only [flatRead_lt _ (by omega : ((0 * 1 + 0) * 4 + 0) * 1 + 0 < 4),
               sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by omega),
               Fin.val_zero, Nat.zero_mul, Nat.add_zero]
    apply finSum_congr; intro r
    rw [hQ_div ⟨0, by decide⟩ r]
  | ⟨1, _⟩ =>
    rw [hy1 d]
    unfold hf_qwen35_gdn_recurrent; dsimp only
    simp only [flatRead_lt _ (by omega : ((0 * 1 + 0) * 4 + 1) * 1 + 0 < 4),
               sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 1 1 _ (0 : Fin 1) (by omega),
               Fin.val_zero, Nat.zero_mul, Nat.add_zero]
    apply finSum_congr; intro r
    rw [hQ_div ⟨1, by decide⟩ r]
  | ⟨2, _⟩ =>
    rw [hy2 d]
    unfold hf_qwen35_gdn_recurrent; dsimp only
    simp only [flatRead_lt _ (by omega : ((0 * 1 + 0) * 4 + 2) * 1 + 0 < 4),
               sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 1 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 2 1 _ (0 : Fin 1) (by omega),
               Fin.val_zero, Nat.zero_mul, Nat.add_zero]
    apply finSum_congr; intro r
    rw [hQ_div ⟨2, by decide⟩ r]
  | ⟨3, _⟩ =>
    rw [hy3 d]
    unfold hf_qwen35_gdn_recurrent; dsimp only
    simp only [flatRead_lt _ (by omega : ((0 * 1 + 0) * 4 + 3) * 1 + 0 < 4),
               sliceAxis_eq (n := 4) 0 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 1 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 2 1 _ (0 : Fin 1) (by omega),
               sliceAxis_eq (n := 4) 3 1 _ (0 : Fin 1) (by omega),
               Fin.val_zero, Nat.zero_mul, Nat.add_zero]
    apply finSum_congr; intro r
    rw [hQ_div ⟨3, by decide⟩ r]

end

/-! ## Axiom Audit -/
#print axioms tt_qwen35_gdn_chunked_eq_hf

end TorchTitanProofs.Qwen35GDNEquiv
