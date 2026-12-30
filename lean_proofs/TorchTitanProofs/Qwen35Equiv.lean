import TorchTitanProofs.Qwen35Defs
import TorchTitanProofs.HfQwen35Defs

/-! # Formal Equivalence: TorchTitan TPU Qwen3.5 ≡ HuggingFace Qwen3.5 (Zero Mathlib)

Proves **7 zero-`sorry` equivalence theorems** between verbatim `mylean/torch`-emitted
unmodified TorchTitan TPU Qwen3.5 components and verbatim `mylean/torch`-emitted unmodified
HuggingFace Qwen3.5 MoE components (`transformers.models.qwen3_5_moe.modeling_qwen3_5_moe`),
over any `[RealModel ℝ]`:

1. `tt_qwen35_rmsnorm_offset_eq_hf` — `OffsetRMSNorm` `(1 + w) * norm(x)` (symbolic `B, S`)
2. `tt_qwen35_rmsnorm_gated_eq_hf` — `TpuRMSNormGated` `w * norm(x) * silu(gate)` (symbolic `B, S`)
3. `tt_qwen35_shared_expert_eq_hf` — `SigmoidGatedFeedForward` (interleaved `w13` + sigmoid gate, symbolic `B, S`)
4. `tt_qwen35_causal_conv1d_eq_hf` — TPU shifted-slice `_causal_conv` + `silu` (`[B,S,C]`) ≡ HF `F.conv1d` + `silu` (`[B,C,S]`)
5. `tt_qwen35_gated_attention_eq_hf` — `TpuQwen35Attention` (interleaved Q+gate, `OffsetRMSNorm` QK-norm,
   partial RoPE `rot=4` from packed `CosSinRoPE` cache, SDPA GQA causal, output sigmoid gate) ≡ HF `Qwen3_5MoeAttention`
6. `tt_qwen35_gdn_gates_eq_hf` — GDN gates `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)` (symbolic `B, S`)
7. `tt_qwen35_topk_router_eq_hf` — `TpuTokenChoiceTopKRouter` (`route_norm_epsilon = 0`) ≡ HF `Qwen3_5MoeTopKRouter`
-/

namespace TorchTitanProofs.Qwen35Equiv

open TorchTitanProofs
open TorchTitanProofs.Qwen35
open TorchTitanProofs.HF.Qwen35

section
variable {ℝ : Type} [RealModel ℝ]

/-! ## 1. `OffsetRMSNorm` (`(1 + w) * norm(x)`) -/

/-- TorchTitan TPU `OffsetRMSNorm` equals HuggingFace `Qwen3_5MoeRMSNorm`
    for arbitrary batch `B`, sequence length `S`, weights `w`, and input `x`. -/
theorem tt_qwen35_rmsnorm_offset_eq_hf {B S : ℕ}
    (w : Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ)
    (b : Fin B) (s : Fin S) (d : Fin 64) :
    tt_qwen35_rmsnorm_offset w x b s d = hf_qwen35_rmsnorm_offset w x b s d := by
  unfold tt_qwen35_rmsnorm_offset hf_qwen35_rmsnorm_offset
  dsimp only
  exact RealModel.mul_comm _ _

/-! ## 2. `TpuRMSNormGated` -/

/-- TorchTitan TPU `TpuRMSNormGated` equals HuggingFace `Qwen3_5MoeRMSNormGated`
    for arbitrary batch `B`, sequence length `S`, weights `w`, hidden states `x`, and `gate`. -/
theorem tt_qwen35_rmsnorm_gated_eq_hf {B S : ℕ}
    (w : Fin 4 → ℝ)
    (x gate : Fin B → Fin S → Fin 4 → Fin 4 → ℝ)
    (b : Fin B) (s : Fin S) (h : Fin 4) (d : Fin 4) :
    tt_qwen35_rmsnorm_gated w x gate b s h d = hf_qwen35_rmsnorm_gated w x gate b s h d := by
  rfl

/-! ## 3. `SigmoidGatedFeedForward` (Shared Expert with Interleaved `w13`) -/

/-- TorchTitan TPU `SigmoidGatedFeedForward` (interleaved `w13_weight : [64, 64]` + sigmoid gate)
    equals HuggingFace `Qwen3_5MoeSparseMoeBlock` shared expert (`gate_proj, up_proj, down_proj,
    shared_expert_gate`) for arbitrary batch `B` and sequence length `S`. -/
theorem tt_qwen35_shared_expert_eq_hf {B S : ℕ}
    (w13 : Fin 64 → Fin 64 → ℝ)
    (w_gate w_up : Fin 32 → Fin 64 → ℝ)
    (w_down : Fin 64 → Fin 32 → ℝ)
    (w_sg : Fin 1 → Fin 64 → ℝ)
    (x : Fin B → Fin S → Fin 64 → ℝ)
    (h_gate : ∀ (m : Fin 32) (d : Fin 64), w13 ⟨2 * m.val, by omega⟩ d = w_gate m d)
    (h_up : ∀ (m : Fin 32) (d : Fin 64), w13 ⟨2 * m.val + 1, by omega⟩ d = w_up m d)
    (b : Fin B) (s : Fin S) (d : Fin 64) :
    tt_qwen35_shared_expert w13 w_down w_sg x b s d =
      hf_qwen35_shared_expert w_gate w_up w_down w_sg x b s d := by
  have hS : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
  have hbs_BS : b.val * S + s.val < B * S := by
    have hb := b.isLt; have hs := s.isLt
    calc b.val * S + s.val < b.val * S + S := Nat.add_lt_add_left hs _
      _ = (b.val + 1) * S := by rw [Nat.succ_mul]
      _ ≤ B * S := Nat.mul_le_mul_right S hb
  have hbs_SB : b.val * S + s.val < S * B :=
    Nat.lt_of_lt_of_eq hbs_BS (Nat.mul_comm B S)
  have hdiv : (b.val * S + s.val) / S = b.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hS, Nat.div_eq_of_lt s.isLt, Nat.zero_add]
  have hmod : (b.val * S + s.val) % S = s.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt s.isLt]
  unfold tt_qwen35_shared_expert hf_qwen35_shared_expert
  dsimp only [unflatten2]
  simp only [flatRead_lt _ hbs_SB, hdiv, hmod, flatRead_fin, flatten2_mk]
  congr 1
  apply finSum_congr; intro m
  congr 1
  simp only [sliceAxis_eq (n := 2) 0 1 _ (0 : Fin 1) (by omega),
             sliceAxis_eq (n := 2) 1 1 _ (0 : Fin 1) (by omega),
             Fin.val_zero, Nat.zero_mul, Nat.add_zero]
  have hm0 : m.val * 2 < 64 := by omega
  have hm1 : m.val * 2 + 1 < 64 := by omega
  simp only [flatRead_lt _ hm0, flatRead_lt _ hm1]
  congr 1
  · apply congrArg silu
    apply finSum_congr; intro k
    congr 1
    have hidx : (⟨m.val * 2, hm0⟩ : Fin 64) = ⟨2 * m.val, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    rw [hidx, h_gate m k]
  · apply finSum_congr; intro k
    congr 1
    have hidx : (⟨m.val * 2 + 1, hm1⟩ : Fin 64) = ⟨2 * m.val + 1, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    rw [hidx, h_up m k]

/-! ## 4. TPU Shifted-Slice `_causal_conv` + `silu` ≡ HF `causal_conv1d` + `silu` -/

/-- TorchTitan TPU's shifted-slice causal conv (`tpu_gdn._causal_conv` on `[B, S, C]` using
    `F.pad(..., (0, 0, K-1, 0))` + 4 shifted slices to avoid grouped-conv backward issues on TPU)
    followed by `silu` equals HuggingFace's `F.conv1d(..., padding=K-1)[:, :, :S]` + `silu`
    on transposed `[B, C, S]` layout, across all positions including zero-padded boundaries. -/
theorem tt_qwen35_causal_conv1d_eq_hf
    (w : Fin 32 → Fin 1 → Fin 4 → ℝ)
    (x_bsc : Fin 2 → Fin 4 → Fin 32 → ℝ)
    (x_bcs : Fin 2 → Fin 32 → Fin 4 → ℝ)
    (hx : ∀ (b : Fin 2) (s : Fin 4) (c : Fin 32), x_bsc b s c = x_bcs b c s)
    (b : Fin 2) (s : Fin 4) (c : Fin 32) :
    silu (tt_qwen35_causal_conv1d w x_bsc b s c) =
      hf_qwen35_causal_conv1d w x_bcs b c s := by
  unfold tt_qwen35_causal_conv1d hf_qwen35_causal_conv1d
  dsimp only
  apply congrArg silu
  rw [causalConv1d_eq, finSum_4]
  dsimp only
  -- Helper: match each of the 4 shifted-slice taps k = 0, 1, 2, 3
  have tap : ∀ (k : Fin 4),
      sliceAxis k.val 1 (fun r5 : Fin 7 => padAxis (3 : ℤ) 0 (0 : ℝ) (fun r0 : Fin 4 => x_bsc b r0 c) r5) s *
        sliceAxis k.val 1 (fun r1 : Fin 4 => w c (0 : Fin 1) r1) (0 : Fin 1) =
      (if h : 4 - 1 ≤ s.val + k.val ∧ s.val + k.val - (4 - 1) < 4 then
        x_bcs b c ⟨s.val + k.val - (4 - 1), h.2⟩
      else 0) * w c (0 : Fin 1) k := by
    intro k
    have hs7 : k.val + s.val * 1 < 7 := by omega
    have hk4 : k.val + (0 : Fin 1).val * 1 < 4 := by omega
    rw [sliceAxis_eq k.val 1 _ s hs7, sliceAxis_eq k.val 1 _ (0 : Fin 1) hk4]
    have hpad := padAxis_zero_interior (R := ℝ) (N := 4) (M := 7) 3 (0 : ℝ)
      (fun r0 : Fin 4 => x_bsc b r0 c) ⟨k.val + s.val * 1, hs7⟩
    rw [show (3 : ℤ) = ((3 : ℕ) : ℤ) from rfl, hpad]
    congr 1
    · dsimp only
      by_cases hcond : 4 - 1 ≤ s.val + k.val ∧ s.val + k.val - (4 - 1) < 4
      · have hcond' : 3 ≤ k.val + s.val * 1 ∧ k.val + s.val * 1 - 3 < 4 := by omega
        rw [dite_eq_left_of_eq_true (eq_true hcond'), dite_eq_left_of_eq_true (eq_true hcond)]
        rw [hx]
        congr 1; apply Fin.ext; dsimp only; omega
      · have hcond' : ¬ (3 ≤ k.val + s.val * 1 ∧ k.val + s.val * 1 - 3 < 4) := by omega
        rw [dite_eq_right_of_eq_false (eq_false hcond'), dite_eq_right_of_eq_false (eq_false hcond)]
  have h0 := tap ⟨0, by decide⟩
  have h1 := tap ⟨1, by decide⟩
  have h2 := tap ⟨2, by decide⟩
  have h3 := tap ⟨3, by decide⟩
  dsimp only at h0 h1 h2 h3
  rw [h0, h1, h2, h3]

/-! ## 5. `TpuQwen35Attention` ≡ HF `Qwen3_5MoeAttention` -/

/-- TorchTitan TPU `TpuQwen35Attention` (interleaved Q+gate `wq`, `OffsetRMSNorm` QK-norm,
    partial RoPE `rot=4` from packed `CosSinRoPE` `[64, 8]` cache, SDPA GQA causal,
    output sigmoid gate, `wo`) equals HuggingFace `Qwen3_5MoeAttention` on any batch slice `b`. -/
theorem tt_qwen35_gated_attention_eq_hf
    (wq : Fin 128 → Fin 64 → ℝ)
    (wk wv : Fin 32 → Fin 64 → ℝ)
    (wo : Fin 64 → Fin 64 → ℝ)
    (q_norm k_norm : Fin 16 → ℝ)
    (rope_cache : Fin 64 → Fin 8 → ℝ)
    (x : Fin 4 → Fin 64 → ℝ)
    (hidden_states : Fin 2 → Fin 4 → Fin 64 → ℝ)
    (cos sin : Fin 2 → Fin 4 → Fin 4 → ℝ)
    (causal_mask : Fin 2 → Fin 1 → Fin 4 → Fin 4 → Bool)
    (b : Fin 2)
    (hx : ∀ (s : Fin 4) (d : Fin 64), x s d = hidden_states b s d)
    (hcos : ∀ (s : Fin 4) (j : Fin 4), rope_cache ⟨s.val, by omega⟩ ⟨j.val, by omega⟩ = cos b s j)
    (hsin : ∀ (s : Fin 4) (j : Fin 4), rope_cache ⟨s.val, by omega⟩ ⟨4 + j.val, by omega⟩ = sin b s j)
    (hmask : ∀ (i j : Fin 4), causal_mask b (0 : Fin 1) i j = decide ((i.val : ℤ) ≥ (j.val : ℤ)))
    (s : Fin 4) (d : Fin 64) :
    tt_qwen35_gated_attention wq wk wv wo q_norm k_norm rope_cache x s d =
      hf_qwen35_gated_attention wq wk wv wo q_norm k_norm hidden_states cos sin causal_mask b s d := by
  have hb4 : ∀ (s' : Fin 4), b.val * 4 + s'.val < 8 := fun s' => by omega
  have hdiv4 : ∀ (s' : Fin 4), (b.val * 4 + s'.val) / 4 = b.val := fun s' => by omega
  have hmod4 : ∀ (s' : Fin 4), (b.val * 4 + s'.val) % 4 = s'.val := fun s' => by omega
  revert s d
  suffices ∀ (f : Fin 4 → Fin 64 → ℝ) (g : Fin 2 → Fin 4 → Fin 64 → ℝ),
      f = tt_qwen35_gated_attention wq wk wv wo q_norm k_norm rope_cache x →
      g = hf_qwen35_gated_attention wq wk wv wo q_norm k_norm hidden_states cos sin causal_mask →
      ∀ (s : Fin 4) (d : Fin 64), f s d = g b s d by
    exact this _ _ rfl rfl
  intro f g hf hg
  unfold tt_qwen35_gated_attention at hf
  unfold hf_qwen35_gated_attention at hg
  extract_lets at hf hg
  expose_names
  subst hf hg
  intro s d
  -- 1. Q+gate projection (`t3` = q, `t4` = gate vs HF `t6_1`, `t7_1`)
  have hq_raw : ∀ (s' : Fin 4) (h : Fin 4) (hd : Fin 16), t3 s' h hd = t6_1 b s' h hd := by
    intro s' h hd
    dsimp only [t3, t2, t1, t0, t6_1, t5_1, t4_1, t3_1, t2_1]
    simp only [sliceAxis_eq (n := 32) 0 1 _ hd (by omega),
               flatRead_lt _ (by omega : h.val * 32 + (0 + hd.val * 1) < 128),
               flatRead_lt _ (hb4 s'), hdiv4 s', hmod4 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
  have hgate_raw : ∀ (s' : Fin 4) (h : Fin 4) (hd : Fin 16), t4 s' h hd = t7_1 b s' h hd := by
    intro s' h hd
    dsimp only [t4, t2, t1, t0, t7_1, t5_1, t4_1, t3_1, t2_1]
    simp only [sliceAxis_eq (n := 32) 16 1 _ hd (by omega),
               flatRead_lt _ (by omega : h.val * 32 + (16 + hd.val * 1) < 128),
               flatRead_lt _ (hb4 s'), hdiv4 s', hmod4 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
  -- 2. K and V projections (`t7` vs `t28_1`, `t10` vs `t48_1`)
  have hk_raw : ∀ (s' : Fin 4) (kv : Fin 2) (hd : Fin 16), t7 s' kv hd = t28_1 b s' kv hd := by
    intro s' kv hd
    dsimp only [t7, t6, t5, t28_1, t27_1, t26_1, t25_1]
    simp only [flatRead_lt _ (by omega : kv.val * 16 + hd.val < 32),
               flatRead_lt _ (hb4 s'), hdiv4 s', hmod4 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
  have hv_raw : ∀ (s' : Fin 4) (kv : Fin 2) (hd : Fin 16), t10 s' kv hd = t48_1 b s' kv hd := by
    intro s' kv hd
    dsimp only [t10, t9, t8, t48_1, t47_1, t46_1, t45_1]
    simp only [flatRead_lt _ (by omega : kv.val * 16 + hd.val < 32),
               flatRead_lt _ (hb4 s'), hdiv4 s', hmod4 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
  -- 3. OffsetRMSNorm on Q (`t24` vs `t22_1`) and K (`t38` vs `t42_1`)
  have hq_norm : ∀ (s' : Fin 4) (h : Fin 4) (hd : Fin 16), t24 s' h hd = t22_1 b s' h hd := by
    intro s' h hd
    dsimp only [t24, t23, t22, t21, t20, t19, t18, t17, t16, t15, t14, t13, t12, t11,
                t22_1, t21_1, t18_1, t17_1, t16_1, t15_1, t14_1, t13_1, t12_1, t11_1, t10_1, t9_1]
    rw [RealModel.mul_comm]
    congr 1
    rw [hq_raw s' h hd]
    congr 1; apply congrArg rsqrt; congr 1; congr 1
    apply finSum_congr; intro r
    rw [hq_raw s' h r]
  have hk_norm : ∀ (s' : Fin 4) (kv : Fin 2) (hd : Fin 16), t38 s' kv hd = t42_1 b s' kv hd := by
    intro s' kv hd
    dsimp only [t38, t37, t36, t21, t34, t33, t32, t31, t30, t29, t28, t27, t26, t25,
                t42_1, t41_1, t38_1, t37_1, t36_1, t35, t34_1, t33_1, t32_1, t31_1, t30_1, t29_1]
    rw [RealModel.mul_comm]
    congr 1
    rw [hk_raw s' kv hd]
    congr 1; apply congrArg rsqrt; congr 1; congr 1
    apply finSum_congr; intro r
    rw [hk_raw s' kv r]
  -- 4. RoPE cache cos/sin (`t45` vs `cos`, `t46` vs `sin`)
  have ht45 : ∀ (s' : Fin 4) (j : Fin 4), t45 s' (0 : Fin 1) j = cos b s' j := by
    intro s' j
    dsimp only [t45, t44, t43]
    rw [sliceAxis_eq (n := 8) 0 1 _ j (by omega), sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
    have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    have hj0 : (⟨0 + j.val * 1, by omega⟩ : Fin 8) = ⟨j.val, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    rw [hs0, hj0, hcos s' j]
  have ht46 : ∀ (s' : Fin 4) (j : Fin 4), t46 s' (0 : Fin 1) j = sin b s' j := by
    intro s' j
    dsimp only [t46, t44, t43]
    rw [sliceAxis_eq (n := 8) 4 1 _ j (by omega), sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
    have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    have hj4 : (⟨4 + j.val * 1, by omega⟩ : Fin 8) = ⟨4 + j.val, by omega⟩ := by
      apply Fin.ext; dsimp only; omega
    rw [hs0, hj4, hsin s' j]
  -- 5. Partial RoPE on Q (`t65 s' h hd` vs `t71_1 b h s' hd`) and K (`t66 s' kv hd` vs `t75_1 b kv s' hd`)
  have hq_rope : ∀ (s' : Fin 4) (h : Fin 4) (hd : Fin 16), t65 s' h hd = t71_1 b h s' hd := by
    intro s' h hd
    dsimp only [t65, t71_1]
    rw [fitAxis_concatAxis rfl, fitAxis_concatAxis rfl]
    split
    · rename_i hlt
      dsimp only [t55, t54, t53, t52, t51, t50, t49, t48, t47, t39,
                  t70_1, t69_1, t68_1, t67_1, t64_1, t63_1, t62_1, t57_1, t56_1, t55_1, t54_1, t50_1, t23_1]
      rw [ht45 s' ⟨hd.val, hlt⟩, ht46 s' ⟨hd.val, hlt⟩]
      congr 1
      · congr 1
        simp only [sliceAxis_eq (n := 16) 0 1 _ (⟨hd.val, hlt⟩ : Fin 4) (by omega)]
        exact hq_norm s' h _
      · congr 1
        rw [fitAxis_concatAxis rfl, fitAxis_concatAxis rfl]
        split
        · rename_i hlt2
          dsimp only at hlt2
          simp only [sliceAxis_eq (n := 4) 2 1 _ (⟨hd.val, hlt2⟩ : Fin 2) (by omega),
                     sliceAxis_eq (n := 16) 0 1 _ (⟨2 + hd.val * 1, by omega⟩ : Fin 4) (by omega)]
          exact congrArg Neg.neg (hq_norm s' h _)
        · rename_i hge2
          simp only [sliceAxis_eq (n := 4) 0 1 _ (⟨hd.val - 2, by omega⟩ : Fin 2) (by omega),
                     sliceAxis_eq (n := 16) 0 1 _ (⟨0 + (hd.val - 2) * 1, by omega⟩ : Fin 4) (by omega)]
          exact hq_norm s' h _
    · rename_i hge
      dsimp only [t40, t51_1, t23_1]
      simp only [sliceAxis_eq (n := 16) 4 1 _ (⟨hd.val - 4, by omega⟩ : Fin 12) (by omega)]
      exact hq_norm s' h _
  have hk_rope : ∀ (s' : Fin 4) (kv : Fin 2) (hd : Fin 16), t66 s' kv hd = t75_1 b kv s' hd := by
    intro s' kv hd
    dsimp only [t66, t75_1]
    rw [fitAxis_concatAxis rfl, fitAxis_concatAxis rfl]
    split
    · rename_i hlt
      dsimp only [t64, t63, t62, t61, t60, t59, t58, t57, t56, t41,
                  t74_1, t73_1, t72_1, t67_1, t66_1, t65_1, t62_1, t61_1, t60_1, t59_1, t58_1, t52_1, t43_1]
      rw [ht45 s' ⟨hd.val, hlt⟩, ht46 s' ⟨hd.val, hlt⟩]
      congr 1
      · congr 1
        simp only [sliceAxis_eq (n := 16) 0 1 _ (⟨hd.val, hlt⟩ : Fin 4) (by omega)]
        exact hk_norm s' kv _
      · congr 1
        rw [fitAxis_concatAxis rfl, fitAxis_concatAxis rfl]
        split
        · rename_i hlt2
          dsimp only at hlt2
          simp only [sliceAxis_eq (n := 4) 2 1 _ (⟨hd.val, hlt2⟩ : Fin 2) (by omega),
                     sliceAxis_eq (n := 16) 0 1 _ (⟨2 + hd.val * 1, by omega⟩ : Fin 4) (by omega)]
          exact congrArg Neg.neg (hk_norm s' kv _)
        · rename_i hge2
          simp only [sliceAxis_eq (n := 4) 0 1 _ (⟨hd.val - 2, by omega⟩ : Fin 2) (by omega),
                     sliceAxis_eq (n := 16) 0 1 _ (⟨0 + (hd.val - 2) * 1, by omega⟩ : Fin 4) (by omega)]
          exact hk_norm s' kv _
    · rename_i hge
      dsimp only [t42, t53_1, t43_1]
      simp only [sliceAxis_eq (n := 16) 4 1 _ (⟨hd.val - 4, by omega⟩ : Fin 12) (by omega)]
      exact hk_norm s' kv _
  -- 6. SDPA scores (`t79` vs `t88_1`), masked softmax (`t84` vs `t89_1`), context (`t85` vs `t94`)
  have hscores : ∀ (h i j : Fin 4), t79 (0 : Fin 1) h i j = t88_1 b h i j := by
    intro h i j
    dsimp only [t79, t78, t77, t74, t73, t72, t71, t68, t67,
                t88_1, t87_1, t86_1, t85_1, t84_1, t83_1, t82_1, t80_1, t79_1, t78_1]
    congr 1
    have hbh : b.val * 4 + h.val < 8 := by omega
    have hbh_div : (b.val * 4 + h.val) / 4 = b.val := by omega
    have hbh_mod : (b.val * 4 + h.val) % 4 = h.val := by omega
    simp only [flatRead_lt _ hbh, hbh_div, hbh_mod, flatRead_fin,
               flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2)]
    apply finSum_congr; intro hd
    rw [hq_rope i h hd, hk_rope j ⟨h.val / 2, by omega⟩ hd]
  have hprobs : ∀ (h i j : Fin 4), t84 (0 : Fin 1) h i j = t89_1 b h i j := by
    intro h i j
    dsimp only [t84, t89_1]
    apply maskedSoftmaxLast_congr
    · intro r; exact hscores h i r
    · intro r
      dsimp only [t83, t82, t81, t80, t0_1]
      exact (hmask i r).symm
  have hctx : ∀ (s' : Fin 4) (h : Fin 4) (hd : Fin 16), t87 s' h hd = t95 b s' h hd := by
    intro s' h hd
    dsimp only [t87, t86, t85, t76, t75, t70, t69,
                t95, t94, t93, t92_1, t91_1, t81_1, t77_1, t76_1, t49_1]
    have hbh : b.val * 4 + h.val < 8 := by omega
    have hbh_div : (b.val * 4 + h.val) / 4 = b.val := by omega
    have hbh_mod : (b.val * 4 + h.val) % 4 = h.val := by omega
    simp only [flatRead_lt _ (by omega : 0 < 1), flatRead_lt _ hbh, hbh_div, hbh_mod, flatRead_fin,
               flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2)]
    apply finSum_congr; intro r
    rw [hprobs h s' r, hv_raw r ⟨h.val / 2, by omega⟩ hd]
  -- 7. Output gate (`t90` vs `t97`) and output projection (`t92` vs `t101`)
  dsimp only [t92, t91, t90, t89, t88, t101, t100, t99, t97, t96, t90_1, t8_1]
  simp only [flatRead_lt _ (hb4 s), hdiv4 s, hmod4 s, flatRead_fin]
  apply finSum_congr; intro k
  congr 1
  have hk_div : k.val / 16 < 4 := by omega
  have hk_mod : k.val % 16 < 16 := by omega
  simp only [flatRead_lt _ hk_div, flatRead_lt _ hk_mod]
  rw [hctx s ⟨k.val / 16, hk_div⟩ ⟨k.val % 16, hk_mod⟩,
      hgate_raw s ⟨k.val / 16, hk_div⟩ ⟨k.val % 16, hk_mod⟩]

/-! ## 6. GDN Gates (`g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`) -/

/-- TorchTitan TPU GDN gate formulas (`TpuInnerGatedDeltaNet.forward`) equal
    HuggingFace `Qwen3_5MoeGatedDeltaNet` gate formulas for arbitrary `B, S`. -/
theorem tt_qwen35_gdn_gates_eq_hf {B S : ℕ}
    (dt_bias A_log : Fin 4 → ℝ)
    (a b_in : Fin B → Fin S → Fin 4 → ℝ) :
    tt_qwen35_gdn_gates dt_bias A_log a b_in =
      hf_qwen35_gdn_gates dt_bias A_log a b_in := by
  rfl

/-! ## 7. `TpuTokenChoiceTopKRouter` ≡ HF `Qwen3_5MoeTopKRouter` -/

/-- TorchTitan TPU `TpuTokenChoiceTopKRouter` (with `route_norm=True`, `route_norm_epsilon=0`,
    `route_scale=1`, gathering top-k scores from `softmax(gate(x))` via `gather1d`) equals
    HuggingFace `Qwen3_5MoeTopKRouter` (routing weights and expert indices).
    (Note: TorchTitan's default `route_norm_epsilon` is `1e-20`, while HF uses `0`.) -/
theorem tt_qwen35_topk_router_eq_hf
    (w : Fin 8 → Fin 64 → ℝ)
    (buf : Fin 8 → ℝ)
    (x_td : Fin 8 → Fin 64 → ℝ)
    (hidden_states : Fin 2 → Fin 4 → Fin 64 → ℝ)
    (hx : ∀ (t : Fin 8) (d : Fin 64),
      x_td t d = hidden_states ⟨t.val / 4, by omega⟩ ⟨t.val % 4, by omega⟩ d)
    (t : Fin 8) (k : Fin 2) :
    (tt_qwen35_topk_router w buf x_td).1 t k =
      (hf_qwen35_topk_router w hidden_states).2.1 t k ∧
    (tt_qwen35_topk_router w buf x_td).2 t k =
      (hf_qwen35_topk_router w hidden_states).2.2 t k := by
  have hlogits : ∀ (t' : Fin 8) (e : Fin 8),
      finSum (fun k0 : Fin 64 => x_td t' k0 * w e k0) =
      finSum (fun k2 : Fin 64 =>
        flatRead (fun r0 : Fin 2 =>
          flatRead (fun r1 : Fin 4 => hidden_states r0 r1 k2) (t'.val % 4)) (t'.val / 4) * w e k2) := by
    intro t' e
    apply finSum_congr; intro d
    simp only [flatRead_lt _ (by omega : t'.val / 4 < 2),
               flatRead_lt _ (by omega : t'.val % 4 < 4)]
    rw [hx t' d]
  have hprobs : ∀ (t' : Fin 8),
      (fun e : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t' k0 * w r1 k0)) e) =
      (fun e : Fin 8 => softmaxLast (fun r3 => finSum (fun k2 =>
        flatRead (fun r0 : Fin 2 =>
          flatRead (fun r1 : Fin 4 => hidden_states r0 r1 k2) (t'.val % 4)) (t'.val / 4) * w r3 k2)) e) := by
    intro t'; funext e; congr 1; funext r; exact hlogits t' r
  unfold tt_qwen35_topk_router hf_qwen35_topk_router
  dsimp only
  constructor
  · rw [RealModel.mul_one, RealModel.add_zero]
    have hgather : ∀ (j : Fin 2),
        gather1d (fun g5 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) g5)
          (if decide ((topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 j < 0)
           then (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 j + 8
           else (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 j) =
        (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).1 j := by
      intro j
      have hge : 0 ≤ (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 j :=
        topK_idx_nonneg _ j (by decide)
      have hnotlt : ¬ ((topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 j < 0) := by
        omega
      simp only [hnotlt, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact gather1d_topK _ j (by decide)
    rw [hgather k]
    have hsum : finSum (fun r6 : Fin 2 =>
        gather1d (fun g5 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) g5)
          (if decide ((topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 r6 < 0)
           then (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 r6 + 8
           else (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).2 r6)) =
        finSum (fun r7 : Fin 2 =>
          (topK 2 (fun r4 : Fin 8 => softmaxLast (fun r1 => finSum (fun k0 => x_td t k0 * w r1 k0)) r4)).1 r7) :=
      finSum_congr hgather
    rw [hsum, hprobs t]
  · rw [hprobs t]

end

/-! ## Axiom Audit -/
#print axioms tt_qwen35_rmsnorm_offset_eq_hf
#print axioms tt_qwen35_rmsnorm_gated_eq_hf
#print axioms tt_qwen35_shared_expert_eq_hf
#print axioms tt_qwen35_causal_conv1d_eq_hf
#print axioms tt_qwen35_gated_attention_eq_hf
#print axioms tt_qwen35_gdn_gates_eq_hf
#print axioms tt_qwen35_topk_router_eq_hf

end TorchTitanProofs.Qwen35Equiv
