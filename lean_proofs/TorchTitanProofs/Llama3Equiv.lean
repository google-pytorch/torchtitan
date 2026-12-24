import TorchTitanProofs.Llama3Defs
import TorchTitanProofs.HfLlama3Defs

/-! # Formal Equivalence: TorchTitan TPU Llama 3 ≡ HuggingFace Llama 3 (Zero Mathlib)

Proves **4 zero-`sorry` equivalence theorems** between verbatim `mylean/torch`-emitted
unmodified TorchTitan TPU Llama 3 (`torchtitan.models.llama3.Llama3Model` with
`TpuRealArithmeticComplexRoPE`) and verbatim `mylean/torch`-emitted unmodified HuggingFace
`LlamaForCausalLM` (`transformers.models.llama.modeling_llama`), over any `[RealModel ℝ]`:

1. `tt_llama3_apply_rope_eq_hf` — Interleaved-pair `TpuRealArithmeticComplexRoPE`
   `(real*cos - imag*sin, real*sin + imag*cos)` ≡ HF half-split `rotate_half` RoPE under
   `Llama3StateDictAdapter._permute` (`(2j, 2j+1) ↔ (j, 8+j)`).
2. `tt_llama3_attention_eq_hf` — Fused group-interleaved `wqkv` + `_permute` Q/K weights +
   `TpuRealArithmeticComplexRoPE` + dot-product permutation invariance (`finSum_16_interleave`) +
   SDPA GQA causal (`rsqrt 16 = 0.25`) + `wo` ≡ HF `LlamaAttention`.
3. `tt_llama3_decoder_layer_eq_hf` — Full `Llama3TransformerBlock` (`RMSNorm(eps=1e-5)` +
   `GQAttention` + interleaved fused `w13` SwiGLU) ≡ HF `LlamaDecoderLayer`.
4. `tt_llama3_causal_lm_eq_hf` — **Full 2-layer `Llama3Model` (untied `lm_head`) ≡ HF `LlamaForCausalLM`**.
-/

namespace TorchTitanProofs.Llama3Equiv

open TorchTitanProofs
open TorchTitanProofs.Llama3
open TorchTitanProofs.HF.Llama3

section
variable {ℝ : Type} [RealModel ℝ]

/-! ## Helper: Single-head Interleaved ↔ Half-Split RoPE Equivalence -/

private theorem rope_even_eq (re im c s : ℝ) :
    re * c - im * s = re * c + (-im) * s := by
  rw [RealModel.neg_mul, ← RealModel.sub_eq_add_neg]

private theorem rope_odd_eq (re im c s : ℝ) :
    re * s + im * c = im * c + re * s :=
  RealModel.add_comm _ _

/-! ## 1. `TpuRealArithmeticComplexRoPE` ≡ HF `apply_rotary_pos_emb` -/

/-- Under `Llama3StateDictAdapter._permute` (`q_tt (2j) = q_hf j`, `q_tt (2j+1) = q_hf (8+j)`),
    TorchTitan TPU's real-arithmetic interleaved-pair RoPE produces the exact permuted
    output of HuggingFace's half-split `rotate_half` RoPE for both `q` and `k`. -/
theorem tt_llama3_apply_rope_eq_hf
    (q_tt : Fin 8 → Fin 4 → Fin 16 → ℝ) (k_tt : Fin 8 → Fin 2 → Fin 16 → ℝ)
    (rope_cache : Fin 8 → Fin 1 → Fin 8 → Fin 2 → ℝ)
    (q_hf : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) (k_hf : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ)
    (cos sin : Fin 2 → Fin 8 → Fin 16 → ℝ) (b : Fin 2)
    (hq_e : ∀ (s : Fin 8) (h : Fin 4) (j : Fin 8), q_tt s h ⟨2 * j.val, by omega⟩ = q_hf b h s ⟨j.val, by omega⟩)
    (hq_o : ∀ (s : Fin 8) (h : Fin 4) (j : Fin 8), q_tt s h ⟨2 * j.val + 1, by omega⟩ = q_hf b h s ⟨8 + j.val, by omega⟩)
    (hk_e : ∀ (s : Fin 8) (kv : Fin 2) (j : Fin 8), k_tt s kv ⟨2 * j.val, by omega⟩ = k_hf b kv s ⟨j.val, by omega⟩)
    (hk_o : ∀ (s : Fin 8) (kv : Fin 2) (j : Fin 8), k_tt s kv ⟨2 * j.val + 1, by omega⟩ = k_hf b kv s ⟨8 + j.val, by omega⟩)
    (hcos_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache s (0 : Fin 1) j ⟨0, by decide⟩ = cos b s ⟨j.val, by omega⟩)
    (hcos_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache s (0 : Fin 1) j ⟨0, by decide⟩ = cos b s ⟨8 + j.val, by omega⟩)
    (hsin_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache s (0 : Fin 1) j ⟨1, by decide⟩ = sin b s ⟨j.val, by omega⟩)
    (hsin_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache s (0 : Fin 1) j ⟨1, by decide⟩ = sin b s ⟨8 + j.val, by omega⟩) :
    (∀ (s : Fin 8) (h : Fin 4) (j : Fin 8),
      (tt_llama3_apply_rope q_tt k_tt rope_cache).1 s h ⟨2 * j.val, by omega⟩ =
        (hf_llama3_apply_rope q_hf k_hf cos sin).1 b h s ⟨j.val, by omega⟩ ∧
      (tt_llama3_apply_rope q_tt k_tt rope_cache).1 s h ⟨2 * j.val + 1, by omega⟩ =
        (hf_llama3_apply_rope q_hf k_hf cos sin).1 b h s ⟨8 + j.val, by omega⟩) ∧
    (∀ (s : Fin 8) (kv : Fin 2) (j : Fin 8),
      (tt_llama3_apply_rope q_tt k_tt rope_cache).2 s kv ⟨2 * j.val, by omega⟩ =
        (hf_llama3_apply_rope q_hf k_hf cos sin).2 b kv s ⟨j.val, by omega⟩ ∧
      (tt_llama3_apply_rope q_tt k_tt rope_cache).2 s kv ⟨2 * j.val + 1, by omega⟩ =
        (hf_llama3_apply_rope q_hf k_hf cos sin).2 b kv s ⟨8 + j.val, by omega⟩) := by
  have hdiv_e : ∀ j : Fin 8, (2 * j.val) / 2 = j.val := fun j => by omega
  have hmod_e : ∀ j : Fin 8, (2 * j.val) % 2 = 0 := fun j => by omega
  have hdiv_o : ∀ j : Fin 8, (2 * j.val + 1) / 2 = j.val := fun j => by omega
  have hmod_o : ∀ j : Fin 8, (2 * j.val + 1) % 2 = 1 := fun j => by omega
  unfold tt_llama3_apply_rope hf_llama3_apply_rope
  dsimp only
  constructor
  · intro s h j
    constructor
    · simp only [hdiv_e, hmod_e, flatRead_fin, flatRead_lt _ (by omega : 0 < 2),
                 fitAxis_concatAxis rfl,
                 (show (0 : Nat) < 1 by decide), (show j.val < 8 by omega), ↓reduceDIte,
                 sliceAxis_eq (n := 2) 0 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 2) 1 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 16) 8 1 _ j (by omega),
                 Nat.add_zero, Nat.mul_one]
      have h2j0 : j.val * 2 < 16 := by omega
      have h2j1 : j.val * 2 + 1 < 16 := by omega
      simp only [flatRead_lt _ h2j0, flatRead_lt _ h2j1]
      have he1 : (⟨j.val * 2, h2j0⟩ : Fin 16) = ⟨2 * j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have ho1 : (⟨j.val * 2 + 1, h2j1⟩ : Fin 16) = ⟨2 * j.val + 1, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [he1, ho1, hq_e s h j, hq_o s h j, hcos_lo s j, hsin_lo s j]
      exact rope_even_eq _ _ _ _
    · simp only [hdiv_o, hmod_o, flatRead_fin, flatRead_lt _ (by omega : 1 < 2),
                 fitAxis_concatAxis rfl,
                 (show ¬ ((1 : Nat) < 1) by decide), (show ¬ (8 + j.val < 8) by omega), ↓reduceDIte,
                 sliceAxis_eq (n := 2) 0 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 2) 1 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 16) 0 1 _ (⟨8 + j.val - 8, by omega⟩ : Fin 8) (by omega),
                 Nat.add_zero, Nat.mul_one]
      have h2j0 : j.val * 2 < 16 := by omega
      have h2j1 : j.val * 2 + 1 < 16 := by omega
      simp only [flatRead_lt _ h2j0, flatRead_lt _ h2j1]
      have he1 : (⟨j.val * 2, h2j0⟩ : Fin 16) = ⟨2 * j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have ho1 : (⟨j.val * 2 + 1, h2j1⟩ : Fin 16) = ⟨2 * j.val + 1, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have hj0 : (⟨0 + (8 + j.val - 8), by omega⟩ : Fin 16) = ⟨j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [he1, ho1, hj0, hq_e s h j, hq_o s h j, hcos_hi s j, hsin_hi s j]
      exact rope_odd_eq _ _ _ _
  · intro s kv j
    constructor
    · simp only [hdiv_e, hmod_e, flatRead_fin, flatRead_lt _ (by omega : 0 < 2),
                 fitAxis_concatAxis rfl,
                 (show (0 : Nat) < 1 by decide), (show j.val < 8 by omega), ↓reduceDIte,
                 sliceAxis_eq (n := 2) 0 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 2) 1 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 16) 8 1 _ j (by omega),
                 Nat.add_zero, Nat.mul_one]
      have h2j0 : j.val * 2 < 16 := by omega
      have h2j1 : j.val * 2 + 1 < 16 := by omega
      simp only [flatRead_lt _ h2j0, flatRead_lt _ h2j1]
      have he1 : (⟨j.val * 2, h2j0⟩ : Fin 16) = ⟨2 * j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have ho1 : (⟨j.val * 2 + 1, h2j1⟩ : Fin 16) = ⟨2 * j.val + 1, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [he1, ho1, hk_e s kv j, hk_o s kv j, hcos_lo s j, hsin_lo s j]
      exact rope_even_eq _ _ _ _
    · simp only [hdiv_o, hmod_o, flatRead_fin, flatRead_lt _ (by omega : 1 < 2),
                 fitAxis_concatAxis rfl,
                 (show ¬ ((1 : Nat) < 1) by decide), (show ¬ (8 + j.val < 8) by omega), ↓reduceDIte,
                 sliceAxis_eq (n := 2) 0 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 2) 1 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
                 sliceAxis_eq (n := 16) 0 1 _ (⟨8 + j.val - 8, by omega⟩ : Fin 8) (by omega),
                 Nat.add_zero, Nat.mul_one]
      have h2j0 : j.val * 2 < 16 := by omega
      have h2j1 : j.val * 2 + 1 < 16 := by omega
      simp only [flatRead_lt _ h2j0, flatRead_lt _ h2j1]
      have he1 : (⟨j.val * 2, h2j0⟩ : Fin 16) = ⟨2 * j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have ho1 : (⟨j.val * 2 + 1, h2j1⟩ : Fin 16) = ⟨2 * j.val + 1, by omega⟩ := by apply Fin.ext; dsimp only; omega
      have hj0 : (⟨0 + (8 + j.val - 8), by omega⟩ : Fin 16) = ⟨j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [he1, ho1, hj0, hk_e s kv j, hk_o s kv j, hcos_hi s j, hsin_hi s j]
      exact rope_odd_eq _ _ _ _

/-! ## 2. TorchTitan TPU Llama 3 Attention ≡ HF `LlamaAttention` -/

/-- Exact `Llama3StateDictAdapter` weight correspondence for fused `wqkv` with `_permute` on Q/K:
    within each KV group `kv : Fin 2`, slots `0, 1` are Q heads (interleaved `(2j, 2j+1) ↔ (j, 8+j)`),
    slot `2` is K head (interleaved `(2j, 2j+1) ↔ (j, 8+j)`), slot `3` is V head (unpermuted). -/
structure Llama3QkvMatch (wqkv : Fin 128 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ) : Prop where
  hq_even : ∀ (h : Fin 4) (j : Fin 8) (d : Fin 64),
    wqkv ⟨((h.val / 2) * 4 + (h.val % 2)) * 16 + 2 * j.val, by omega⟩ d =
      wq ⟨h.val * 16 + j.val, by omega⟩ d
  hq_odd : ∀ (h : Fin 4) (j : Fin 8) (d : Fin 64),
    wqkv ⟨((h.val / 2) * 4 + (h.val % 2)) * 16 + (2 * j.val + 1), by omega⟩ d =
      wq ⟨h.val * 16 + (8 + j.val), by omega⟩ d
  hk_even : ∀ (kv : Fin 2) (j : Fin 8) (d : Fin 64),
    wqkv ⟨(kv.val * 4 + 2) * 16 + 2 * j.val, by omega⟩ d =
      wk ⟨kv.val * 16 + j.val, by omega⟩ d
  hk_odd : ∀ (kv : Fin 2) (j : Fin 8) (d : Fin 64),
    wqkv ⟨(kv.val * 4 + 2) * 16 + (2 * j.val + 1), by omega⟩ d =
      wk ⟨kv.val * 16 + (8 + j.val), by omega⟩ d
  hv : ∀ (kv : Fin 2) (hd : Fin 16) (d : Fin 64),
    wqkv ⟨(kv.val * 4 + 3) * 16 + hd.val, by omega⟩ d =
      wv ⟨kv.val * 16 + hd.val, by omega⟩ d

/-- TorchTitan TPU `GQAttention` (group-interleaved `wqkv`, `Llama3StateDictAdapter._permute`
    Q/K weights, `TpuRealArithmeticComplexRoPE`, SDPA GQA causal with `rsqrt 16 = 0.25`, `wo`)
    equals HuggingFace `LlamaAttention` on any batch slice `b`. -/
theorem tt_llama3_attention_eq_hf
    (wqkv : Fin 128 → Fin 64 → ℝ) (wo : Fin 64 → Fin 64 → ℝ)
    (rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (x : Fin 8 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ)
    (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (cos sin : Fin 2 → Fin 8 → Fin 16 → ℝ)
    (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    (hqkv : Llama3QkvMatch wqkv wq wk wv)
    (hx : ∀ (s : Fin 8) (d : Fin 64), x s d = hidden_states b s d)
    (hcos_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = cos b s ⟨j.val, by omega⟩)
    (hcos_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = cos b s ⟨8 + j.val, by omega⟩)
    (hsin_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = sin b s ⟨j.val, by omega⟩)
    (hsin_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = sin b s ⟨8 + j.val, by omega⟩)
    (hmask : ∀ (i j : Fin 8), causal_mask b (0 : Fin 1) i j = decide ((i.val : ℤ) ≥ (j.val : ℤ)))
    (h_scale : rsqrt (16 : ℝ) = (0.25 : ℝ))
    (s : Fin 8) (d : Fin 64) :
    tt_llama3_attention wqkv wo rope_cache x s d =
      hf_llama3_attention wq wk wv wo hidden_states cos sin causal_mask b s d := by
  revert s d
  suffices ∀ (f : Fin 8 → Fin 64 → ℝ) (g : Fin 2 → Fin 8 → Fin 64 → ℝ),
      f = tt_llama3_attention wqkv wo rope_cache x →
      g = hf_llama3_attention wq wk wv wo hidden_states cos sin causal_mask →
      ∀ (s : Fin 8) (d : Fin 64), f s d = g b s d by
    exact this _ _ rfl rfl
  intro f g hf hg
  unfold tt_llama3_attention at hf
  unfold hf_llama3_attention at hg
  extract_lets at hf hg
  expose_names
  subst hf hg
  intro s d
  have hb8 : ∀ s' : Fin 8, b.val * 8 + s'.val < 16 := fun s' => by omega
  have hdiv8 : ∀ s' : Fin 8, (b.val * 8 + s'.val) / 8 = b.val := fun s' => by omega
  have hmod8 : ∀ s' : Fin 8, (b.val * 8 + s'.val) % 8 = s'.val := fun s' => by omega
  -- 1. Q, K (permuted) and V (unpermuted) projections
  have hq_e : ∀ (s' : Fin 8) (h : Fin 4) (j : Fin 8),
      t6 s' h ⟨2 * j.val, by omega⟩ = t6_1 b h s' ⟨j.val, by omega⟩ := by
    intro s' h j
    dsimp only [t6, t3, t2, t1, t0, t6_1, t5_1, t4_1, t3_1, t2_1, t1_1]
    simp only [flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2),
               sliceAxis_eq (n := 4) 0 1 _ (⟨h.val % 2, by omega⟩ : Fin 2) (by omega),
               flatRead_lt _ (by omega : ((h.val / 2) * 4 + (0 + (h.val % 2) * 1)) * 16 + 2 * j.val < 128),
               flatRead_lt _ (by omega : h.val * 16 + j.val < 64),
               flatRead_lt _ (hb8 s'), hdiv8 s', hmod8 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
    have hidx : (⟨((h.val / 2) * 4 + (0 + (h.val % 2) * 1)) * 16 + 2 * j.val, by omega⟩ : Fin 128) =
        ⟨((h.val / 2) * 4 + (h.val % 2)) * 16 + 2 * j.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
    rw [hidx, hqkv.hq_even h j k]
  have hq_o : ∀ (s' : Fin 8) (h : Fin 4) (j : Fin 8),
      t6 s' h ⟨2 * j.val + 1, by omega⟩ = t6_1 b h s' ⟨8 + j.val, by omega⟩ := by
    intro s' h j
    dsimp only [t6, t3, t2, t1, t0, t6_1, t5_1, t4_1, t3_1, t2_1, t1_1]
    simp only [flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2),
               sliceAxis_eq (n := 4) 0 1 _ (⟨h.val % 2, by omega⟩ : Fin 2) (by omega),
               flatRead_lt _ (by omega : ((h.val / 2) * 4 + (0 + (h.val % 2) * 1)) * 16 + (2 * j.val + 1) < 128),
               flatRead_lt _ (by omega : h.val * 16 + (8 + j.val) < 64),
               flatRead_lt _ (hb8 s'), hdiv8 s', hmod8 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k]
    have hidx : (⟨((h.val / 2) * 4 + (0 + (h.val % 2) * 1)) * 16 + (2 * j.val + 1), by omega⟩ : Fin 128) =
        ⟨((h.val / 2) * 4 + (h.val % 2)) * 16 + (2 * j.val + 1), by omega⟩ := by apply Fin.ext; dsimp only; omega
    rw [hidx, hqkv.hq_odd h j k]
  have hk_e : ∀ (s' : Fin 8) (kv : Fin 2) (j : Fin 8),
      t7 s' kv ⟨2 * j.val, by omega⟩ = t12_1 b kv s' ⟨j.val, by omega⟩ := by
    intro s' kv j
    dsimp only [t7, t4, t2, t1, t0, t12_1, t11_1, t10_1, t9_1, t8_1, t7_1]
    simp only [flatRead_lt _ (by omega : 0 < 1),
               sliceAxis_eq (n := 4) 2 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
               flatRead_lt _ (by omega : (kv.val * 4 + (2 + 0 * 1)) * 16 + 2 * j.val < 128),
               flatRead_lt _ (by omega : kv.val * 16 + j.val < 32),
               flatRead_lt _ (hb8 s'), hdiv8 s', hmod8 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k, hqkv.hk_even kv j k]
  have hk_o : ∀ (s' : Fin 8) (kv : Fin 2) (j : Fin 8),
      t7 s' kv ⟨2 * j.val + 1, by omega⟩ = t12_1 b kv s' ⟨8 + j.val, by omega⟩ := by
    intro s' kv j
    dsimp only [t7, t4, t2, t1, t0, t12_1, t11_1, t10_1, t9_1, t8_1, t7_1]
    simp only [flatRead_lt _ (by omega : 0 < 1),
               sliceAxis_eq (n := 4) 2 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
               flatRead_lt _ (by omega : (kv.val * 4 + (2 + 0 * 1)) * 16 + (2 * j.val + 1) < 128),
               flatRead_lt _ (by omega : kv.val * 16 + (8 + j.val) < 32),
               flatRead_lt _ (hb8 s'), hdiv8 s', hmod8 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k, hqkv.hk_odd kv j k]
  have hv_eq : ∀ (s' : Fin 8) (kv : Fin 2) (hd : Fin 16),
      t8 s' kv hd = t18_1 b kv s' hd := by
    intro s' kv hd
    dsimp only [t8, t5, t2, t1, t0, t18_1, t17_1, t16_1, t15_1, t14_1, t13_1]
    simp only [flatRead_lt _ (by omega : 0 < 1),
               sliceAxis_eq (n := 4) 3 1 _ (⟨0, by decide⟩ : Fin 1) (by omega),
               flatRead_lt _ (by omega : (kv.val * 4 + (3 + 0 * 1)) * 16 + hd.val < 128),
               flatRead_lt _ (by omega : kv.val * 16 + hd.val < 32),
               flatRead_lt _ (hb8 s'), hdiv8 s', hmod8 s', flatRead_fin]
    apply finSum_congr; intro k
    rw [hx s' k, hqkv.hv kv hd k]
  -- 2. Apply `tt_llama3_apply_rope_eq_hf` to relate rotated Q (`t27` vs `t35`) and K (`t42` vs `t38`)
  have hrope := tt_llama3_apply_rope_eq_hf t6 t7 t10 t6_1 t12_1 cos sin b
    hq_e hq_o hk_e hk_o
    (fun s' j => by
      dsimp only [t10, t9]
      rw [sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
      have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [hs0]; exact hcos_lo s' j)
    (fun s' j => by
      dsimp only [t10, t9]
      rw [sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
      have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [hs0]; exact hcos_hi s' j)
    (fun s' j => by
      dsimp only [t10, t9]
      rw [sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
      have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [hs0]; exact hsin_lo s' j)
    (fun s' j => by
      dsimp only [t10, t9]
      rw [sliceAxis_eq (n := 64) 0 1 _ s' (by omega)]
      have hs0 : (⟨0 + s'.val * 1, by omega⟩ : Fin 64) = ⟨s'.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
      rw [hs0]; exact hsin_hi s' j)
  have hq_rope_e : ∀ (s' : Fin 8) (h : Fin 4) (j : Fin 8),
      t27 s' h ⟨2 * j.val, by omega⟩ = t35 b h s' ⟨j.val, by omega⟩ := fun s' h j => (hrope.1 s' h j).1
  have hq_rope_o : ∀ (s' : Fin 8) (h : Fin 4) (j : Fin 8),
      t27 s' h ⟨2 * j.val + 1, by omega⟩ = t35 b h s' ⟨8 + j.val, by omega⟩ := fun s' h j => (hrope.1 s' h j).2
  have hk_rope_e : ∀ (s' : Fin 8) (kv : Fin 2) (j : Fin 8),
      t42 s' kv ⟨2 * j.val, by omega⟩ = t38 b kv s' ⟨j.val, by omega⟩ := fun s' kv j => (hrope.2 s' kv j).1
  have hk_rope_o : ∀ (s' : Fin 8) (kv : Fin 2) (j : Fin 8),
      t42 s' kv ⟨2 * j.val + 1, by omega⟩ = t38 b kv s' ⟨8 + j.val, by omega⟩ := fun s' kv j => (hrope.2 s' kv j).2
  -- 3. Attention scores: dot-product permutation invariance (`finSum_16_interleave`) + `rsqrt 16 = 0.25`!
  have hscores : ∀ (h : Fin 4) (i j : Fin 8), t57 (0 : Fin 1) h i j = t51_1 b h i j := by
    intro h i j
    dsimp only [t57, t56, t55, t54, t53, t50, t49, t48, t47, t44, t43,
                t51_1, t50_1, t49_1, t48_1, t47_1, t46_1, t45_1, t43_1, t42_1, t41_1]
    rw [h_scale]
    congr 1
    have hbh : b.val * 4 + h.val < 8 := by omega
    have hbh_div : (b.val * 4 + h.val) / 4 = b.val := by omega
    have hbh_mod : (b.val * 4 + h.val) % 4 = h.val := by omega
    simp only [flatRead_lt _ hbh, hbh_div, hbh_mod, flatRead_fin,
               flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2)]
    apply finSum_16_interleave
    · intro k
      rw [hq_rope_e i h k, hk_rope_e j ⟨h.val / 2, by omega⟩ k]
    · intro k
      rw [hq_rope_o i h k, hk_rope_o j ⟨h.val / 2, by omega⟩ k]
  -- 4. Masked softmax (`t62` vs `t52_1`), context (`t65` vs `t57_1`), and output projection (`t68` vs `t62_1`)
  have hprobs : ∀ (h : Fin 4) (i j : Fin 8), t62 (0 : Fin 1) h i j = t52_1 b h i j := by
    intro h i j
    dsimp only [t62, t52_1]
    apply maskedSoftmaxLast_congr
    · intro r; exact hscores h i r
    · intro r
      dsimp only [t61, t60, t59, t58, t0_1]
      exact (hmask i r).symm
  have hctx : ∀ (s' : Fin 8) (h : Fin 4) (hd : Fin 16), t65 s' h hd = t57_1 b s' h hd := by
    intro s' h hd
    dsimp only [t65, t64, t63, t52, t51, t46, t45,
                t57_1, t56_1, t55_1, t54_1, t53_1, t44_1, t40_1, t39_1]
    have hbh : b.val * 4 + h.val < 8 := by omega
    have hbh_div : (b.val * 4 + h.val) / 4 = b.val := by omega
    have hbh_mod : (b.val * 4 + h.val) % 4 = h.val := by omega
    simp only [flatRead_lt _ (by omega : 0 < 1), flatRead_lt _ hbh, hbh_div, hbh_mod, flatRead_fin,
               flatRead_lt _ (by omega : h.val / 2 < 2), flatRead_lt _ (by omega : h.val % 2 < 2)]
    apply finSum_congr; intro r
    rw [hprobs h s' r, hv_eq r ⟨h.val / 2, by omega⟩ hd]
  dsimp only [t68, t67, t66, t62_1, t61_1, t60_1, t58_1]
  simp only [flatRead_lt _ (hb8 s), hdiv8 s, hmod8 s, flatRead_fin]
  apply finSum_congr; intro k
  congr 1
  simp only [flatRead_lt _ (by omega : k.val / 16 < 4), flatRead_lt _ (by omega : k.val % 16 < 16)]
  exact hctx s ⟨k.val / 16, by omega⟩ ⟨k.val % 16, by omega⟩

/-! ## 3. TorchTitan TPU `Llama3TransformerBlock` ≡ HF `LlamaDecoderLayer` -/

/-- Exact weight match for one Llama 3 decoder layer (fused `wqkv` + `_permute`, fused `w13`, norms). -/
structure Llama3LayerMatch
    (wqkv : Fin 128 → Fin 64 → ℝ) (wo : Fin 64 → Fin 64 → ℝ)
    (w13 : Fin 352 → Fin 64 → ℝ) (w2 : Fin 64 → Fin 176 → ℝ)
    (norm_attn norm_ffn : Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ) (wo_hf : Fin 64 → Fin 64 → ℝ)
    (w_gate w_up : Fin 176 → Fin 64 → ℝ) (w_down : Fin 64 → Fin 176 → ℝ)
    (norm_in norm_post : Fin 64 → ℝ) : Prop where
  qkv : Llama3QkvMatch wqkv wq wk wv
  ho : wo = wo_hf
  hgate : ∀ (m : Fin 176) (d : Fin 64), w13 ⟨2 * m.val, by omega⟩ d = w_gate m d
  hup : ∀ (m : Fin 176) (d : Fin 64), w13 ⟨2 * m.val + 1, by omega⟩ d = w_up m d
  hdown : w2 = w_down
  hnorm_in : norm_attn = norm_in
  hnorm_post : norm_ffn = norm_post

/-- TorchTitan TPU `Llama3TransformerBlock` equals HuggingFace `LlamaDecoderLayer`
    on any batch slice `b`. -/
theorem tt_llama3_decoder_layer_eq_hf
    (wqkv : Fin 128 → Fin 64 → ℝ) (wo : Fin 64 → Fin 64 → ℝ)
    (w13 : Fin 352 → Fin 64 → ℝ) (w2 : Fin 64 → Fin 176 → ℝ)
    (norm_attn norm_ffn : Fin 64 → ℝ)
    (rope_cache : Fin 64 → Fin 8 → Fin 2 → ℝ) (x : Fin 8 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ) (wo_hf : Fin 64 → Fin 64 → ℝ)
    (w_gate w_up : Fin 176 → Fin 64 → ℝ) (w_down : Fin 64 → Fin 176 → ℝ)
    (norm_in norm_post : Fin 64 → ℝ)
    (hidden_states : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (cos sin : Fin 2 → Fin 8 → Fin 16 → ℝ)
    (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    (hl : Llama3LayerMatch wqkv wo w13 w2 norm_attn norm_ffn wq wk wv wo_hf w_gate w_up w_down norm_in norm_post)
    (hx : ∀ (s : Fin 8) (d : Fin 64), x s d = hidden_states b s d)
    (hcos_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = cos b s ⟨j.val, by omega⟩)
    (hcos_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = cos b s ⟨8 + j.val, by omega⟩)
    (hsin_lo : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = sin b s ⟨j.val, by omega⟩)
    (hsin_hi : ∀ (s : Fin 8) (j : Fin 8), rope_cache ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = sin b s ⟨8 + j.val, by omega⟩)
    (hmask : ∀ (i j : Fin 8), causal_mask b (0 : Fin 1) i j = decide ((i.val : ℤ) ≥ (j.val : ℤ)))
    (h_scale : rsqrt (16 : ℝ) = (0.25 : ℝ))
    (s : Fin 8) (d : Fin 64) :
    tt_llama3_decoder_layer wqkv wo w13 w2 norm_attn norm_ffn rope_cache x s d =
      hf_llama3_decoder_layer wq wk wv wo_hf w_gate w_up w_down norm_in norm_post hidden_states cos sin causal_mask b s d := by
  have ho := hl.ho; have hdown := hl.hdown; have hni := hl.hnorm_in; have hnp := hl.hnorm_post
  subst ho hdown hni hnp
  revert s d
  suffices ∀ (f : Fin 8 → Fin 64 → ℝ) (g : Fin 2 → Fin 8 → Fin 64 → ℝ),
      f = tt_llama3_decoder_layer wqkv wo w13 w2 norm_attn norm_ffn rope_cache x →
      g = hf_llama3_decoder_layer wq wk wv wo w_gate w_up w2 norm_attn norm_ffn hidden_states cos sin causal_mask →
      ∀ (s : Fin 8) (d : Fin 64), f s d = g b s d by
    exact this _ _ rfl rfl
  intro f g hf hg
  unfold tt_llama3_decoder_layer at hf
  unfold hf_llama3_decoder_layer at hg
  extract_lets at hf hg
  expose_names
  subst hf hg
  intro s d
  have hb8 : ∀ s' : Fin 8, b.val * 8 + s'.val < 16 := fun s' => by omega
  have hdiv8 : ∀ s' : Fin 8, (b.val * 8 + s'.val) / 8 = b.val := fun s' => by omega
  have hmod8 : ∀ s' : Fin 8, (b.val * 8 + s'.val) % 8 = s'.val := fun s' => by omega
  -- 1. Input RMSNorm (`t11` vs `t12_1`)
  have hnorm1 : ∀ (s' : Fin 8) (d' : Fin 64), t11 s' d' = t12_1 b s' d' := by
    intro s' d'
    dsimp only [t11, t10, t9, t8, t7, t6, t5, t4, t3, t2, t1, t0,
                t12_1, t11_1, t10_1, t9_1, t8_1, t7_1, t6_1, t5_1, t4_1, t3_1, t2_1, t1_1]
    rw [RealModel.mul_comm, hx s' d']
    congr 1; congr 1; apply congrArg rsqrt; congr 1; congr 1
    apply finSum_congr; intro r; rw [hx s' r]
  -- 2. Attention (`t80` vs `t74_1`) via `tt_llama3_attention_eq_hf`
  have h_att_tt : t80 = tt_llama3_attention wqkv wo rope_cache t11 := rfl
  have h_att_hf : t74_1 = hf_llama3_attention wq wk wv wo t12_1 cos sin causal_mask := rfl
  have hres1 : ∀ (s' : Fin 8) (d' : Fin 64), t81 s' d' = t75_1 b s' d' := by
    intro s' d'
    dsimp only [t81, t75_1]
    rw [hx s' d', h_att_tt, h_att_hf,
        tt_llama3_attention_eq_hf wqkv wo rope_cache t11 wq wk wv t12_1 cos sin causal_mask b
          hl.qkv hnorm1 hcos_lo hcos_hi hsin_lo hsin_hi hmask h_scale s' d']
  -- 3. Post-attention RMSNorm (`t93` vs `t87`)
  have hnorm2 : ∀ (s' : Fin 8) (d' : Fin 64), t93 s' d' = t87 b s' d' := by
    intro s' d'
    dsimp only [t93, t92, t91, t90, t89, t88, t87, t86, t85, t84, t83, t82,
                t86_1, t85_1, t83_1, t82_1, t80_1, t79_1, t77_1, t76_1, t6_1, t3_1]
    rw [RealModel.mul_comm, hres1 s' d']
    congr 1; congr 1; apply congrArg rsqrt; congr 1; congr 1
    apply finSum_congr; intro r; rw [hres1 s' r]
  -- 4. Interleaved fused `w13` SwiGLU MLP + residual (`t105` vs `t102_1`)
  dsimp only [t105, t104, t103, t102, t101, t100, t99, t98, t97, t96, t95, t94,
              t102_1, t101_1, t100_1, t99_1, t97_1, t96_1, t95_1, t94_1, t93_1, t92_1, t91_1, t90_1, t89_1, t88_1]
  rw [hres1 s d]
  congr 1
  simp only [flatRead_lt _ (hb8 s), hdiv8 s, hmod8 s, flatRead_fin]
  apply finSum_congr; intro m
  congr 1
  simp only [sliceAxis_eq (n := 2) 0 1 _ (0 : Fin 1) (by omega),
             sliceAxis_eq (n := 2) 1 1 _ (0 : Fin 1) (by omega),
             Fin.val_zero, Nat.zero_mul, Nat.add_zero]
  have hm0 : m.val * 2 < 352 := by omega
  have hm1 : m.val * 2 + 1 < 352 := by omega
  simp only [flatRead_lt _ hm0, flatRead_lt _ hm1]
  congr 1
  · apply congrArg silu
    apply finSum_congr; intro k
    have hidx : (⟨m.val * 2, hm0⟩ : Fin 352) = ⟨2 * m.val, by omega⟩ := by apply Fin.ext; dsimp only; omega
    rw [hnorm2 s k, hidx, hl.hgate m k]
  · apply finSum_congr; intro k
    have hidx : (⟨m.val * 2 + 1, hm1⟩ : Fin 352) = ⟨2 * m.val + 1, by omega⟩ := by apply Fin.ext; dsimp only; omega
    rw [hnorm2 s k, hidx, hl.hup m k]

/-! ## 4. Full 2-Layer TorchTitan TPU `Llama3Model` ≡ HF `LlamaForCausalLM` -/

/-- **End-to-End 2-Layer Theorem:** Unmodified TorchTitan TPU `Llama3Model`
    (with `TpuRealArithmeticComplexRoPE`, fused `wqkv`/`w13`, `Llama3StateDictAdapter._permute`
    Q/K weights, `RMSNorm(eps=1e-5)`, and untied `lm_head`) computes the **exact same logits**
    as unmodified HuggingFace `LlamaForCausalLM` on any batch slice `b`. -/
theorem tt_llama3_causal_lm_eq_hf
    (w_emb : Fin 256 → Fin 64 → ℝ)
    (wqkv0 : Fin 128 → Fin 64 → ℝ) (wo0 : Fin 64 → Fin 64 → ℝ)
    (w13_0 : Fin 352 → Fin 64 → ℝ) (w2_0 : Fin 64 → Fin 176 → ℝ)
    (na0 nf0 : Fin 64 → ℝ)
    (wqkv1 : Fin 128 → Fin 64 → ℝ) (wo1 : Fin 64 → Fin 64 → ℝ)
    (w13_1 : Fin 352 → Fin 64 → ℝ) (w2_1 : Fin 64 → Fin 176 → ℝ)
    (na1 nf1 : Fin 64 → ℝ)
    (w_norm : Fin 64 → ℝ) (w_lm : Fin 256 → Fin 64 → ℝ)
    (rc0 rc1 : Fin 64 → Fin 8 → Fin 2 → ℝ) (tokens : Fin 8 → ℤ)
    (wq0 : Fin 64 → Fin 64 → ℝ) (wk0 wv0 : Fin 32 → Fin 64 → ℝ) (wo0_hf : Fin 64 → Fin 64 → ℝ)
    (wg0 wu0 : Fin 176 → Fin 64 → ℝ) (wd0 : Fin 64 → Fin 176 → ℝ) (ni0 np0 : Fin 64 → ℝ)
    (wq1 : Fin 64 → Fin 64 → ℝ) (wk1 wv1 : Fin 32 → Fin 64 → ℝ) (wo1_hf : Fin 64 → Fin 64 → ℝ)
    (wg1 wu1 : Fin 176 → Fin 64 → ℝ) (wd1 : Fin 64 → Fin 176 → ℝ) (ni1 np1 : Fin 64 → ℝ)
    (inv_freq orig_inv_freq : Fin 8 → ℝ)
    (input_ids : Fin 2 → Fin 8 → ℤ) (causal_mask : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    (hl0 : Llama3LayerMatch wqkv0 wo0 w13_0 w2_0 na0 nf0 wq0 wk0 wv0 wo0_hf wg0 wu0 wd0 ni0 np0)
    (hl1 : Llama3LayerMatch wqkv1 wo1 w13_1 w2_1 na1 nf1 wq1 wk1 wv1 wo1_hf wg1 wu1 wd1 ni1 np1)
    (htok : ∀ s : Fin 8, tokens s = input_ids b s)
    (hrc0_cos : ∀ (s : Fin 8) (j : Fin 8),
      rc0 ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = Real.cos (intToReal ((s.val : ℤ) + 0) * inv_freq j))
    (hrc0_sin : ∀ (s : Fin 8) (j : Fin 8),
      rc0 ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = Real.sin (intToReal ((s.val : ℤ) + 0) * inv_freq j))
    (hrc1_cos : ∀ (s : Fin 8) (j : Fin 8),
      rc1 ⟨s.val, by omega⟩ j ⟨0, by decide⟩ = Real.cos (intToReal ((s.val : ℤ) + 0) * inv_freq j))
    (hrc1_sin : ∀ (s : Fin 8) (j : Fin 8),
      rc1 ⟨s.val, by omega⟩ j ⟨1, by decide⟩ = Real.sin (intToReal ((s.val : ℤ) + 0) * inv_freq j))
    (hmask : ∀ (i j : Fin 8), causal_mask b (0 : Fin 1) i j = decide ((i.val : ℤ) ≥ (j.val : ℤ)))
    (h_scale : rsqrt (16 : ℝ) = (0.25 : ℝ))
    (s : Fin 8) (v : Fin 256) :
    tt_llama3_causal_lm w_emb wqkv0 wo0 w13_0 w2_0 na0 nf0 wqkv1 wo1 w13_1 w2_1 na1 nf1
        w_norm w_lm rc0 rc1 tokens s v =
      hf_llama3_causal_lm w_emb wq0 wk0 wv0 wo0_hf wg0 wu0 wd0 ni0 np0
        wq1 wk1 wv1 wo1_hf wg1 wu1 wd1 ni1 np1 w_norm w_lm inv_freq orig_inv_freq input_ids causal_mask b s v := by
  revert s v
  suffices ∀ (f : Fin 8 → Fin 256 → ℝ) (g : Fin 2 → Fin 8 → Fin 256 → ℝ),
      f = tt_llama3_causal_lm w_emb wqkv0 wo0 w13_0 w2_0 na0 nf0 wqkv1 wo1 w13_1 w2_1 na1 nf1
            w_norm w_lm rc0 rc1 tokens →
      g = hf_llama3_causal_lm w_emb wq0 wk0 wv0 wo0_hf wg0 wu0 wd0 ni0 np0
            wq1 wk1 wv1 wo1_hf wg1 wu1 wd1 ni1 np1 w_norm w_lm inv_freq orig_inv_freq input_ids causal_mask →
      ∀ (s : Fin 8) (v : Fin 256), f s v = g b s v by
    exact this _ _ rfl rfl
  intro f g hf hg
  unfold tt_llama3_causal_lm at hf
  unfold hf_llama3_causal_lm at hg
  extract_lets at hf hg
  expose_names
  subst hf hg
  intro s v
  -- 1. Token embeddings (`t6` vs `t7_1`)
  have hemb : ∀ (s' : Fin 8) (d : Fin 64), t6 s' d = t7_1 b s' d := by
    intro s' d
    dsimp only [t6, t5, t4, t3, t2, t1, t0, t7_1, t6_1, t5_1, t4_1, t3_1, t2_1, t1_1]
    simp only [htok s']
  -- 2. Dynamic HF cos/sin (`t20_1`, `t23_1`) broadcast to `Fin 2 → Fin 8 → Fin 16 → ℝ`
  let hf_cos : Fin 2 → Fin 8 → Fin 16 → ℝ := fun _ s' j => t20_1 (0 : Fin 1) s' j
  let hf_sin : Fin 2 → Fin 8 → Fin 16 → ℝ := fun _ s' j => t23_1 (0 : Fin 1) s' j
  have hcos_eval : ∀ (s' : Fin 8) (j : Fin 8),
      hf_cos b s' ⟨j.val, by omega⟩ = Real.cos (intToReal ((s'.val : ℤ) + 0) * inv_freq j) ∧
      hf_cos b s' ⟨8 + j.val, by omega⟩ = Real.cos (intToReal ((s'.val : ℤ) + 0) * inv_freq j) := by
    intro s' j
    dsimp only [hf_cos, t20_1, t19_1, t18_1, t17_1, t16_1, t15_1, t14_1, t13_1, t12_1, t11_1, t10_1, t8_1, t0]
    constructor
    · rw [RealModel.mul_one, fitAxis_concatAxis rfl]
      simp only [(show j.val < 8 by omega), ↓reduceDIte]
    · rw [RealModel.mul_one, fitAxis_concatAxis rfl]
      simp only [(show ¬ (8 + j.val < 8) by omega), ↓reduceDIte]
      congr 1; congr 1; congr 1; apply Fin.ext; dsimp only; omega
  have hsin_eval : ∀ (s' : Fin 8) (j : Fin 8),
      hf_sin b s' ⟨j.val, by omega⟩ = Real.sin (intToReal ((s'.val : ℤ) + 0) * inv_freq j) ∧
      hf_sin b s' ⟨8 + j.val, by omega⟩ = Real.sin (intToReal ((s'.val : ℤ) + 0) * inv_freq j) := by
    intro s' j
    dsimp only [hf_sin, t23_1, t19_1, t21_1, t17_1, t16_1, t15_1, t14_1, t13_1, t12_1, t11_1, t10_1, t8_1, t0]
    constructor
    · rw [RealModel.mul_one, fitAxis_concatAxis rfl]
      simp only [(show j.val < 8 by omega), ↓reduceDIte]
    · rw [RealModel.mul_one, fitAxis_concatAxis rfl]
      simp only [(show ¬ (8 + j.val < 8) by omega), ↓reduceDIte]
      congr 1; congr 1; congr 1; apply Fin.ext; dsimp only; omega
  -- 3. Layer 0 (`t112` vs `t125_1`) via `tt_llama3_decoder_layer_eq_hf`
  have hL0_tt : t112 = tt_llama3_decoder_layer wqkv0 wo0 w13_0 w2_0 na0 nf0 rc0 t6 := rfl
  have hL0_hf : t125_1 = hf_llama3_decoder_layer wq0 wk0 wv0 wo0_hf wg0 wu0 wd0 ni0 np0 t7_1 hf_cos hf_sin causal_mask := rfl
  have hL0 : ∀ (s' : Fin 8) (d : Fin 64), t112 s' d = t125_1 b s' d := by
    intro s' d
    rw [hL0_tt, hL0_hf]
    exact tt_llama3_decoder_layer_eq_hf wqkv0 wo0 w13_0 w2_0 na0 nf0 rc0 t6
      wq0 wk0 wv0 wo0_hf wg0 wu0 wd0 ni0 np0 t7_1 hf_cos hf_sin causal_mask b
      hl0 hemb
      (fun s'' j => (hrc0_cos s'' j).trans (hcos_eval s'' j).1.symm)
      (fun s'' j => (hrc0_cos s'' j).trans (hcos_eval s'' j).2.symm)
      (fun s'' j => (hrc0_sin s'' j).trans (hsin_eval s'' j).1.symm)
      (fun s'' j => (hrc0_sin s'' j).trans (hsin_eval s'' j).2.symm)
      hmask h_scale s' d
  -- 4. Layer 1 (`t218` vs `t227_1`) via `tt_llama3_decoder_layer_eq_hf`
  have hL1_tt : t218 = tt_llama3_decoder_layer wqkv1 wo1 w13_1 w2_1 na1 nf1 rc1 t112 := rfl
  have hL1_hf : t227_1 = hf_llama3_decoder_layer wq1 wk1 wv1 wo1_hf wg1 wu1 wd1 ni1 np1 t125_1 hf_cos hf_sin causal_mask := rfl
  have hL1 : ∀ (s' : Fin 8) (d : Fin 64), t218 s' d = t227_1 b s' d := by
    intro s' d
    rw [hL1_tt, hL1_hf]
    exact tt_llama3_decoder_layer_eq_hf wqkv1 wo1 w13_1 w2_1 na1 nf1 rc1 t112
      wq1 wk1 wv1 wo1_hf wg1 wu1 wd1 ni1 np1 t125_1 hf_cos hf_sin causal_mask b
      hl1 hL0
      (fun s'' j => (hrc1_cos s'' j).trans (hcos_eval s'' j).1.symm)
      (fun s'' j => (hrc1_cos s'' j).trans (hcos_eval s'' j).2.symm)
      (fun s'' j => (hrc1_sin s'' j).trans (hsin_eval s'' j).1.symm)
      (fun s'' j => (hrc1_sin s'' j).trans (hsin_eval s'' j).2.symm)
      hmask h_scale s' d
  -- 5. Final RMSNorm (`t230` vs `t239`) & Untied LM head (`t232` vs `t243`)
  have hnorm_final : ∀ (s' : Fin 8) (d : Fin 64), t230 s' d = t239 b s' d := by
    intro s' d
    dsimp only [t230, t229, t228, t227, t226, t225, t224, t223, t222, t221, t220, t219,
                t239, t238, t237, t236, t235, t234, t232_1, t231_1, t229_1, t228_1, t29_1, t26_1]
    rw [RealModel.mul_comm, hL1 s' d]
    congr 1; congr 1; apply congrArg rsqrt; congr 1; congr 1
    apply finSum_congr; intro r; rw [hL1 s' r]
  dsimp only [t232, t231, t243, t242, t241]
  have hb8 : b.val * 8 + s.val < 16 := by omega
  have hdiv8 : (b.val * 8 + s.val) / 8 = b.val := by omega
  have hmod8 : (b.val * 8 + s.val) % 8 = s.val := by omega
  simp only [flatRead_lt _ hb8, hdiv8, hmod8, flatRead_fin]
  apply finSum_congr; intro k
  rw [hnorm_final s k]

end

/-! ## Axiom Audit -/
#print axioms tt_llama3_apply_rope_eq_hf
#print axioms tt_llama3_attention_eq_hf
#print axioms tt_llama3_decoder_layer_eq_hf
#print axioms tt_llama3_causal_lm_eq_hf

end TorchTitanProofs.Llama3Equiv
