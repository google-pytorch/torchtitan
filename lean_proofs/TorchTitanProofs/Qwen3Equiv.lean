import TorchTitanProofs.Prelude
import TorchTitanProofs.Qwen3Defs
import TorchTitanProofs.HfQwen3Defs

/-! # TorchTitan Qwen3 ≡ HuggingFace Qwen3 Equivalence Proofs (Zero Mathlib)

Formally proves over **any** `[RealModel ℝ]` (including Mathlib's `ℝ`, with **zero Mathlib
dependency** and **zero custom axioms**) that the verbatim `mylean/torch`-emitted **TorchTitan
Qwen3** definitions (`torchtitan.models.qwen3.Qwen3Model`, `TpuQwen3Config`, `CosSinRoPE`,
`ScaledDotProductInnerAttention`) compute the **exact same mathematical forward pass** as the
verbatim `mylean/torch`-emitted **HuggingFace Qwen3** definitions (`transformers.models.qwen3`):

1. `tt_qwen3_rmsnorm_eq_hf` (symbolic `{B S : ℕ}`)
2. `tt_qwen3_rmsnorm_head_eq_hf` (symbolic `{B S : ℕ}`)
3. `tt_qwen3_mlp_eq_hf` (symbolic `{B S : ℕ}` — verifies TorchTitan's **interleaved fused
   `w13_weight`** packing against HF's separate `gate_proj` and `up_proj`)
4. `tt_qwen3_apply_rope_eq_hf` (verifies TorchTitan's packed `rope_cache` against HF's separate
   `cos, sin` tensors and `(B, H, S, HD)` layout)
5. `tt_qwen3_attention_eq_hf` (verifies TorchTitan's **group-interleaved fused `wqkv_weight`**
   packing, QK RMSNorm, `CosSinRoPE`, GQA repeat, `ScaledDotProductInnerAttention` causal mask,
   and `TT-UNFLATTEN-SHIM` against HF `Qwen3Attention`)
6. `tt_qwen3_decoder_layer_eq_hf` (full `Qwen3TransformerBlock` ≡ HF `Qwen3DecoderLayer`)
7. `tt_qwen3_causal_lm_eq_hf` (full 2-layer `Qwen3Model` with tied embeddings, fused `wqkv` +
   `w13`, and precomputed `CosSinRoPE` cache ≡ HF `Qwen3ForCausalLM`)
-/

namespace TorchTitanProofs.Qwen3Equiv

open TorchTitanProofs
open TorchTitanProofs.Qwen3
open TorchTitanProofs.HF.Qwen3

section

variable {ℝ : Type} [RealModel ℝ]

/-! ## 1. Layout & Weight-Packing Predicates (Matching `Qwen3StateDictAdapter` + Fused Packing) -/

/-- TorchTitan `FeedForward` packs `gate_proj` and `up_proj` interleaved into `w13_weight`:
    row `2 * m` is `gate_proj[m]`, row `2 * m + 1` is `up_proj[m]`. -/
def W13InterleavedMatch (w13 : Fin 352 → Fin 64 → ℝ)
    (wGate wUp : Fin 176 → Fin 64 → ℝ) : Prop :=
  ∀ (m : Fin 176) (k : Fin 64),
    w13 ⟨m.val * 2, by have := m.isLt; omega⟩ k = wGate m k ∧
    w13 ⟨m.val * 2 + 1, by have := m.isLt; omega⟩ k = wUp m k

/-- TorchTitan `GQAttention` packs Q, K, V group-interleaved into `wqkv_weight` as
    `(n_kv_heads = 2, heads_per_group + 2 = 4, head_dim = 16)`:
    within KV group `g : Fin 2`, slots `0, 1` hold Q heads `2*g + 0, 2*g + 1`,
    slot `2` holds K head `g`, and slot `3` holds V head `g`. -/
def WqkvGroupInterleavedMatch (wqkv : Fin 128 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ)
    (wk wv : Fin 32 → Fin 64 → ℝ) : Prop :=
  (∀ (h : Fin 4) (d : Fin 16) (k : Fin 64),
    wqkv ⟨((h.val / 2) * 4 + (h.val % 2)) * 16 + d.val,
      by have := h.isLt; have := d.isLt; omega⟩ k =
    wq ⟨h.val * 16 + d.val, by have := h.isLt; have := d.isLt; omega⟩ k) ∧
  (∀ (kh : Fin 2) (d : Fin 16) (k : Fin 64),
    wqkv ⟨(kh.val * 4 + 2) * 16 + d.val,
      by have := kh.isLt; have := d.isLt; omega⟩ k =
    wk ⟨kh.val * 16 + d.val, by have := kh.isLt; have := d.isLt; omega⟩ k) ∧
  (∀ (kh : Fin 2) (d : Fin 16) (k : Fin 64),
    wqkv ⟨(kh.val * 4 + 3) * 16 + d.val,
      by have := kh.isLt; have := d.isLt; omega⟩ k =
    wv ⟨kh.val * 16 + d.val, by have := kh.isLt; have := d.isLt; omega⟩ k)

/-- TorchTitan `CosSinRoPE` cache `[max_seq=64, 32]` holds `[cos, sin]` for positions `s < 8`. -/
def RopeCacheBufMatch (cache : Fin 64 → Fin 32 → ℝ)
    (cos sin : Fin 8 → Fin 16 → ℝ) : Prop :=
  ∀ (s : Fin 8) (d : Fin 16),
    cache ⟨s.val, by have := s.isLt; omega⟩ ⟨d.val, by have := d.isLt; omega⟩ = cos s d ∧
    cache ⟨s.val, by have := s.isLt; omega⟩ ⟨16 + d.val, by have := d.isLt; omega⟩ = sin s d

/-- Precomputed `CosSinRoPE` buffer `[64, 32]` matches HF dynamic `inv_freq` computation:
    `theta(s, d) = intToReal(s) * inv_freq(d % 8)`. -/
def RopeCacheInvFreqMatch (cache : Fin 64 → Fin 32 → ℝ) (inv_freq : Fin 8 → ℝ) : Prop :=
  ∀ (s : Fin 8) (d : Fin 16),
    let θ := intToReal (s.val : ℤ) * inv_freq ⟨d.val % 8, Nat.mod_lt d.val (by omega)⟩
    cache ⟨s.val, by have := s.isLt; omega⟩ ⟨d.val, by have := d.isLt; omega⟩ = Real.cos θ ∧
    cache ⟨s.val, by have := s.isLt; omega⟩ ⟨16 + d.val, by have := d.isLt; omega⟩ = Real.sin θ

/-- HF additive causal mask matches SDPA `is_causal=True` (`q ≥ k`). -/
def CausalMaskMatch (mask : Fin 8 → Fin 8 → Bool) : Prop :=
  ∀ (q k : Fin 8), mask q k = decide ((q.val : ℤ) ≥ (k.val : ℤ))

/-! ## 2. Reusable Indexing & Algebraic Helper Lemmas -/

private theorem flatRead_2d_roundtrip {B S : ℕ} (f : Fin B → Fin S → ℝ)
    (b : Fin B) (s : Fin S) :
    flatRead (fun r0 : Fin B =>
      flatRead (fun r1 : Fin S => f r0 r1) ((b.val * S + s.val) % S))
      ((b.val * S + s.val) / S) = f b s := by
  have hSpos : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
  have hmod : (b.val * S + s.val) % S = s.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt s.isLt]
  have hdiv : (b.val * S + s.val) / S = b.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hSpos, Nat.div_eq_of_lt s.isLt, Nat.zero_add]
  rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]

private theorem flatRead_2d_2x8 (f : Fin 2 → Fin 8 → ℝ) (b : Fin 2) (s : Fin 8) :
    flatRead (fun (r : Fin 16) =>
      flatRead (fun (r0 : Fin 2) =>
        flatRead (fun (r1 : Fin 8) => f r0 r1) (r.val % 8)) (r.val / 8))
      (b.val * 8 + s.val) = f b s := by
  have hlt : b.val * 8 + s.val < 16 := by have := b.isLt; have := s.isLt; omega
  rw [flatRead_lt _ hlt]
  have hmod : (b.val * 8 + s.val) % 8 = s.val := by
    have := s.isLt; omega
  have hdiv : (b.val * 8 + s.val) / 8 = b.val := by
    have := s.isLt; omega
  dsimp only
  rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]

private theorem flatRead_2d_2x4 (f : Fin 2 → Fin 4 → ℝ) (b : Fin 2) (h : Fin 4) :
    flatRead (fun (r : Fin 8) =>
      flatRead (fun (r0 : Fin 2) =>
        flatRead (fun (r1 : Fin 4) => f r0 r1) (r.val % 4)) (r.val / 4))
      (b.val * 4 + h.val) = f b h := by
  have hlt : b.val * 4 + h.val < 8 := by have := b.isLt; have := h.isLt; omega
  rw [flatRead_lt _ hlt]
  have hmod : (b.val * 4 + h.val) % 4 = h.val := by have := h.isLt; omega
  have hdiv : (b.val * 4 + h.val) / 4 = b.val := by have := h.isLt; omega
  dsimp only
  rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ h.isLt]

/-! ## 3. Theorem 1 & 2: RMSNorm Equivalence (`D=64` and `HD=16`, Symbolic `B, S`) -/

/-- **Theorem 1 (`tt_qwen3_rmsnorm_eq_hf`):**
    TorchTitan `RMSNorm` (`D=64`, `eps=1e-6`) equals HF `Qwen3RMSNorm` for ALL symbolic `B, S`. -/
theorem tt_qwen3_rmsnorm_eq_hf {B S : ℕ}
    (w : Fin 64 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ)
    (b : Fin B) (s : Fin S) (d : Fin 64) :
    tt_qwen3_rmsnorm w x b s d = hf_qwen3_rmsnorm w x b s d := by
  unfold tt_qwen3_rmsnorm hf_qwen3_rmsnorm
  exact RealModel.mul_comm _ _

/-- **Theorem 2 (`tt_qwen3_rmsnorm_head_eq_hf`):**
    TorchTitan per-head Q/K `RMSNorm` (`HD=16`, `eps=1e-6`) equals HF `Qwen3RMSNorm` for ALL
    symbolic `B, S`. -/
theorem tt_qwen3_rmsnorm_head_eq_hf {B S : ℕ}
    (w : Fin 16 → ℝ) (x : Fin B → Fin S → Fin 4 → Fin 16 → ℝ)
    (b : Fin B) (s : Fin S) (h : Fin 4) (d : Fin 16) :
    tt_qwen3_rmsnorm_head w x b s h d = hf_qwen3_rmsnorm_head w x b s h d := by
  unfold tt_qwen3_rmsnorm_head hf_qwen3_rmsnorm_head
  exact RealModel.mul_comm _ _

/-! ## 4. Theorem 3: SwiGLU MLP Equivalence (Interleaved Fused `w13_weight`, Symbolic `B, S`) -/

/-- **Theorem 3 (`tt_qwen3_mlp_eq_hf`):**
    TorchTitan `FeedForward` with interleaved fused `w13_weight : [352, 64]` equals HF `Qwen3MLP`
    with separate `gate_proj, up_proj : [176, 64]` for ALL symbolic `B, S`. -/
theorem tt_qwen3_mlp_eq_hf {B S : ℕ}
    (w13 : Fin 352 → Fin 64 → ℝ) (wGate wUp : Fin 176 → Fin 64 → ℝ)
    (wDown : Fin 64 → Fin 176 → ℝ) (x : Fin B → Fin S → Fin 64 → ℝ)
    (hw13 : W13InterleavedMatch w13 wGate wUp)
    (b : Fin B) (s : Fin S) (d : Fin 64) :
    tt_qwen3_mlp w13 wDown x b s d = hf_qwen3_mlp wGate wUp wDown x b s d := by
  unfold tt_qwen3_mlp hf_qwen3_mlp
  have hltBS : b.val * S + s.val < S * B := by
    have hb : b.val + 1 ≤ B := b.isLt
    have hmul : (b.val + 1) * S ≤ B * S := Nat.mul_le_mul_right S hb
    rw [Nat.succ_mul] at hmul
    rw [Nat.mul_comm S B]
    have hs := s.isLt
    omega
  simp only [flatRead_lt _ hltBS]
  refine finSum_congr fun m => ?_
  have hSpos : 0 < S := Nat.lt_of_le_of_lt (Nat.zero_le _) s.isLt
  have hmod : (b.val * S + s.val) % S = s.val := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt s.isLt]
  have hdiv : (b.val * S + s.val) / S = b.val := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hSpos, Nat.div_eq_of_lt s.isLt, Nat.zero_add]
  rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]
  congr 1
  have hlt0 : m.val * 2 < 352 := by have := m.isLt; omega
  have hlt1 : m.val * 2 + 1 < 352 := by have := m.isLt; omega
  rw [sliceAxis_eq 0 1 _ (0 : Fin 1) (by dsimp; omega),
    sliceAxis_eq 1 1 _ (0 : Fin 1) (by dsimp; omega)]
  simp only [Fin.val_zero, Nat.zero_mul, Nat.add_zero]
  rw [flatRead_lt _ b.isLt, flatRead_lt _ s.isLt,
    flatRead_lt _ hlt0, flatRead_lt _ hlt1]
  congr 1
  · apply congrArg silu
    dsimp only
    rw [flatRead_lt _ hltBS, flatRead_lt _ hltBS]
    refine finSum_congr fun k => ?_
    dsimp only
    rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]
    congr 1
    exact (hw13 m k).1
  · dsimp only
    rw [flatRead_lt _ hltBS, flatRead_lt _ hltBS]
    refine finSum_congr fun k => ?_
    dsimp only
    rw [hmod, hdiv, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]
    congr 1
    exact (hw13 m k).2

/-! ## 5. Theorem 4: RoPE Equivalence (`CosSinRoPE` Packed Cache ≡ HF `apply_rotary_pos_emb`) -/

/-- **Theorem 4 (`tt_qwen3_apply_rope_eq_hf`):**
    TorchTitan `CosSinRoPE.apply_rotary_emb` (layout `[S, H, HD]` with packed `[S, 1, 2*HD]`
    cache) equals HF `apply_rotary_pos_emb` (layout `[B, H, S, HD]` with separate `cos, sin`)
    on any matching batch slice `b : Fin 2`. -/
theorem tt_qwen3_apply_rope_eq_hf
    (qTT : Fin 8 → Fin 4 → Fin 16 → ℝ) (kTT : Fin 8 → Fin 2 → Fin 16 → ℝ)
    (ropeCache : Fin 8 → Fin 1 → Fin 32 → ℝ)
    (qHF : Fin 2 → Fin 4 → Fin 8 → Fin 16 → ℝ) (kHF : Fin 2 → Fin 2 → Fin 8 → Fin 16 → ℝ)
    (cosHF sinHF : Fin 2 → Fin 8 → Fin 16 → ℝ)
    (b : Fin 2)
    (hq : ∀ s h d, qTT s h d = qHF b h s d)
    (hk : ∀ s kh d, kTT s kh d = kHF b kh s d)
    (hcache : ∀ (s : Fin 8) (d : Fin 16),
      ropeCache s (0 : Fin 1) ⟨d.val, by have := d.isLt; omega⟩ = cosHF b s d ∧
      ropeCache s (0 : Fin 1) ⟨16 + d.val, by have := d.isLt; omega⟩ = sinHF b s d) :
    (∀ s h d, (tt_qwen3_apply_rope qTT kTT ropeCache).1 s h d =
      (hf_qwen3_apply_rope qHF kHF cosHF sinHF).1 b h s d) ∧
    (∀ s kh d, (tt_qwen3_apply_rope qTT kTT ropeCache).2 s kh d =
      (hf_qwen3_apply_rope qHF kHF cosHF sinHF).2 b kh s d) := by
  constructor
  · intro s h d
    unfold tt_qwen3_apply_rope hf_qwen3_apply_rope
    dsimp only
    rw [sliceAxis_eq 0 1 _ d (by have := d.isLt; omega),
      sliceAxis_eq 16 1 _ d (by have := d.isLt; omega)]
    have hcos : ropeCache s (0 : Fin 1) ⟨0 + d.val * 1, by have := d.isLt; omega⟩ = cosHF b s d := by
      simpa [Nat.zero_add, Nat.mul_one] using (hcache s d).1
    have hsin : ropeCache s (0 : Fin 1) ⟨16 + d.val * 1, by have := d.isLt; omega⟩ = sinHF b s d := by
      simpa [Nat.mul_one] using (hcache s d).2
    rw [hq s h d, hcos, hsin]
    congr 1; congr 1
    rw [fitAxis_concatAxis (by omega), fitAxis_concatAxis (by omega)]
    by_cases hd : d.val < 8
    · simp only [hd, ↓reduceDIte]
      rw [sliceAxis_eq 8 1 _ ⟨d.val, hd⟩ (by omega), sliceAxis_eq 8 1 _ ⟨d.val, hd⟩ (by omega)]
      rw [hq s h ⟨8 + d.val * 1, by omega⟩]
    · simp only [hd, ↓reduceDIte]
      rw [sliceAxis_eq 0 1 _ ⟨d.val - 8, by have := d.isLt; omega⟩ (by have := d.isLt; omega),
        sliceAxis_eq 0 1 _ ⟨d.val - 8, by have := d.isLt; omega⟩ (by have := d.isLt; omega)]
      rw [hq s h ⟨0 + (d.val - 8) * 1, by have := d.isLt; omega⟩]
  · intro s kh d
    unfold tt_qwen3_apply_rope hf_qwen3_apply_rope
    dsimp only
    rw [sliceAxis_eq 0 1 _ d (by have := d.isLt; omega),
      sliceAxis_eq 16 1 _ d (by have := d.isLt; omega)]
    have hcos : ropeCache s (0 : Fin 1) ⟨0 + d.val * 1, by have := d.isLt; omega⟩ = cosHF b s d := by
      simpa [Nat.zero_add, Nat.mul_one] using (hcache s d).1
    have hsin : ropeCache s (0 : Fin 1) ⟨16 + d.val * 1, by have := d.isLt; omega⟩ = sinHF b s d := by
      simpa [Nat.mul_one] using (hcache s d).2
    rw [hk s kh d, hcos, hsin]
    congr 1; congr 1
    rw [fitAxis_concatAxis (by omega), fitAxis_concatAxis (by omega)]
    by_cases hd : d.val < 8
    · simp only [hd, ↓reduceDIte]
      rw [sliceAxis_eq 8 1 _ ⟨d.val, hd⟩ (by omega), sliceAxis_eq 8 1 _ ⟨d.val, hd⟩ (by omega)]
      rw [hk s kh ⟨8 + d.val * 1, by omega⟩]
    · simp only [hd, ↓reduceDIte]
      rw [sliceAxis_eq 0 1 _ ⟨d.val - 8, by have := d.isLt; omega⟩ (by have := d.isLt; omega),
        sliceAxis_eq 0 1 _ ⟨d.val - 8, by have := d.isLt; omega⟩ (by have := d.isLt; omega)]
      rw [hk s kh ⟨0 + (d.val - 8) * 1, by have := d.isLt; omega⟩]

/-! ## 6. Theorem 5: Full GQA Attention Equivalence (`GQAttention` ≡ HF `Qwen3Attention`) -/

/-- **Theorem 5 (`tt_qwen3_attention_eq_hf`):**
    TorchTitan `GQAttention` (group-interleaved fused `wqkv_weight`, Q/K `RMSNorm`, `CosSinRoPE`,
    `ScaledDotProductInnerAttention` with `enable_gqa=True, is_causal=True, scale=0.25`, and
    `TT-UNFLATTEN-SHIM`) equals HF `Qwen3Attention` on any matching batch slice `b : Fin 2`. -/
theorem tt_qwen3_attention_eq_hf
    (wqkv : Fin 128 → Fin 64 → ℝ) (wo : Fin 64 → Fin 64 → ℝ)
    (qNorm kNorm : Fin 16 → ℝ) (ropeCache : Fin 64 → Fin 32 → ℝ)
    (xTT : Fin 8 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ)
    (xHF : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (cosHF sinHF : Fin 2 → Fin 8 → Fin 16 → ℝ)
    (maskHF : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    (hwqkv : WqkvGroupInterleavedMatch wqkv wq wk wv)
    (hcache : RopeCacheBufMatch ropeCache (cosHF b) (sinHF b))
    (hmask : CausalMaskMatch (maskHF b (0 : Fin 1)))
    (hx : ∀ s d, xTT s d = xHF b s d)
    (s : Fin 8) (d : Fin 64) :
    tt_qwen3_attention wqkv wo qNorm kNorm ropeCache xTT s d =
      hf_qwen3_attention wq wk wv wo qNorm kNorm xHF cosHF sinHF maskHF b s d := by
  unfold tt_qwen3_attention hf_qwen3_attention
  dsimp only
  -- First reduce the outer HF `[2, 8]` flatten/unflatten on the O-projection
  have hlt_bs : b.val * 8 + s.val < 16 := by have := b.isLt; have := s.isLt; omega
  rw [flatRead_lt _ hlt_bs]
  dsimp only
  -- Helper: Q/K/V projections match head-by-head under `WqkvGroupInterleavedMatch`
  have hQproj : ∀ (t : Fin 8) (h : Fin 4) (hd : Fin 16),
      flatRead (fun r5 : Fin 2 => flatRead (fun r6 : Fin 2 =>
        sliceAxis 0 1 (fun r2 : Fin 4 =>
          flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
            ((r5.val * 4 + r2.val) * 16 + hd.val)) r6) (h.val % 2)) (h.val / 2) =
      flatRead (fun r5 : Fin 64 =>
        flatRead (fun r4 : Fin 16 =>
          finSum (fun k3 : Fin 64 =>
            flatRead (fun r1 : Fin 2 => flatRead (fun r2 : Fin 8 => xHF r1 r2 k3) (r4.val % 8)) (r4.val / 8) *
              wq r5 k3)) (b.val * 8 + t.val)) (h.val * 16 + hd.val) := by
    intro t h hd
    have hdiv : h.val / 2 < 2 := by have := h.isLt; omega
    have hmod : h.val % 2 < 2 := by have := h.isLt; omega
    have hlt128 : ((h.val / 2) * 4 + (0 + (h.val % 2) * 1)) * 16 + hd.val < 128 := by
      have := h.isLt; have := hd.isLt; omega
    have hlt64 : h.val * 16 + hd.val < 64 := by have := h.isLt; have := hd.isLt; omega
    have hlt16 : b.val * 8 + t.val < 16 := by have := b.isLt; have := t.isLt; omega
    rw [flatRead_lt _ hdiv, flatRead_lt _ hmod,
      sliceAxis_eq 0 1 _ ⟨h.val % 2, hmod⟩ (by omega),
      flatRead_lt _ hlt128, flatRead_lt _ hlt64, flatRead_lt _ hlt16]
    refine finSum_congr fun k => ?_
    have hmod8 : (b.val * 8 + t.val) % 8 = t.val := by have := t.isLt; omega
    have hdiv8 : (b.val * 8 + t.val) / 8 = b.val := by have := t.isLt; omega
    dsimp only
    rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ t.isLt, hx t k]
    congr 1
    have hidx : (⟨((h.val / 2) * 4 + (0 + h.val % 2 * 1)) * 16 + hd.val, hlt128⟩ : Fin 128) =
        ⟨((h.val / 2) * 4 + h.val % 2) * 16 + hd.val, by have := h.isLt; have := hd.isLt; omega⟩ := by
      apply Fin.ext; dsimp; omega
    rw [hidx]
    exact hwqkv.1 h hd k
  have hKproj : ∀ (t : Fin 8) (kh : Fin 2) (hd : Fin 16),
      flatRead (fun r7 : Fin 1 =>
        sliceAxis 2 1 (fun r3 : Fin 4 =>
          flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
            ((kh.val * 4 + r3.val) * 16 + hd.val)) r7) 0 =
      flatRead (fun r11 : Fin 32 =>
        flatRead (fun r10 : Fin 16 =>
          finSum (fun k9 : Fin 64 =>
            flatRead (fun r7 : Fin 2 => flatRead (fun r8 : Fin 8 => xHF r7 r8 k9) (r10.val % 8)) (r10.val / 8) *
              wk r11 k9)) (b.val * 8 + t.val)) (kh.val * 16 + hd.val) := by
    intro t kh hd
    have hlt128 : (kh.val * 4 + (2 + 0 * 1)) * 16 + hd.val < 128 := by
      have := kh.isLt; have := hd.isLt; omega
    have hlt32 : kh.val * 16 + hd.val < 32 := by have := kh.isLt; have := hd.isLt; omega
    have hlt16 : b.val * 8 + t.val < 16 := by have := b.isLt; have := t.isLt; omega
    rw [flatRead_lt _ (by omega : 0 < 1),
      sliceAxis_eq 2 1 _ ⟨0, by omega⟩ (by omega),
      flatRead_lt _ hlt128, flatRead_lt _ hlt32, flatRead_lt _ hlt16]
    refine finSum_congr fun k => ?_
    have hmod8 : (b.val * 8 + t.val) % 8 = t.val := by have := t.isLt; omega
    have hdiv8 : (b.val * 8 + t.val) / 8 = b.val := by have := t.isLt; omega
    dsimp only
    rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ t.isLt, hx t k]
    congr 1
    have hidx : (⟨(kh.val * 4 + (2 + 0 * 1)) * 16 + hd.val, hlt128⟩ : Fin 128) =
        ⟨(kh.val * 4 + 2) * 16 + hd.val, by have := kh.isLt; have := hd.isLt; omega⟩ := rfl
    rw [hidx]
    exact hwqkv.2.1 kh hd k
  have hVproj : ∀ (t : Fin 8) (kh : Fin 2) (hd : Fin 16),
      flatRead (fun r8 : Fin 1 =>
        sliceAxis 3 1 (fun r4 : Fin 4 =>
          flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
            ((kh.val * 4 + r4.val) * 16 + hd.val)) r8) 0 =
      flatRead (fun r17 : Fin 32 =>
        flatRead (fun r16 : Fin 16 =>
          finSum (fun k15 : Fin 64 =>
            flatRead (fun r13 : Fin 2 => flatRead (fun r14 : Fin 8 => xHF r13 r14 k15) (r16.val % 8)) (r16.val / 8) *
              wv r17 k15)) (b.val * 8 + t.val)) (kh.val * 16 + hd.val) := by
    intro t kh hd
    have hlt128 : (kh.val * 4 + (3 + 0 * 1)) * 16 + hd.val < 128 := by
      have := kh.isLt; have := hd.isLt; omega
    have hlt32 : kh.val * 16 + hd.val < 32 := by have := kh.isLt; have := hd.isLt; omega
    have hlt16 : b.val * 8 + t.val < 16 := by have := b.isLt; have := t.isLt; omega
    rw [flatRead_lt _ (by omega : 0 < 1),
      sliceAxis_eq 3 1 _ ⟨0, by omega⟩ (by omega),
      flatRead_lt _ hlt128, flatRead_lt _ hlt32, flatRead_lt _ hlt16]
    refine finSum_congr fun k => ?_
    have hmod8 : (b.val * 8 + t.val) % 8 = t.val := by have := t.isLt; omega
    have hdiv8 : (b.val * 8 + t.val) / 8 = b.val := by have := t.isLt; omega
    dsimp only
    rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ t.isLt, hx t k]
    congr 1
    have hidx : (⟨(kh.val * 4 + (3 + 0 * 1)) * 16 + hd.val, hlt128⟩ : Fin 128) =
        ⟨(kh.val * 4 + 3) * 16 + hd.val, by have := kh.isLt; have := hd.isLt; omega⟩ := rfl
    rw [hidx]
    exact hwqkv.2.2 kh hd k
  -- Helper: Q-norm and K-norm match (via `hQproj`, `hKproj`, and `RealModel.mul_comm`)
  have hQnorm : ∀ (t : Fin 8) (h : Fin 4) (hd : Fin 16),
      (flatRead (fun r5 : Fin 2 => flatRead (fun r6 : Fin 2 =>
          sliceAxis 0 1 (fun r2 : Fin 4 =>
            flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
              ((r5.val * 4 + r2.val) * 16 + hd.val)) r6) (h.val % 2)) (h.val / 2) *
        rsqrt (finSum (fun r9 : Fin 16 =>
          (flatRead (fun r5 : Fin 2 => flatRead (fun r6 : Fin 2 =>
            sliceAxis 0 1 (fun r2 : Fin 4 =>
              flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
                ((r5.val * 4 + r2.val) * 16 + r9.val)) r6) (h.val % 2)) (h.val / 2)) ^ 2) / (16 : ℝ) +
          (1e-06 : ℝ))) * qNorm hd =
      qNorm hd * (flatRead (fun r5 : Fin 64 =>
          flatRead (fun r4 : Fin 16 =>
            finSum (fun k3 : Fin 64 =>
              flatRead (fun r1 : Fin 2 => flatRead (fun r2 : Fin 8 => xHF r1 r2 k3) (r4.val % 8)) (r4.val / 8) *
                wq r5 k3)) (b.val * 8 + t.val)) (h.val * 16 + hd.val) *
        rsqrt (finSum (fun r6 : Fin 16 =>
          (flatRead (fun r5 : Fin 64 =>
            flatRead (fun r4 : Fin 16 =>
              finSum (fun k3 : Fin 64 =>
                flatRead (fun r1 : Fin 2 => flatRead (fun r2 : Fin 8 => xHF r1 r2 k3) (r4.val % 8)) (r4.val / 8) *
                  wq r5 k3)) (b.val * 8 + t.val)) (h.val * 16 + r6.val)) ^ 2) / (16 : ℝ) +
          (1e-06 : ℝ))) := by
    intro t h hd
    rw [RealModel.mul_comm _ (qNorm hd)]
    congr 1
    rw [hQproj t h hd]
    congr 1; congr 1; congr 1; congr 1
    refine finSum_congr fun r9 => ?_
    rw [hQproj t h r9]
  have hKnorm : ∀ (t : Fin 8) (kh : Fin 2) (hd : Fin 16),
      (flatRead (fun r7 : Fin 1 =>
          sliceAxis 2 1 (fun r3 : Fin 4 =>
            flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
              ((kh.val * 4 + r3.val) * 16 + hd.val)) r7) 0 *
        rsqrt (finSum (fun r10 : Fin 16 =>
          (flatRead (fun r7 : Fin 1 =>
            sliceAxis 2 1 (fun r3 : Fin 4 =>
              flatRead (fun r1 : Fin 128 => finSum (fun k0 : Fin 64 => xTT t k0 * wqkv r1 k0))
                ((kh.val * 4 + r3.val) * 16 + r10.val)) r7) 0) ^ 2) / (16 : ℝ) +
          (1e-06 : ℝ))) * kNorm hd =
      kNorm hd * (flatRead (fun r11 : Fin 32 =>
          flatRead (fun r10 : Fin 16 =>
            finSum (fun k9 : Fin 64 =>
              flatRead (fun r7 : Fin 2 => flatRead (fun r8 : Fin 8 => xHF r7 r8 k9) (r10.val % 8)) (r10.val / 8) *
                wk r11 k9)) (b.val * 8 + t.val)) (kh.val * 16 + hd.val) *
        rsqrt (finSum (fun r12 : Fin 16 =>
          (flatRead (fun r11 : Fin 32 =>
            flatRead (fun r10 : Fin 16 =>
              finSum (fun k9 : Fin 64 =>
                flatRead (fun r7 : Fin 2 => flatRead (fun r8 : Fin 8 => xHF r7 r8 k9) (r10.val % 8)) (r10.val / 8) *
                  wk r11 k9)) (b.val * 8 + t.val)) (kh.val * 16 + r12.val)) ^ 2) / (16 : ℝ) +
          (1e-06 : ℝ))) := by
    intro t kh hd
    rw [RealModel.mul_comm _ (kNorm hd)]
    congr 1
    rw [hKproj t kh hd]
    congr 1; congr 1; congr 1; congr 1
    refine finSum_congr fun r10 => ?_
    rw [hKproj t kh r10]
  -- Helper: RoPE cache slices match `cosHF b` and `sinHF b`
  have hCosEq : ∀ (t : Fin 8) (hd : Fin 16),
      sliceAxis 0 1 (fun r12 : Fin 32 =>
        sliceAxis 0 1 (fun r11 : Fin 64 => ropeCache r11 r12) t) hd = cosHF b t hd := by
    intro t hd
    rw [sliceAxis_eq 0 1 _ hd (by have := hd.isLt; omega),
      sliceAxis_eq 0 1 _ t (by have := t.isLt; omega)]
    simpa [Nat.zero_add, Nat.mul_one] using (hcache t hd).1
  have hSinEq : ∀ (t : Fin 8) (hd : Fin 16),
      sliceAxis 16 1 (fun r13 : Fin 32 =>
        sliceAxis 0 1 (fun r11 : Fin 64 => ropeCache r11 r13) t) hd = sinHF b t hd := by
    intro t hd
    rw [sliceAxis_eq 16 1 _ hd (by have := hd.isLt; omega),
      sliceAxis_eq 0 1 _ t (by have := t.isLt; omega)]
    simpa [Nat.zero_add, Nat.mul_one] using (hcache t hd).2
  -- Now finish the outer O-projection sum `∑ k33 : Fin 64`
  refine finSum_congr fun k33 => ?_
  have hmod8 : (b.val * 8 + s.val) % 8 = s.val := by have := s.isLt; omega
  have hdiv8 : (b.val * 8 + s.val) / 8 = b.val := by have := s.isLt; omega
  rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]
  congr 1
  -- Reduce `flatRead` over `(Fin 4, Fin 16)` on both sides
  have hkdiv : k33.val / 16 < 4 := by have := k33.isLt; omega
  have hkmod : k33.val % 16 < 16 := by have := k33.isLt; omega
  rw [flatRead_lt _ hkdiv, flatRead_lt _ hkmod, flatRead_lt _ hkdiv, flatRead_lt _ hkmod]
  rw [flatRead_lt _ (by omega : 0 < 1)]
  -- Reduce HF's `[2, 4]` flatten/unflatten around `attn_weights @ V`
  let hIdx : Fin 4 := ⟨k33.val / 16, hkdiv⟩
  let dIdx : Fin 16 := ⟨k33.val % 16, hkmod⟩
  have hlt_bh : b.val * 4 + hIdx.val < 8 := by have := b.isLt; omega
  rw [flatRead_lt _ hlt_bh]
  refine finSum_congr fun kPos => ?_
  have hbh_mod : (b.val * 4 + hIdx.val) % 4 = hIdx.val := by have := hIdx.isLt; omega
  have hbh_div : (b.val * 4 + hIdx.val) / 4 = b.val := by have := hIdx.isLt; omega
  dsimp only
  rw [hbh_mod, hbh_div, flatRead_lt _ b.isLt, flatRead_lt _ hIdx.isLt]
  -- Match `attn_weights * V_rep`
  congr 1
  · -- Match `maskedSoftmaxLast` on logits and causal mask
    refine maskedSoftmaxLast_congr kPos ?_ ?_
    · intro kPos'
      -- Match scaled dot-product logit `(Q · K) * 0.25`
      rw [flatRead_lt _ hlt_bh]
      congr 1
      refine finSum_congr fun rHd => ?_
      dsimp only
      rw [hbh_mod, hbh_div, flatRead_lt _ b.isLt, flatRead_lt _ hIdx.isLt]
      congr 1
      · -- Q after RoPE
        rw [hQnorm s hIdx rHd, hCosEq s rHd, hSinEq s rHd]
        congr 1; congr 1
        rw [fitAxis_concatAxis (by omega), fitAxis_concatAxis (by omega)]
        by_cases hr : rHd.val < 8
        · simp only [hr, ↓reduceDIte]
          rw [sliceAxis_eq 8 1 _ ⟨rHd.val, hr⟩ (by omega),
            sliceAxis_eq 8 1 _ ⟨rHd.val, hr⟩ (by omega)]
          rw [hQnorm s hIdx ⟨8 + rHd.val * 1, by omega⟩]
        · simp only [hr, ↓reduceDIte]
          rw [sliceAxis_eq 0 1 _ ⟨rHd.val - 8, by have := rHd.isLt; omega⟩ (by have := rHd.isLt; omega),
            sliceAxis_eq 0 1 _ ⟨rHd.val - 8, by have := rHd.isLt; omega⟩ (by have := rHd.isLt; omega)]
          rw [hQnorm s hIdx ⟨0 + (rHd.val - 8) * 1, by have := rHd.isLt; omega⟩]
      · -- K after RoPE & GQA repeat
        have hhdiv : hIdx.val / 2 < 2 := by have := hIdx.isLt; omega
        have hhmod : hIdx.val % 2 < 2 := by have := hIdx.isLt; omega
        rw [flatRead_lt _ b.isLt, flatRead_lt _ hIdx.isLt]
        rw [flatRead_lt _ hhdiv, flatRead_lt _ hhmod, flatRead_lt _ hhdiv, flatRead_lt _ hhmod]
        let khIdx : Fin 2 := ⟨hIdx.val / 2, hhdiv⟩
        rw [hKnorm kPos' khIdx rHd, hCosEq kPos' rHd, hSinEq kPos' rHd]
        congr 1; congr 1
        rw [fitAxis_concatAxis (by omega), fitAxis_concatAxis (by omega)]
        by_cases hr : rHd.val < 8
        · simp only [hr, ↓reduceDIte]
          rw [sliceAxis_eq 8 1 _ ⟨rHd.val, hr⟩ (by omega),
            sliceAxis_eq 8 1 _ ⟨rHd.val, hr⟩ (by omega)]
          rw [hKnorm kPos' khIdx ⟨8 + rHd.val * 1, by omega⟩]
        · simp only [hr, ↓reduceDIte]
          rw [sliceAxis_eq 0 1 _ ⟨rHd.val - 8, by have := rHd.isLt; omega⟩ (by have := rHd.isLt; omega),
            sliceAxis_eq 0 1 _ ⟨rHd.val - 8, by have := rHd.isLt; omega⟩ (by have := rHd.isLt; omega)]
          rw [hKnorm kPos' khIdx ⟨0 + (rHd.val - 8) * 1, by have := rHd.isLt; omega⟩]
    · intro kPos'
      exact (hmask s kPos').symm
  · -- Match V after GQA repeat
    have hhdiv : hIdx.val / 2 < 2 := by have := hIdx.isLt; omega
    have hhmod : hIdx.val % 2 < 2 := by have := hIdx.isLt; omega
    rw [flatRead_lt _ b.isLt, flatRead_lt _ hIdx.isLt]
    rw [flatRead_lt _ hhdiv, flatRead_lt _ hhmod, flatRead_lt _ hhdiv, flatRead_lt _ hhmod]
    exact hVproj kPos ⟨hIdx.val / 2, hhdiv⟩ dIdx

/-! ## 7. Theorem 6: Full Decoder Layer Equivalence (`Qwen3TransformerBlock` ≡ HF `Qwen3DecoderLayer`) -/

/-- Helper: 2-D `[8, 64]` RMSNorm equivalence (TorchTitan vs HF batch slice `b`). -/
private theorem rmsnorm64_slice_eq
    (w : Fin 64 → ℝ) (xTT : Fin 8 → Fin 64 → ℝ) (xHF : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (b : Fin 2) (hx : ∀ s d, xTT s d = xHF b s d) (s : Fin 8) (d : Fin 64) :
    (xTT s d * rsqrt (finSum (fun r : Fin 64 => (xTT s r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) * w d =
    w d * (xHF b s d * rsqrt (finSum (fun r : Fin 64 => (xHF b s r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) := by
  rw [RealModel.mul_comm _ (w d), hx s d]
  congr 1; congr 1; congr 1; congr 1; congr 1
  exact finSum_congr fun r => by rw [hx s r]

/-- Helper: 2-D `[8, 64]` SwiGLU MLP equivalence (TorchTitan interleaved `w13` vs HF `gate/up`). -/
private theorem mlp_slice_eq
    (w13 : Fin 352 → Fin 64 → ℝ) (wGate wUp : Fin 176 → Fin 64 → ℝ)
    (wDown : Fin 64 → Fin 176 → ℝ)
    (xTT : Fin 8 → Fin 64 → ℝ) (xHF : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (b : Fin 2) (hw13 : W13InterleavedMatch w13 wGate wUp)
    (hx : ∀ s d, xTT s d = xHF b s d) (s : Fin 8) (d : Fin 64) :
    finSum (fun k : Fin 176 =>
      (silu (sliceAxis 0 1 (fun r : Fin 2 =>
          flatRead (fun r' : Fin 352 => finSum (fun c : Fin 64 => xTT s c * w13 r' c))
            (k.val * 2 + r.val)) (0 : Fin 1)) *
        sliceAxis 1 1 (fun r : Fin 2 =>
          flatRead (fun r' : Fin 352 => finSum (fun c : Fin 64 => xTT s c * w13 r' c))
            (k.val * 2 + r.val)) (0 : Fin 1)) * wDown d k) =
    flatRead (fun r : Fin 16 =>
      finSum (fun k : Fin 176 =>
        (silu (flatRead (fun r' : Fin 16 =>
            finSum (fun c : Fin 64 =>
              flatRead (fun r0 : Fin 2 => flatRead (fun r1 : Fin 8 => xHF r0 r1 c) (r'.val % 8)) (r'.val / 8) *
                wGate k c)) ((r.val / 8) * 8 + r.val % 8)) *
          flatRead (fun r' : Fin 16 =>
            finSum (fun c : Fin 64 =>
              flatRead (fun r0 : Fin 2 => flatRead (fun r1 : Fin 8 => xHF r0 r1 c) (r'.val % 8)) (r'.val / 8) *
                wUp k c)) ((r.val / 8) * 8 + r.val % 8)) * wDown d k))
      (b.val * 8 + s.val) := by
  have hlt16 : b.val * 8 + s.val < 16 := by have := b.isLt; have := s.isLt; omega
  have hmod8 : (b.val * 8 + s.val) % 8 = s.val := by have := s.isLt; omega
  have hdiv8 : (b.val * 8 + s.val) / 8 = b.val := by have := s.isLt; omega
  rw [flatRead_lt _ hlt16]
  refine finSum_congr fun k => ?_
  have hlt0 : k.val * 2 < 352 := by have := k.isLt; omega
  have hlt1 : k.val * 2 + 1 < 352 := by have := k.isLt; omega
  dsimp only
  rw [hmod8, hdiv8]
  rw [sliceAxis_eq 0 1 _ (0 : Fin 1) (by dsimp; omega),
    sliceAxis_eq 1 1 _ (0 : Fin 1) (by dsimp; omega)]
  simp only [Fin.val_zero, Nat.zero_mul, Nat.add_zero]
  rw [flatRead_lt _ hlt0, flatRead_lt _ hlt1]
  congr 1; congr 1
  · apply congrArg silu
    rw [flatRead_lt _ hlt16]
    refine finSum_congr fun c => ?_
    dsimp only
    rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt, hx s c, (hw13 k c).1]
  · rw [flatRead_lt _ hlt16]
    refine finSum_congr fun c => ?_
    dsimp only
    rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt, hx s c, (hw13 k c).2]

/-- **Theorem 6 (`tt_qwen3_decoder_layer_eq_hf`):**
    Full TorchTitan `Qwen3TransformerBlock` equals full HF `Qwen3DecoderLayer` on any matching
    batch slice `b : Fin 2`. -/
theorem tt_qwen3_decoder_layer_eq_hf
    (wqkv : Fin 128 → Fin 64 → ℝ) (wo : Fin 64 → Fin 64 → ℝ)
    (qNorm kNorm : Fin 16 → ℝ)
    (w13 : Fin 352 → Fin 64 → ℝ) (wDown : Fin 64 → Fin 176 → ℝ)
    (inNorm postNorm : Fin 64 → ℝ) (ropeCache : Fin 64 → Fin 32 → ℝ)
    (xTT : Fin 8 → Fin 64 → ℝ)
    (wq : Fin 64 → Fin 64 → ℝ) (wk wv : Fin 32 → Fin 64 → ℝ)
    (wGate wUp : Fin 176 → Fin 64 → ℝ)
    (xHF : Fin 2 → Fin 8 → Fin 64 → ℝ)
    (cosHF sinHF : Fin 2 → Fin 8 → Fin 16 → ℝ)
    (maskHF : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    (hwqkv : WqkvGroupInterleavedMatch wqkv wq wk wv)
    (hw13 : W13InterleavedMatch w13 wGate wUp)
    (hcache : RopeCacheBufMatch ropeCache (cosHF b) (sinHF b))
    (hmask : CausalMaskMatch (maskHF b (0 : Fin 1)))
    (hx : ∀ s d, xTT s d = xHF b s d)
    (s : Fin 8) (d : Fin 64) :
    tt_qwen3_decoder_layer wqkv wo qNorm kNorm w13 wDown inNorm postNorm ropeCache xTT s d =
      hf_qwen3_decoder_layer wq wk wv wo qNorm kNorm wGate wUp wDown inNorm postNorm
        xHF cosHF sinHF maskHF b s d := by
  -- Express both decoder layers cleanly as `norm1 → attention → +x → norm2 → mlp → +h_mid`
  let xNormTT : Fin 8 → Fin 64 → ℝ := fun i0 i1 =>
    (xTT i0 i1 * rsqrt (finSum (fun r : Fin 64 => (xTT i0 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) * inNorm i1
  let xNormHF : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 =>
    inNorm i2 * (xHF i0 i1 i2 * rsqrt (finSum (fun r : Fin 64 => (xHF i0 i1 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ)))
  have hNorm1 : ∀ t c, xNormTT t c = xNormHF b t c :=
    fun t c => rmsnorm64_slice_eq inNorm xTT xHF b hx t c
  let hMidTT : Fin 8 → Fin 64 → ℝ := fun i0 i1 =>
    xTT i0 i1 + tt_qwen3_attention wqkv wo qNorm kNorm ropeCache xNormTT i0 i1
  let hMidHF : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 =>
    xHF i0 i1 i2 + hf_qwen3_attention wq wk wv wo qNorm kNorm xNormHF cosHF sinHF maskHF i0 i1 i2
  have hMid : ∀ t c, hMidTT t c = hMidHF b t c := by
    intro t c
    dsimp only [hMidTT, hMidHF]
    rw [hx t c, tt_qwen3_attention_eq_hf wqkv wo qNorm kNorm ropeCache xNormTT
      wq wk wv xNormHF cosHF sinHF maskHF b hwqkv hcache hmask hNorm1 t c]
  let hNorm2TT : Fin 8 → Fin 64 → ℝ := fun i0 i1 =>
    (hMidTT i0 i1 * rsqrt (finSum (fun r : Fin 64 => (hMidTT i0 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) * postNorm i1
  let hNorm2HF : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 =>
    postNorm i2 * (hMidHF i0 i1 i2 * rsqrt (finSum (fun r : Fin 64 => (hMidHF i0 i1 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ)))
  have hNorm2 : ∀ t c, hNorm2TT t c = hNorm2HF b t c :=
    fun t c => rmsnorm64_slice_eq postNorm hMidTT hMidHF b hMid t c
  -- Helper: HF MLP step on any intermediate tensor `y : Fin 2 → Fin 8 → Fin 64 → ℝ`
  have hHF_mlp_step : ∀ (y : Fin 2 → Fin 8 → Fin 64 → ℝ),
      flatRead (fun r : Fin 16 =>
        finSum (fun k : Fin 176 =>
          flatRead (fun r0 : Fin 2 => flatRead (fun r1 : Fin 8 =>
            silu (flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => y a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wGate k c)) (r0.val * 8 + r1.val)) *
            flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => y a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wUp k c)) (r0.val * 8 + r1.val)) (r.val % 8)) (r.val / 8) * wDown d k))
        (b.val * 8 + s.val) =
      flatRead (fun r : Fin 16 =>
        finSum (fun k : Fin 176 =>
          (silu (flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => y a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wGate k c)) ((r.val / 8) * 8 + r.val % 8)) *
            flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => y a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wUp k c)) ((r.val / 8) * 8 + r.val % 8)) * wDown d k))
        (b.val * 8 + s.val) := by
    intro y
    refine congrArg (fun f => flatRead f (b.val * 8 + s.val)) (funext fun r => ?_)
    refine finSum_congr fun k => ?_
    have hr1 : r.val / 8 < 2 := by have := r.isLt; omega
    have hr2 : r.val % 8 < 8 := by have := r.isLt; omega
    rw [flatRead_lt _ hr1, flatRead_lt _ hr2]
  -- Abstract `hMidTT` and `hMidHF` cleanly (each stage is O(1) definitional match!)
  change hMidTT s d +
      finSum (fun k : Fin 176 =>
        (silu (sliceAxis 0 1 (fun r : Fin 2 =>
            flatRead (fun r' : Fin 352 => finSum (fun c : Fin 64 => hNorm2TT s c * w13 r' c))
              (k.val * 2 + r.val)) (0 : Fin 1)) *
          sliceAxis 1 1 (fun r : Fin 2 =>
            flatRead (fun r' : Fin 352 => finSum (fun c : Fin 64 => hNorm2TT s c * w13 r' c))
              (k.val * 2 + r.val)) (0 : Fin 1)) * wDown d k) =
    hMidHF b s d +
      flatRead (fun r : Fin 16 =>
        finSum (fun k : Fin 176 =>
          flatRead (fun r0 : Fin 2 => flatRead (fun r1 : Fin 8 =>
            silu (flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => hNorm2HF a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wGate k c)) (r0.val * 8 + r1.val)) *
            flatRead (fun r' : Fin 16 =>
              finSum (fun c : Fin 64 =>
                flatRead (fun a0 : Fin 2 => flatRead (fun a1 : Fin 8 => hNorm2HF a0 a1 c) (r'.val % 8)) (r'.val / 8) *
                  wUp k c)) (r0.val * 8 + r1.val)) (r.val % 8)) (r.val / 8) * wDown d k))
        (b.val * 8 + s.val)
  rw [hHF_mlp_step hNorm2HF, hMid s d,
    mlp_slice_eq w13 wGate wUp wDown hNorm2TT hNorm2HF b hw13 hNorm2 s d]

/-! ## 8. Theorem 7: Full 2-Layer Model Equivalence (`Qwen3Model` ≡ HF `Qwen3ForCausalLM`) -/

/-- **Theorem 7 (`tt_qwen3_causal_lm_eq_hf`):**
    The full 2-layer TorchTitan `Qwen3Model` (tied embeddings, fused group-interleaved `wqkv`,
    fused interleaved `w13`, precomputed `CosSinRoPE` buffers, `ScaledDotProductInnerAttention`,
    final RMSNorm, tied LM head) computes the **exact same logits** as HF `Qwen3ForCausalLM`
    (`hf_qwen3_causal_lm_exact`) on any matching batch slice `b : Fin 2`! -/
theorem tt_qwen3_causal_lm_eq_hf
    -- TorchTitan weights & buffers
    (tokEmbTT : Fin 256 → Fin 64 → ℝ)
    (wqkv0 : Fin 128 → Fin 64 → ℝ) (wo0 : Fin 64 → Fin 64 → ℝ)
    (qNorm0 kNorm0 : Fin 16 → ℝ)
    (w13_0 : Fin 352 → Fin 64 → ℝ) (wDown0 : Fin 64 → Fin 176 → ℝ)
    (inNorm0 postNorm0 : Fin 64 → ℝ)
    (wqkv1 : Fin 128 → Fin 64 → ℝ) (wo1 : Fin 64 → Fin 64 → ℝ)
    (qNorm1 kNorm1 : Fin 16 → ℝ)
    (w13_1 : Fin 352 → Fin 64 → ℝ) (wDown1 : Fin 64 → Fin 176 → ℝ)
    (inNorm1 postNorm1 : Fin 64 → ℝ)
    (finalNorm : Fin 64 → ℝ) (lmHead : Fin 256 → Fin 64 → ℝ)
    (ropeCache0 ropeCache1 : Fin 64 → Fin 32 → ℝ)
    (tokensTT : Fin 8 → ℤ)
    -- HuggingFace weights & inputs
    (embedHF : Fin 256 → Fin 64 → ℝ)
    (wq0 : Fin 64 → Fin 64 → ℝ) (wk0 wv0 : Fin 32 → Fin 64 → ℝ)
    (wGate0 wUp0 : Fin 176 → Fin 64 → ℝ)
    (wq1 : Fin 64 → Fin 64 → ℝ) (wk1 wv1 : Fin 32 → Fin 64 → ℝ)
    (wGate1 wUp1 : Fin 176 → Fin 64 → ℝ)
    (invFreq origInvFreq : Fin 8 → ℝ)
    (inputIdsHF : Fin 2 → Fin 8 → ℤ)
    (maskHF : Fin 2 → Fin 1 → Fin 8 → Fin 8 → Bool)
    (b : Fin 2)
    -- Alignment hypotheses (matching `Qwen3StateDictAdapter` + `CosSinRoPE` + `is_causal`)
    (hwqkv0 : WqkvGroupInterleavedMatch wqkv0 wq0 wk0 wv0)
    (hw13_0 : W13InterleavedMatch w13_0 wGate0 wUp0)
    (hwqkv1 : WqkvGroupInterleavedMatch wqkv1 wq1 wk1 wv1)
    (hw13_1 : W13InterleavedMatch w13_1 wGate1 wUp1)
    (hrope0 : RopeCacheInvFreqMatch ropeCache0 invFreq)
    (hrope1 : RopeCacheInvFreqMatch ropeCache1 invFreq)
    (hmask : CausalMaskMatch (maskHF b (0 : Fin 1)))
    (htok : ∀ s, tokensTT s = inputIdsHF b s)
    (s : Fin 8) (v : Fin 256) :
    tt_qwen3_causal_lm tokEmbTT wqkv0 wo0 qNorm0 kNorm0 w13_0 wDown0 inNorm0 postNorm0
      wqkv1 wo1 qNorm1 kNorm1 w13_1 wDown1 inNorm1 postNorm1 finalNorm lmHead
      ropeCache0 ropeCache1 tokensTT s v =
    hf_qwen3_causal_lm_exact embedHF wq0 wk0 wv0 wo0 qNorm0 kNorm0 wGate0 wUp0 wDown0 inNorm0 postNorm0
      wq1 wk1 wv1 wo1 qNorm1 kNorm1 wGate1 wUp1 wDown1 inNorm1 postNorm1 finalNorm lmHead
      invFreq origInvFreq inputIdsHF maskHF b s v := by
  -- Define the exact HF dynamic `cos`/`sin` tables computed inside `hf_qwen3_causal_lm_exact`
  let cosHF : Fin 2 → Fin 8 → Fin 16 → ℝ := fun _ i1 i2 =>
    Real.cos (fitAxis (concatAxis
      (fun r1 : Fin 8 => intToReal ((i1.val : ℤ) + (0 : ℤ)) * invFreq r1)
      (fun r2 : Fin 8 => intToReal ((i1.val : ℤ) + (0 : ℤ)) * invFreq r2)) i2) * (1 : ℝ)
  let sinHF : Fin 2 → Fin 8 → Fin 16 → ℝ := fun _ i1 i2 =>
    Real.sin (fitAxis (concatAxis
      (fun r1 : Fin 8 => intToReal ((i1.val : ℤ) + (0 : ℤ)) * invFreq r1)
      (fun r2 : Fin 8 => intToReal ((i1.val : ℤ) + (0 : ℤ)) * invFreq r2)) i2) * (1 : ℝ)
  -- Show `RopeCacheBufMatch` holds for both layers against `cosHF b`, `sinHF b`
  have hcosSin_eq : ∀ (cache : Fin 64 → Fin 32 → ℝ), RopeCacheInvFreqMatch cache invFreq →
      RopeCacheBufMatch cache (cosHF b) (sinHF b) := by
    intro cache hinv t hd
    have hadd0 : (t.val : ℤ) + (0 : ℤ) = (t.val : ℤ) := Int.add_zero _
    have hfit : fitAxis (concatAxis
        (fun r1 : Fin 8 => intToReal ((t.val : ℤ) + (0 : ℤ)) * invFreq r1)
        (fun r2 : Fin 8 => intToReal ((t.val : ℤ) + (0 : ℤ)) * invFreq r2)) hd =
        intToReal (t.val : ℤ) * invFreq ⟨hd.val % 8, Nat.mod_lt hd.val (by omega)⟩ := by
      rw [fitAxis_concatAxis (by omega)]
      by_cases h8 : hd.val < 8
      · simp only [h8, ↓reduceDIte, hadd0]
        have hmod : hd.val % 8 = hd.val := Nat.mod_eq_of_lt h8
        have hfin : (⟨hd.val, h8⟩ : Fin 8) = ⟨hd.val % 8, Nat.mod_lt hd.val (by omega)⟩ :=
          Fin.ext hmod.symm
        rw [hfin]
      · simp only [h8, ↓reduceDIte, hadd0]
        have hmod : hd.val % 8 = hd.val - 8 := by have := hd.isLt; omega
        have hfin : (⟨hd.val - 8, by have := hd.isLt; omega⟩ : Fin 8) =
            ⟨hd.val % 8, Nat.mod_lt hd.val (by omega)⟩ := Fin.ext hmod.symm
        rw [hfin]
    dsimp only [cosHF, sinHF]
    rw [hfit, RealModel.mul_one, RealModel.mul_one]
    exact hinv t hd
  have hcb0 : RopeCacheBufMatch ropeCache0 (cosHF b) (sinHF b) := hcosSin_eq ropeCache0 hrope0
  have hcb1 : RopeCacheBufMatch ropeCache1 (cosHF b) (sinHF b) := hcosSin_eq ropeCache1 hrope1
  -- Step 1: Embedding gather (`t6` in TT vs `t7` in HF)
  let h0TT : Fin 8 → Fin 64 → ℝ := fun i0 i1 =>
    gather1d (fun g0 : Fin 256 => lmHead g0 i1)
      (if decide (tokensTT i0 < (0 : ℤ)) then tokensTT i0 + (256 : ℤ) else tokensTT i0)
  let h0HF : Fin 2 → Fin 8 → Fin 64 → ℝ := fun i0 i1 i2 =>
    gather1d (fun g0 : Fin 256 => lmHead g0 i2)
      (if decide (inputIdsHF i0 i1 < (0 : ℤ)) then inputIdsHF i0 i1 + (256 : ℤ) else inputIdsHF i0 i1)
  have hEmb : ∀ t c, h0TT t c = h0HF b t c := fun t c => by
    dsimp only [h0TT, h0HF]; rw [htok t]
  -- Step 2: Layer 0 (`tt_qwen3_decoder_layer` ≡ `hf_qwen3_decoder_layer`)
  let h1TT : Fin 8 → Fin 64 → ℝ :=
    tt_qwen3_decoder_layer wqkv0 wo0 qNorm0 kNorm0 w13_0 wDown0 inNorm0 postNorm0 ropeCache0 h0TT
  let h1HF : Fin 2 → Fin 8 → Fin 64 → ℝ :=
    hf_qwen3_decoder_layer wq0 wk0 wv0 wo0 qNorm0 kNorm0 wGate0 wUp0 wDown0 inNorm0 postNorm0
      h0HF cosHF sinHF maskHF
  have hL0 : ∀ t c, h1TT t c = h1HF b t c := fun t c =>
    tt_qwen3_decoder_layer_eq_hf wqkv0 wo0 qNorm0 kNorm0 w13_0 wDown0 inNorm0 postNorm0 ropeCache0 h0TT
      wq0 wk0 wv0 wGate0 wUp0 h0HF cosHF sinHF maskHF b hwqkv0 hw13_0 hcb0 hmask hEmb t c
  -- Step 3: Layer 1 (`tt_qwen3_decoder_layer` ≡ `hf_qwen3_decoder_layer`)
  let h2TT : Fin 8 → Fin 64 → ℝ :=
    tt_qwen3_decoder_layer wqkv1 wo1 qNorm1 kNorm1 w13_1 wDown1 inNorm1 postNorm1 ropeCache1 h1TT
  let h2HF : Fin 2 → Fin 8 → Fin 64 → ℝ :=
    hf_qwen3_decoder_layer wq1 wk1 wv1 wo1 qNorm1 kNorm1 wGate1 wUp1 wDown1 inNorm1 postNorm1
      h1HF cosHF sinHF maskHF
  have hL1 : ∀ t c, h2TT t c = h2HF b t c := fun t c =>
    tt_qwen3_decoder_layer_eq_hf wqkv1 wo1 qNorm1 kNorm1 w13_1 wDown1 inNorm1 postNorm1 ropeCache1 h1TT
      wq1 wk1 wv1 wGate1 wUp1 h1HF cosHF sinHF maskHF b hwqkv1 hw13_1 hcb1 hmask hL0 t c
  -- Step 4: Final RMSNorm + tied LM head (`extract_lets; expose_names` factors 2-layer DAG in O(1) depth!)
  have hTT_eq :
      tt_qwen3_causal_lm tokEmbTT wqkv0 wo0 qNorm0 kNorm0 w13_0 wDown0 inNorm0 postNorm0
        wqkv1 wo1 qNorm1 kNorm1 w13_1 wDown1 inNorm1 postNorm1 finalNorm lmHead
        ropeCache0 ropeCache1 tokensTT =
      fun i0 i1 => finSum (fun k : Fin 64 =>
        ((h2TT i0 k * rsqrt (finSum (fun r : Fin 64 => (h2TT i0 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) *
          finalNorm k) * lmHead i1 k) := by
    unfold tt_qwen3_causal_lm
    extract_lets
    expose_names
    have h0 : t6 = h0TT := rfl
    have h1 : t122 = tt_qwen3_decoder_layer wqkv0 wo0 qNorm0 kNorm0 w13_0 wDown0 inNorm0 postNorm0 ropeCache0 t6 := rfl
    have h2 : t238 = tt_qwen3_decoder_layer wqkv1 wo1 qNorm1 kNorm1 w13_1 wDown1 inNorm1 postNorm1 ropeCache1 t122 := rfl
    have h3 : t252 = fun i0 i1 => finSum (fun k : Fin 64 =>
      ((t238 i0 k * rsqrt (finSum (fun r : Fin 64 => (t238 i0 r) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))) *
        finalNorm k) * lmHead i1 k) := rfl
    rw [h3, h2, h1, h0]
  have hHF_eq :
      hf_qwen3_causal_lm_exact embedHF wq0 wk0 wv0 wo0 qNorm0 kNorm0 wGate0 wUp0 wDown0 inNorm0 postNorm0
        wq1 wk1 wv1 wo1 qNorm1 kNorm1 wGate1 wUp1 wDown1 inNorm1 postNorm1 finalNorm lmHead
        invFreq origInvFreq inputIdsHF maskHF =
      fun i0 i1 i2 => flatRead (fun r : Fin 16 =>
        finSum (fun k : Fin 64 =>
          flatRead (fun r0 : Fin 2 =>
            flatRead (fun r1 : Fin 8 =>
              finalNorm k * (h2HF r0 r1 k *
                rsqrt (finSum (fun c : Fin 64 => (h2HF r0 r1 c) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))))
              (r.val % 8)) (r.val / 8) * lmHead i2 k)) (i0.val * 8 + i1.val) := by
    unfold hf_qwen3_causal_lm_exact
    extract_lets
    expose_names
    have h0 : t7 = h0HF := rfl
    have h1 : t149 = hf_qwen3_decoder_layer wq0 wk0 wv0 wo0 qNorm0 kNorm0 wGate0 wUp0 wDown0 inNorm0 postNorm0
        t7 cosHF sinHF maskHF := rfl
    have h2 : t275 = hf_qwen3_decoder_layer wq1 wk1 wv1 wo1 qNorm1 kNorm1 wGate1 wUp1 wDown1 inNorm1 postNorm1
        t149 cosHF sinHF maskHF := rfl
    have h3 : t291 = fun i0 i1 i2 => flatRead (fun r : Fin 16 =>
        finSum (fun k : Fin 64 =>
          flatRead (fun r0 : Fin 2 =>
            flatRead (fun r1 : Fin 8 =>
              finalNorm k * (t275 r0 r1 k *
                rsqrt (finSum (fun c : Fin 64 => (t275 r0 r1 c) ^ 2) / (64 : ℝ) + (1e-06 : ℝ))))
              (r.val % 8)) (r.val / 8) * lmHead i2 k)) (i0.val * 8 + i1.val) := rfl
    rw [h3, h2, h1, h0]
  rw [hTT_eq, hHF_eq]
  dsimp only
  have hlt16 : b.val * 8 + s.val < 16 := by have := b.isLt; have := s.isLt; omega
  have hmod8 : (b.val * 8 + s.val) % 8 = s.val := by have := s.isLt; omega
  have hdiv8 : (b.val * 8 + s.val) / 8 = b.val := by have := s.isLt; omega
  rw [flatRead_lt _ hlt16]
  refine finSum_congr fun k => ?_
  dsimp only
  rw [hmod8, hdiv8, flatRead_lt _ b.isLt, flatRead_lt _ s.isLt]
  congr 1
  exact rmsnorm64_slice_eq finalNorm h2TT h2HF b hL1 s k

end

/-! ## 9. Axiom Audit -/

#print axioms tt_qwen3_rmsnorm_eq_hf
#print axioms tt_qwen3_rmsnorm_head_eq_hf
#print axioms tt_qwen3_mlp_eq_hf
#print axioms tt_qwen3_apply_rope_eq_hf
#print axioms tt_qwen3_attention_eq_hf
#print axioms tt_qwen3_decoder_layer_eq_hf
#print axioms tt_qwen3_causal_lm_eq_hf

end TorchTitanProofs.Qwen3Equiv
