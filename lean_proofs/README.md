# `lean_proofs`: Formal Forward & Backward Equivalence of TorchTitan TPU Models with HuggingFace

Standalone Lean 4 (`v4.36.0`) proof package verifying that unmodified TorchTitan TPU PyTorch models
and custom `torch.autograd.Function` backward passes compute the exact same math as HuggingFace
Transformers (`transformers.models.qwen3`, `transformers.models.qwen3_5_moe`, and
`transformers.models.llama`) under TorchTitan's `StateDictAdapter` weight mappings.

## Key Properties

- **Zero external Lean dependencies (`lakefile.toml` has no `[[require]]`):** no Mathlib cache,
  no TPU hardware, and ~24–28s clean build on a bare `leanprover/lean4:v4.36.0` CPU toolchain.
- **Polymorphic over `[RealModel ℝ]`:** every theorem holds over exact real numbers (`ℝ`), and
  `trivialRealModelWitness : RealModel Int` (`TorchTitanProofs/Prelude.lean`) proves the typeclass
  axioms are consistent.
- **Verbatim translated model definitions:** both TorchTitan and HuggingFace Lean definitions are
  generated deterministically from unmodified PyTorch modules and cross-checked numerically against
  live PyTorch eager execution:
  - Full 2-layer TorchTitan `Qwen3Model` vs HF `Qwen3ForCausalLM`: `max_abs_err = 1.788e-07`
  - TorchTitan TPU `TpuGatedDeltaKernel(chunk=4)` vs HF `torch_recurrent_gated_delta_rule`: `max_abs_err = 4.470e-08`
  - Full 2-layer TorchTitan TPU `Llama3Model` (`TpuRealArithmeticComplexRoPE`) vs HF `LlamaForCausalLM`: `max_abs_err = 2.384e-07` (real-cache view bit-identical: `0.000e+00`)

## Verified Theorems (25 Total, Zero `sorry`, Standard Lean Axioms Only)

### 1. TorchTitan Qwen3 (`TorchTitanProofs/Qwen3Equiv.lean` — 7 Theorems)

| # | Theorem | What It Proves |
|---|---|---|
| 1 | `tt_qwen3_rmsnorm_eq_hf` | Hidden-dim RMSNorm (symbolic `B, S`, `D=64`) |
| 2 | `tt_qwen3_rmsnorm_head_eq_hf` | Per-head QK RMSNorm (symbolic `B, S`, `H=4, HD=16`) |
| 3 | `tt_qwen3_mlp_eq_hf` | Interleaved fused `w13_weight` SwiGLU MLP ≡ HF separate `gate_proj, up_proj` (symbolic `B, S`) |
| 4 | `tt_qwen3_apply_rope_eq_hf` | Packed `CosSinRoPE` cache (`[64, 32]`) ≡ HF `cos, sin` RoPE |
| 5 | `tt_qwen3_attention_eq_hf` | Group-interleaved fused `wqkv_weight` + QK-norm + `CosSinRoPE` + SDPA GQA causal ≡ HF `Qwen3Attention` |
| 6 | `tt_qwen3_decoder_layer_eq_hf` | Full `Qwen3TransformerBlock` ≡ HF `Qwen3DecoderLayer` |
| 7 | `tt_qwen3_causal_lm_eq_hf` | **Full 2-layer `Qwen3Model` (tied embeddings) ≡ HF `Qwen3ForCausalLM`** |

### 2. TorchTitan TPU Qwen3.5 MoE + GDN (`Qwen35Equiv.lean` & `Qwen35GDNEquiv.lean` — 8 Theorems)

| # | Theorem | What It Proves |
|---|---|---|
| 8 | `tt_qwen35_rmsnorm_offset_eq_hf` | `OffsetRMSNorm` `(1 + w) * norm(x)` ≡ HF `Qwen3_5MoeRMSNorm` (symbolic `B, S`) |
| 9 | `tt_qwen35_rmsnorm_gated_eq_hf` | `TpuRMSNormGated` ≡ HF `Qwen3_5MoeRMSNormGated` (symbolic `B, S`) |
| 10 | `tt_qwen35_shared_expert_eq_hf` | `SigmoidGatedFeedForward` (interleaved `w13` + sigmoid gate) ≡ HF shared expert (symbolic `B, S`) |
| 11 | `tt_qwen35_causal_conv1d_eq_hf` | TPU shifted-slice `_causal_conv` (`[B,S,C]`, zero left-pad + 4 slices) + `silu` ≡ HF `F.conv1d` (`[B,C,S]`) + `silu` |
| 12 | `tt_qwen35_gated_attention_eq_hf` | `TpuQwen35Attention` (interleaved Q+gate `wq`, `OffsetRMSNorm` QK-norm, partial RoPE `rot=4`, SDPA GQA causal, output sigmoid gate, `wo`) ≡ HF `Qwen3_5MoeAttention` |
| 13 | `tt_qwen35_gdn_gates_eq_hf` | GDN gates `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)` (symbolic `B, S`) |
| 14 | `tt_qwen35_topk_router_eq_hf` | `TpuTokenChoiceTopKRouter` (`route_norm_epsilon = 0`) ≡ HF `Qwen3_5MoeTopKRouter` (explicitly surfacing TorchTitan's default `1e-20` denominator stabilizer vs HF `0`) |
| 15 | `tt_qwen35_gdn_chunked_eq_hf` | **Unmodified TPU `TpuGatedDeltaKernel` (`chunked_gated_delta` with `cumsum`, causal `exp`, `torch.linalg.solve_triangular` UT/WY transform) ≡ HF `torch_recurrent_gated_delta_rule`** |

### 3. TorchTitan TPU Llama 3 (`TorchTitanProofs/Llama3Equiv.lean` — 4 Theorems)

| # | Theorem | What It Proves |
|---|---|---|
| 16 | `tt_llama3_apply_rope_eq_hf` | TPU `TpuRealArithmeticComplexRoPE` (interleaved `(2j, 2j+1)` real-arithmetic complex multiply) ≡ HF half-split `rotate_half` RoPE under `Llama3StateDictAdapter._permute` |
| 17 | `tt_llama3_attention_eq_hf` | Group-interleaved fused `wqkv` + `_permute` Q/K weights + `TpuRealArithmeticComplexRoPE` + dot-product permutation invariance (`finSum_16_interleave`) + SDPA GQA causal (`rsqrt 16 = 0.25`) + `wo` ≡ HF `LlamaAttention` |
| 18 | `tt_llama3_decoder_layer_eq_hf` | Full `Llama3TransformerBlock` (`RMSNorm(eps=1e-5)` + `GQAttention` + interleaved `w13` SwiGLU) ≡ HF `LlamaDecoderLayer` |
| 19 | `tt_llama3_causal_lm_eq_hf` | **Full 2-layer `Llama3Model` (untied `lm_head` + `TpuRealArithmeticComplexRoPE`) ≡ HF `LlamaForCausalLM`** |

### 4. TorchTitan TPU Backward Passes & Custom Autograd (`TorchTitanProofs/BackwardEquiv.lean` — 6 Theorems)

| # | Theorem | What It Proves |
|---|---|---|
| 20 | `tt_router_gate_linear_bwd_eq_hf` | Hand-written `_RouterGateLinearFunction.backward` (`models/common/linear.py`) ≡ HF `F.linear` autograd backward (`(dx, dw)`) |
| 21 | `tt_distinct_row_gather_bwd_eq_hf` | Hand-written TPU `_DistinctRowGather.backward` (`experiments/tpu/components/router.py` scatter-free VPU one-hot `where` masks) ≡ HF/PyTorch `gather` `scatter_add` backward under `0 ≤ idx < 8` (surfacing the non-negative index precondition where TPU omits negative-index wrapping; holds even with duplicate indices) |
| 22 | `tt_llama3_rope_bwd_eq_hf` | TPU `TpuRealArithmeticComplexRoPE` interleaved `(2j, 2j+1)` backward ≡ HF half-split `rotate_half` backward under `Llama3StateDictAdapter._permute` |
| 23 | `tt_rmsnorm_offset_bwd_eq_hf` | TorchTitan Qwen3.5 `OffsetRMSNorm` backward ≡ HF `Qwen3_5MoeRMSNorm` backward (`(dx, dw)`) |
| 24 | `tt_causal_conv_silu_bwd_eq_hf` | Hand-written TPU shifted-slice `_CausalConvSilu.backward` (`experiments/tpu/qwen3_5/gated_delta.py` end-padded `dx`/`dw` slices + `silu_backward`) ≡ exact analytical HF `F.silu(F.conv1d)` VJP |
| 25 | `tt_causal_conv_silu_bwd_adjoint` | **Zero-Mathlib bilinear adjoint (linear VJP) theorem:** `⟨dy_silu, causalConv(x, w)⟩ = ⟨dx, x⟩` and `= ⟨dw, w⟩` directly from ring algebra |

## Running Verification (3-Mode Rollout)

Verification is controlled by `TORCHTITAN_LEAN_MODE` (default `off`):

| Mode | Behavior | Exit Code on Failure |
|---|---|---|
| `off` *(default)* | Skips Lean verification immediately (safe for standard CPU/TPU CI without Lean installed) | `0` |
| `advisory` | Runs `lake build`, source-level `sorry`/`admit`/`axiom` audit, and kernel `#print axioms` check; prints full report | `0` *(report-only, non-blocking)* |
| `gate` | Runs the exact same build and audits | `1` *(blocking)* |

```bash
# Default off mode (skips immediately)
python3 lean_proofs/verify.py

# Advisory mode (runs full proof + axiom audit, always exits 0)
TORCHTITAN_LEAN_MODE=advisory python3 lean_proofs/verify.py

# Gate mode (exits non-zero on any build, sorry, or axiom failure)
TORCHTITAN_LEAN_MODE=gate python3 lean_proofs/verify.py --clean

# Optional pytest wrapper (auto-skips when TORCHTITAN_LEAN_MODE=off)
TORCHTITAN_LEAN_MODE=gate pytest -v tests/unit_tests/cpu/test_lean_verify.py
```

## Check vs. Regenerate Boundary

This package separates **checking proofs** from **regenerating model definitions**:

1. **Checking proofs (100% self-contained in GitHub CI):**
   - Requires only a bare CPU Lean 4 toolchain matching `lean_proofs/lean-toolchain` (`v4.36.0`) and Python 3 stdlib.
   - Runs in `.github/workflows/lean-verify.yml` only on PRs touching model files or `lean_proofs/**` (~28s clean build, ~1s warm axiom audit).
   - Verifies all `*Defs.lean` and `*Equiv.lean` files compile with zero `sorry`, zero custom axioms, and standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) only.
2. **Regenerating Lean1 (HuggingFace) / Lean2 (TorchTitan) definitions (external translator hook):**
   - `*Defs.lean` and `Hf*Defs.lean` are emitted by a deterministic PyTorch-to-Lean translator (`mylean/torch`) when onboarding a new model family or updating a model's forward or backward math.
   - Translator contract for plugging in any compatible PyTorch-to-Lean exporter:
     - **Inputs:** unmodified HuggingFace reference module (`Lean1`) and unmodified TorchTitan module (`Lean2`) at a shared tiny config with matching `StateDictAdapter` weights.
     - **Outputs:** deterministic curried `Fin`-indexed Lean 4 definitions targeting `TorchTitanProofs.Prelude` (`[RealModel ℝ]`), accompanied by a live PyTorch eager differential check (`max_abs_err <= 1e-6`).
     - **Verification handoff:** once updated `*Defs.lean` / `*Equiv.lean` files are written into `lean_proofs/TorchTitanProofs/`, run `TORCHTITAN_LEAN_MODE=gate python3 lean_proofs/verify.py --clean`.
