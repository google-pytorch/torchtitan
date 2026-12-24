"""MaxLean's fused Qwen3 attention-block kernels (Pallas, TPU), for Qwen3-235B-A22B.

The `gen_*.py` modules are Lean-rendered Pallas kernels, printed by MaxLean's `maxlean-pallas emit` at
maxlean commit 552623bb (branch docs-attn, PR #120: per-token RoPE tables for packed documents), copied
verbatim. Each file's first lines give its emit command; to change a shape or an option, re-emit and
replace the file whole. They do not import maxlean. MaxLean's docs/qwen3-pallas.md describes them;
`attention_block.py` wires them into torchtitan (opt-in, `--qwen3.use_fused_attn_in` and
`--qwen3.use_fused_attn_out`).

| module | MaxLean kernel | computes |
|---|---|---|
| gen_attn_in | attn_in ... ns vals rt | RMSNorm(x) -> q, k, v projections -> per-head q / k RMSNorm -> RoPE, written head-major [B, H, S, D]; also the pre-norm q, k |
| gen_attn_bwd_q | attn_bwd ... rt qonly | RoPE adjoint and the q norm's backward: dq [T, H*D], d q_norm.weight |
| gen_attn_bwd_kv | attn_bwd ... rt kvonly | the same for k, dv, then dh1 = dq Wq^T + dk Wk^T + dv Wv^T through the input RMSNorm's backward: dx, d attention_norm.weight, d k_norm.weight |
| gen_wgrad_norm_q / _kv | wgrad norm | dWq, [dWk, dWv] = RMSNorm(x)^T [dq | dk, dv], the norm rebuilt in the kernel |
| gen_attn_out | attn_out ... ns res | x + o Wo, o head-major |
| gen_attn_out_bwd | attn_out_bwd ... split | dO = dx2 Wo^T, head-major |
| gen_wgrad_heads | wgrad plain ... hm=64 | dWo = o^T dx2, o head-major |

The tiles (tm, hg, dc) are the ones MaxLean's render chose for this shape on TPU7x (64 MiB of VMEM a core),
the same kernels as MaxLean's Qwen3-235B run 32 (`maxlean-pallas check` lines of its train log), except
that attn_in / attn_bwd q-part are the variants without `qs=` (torchtitan's attention scales q itself) and
the attn_bwd kv part is the one without `res` (autograd adds the residual gradient).
"""
