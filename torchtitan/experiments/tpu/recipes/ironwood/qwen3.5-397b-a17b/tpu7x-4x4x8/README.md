# Qwen3.5-397B-A17B with expert parallelism on TPU7x (4x4x8 / 4x8x8)

This directory covers the Qwen3.5-397B-A17B (60 layers, 512 routed experts,
top-10) 4K-context pretraining benchmarks with expert parallelism (EP = 16,
Ring-of-Experts, 16,384 tokens/chip) on TPU7x 4x4x8 (128 chips, 256 ranks) and
4x8x8 (256 chips, 512 ranks).

All recipes live in `torchtitan/experiments/tpu/qwen3_5/config_registry.py`.

## Recipes

| Recipe | Mode | MoE kernels | Routing |
|---|---|---|---|
| `qwen35_moe_397b_4k_ep16_benchmark` | BF16 scan (#344) | `gmm_v2` / `tgmm_v2` | Forced balance, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_fp8_moe_attn_benchmark` | Pure-OSS `fp8_moe_attn` | Tokamax FP8 `gmm_v2` (#368) | Forced balance, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_fp8_all_benchmark` | Pure-OSS `fp8_all` | Tokamax FP8 `gmm_v2` (#368) | Forced balance, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_fp8_lineage_moe_attn_benchmark` | `fp8_moe_attn` (recommended training) | Fused FP8 `gmmv2` bridge (#418) | Forced balance, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_fp8_lineage_moe_attn_router_benchmark` | `fp8_moe_attn` (real router) | Fused FP8 `gmmv2` bridge (#418) | Real router, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_fp8_lineage_all_benchmark` | `fp8_all` (champion) | Fused FP8 `gmmv2` bridge (#418) | Forced balance, CF 1.05 |
| `qwen35_moe_397b_4k_ep16_dropless_benchmark` | BF16 graph-split dropless | Paired GMM | Real router, dropless |

## Key FP8 stack settings

- **Periodic layer scan + selective remat:** `save_regions=("layer_output", "attention.inner_attention", "gated_delta.core")` (+ `"gated_delta.in_proj"` in `fp8_moe_attn`; dropped in `fp8_all` where GDN `in_proj_*` are `TpuFp8Linear`).
- **FP8-aware Dual-SparseCore pinning (#355 + #415):** EP on SC0 (`core_id=0`), FSDP on SC1 (`core_id=1`), `fsdp_group_sizes_auto=True`, `only_bf16=False`, `pin_ops=("ag", "ep_rs", "efsdp_rs")`, `layout_pin="outer"`, `TT_DUAL_SC_LAYOUT_PIN_FP8=1`.
- **2-microbatch MoE pipeline + Wave 10 (#297, #413):** `TT_SCAN_MOE_PIPELINE=3`, `TT_SCAN_MOE_PIPELINE_BARRIERS=2`, `TT_SCAN_MOE_STAGE4_ORDER=moe_first`, `TT_SCAN_MOE_DEFER_PREQB=1`, `TT_SCAN_MOE_STAGE4_BARRIER=0`, `scan_expert_all_gathers_under_attn[_bwd]=True`.
- **Scan reduce-scatter dense bucketing (#452):** `scan_bucket_reduce_scatter_dense_max_chunk_elems=16384` (−40 ms vs bucketing off at 256c, 0 extra HBM).
- **256c + 128c XLA flag tuning:** `xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes=65536` (−300 ms at 256c; neutral at 128c) and `xla_tpu_enable_ici_rs_pipelining` **omitted** (enabling it regresses 397B by +110 ms at 128c / +140 ms at 256c).
- **Wrapper-only external MoE bridge (#418):** strictly wrapper-only (zero internal kernel files included); `TT_LINEAGE_MOE_397B_TILES=1` selects the `(D=4096, F=1024)` TPU7x tiles.

## Measured numbers (16,384 tokens/chip, 4K context, EP = 16)

| Config | Chips | Med s/step | tok/s/chip | MFU | Peak HBM |
|---|---:|---:|---:|---:|---:|
| BF16 scan standalone (`#344`) | 128 | 3.170 s | 5,168 | 23.51% | 45.37 GiB |
| BF16 scan + Dual-SC (`#355`) | 128 | 3.000 s | 5,461 | 24.80% | 45.36 GiB |
| Pure-OSS `fp8_moe_attn` | 256 | 2.550 s | 6,425 | 29.18% | 84.74 GiB |
| Pure-OSS `fp8_all` | 256 | 2.500 s | 6,554 | 29.81% | 75.98 GiB |
| Lineage `fp8_moe_attn` (real router, CF 1.05) | 256 | 2.480 s | 6,606 | 30.03% | 84.08 GiB |
| Lineage `fp8_moe_attn` (forced balance) | 256 | 2.390 s | 6,855 | 31.23% | 89.21 GiB |
| **Lineage `fp8_all` (champion, 128c)** | **128** | **2.340 s** | **7,002** | **31.80%** | **86.35 GiB** |
| **Lineage `fp8_all` (champion, 256c)** | **256** | **2.340 s** | **7,002** | **31.78%** | **76.28 GiB** |

## Training command

```bash
export PROJECT_ID=YOUR_PROJECT_ID
export ZONE=YOUR_ZONE
export CLUSTER_NAME=YOUR_CLUSTER_NAME
export WORKLOAD_IMAGE=YOUR_TORCHTITAN_IMAGE
export WORKLOAD_NAME="qwen35-397b-4k-fp8-$(date +%H%M%S)"

gcluster job submit \
  --name "$WORKLOAD_NAME" \
  --cluster "$CLUSTER_NAME" \
  --compute-type tpu7x \
  --topology 4x8x8 \
  --num-slices 1 \
  --location "$ZONE" \
  --project "$PROJECT_ID" \
  --image "$WORKLOAD_IMAGE" \
  --gke-disable-parallel-containers \
  --env="PYTHONUNBUFFERED=1" \
  --env="WORKERS_0_HOSTNAME=${WORKLOAD_NAME}-main-job-0-0.${WORKLOAD_NAME}" \
  --command "torchrun \
    --nnodes=64 \
    --nproc_per_node=8 \
    --rdzv_backend=static \
    --rdzv_endpoint=\$WORKERS_0_HOSTNAME:29501 \
    --node_rank=\$TPU_WORKER_ID \
    -m torchtitan.experiments.tpu.train \
    --module=torchtitan.experiments.tpu.qwen3_5 \
    --config=qwen35_moe_397b_4k_ep16_fp8_lineage_all_benchmark \
    --training.steps=22"
```
