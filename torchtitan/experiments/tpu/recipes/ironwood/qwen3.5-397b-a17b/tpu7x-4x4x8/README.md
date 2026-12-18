# Qwen3.5-397B-A17B with expert parallelism on TPU7x 4x4x8

This recipe runs a Qwen3.5-397B-A17B (60 layers, 512 routed experts, top-10)
4K-context pretraining benchmark with expert parallelism (EP) on 256 TPU cores
(128 chips, 32 hosts): `qwen35_moe_397b_4k_ep16_benchmark` in
`torchtitan/experiments/tpu/qwen3_5/config_registry.py`. See the TPU
[README](../../../../README.md) for Cluster Toolkit (`gcluster`) installation
and cluster setup, and the
[2x4x4 recipe](../tpu7x-2x4x4/README.md) for the shared 397B-A17B EP baseline.

## Settings

- **Pure BF16:** BF16 parameters, gradients and AdamW state (in-graph fused
  AdamW), with `fsdp_reshard_after_forward = "always"`.
- **8,192 tokens per rank:** 2 sequences of 4,096 tokens
  (`max_context_length = 4096`), 16,384 tokens per chip.
- **Periodic layer scan:** each layer's output, Splash attention outputs, and
  GatedDeltaNet input projections saved (`compile.save_regions =
  ("layer_output", "attention.inner_attention", "gated_delta.in_proj")`),
  Dual-SparseCore collective pinning (`compile.dual_sc_collectives`: EP on SC0,
  FSDP on SC1 with auto FSDP group sizes and outer row-major layout pins), and
  small scan all-gathers and reduce-scatters bucketed (16 MiB inputs/outputs,
  64 MiB buckets). On 128+ chips with `TT_FUSED_GDN=1`, swapping
  `gated_delta.in_proj` for `gated_delta.core` trades +32 GiB HBM for another
  ~30 ms/step.
- **EP = 16 with Ring-of-Experts, capacity factor 1.05, balanced routing:**
  every token's top-k experts are assigned round-robin, so no route is
  dropped (the closest TorchTitan setting to MaxText's synthetic routing; for
  framework comparisons, not for training). One 8,192-token chunk per rank
  through the 2-microbatch SparseCore || TensorCore MoE pipeline
  (`TT_SCAN_MOE_PIPELINE=3`, `TT_SCAN_MOE_PIPELINE_BARRIERS=2`).
- **Kernels:** `gmm_v2` / `tgmm_v2` experts with fused `w13`
  (`use_fused_w13 = True`), and the fused Conv1D + GatedDeltaNet kernel with
  its Pallas causal-conv1d backward (`TT_FUSED_GDN=1`,
  `TT_FUSED_GDN_PALLAS_CONV_BWD=1`). The fused GDN kernel needs
  `gdn_decoupled_conv1d`; launch with `TT_FUSED_GDN=0` to use Tokamax's
  GatedDeltaNet instead.
- **Expert all-gather anchoring off**
  (`compile.scan_expert_all_gathers_under_attn = False`): anchoring under all
  3 GatedDeltaNet + 1 Splash layers per scan period adds ~100 ms/step on 397B.
- **MaxText's SparseCore collective flags**, without the SparseCore
  gather/scatter/sort offload settings, with the latency-hiding layer
  scheduler off (`xla_tpu_enable_latency_hiding_layer_scheduler`, 2% faster
  at the same losses), and with
  `xla_tpu_sparse_core_reduce_scatter_offload_min_size_in_bytes = 65536` (so
  128 KiB per-rank dense gradient shards at 256 chips / 512 ranks stay
  offloaded to SparseCore instead of falling back to synchronous TensorCore
  reduce-scatters, saving ~300 ms/step at 256 chips and neutral at 128 chips).
- **Tokamax Splash Attention:** all 16 query heads per KV head stacked, fused
  backward kernel, `sa_block_q = 128`, KV/dKV blocks `1024`.

The `TT_*` settings are applied as defaults when the config is built; values
set in the launch environment win.

## Measured numbers

Measured on TPU7x 4x4x8 (128 chips, 256 ranks), median of steps 10-20 of a
22-step run on `main`:

- **Default recipe (Dual-SC + `gated_delta.in_proj`):** **3.000 s/step**,
  **5,461 tokens/s/chip**, **24.85% MFU**, **59.1 GiB HBM** (`45.4 GiB` /
  `24.80% MFU` without `gated_delta.in_proj`; `3.170 s/step` / `23.51% MFU`
  with Dual-SC off).
- **Swapping `gated_delta.in_proj` for `gated_delta.core`:** **2.970 s/step**,
  **5,516 tokens/s/chip**, **25.09% MFU**, **91.3 GiB HBM** (requires
  `TT_FUSED_GDN=1`).
- **Real router (`--debug.no_moe_force_load_balance`, CF 1.05, without
  `gated_delta.in_proj`):** **3.180 s/step**, **5,152 tokens/s/chip**,
  **23.45% MFU**, **45.8 GiB HBM**.

`qwen35_moe_397b_4k_ep16_dropless_benchmark` keeps the previous dropless
graph-split setup (real router, no capacity factor, 8 token chunks): 10.55%
MFU, 7.06 s/step, 94.42 GiB HBM.

## Training command

```bash
export PROJECT_ID=YOUR_PROJECT_ID
export ZONE=YOUR_ZONE
export CLUSTER_NAME=YOUR_CLUSTER_NAME
export WORKLOAD_IMAGE=YOUR_TORCHTITAN_IMAGE
export WORKLOAD_NAME="qwen35-397b-4k-ep16-$(date +%H%M%S)"

gcluster job submit \
  --name "$WORKLOAD_NAME" \
  --cluster "$CLUSTER_NAME" \
  --compute-type tpu7x \
  --topology 4x4x8 \
  --num-slices 1 \
  --location "$ZONE" \
  --project "$PROJECT_ID" \
  --image "$WORKLOAD_IMAGE" \
  --gke-disable-parallel-containers \
  --env="PYTHONUNBUFFERED=1" \
  --env="WORKERS_0_HOSTNAME=${WORKLOAD_NAME}-main-job-0-0.${WORKLOAD_NAME}" \
  --command "torchrun \
    --nnodes=32 \
    --nproc_per_node=8 \
    --rdzv_backend=static \
    --rdzv_endpoint=\$WORKERS_0_HOSTNAME:29501 \
    --node_rank=\$TPU_WORKER_ID \
    -m torchtitan.experiments.tpu.train \
    --module=torchtitan.experiments.tpu.qwen3_5 \
    --config=qwen35_moe_397b_4k_ep16_benchmark \
    --training.steps=22"
```
