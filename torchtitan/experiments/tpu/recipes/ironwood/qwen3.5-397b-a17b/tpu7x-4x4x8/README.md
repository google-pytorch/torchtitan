# Qwen3.5-397B-A17B with expert parallelism on TPU7x 4x4x8

This recipe runs a Qwen3.5-397B-A17B (60 layers, 512 routed experts, top-10)
4K-context pretraining benchmark with expert parallelism (EP) on 256 TPU cores
(128 chips, 32 hosts): `qwen35_moe_397b_4k_ep16_benchmark` in
`torchtitan/experiments/tpu/qwen3_5/config_registry.py`. See the TPU
[README](../../../../README.md) for Cluster Toolkit (`gcluster`) installation
and cluster setup, and the
[2x4x4 recipe](../tpu7x-2x4x4/README.md) for the shared 397B-A17B EP baseline.
This is the reported 397B-A17B benchmark; the 2x4x4 recipe (8K, EP = 8, 32
chips) is the quick A/B bench for EP and MoE changes.

## Settings

- **Pure BF16 with ZeRO-2:** BF16 parameters, gradients and AdamW state, with
  `fsdp_reshard_after_forward = "never"`.
- **8,192 tokens per rank:** 2 sequences of 4,096 tokens
  (`max_context_length = 4096`).
- **Dropless EP = 16 with Ring-of-Experts:** `ep_transport = "ring_of_experts"`
  and `ep_capacity_factor = None` in **8 token chunks** of 1,024 tokens
  (worst-case `16 * 1,024 * 10 = 163,840` rows per chunk, zero dropped tokens).
- **Reduce block size 1792** (`tpu_config.ep_roe_reduce_block_size`, set by
  the config): `2 * 896` (`14 * 128`) vs. the 896 default, which halves the
  block count in `ragged_gather_reduce_tc` while staying under TPU7x's 64 MiB
  VMEM ceiling at `D = 4096` BF16.
- **Saved regions:** `compile.save_regions = ("attention.inner_attention",
  "moe.roe_routing")`.
- **Graph split & scheduling:** 1 forward/backward layer per executable with
  `fsdp_pipeline` (`pipeline_kinds = ("rs",)`),
  `forward_prefetch_parameter_gathers = True`, and
  `xla_latency_hiding_scheduler_rerun = 2`.
- **Tokamax Splash Attention:** all 16 query heads per KV head stacked, fused
  backward kernel, `sa_block_q = 128`, KV/dKV blocks `1024`.

## Measured numbers

Measured dropless on TPU7x 4x4x8 (128 chips, 256 ranks): **10.55% MFU**,
**7.06 s/step**, **94.42 GiB HBM** (recovering full dropless EP 16 throughput
requires bounded-capacity overflow chunking).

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
    --training.steps=20"
```
