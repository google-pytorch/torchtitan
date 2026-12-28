# Qwen3.5-397B-A17B with expert parallelism on TPU7x 4x4x8

This recipe runs a Qwen3.5-397B-A17B (60 layers, 512 routed experts, top-10)
4K-context pretraining benchmark with expert parallelism (EP) on 256 TPU cores
(128 chips, 32 hosts): `qwen35_moe_397b_4k_ep16_benchmark` in
`torchtitan/experiments/tpu/qwen3_5/config_registry.py`. See the TPU
[README](../../../../README.md) for Cluster Toolkit (`gcluster`) installation
and cluster setup, and the
[2x4x4 recipe](../tpu7x-2x4x4/README.md) for the shared 397B-A17B EP baseline.

`qwen35_moe_397b_4k_ep16_router_benchmark` is the same recipe with the real
(learned) router.

## Depends on

The recipe enables the best pure-BF16 stack measured so far. Most of it is on
`main`; it also needs these open PRs:

| PR | What it adds |
|---|---|
| #486 | `compile.scan_backward_drop_pipeline_ties`: drops the MoE pipeline's recomputed forward ties from the backward scan body (-135 ms/step on 256 chips). |
| #439 | `compile.small_param_grad_bucket_max_input_bytes`: defers small parameter-gradient reductions to one all-reduce (-15 ms/step, same losses). |
| #500 (direct-3D GMM and pre-all-gather 3D repack parts) | `TT_BF16_DIRECT_3D_GMM`, `TT_BF16_PRE_AG_3D_LAYOUT`: BF16 Ring-of-Experts GMMs that write the 3D token layout directly, and the token repack before the EP all-gather. |

On `main` already: max-async-overlap (#410), BF16 Ring-of-Experts fused
backward gather (#478/#479), `gated_delta.core` save region (#361), dW13
`tgmm_v2` partial sum (#362), dense reduce-scatter bucket (#452), sorted RoE
row scales (#364), and the VPU router score select (#365).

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
  64 MiB buckets). On slices with HBM to spare (`TT_FUSED_GDN=1`), swapping
  `gated_delta.in_proj` for `gated_delta.core` saves the GatedDeltaNet core's
  recompute (see below).
- **EP = 16 with Ring-of-Experts, capacity factor 1.05, balanced routing:**
  `TpuRoundRobinTokenChoiceTopKRouter` assigns every token's top-k experts
  round-robin, so no route is dropped (the closest TorchTitan setting to
  MaxText's synthetic routing; for framework comparisons, not for training).
  One 8,192-token chunk per rank through the 2-microbatch SparseCore ||
  TensorCore MoE pipeline (`TT_SCAN_MOE_PIPELINE=3`,
  `TT_SCAN_MOE_PIPELINE_BARRIERS=2`).
- **Router scores selected on the VPU**
  (`tpu_config.ep_router_vpu_gather = True`): with
  `xla_tpu_offload_gather_to_sparsecore` dropped (below), libtpu offloads a
  plain `Tensor.gather` of the router scores to SparseCore, where it blocks the
  EP collectives. The TPU router selects them with one-hot masks instead.
- **Kernels:** `gmm_v2` / `tgmm_v2` experts with fused `w13`
  (`use_fused_w13 = True`), and the fused Conv1D + GatedDeltaNet kernel with
  its Pallas causal-conv1d backward (`TT_FUSED_GDN=1`,
  `TT_FUSED_GDN_PALLAS_CONV_BWD=1`). The fused GDN kernel needs
  `gdn_decoupled_conv1d`; launch with `TT_FUSED_GDN=0` to use Tokamax's
  GatedDeltaNet instead. BF16 Ring-of-Experts fused combine + backward gather
  (`tpu_config.ep_roe_bf16_fused_bwd_gather = True`), plus direct-3D GMM
  output and the pre-all-gather 3D token repack (`TT_BF16_DIRECT_3D_GMM=1`,
  `TT_BF16_PRE_AG_3D_LAYOUT=1`, #500). Ring-of-Experts row scales carried
  through the routing sort (`tpu_config.ep_roe_sorted_row_scales = True`).
- **Backward scan scheduling:** the MoE pipeline's recomputed forward ties
  dropped from the backward scan body
  (`compile.scan_backward_drop_pipeline_ties = True`, #486; the gather-input
  fence stays off).
- **Gradient reductions:** cross-microbatch dW13 adds folded into
  `tgmm_v2(partial_sum=...)` (`compile.fuse_tgmm_v2_dw_accum = True`), tiny
  per-rank reduce-scatter chunks sent to one dense all-reduce
  (`compile.scan_bucket_reduce_scatter_dense_max_chunk_elems = 16384`), and
  parameter-gradient reductions of up to 256 KiB deferred to one all-reduce
  (`compile.small_param_grad_bucket_max_input_bytes = 262144`, #439).
  `fsdp_min_param_bytes` stays off: it changes the loss.
- **Max-async-overlap** (`compile.max_async_overlap = True`): the XLA
  post-scheduler pass that moves async collective starts early and dones late.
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

> [!NOTE]
Measured on `main` plus the PRs above (12/28 nightly, libtpu 0.0.55), balanced
routing, with `gated_delta.core` saved instead of `gated_delta.in_proj`
(`--compile.save_regions layer_output attention.inner_attention gated_delta.core`):

- **256 chips (TPU7x 4x8x8):** **2.440 s/step**, 78.9 GiB peak HBM (2.430 s
  with one-step-late metric logging). MaxText Lineage: 2.475 s/step.
  Turning off XLA's automatic SparseCore all-gather offload is -115 ms
  (2.555 -> 2.440 s).
- **128 chips (TPU7x 4x4x8):** 2.590 s/step before the all-gather offload change.
- **Per change, on 256 chips (earlier internal stack):**
  - VPU router score select vs. `Tensor.gather`: 2.830 -> 2.655 s/step
    (26.30% -> 28.06% MFU); 3.030 -> 2.810 s/step on 128 chips.
  - `scan_backward_drop_pipeline_ties`: -135 ms/step.
  - The three BF16 Ring-of-Experts kernels (fused backward gather, direct-3D
    GMM, pre-all-gather 3D repack): -105 ms/step; the fused backward gather
    alone: -30 ms/step (3.040 -> 3.010 s/step).
  - Max-async-overlap: -40 ms/step.
  - `gated_delta.core` instead of `gated_delta.in_proj`: -35 ms/step.
  - `small_param_grad_bucket_max_input_bytes`: -15 ms/step, same losses.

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
