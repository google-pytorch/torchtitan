# DeepSeek-V3 671B with expert parallelism on TPU7x 4x8x8

This recipe runs DeepSeek-V3 671B (3 dense + 58 MoE layers, 256 routed
experts, top-8) 4K-context BF16 pretraining with expert parallelism (EP) on
512 TPU cores (256 chips, 64 hosts). The BF16 recipes differ only in batch:
`deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs1024` (global batch
1024, 2 sequences per core) and
`deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs2048` (global batch
2048, 4 sequences per core), in
`torchtitan/experiments/tpu/deepseek_v3/config_registry.py`. See the TPU
[README](../../../../README.md) for Cluster Toolkit (`gcluster`) installation
and cluster setup.

## Settings

- **Full model, group-limited routing:** each token picks its top 8 experts
  from its best 4 of 8 expert groups. Multi-token prediction is off.
- **BF16 compute, FP32 state:** FP32 master weights and AdamW states, BF16
  matmuls and activations, FP32 weight-gradient reduce-scatter. Weight
  gradients from the MoE pipeline's 2 microbatches are summed in FP32
  (`scan_fuse_fp32_grad_accum`), and so are each microbatch's expert weight
  gradients over its capacity window and overflow windows
  (`ep_chunk_dw_fp32 = True`).
- **Batch:** 4,096-token sequences; 2 per core (global batch 1,024, 4.2M
  tokens per step) or 4 per core (global batch 2,048, 8.4M tokens per step).
- **FSDP over 512 cores with EP = 16:** 16 of the 256 experts per core, on
  the TPU topology-aware EP mesh. Expert-bias balancer at `1e-3` (as in the
  DeepSeek-V3 paper); this recipe leaves out the sequence-wise
  auxiliary loss.
- **Dropless Ring-of-Experts:** `ep_transport = "ring_of_experts"`,
  `ep_capacity_factor = 2.0` with `ep_overflow_mode = "chunked"` (routes past
  capacity run in extra capacity-sized windows, so none are dropped), routing
  weights applied before W2, and a fused BF16 backward gather.
- **Expert matmuls:** `gmm_v2` kernels on a fused W1/W3 weight (`w13_ED2F`),
  with tiles swept for D = 7168, F = 2048 (`_DSV3_BF16_GMM_V2_TILINGS`).
- **MLA Splash attention:** the packed-q MLA Splash kernel. Documents are
  packed into 4,096-token rows; within each window of 256 rows, rows are
  assigned to the 2 microbatches by attention cost, so neither microbatch
  waits on the other (`dataloader.balance_attention_window = 256`).
- **Memory:** the dense and MoE layers run as two scans (3 and 58 layers).
  `memory_policy = "tpu_selective_and_offload"`: each layer's input is
  offloaded to host; in MoE layers, microbatch 1's hidden state, which the
  cross-layer step below needs in backward, is offloaded too
  (`scan_offload = ("layer_input", "layer_output")`). The MLA kernel's output
  is saved (`save_regions`), and the rest of the layer is recomputed in
  backward.
- **MoE pipeline:** each MoE layer splits its tokens into 2 microbatches.
  Each stage pairs SparseCore-only token movement for one microbatch with
  TensorCore-only compute for the other (`scan_moe_pipeline = 3`), and
  barriers between stages keep that pairing in forward and backward
  (`scan_moe_pipeline_barriers = 2`). Microbatch 1's last token combine runs
  during the next layer's attention on microbatch 0 (`scan_moe_cross_layer`).
- **Both SparseCores:** for collectives of 4 MiB and up, EP token all-gathers
  and EP token reduce-scatters are pinned to SparseCore 0, and expert-FSDP and
  dense (up to 512-way) weight all-gathers and the expert weight-gradient
  reduce-scatters to SparseCore 1. Row-major layouts are pinned at the call
  boundary where shape and dtype allow (`layout_pin = "outer"`).
- **Scan scheduling:** each layer's weights gathered one scan step early in
  forward and backward, including weights reached through `*_copy` views and
  1-D weight gathers of 1 MiB and up (the router gate); the expert
  (`w13_ED2F`, `w2_EFD`) and attention `wo` weight-gradient reduce-scatters
  deferred one backward scan step; and the max-async-overlap pass after XLA
  scheduling.
- **Replicated norms:** 1-D per-layer weights (the RMSNorm weights) are
  replicated on every core instead of FSDP-sharded, and their FP32 gradient
  all-reduce runs once after the scan instead of once per layer
  (`scan_replicate_1d_params`).
- **libtpu flags (main ones; full list in `_DSV3_671B_OFFLOAD_FLAGS` and the
  recipe):** TPU7x performance state 7, a 128 MiB scoped VMEM limit,
  SparseCore offload for all-gathers and reduce-scatters (reduce-scatters of
  16 KiB and up, hierarchical, on both SparseCores unless pinned above),
  SparseCore reduce-scatters scheduled as 6x slower so they start earlier, and
  constant broadcasts kept out of while loops
  (`xla_sink_broadcast_of_constant_into_while_loop = false`).

## Measured numbers

Measured on TPU7x 4x8x8 (256 chips, 512 cores) at main `fa87359e9`, with the
training command below and the data from [Data](#data); median of steps
10-30. Tokens/s/chip = global batch x 4,096 / 256 / step time.

| Recipe | Sequences per core | Global batch | Step time | Tokens/s/chip | MFU | Peak HBM per core |
|---|--:|--:|--:|--:|--:|--:|
| `deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs1024` | 2 | 1,024 | 5.080 s | 3,225 | 39.3% | 74.8 GiB |
| `deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs2048` | 4 | 2,048 | 9.370 s | 3,497 | 42.6% | 93.3 GiB |

The 4/core recipe uses 97% of the 96 GiB HBM per core.

Software: torch 2.16.0.dev20261120, torch_tpu 0.3.0.dev20261123010716,
libtpu 0.0.55, jax/jaxlib 0.12.0.1, tokamax 0.0.19.dev20261209,
spmd_types 0.3.2. Build the image with the PyTorch nightly and TorchTPU from
source (Option B in the TPU [README](../../../../README.md)): the recipe saves
activations inside the scan (`save_regions`), which needs PyTorch 2.16 or the
nightly.

## Data

The recipe defaults to the test tokenizer and the small `c4_test` sample, so
it runs without downloads. Do not use those defaults for performance: the
model memorizes the small sample within 30 steps and step time grows every
step. The numbers above use the DeepSeek-V3 tokenizer and the first 150,000
documents of C4:

```bash
# DeepSeek-V3 tokenizer (tokenizer.json, tokenizer_config.json) -> assets/hf/DeepSeek-V3
python scripts/download_hf_assets.py --repo_id deepseek-ai/DeepSeek-V3 --assets tokenizer
md5sum assets/hf/DeepSeek-V3/tokenizer.json  # a3acd066a7f206efd5d5dd020e847f1f

# First 150,000 documents of allenai/c4 en train shard 00000, text field only
mkdir -p assets/c4_150k
curl -L -o c4-train.00000.json.gz \
  https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz
zcat c4-train.00000.json.gz | head -n 150000 \
  | python -c 'import sys, json; [print(json.dumps({"text": json.loads(l)["text"]})) for l in sys.stdin]' \
  > assets/c4_150k/data.json
md5sum assets/c4_150k/data.json  # 60581e7a5c3377ca1722368dfd82bb40
```

Run these from the torchtitan repository root before building the Docker
image: the Dockerfile copies `assets/` into the image, so both land under
`/torchtitan/assets`, the image's working directory.

## Training command

Set `RECIPE` to `deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs1024` or
`deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs2048`.

```bash
export PROJECT_ID=YOUR_PROJECT_ID
export ZONE=YOUR_ZONE
export CLUSTER_NAME=YOUR_CLUSTER_NAME
export WORKLOAD_IMAGE=YOUR_TORCHTITAN_IMAGE
export RECIPE=deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_levers_gbs1024
export WORKLOAD_NAME="dsv3-671b-ep16-$(date +%H%M%S)"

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
    --module=torchtitan.experiments.tpu.deepseek_v3 \
    --config=$RECIPE \
    --hf_assets_path=assets/hf/DeepSeek-V3 \
    --dataloader.dataset=c4_test \
    --dataloader.dataset_path=assets/c4_150k \
    --training.steps=30"
```
