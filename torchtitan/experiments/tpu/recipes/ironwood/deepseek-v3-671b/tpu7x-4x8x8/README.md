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

The recipes are `_with_bf16_levers` applied to
`deepseek_v3_671b_fsdp_scan_ep16_4x8x8_bf16_gbs1024` / `_gbs2048` in
`deepseek_v3/config_registry.py`; the libtpu flags start from
`_DSV3_671B_OFFLOAD_FLAGS` there, and the recipes add a few more.

- **Model and routing:** full DeepSeek-V3 671B (3 dense + 58 MoE layers, 256
  experts). Each token picks its top 8 experts from its best 4 of 8 groups.
  Expert-bias balancer at `load_balance_coeff = 1e-3`; no auxiliary loss;
  multi-token prediction off.
- **Precision:** BF16 matmuls and activations. FP32 master weights, AdamW
  states and gradient reduce-scatter (`mixed_precision_reduce = "float32"`).
  Gradient sums across the 2 microbatches (`scan_fuse_fp32_grad_accum`) and
  across expert overflow windows (`ep_chunk_dw_fp32`) are in FP32.
- **Batch and parallelism:** 4,096-token sequences, 2 or 4 per core. Dense
  weights are FSDP-sharded across all 512 cores; expert weights use expert
  parallelism 16 (16 experts per core) and 32-way expert FSDP (512 / 16).
- **Dropless experts:** Ring-of-Experts dispatch with
  `ep_capacity_factor = 2.0`; tokens over capacity run in extra windows
  (`ep_overflow_mode = "chunked"`), so none are dropped. `gmm_v2` expert
  kernels with a fused W1/W3 weight.
- **Overlap:** each MoE layer runs as 2 microbatches; one microbatch's token
  movement (SparseCore) runs while the other computes (TensorCore)
  (`scan_moe_pipeline = 3`, `scan_moe_pipeline_barriers = 2`). Microbatch 1's
  last combine runs during the next layer (`scan_moe_cross_layer`). Weights
  are gathered one layer early (`scan_forward_weight_prefetch`,
  `scan_backward_weight_prefetch`), and the expert and attention-output
  gradient reduce-scatters run one layer late (`scan_deferred_grad_reduce`).
  Backward drops the recomputed pipeline barriers so token gathers can finish
  at first use (`scan_backward_drop_pipeline_ties`). Token traffic and weight
  traffic use different SparseCores (`dual_sc_collectives`).
- **Memory:** each layer's input, and in MoE layers microbatch 1's hidden
  state, are offloaded to host (`scan_offload`); the MLA attention kernel's
  output is saved (`save_regions`); the rest is recomputed in backward.
- **Data balancing:** each core buffers 256 packed 4,096-token rows and groups
  them into steps of equal attention cost, so all cores reach each collective
  at about the same time (`balance_attention_window = 256`).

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
curl -L -o /tmp/c4-train.00000.json.gz \
  https://huggingface.co/datasets/allenai/c4/resolve/main/en/c4-train.00000-of-01024.json.gz
zcat /tmp/c4-train.00000.json.gz | head -n 150000 \
  | python -c 'import sys, json; [print(json.dumps({"text": json.loads(l)["text"]})) for l in sys.stdin]' \
  > assets/c4_150k/data.json
md5sum assets/c4_150k/data.json  # 60581e7a5c3377ca1722368dfd82bb40
```

Run these from the torchtitan repository root before building the Docker
image: the Dockerfile copies `assets/` into the image, so both land under
`assets/` in `/torchtitan`, the image's working directory. The canonical
nightly TPU Docker image already includes `assets/hf/DeepSeek-V3` (baked in
by `.github/workflows/nightly-torchtitan-image.yml`), so the tokenizer
download is only needed when building the image locally.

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
