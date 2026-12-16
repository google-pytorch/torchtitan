# LingBot-VA in torchtitan

Full-parameter supervised fine-tuning ("post-training") of
[LingBot-VA](https://github.com/Robbyant/lingbot-va), a video-action model
initialized from Wan2.2 TI2V-5B. One transformer (30 blocks, width 3072, about
5.09B parameters) denoises video latents and robot actions jointly with flow
matching. The VAE and the text encoder are frozen and their outputs are read
from a cache, so the training step is the transformer alone.

This is a port of the reference training path (`wan_va/train.py`,
`wan_va/modules/model.py`, `wan_va/dataset/lerobot_latent_dataset.py`).

## Assets

```bash
# Base checkpoint; only transformer/ is needed for training.
huggingface-cli download robbyant/lingbot-va-base --include "transformer/*" \
    --local-dir assets/hf/lingbot-va-base
# RoboTwin latents, text embeddings and actions (LeRobot v2.1 format).
huggingface-cli download --repo-type dataset robbyant/robotwin-clean-and-aug-lerobot \
    --local-dir assets/hf/robotwin-clean-and-aug-lerobot
```

Only `meta/`, `data/` and `latents/` of each task, plus `empty_emb.pt`, are
read; `videos/` is not.

## Usage

```bash
# Tiny model on random data, no assets needed. One process per TPU chip.
python -m torch.distributed.run --nproc_per_node=8 -m torchtitan.experiments.tpu.train \
    --module=torchtitan.experiments.tpu.examples.lingbot_va --config=lingbot_va_debugmodel

# The reference's robotwin_train recipe, from the released checkpoint.
python -m torch.distributed.run --nproc_per_node=8 -m torchtitan.experiments.tpu.train \
    --module=torchtitan.experiments.tpu.examples.lingbot_va --config=lingbot_va_robotwin \
    --checkpoint.load_only --lingbot_va.gradient_accumulation_steps 2
```

Each rank processes one sample per forward pass, because samples differ in
length. The global batch is `ranks * lingbot_va.gradient_accumulation_steps`;
the reference recommends 32 to 64.

Data parallelism defaults to SimpleFSDP (`--parallelism.use_simple_fsdp`).

### Length buckets

RoboTwin samples span 5 to 68 latent frames (about 1.4k to 18.5k tokens). To
compile only a few shapes, pad samples to fixed latent-frame counts:

```bash
--dataloader.frame_buckets 9 11 16 18 22 31 43 68
```

A sample is zero-padded to the smallest bucket that holds it; one longer than
the largest bucket is cut. Padding is masked out of attention and of the loss,
and no noise is drawn for it, so a sample's loss is the same padded or not.

### Held-out split and fixed-seed evaluation

`--dataloader.holdout_every 10` keeps every 10th segment out of training.
`eval.py` scores held-out samples with noise and timesteps seeded by each
sample's identity, so results from different devices or checkpoints compare
sample by sample:

```bash
python -m torchtitan.experiments.tpu.examples.lingbot_va.eval \
    --checkpoint assets/hf/lingbot-va-base/transformer \
    --dataset assets/hf/robotwin-clean-and-aug-lerobot \
    --holdout-every 10 --num-samples 8 --out eval_cpu.json
```

## What is ported

| | Reference | Here |
| :-- | :-- | :-- |
| Parameters | diffusers `ModelMixin` | same names, so the released state dict loads as is |
| Sequence | noisy video, clean video, noisy actions, clean actions in one sequence | same |
| Attention mask | block-causal, per sample, windowed; chunk and window size drawn per step | same mask, built as a dense tensor (`mask.py`) |
| Attention kernel | FlexAttention under `torch.compile` | `F.scaled_dot_product_attention` with the dense mask |
| RoPE | complex multiplication in float64 | real-valued rotation in float32, same angles |
| Precision | bfloat16 parameters, float32 norms and gradient reduction (FSDP2) | same |
| Data parallelism | FSDP2 | SimpleFSDP by default; FSDP2 also works |
| Activation checkpointing | every block | every block (`FullAC`) |
| Noise, timesteps, loss | per-frame timesteps, frame-weighted MSE | same (`flow_matching.py`) |
| Data | `lerobot` dataset class | direct reader of the same files (`datasets.py`) |
| Optimizer | AdamW 1e-5, betas (0.9, 0.95), weight decay 0.1, 10 warmup steps, clip 2.0 | same |

Known differences:

- The dense-mask kernel keeps the full `heads x L x L` score matrix, so memory
  grows quadratically with the sequence length. The longest RoboTwin sample
  is about 18.5k tokens; buckets above 43 frames (11.7k tokens) have not been
  run.
- The reference pads the sequence to a multiple of 128 for FlexAttention's
  blocks; padding is masked out there and not needed here.
- Random numbers (timesteps, noise, chunk and window sizes) are drawn on the
  host from a seeded generator, so they do not match the reference's stream.

## Tests

```bash
python -m torchtitan.experiments.tpu.examples.lingbot_va.tests.test_lingbot_va_tpu --device=tpu  # or cpu
python -m torchtitan.experiments.tpu.tests.test_train_distributed --num_devices=8 --device=tpu \
    TrainDistributedTest.test_train_distributed_lingbot_va_fsdp \
    TrainDistributedTest.test_train_distributed_lingbot_va_simplefsdp
```

The parity test compares one forward and backward pass with tensors dumped
from the reference repository (`tests/lingbot_va_reference.pt`, written by
`tests/dump_lingbot_va_reference.py`, which records what it changes in the
reference to run it on a CPU in float32).
