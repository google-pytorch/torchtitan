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
# Tiny model on random data, no assets needed.
MODULE=lingbot_va CONFIG=lingbot_va_debugmodel NGPU=1 ./run_train.sh

# The reference's robotwin_train recipe.
MODULE=lingbot_va CONFIG=lingbot_va_robotwin ./run_train.sh \
    --lingbot_va.gradient_accumulation_steps 2
```

Each rank processes one sample per forward pass, because samples differ in
length. The global batch is `ranks * lingbot_va.gradient_accumulation_steps`;
the reference recommends 32 to 64.

## What is ported

| | Reference | Here |
| :-- | :-- | :-- |
| Parameters | diffusers `ModelMixin` | same names, so the released state dict loads as is |
| Sequence | noisy video, clean video, noisy actions, clean actions in one sequence | same |
| Attention mask | block-causal, per sample, windowed; chunk and window size drawn per step | same mask, built as a dense tensor (`mask.py`) |
| Attention kernel | FlexAttention under `torch.compile` | `F.scaled_dot_product_attention` with the dense mask |
| RoPE | complex multiplication in float64 | real-valued rotation in float32, same angles |
| Precision | bfloat16 parameters, float32 norms and gradient reduction (FSDP2) | same |
| Activation checkpointing | every block | every block (`FullAC`) |
| Noise, timesteps, loss | per-frame timesteps, frame-weighted MSE | same (`flow_matching.py`) |
| Data | `lerobot` dataset class | direct reader of the same files (`datasets.py`) |
| Optimizer | AdamW 1e-5, betas (0.9, 0.95), weight decay 0.1, 10 warmup steps, clip 2.0 | same |

Known differences:

- The dense-mask kernel keeps the full `heads x L x L` score matrix, so memory
  grows quadratically with the sequence length. RoboTwin samples are about
  2.4k to 3k tokens.
- The reference pads the sequence to a multiple of 128 for FlexAttention's
  blocks; padding is masked out there and not needed here.
- Random numbers (timesteps, noise, chunk and window sizes) are drawn on the
  host from a seeded generator, so they do not match the reference's stream.
