# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fixed-seed evaluation loss for LingBot-VA.

Every held-out sample is noised with timesteps and noise drawn from a
generator seeded by the sample's own identity, so the inputs are the same
tensors on every device and in every implementation that follows this file.
Results from different runs (CPU, TPU, another checkpoint) are then directly
comparable sample by sample.

Run as a script to evaluate a checkpoint on the host CPU in float32:

    python -m torchtitan.models.lingbot_va.eval \
        --checkpoint assets/hf/lingbot-va-base/transformer \
        --dataset assets/hf/robotwin-clean-and-aug-lerobot \
        --holdout-every 10 --num-samples 8 --out eval_cpu.json
"""

import argparse
import glob
import json
import os
import time
import zlib

import torch
from torch import nn

from torchtitan.models.lingbot_va.datasets import (
    LatentEpisodeDataset,
    pad_to_bucket,
    robotwin_data_config,
)
from torchtitan.models.lingbot_va.flow_matching import FlowMatchSchedule
from torchtitan.models.lingbot_va.objective import denoising_losses, prepare_batch


def sample_id(dataset: LatentEpisodeDataset, index: int, dataset_path: str) -> str:
    repo, _, episode, start, end = dataset.segments[index]
    return f"{os.path.relpath(repo, dataset_path)}:{episode}:{start}:{end}"


def sample_generator(seed: int, identity: str) -> torch.Generator:
    """Generator that depends only on the seed and the sample's identity."""
    return torch.Generator().manual_seed(
        (seed * 1_000_003 + zlib.crc32(identity.encode())) % (2**63)
    )


@torch.no_grad()
def fixed_seed_eval(
    model: nn.Module,
    dataset: LatentEpisodeDataset,
    dataset_path: str,
    indices: list[int],
    *,
    seed: int = 0,
    chunk_size: int = 2,
    window_size: int = 64,
    snr_shift: float = 5.0,
    action_snr_shift: float = 1.0,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    frame_buckets: list[int] | None = None,
    device: torch.device | str = "cpu",
) -> list[dict]:
    """Per-sample video and action losses under fixed noise.

    The clean context is not noised and the prompt is never dropped. Padding
    to ``frame_buckets`` does not change the result beyond rounding: noise is
    drawn for the real frames only, padding carries no loss, and no real token
    attends it. A sample longer than the largest bucket is cut, which does
    change its result.
    """
    device = torch.device(device)
    latent_schedule = FlowMatchSchedule(snr_shift).to(device)
    action_schedule = FlowMatchSchedule(action_snr_shift).to(device)
    results = []
    for index in indices:
        identity = sample_id(dataset, index, dataset_path)
        sample = pad_to_bucket(dataset.load(index, rng=None), frame_buckets or [])
        batch = {key: value[None] for key, value in sample.items()}
        noised = prepare_batch(
            batch,
            patch_size=patch_size,
            latent_schedule=latent_schedule,
            action_schedule=action_schedule,
            noisy_cond_prob=0.0,
            chunk_size=chunk_size,
            window_size=window_size,
            generator=sample_generator(seed, identity),
            device=device,
        )
        start = time.perf_counter()
        latent_loss, action_loss = denoising_losses(model, noised, patch_size)
        results.append(
            {
                "sample": identity,
                "num_frames": int(sample["num_frames"]),
                "video_loss": float(latent_loss),
                "action_loss": float(action_loss),
                "seconds": round(time.perf_counter() - start, 2),
            }
        )
    return results


def load_released_checkpoint(model: nn.Module, checkpoint_dir: str) -> None:
    """Loads `diffusion_pytorch_model*.safetensors` from a `transformer/` folder."""
    from safetensors.torch import load_file  # pylint: disable=g-import-not-at-top

    state = {}
    for path in sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))):
        state.update(load_file(path))
    if not state:
        raise FileNotFoundError(f"No .safetensors files in {checkpoint_dir}")
    # The release carries an unused patch-embedding convolution.
    state = {k: v for k, v in state.items() if not k.startswith("patch_embedding.")}
    model.load_state_dict(
        {k: v.to(torch.float32) for k, v in state.items()}, strict=True
    )


def main() -> None:
    from torchtitan.models.lingbot_va import model_registry  # pylint: disable=g-import-not-at-top

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--flavor", default="base")
    parser.add_argument("--holdout-every", type=int, default=10)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=2)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--frame-buckets", type=int, nargs="*", default=[])
    args = parser.parse_args()

    empty_emb = torch.load(
        os.path.join(args.dataset, "empty_emb.pt"), map_location="cpu", weights_only=False
    )
    dataset = LatentEpisodeDataset(
        args.dataset,
        robotwin_data_config(),
        empty_emb,
        holdout_every=args.holdout_every,
        split="eval",
    )
    # Spread the evaluated samples evenly over the held-out segments.
    count = min(args.num_samples, len(dataset))
    indices = [round(i * (len(dataset) - 1) / max(count - 1, 1)) for i in range(count)]

    model = model_registry(args.flavor).model.build()
    load_released_checkpoint(model, args.checkpoint)
    model.eval()

    results = fixed_seed_eval(
        model,
        dataset,
        args.dataset,
        indices,
        seed=args.seed,
        chunk_size=args.chunk_size,
        window_size=args.window_size,
        frame_buckets=args.frame_buckets,
    )
    report = {
        "spec": {
            "checkpoint": os.path.abspath(args.checkpoint),
            "flavor": args.flavor,
            "holdout_every": args.holdout_every,
            "held_out_segments": len(dataset),
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "window_size": args.window_size,
            "frame_buckets": args.frame_buckets,
            "noisy_cond_prob": 0.0,
            "device": "cpu",
            "dtype": "float32",
            "torch": torch.__version__,
        },
        "mean_video_loss": sum(r["video_loss"] for r in results) / len(results),
        "mean_action_loss": sum(r["action_loss"] for r in results) / len(results),
        "samples": results,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
