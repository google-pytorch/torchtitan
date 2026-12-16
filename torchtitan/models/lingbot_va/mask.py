# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Attention masks for LingBot-VA training.

Dense-tensor form of the ``mask_mod`` used by the reference's FlexAttention
path (``FlexAttnFunc._get_mask_mod`` in ``wan_va/modules/model.py``).
"""

import torch
from torch import Tensor


def token_ids(
    latent_shape: tuple[int, ...],
    action_shape: tuple[int, ...],
    patch_size: tuple[int, int, int],
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-token sample id, latent-frame index and noise flag of the sequence.

    The sequence order is noisy video, clean video, noisy actions, clean
    actions, each sample-major.

    Returns:
        Three ``[L]`` int64 tensors: the sample index; ``2 * latent_frame`` for
        video tokens and ``2 * latent_frame + 1`` for action tokens; and the
        noise flag, 0 for noisy and 1 for clean tokens.
    """
    B, _, l_f, l_h, l_w = latent_shape
    _, _, a_f, a_h, a_w = action_shape
    latent_per_frame = (l_h // patch_size[1]) * (l_w // patch_size[2])
    action_per_frame = a_h * a_w

    def ids(num_frames: int, per_frame: int) -> tuple[Tensor, Tensor]:
        seq = torch.arange(B, device=device).repeat_interleave(num_frames * per_frame)
        frame = torch.arange(num_frames, device=device).repeat_interleave(per_frame)
        return seq, frame.repeat(B)

    latent_seq, latent_frame = ids(l_f // patch_size[0], latent_per_frame)
    action_seq, action_frame = ids(a_f, action_per_frame)
    seq_ids = torch.cat([latent_seq] * 2 + [action_seq] * 2)
    # Even slots are video, odd slots are actions.
    frame_ids = torch.cat([latent_frame * 2] * 2 + [action_frame * 2 + 1] * 2)
    noise_ids = torch.cat(
        [
            torch.zeros_like(latent_frame),
            torch.ones_like(latent_frame),
            torch.zeros_like(action_frame),
            torch.ones_like(action_frame),
        ]
    )
    return seq_ids, frame_ids, noise_ids


def build_attention_masks(
    latent_shape: tuple[int, ...],
    action_shape: tuple[int, ...],
    patch_size: tuple[int, int, int],
    chunk_size: Tensor | int,
    window_size: Tensor | int,
    *,
    text_tokens_per_sample: int,
    num_valid_frames: Tensor | None = None,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor | None]:
    """Block-causal self-attention mask and per-sample cross-attention mask.

    Frames are grouped into chunks of ``chunk_size`` latent frames; within a
    chunk, video comes before actions. A query may attend a key when both
    belong to the same sample, their blocks are at most ``window_size`` apart,
    and one of these holds:

    - clean query, clean key, key block not after the query block;
    - noisy query, clean key, key block strictly before the query block;
    - noisy query, noisy key, same block.

    ``chunk_size`` and ``window_size`` may be 0-dim tensors, so that changing
    them per step does not change the traced computation.

    ``num_valid_frames`` (``[B]``) marks latent frames at or past it as padding.
    Real tokens never attend padding, so their outputs do not depend on it; a
    padding token attends only itself, which keeps its attention row non-empty.

    Returns:
        ``[L, L]`` bool self-attention mask (True = may attend), and the
        ``[L, B * text_tokens_per_sample]`` cross-attention mask, which is
        None for a single sample because every token then sees all the text.
    """
    seq_ids, frame_ids, noise_ids = token_ids(
        latent_shape, action_shape, patch_size, device
    )
    is_action = frame_ids % 2
    block_ids = (frame_ids // 2) // chunk_size * 2 + is_action

    q_block, k_block = block_ids[:, None], block_ids[None, :]
    q_clean, k_clean = noise_ids[:, None] == 1, noise_ids[None, :] == 1
    allowed = (
        (q_clean & k_clean & (k_block <= q_block))
        | (~q_clean & k_clean & (k_block < q_block))
        | (~q_clean & ~k_clean & (k_block == q_block))
    )
    same_sample = seq_ids[:, None] == seq_ids[None, :]
    in_window = (q_block - k_block).abs() <= window_size
    allowed = allowed & same_sample & in_window
    if num_valid_frames is not None:
        valid = (frame_ids // 2) < num_valid_frames.to(device)[seq_ids]
        diagonal = torch.eye(valid.shape[0], dtype=torch.bool, device=device)
        allowed = (allowed & valid[:, None] & valid[None, :]) | (
            diagonal & ~valid[:, None]
        )

    batch_size = latent_shape[0]
    if batch_size == 1:
        return allowed, None
    text_seq_ids = torch.arange(batch_size, device=device).repeat_interleave(
        text_tokens_per_sample
    )
    return allowed, seq_ids[:, None] == text_seq_ids[None, :]
