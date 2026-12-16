# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import numpy as np
import torch

from torchtitan.models.lingbot_va import model_registry
from torchtitan.models.lingbot_va import datasets, flow_matching
from torchtitan.models.lingbot_va.mask import build_attention_masks, token_ids
from torchtitan.models.lingbot_va.model import apply_rotary_emb

PATCH = (1, 2, 2)
LATENT_SHAPE = (2, 48, 4, 4, 4)  # B, C, F, H, W -> 4 video tokens per frame
ACTION_SHAPE = (2, 30, 4, 3, 1)  # B, action_dim, F, N, 1 -> 3 action tokens per frame


def brute_force_mask(chunk: int, window: int) -> torch.Tensor:
    """The attention rule written per token pair, from the model description."""
    seq, frame_slot, noise = (t.tolist() for t in token_ids(LATENT_SHAPE, ACTION_SHAPE, PATCH))
    block = [(slot // 2) // chunk * 2 + slot % 2 for slot in frame_slot]
    n = len(seq)
    mask = torch.zeros(n, n, dtype=torch.bool)
    for q in range(n):
        for k in range(n):
            if seq[q] != seq[k] or abs(block[q] - block[k]) > window:
                continue
            if noise[q] == 1 and noise[k] == 1:
                mask[q, k] = block[k] <= block[q]
            elif noise[q] == 0 and noise[k] == 1:
                mask[q, k] = block[k] < block[q]
            elif noise[q] == 0 and noise[k] == 0:
                mask[q, k] = block[k] == block[q]
    return mask


class TestAttentionMask(unittest.TestCase):
    def test_matches_pairwise_rule(self):
        for chunk, window in [(1, 4), (2, 1), (3, 64), (4, 0)]:
            mask, _ = build_attention_masks(
                LATENT_SHAPE, ACTION_SHAPE, PATCH, chunk, window, text_tokens_per_sample=5
            )
            self.assertTrue(torch.equal(mask, brute_force_mask(chunk, window)))

    def test_tensor_sizes_match_int_sizes(self):
        as_int, _ = build_attention_masks(
            LATENT_SHAPE, ACTION_SHAPE, PATCH, 2, 3, text_tokens_per_sample=5
        )
        as_tensor, _ = build_attention_masks(
            LATENT_SHAPE, ACTION_SHAPE, PATCH, torch.tensor(2), torch.tensor(3),
            text_tokens_per_sample=5,
        )  # fmt: skip
        self.assertTrue(torch.equal(as_int, as_tensor))

    def test_every_token_attends_something_and_never_another_sample(self):
        mask, cross = build_attention_masks(
            LATENT_SHAPE, ACTION_SHAPE, PATCH, 2, 4, text_tokens_per_sample=5
        )
        seq, _, noise = token_ids(LATENT_SHAPE, ACTION_SHAPE, PATCH)
        self.assertTrue(mask.any(dim=1).all())
        self.assertFalse(mask[seq[:, None] != seq[None, :]].any())
        # Clean tokens never see noisy ones.
        self.assertFalse(mask[(noise[:, None] == 1) & (noise[None, :] == 0)].any())
        # Each token sees exactly its own sample's text.
        self.assertEqual(cross.shape, (mask.shape[0], 2 * 5))
        self.assertTrue((cross.sum(dim=1) == 5).all())

    def test_single_sample_has_no_cross_mask(self):
        _, cross = build_attention_masks(
            (1, 48, 4, 4, 4), (1, 30, 4, 3, 1), PATCH, 1, 4, text_tokens_per_sample=5
        )
        self.assertIsNone(cross)


class TestFlowMatching(unittest.TestCase):
    def test_schedule_endpoints_and_shift(self):
        unshifted = flow_matching.FlowMatchSchedule(1.0)
        self.assertEqual(unshifted.sigmas[0].item(), 1.0)
        self.assertAlmostEqual(unshifted.sigmas[500].item(), 0.5, places=6)
        shifted = flow_matching.FlowMatchSchedule(5.0)
        # sigma' = shift * sigma / (1 + (shift - 1) * sigma) at sigma = 0.5
        self.assertAlmostEqual(shifted.sigmas[500].item(), 2.5 / 3.0, places=6)
        self.assertAlmostEqual(shifted.weights.sum().item(), 1000.0, places=1)

    def test_add_noise_interpolates_per_frame(self):
        gen = torch.Generator().manual_seed(0)
        data = torch.randn(2, 3, 5, 2, 2)
        schedule = flow_matching.FlowMatchSchedule(1.0)
        out = flow_matching.add_noise(
            data, schedule, noisy_cond_prob=0.0, mask=None, generator=gen
        )
        sigma = (out.timesteps[0] / 1000).view(1, 1, 5, 1, 1)
        noise = out.target + data
        torch.testing.assert_close(out.noisy, (1 - sigma) * data + sigma * noise)
        self.assertTrue(torch.equal(out.cond, data))
        self.assertTrue((out.cond_timesteps == 0).all())
        # Timesteps are shared across the batch.
        self.assertTrue(torch.equal(out.timesteps[0], out.timesteps[1]))

    def test_noisy_context_uses_low_noise_half(self):
        gen = torch.Generator().manual_seed(0)
        data = torch.randn(1, 3, 64, 2, 2)
        out = flow_matching.add_noise(
            data, flow_matching.FlowMatchSchedule(1.0), noisy_cond_prob=1.0,
            mask=None, generator=gen,
        )  # fmt: skip
        self.assertTrue((out.cond_timesteps <= 500).all())
        self.assertFalse(torch.equal(out.cond, data))

    def test_mask_zeroes_inputs_and_targets(self):
        gen = torch.Generator().manual_seed(0)
        data = torch.randn(1, 4, 3, 2, 1)
        mask = torch.zeros(1, 4, 3, 2, 1, dtype=torch.bool)
        mask[:, :2] = True
        out = flow_matching.add_noise(
            data, flow_matching.FlowMatchSchedule(1.0), noisy_cond_prob=0.0,
            mask=mask, generator=gen,
        )  # fmt: skip
        for tensor in (out.noisy, out.target, out.cond):
            self.assertTrue((tensor[:, 2:] == 0).all())

    def test_unpatchify_inverts_the_model_patch_layout(self):
        latent_shape = (2, 3, 2, 4, 6)
        latents = torch.randn(latent_shape)
        # Output tokens are laid out as (p_f, p_h, p_w, C) per token.
        tokens = latents.reshape(2, 3, 2, 1, 2, 2, 3, 2).permute(0, 2, 4, 6, 3, 5, 7, 1)
        tokens = tokens.reshape(2, 2 * 2 * 3, 4 * 3)
        restored = flow_matching.unpatchify(tokens, latent_shape, PATCH)
        self.assertTrue(torch.equal(restored, latents))

    def test_frame_weighted_mse(self):
        pred = torch.zeros(1, 2, 2, 1, 1)
        target = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 2, 2, 1, 1)  # [c, f]
        weights = torch.tensor([[1.0, 0.5]])
        # frame 0: mean(1, 9) = 5; frame 1: 0.5 * mean(4, 16) = 5
        loss = flow_matching.frame_weighted_mse(pred, target, weights, None)
        self.assertAlmostEqual(loss.item(), 5.0, places=4)
        mask = torch.tensor([True, True, False, False]).view(1, 2, 2, 1, 1)
        # Only channel 0 counts: frame 0 -> 1, frame 1 -> 0.5 * 4 = 2
        loss = flow_matching.frame_weighted_mse(pred, target, weights, mask)
        self.assertAlmostEqual(loss.item(), 1.5, places=4)


class TestModel(unittest.TestCase):
    def test_rotation_matches_complex_multiplication(self):
        x = torch.randn(7, 2, 8)
        angles = torch.randn(7, 4)
        cos_sin = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)
        expected = torch.view_as_real(
            torch.view_as_complex(x.reshape(7, 2, 4, 2))
            * torch.polar(torch.ones_like(angles), angles)[:, None]
        ).flatten(-2)
        torch.testing.assert_close(apply_rotary_emb(x, cos_sin), expected)

    def test_forward_backward_and_sample_isolation(self):
        torch.manual_seed(0)
        model = model_registry("debug").model.build()
        model.init_weights()
        latent_shape, action_shape = (2, 48, 3, 4, 4), (2, 30, 3, 2, 1)
        inputs = [
            torch.randn(latent_shape), torch.randn(latent_shape),
            torch.randn(action_shape), torch.randn(action_shape),
            torch.randn(2, 512, 4096),
            torch.rand(2, 3) * 1000, torch.zeros(2, 3),
            torch.rand(2, 3) * 1000, torch.zeros(2, 3),
        ]  # fmt: skip
        masks = build_attention_masks(
            latent_shape, action_shape, PATCH, 1, 4, text_tokens_per_sample=512
        )
        latent_out, action_out = model(*inputs, *masks)
        self.assertEqual(latent_out.shape, (2, 3 * 2 * 2, 48 * 4))
        self.assertEqual(action_out.shape, (2, 3 * 2, 30))
        (latent_out.sum() + action_out.sum()).backward()
        unused = [n for n, p in model.named_parameters() if p.grad is None]
        # The action branch's text projection is never used, as in the reference.
        self.assertTrue(
            all(n.startswith("condition_embedder_action.text_embedder.") for n in unused)
        )

        # Changing sample 1 must not change sample 0's prediction.
        changed = [t.clone() for t in inputs]
        for index in (0, 1, 2, 3, 4):
            changed[index][1] += 1.0
        with torch.no_grad():
            latent_changed, action_changed = model(*changed, *masks)
        torch.testing.assert_close(latent_changed[0], latent_out[0])
        torch.testing.assert_close(action_changed[0], action_out[0])
        self.assertFalse(torch.allclose(latent_changed[1], latent_out[1]))


class TestPadding(unittest.TestCase):
    def _batch(self, num_frames: int) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(1)
        mask = torch.zeros(30, num_frames, 2, 1, dtype=torch.bool)
        mask[:16] = True
        return {
            "latents": torch.randn(48, num_frames, 4, 4, generator=gen),
            "text_emb": torch.randn(512, 4096, generator=gen),
            "actions": torch.randn(30, num_frames, 2, 1, generator=gen) * mask,
            "actions_mask": mask,
        }

    def test_pad_and_cut(self):
        sample = self._batch(3)
        padded = datasets.pad_to_bucket(sample, [2, 5, 8])
        self.assertEqual(padded["latents"].shape[1], 5)
        self.assertEqual(int(padded["num_frames"]), 3)
        self.assertTrue(torch.equal(padded["latents"][:, :3], sample["latents"]))
        self.assertTrue((padded["latents"][:, 3:] == 0).all())
        self.assertFalse(padded["actions_mask"][:, 3:].any())
        cut = datasets.pad_to_bucket(sample, [2])
        self.assertEqual(cut["latents"].shape[1], 2)
        self.assertEqual(int(cut["num_frames"]), 2)
        same = datasets.pad_to_bucket(sample, [])
        self.assertEqual(same["latents"].shape[1], 3)

    def test_padding_does_not_change_real_tokens_or_the_loss(self):
        from torchtitan.models.lingbot_va.mask import build_attention_masks as masks

        torch.manual_seed(0)
        model = model_registry("debug").model.build()
        model.init_weights()
        real, padded_frames = 3, 5
        latent_shape, action_shape = (1, 48, real, 4, 4), (1, 30, real, 2, 1)

        def inputs(num_frames):
            gen = torch.Generator().manual_seed(2)
            def grow(x):  # zero-pad along the frame dimension
                pad = x.new_zeros((*x.shape[:2], num_frames - real, *x.shape[3:]))
                return torch.cat([x, pad], dim=2)
            tensors = [torch.randn(latent_shape, generator=gen) for _ in range(2)]
            tensors += [torch.randn(action_shape, generator=gen) for _ in range(2)]
            times = [torch.rand(1, real, generator=gen) * 1000 for _ in range(4)]
            text = torch.randn(1, 512, 4096, generator=gen)
            times = [torch.cat([t, torch.zeros(1, num_frames - real)], dim=1) for t in times]
            return [grow(t) for t in tensors] + [text] + times

        with torch.no_grad():
            base = model(*inputs(real), *masks(latent_shape, action_shape, PATCH, 1, 4, text_tokens_per_sample=512))
            pad_masks = masks(
                (1, 48, padded_frames, 4, 4), (1, 30, padded_frames, 2, 1), PATCH, 1, 4,
                text_tokens_per_sample=512, num_valid_frames=torch.tensor([real]),
            )
            padded = model(*inputs(padded_frames), *pad_masks)
        self.assertTrue(torch.isfinite(padded[0]).all() and torch.isfinite(padded[1]).all())
        torch.testing.assert_close(padded[0][:, : real * 4], base[0], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(padded[1][:, : real * 2], base[1], atol=1e-5, rtol=1e-4)

        # The loss ignores padded frames.
        pred, target = torch.randn(1, 2, 5, 1, 1), torch.randn(1, 2, 5, 1, 1)
        weights = torch.rand(1, 5)
        valid = torch.tensor([[True, True, True, False, False]])
        expected = flow_matching.frame_weighted_mse(
            pred[:, :, :3], target[:, :, :3], weights[:, :3], None
        )
        got = flow_matching.frame_weighted_mse(pred, target, weights, None, frame_valid=valid)
        torch.testing.assert_close(got, expected)

    def test_noise_does_not_depend_on_padding(self):
        from torchtitan.models.lingbot_va.objective import prepare_batch

        def noised(buckets):
            sample = datasets.pad_to_bucket(self._batch(3), buckets)
            return prepare_batch(
                {k: v[None] for k, v in sample.items()},
                patch_size=PATCH,
                latent_schedule=flow_matching.FlowMatchSchedule(5.0),
                action_schedule=flow_matching.FlowMatchSchedule(1.0),
                noisy_cond_prob=0.0, chunk_size=1, window_size=4,
                generator=torch.Generator().manual_seed(7), device=torch.device("cpu"),
            )  # fmt: skip

        plain, padded = noised([]), noised([5])
        for a, b in zip(plain.model_inputs[:4], padded.model_inputs[:4]):
            self.assertEqual(b.shape[2], 5)
            self.assertTrue(torch.equal(a, b[:, :, :3]))
            self.assertTrue((b[:, :, 3:] == 0).all())
        for a, b in zip(plain.model_inputs[5:9], padded.model_inputs[5:9]):
            self.assertTrue(torch.equal(a, b[:, :3]))
        self.assertEqual(padded.frame_valid.tolist(), [[True, True, True, False, False]])

    def test_holdout_split_is_a_partition(self):
        import json, os, tempfile

        with tempfile.TemporaryDirectory() as root:
            os.makedirs(f"{root}/task/meta")
            cam_keys = datasets.robotwin_data_config().obs_cam_keys
            with open(f"{root}/task/meta/info.json", "w") as f:
                json.dump({"chunks_size": 1000}, f)
            with open(f"{root}/task/meta/episodes.jsonl", "w") as f:
                for episode in range(7):
                    f.write(json.dumps({"episode_index": episode, "action_config": [{"start_frame": 0, "end_frame": 9}]}) + "\n")
                    for key in cam_keys:
                        os.makedirs(f"{root}/task/latents/chunk-000/{key}", exist_ok=True)
                        open(f"{root}/task/latents/chunk-000/{key}/episode_{episode:06d}_0_9.pth", "w").close()
            cfg = datasets.robotwin_data_config()
            every = datasets.LatentEpisodeDataset(root, cfg, None)
            train = datasets.LatentEpisodeDataset(root, cfg, None, holdout_every=3, split="train")
            held = datasets.LatentEpisodeDataset(root, cfg, None, holdout_every=3, split="eval")
            self.assertEqual(len(every), 7)
            self.assertEqual([s[2] for s in held.segments], [0, 3, 6])
            self.assertEqual(sorted(train.segments + held.segments), sorted(every.segments))


class TestActions(unittest.TestCase):
    def test_layout_normalization_and_mask(self):
        cfg = datasets.robotwin_data_config()
        rng = np.random.default_rng(0)
        frames = 40
        raw = rng.uniform(-0.05, 0.05, size=(frames, 16)).astype(np.float32)
        raw[:, 3:7] = raw[:, 11:15] = [0.0, 0.0, 0.0, 1.0]  # identity rotations
        frame_ids = list(range(0, frames, 4))  # 10 encoded frames -> 3 latent frames
        actions, mask = datasets.process_actions(raw, frame_ids, 0, cfg)
        self.assertEqual(actions.shape, (30, 3, 16, 1))
        valid = mask[:, 0, 0, 0].nonzero().flatten().tolist()
        self.assertEqual(valid, [*range(14), 28, 29])
        self.assertTrue((actions[14:28] == 0).all())
        self.assertLessEqual(actions.abs().max().item(), 1.5)

        # Row r of latent frame f is source frame (f - 1) * 16 + r; the first
        # latent frame is padding. Poses are relative to source frame 0.
        q01, q99 = np.asarray(cfg.q01), np.asarray(cfg.q99)

        def normalized(value, channel):
            return (value - q01[channel]) / (q99[channel] - q01[channel] + 1e-6) * 2 - 1

        expected_x = normalized(raw[5, 0] - raw[0, 0], 0)
        self.assertAlmostEqual(actions[0, 1, 5, 0].item(), expected_x, places=5)
        # Left gripper is dataset channel 7 -> model channel 28, not made relative.
        expected_grip = np.clip(normalized(raw[5, 7], 28), -1.5, 1.5)
        self.assertAlmostEqual(actions[28, 1, 5, 0].item(), expected_grip, places=5)

    def test_tshape_canvas(self):
        def camera(frames, height, width, value):
            return {
                "latent": torch.full((frames * height * width, 2), float(value)),
                "latent_num_frames": frames,
                "latent_height": height,
                "latent_width": width,
            }

        canvas = datasets.assemble_latents(
            [camera(3, 4, 6, 0), camera(3, 2, 3, 1), camera(3, 2, 3, 2)], "robotwin_tshape"
        )
        self.assertEqual(canvas.shape, (2, 3, 6, 6))
        self.assertTrue((canvas[:, :, :2, :3] == 1).all())  # left wrist, top left
        self.assertTrue((canvas[:, :, :2, 3:] == 2).all())  # right wrist, top right
        self.assertTrue((canvas[:, :, 2:] == 0).all())  # head camera below


if __name__ == "__main__":
    unittest.main()
