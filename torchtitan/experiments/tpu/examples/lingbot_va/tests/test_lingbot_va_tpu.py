"""Tests of the LingBot-VA port.

The reference-parity tests compare against ``lingbot_va_reference.pt``, which
``dump_lingbot_va_reference.py`` writes by running the reference repository;
the provenance is stored in the file. Run with ``--device=tpu`` or
``--device=cpu``.
"""

import os

from absl import logging
from absl.testing import absltest
import numpy as np
import torch

from torchtitan.experiments.tpu.examples.lingbot_va import model_registry
from torchtitan.experiments.tpu.examples.lingbot_va import datasets, flow_matching
from torchtitan.experiments.tpu.examples.lingbot_va.mask import build_attention_masks, token_ids
from torchtitan.experiments.tpu.examples.lingbot_va.model import LingBotVAModel, apply_rotary_emb
from torchtitan.experiments.tpu.examples.lingbot_va.state_dict_adapter import (
    LingBotVAStateDictAdapter,
)
from torchtitan.experiments.tpu.testing import test_utils
from torchtitan.experiments.tpu.testing.base_device_test import BaseAcceleratorDeviceTest

_FIXTURE = os.path.join(os.path.dirname(__file__), "lingbot_va_reference.pt")
# Bounds of the parity test.
_OUTPUT_TOL = 1e-4  # atol and rtol of the predictions
_LOSS_TOL = 1e-5
_GRAD_REL_TOL = 1e-4  # per-tensor relative L2
_GRAD_SMALL_NORM = 1e-4  # below this reference norm, compare absolutely
_GRAD_ABS_TOL = 1e-6


def _load_fixture() -> dict:
    return torch.load(_FIXTURE, map_location="cpu", weights_only=True)


def _gradient_errors(
    gradients: dict[str, torch.Tensor], reference: dict[str, torch.Tensor]
) -> tuple[dict[str, float], float]:
    """Per-tensor gradient check.

    Returns the tensors out of bounds with their error, and the largest
    relative L2 error over the tensors that are compared relatively.
    """
    failures, worst_relative = {}, 0.0
    for name, ref in reference.items():
        ref = ref.double()
        diff = torch.linalg.vector_norm(gradients[name].double() - ref).item()
        ref_norm = torch.linalg.vector_norm(ref).item()
        if ref_norm < _GRAD_SMALL_NORM:
            if diff > _GRAD_ABS_TOL:
                failures[name] = diff
            continue
        relative = diff / ref_norm
        worst_relative = max(worst_relative, relative)
        if relative > _GRAD_REL_TOL:
            failures[name] = relative
    return failures, worst_relative


class TestLingBotVAReferenceParity(BaseAcceleratorDeviceTest):
    """One forward and backward pass against the reference implementation."""

    def setUp(self):
        super().setUp()
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        self.addCleanup(torch.set_float32_matmul_precision, previous)
        self.ref = _load_fixture()

    def _build_model(self) -> LingBotVAModel:
        config = dict(self.ref["model_config"])
        config["patch_size"] = tuple(config["patch_size"])
        model_config = LingBotVAModel.Config(**config)
        model = LingBotVAModel(model_config)
        adapter = LingBotVAStateDictAdapter(model_config, None)
        result = model.load_state_dict(
            adapter.from_hf(self.ref["state_dict"]), strict=False
        )
        self.assertEmpty(result.missing_keys)
        self.assertEmpty(result.unexpected_keys)
        return model.to(self.accelerator_device)

    def _run(self, model: LingBotVAModel, chunk_size: int, window_size: int):
        """Returns predictions, (video, action) losses and CPU gradients."""
        ref, device = self.ref, self.accelerator_device
        inputs = {k: v.to(device) for k, v in ref["inputs"].items()}
        patch_size = tuple(model.patch_size)
        latent_shape = tuple(inputs["noisy_latents"].shape)
        action_shape = tuple(inputs["noisy_actions"].shape)
        masks = build_attention_masks(
            latent_shape, action_shape, patch_size, chunk_size, window_size,
            text_tokens_per_sample=inputs["text_emb"].shape[1], device=device,
        )  # fmt: skip
        model.zero_grad(set_to_none=True)
        latent_pred, action_pred = model(
            inputs["noisy_latents"], inputs["cond_latents"],
            inputs["noisy_actions"], inputs["cond_actions"], inputs["text_emb"],
            inputs["latent_timesteps"], inputs["latent_cond_timesteps"],
            inputs["action_timesteps"], inputs["action_cond_timesteps"], *masks,
        )  # fmt: skip

        def weights(shift: float, timesteps: torch.Tensor) -> torch.Tensor:
            schedule = flow_matching.FlowMatchSchedule(shift).to(device)
            ids = (schedule.timesteps[None] - timesteps.reshape(-1, 1)).abs().argmin(1)
            return schedule.weights[ids].reshape(timesteps.shape)

        latent_loss = flow_matching.frame_weighted_mse(
            flow_matching.unpatchify(latent_pred, latent_shape, patch_size),
            inputs["latent_target"],
            weights(5.0, inputs["latent_timesteps"]),
            None,
        )
        _, _, num_frames, per_frame, last = action_shape
        action_loss = flow_matching.frame_weighted_mse(
            action_pred.unflatten(1, (num_frames, per_frame, last)).permute(0, 4, 1, 2, 3),
            inputs["action_target"],
            weights(1.0, inputs["action_timesteps"]),
            inputs["actions_mask"],
        )
        (latent_loss + action_loss).backward()
        gradients = {
            name: param.grad.detach().float().cpu()
            for name, param in model.named_parameters()
            if param.grad is not None
        }
        return (
            latent_pred.detach().float().cpu(),
            action_pred.detach().float().cpu(),
            latent_loss.detach().float().cpu(),
            action_loss.detach().float().cpu(),
            gradients,
        )

    def test_forward_loss_and_gradients_match_reference(self):
        ref = self.ref
        latent_pred, action_pred, latent_loss, action_loss, gradients = self._run(
            self._build_model(), ref["chunk_size"], ref["window_size"]
        )
        for name, got, want in (
            ("video prediction", latent_pred, ref["latent_pred"]),
            ("action prediction", action_pred, ref["action_pred"]),
        ):
            test_utils.check_equivalence(
                got.reshape(want.shape), want, atol=_OUTPUT_TOL, rtol=_OUTPUT_TOL, check_name=name
            )
        test_utils.check_equivalence(
            latent_loss, ref["latent_loss"], atol=_LOSS_TOL, rtol=_LOSS_TOL, check_name="video loss"
        )
        test_utils.check_equivalence(
            action_loss, ref["action_loss"], atol=_LOSS_TOL, rtol=_LOSS_TOL, check_name="action loss"
        )

        self.assertEqual(set(gradients), set(ref["gradients"]))
        failures, worst_relative = _gradient_errors(gradients, ref["gradients"])
        self.assertEmpty(failures)
        logging.info(
            "measured: max |output diff| %.3e / %.3e, |loss diff| %.3e / %.3e, "
            "worst gradient relative L2 %.3e over %d tensors",
            (latent_pred.reshape(ref["latent_pred"].shape) - ref["latent_pred"]).abs().max(),
            (action_pred.reshape(ref["action_pred"].shape) - ref["action_pred"]).abs().max(),
            (latent_loss - ref["latent_loss"]).abs(),
            (action_loss - ref["action_loss"]).abs(),
            worst_relative,
            len(gradients),
        )

    def test_gradient_check_rejects_wrong_gradients(self):
        """Negative controls: the gradient check must be able to fail."""
        ref_gradients = self.ref["gradients"]
        passing, _ = _gradient_errors(ref_gradients, ref_gradients)
        self.assertEmpty(passing)
        zeroed = {name: torch.zeros_like(g) for name, g in ref_gradients.items()}
        flipped = {name: -g for name, g in ref_gradients.items()}
        for wrong in (zeroed, flipped):
            failures, _ = _gradient_errors(wrong, ref_gradients)
            self.assertLen(failures, len(ref_gradients))

    def test_another_attention_mask_does_not_match(self):
        """Negative control: the parity bounds detect a different mask."""
        ref = self.ref
        latent_pred, _, _, _, gradients = self._run(self._build_model(), 3, 0)
        want = ref["latent_pred"]
        self.assertGreater(
            (latent_pred.reshape(want.shape) - want).abs().max().item(), 100 * _OUTPUT_TOL
        )
        failures, _ = _gradient_errors(gradients, ref["gradients"])
        self.assertNotEmpty(failures)


class TestReferenceTables(absltest.TestCase):
    """Masks, schedules and action processing against the reference dump."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ref = _load_fixture()

    def test_attention_masks_equal_reference(self):
        inputs = self.ref["inputs"]
        for setting, want in self.ref["masks"].items():
            chunk, window = (int(v) for v in setting.split(","))
            mask, cross = build_attention_masks(
                tuple(inputs["noisy_latents"].shape), tuple(inputs["noisy_actions"].shape),
                tuple(self.ref["model_config"]["patch_size"]), chunk, window,
                text_tokens_per_sample=inputs["text_emb"].shape[1],
            )  # fmt: skip
            self.assertTrue(torch.equal(mask, want["self"]), setting)
            self.assertTrue(torch.equal(cross, want["cross"]), setting)
        # The settings are different masks, so equality above is not vacuous.
        dumped = [m["self"] for m in self.ref["masks"].values()]
        self.assertFalse(torch.equal(dumped[0], dumped[1]))

    def test_schedules_equal_reference(self):
        for shift, want in self.ref["schedules"].items():
            schedule = flow_matching.FlowMatchSchedule(float(shift))
            self.assertTrue(torch.equal(schedule.sigmas, want["sigmas"]))
            self.assertTrue(torch.equal(schedule.timesteps, want["timesteps"]))
            # exp() rounds differently by host CPU, and subtracting the minimum
            # amplifies it: measured up to 4.5e-6 relative on another host.
            torch.testing.assert_close(schedule.weights, want["weights"], rtol=1e-5, atol=1e-6)
        # The two shifts are different tables, so the check is not vacuous.
        tables = list(self.ref["schedules"].values())
        self.assertGreater((tables[0]["sigmas"] - tables[1]["sigmas"]).abs().max(), 0.1)

    def test_action_processing_equals_reference(self):
        want = self.ref["actions"]
        actions, mask = datasets.process_actions(
            want["raw"].numpy(), want["frame_ids"], want["start_frame"],
            datasets.robotwin_data_config(),
        )  # fmt: skip
        self.assertTrue(torch.equal(mask, want["mask"].reshape(mask.shape)))
        torch.testing.assert_close(
            actions, want["processed"].reshape(actions.shape).to(actions.dtype), atol=1e-6, rtol=0
        )


class TestStateDictAndFlavors(absltest.TestCase):
    def test_state_dict_round_trip(self):
        model_config = model_registry("debug").model
        model = model_config.build()
        model.init_weights()  # parameters are uninitialized memory before this
        adapter = LingBotVAStateDictAdapter(model_config, None)
        state_dict = model.state_dict()
        restored = adapter.from_hf(adapter.to_hf(state_dict))
        self.assertEqual(list(restored), list(state_dict))
        for name, tensor in state_dict.items():
            self.assertTrue(torch.equal(restored[name], tensor), name)
        result = model.load_state_dict(restored, strict=False)
        self.assertEmpty(result.missing_keys)
        self.assertEmpty(result.unexpected_keys)

    def test_from_hf_drops_the_unused_convolution(self):
        model_config = model_registry("debug").model
        model = model_config.build()
        adapter = LingBotVAStateDictAdapter(model_config, None)
        released = dict(model.state_dict())
        released["patch_embedding.weight"] = torch.zeros(1)
        released["patch_embedding.bias"] = torch.zeros(1)
        self.assertEqual(set(adapter.from_hf(released)), set(model.state_dict()))

    def test_flavors(self):
        # Sizes of transformer/config.json in robbyant/lingbot-va-base.
        base = model_registry("base").model
        self.assertEqual(base.num_layers, 30)
        self.assertEqual(base.num_attention_heads * base.attention_head_dim, 3072)
        self.assertEqual(base.ffn_dim, 14336)
        with torch.device("meta"):
            model = base.build()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5_088_872_670)
        debug = model_registry("debug").model
        self.assertEqual((debug.in_channels, debug.action_dim, debug.text_dim), (48, 30, 4096))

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


class TestAttentionMask(absltest.TestCase):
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


class TestFlowMatching(absltest.TestCase):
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


class TestModel(absltest.TestCase):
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


class TestPadding(absltest.TestCase):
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
        from torchtitan.experiments.tpu.examples.lingbot_va.mask import build_attention_masks as masks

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
        from torchtitan.experiments.tpu.examples.lingbot_va.objective import prepare_batch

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


class TestActions(absltest.TestCase):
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
    absltest.main()
