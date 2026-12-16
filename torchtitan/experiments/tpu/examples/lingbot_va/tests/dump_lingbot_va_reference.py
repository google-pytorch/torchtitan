"""Dumps golden tensors from the LingBot-VA reference for the parity test.

Runs the reference repository (https://github.com/Robbyant/lingbot-va) on a
tiny configuration and writes one file with everything
``test_lingbot_va_tpu.py`` compares against: weights, inputs, outputs, losses and
every parameter gradient of one forward and backward pass, the attention
masks, the noise schedules and processed actions. The test never imports the
reference.

Usage, from a checkout of the reference at the commit below:

    pip install diffusers==0.36.0 easydict transformers scipy einops
    python dump_lingbot_va_reference.py --reference /path/to/lingbot-va \
        --out lingbot_va_reference.pt

What is changed in the reference, and why:

- Attention kernel. The training path uses FlexAttention, which needs
  ``torch.compile`` and has no CPU backward. It is replaced by
  ``scaled_dot_product_attention`` over the dense form of the mask that the
  reference's own ``mask_mod`` defines.
- Precision. ``forward_train`` casts its inputs to bfloat16, which only works
  under the reference's mixed-precision FSDP. The cast is skipped so that the
  whole pass runs in float32.
- Unused imports of ``flash_attn``, ``wandb``, ``lerobot`` and the reference's
  inference server are stubbed.

Regenerate the fixture when the reference moves, and say so in the commit.
"""

import argparse
import importlib.machinery
import os
import subprocess
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

REFERENCE_COMMIT = "7c6ffa9"
SEED = 1234

MODEL_CONFIG = dict(
    patch_size=[1, 2, 2],
    num_attention_heads=2,
    attention_head_dim=24,
    in_channels=8,
    out_channels=8,
    action_dim=6,
    text_dim=32,
    freq_dim=32,
    ffn_dim=128,
    num_layers=2,
    cross_attn_norm=True,
    eps=1e-6,
)
# Two samples of three latent frames: 4 video and 2 action tokens per frame.
BATCH, FRAMES, HEIGHT, WIDTH, ACTIONS_PER_FRAME = 2, 3, 4, 4, 2
VALID_ACTION_CHANNELS = 4
# (chunk_size, window_size) pairs whose masks are dumped; the first one is
# used for the forward pass. Its window is shorter than the sequence.
MASK_SETTINGS = [(1, 2), (1, 64), (2, 1), (3, 0)]


def _stub(name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


def _import_reference(reference: str):
    sys.path.insert(0, os.path.join(reference, "wan_va"))
    _stub("flash_attn_interface", flash_attn_func=None)
    _stub("wandb")
    _stub("lerobot")
    _stub("lerobot.datasets")
    _stub("lerobot.datasets.lerobot_dataset", LeRobotDataset=object, LeRobotDatasetMetadata=object)
    _stub("lerobot.datasets.utils", get_episode_data_index=None)
    _stub("lerobot.datasets.compute_stats", aggregate_stats=None, compute_episode_stats=None)
    _stub("lerobot.constants", HF_LEROBOT_HOME=None)
    # The inference server, which pulls in websockets and msgpack.
    _stub("utils.sever_utils", run_async_server_mode=None)
    # Some diffusers releases fail to import next to a newer torchao; diffusers
    # only needs it for quantization, which nothing here uses.
    torchao = sys.modules.get("torchao")
    sys.modules["torchao"] = None
    try:
        import train as ref_train  # the reference's wan_va/train.py
    finally:
        if torchao is not None:
            sys.modules["torchao"] = torchao
        else:
            del sys.modules["torchao"]
    from configs import VA_CONFIGS
    from dataset.lerobot_latent_dataset import LatentLeRobotDataset
    from modules import model as ref_model
    from utils import FlowMatchScheduler, get_mesh_id

    return ref_train, ref_model, FlowMatchScheduler, get_mesh_id, LatentLeRobotDataset, VA_CONFIGS


def _use_dense_attention(flex_cls) -> None:
    def dense_block_mask(mask_mod, b, h, q_len, kv_len, device=None, _compile=False):
        zero = torch.zeros((), dtype=torch.int64)
        mask = mask_mod(zero, zero, torch.arange(q_len)[:, None], torch.arange(kv_len)[None, :])
        # Rows of the reference's length padding attend nothing; give them a
        # key so that softmax stays finite. They never reach the outputs.
        empty = ~mask.any(dim=1)
        if q_len == kv_len:
            return mask | (torch.eye(q_len, dtype=torch.bool) & empty[:, None])
        return mask | empty[:, None]

    def dense_forward(self, query, key, value, dtype=torch.bfloat16):
        mask = flex_cls.cross_attention_mask if self.is_cross else flex_cls.attention_mask
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask
        )
        return out.transpose(1, 2)

    flex_cls.compiled_create_block_mask = staticmethod(dense_block_mask)
    flex_cls.forward = dense_forward


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ref_train, ref_model, FlowMatchScheduler, get_mesh_id, RefDataset, va_configs = (
        _import_reference(args.reference)
    )
    flex = ref_model.FlexAttnFunc
    _use_dense_attention(flex)
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    # ---- model, with unit-initialized parameters perturbed
    model = ref_model.WanTransformer3DModel(attn_mode="flex", **MODEL_CONFIG).float()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("norm_q.weight", "norm_k.weight", "norm2.weight")):
                param.copy_(1.0 + 0.1 * randn(*param.shape))
            elif name.endswith("norm2.bias"):
                param.copy_(0.1 * randn(*param.shape))

    # ---- schedules
    schedules = {}
    for shift in (5.0, 1.0):
        scheduler = FlowMatchScheduler(shift=shift, sigma_min=0.0, extra_one_step=True)
        scheduler.set_timesteps(1000, training=True)
        schedules[shift] = scheduler
    latent_sched, action_sched = schedules[5.0], schedules[1.0]

    # ---- inputs
    channels, action_dim = MODEL_CONFIG["in_channels"], MODEL_CONFIG["action_dim"]
    latent_shape = (BATCH, channels, FRAMES, HEIGHT, WIDTH)
    action_shape = (BATCH, action_dim, FRAMES, ACTIONS_PER_FRAME, 1)
    actions_mask = torch.zeros(action_shape, dtype=torch.bool)
    actions_mask[:, :VALID_ACTION_CHANNELS] = True

    def frame_timesteps(scheduler):
        ids = torch.randint(0, 1000, (FRAMES,), generator=generator)
        return scheduler.timesteps[ids][None].repeat(BATCH, 1)

    inputs = {
        "noisy_latents": randn(*latent_shape),
        "cond_latents": randn(*latent_shape),
        "noisy_actions": randn(*action_shape) * actions_mask,
        "cond_actions": randn(*action_shape) * actions_mask,
        "text_emb": randn(BATCH, 512, MODEL_CONFIG["text_dim"]),
        "latent_timesteps": frame_timesteps(latent_sched),
        "latent_cond_timesteps": frame_timesteps(latent_sched),
        "action_timesteps": frame_timesteps(action_sched),
        "action_cond_timesteps": torch.zeros(BATCH, FRAMES),
        "actions_mask": actions_mask,
        "latent_target": randn(*latent_shape),
        "action_target": randn(*action_shape) * actions_mask,
    }
    chunk_size, window_size = MASK_SETTINGS[0]

    latent_grid = get_mesh_id(FRAMES, HEIGHT // 2, WIDTH // 2, t=0, f_w=1, f_shift=0, action=False)
    action_grid = get_mesh_id(FRAMES, ACTIONS_PER_FRAME, 1, t=1, f_w=1, f_shift=0, action=True)
    input_dict = {
        "latent_dict": dict(
            noisy_latents=inputs["noisy_latents"].clone(),
            latent=inputs["cond_latents"].clone(),
            timesteps=inputs["latent_timesteps"],
            cond_timesteps=inputs["latent_cond_timesteps"],
            grid_id=latent_grid[None].repeat(BATCH, 1, 1),
            text_emb=inputs["text_emb"],
            targets=inputs["latent_target"],
        ),
        "action_dict": dict(
            noisy_latents=inputs["noisy_actions"].clone(),
            latent=inputs["cond_actions"].clone(),
            timesteps=inputs["action_timesteps"],
            cond_timesteps=inputs["action_cond_timesteps"],
            grid_id=action_grid[None].repeat(BATCH, 1, 1),
            text_emb=inputs["text_emb"],
            targets=inputs["action_target"],
            actions_mask=actions_mask,
        ),
        "chunk_size": chunk_size,
        "window_size": window_size,
    }

    # ---- forward, loss and backward through the reference's own code
    tensor_to = torch.Tensor.to
    torch.Tensor.to = lambda self, *a, **k: (
        self if (a and a[0] is torch.bfloat16) else tensor_to(self, *a, **k)
    )
    try:
        latent_pred, action_pred = model.forward_train(input_dict)
    finally:
        torch.Tensor.to = tensor_to
    trainer = types.SimpleNamespace(
        patch_size=tuple(MODEL_CONFIG["patch_size"]),
        train_scheduler_latent=latent_sched,
        train_scheduler_action=action_sched,
        gradient_accumulation_steps=1,
    )
    latent_loss, action_loss = ref_train.Trainer.compute_loss(
        trainer, input_dict, (latent_pred, action_pred)
    )
    (latent_loss + action_loss).backward()
    gradients = {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    without_gradient = sorted(
        name for name, param in model.named_parameters() if param.grad is None
    )

    # ---- attention masks of the unpadded sequence, for several settings
    num_tokens = 2 * BATCH * FRAMES * ((HEIGHT // 2) * (WIDTH // 2) + ACTIONS_PER_FRAME)
    masks = {}
    for chunk, window in MASK_SETTINGS:
        flex.init_mask(latent_shape, action_shape, (128 - num_tokens % 128) % 128,
                       chunk, window, MODEL_CONFIG["patch_size"], "cpu")
        masks[f"{chunk},{window}"] = {
            "self": flex.attention_mask[:num_tokens, :num_tokens].clone(),
            "cross": flex.cross_attention_mask[:num_tokens].clone(),
        }

    # ---- action processing of the RoboTwin recipe
    robot_cfg = va_configs["robotwin_train"]
    raw = np.random.default_rng(SEED).uniform(-0.05, 0.05, size=(60, 16)).astype(np.float32)
    quats = np.random.default_rng(SEED + 1).normal(size=(60, 2, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    raw[:, 3:7], raw[:, 11:15] = quats[:, 0], quats[:, 1]
    frame_ids = list(range(2, 60, 4))
    dataset = types.SimpleNamespace(
        config=robot_cfg,
        q01=np.array(robot_cfg.norm_stat["q01"], dtype="float")[None],
        q99=np.array(robot_cfg.norm_stat["q99"], dtype="float")[None],
    )
    ref_actions, ref_actions_mask = RefDataset._action_post_process(
        dataset, 0, 60, frame_ids, torch.from_numpy(raw)
    )

    commit = subprocess.run(
        ["git", "-C", args.reference, "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if commit != REFERENCE_COMMIT:
        raise SystemExit(f"Reference is at {commit}, expected {REFERENCE_COMMIT}")
    import diffusers

    torch.save(
        {
            "provenance": {
                "repository": "https://github.com/Robbyant/lingbot-va",
                "commit": commit,
                "torch": str(torch.__version__),
                "diffusers": diffusers.__version__,
                "device": "cpu",
                "dtype": "float32",
                "seed": SEED,
                "attention": "scaled_dot_product_attention over the reference's dense mask",
            },
            "model_config": MODEL_CONFIG,
            "state_dict": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "inputs": inputs,
            "chunk_size": chunk_size,
            "window_size": window_size,
            "latent_pred": latent_pred.detach(),
            "action_pred": action_pred.detach(),
            "latent_loss": latent_loss.detach(),
            "action_loss": action_loss.detach(),
            "gradients": gradients,
            "parameters_without_gradient": without_gradient,
            "masks": masks,
            "schedules": {
                str(shift): {
                    "sigmas": s.sigmas.clone(),
                    "timesteps": s.timesteps.clone(),
                    "weights": s.linear_timesteps_weights.clone(),
                }
                for shift, s in schedules.items()
            },
            "actions": {
                "raw": torch.from_numpy(raw),
                "frame_ids": frame_ids,
                "start_frame": 0,
                "processed": ref_actions,
                "mask": ref_actions_mask,
            },
        },
        args.out,
    )
    size = os.path.getsize(args.out)
    print(f"wrote {args.out}: {size / 1e6:.2f} MB, {len(gradients)} gradients, "
          f"{len(without_gradient)} parameters without gradient, "
          f"losses {latent_loss.item():.6f} / {action_loss.item():.6f}")


if __name__ == "__main__":
    main()
