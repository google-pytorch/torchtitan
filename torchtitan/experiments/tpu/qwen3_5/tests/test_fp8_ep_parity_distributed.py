# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FP8 grouped-experts EP > 1 vs single-device parity for Qwen3.5 MoE on TPU.

Split out of ``test_ep_parity_distributed.py`` so each distributed test module
stays well within the per-module CI timeout.
"""

from absl.testing import absltest
from absl.testing import parameterized
from torchtitan.experiments.tpu.components.grouped_experts import TpuGroupedExperts
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.testing import base_distributed_device_test

_CPU_CONFIG_FN = (
    "torchtitan.experiments.tpu.qwen3_5.tests.test_fp8_ep_parity_distributed:"
    "cpu_reference_config"
)


def cpu_reference_config(cfg):
  """Single-device CPU reference: EP = 1 on native ``torch._grouped_mm``."""
  cfg.parallelism.expert_parallel_degree = 1
  for _, experts, _, _ in cfg.model_spec.model.traverse(
      TpuGroupedExperts.Config
  ):
    experts.use_pallas_grouped_mm = False
    experts.use_fp8_grouped_mm = False
  return cfg


_PARITY_ARGS = [
    "--optimizer.implementation=for-loop",
    "--hf_assets_path=tests/assets/tokenizer",
    "--dataloader.dataset_path=tests/assets/c4_test",
    "--training.max_context_length=128",
    "--dataloader.dataset=c4_test",
    "--training.steps=3",
    "--training.mixed_precision_param=float32",
    "--training.mixed_precision_reduce=float32",
    "--training.num_tokens_per_microbatch_per_dp_rank=256",
    "--parallelism.use_simple_fsdp",
]
_FP8_EXPERTS_CONFIG = "--config=qwen35_moe_debugmodel_fp8_experts"
# FP8 experts against the FP32 CPU reference: e4m3 forward and e5m2 gradient
# operands put per-element errors in the percent range. EP = 1 is the FP8
# baseline; every EP case has to meet the same bounds, so a stale receive-
# buffer row reaching an output, a dWeight or a scale (NaN or a skewed scale
# for a whole column) fails it.
_FP8_PARITY_TOLERANCES = dict(
    loss_atol=5e-2,
    loss_rtol=2e-2,
    grad_atol=5e-2,
    grad_rtol=1e-1,
    param_atol=2e-2,
    param_rtol=1e-2,
)


class Fp8EpParityDistributedTest(
    base_distributed_device_test.BaseDistributedDeviceTest
):

  @parameterized.named_parameters(
      ("_ep1", 1, []),
      # EP's static-size expert buffers hold stale (on TPU, NaN-filled) rows
      # past the routed count: Ring-of-Experts at EP = 2 and ragged
      # all-to-all at EP = 4 (both via `auto`), and explicit ragged at EP = 2.
      ("_ep2_auto_roe", 2, []),
      ("_ep4_auto_ragged", 4, []),
      ("_ep2_ragged", 2, ["--tpu_config.ep_transport=ragged_all_to_all"]),
      # Routing weights before W2 through the FP8 SwiGLU + W2 op.
      (
          "_ep2_scale_before_w2",
          2,
          ["--tpu_config.ep_scale_before_down_proj=True"],
      ),
      (
          "_ep4_scale_before_w2",
          4,
          ["--tpu_config.ep_scale_before_down_proj=True"],
      ),
      # Capped Ring-of-Experts buffer with routing weights before W2, and
      # 4 token chunks.
      (
          "_ep4_cap2_roe_scale_before_w2",
          4,
          [
              "--tpu_config.ep_transport=ring_of_experts",
              "--tpu_config.ep_scale_before_down_proj=True",
              "--tpu_config.ep_capacity_factor=2.0",
          ],
      ),
      (
          "_ep2_chunk4_scale_before_w2",
          2,
          [
              "--tpu_config.ep_token_chunks=4",
              "--tpu_config.ep_scale_before_down_proj=True",
          ],
      ),
      # F4a: quantize tokens to e4m3 + 1D FP32 scale before RoE all-gather.
      (
          "_ep2_roe_quant_token_ag",
          2,
          [
              "--tpu_config.ep_transport=ring_of_experts",
              "--tpu_config.ep_quantize_token_all_gather=True",
          ],
      ),
      (
          "_ep2_roe_quant_token_ag_scale_before_w2",
          2,
          [
              "--tpu_config.ep_transport=ring_of_experts",
              "--tpu_config.ep_quantize_token_all_gather=True",
              "--tpu_config.ep_scale_before_down_proj=True",
          ],
      ),
      # F4b: quantize tokens to float8_e4m3fn + FP32 scale before
      # ragged_all_to_all dispatch.
      (
          "_ep4_ragged_quant_a2a",
          4,
          [
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_quantize_ragged_all_to_all=True",
          ],
      ),
      (
          "_ep4_ragged_quant_a2a_scale_before_w2",
          4,
          [
              "--tpu_config.ep_transport=ragged_all_to_all",
              "--tpu_config.ep_quantize_ragged_all_to_all=True",
              "--tpu_config.ep_scale_before_down_proj=True",
          ],
      ),
  )
  def test_qwen3_5_moe_fp8_experts_ep_matches_single_device(
      self, ep_degree: int, extra_args: list[str]
  ):
    """FP8 experts under EP against the FP32 CPU reference (FP8 bounds)."""
    if self.accelerator_device_type != device_type.AcceleratorDeviceType.TPU:
      self.skipTest("Runs the real TPU EP collectives and FP8 kernels.")
    if self.num_devices % ep_degree:
      self.skipTest(f"EP={ep_degree} needs a multiple of {ep_degree} chips.")
    self._run_trainer_distributed_parity_test(
        config_args=[
            "--module=torchtitan.experiments.tpu.qwen3_5",
            _FP8_EXPERTS_CONFIG,
            *_PARITY_ARGS,
            f"--parallelism.expert_parallel_degree={ep_degree}",
            *extra_args,
        ],
        data_parallel_shard_degree=-1,
        tensor_parallel_degree=1,
        cpu_config_fn=_CPU_CONFIG_FN,
        **_FP8_PARITY_TOLERANCES,
    )


if __name__ == "__main__":
  absltest.main()
