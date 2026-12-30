"""TPU lane for torchtitan experiments.

This package contains TPU-specific training infrastructure, model variants
(conformer, flux, qwen3, ...), and the gmain entry point.
"""

from torchtitan.experiments.tpu import utils as _tpu_utils
from torchtitan.experiments.tpu.components.remat_patch import patch_torch_remat_tpu_placeholder as _patch_torch_remat_tpu_placeholder
from torchtitan.experiments.tpu.qwen3_5 import attn_gym_stub as _attn_gym_stub  # pylint: disable=unused-import

_patch_torch_remat_tpu_placeholder()
