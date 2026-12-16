import json
import logging
import os
import re
from typing import Any

from torchtitan.protocols.state_dict_adapter import StateDictAdapter

from .model import LingBotVAModel

logger = logging.getLogger(__name__)

_INDEX_FILE = "diffusion_pytorch_model.safetensors.index.json"
_UNUSED_PREFIX = "patch_embedding."


class LingBotVAStateDictAdapter(StateDictAdapter):
    """Adapter for the ``transformer/`` folder of a released LingBot-VA checkpoint.

    The model keeps the checkpoint's parameter names, so both directions are
    the identity, except that ``from_hf`` drops the unused ``patch_embedding``
    convolution that the released files also hold.
    """

    def __init__(self, model_config: LingBotVAModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        index_path = os.path.join(hf_assets_path or "", _INDEX_FILE)
        if os.path.exists(index_path):
            with open(index_path) as f:
                weight_map = json.load(f)["weight_map"]
            self.fqn_to_index_mapping = {
                # File names look like `diffusion_pytorch_model-00001-of-00003...`.
                key: int(re.search(r"\d+", file_name).group(0))
                for key, file_name in weight_map.items()
                if not key.startswith(_UNUSED_PREFIX)
            }

    def to_hf(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        return dict(state_dict)

    def from_hf(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in hf_state_dict.items()
            if not key.startswith(_UNUSED_PREFIX)
        }
