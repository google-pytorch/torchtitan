# Copyright 2026 Google LLC
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Packed-document isolation in TPU recipes that run without Splash attention.

The dataloader packs several documents into each row and restarts
``positions`` at 0 for every document. Plain ``ScaledDotProductInnerAttention``
ignores ``positions`` and attends across documents; only the Splash / Tokamax
Splash patches (off by default) or a positions-aware SDPA mask them.
"""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torchtitan.experiments.tpu.deepseek_v3 import config_registry as deepseek_v3_recipes
from torchtitan.experiments.tpu.llama3 import config_registry as llama3_recipes
from torchtitan.experiments.tpu.qwen3 import config_registry as qwen3_recipes
from torchtitan.experiments.tpu.components.attention import ScaledDotProductInnerAttention

# Recipes that train on packed documents with SDPA and no Splash patch.
_RECIPES_WITHOUT_SPLASH = (
    llama3_recipes.llama3_debugmodel,
    llama3_recipes.llama3_debugmodel_checkpoint,
    llama3_recipes.llama3_1b,
    llama3_recipes.graph_trainer_llama3_debugmodel,
    qwen3_recipes.qwen3_debugmodel,
    qwen3_recipes.qwen3_moe_testmodel,
    qwen3_recipes.graph_trainer_qwen3_debugmodel,
    qwen3_recipes.graph_trainer_qwen3_moe_debugmodel,
    qwen3_recipes.graph_trainer_qwen3_moe_testmodel,
    deepseek_v3_recipes.deepseek_v3_debugmodel,
    deepseek_v3_recipes.graph_trainer_deepseek_v3_debugmodel,
)


class PackedDocumentSdpaTest(parameterized.TestCase):

  @parameterized.named_parameters(
      (recipe.__name__, recipe) for recipe in _RECIPES_WITHOUT_SPLASH
  )
  def test_recipe_without_splash_builds_no_plain_sdpa(self, recipe):
    config = recipe()
    self.assertFalse(config.splash_attention_kernel.use_splash_attention_kernel)
    self.assertFalse(
        config.splash_attention_kernel.use_tokamax_splash_attention_kernel
    )

    with torch.device("meta"):
      model = config.model.build()

    plain_sdpa = [
        name
        for name, module in model.named_modules()
        if type(module) is ScaledDotProductInnerAttention
    ]
    self.assertEmpty(plain_sdpa)

  @parameterized.named_parameters(
      (recipe.__name__, recipe)
      for recipe in (
          llama3_recipes.llama3_debugmodel,
          qwen3_recipes.qwen3_debugmodel,
          deepseek_v3_recipes.deepseek_v3_debugmodel,
      )
  )
  def test_recipe_attention_isolates_packed_documents(self, recipe):
    torch.manual_seed(0)
    model_config = recipe().model
    attention = model_config.layers[0].attention.build()
    attention.init_states()
    x = torch.randn(8, model_config.dim)
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4])  # doc 0: 0-2, doc 1: 3-7
    x_doc0_perturbed = x.clone()
    x_doc0_perturbed[:3] += 10.0

    with torch.no_grad():
      attn_meta = model_config.layers[
          0
      ].attention.inner_attention.build_attention_metadata(positions)
      out = attention(x, attn_meta, positions=positions)
      out_doc0_perturbed = attention(
          x_doc0_perturbed, attn_meta, positions=positions
      )

    torch.testing.assert_close(out_doc0_perturbed[3:], out[3:])
    # Negative control: the perturbation does reach doc 0's own outputs.
    self.assertFalse(torch.allclose(out_doc0_perturbed[:3], out[:3]))


if __name__ == "__main__":
  absltest.main()
