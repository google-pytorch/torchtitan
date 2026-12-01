"""Tests for the spmd_safe shard check (`experiments/tpu/distributed/spmd_utils.py`)."""

from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch import nn

from torchtitan.experiments.tpu.distributed import spmd_utils


class _Block(nn.Module):
  """A block with one Linear whose weight shape the tests control."""

  def __init__(self, out_features: int, in_features: int):
    super().__init__()
    self.w1 = nn.Linear(in_features, out_features, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.w1(x)


class _Model(nn.Module):

  def __init__(self, out_features: int, in_features: int):
    super().__init__()
    self.embed = nn.Linear(in_features, in_features, bias=False)
    self.layers = nn.ModuleList(
        [_Block(out_features, in_features) for _ in range(2)]
    )


def _fake_layout(shard_dim: int | None, degree: int):
  """Stands in for `_shard_layout`: every parameter sharded on `shard_dim`.

  `shard_dim=None` models parameters that are not DTensors at all. A real
  DTensor needs a device mesh, which a single-process CPU test does not have.
  """

  def layout(param):
    if shard_dim is None:
      return None
    return tuple(param.shape), [(shard_dim, degree)]

  return layout


class SpmdSafeShardCheckTest(parameterized.TestCase):

  def test_apply_spmd_safe_returns_the_marked_module(self):
    block = _Block(8, 16)
    self.assertIs(spmd_utils.apply_spmd_safe(block), block)
    self.assertTrue(callable(block.forward))
    # Only marked modules are checked: an uneven shard here must be reported.
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 3)):
      self.assertLen(spmd_utils.find_uneven_spmd_safe_shards(block), 1)

  @parameterized.named_parameters(
      # 2112 x 2816 is Gemma 4 26B-A4B's shared-MLP weight; 128 ranks is 4x4x4.
      ("dim_0_does_not_divide", 2112, 2816, 0, 128, True),
      ("dim_1_divides", 2112, 2816, 1, 128, False),
      ("dim_0_divides", 2048, 2816, 0, 128, False),
      ("dim_0_divides_at_16_ranks", 2112, 2816, 0, 16, False),
  )
  def test_finds_uneven_shards_under_spmd_safe_modules(
      self, out_features, in_features, shard_dim, degree, expect_uneven
  ):
    model = _Model(out_features, in_features)
    for layer in model.layers:
      spmd_utils.apply_spmd_safe(layer)

    with mock.patch.object(
        spmd_utils, "_shard_layout", _fake_layout(shard_dim, degree)
    ):
      uneven = spmd_utils.find_uneven_spmd_safe_shards(model)

    if expect_uneven:
      self.assertLen(uneven, 2)
      self.assertStartsWith(uneven[0], "layers.0.w1.weight: shape (2112, 2816)")
      self.assertIn(f"dim 0 over {degree} ranks", uneven[0])
    else:
      self.assertEmpty(uneven)

  def test_ignores_uneven_shards_outside_spmd_safe_modules(self):
    """An uneven parameter whose module is not spmd_safe is not fused, so allowed."""
    model = _Model(2112, 2816)  # Nothing is marked spmd_safe.
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      self.assertEmpty(spmd_utils.find_uneven_spmd_safe_shards(model))

  def test_whole_model_mode_checks_unmarked_modules(self):
    """GraphTrainer never calls apply_spmd_safe, yet fuses every collective."""
    model = _Model(2112, 2816)  # Nothing is marked spmd_safe.
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      uneven = spmd_utils.find_uneven_spmd_safe_shards(model, whole_model=True)
    # embed is (2816, 2816) and divides; the two (2112, 2816) w1 weights do not.
    self.assertLen(uneven, 2)
    self.assertStartsWith(uneven[0], "layers.0.w1.weight: shape (2112, 2816)")

  def test_whole_model_mode_accepts_even_shards(self):
    model = _Model(2112, 2816)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(1, 128)):
      self.assertEmpty(
          spmd_utils.find_uneven_spmd_safe_shards(model, whole_model=True)
      )

  def test_whole_model_check_raises_with_graph_trainer_remedy(self):
    model = _Model(2112, 2816)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      with self.assertRaisesRegex(ValueError, "GraphTrainer"):
        spmd_utils.check_spmd_safe_shards(model, whole_model=True)
      # The same model passes the regular-trainer check: nothing is marked.
      spmd_utils.check_spmd_safe_shards(model)

  def test_ignores_parameters_that_are_not_sharded(self):
    model = _Model(2112, 2816)
    spmd_utils.apply_spmd_safe(model)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(None, 128)):
      self.assertEmpty(spmd_utils.find_uneven_spmd_safe_shards(model))

  def test_whole_model_spmd_safe_reports_each_parameter_once(self):
    """Marking the model and its layers must not report a parameter twice."""
    model = _Model(2112, 2816)
    spmd_utils.apply_spmd_safe(model)
    for layer in model.layers:
      spmd_utils.apply_spmd_safe(layer)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      uneven = spmd_utils.find_uneven_spmd_safe_shards(model)
    # embed is (2816, 2816) and 2816 = 128 * 22, so only the two w1 weights.
    self.assertLen(uneven, 2)

  def test_wrapper_that_forwards_attributes_is_not_counted_twice(self):
    """An activation-checkpoint style wrapper reaches the same weights again."""

    class _Wrapper(nn.Module):

      def __init__(self, inner: nn.Module):
        super().__init__()
        self._checkpoint_wrapped_module = inner

      def __getattr__(self, name):
        try:
          return super().__getattr__(name)
        except AttributeError:
          return getattr(self._checkpoint_wrapped_module, name)

    model = _Model(2112, 2816)
    for i, layer in enumerate(model.layers):
      spmd_utils.apply_spmd_safe(layer)
      model.layers[i] = _Wrapper(layer)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      uneven = spmd_utils.find_uneven_spmd_safe_shards(model)
    self.assertLen(uneven, 2)

  def test_check_raises_naming_the_parameters(self):
    model = _Model(2112, 2816)
    for layer in model.layers:
      spmd_utils.apply_spmd_safe(layer)
    with mock.patch.object(spmd_utils, "_shard_layout", _fake_layout(0, 128)):
      with self.assertRaisesRegex(ValueError, r"layers\.0\.w1\.weight"):
        spmd_utils.check_spmd_safe_shards(model)

  def test_check_passes_on_plain_tensors(self):
    """With real (unmocked) parameters that are not DTensors, nothing is flagged."""
    model = _Model(2112, 2816)
    spmd_utils.apply_spmd_safe(model)
    spmd_utils.check_spmd_safe_shards(model)


if __name__ == "__main__":
  absltest.main()
