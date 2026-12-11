# Copyright 2026 Google LLC

"""Tests for loading checkpoint entries into packed/fused parameters by hand.

``state_dict()`` of a module whose checkpoint layout differs from its physical
parameter (``wqkv_packed`` exposing interleaved ``wqkv``, or ``TpuPackedFeedForward``
exposing stacked ``[2, F, D]`` ``w13``) goes through a save hook; its load hook
re-keys or flattens the entries back. A loader that copies tensors into the
model itself, like ``rl_nc_ray``'s loader, must run those hooks via
``merge_into_fused_parameters`` and write into ``named_parameters()``.
"""

import importlib.util
import pathlib

import pytest
import torch
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)

from torchtitan.components.checkpointer.utils import canonical_fqn
from torchtitan.experiments.tpu.tests import test_packed_qkv
from torchtitan.experiments.tpu.tests import test_two_proj_ffn
from torchtitan.experiments.tpu.utils import merge_into_fused_parameters


def _fused_and_packed_pairs():
  """(source, target) modules: both layouts of the FFN and of the QKV linear."""
  pairs = {}
  for kind, build in (
      (
          "ffn",
          lambda: test_two_proj_ffn._build_upstream_and_two_proj(
              bias=True, packed=True
          ),
      ),
      ("qkv", test_packed_qkv._build_fused_and_packed),
  ):
    source_fused, source_packed = build()
    target_fused, target_packed = build()
    pairs[f"{kind}_fused"] = (source_fused, target_fused)
    pairs[f"{kind}_packed"] = (source_packed, target_packed)
  return pairs


def _logical_qkv_state(module) -> dict[str, torch.Tensor]:
  """Splits a native interleaved ``wqkv`` state dict into ``wq``/``wk``/``wv``."""
  sd = _logical_state(module)
  wqkv = sd.pop("wqkv.weight")
  r_dim = module.heads_per_kv + 2
  grouped = wqkv.reshape(module.n_kv_heads, r_dim, module.head_dim, -1)
  return {
      "wq.weight": grouped[:, : module.heads_per_kv].reshape(-1, wqkv.shape[-1]).contiguous(),
      "wk.weight": grouped[:, module.heads_per_kv].reshape(-1, wqkv.shape[-1]).contiguous(),
      "wv.weight": grouped[:, module.heads_per_kv + 1].reshape(-1, wqkv.shape[-1]).contiguous(),
  }


def _logical_state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
  return {key: value.clone() for key, value in module.state_dict().items()}


def _zero_parameters(module: torch.nn.Module) -> None:
  with torch.no_grad():
    for parameter in module.parameters():
      parameter.zero_()


def _copy_into_parameters(
    module: torch.nn.Module, state_dict: dict[str, torch.Tensor]
) -> set[str]:
  """Copies as ``load_initial_hf_weights_on_cpu`` does; returns keys copied."""
  targets = {
      **module.state_dict(),
      **{canonical_fqn(name): p for name, p in module.named_parameters()},
  }
  copied = set()
  with torch.no_grad():
    for key, value in state_dict.items():
      if key in targets:
        targets[key].copy_(value)
        copied.add(key)
  return copied


@pytest.mark.parametrize(
    "kind", ["ffn_fused", "ffn_packed", "qkv_fused", "qkv_packed", "qkv_packed_logical"]
)
def test_merged_checkpoint_loads_every_fused_parameter(kind):
  logical = kind == "qkv_packed_logical"
  source, target = _fused_and_packed_pairs()["qkv_packed" if logical else kind]
  checkpoint = _logical_qkv_state(source) if logical else _logical_state(source)
  expected_keys = set(checkpoint)
  _zero_parameters(target)

  merged = merge_into_fused_parameters(target, checkpoint)
  # The checkpoint itself is not mutated.
  assert set(checkpoint) == expected_keys
  # Every merged entry is a physical parameter, and every parameter has one.
  assert merged.keys() == dict(target.named_parameters()).keys()

  copied = _copy_into_parameters(target, merged)
  assert copied == set(merged)
  test_packed_qkv._assert_state_equal(_logical_state(target), _logical_state(source))


def test_copying_interleaved_wqkv_into_state_dict_misses_packed_parameter():
  """Why the merge is needed: TpuPackedQKVLinear's state_dict entry is a copy."""
  source, target = _fused_and_packed_pairs()["qkv_packed"]
  checkpoint = _logical_state(source)
  _zero_parameters(target)

  sd = target.state_dict()
  with torch.no_grad():
    for key, value in checkpoint.items():
      sd[key].copy_(value)

  assert not target.wqkv_packed.weight.any()


def _load_weight_transfer_utils():
  """``rl_nc_ray/weight_transfer_utils.py``, loaded by path.

  Importing it as a module of the ``rl_nc_ray`` package would run the package's
  ``__init__``, which needs Ray and replaces Monarch in ``sys.modules``.
  """
  # Not `resolve()`: where the test file is a symlink (a runfiles tree), the
  # target has no `rl_nc_ray` beside it.
  path = (
      pathlib.Path(__file__).absolute().parents[1]
      / "rl_nc_ray"
      / "weight_transfer_utils.py"
  )
  spec = importlib.util.spec_from_file_location(
      "_rl_nc_ray_weight_transfer_utils", path
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.mark.parametrize(
    "kind", ["ffn_fused", "ffn_packed", "qkv_fused", "qkv_packed", "qkv_packed_logical"]
)
def test_driver_loader_merges_logical_entries_into_fused_parameters(kind):
  """``load_weights_on_driver`` loads stacked w13, wqkv, and logical wq/wk/wv."""
  logical = kind == "qkv_packed_logical"
  source, target = _fused_and_packed_pairs()["qkv_packed" if logical else kind]
  checkpoint = _logical_qkv_state(source) if logical else _logical_state(source)
  expected_keys = set(checkpoint)
  _zero_parameters(target)
  # The loader takes the vLLM wrapper, whose ``model`` is the model.
  wrapper = torch.nn.Module()
  wrapper.model = target

  _load_weight_transfer_utils().load_weights_on_driver(wrapper, checkpoint)

  # The checkpoint itself is not mutated.
  assert set(checkpoint) == expected_keys
  test_packed_qkv._assert_state_equal(
      _logical_state(target), _logical_state(source)
  )


def test_merge_uses_canonical_names_under_checkpoint_wrapper():
  source, target = _fused_and_packed_pairs()["ffn_packed"]
  checkpoint = {
      f"layers.0.{key}": value for key, value in _logical_state(source).items()
  }
  _zero_parameters(target)
  model = torch.nn.Module()
  model.layers = torch.nn.ModuleDict({"0": checkpoint_wrapper(target)})
  assert any(
      "_checkpoint_wrapped_module" in name
      for name, _ in model.named_parameters()
  )

  merged = merge_into_fused_parameters(model, checkpoint)
  assert merged.keys() == {
      canonical_fqn(name) for name, _ in model.named_parameters()
  }
  copied = _copy_into_parameters(model, merged)
  assert copied == set(merged)
  test_packed_qkv._assert_state_equal(
      _logical_state(target), _logical_state(source)
  )
