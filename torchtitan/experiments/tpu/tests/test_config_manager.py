"""Unit tests for the TPU dotted-override CLI config manager."""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import io
from typing import Literal

from absl.testing import absltest

from torchtitan.config.configurable import Configurable
from torchtitan.config.override import OverrideConfig
from torchtitan.experiments.tpu import config_manager


class _Mode(enum.Enum):
  FAST = "fast"
  SLOW = "slow"


@dataclasses.dataclass
class _OptimizerCfg:
  lr: float = 1e-3
  implementation: str = "foreach"


@dataclasses.dataclass
class EmaCfg:
  decay: float = 0.99


@dataclasses.dataclass
class _OptimCfg:
  optimizer: _OptimizerCfg = dataclasses.field(default_factory=_OptimizerCfg)
  ema: EmaCfg | None = None
  max_norm: float = 1.0


@dataclasses.dataclass
class FullAC:
  mode: str = "full"


@dataclasses.dataclass
class SelectiveAC:
  mode: str = "selective"


@dataclasses.dataclass
class _TrainingCfg:
  steps: int = 10
  enable_flag: bool = False
  post_init_runs: int = 0

  def __post_init__(self) -> None:
    self.post_init_runs += 1


@dataclasses.dataclass
class _TpuCfg:
  ep_router_vpu_gather: bool | None = None
  pipeline_kinds: tuple[str, ...] | None = None
  mode: _Mode = _Mode.FAST
  precision: Literal["bf16", "fp32"] = "bf16"
  tags: list[str] = dataclasses.field(default_factory=lambda: ["a"])
  extra: dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _RootCfg(Configurable.Config):
  training: _TrainingCfg = dataclasses.field(default_factory=_TrainingCfg)
  optim: _OptimCfg = dataclasses.field(default_factory=_OptimCfg)
  tpu: _TpuCfg = dataclasses.field(default_factory=_TpuCfg)
  activation_checkpoint: FullAC | SelectiveAC | None = None
  override: OverrideConfig = dataclasses.field(default_factory=OverrideConfig)
  post_init_order: list[str] = dataclasses.field(default_factory=list)

  def __post_init__(self) -> None:
    self.post_init_order.append(f"root:{self.training.steps}")


class ConfigManagerTest(absltest.TestCase):

  def test_help_flags_exit_without_module_or_config(self) -> None:
    for flag in ("--help", "-h"):
      with self.subTest(flag=flag):
        with contextlib.redirect_stdout(io.StringIO()):
          with self.assertRaises(SystemExit) as ctx:
            config_manager.ConfigManager().parse_args([flag])
        self.assertEqual(ctx.exception.code, 0)

  def test_help_flag_in_apply_cli_overrides(self) -> None:
    for flag in ("--help", "-h"):
      with self.subTest(flag=flag):
        with contextlib.redirect_stdout(io.StringIO()):
          with self.assertRaises(SystemExit) as ctx:
            config_manager.apply_cli_overrides(_RootCfg(), [flag])
        self.assertEqual(ctx.exception.code, 0)

  def test_bool_and_negation(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(cfg, ["--training.enable-flag"])
    self.assertTrue(cfg.training.enable_flag)
    config_manager.apply_cli_overrides(cfg, ["--training.no-enable-flag"])
    self.assertFalse(cfg.training.enable_flag)
    config_manager.apply_cli_overrides(cfg, ["--training.enable-flag", "true"])
    self.assertTrue(cfg.training.enable_flag)

  def test_negation_rejects_non_boolean_fields(self) -> None:
    for flag in ("--training.no-steps", "--optim.no-ema"):
      with self.subTest(flag=flag):
        with self.assertRaisesRegex(
            config_manager.ConfigError, "only valid for boolean"
        ):
          config_manager.apply_cli_overrides(_RootCfg(), [flag])

  def test_negation_rejects_value(self) -> None:
    with self.assertRaisesRegex(
        config_manager.ConfigError, "takes no value"
    ):
      config_manager.apply_cli_overrides(
          _RootCfg(), ["--training.no-enable-flag=true"]
      )

  def test_optional_bool_bare_value_negation_and_none(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(cfg, ["--tpu.ep-router-vpu-gather"])
    self.assertIs(cfg.tpu.ep_router_vpu_gather, True)
    config_manager.apply_cli_overrides(cfg, ["--tpu.no-ep-router-vpu-gather"])
    self.assertIs(cfg.tpu.ep_router_vpu_gather, False)
    config_manager.apply_cli_overrides(
        cfg, ["--tpu.ep-router-vpu-gather", "none"]
    )
    self.assertIsNone(cfg.tpu.ep_router_vpu_gather)

  def test_optional_sequence_multi_token_and_none(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(
        cfg, ["--tpu.pipeline-kinds", "ag", "rs"]
    )
    self.assertEqual(cfg.tpu.pipeline_kinds, ("ag", "rs"))
    config_manager.apply_cli_overrides(cfg, ["--tpu.pipeline-kinds", "none"])
    self.assertIsNone(cfg.tpu.pipeline_kinds)

  def test_override_imports_equals_preserves_json(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(
        cfg, ['--override.imports=pkg.fn={"a":1,"b":2}']
    )
    self.assertEqual(cfg.override.imports, [("pkg.fn", {"a": 1, "b": 2})])

  def test_override_imports_stops_at_subcommand(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(
        cfg,
        ["--override.imports", "pkg.fn", "activation-checkpoint:full"],
    )
    self.assertEqual(cfg.override.imports, ["pkg.fn"])
    self.assertIsInstance(cfg.activation_checkpoint, FullAC)

  def test_root_aliases_and_subcommands(self) -> None:
    cfg = _RootCfg()
    config_manager.apply_cli_overrides(
        cfg,
        [
            "--optimizer.lr=0.05",
            "--training.max-norm=2.5",
            "optim.ema:emacfg",
            "--ema.decay=0.95",
        ],
    )
    self.assertEqual(cfg.optim.optimizer.lr, 0.05)
    self.assertEqual(cfg.optim.max_norm, 2.5)
    self.assertIsNotNone(cfg.optim.ema)
    self.assertEqual(cfg.optim.ema.decay, 0.95)

  def test_enum_literal_dict_and_post_init(self) -> None:
    cfg = _RootCfg()
    before_runs = cfg.training.post_init_runs
    config_manager.apply_cli_overrides(
        cfg,
        [
            "--training.steps=42",
            "--tpu.mode=SLOW",
            "--tpu.precision=fp32",
            "--tpu.extra",
            "k1",
            "1",
            "k2",
            "2",
        ],
    )
    self.assertEqual(cfg.training.steps, 42)
    self.assertEqual(cfg.tpu.mode, _Mode.SLOW)
    self.assertEqual(cfg.tpu.precision, "fp32")
    self.assertEqual(cfg.tpu.extra, {"k1": 1, "k2": 2})
    self.assertGreater(cfg.training.post_init_runs, before_runs)
    self.assertEqual(cfg.post_init_order[-1], "root:42")


if __name__ == "__main__":
  absltest.main()
