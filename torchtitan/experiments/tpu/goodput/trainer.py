"""Goodput hooks shared by the TPU trainers."""

from typing import Any

from torchtitan.experiments.tpu.goodput import goodput
from torchtitan.experiments.tpu.goodput.checkpointer import wrap_checkpointer


def wrap_trainer_badput(trainer: Any) -> None:
  """Records a trainer's checkpoint save/restore and eval badput.

  Checkpoint saves and restores go to the library's native checkpoint buckets
  (`wrap_checkpointer`); `validator.validate` is recorded as the custom badput
  `EVAL_BADPUT`. Call it at the end of the trainer's `__init__`, after any
  checkpointer swap (e.g. Multi-Tier Checkpointing), so the checkpointer that is
  used is the one that is wrapped. A no-op when goodput is disabled.

  Args:
    trainer: A TorchTitan trainer with an `engine` (`TrainingEngine`, which
      owns `checkpointer` and `num_completed_steps`) and an optional
      `validator`.
  """
  if not goodput.enabled():
    return
  engine = trainer.engine
  wrap_checkpointer(
      getattr(engine, "checkpointer", None),
      get_step=lambda: engine.num_completed_steps,
      # maybe_wait_for_staging() runs in optimizer_step() before
      # num_completed_steps increments for the current step.
      get_staging_step=lambda: engine.num_completed_steps + 1,
  )
  validator = getattr(trainer, "validator", None)
  if validator is not None and hasattr(validator, "validate"):
    validator.validate = goodput.wrap_with_custom_badput(
        validator.validate, goodput.EVAL_BADPUT
    )
