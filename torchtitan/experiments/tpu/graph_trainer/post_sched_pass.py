# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Register Lineage's max_async_overlap pass as an XLA post-scheduler transform.

Off unless ``TT_MAO_PASS=1``. The pass is ``max_async_overlap_transform.py``, copied
unmodified from maxtext (``src/maxtext/experimental/lineage/xla_transforms/``). It moves
every async collective start as early and every done as late as the schedule allows, in
the entry computation and each while body. Lineage gates the pass on a
``fsdp_prefetch``/``lineage`` marker in the HLO; here it runs on modules whose name
contains one of ``TT_MAO_MODULES`` (default ``forward_to_copy``, the training step).
A module the pass cannot reschedule (its own validation raises) keeps XLA's schedule.

The pass is a Python callback, so XLA takes the GIL for EVERY compile while it is registered.
torch_tpu compiles on its own threads, while blocking calls such as a host-to-device copy hold the GIL
on the main thread. A compile that starts while such a call is waiting therefore deadlocks:
seen in weight init, where set_rng_state -> CopyCpuToTpu waits holding the GIL, and the compile
thread waits for it while holding the Tier-2 cache flock, which the other ranks then wait on.
So the pass is registered after the trainer is built (weight init done) and cleared after
step 1. Compiles after step 1 (checkpoint save, eval, re-trace) never call it, so they cannot
hit this deadlock; a step program re-traced after step 1 keeps XLA's own schedule. Compiles
inside step 1 still call it (the step program compiled with it in earlier proxy runs). A watchdog dumps
all Python stacks and exits nonzero if step 1 has not finished ``TT_MAO_WATCHDOG_S`` seconds
(default 1800) after registration.
"""

import faulthandler
import logging
import os

logger = logging.getLogger(__name__)


_NAME = "tt_max_async_overlap"


def maybe_register(trainer=None) -> None:
  """Registers the pass for ``trainer``'s step 1 only (see the module docstring).

  With no trainer (the AOT harness, which compiles one module and runs nothing) the pass stays
  registered and no watchdog is armed.
  """
  if os.environ.get("TT_MAO_PASS") != "1":
    return
  # pylint: disable=g-import-not-at-top
  import jax.extend.xla as jex_xla
  from jax._src.lib import hlo as _hlo

  from torchtitan.experiments.tpu.graph_trainer import (
      max_async_overlap_transform as mao,
  )
  # pylint: enable=g-import-not-at-top

  names = tuple(os.environ.get("TT_MAO_MODULES", "forward_to_copy").split(","))
  seen = []

  def transform(serialized: bytes) -> bytes | None:
    module = _hlo.HloModule.from_serialized_hlo_module_proto(serialized)
    if not any(n in module.name for n in names):
      return None
    seen.append(module.name)
    try:
      results = mao.transform_module(module)
    except mao.ScheduleTransformError as e:
      logger.warning("TT_MAO_PASS %s: validation failed, schedule kept: %s", module.name, e)
      return None
    logger.info(
        "TT_MAO_PASS %s: rescheduled %d computations, %d async pairs",
        module.name, len(results), sum(len(r.pairs) for _, _, r in results),
    )
    return mao.restamp_send_recv_aggregation(
        module.as_serialized_hlo_module_proto(), [n for n, _, _ in results]
    )

  watchdog_s = int(os.environ.get("TT_MAO_WATCHDOG_S", "1800"))
  if trainer is not None:
    faulthandler.dump_traceback_later(watchdog_s, exit=True)
  jex_xla.register_hlo_module_transformation(
      transform, name=_NAME, stage=jex_xla.PipelineStage.POST_SCHEDULER, platforms="tpu",
  )
  logger.info("TT_MAO_PASS registered for modules %s until step 1 ends (watchdog %d s)",
              names, watchdog_s)

  if trainer is None:
    return
  train_step = trainer.train_step

  def train_step_then_clear(*args, **kwargs):
    train_step(*args, **kwargs)
    trainer.train_step = train_step
    jex_xla.clear_hlo_module_transformation(
        _NAME, stage=jex_xla.PipelineStage.POST_SCHEDULER, platforms="tpu"
    )
    faulthandler.cancel_dump_traceback_later()
    if not seen:
      logger.warning("TT_MAO_PASS: no %s module compiled in step 1; pass cleared unused", names)
    logger.info("TT_MAO_PASS cleared after step 1 (modules seen: %s)", seen)

  trainer.train_step = train_step_then_clear
