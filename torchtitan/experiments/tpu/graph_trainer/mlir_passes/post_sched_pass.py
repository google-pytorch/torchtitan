"""Register Lineage's max_async_overlap pass as an XLA post-scheduler transform.

Off unless ``compile.max_async_overlap``. The pass is ``max_async_overlap_transform.py``, copied
unmodified from maxtext (``src/maxtext/experimental/lineage/xla_transforms/``). It moves
every async collective start as early and every done as late as the schedule allows, in
the entry computation and each while body. Lineage gates the pass on a
``fsdp_prefetch``/``lineage`` marker in the HLO; here it runs on every TPU module
compiled in step 1 that has a while body issuing async work: the training step's scan
layer loops, whatever torch_tpu names the module (names come from Python call sites,
e.g. ``tt_jit_export_L282C0_dispatch_fx_node_add``, so they move between versions).
Eager ops, the optimizer and loop-free pass-through modules have no such body.
``compile.max_async_overlap_modules`` (substrings of the module name) further narrows
this to matching modules. A module the pass skips, or cannot reschedule (its own validation
raises), keeps XLA's schedule.

``compile.max_async_overlap_queues`` (see ``max_async_overlap_transform.AsyncPairFilter``)
moves only the matching async collectives, widened to their whole hardware queue; all
others keep XLA's positions. ``core=0`` moves only those pinned to SparseCore 0
(``compile.dual_sc_collectives``' EP collectives), ``core=1`` only SparseCore 1's (its
FSDP collectives). ``compile.max_async_overlap_move_dones=False`` hoists starts only and
leaves every done in place. By default the pass moves every pair's start and done.

The pass is a Python callback, so XLA takes the GIL for EVERY compile while it is registered.
torch_tpu compiles on its own threads, while blocking calls such as a host-to-device copy hold the GIL
on the main thread. A compile that starts while such a call is waiting therefore deadlocks:
seen in weight init, where set_rng_state -> CopyCpuToTpu waits holding the GIL, and the compile
thread waits for it while holding the Tier-2 cache flock, which the other ranks then wait on.
So the pass is registered after the trainer is built (weight init done) and cleared after
step 1. Compiles after step 1 (checkpoint save, eval, re-trace) never call it, so they cannot
hit this deadlock; a step program re-traced after step 1 keeps XLA's own schedule. Compiles
inside step 1 still call it (the step program compiled with it in earlier proxy runs). A watchdog dumps
all Python stacks and exits nonzero if step 1 has not finished ``_WATCHDOG_S`` seconds after
registration.
"""

import faulthandler
import logging

logger = logging.getLogger(__name__)


_NAME = "tt_max_async_overlap"
# Seconds step 1 (trace + compile of the step modules) may take before the watchdog fires.
_WATCHDOG_S = 1800


def maybe_register(compile_config, trainer=None) -> None:
  """Registers the pass for ``trainer``'s step 1 only (see the module docstring).

  ``compile_config`` is the ``TpuGraphTrainerCompileConfig``; nothing happens unless its
  ``max_async_overlap`` is set. With no trainer (the AOT harness, which compiles one module
  and runs nothing) the pass stays registered and no watchdog is armed.
  """
  if not compile_config.max_async_overlap:
    return
  # pylint: disable=g-import-not-at-top
  import jax.extend.xla as jex_xla
  from jax._src.lib import hlo as _hlo

  from torchtitan.experiments.tpu.graph_trainer.mlir_passes import (
      max_async_overlap_transform as mao,
  )
  # pylint: enable=g-import-not-at-top

  names = compile_config.max_async_overlap_modules
  pair_filter = mao.AsyncPairFilter.parse(",".join(compile_config.max_async_overlap_queues))
  move_dones = compile_config.max_async_overlap_move_dones
  filtered = pair_filter is not None or not move_dones
  seen = []

  def transform(serialized: bytes) -> bytes | None:
    module = _hlo.HloModule.from_serialized_hlo_module_proto(serialized)
    if names and not any(n in module.name for n in names):
      return None
    if not mao.async_issuing_body_names(module):
      return None
    seen.append(module.name)
    try:
      if filtered:
        results = mao.transform_module(module, pair_filter=pair_filter, move_dones=move_dones)
      else:
        results = mao.transform_module(module)
    except mao.ScheduleTransformError as e:
      logger.warning("max_async_overlap %s: validation failed, schedule kept: %s", module.name, e)
      return None
    if filtered:
      for computation, _, result in results:
        logger.info(
            "max_async_overlap %s/%s: moved %d async pairs, kept %d in place"
            " (queues=%s, move_dones=%d)",
            module.name, computation, len(result.pairs), len(result.skipped_pairs),
            ",".join(pair_filter.tokens) if pair_filter else "all", move_dones,
        )
    logger.info(
        "max_async_overlap %s: rescheduled %d computations, %d async pairs",
        module.name, len(results), sum(len(r.pairs) for _, _, r in results),
    )
    return mao.restamp_send_recv_aggregation(
        module.as_serialized_hlo_module_proto(), [n for n, _, _ in results]
    )

  if trainer is not None:
    faulthandler.dump_traceback_later(_WATCHDOG_S, exit=True)
  jex_xla.register_hlo_module_transformation(
      transform, name=_NAME, stage=jex_xla.PipelineStage.POST_SCHEDULER, platforms="tpu",
  )
  logger.info("max_async_overlap registered for modules %s, queues %s, move_dones=%d until"
              " step 1 ends (watchdog %d s)", names or "all",
              pair_filter.tokens if pair_filter else "all", move_dones, _WATCHDOG_S)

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
      logger.warning("max_async_overlap: no module with an async-issuing loop compiled in step 1"
                     " (filter %s); pass cleared unused", names or "none")
    logger.info("max_async_overlap cleared after step 1 (modules seen: %s)", seen)

  trainer.train_step = train_step_then_clear
