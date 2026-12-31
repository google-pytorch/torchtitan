import logging
import os as os
import torch
import torchtitan.observability.profiler as profiler_tool

try:
  import jax
except ImportError:
  jax = None

logger = logging.getLogger(__name__)


def profile_options():
  """ProfileOptions for jax.profiler.start_trace.

  Every SparseCore tile emits its own trace events. With the default (all tiles of
  all SparseCores) an SC-heavy step fills the device trace buffer early: a
  DeepSeek-V3.2 128K step on TPU7x kept 0.24 s of a 32.6 s step. Trace one tile of
  one SparseCore by default (MaxText traces one tile too); override with
  TT_JAX_PROFILE_SC_TILES / TT_JAX_PROFILE_SC_CORES (0 cores = TensorCore only).
  """
  opts = jax.profiler.ProfileOptions()
  opts.advanced_configuration = {
      "tpu_num_sparse_core_tiles_to_trace": int(os.environ.get("TT_JAX_PROFILE_SC_TILES", "1")),
      "tpu_num_sparse_cores_to_trace": int(os.environ.get("TT_JAX_PROFILE_SC_CORES", "1")),
  }
  return opts


class JaxProfiler:
  """Wrapper for JAX profiler."""

  def __init__(self, profiler_instance: profiler_tool.Profiler):
    self.prof = profiler_instance

  def start(self) -> None:
    if not jax:
      return
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
      # pytype: disable=attribute-error
      # pylint: disable=protected-access
      save_folder = self.prof._config.save_traces_folder
      if "://" in save_folder or os.path.isabs(save_folder):
        trace_dir = save_folder
      else:
        trace_dir = os.path.join(self.prof._base_folder, save_folder)
      curr_trace_dir = os.path.join(
          trace_dir,
          f"iteration_{self.prof.tpu_step_num}",
          f"rank_{torch.distributed.get_rank()}",
          self.prof._leaf_folder,
      )
      # pylint: enable=protected-access
      # pytype: enable=attribute-error
      logger.info(
          "Starting JAX profiler warmup at step %d. Trace dir: %s",
          # pytype: disable=attribute-error
          self.prof.tpu_step_num,
          # pytype: enable=attribute-error
          curr_trace_dir,
      )
      if "://" not in curr_trace_dir:
        os.makedirs(curr_trace_dir, exist_ok=True)
      jax.profiler.start_trace(curr_trace_dir, profiler_options=profile_options())

  def stop(self) -> None:
    if jax:
      rank = int(os.environ.get("RANK", 0))
      if rank == 0:
        logger.info(
            "Stopping JAX profiler at step %d",
            # pytype: disable=attribute-error
            self.prof.tpu_step_num,
            # pytype: enable=attribute-error
        )
        jax.profiler.stop_trace()
