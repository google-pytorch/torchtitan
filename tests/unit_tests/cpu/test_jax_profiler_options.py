"""JaxProfiler (`experiments/tpu/profiling/jax_profiler.py`) limits SparseCore tracing: one tile of one SparseCore by
default, TT_JAX_PROFILE_SC_TILES / TT_JAX_PROFILE_SC_CORES override, and start_trace receives the options."""

import types

import pytest

jax = pytest.importorskip("jax")

from torchtitan.experiments.tpu.profiling import jax_profiler


def test_defaults_trace_one_sc_tile(monkeypatch):
  monkeypatch.delenv("TT_JAX_PROFILE_SC_TILES", raising=False)
  monkeypatch.delenv("TT_JAX_PROFILE_SC_CORES", raising=False)
  cfg = jax_profiler.profile_options().advanced_configuration
  assert cfg["tpu_num_sparse_core_tiles_to_trace"] == 1
  assert cfg["tpu_num_sparse_cores_to_trace"] == 1


def test_env_overrides(monkeypatch):
  monkeypatch.setenv("TT_JAX_PROFILE_SC_TILES", "4")
  monkeypatch.setenv("TT_JAX_PROFILE_SC_CORES", "0")
  cfg = jax_profiler.profile_options().advanced_configuration
  assert cfg["tpu_num_sparse_core_tiles_to_trace"] == 4
  assert cfg["tpu_num_sparse_cores_to_trace"] == 0


def test_start_passes_options(monkeypatch, tmp_path):
  seen = {}
  monkeypatch.setattr(jax.profiler, "start_trace", lambda d, profiler_options=None: seen.update(d=d, o=profiler_options))
  monkeypatch.setattr(jax_profiler.torch.distributed, "get_rank", lambda: 0)
  monkeypatch.setenv("RANK", "0")
  monkeypatch.setenv("TT_JAX_PROFILE_SC_TILES", "2")
  prof = types.SimpleNamespace(_config=types.SimpleNamespace(save_traces_folder=str(tmp_path)), _base_folder="",
                               _leaf_folder="", tpu_step_num=7)
  jax_profiler.JaxProfiler(prof).start()
  assert seen["d"].startswith(str(tmp_path)) and "iteration_7" in seen["d"]
  assert seen["o"].advanced_configuration["tpu_num_sparse_core_tiles_to_trace"] == 2
