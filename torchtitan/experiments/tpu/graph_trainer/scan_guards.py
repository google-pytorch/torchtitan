"""Refuse to run when ``--compile.use-scan-layers`` cannot be honoured.

Every failure mode in here is otherwise silent. The run succeeds, either
unrolled or stacked from layer 0, and the log looks like a correct scan run. So
none of these guards fall back to anything: they raise, and they name the flag
to change.
"""

from torch import nn

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.tpu.graph_trainer.layer_stack import StackedLayers


__all__ = [
    "check_scan_parallelism",
    "check_scan_was_applied",
]


def check_scan_parallelism(parallelism: ParallelismConfig) -> None:
    """Reject parallelism combinations the scan body's gather cannot handle.

    The in-body gather assumes each stacked weight is sharded on at most one
    data-parallel axis (plus ``ep`` for routed experts, which stays local).
    CP is fine: SimpleFSDP folds ``dp_shard`` and ``cp`` into that one
    ``fsdp`` axis (``get_simple_fsdp_mesh`` in
    experiments/graph_trainer/common_utils.py), so the gather still sees one
    axis. TP adds another shard axis, PP splits up the very layer range the
    scan is looping over, and HSDP with EP produces a 3-D
    ``(dp_replicate, efsdp, ep)`` expert mesh that ``plan_stacked_gathers``
    does not yet support. HSDP with CP is refused for a torch_tpu bug, not a
    limit of the gather.

    This reads the config rather than the resolved ``ParallelismContext`` because the
    config is where scan is decided, and that happens before anything is built.
    Only ``data_parallel_shard_degree`` is allowed to be negative, so the
    degrees checked here are already exact numbers.
    """
    conflicts = [
        f"--parallelism.{kind}-parallel-degree={degree}"
        for kind, degree in (
            ("tensor", parallelism.tensor_parallel_degree),
            ("pipeline", parallelism.pipeline_parallel_degree),
        )
        if degree > 1
    ]
    if conflicts:
        raise ValueError(
            "--compile.use-scan-layers does not support TP/PP, "
            f"but this run sets {', '.join(conflicts)}. Drop the flag, or set "
            "those degrees to 1."
        )
    if (
        parallelism.expert_parallel_degree > 1
        and parallelism.data_parallel_replicate_degree > 1
    ):
        raise ValueError(
            "--compile.use-scan-layers does not support HSDP with expert "
            "parallelism (3-D (dp_replicate, edp_shard, ep) expert mesh), but this "
            "run sets "
            f"--parallelism.data-parallel-replicate-degree={parallelism.data_parallel_replicate_degree} "
            f"and --parallelism.expert-parallel-degree={parallelism.expert_parallel_degree}. "
            "Drop --compile.use-scan-layers, or set one of those degrees to 1."
        )
    if (
        parallelism.context_parallel_degree > 1
        and parallelism.data_parallel_replicate_degree > 1
    ):
        raise ValueError(
            "HSDP with context parallel under scan fails to compile on current "
            "torch_tpu (device assignment mismatch, google-pytorch/torch_tpu#7708), "
            "but this run sets "
            f"--parallelism.data-parallel-replicate-degree={parallelism.data_parallel_replicate_degree} "
            f"and --parallelism.context-parallel-degree={parallelism.context_parallel_degree}. "
            "Run without --compile.use-scan-layers, or without HSDP."
        )


def check_scan_was_applied(model: nn.Module, *, use_scan_layers: bool) -> None:
    """After parallelization: did the flag actually reach anything?

    This asks the built model what it ended up with, rather than checking a
    hand-maintained list of supported lanes. A lane added later that forgets to
    wire the flag up then fails on its first run instead of going unnoticed.
    """
    if not use_scan_layers:
        return
    # Check `use_scan`, not just "is it stacked". The container can be
    # installed without scan, so a lane that did only that would otherwise
    # pass this check.
    if any(isinstance(m, StackedLayers) and m.use_scan for m in model.modules()):
        return
    raise ValueError(
        "--compile.use-scan-layers was set, but nothing in this run "
        "consulted it: the decoder layers ran one at a time. Scan is wired up "
        "only for recipes that return TpuGraphTrainer.Config."
    )
