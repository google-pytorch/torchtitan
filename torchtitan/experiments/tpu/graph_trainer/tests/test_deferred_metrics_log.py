# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""CPU tests for ``tpu_config.defer_metrics_log`` (one-step-late metric logging)."""

from types import SimpleNamespace

from absl.testing import absltest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
    TpuGraphTrainer,
)
from torchtitan.observability.metrics import BaseLogger, MetricsProcessor
from torchtitan.tools.utils import NoColor
from torchtitan.trainer import Trainer

_TOKENS_PER_STEP = 8


class _FakeEngine:
    """Records when each step is dispatched; step ``k`` has loss ``k``.

    Implements both the ``forward_backward``/``optim_step`` engine API and the
    older ``prepare_step``/``forward_backward_microbatch``/``optimizer_step``
    one, so the test runs against either trainer loop.
    """

    def __init__(self, events, parallelism_context):
        self.events = events
        self.num_completed_steps = 0
        self.ntokens_seen = 0
        self.device = torch.device("cpu")
        self.parallelism_context = parallelism_context
        self.parallel_dims = parallelism_context
        self.model_parts = []
        self.lr_schedulers = SimpleNamespace(get_metrics=lambda: {"lr": 0.25})
        self.optim = SimpleNamespace(lr_schedulers=self.lr_schedulers)

    def _dispatch(self, global_valid_tokens):
        step = self.num_completed_steps + 1
        self.events.append(("dispatch", step))
        self.ntokens_seen += _TOKENS_PER_STEP
        tokens = float(global_valid_tokens)
        # Loss is normalized by the global token count, as in the real loss.
        return torch.tensor(step * _TOKENS_PER_STEP / tokens)

    def forward_backward(self, *, microbatch_groups, global_valid_tokens):
        return SimpleNamespace(loss=self._dispatch(global_valid_tokens))

    def prepare_step(self, global_valid_tokens, *, num_accumulation_steps=1):
        return global_valid_tokens

    def forward_backward_microbatch(
        self, *, microbatch_group, global_valid_tokens, accumulation_index=0
    ):
        return self._dispatch(global_valid_tokens)

    def optim_step(self):
        self.num_completed_steps += 1
        return torch.tensor(0.5 * self.num_completed_steps)

    def optimizer_step(self):
        return self.optim_step()


class _FakeMetricsProcessor:
    def __init__(self, events, log_freq):
        self.events = events
        self.log_freq = log_freq
        self.logged = {}
        self.ntokens_since_last_log = 0
        self.data_loading_times = []

    def should_log(self, step):
        return step == 1 or step % self.log_freq == 0

    def log(self, step, global_avg_loss, global_max_loss, grad_norm, extra_metrics):
        self.events.append(("log", step))
        self.logged[step] = (
            global_avg_loss,
            global_max_loss,
            grad_norm,
            extra_metrics["n_tokens_seen"],
            extra_metrics["lr"],
        )


def _local_context():
    return SimpleNamespace(dp_enabled=False, dp_cp_enabled=False)


def _make_trainer(
    cls,
    *,
    steps,
    log_freq=1,
    defer=False,
    mfu_steps=None,
    parallelism_context=None,
):
    events = []
    trainer = cls.__new__(cls)
    trainer.engine = _FakeEngine(events, parallelism_context or _local_context())
    trainer.metrics_processor = _FakeMetricsProcessor(events, log_freq)
    trainer.gradient_accumulation_steps = 1
    trainer.num_pp_microbatches = 1
    trainer.config = SimpleNamespace(
        training=SimpleNamespace(
            steps=steps, num_tokens_per_microbatch_per_dp_rank=_TOKENS_PER_STEP
        ),
        metrics=SimpleNamespace(enable_moe_routing=False),
    )
    trainer._defer_metrics_log = defer
    trainer._mfu_benchmark = (
        None
        if mfu_steps is None
        else SimpleNamespace(start_step=mfu_steps[0], final_step=mfu_steps[1])
    )
    return trainer, events


def _run(trainer, steps):
    batches = iter(
        [SimpleNamespace(num_valid_tokens=_TOKENS_PER_STEP) for _ in range(steps)]
    )
    for _ in range(steps):
        # Trainer.train_step is the loop body under test; the TPU and graph
        # trainer wrappers only add profiling, goodput, and pass hooks.
        Trainer.train_step(trainer, batches)
    trainer._flush_deferred_step_metrics()


def _d(step):
    return ("dispatch", step)


def _l(step):
    return ("log", step)


class DeferredMetricsLogTest(absltest.TestCase):
    def test_default_logs_each_step_before_the_next_dispatch(self):
        trainer, events = _make_trainer(Trainer, steps=3)
        _run(trainer, 3)
        self.assertEqual(events, [_d(1), _l(1), _d(2), _l(2), _d(3), _l(3)])

    def test_tpu_trainer_defaults_to_immediate_logging(self):
        trainer, events = _make_trainer(TpuGraphTrainer, steps=3)
        _run(trainer, 3)
        self.assertEqual(events, [_d(1), _l(1), _d(2), _l(2), _d(3), _l(3)])

    def test_defer_logs_after_next_dispatch_and_final_step_immediately(self):
        trainer, events = _make_trainer(TpuGraphTrainer, steps=4, defer=True)
        _run(trainer, 4)
        self.assertEqual(
            events,
            [_d(1), _d(2), _l(1), _d(3), _l(2), _d(4), _l(3), _l(4)],
        )
        # Each step logs its own values, not the next step's.
        for step in range(1, 5):
            avg, max_loss, grad_norm, ntokens, lr = trainer.metrics_processor.logged[
                step
            ]
            self.assertAlmostEqual(avg, float(step))
            self.assertAlmostEqual(max_loss, float(step))
            self.assertAlmostEqual(grad_norm, 0.5 * step)
            self.assertEqual(ntokens, _TOKENS_PER_STEP * step)
            self.assertEqual(lr, 0.25)
        self.assertIsNone(trainer._deferred_step_metrics)

    def test_mfu_boundaries_log_immediately(self):
        trainer, events = _make_trainer(
            TpuGraphTrainer, steps=5, defer=True, mfu_steps=(2, 5)
        )
        _run(trainer, 5)
        self.assertEqual(
            events,
            [_d(1), _d(2), _l(1), _l(2), _d(3), _d(4), _l(3), _d(5), _l(4), _l(5)],
        )

    def test_deferred_step_is_logged_on_the_next_non_log_step(self):
        trainer, events = _make_trainer(
            TpuGraphTrainer, steps=6, log_freq=2, defer=True
        )
        _run(trainer, 6)
        self.assertEqual(
            events,
            [_d(1), _d(2), _l(1), _d(3), _l(2), _d(4), _d(5), _l(4), _d(6), _l(6)],
        )

    def test_flush_logs_step_left_pending_when_training_stops_early(self):
        trainer, events = _make_trainer(TpuGraphTrainer, steps=10, defer=True)
        batches = iter([SimpleNamespace(num_valid_tokens=_TOKENS_PER_STEP)] * 2)
        Trainer.train_step(trainer, batches)
        Trainer.train_step(trainer, batches)
        self.assertEqual(events, [_d(1), _d(2), _l(1)])
        trainer._flush_deferred_step_metrics()
        self.assertEqual(events[-1], _l(2))

    def test_moe_routing_metrics_disable_deferral(self):
        trainer, _ = _make_trainer(TpuGraphTrainer, steps=3, defer=True)
        self.assertTrue(trainer._can_defer_step_metrics())
        trainer.config.metrics.enable_moe_routing = True
        self.assertFalse(trainer._can_defer_step_metrics())


class _RecordingLogger(BaseLogger):
    def __init__(self):
        self.steps = []

    def log(self, metrics, step):
        self.steps.append(step)


class _RecordingMetricsProcessor(MetricsProcessor):
    """The real ``MetricsProcessor.log``, recording the bookkeeping it sees."""

    def log(self, step, *args, **kwargs):
        self.seen[step] = (self.ntokens_since_last_log, len(self.data_loading_times))
        super().log(step, *args, **kwargs)


def _real_metrics_processor(log_freq):
    processor = _RecordingMetricsProcessor.__new__(_RecordingMetricsProcessor)
    processor.seen = {}
    processor.config = SimpleNamespace(log_freq=log_freq)
    processor.logger = _RecordingLogger()
    context = SimpleNamespace(non_data_parallel_size=1)
    # The parallelism attribute is renamed across trainer versions.
    processor.parallelism_context = context
    processor.parallel_dims = context
    processor.device_memory_monitor = SimpleNamespace(
        get_peak_stats=lambda: SimpleNamespace(
            max_active_gib=0.0,
            max_active_pct=0.0,
            max_reserved_gib=0.0,
            max_reserved_pct=0.0,
            num_alloc_retries=0,
            num_ooms=0,
        ),
        reset_peak_stats=lambda: None,
    )
    processor.color = NoColor()
    processor.gpu_peak_flops = 1e12
    processor.ntokens_since_last_log = 0
    processor.data_loading_times = []
    processor.time_last_log = 0.0
    processor.step_last_log = None
    processor.num_flops_per_token = 1
    processor.has_quantization = False
    return processor


class DeferredMetricsLogRealProcessorTest(absltest.TestCase):
    """Drives the real data-loading bookkeeping and ``MetricsProcessor.log``."""

    def _run_real(self, *, steps, log_freq, defer, mfu_steps):
        trainer, events = _make_trainer(
            TpuGraphTrainer,
            steps=steps,
            log_freq=log_freq,
            defer=defer,
            mfu_steps=mfu_steps,
        )
        trainer.metrics_processor = _real_metrics_processor(log_freq)
        batches = Trainer.microbatch_generator(
            trainer,
            [SimpleNamespace(num_valid_tokens=_TOKENS_PER_STEP)] * steps,
        )
        for _ in range(steps):
            Trainer.train_step(trainer, batches)
        trainer._flush_deferred_step_metrics()
        return trainer.metrics_processor, events

    def test_log_freq_1_mfu_start_3_twelve_steps(self):
        processor, events = self._run_real(
            steps=12, log_freq=1, defer=True, mfu_steps=(3, 12)
        )
        # Steps 3 and 12 log immediately, right after deferred steps 2 and 11
        # (the crash this guards against: an empty data_loading_times list).
        self.assertEqual(processor.logger.steps, list(range(1, 13)))
        self.assertEqual(events, [_d(step) for step in range(1, 13)])
        for step in range(1, 13):
            self.assertEqual(processor.seen[step], (_TOKENS_PER_STEP, 1), step)
        self.assertEqual(processor.ntokens_since_last_log, 0)
        self.assertEqual(processor.data_loading_times, [])

    def test_log_freq_2_counts_unlogged_steps(self):
        for defer in (False, True):
            processor, _ = self._run_real(
                steps=6, log_freq=2, defer=defer, mfu_steps=(2, 6)
            )
            self.assertEqual(processor.logger.steps, [1, 2, 4, 6])
            self.assertEqual(
                processor.seen,
                {
                    1: (_TOKENS_PER_STEP, 1),
                    2: (_TOKENS_PER_STEP, 1),
                    4: (2 * _TOKENS_PER_STEP, 2),
                    6: (2 * _TOKENS_PER_STEP, 2),
                },
            )


class DeferredMetricsLogDistributedTest(absltest.TestCase):
    """Runs the real loss reductions on a one-rank gloo group."""

    def setUp(self):
        super().setUp()
        dist.init_process_group(
            "gloo", store=dist.HashStore(), rank=0, world_size=1
        )
        self.addCleanup(dist.destroy_process_group)

    def test_deferred_reductions_match_immediate(self):
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        context = SimpleNamespace(
            dp_enabled=True,
            dp_cp_enabled=True,
            get_mesh=lambda name: mesh,
            get_optional_mesh=lambda name: mesh,
        )
        logged = {}
        for defer in (False, True):
            trainer, events = _make_trainer(
                TpuGraphTrainer, steps=3, defer=defer, parallelism_context=context
            )
            _run(trainer, 3)
            self.assertEqual(sorted(e for e in events if e[0] == "log"),
                             [_l(1), _l(2), _l(3)])
            logged[defer] = trainer.metrics_processor.logged
        self.assertEqual(logged[False], logged[True])
        self.assertAlmostEqual(logged[True][2][0], 2.0)
        self.assertEqual(logged[True][2][3], 2 * _TOKENS_PER_STEP)


if __name__ == "__main__":
    absltest.main()
