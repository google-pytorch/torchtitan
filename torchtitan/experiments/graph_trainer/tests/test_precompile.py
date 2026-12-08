# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os as os
import pickle
import tempfile
import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from torchtitan.experiments.graph_trainer.configs import EpOverlapConfig
from torchtitan.experiments.graph_trainer.storage import DiskStorageAdapter


class TestDiskStorageAdapter(unittest.TestCase):
    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            data = pickle.dumps({"hello": "world", "values": [1, 2, 3]})

            path = storage.save("test_key", data)
            self.assertTrue(os.path.exists(path))
            self.assertTrue(storage.exists("test_key"))

            loaded = storage.load("test_key")
            self.assertEqual(data, loaded)

    def test_load_nonexistent_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            with self.assertRaises(FileNotFoundError):
                storage.load("nonexistent")

    def test_exists_false_for_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            self.assertFalse(storage.exists("missing"))

    def test_save_creates_subdirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "a", "b", "c")
            storage = DiskStorageAdapter(nested)
            data = b"test"
            path = storage.save("key", data)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(storage.load("key"), data)

    def test_delete_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            storage.save("key", b"data")
            self.assertTrue(storage.exists("key"))
            storage.delete("key")
            self.assertFalse(storage.exists("key"))

    def test_delete_nonexistent_noop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            storage.delete("nonexistent")

    def test_save_overwrites_existing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            storage.save("key", b"original")
            storage.save("key", b"updated")
            self.assertEqual(storage.load("key"), b"updated")

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            with self.assertRaises(ValueError):
                storage.save("../../escape", b"data")


@dataclass
class _StubCompileConfig:
    mode: str = "aot_fx_trace"
    backend: str = "aot_eager"
    passes: list = field(default_factory=list)
    memory_policy: str = "default"
    full_recompute_save_ops: str = ""
    ep_overlap: EpOverlapConfig = field(default_factory=EpOverlapConfig)


@dataclass
class _StubParallelDims:
    world_size: int = 8
    dp_replicate: int = 1
    dp_shard: int = 2
    cp: int = 1
    tp: int = 2
    pp: int = 2
    ep: int = 1


def _make_stub_model(params=None, buffers=None):
    """
    Build a mock model with controlled named_parameters() and
    named_buffers() for deterministic fingerprint testing.
    """
    if params is None:
        params = [
            ("layer.weight", torch.zeros(4, 4)),
            ("layer.bias", torch.zeros(4)),
        ]
    if buffers is None:
        buffers = [("running_mean", torch.zeros(4))]

    model = MagicMock()
    # Use side_effect (not return_value) so each call produces a
    # fresh iterator — just like real nn.Module methods. A single
    # return_value=iter(...) would be exhausted after the first call.
    model.named_parameters.side_effect = lambda: iter(params)
    model.named_buffers.side_effect = lambda: iter(buffers)
    return model


class TestPrecompileMain(unittest.TestCase):
    def test_validates_memory_policy_after_model_setup(self):
        from torchtitan.experiments.graph_trainer import precompile_main

        events = []
        compile_config = SimpleNamespace(mode="aot_fx_trace")
        config = SimpleNamespace(compile=compile_config)
        config_manager = MagicMock()
        config_manager.parse_args.return_value = config
        setup_result = (
            object(),
            object(),
            object(),
            compile_config,
            object(),
            object(),
            object(),
        )

        def common_setup(_config):
            events.append("setup")
            return setup_result

        def validate(actual_compile_config):
            self.assertIs(actual_compile_config, compile_config)
            self.assertEqual(events, ["setup"])
            events.append("validate")

        def precompile(*_args):
            self.assertEqual(events, ["setup", "validate"])
            events.append("precompile")

        with (
            patch.object(precompile_main, "ConfigManager", return_value=config_manager),
            patch.object(precompile_main, "_common_setup", side_effect=common_setup),
            patch.object(
                precompile_main,
                "validate_memory_policy_config",
                side_effect=validate,
            ),
            patch.object(
                precompile_main,
                "_precompile_aot_fx_trace",
                side_effect=precompile,
            ),
            patch.object(precompile_main.dist, "destroy_process_group"),
        ):
            precompile_main.main()

        self.assertEqual(events, ["setup", "validate", "precompile"])


class TestConfigFingerprint(unittest.TestCase):
    def test_deterministic(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        cfg = _StubCompileConfig()
        dims = _StubParallelDims()

        fp1 = compute_config_fingerprint(_make_stub_model(), cfg, dims)
        fp2 = compute_config_fingerprint(_make_stub_model(), cfg, dims)
        self.assertEqual(fp1, fp2)
        self.assertEqual(len(fp1), 16)

    def test_memory_policy_save_ops_sensitivity(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        dims = _StubParallelDims()
        cfg_a = _StubCompileConfig(memory_policy="full")
        cfg_b = _StubCompileConfig(
            memory_policy="full",
            full_recompute_save_ops=("layers.*.moe.router.gate :: aten.mm.dtype"),
        )

        fp_a = compute_config_fingerprint(_make_stub_model(), cfg_a, dims)
        fp_b = compute_config_fingerprint(_make_stub_model(), cfg_b, dims)
        self.assertNotEqual(fp_a, fp_b)

    def test_model_shape_sensitivity(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        cfg = _StubCompileConfig()
        dims = _StubParallelDims()

        model_a = _make_stub_model(params=[("w", torch.zeros(4, 4))], buffers=[])
        model_b = _make_stub_model(params=[("w", torch.zeros(8, 8))], buffers=[])
        fp_a = compute_config_fingerprint(model_a, cfg, dims)
        fp_b = compute_config_fingerprint(model_b, cfg, dims)
        self.assertNotEqual(fp_a, fp_b)

    def test_parallelism_sensitivity(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        cfg = _StubCompileConfig()
        model = _make_stub_model()

        dims_tp2 = _StubParallelDims(tp=2)
        dims_tp4 = _StubParallelDims(tp=4)
        fp_tp2 = compute_config_fingerprint(model, cfg, dims_tp2)
        fp_tp4 = compute_config_fingerprint(_make_stub_model(), cfg, dims_tp4)
        self.assertNotEqual(fp_tp2, fp_tp4)

    def test_compile_config_sensitivity(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        dims = _StubParallelDims()

        cfg_a = _StubCompileConfig(passes=["pass_a"])
        cfg_b = _StubCompileConfig(passes=["pass_a", "pass_b"])
        fp_a = compute_config_fingerprint(_make_stub_model(), cfg_a, dims)
        fp_b = compute_config_fingerprint(_make_stub_model(), cfg_b, dims)
        self.assertNotEqual(fp_a, fp_b)

        cfg_graph_batch = _StubCompileConfig(ep_overlap=EpOverlapConfig(enabled=True))
        cfg_graph_seq = _StubCompileConfig(
            ep_overlap=EpOverlapConfig(
                enabled=True,
                chunk_dim="seq",
                module_fqn="layers.*.moe",
            ),
        )
        fp_graph_batch = compute_config_fingerprint(
            _make_stub_model(), cfg_graph_batch, dims
        )
        fp_graph_seq = compute_config_fingerprint(
            _make_stub_model(), cfg_graph_seq, dims
        )
        self.assertNotEqual(fp_graph_batch, fp_graph_seq)

    def test_pass_order_sensitive(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        dims = _StubParallelDims()

        cfg_ab = _StubCompileConfig(passes=["a", "b"])
        cfg_ba = _StubCompileConfig(passes=["b", "a"])
        fp_ab = compute_config_fingerprint(_make_stub_model(), cfg_ab, dims)
        fp_ba = compute_config_fingerprint(_make_stub_model(), cfg_ba, dims)
        self.assertNotEqual(fp_ab, fp_ba)


class TestPrecompileLossSetup(unittest.TestCase):
    def test_chunked_loss_setup_matches_trainer_boundary(self):
        from torchtitan.experiments.graph_trainer.chunked_loss import (
            ChunkedLossWrapperWithParamGrads,
        )
        from torchtitan.experiments.graph_trainer.precompile_main import (
            _prepare_loss_for_precompile,
        )

        lm_head = torch.nn.Linear(2, 3)
        model = SimpleNamespace(lm_head=lm_head, _skip_lm_head=False)
        loss_fn = ChunkedLossWrapperWithParamGrads.Config().build()

        _prepare_loss_for_precompile(model, loss_fn)

        self.assertIs(loss_fn.lm_head, lm_head)
        self.assertTrue(model._skip_lm_head)


class TestPrecompiledFxTraceArtifact(unittest.TestCase):
    def test_loaded_artifact_supports_graph_runner(self):
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.precompile import (
            flatten_runtime_inputs,
            PrecompiledFxTraceArtifact,
        )
        from torchtitan.experiments.graph_trainer.runner import GraphRunner

        model = torch.nn.Linear(3, 2, dtype=torch.float64)
        inputs = torch.randn(4, 3, dtype=torch.float64)

        def forward(value):
            return model(value)

        traced = minimal_fx_tracer(forward, module=model)(inputs)
        example_inputs = flatten_runtime_inputs(model, (inputs,), {})
        loaded = PrecompiledFxTraceArtifact.from_traced_result(traced).to_traced_result(
            example_inputs
        )
        runner = GraphRunner(loaded, module=model)

        self.assertTrue(torch.equal(model(inputs), runner(inputs)))

    def test_rejects_trainer_owned_gradient_state(self):
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.precompile import (
            PrecompiledFxTraceArtifact,
        )

        inputs = torch.randn(2, 3)
        traced = minimal_fx_tracer(
            lambda _state, value: value.sum(),
            graph_state={"accumulator": torch.zeros_like(inputs)},
        )(inputs)

        with self.assertRaisesRegex(ValueError, "trainer-owned gradient state"):
            PrecompiledFxTraceArtifact.from_traced_result(traced)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_standalone_inductor_precompile(self):
        from torchtitan.experiments.graph_trainer.inductor_passes import (
            standalone_inductor_compilation_pass,
        )
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
            run_traced,
        )
        from torchtitan.experiments.graph_trainer.precompile import (
            flatten_runtime_inputs,
            precompile_fx_trace_load,
            precompile_fx_trace_save,
        )

        model = torch.nn.Sequential(
            torch.nn.RMSNorm(8),
            torch.nn.Linear(8, 4),
        ).cuda()

        def train_step(x, unused):
            loss = model(x).square().sum()
            return loss, *torch.autograd.grad(loss, tuple(model.parameters()))

        x = torch.randn(2, 8, device="cuda")
        unused = torch.randn(1, device="cuda")
        expected = train_step(x, unused)
        traced = minimal_fx_tracer(train_step, module=model)(x, unused)
        traced.gm = standalone_inductor_compilation_pass(
            traced.gm, traced.example_inputs
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            precompile_fx_trace_save(traced, storage)
            example_inputs = flatten_runtime_inputs(model, (x, unused), {})
            loaded = precompile_fx_trace_load(
                storage,
                expected_fingerprint="",
                example_inputs=example_inputs,
            )

        self.assertEqual(len(loaded.example_inputs), len(example_inputs))
        self.assertTrue(
            all(
                loaded_input is example_input
                for loaded_input, example_input in zip(
                    loaded.example_inputs, example_inputs, strict=True
                )
            )
        )

        with patch(
            "torch._inductor.standalone_compile",
            side_effect=AssertionError("precompiled graph must not compile again"),
        ):
            for _ in range(2):
                actual = run_traced(loaded, module=model)(x, unused)
                for actual_tensor, expected_tensor in zip(
                    actual, expected, strict=True
                ):
                    torch.testing.assert_close(actual_tensor, expected_tensor)

    def test_artifact_pickle_roundtrip(self):
        from torchtitan.experiments.graph_trainer.make_fx_tracer import SubclassLayout
        from torchtitan.experiments.graph_trainer.precompile import (
            PrecompiledFxTraceArtifact,
        )

        flat_vals, spec = torch.utils._pytree.tree_flatten({"a": torch.zeros(2)})
        artifact = PrecompiledFxTraceArtifact(
            serialized_gm=b"fake_serialized_data",
            state_fqns=["w1", "w2"],
            num_flat_inputs=4,
            input_subclass_layouts={
                0: SubclassLayout(1, None),
                1: SubclassLayout(1, None),
            },
            num_flat_outputs=2,
            output_subclass_layouts={0: SubclassLayout(1, None)},
            output_spec=spec,
            tensor_input_indices=[0, 1, 2, 3],
            config_fingerprint="test_fp_123",
        )

        data = pickle.dumps(artifact)
        loaded = pickle.loads(data)

        self.assertEqual(loaded.serialized_gm, artifact.serialized_gm)
        self.assertEqual(len(loaded.state_fqns), 2)
        self.assertEqual(loaded.num_flat_inputs, 4)
        self.assertEqual(len(loaded.input_subclass_layouts), 2)
        self.assertEqual(loaded.num_flat_outputs, 2)
        self.assertEqual(loaded.config_fingerprint, "test_fp_123")
        self.assertEqual(loaded.num_optimizer_state_inputs, 0)
        self.assertEqual(loaded.num_runtime_mesh_inputs, 0)

    def test_artifact_pickle_with_blockmask_treespec(self):
        """Verify artifact pickles when user_inputs_spec contains BlockMask.

        BlockMask's pytree context stores a _MaskModWrapper holding the
        mask_mod closure, which is not picklable. The artifact must not
        serialize user_inputs_spec (the mask_mod is already compiled into
        standalone Inductor HOPs baked into serialized_gm).
        """
        from torch.nn.attention.flex_attention import create_block_mask

        from torchtitan.experiments.graph_trainer.common_utils import (
            maybe_register_blockmask_pytree_node,
        )
        from torchtitan.experiments.graph_trainer.make_fx_tracer import TracedResult
        from torchtitan.experiments.graph_trainer.precompile import (
            PrecompiledFxTraceArtifact,
        )
        from torchtitan.models.common.attention import get_causal_mask_mod

        maybe_register_blockmask_pytree_node()

        mask_mod = get_causal_mask_mod()
        block_mask = create_block_mask(mask_mod, B=1, H=1, Q_LEN=128, KV_LEN=128)

        # Build a user_inputs_spec that includes BlockMask — this is what
        # minimal_fx_tracer produces when FlexInnerAttention is configured.
        _, blockmask_spec = torch.utils._pytree.tree_flatten(
            ((torch.zeros(2),), {"attention_masks": block_mask})
        )

        # Sanity: the raw TreeSpec itself is NOT picklable (the bug). Python
        # 3.14 raises PicklingError here; earlier versions raise AttributeError.
        with self.assertRaises((TypeError, AttributeError, pickle.PicklingError)):
            pickle.dumps(blockmask_spec)

        # Build a TracedResult with the unpicklable spec, then create
        # the artifact via from_traced_result — this must succeed because
        # user_inputs_spec is excluded from serialization.
        gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        dummy_spec = torch.utils._pytree.tree_flatten(((), {}))[1]
        traced_result = TracedResult(
            gm=gm,
            example_inputs=(),
            num_flat_inputs=0,
            input_subclass_layouts={},
            user_inputs_spec=blockmask_spec,
            tensor_input_indices=[],
            num_flat_outputs=0,
            output_subclass_layouts={},
            output_spec=dummy_spec,
            state_fqns=[],
        )

        artifact = PrecompiledFxTraceArtifact.from_traced_result(traced_result)
        data = pickle.dumps(artifact)
        loaded = pickle.loads(data)
        self.assertEqual(loaded.serialized_gm, artifact.serialized_gm)

    def test_fx_trace_save_load_fingerprint_mismatch(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            _FX_TRACE_ARTIFACT_KEY,
            precompile_fx_trace_load,
            PrecompiledFxTraceArtifact,
        )

        flat_vals, spec = torch.utils._pytree.tree_flatten({"a": torch.zeros(2)})
        artifact = PrecompiledFxTraceArtifact(
            serialized_gm=b"fake",
            state_fqns=["w"],
            num_flat_inputs=2,
            input_subclass_layouts={},
            num_flat_outputs=1,
            output_subclass_layouts={},
            output_spec=spec,
            tensor_input_indices=[0, 1],
            config_fingerprint="old_fp",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            storage.save(_FX_TRACE_ARTIFACT_KEY, pickle.dumps(artifact))

            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                precompile_fx_trace_load(
                    storage,
                    expected_fingerprint="new_fp",
                    example_inputs=(),
                )


class TestCudagraphPass(unittest.TestCase):
    """Test cudagraph_pass behavior."""

    def test_non_graphmodule_raises(self):
        """cudagraph_pass rejects non-GraphModule callables (e.g.
        OutputCode from full_inductor_compilation)."""
        from torchtitan.experiments.graph_trainer.passes import cudagraph_pass

        def plain_fn(*args):
            return args

        with self.assertRaisesRegex(TypeError, "requires a GraphModule"):
            cudagraph_pass(plain_fn, (torch.zeros(4),), static_input_indices=[0])

    def test_graphmodule_wraps_forward(self):
        """cudagraph_pass wraps gm.forward with CUDAGraphWrapper."""
        from torchtitan.experiments.graph_trainer.passes import cudagraph_pass

        gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
        example_inputs = (torch.zeros(4),)

        with patch(
            "torchtitan.experiments.graph_trainer.cudagraph.CUDAGraphWrapper"
        ) as MockWrapper:
            mock_instance = MagicMock()
            MockWrapper.return_value = mock_instance
            result = cudagraph_pass(gm, example_inputs, static_input_indices=[0])
            self.assertIs(result, gm)
            self.assertIs(gm.forward, mock_instance)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_minimal_async_ep_custom_ops_are_wrapped_by_cudagraph_pass(self):
        """MinimalAsyncEP custom ops should not force cudagraph_pass fallback."""
        import torchtitan.distributed.minimal_async_ep  # noqa: F401
        from torchtitan.experiments.graph_trainer.passes import cudagraph_pass

        def cuda_i64(*shape):
            return torch.empty(*shape, device="cuda", dtype=torch.int64)

        def cuda_f32(*shape):
            return torch.empty(*shape, device="cuda", dtype=torch.float32)

        graph = torch.fx.Graph()
        op_outputs = [
            (
                torch.ops.minimal_async_ep.dispatch.default,
                (
                    cuda_f32(16, 8),
                    cuda_i64(12),
                    cuda_i64(12),
                    cuda_i64(16),
                    cuda_i64(16),
                    cuda_i64(1),
                    cuda_i64(12),
                    cuda_i64(12),
                    cuda_i64(4),
                ),
            ),
            (
                torch.ops.minimal_async_ep.combine.default,
                (cuda_f32(4, 8), cuda_f32(12, 8)),
            ),
            (
                torch.ops.minimal_async_ep.dispatch_backward.default,
                cuda_f32(4, 8),
            ),
            (
                torch.ops.minimal_async_ep.combine_backward.default,
                (cuda_f32(16, 8), cuda_f32(12)),
            ),
        ]
        nodes = []
        for target, meta_val in op_outputs:
            node = graph.call_function(target, args=())
            node.meta["val"] = meta_val
            nodes.append(node)
        graph.output(tuple(nodes))
        gm = torch.fx.GraphModule(torch.nn.Module(), graph)

        with patch(
            "torchtitan.experiments.graph_trainer.cudagraph.CUDAGraphWrapper"
        ) as MockWrapper:
            mock_instance = MagicMock()
            MockWrapper.return_value = mock_instance
            result = cudagraph_pass(gm, (), static_input_indices=[])

            self.assertIs(result, gm)
            self.assertIs(gm.forward, mock_instance)
            MockWrapper.assert_called_once()
            _, example_inputs, static_input_indices = MockWrapper.call_args.args
            self.assertEqual(example_inputs, ())
            self.assertEqual(static_input_indices, [])


class TestCudagraphFingerprintConsistency(unittest.TestCase):
    """Test that save and load paths produce the same fingerprint.

    Both paths compute the fingerprint from the original (unmodified)
    compile_config — cudagraph stripping in precompile_main happens
    AFTER fingerprint computation, so no manual filtering is needed.
    """

    def test_cudagraph_included_in_fingerprint(self):
        """Cudagraph in passes should produce a different fingerprint
        than without cudagraph — no filtering is applied."""
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        dims = _StubParallelDims()

        cfg_with = _StubCompileConfig(passes=["full_inductor_compilation", "cudagraph"])
        cfg_without = _StubCompileConfig(passes=["full_inductor_compilation"])

        fp_with = compute_config_fingerprint(_make_stub_model(), cfg_with, dims)
        fp_without = compute_config_fingerprint(_make_stub_model(), cfg_without, dims)

        self.assertNotEqual(fp_with, fp_without)

    def test_same_config_produces_same_fingerprint(self):
        """Both save and load paths use the same unmodified config,
        so the fingerprint is identical."""
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_config_fingerprint,
        )

        dims = _StubParallelDims()

        cfg = _StubCompileConfig(passes=["full_inductor_compilation", "cudagraph"])

        fp1 = compute_config_fingerprint(_make_stub_model(), cfg, dims)
        fp2 = compute_config_fingerprint(_make_stub_model(), cfg, dims)

        self.assertEqual(fp1, fp2)


def _step_args(num_tokens, positions_dtype=torch.int64, extra=None):
    kwargs = {"positions": torch.arange(num_tokens, dtype=positions_dtype)}
    kwargs.update(extra or {})
    return (
        torch.zeros(num_tokens, dtype=torch.int64),
        torch.zeros(num_tokens, dtype=torch.int64),
        torch.tensor(float(num_tokens)),
        kwargs,
    )


class TestPrecompileInputSignature(unittest.TestCase):
    def test_tracks_shapes_dtypes_and_structure_not_values(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_input_signature,
        )

        sig = compute_input_signature(_step_args(8))
        values_changed = _step_args(8)
        values_changed[0].fill_(7)
        values_changed[2].fill_(123.0)
        self.assertEqual(sig, compute_input_signature(values_changed))
        self.assertNotEqual(sig, compute_input_signature(_step_args(6)))
        self.assertNotEqual(
            sig, compute_input_signature(_step_args(8, positions_dtype=torch.int32))
        )
        self.assertNotEqual(
            sig,
            compute_input_signature(
                _step_args(8, extra={"token_mask": torch.ones(8, dtype=torch.bool)})
            ),
        )
        self.assertIn("Tensor(8,):torch.int64:cpu", sig)

    def test_stable_across_processes_with_blockmask(self):
        """A BlockMask's mask-mod constant must not leak an address into the signature."""
        import subprocess
        import sys

        script = (
            "import torch\n"
            "from torch.nn.attention.flex_attention import and_masks\n"
            "from torchtitan.experiments.graph_trainer.common_utils import "
            "maybe_register_blockmask_pytree_node\n"
            "from torchtitan.experiments.graph_trainer.precompile import "
            "compute_input_signature\n"
            "from torchtitan.models.common.attention import create_attention_mask, "
            "get_causal_mask_mod, get_efficient_causal_mask_mod_for_packed_document\n"
            "maybe_register_blockmask_pytree_node()\n"
            "p = torch.cat([torch.arange(128), torch.arange(128)])\n"
            "mask = create_attention_mask(and_masks(get_causal_mask_mod(), "
            "get_efficient_causal_mask_mod_for_packed_document(p)), 1, None, 256, 256, "
            "device=p.device, BLOCK_SIZE=128, separate_full_blocks=True)\n"
            "x = torch.zeros(256, dtype=torch.int64)\n"
            "print(compute_input_signature((x, x, torch.tensor(1.0), "
            "{'positions': p, 'attention_masks': mask})))\n"
        )
        outputs = [
            subprocess.run(
                [sys.executable, "-c", script],
                check=True,
                capture_output=True,
                text=True,
                env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
            ).stdout
            for _ in range(2)
        ]
        self.assertIn("BlockMask", outputs[0])
        self.assertNotIn(" at 0x", outputs[0])
        self.assertEqual(outputs[0], outputs[1])

    def test_mismatch_description_names_the_leaf(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_input_signature,
            describe_input_signature_mismatch,
        )

        diff = describe_input_signature_mismatch(
            compute_input_signature(_step_args(8, positions_dtype=torch.int32)),
            compute_input_signature(_step_args(8)),
        )
        self.assertEqual(len(diff.splitlines()), 1)
        self.assertIn("torch.int32", diff)
        self.assertIn("torch.int64", diff)

    def test_artifact_keeps_signature_and_old_artifacts_read_as_empty(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            _FX_TRACE_ARTIFACT_KEY,
            PrecompiledFxTraceArtifact,
            read_precompiled_input_signature,
        )

        _, spec = torch.utils._pytree.tree_flatten({"a": torch.zeros(2)})
        artifact = PrecompiledFxTraceArtifact(
            serialized_gm=b"fake",
            state_fqns=[],
            num_flat_inputs=0,
            input_subclass_layouts={},
            num_flat_outputs=0,
            output_subclass_layouts={},
            output_spec=spec,
            tensor_input_indices=[],
            input_signature="spec: *\nleaf 0: Tensor(8,):torch.int64:cpu",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            storage = DiskStorageAdapter(tmpdir)
            self.assertIsNone(read_precompiled_input_signature(storage))
            storage.save(_FX_TRACE_ARTIFACT_KEY, pickle.dumps(artifact))
            self.assertEqual(
                read_precompiled_input_signature(storage), artifact.input_signature
            )
            # An artifact pickled before the field existed has no instance value.
            del artifact.__dict__["input_signature"]
            storage.save(_FX_TRACE_ARTIFACT_KEY, pickle.dumps(artifact))
            self.assertEqual(read_precompiled_input_signature(storage), "")

    def test_only_deserialized_graphs_are_marked_precompiled(self):
        from torchtitan.experiments.graph_trainer.make_fx_tracer import (
            minimal_fx_tracer,
        )
        from torchtitan.experiments.graph_trainer.precompile import (
            flatten_runtime_inputs,
            PrecompiledFxTraceArtifact,
        )

        model = torch.nn.Linear(3, 2)
        inputs = torch.randn(4, 3)
        traced = minimal_fx_tracer(lambda value: model(value), module=model)(inputs)
        loaded = PrecompiledFxTraceArtifact.from_traced_result(traced).to_traced_result(
            flatten_runtime_inputs(model, (inputs,), {})
        )
        self.assertFalse(traced.loaded_from_precompile)
        self.assertTrue(loaded.loaded_from_precompile)

    def test_default_passes_depend_on_graph_origin_not_the_flag(self):
        from torchtitan.experiments.graph_trainer import passes as passes_module

        config = SimpleNamespace(
            compile=SimpleNamespace(
                disable_passes=["cudagraph_pass"], precompile_artifact_dir="/artifacts"
            )
        )
        compile_pass = object()
        with patch.object(
            passes_module, "compile_time_passes", return_value=[compile_pass]
        ):
            live = passes_module.construct_default_graph_passes(
                SimpleNamespace(loaded_from_precompile=False), config
            )
            loaded = passes_module.construct_default_graph_passes(
                SimpleNamespace(loaded_from_precompile=True), config
            )
        self.assertEqual(live, [compile_pass])
        self.assertEqual(loaded, [])


class TestShouldLoadPrecompiled(unittest.TestCase):
    """GraphTrainer._should_load_precompiled: load the artifact or trace live on a cache miss."""

    def _decide(self, artifact_signature, args, *, max_traced_shapes, artifact_dir="/a"):
        from torchtitan.experiments.graph_trainer import trainer as trainer_module

        trainer = object.__new__(trainer_module.GraphTrainer)
        trainer.config = SimpleNamespace(
            compile=SimpleNamespace(
                precompile_artifact_dir=artifact_dir,
                max_traced_shapes=max_traced_shapes,
            )
        )
        with (
            patch(
                "torchtitan.experiments.graph_trainer.precompile."
                "read_precompiled_input_signature",
                return_value=artifact_signature,
            ),
            patch.object(trainer_module.logger, "warning") as warning,
        ):
            decision = trainer._should_load_precompiled(*args)
        return decision, warning.call_count

    def test_decisions(self):
        from torchtitan.experiments.graph_trainer.precompile import (
            compute_input_signature,
        )

        sig_4096 = compute_input_signature(_step_args(16))
        args_4096, args_3072 = _step_args(16), _step_args(12)
        # No artifact dir: always trace.
        self.assertEqual(
            self._decide(sig_4096, args_4096, max_traced_shapes=2, artifact_dir=""),
            (False, 0),
        )
        # One shape: always load, as before; warn when the inputs differ.
        self.assertEqual(self._decide(sig_4096, args_4096, max_traced_shapes=1), (True, 0))
        self.assertEqual(self._decide(sig_4096, args_3072, max_traced_shapes=1), (True, 1))
        self.assertEqual(self._decide("", args_3072, max_traced_shapes=1), (True, 0))
        # Several shapes: load only for the matching inputs, trace the others.
        self.assertEqual(self._decide(sig_4096, args_4096, max_traced_shapes=2), (True, 0))
        self.assertEqual(self._decide(sig_4096, args_3072, max_traced_shapes=2), (False, 0))
        # Missing artifact: let the loader raise its usual error.
        self.assertEqual(self._decide(None, args_3072, max_traced_shapes=2), (True, 0))

    def test_old_artifact_without_signature_is_rejected_for_several_shapes(self):
        with self.assertRaisesRegex(ValueError, "no input signature"):
            self._decide("", _step_args(16), max_traced_shapes=2)


if __name__ == "__main__":
    unittest.main()
