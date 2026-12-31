"""One shard axis per stack, not one per holder.

Sharding every stack on dim 1 breaks once the mesh is wider than dim 1 of some
stack: ``data_parallel`` quietly replicates that parameter, and the run OOMs
with nothing pointing at the cause. Qwen3-235B hits this at 129 ranks, where
the expert stacks' dim 1 is ``num_experts = 128``.

A fake process group is enough: the failure is about mesh size, not devices.
"""

import contextlib
import types
import unittest
import unittest.mock

import torch
import torch.distributed as dist
from absl.testing import absltest
from torch import nn
from torch.distributed.tensor import (
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Replicate,
    Shard,
)
from torch.fx.experimental.proxy_tensor import make_fx
from torch.testing._internal.distributed.fake_pg import FakeStore

from torchtitan.experiments.graph_trainer.simple_fsdp import data_parallel
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    _shard_dim,
    LayerStackHolder,
)
from torchtitan.experiments.tpu.graph_trainer import scan_fsdp
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import plan_stacked_gathers


N_LAYERS = 94

# Qwen3-235B-A22B's stacked parameters, layer axis in front.
Q235_STACKS = {
    "moe__experts__w1_EDF": (N_LAYERS, 128, 4096, 1536),
    "moe__experts__w2_EFD": (N_LAYERS, 128, 1536, 4096),
    "moe__experts__w3_EDF": (N_LAYERS, 128, 4096, 1536),
    "moe__router__gate__weight": (N_LAYERS, 128, 4096),
    "attention__qkv_linear__wqkv": (N_LAYERS, 9216, 4096),
    "attention_norm__weight": (N_LAYERS, 4096),
    "attention__q_norm__weight": (N_LAYERS, 128),
}

# Axis 1 is num_experts = 128 in these; everything else divides on axis 1.
FLATTENED = [
    n for n in Q235_STACKS if n.startswith(("moe__experts__", "moe__router__"))
]


def _pick(shape, degree):
    return _shard_dim(torch.empty(shape, device="meta"), degree)


@contextlib.contextmanager
def _fake_pg(world):
    dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=world)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _holder(shapes=Q235_STACKS, device="meta"):
    """The stacks, as `unregister_and_allocate` leaves them (zeros if real)."""
    holder = LayerStackHolder()
    for name, shape in shapes.items():
        holder.register_parameter(
            name, nn.Parameter(torch.zeros(shape, device=device))
        )
    return holder


def _shard(holder, mesh, style="fully_shard"):
    """`configure_qwen_simple_fsdp_shard_dims` + `apply_simple_fsdp`, in order."""
    degree = mesh.size(mesh.ndim - 1)
    holder.flatten_for(degree)
    data_parallel(holder, mesh, style, shard_dim=holder.plan_shard_dims(degree))
    holder.build_split_meshes()
    return holder


@contextlib.contextmanager
def _sharded_holder(world, shapes=Q235_STACKS, shard_dim=None):
    """The stacks, wrapped by SimpleFSDP on a `world`-wide fake mesh."""
    with _fake_pg(world):
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("fsdp",))
        holder = _holder(shapes)
        if shard_dim is None:
            _shard(holder, mesh)
        else:
            data_parallel(holder, mesh, "fully_shard", shard_dim=shard_dim)
        yield holder


class TestShardDimPicker(unittest.TestCase):
    """Exercises `_shard_dim` directly (the fallback for unflattened stacks)."""

    def test_dim_one_is_kept_whenever_it_divides(self):
        # Every published 235B number was taken at 128 ranks on dim 1. Moving a
        # stack off dim 1 there would make the comparison not one.
        for name, shape in Q235_STACKS.items():
            if shape[1] % 128 == 0:
                self.assertEqual(_pick(shape, 128), 1, name)

    def test_every_expert_stack_takes_the_same_axis_at_512_ranks(self):
        # Both hidden axes of every expert stack divide 512, and the unrolled
        # path puts all three on the same one (its dim 1, this dim 2). Taking
        # the widest instead would send w2_EFD to dim 3 by itself.
        for name in Q235_STACKS:
            if name.startswith("moe__experts__"):
                self.assertEqual(_pick(Q235_STACKS[name], 512), 2, name)

    def test_an_expert_stack_moves_off_num_experts_past_128_ranks(self):
        # Dim 1 is the 128 experts. By 2048 only w2_EFD's minor axis still
        # divides, so it is the one stack that has to leave dim 2.
        self.assertEqual(_pick(Q235_STACKS["moe__experts__w1_EDF"], 2048), 2)
        self.assertEqual(_pick(Q235_STACKS["moe__experts__w2_EFD"], 2048), 3)

    def test_a_gather_off_dim_zero_is_transposed_onto_dim_zero(self):
        # `funcol`'s fast path needs every axis before the gather axis to be
        # size 1, and a layer slice starts with `num_experts`. Off dim 0 it
        # would fall back to `cat(chunk(t, world_size))`; the transpose has to
        # both avoid that and reassemble on the axis the caller asked for.
        shard = torch.arange(3 * 4 * 6).reshape(3, 4, 6).float()
        ranks = 4

        def fake_all_gather(x, gather_dim, group, tag=""):
            self.assertEqual(gather_dim, 0, "gathered off dim 0")
            return torch.cat([x] * ranks, dim=0)

        with unittest.mock.patch.object(
            scan_fsdp, "_orig_all_gather_single", fake_all_gather
        ):
            out = scan_fsdp._movedim_all_gather_tensor(shard, 2, "group")
        self.assertTrue(torch.equal(out, torch.cat([shard] * ranks, dim=2)))

    def test_gather_slice_reaches_funcol_through_spmd_types(self):
        # The body's real path is `gather_slice -> spmd.all_gather ->
        # funcol.all_gather_tensor`, and the TPU transpose/fold lives in the
        # `funcol` override. `spmd_types` has to still arrive there -- by
        # attribute, at call time -- or the override silently stops applying.
        # Gather off dim 0 so the transpose is observable, and check the
        # backward lands in `funcol.reduce_scatter_tensor` the same way.
        ranks = 4
        shard = (
            torch.arange(3 * 4 * 6, dtype=torch.float32)
            .reshape(3, 4, 6)
            .requires_grad_(True)
        )
        seen = []

        def fake_all_gather(x, gather_dim, group, tag=""):
            seen.append(("all_gather", gather_dim, group))
            return torch.cat([x] * ranks, dim=0)

        def fake_reduce_scatter(x, reduceOp, scatter_dim, group, tag=""):
            seen.append(("reduce_scatter", scatter_dim, group))
            return x.chunk(ranks, dim=0)[0] * ranks

        with _fake_pg(ranks):
            mesh = init_device_mesh("cpu", (ranks,), mesh_dim_names=("fsdp",))
            group = mesh.get_group(0)
            spec = scan_fsdp.ScanFSDPSpec(
                group_name=group.group_name,
                group=group,
                param_dtype=None,
                reduce_dtype=None,
                sharded=True,
                gather_dim=2,
            )
            with (
                unittest.mock.patch.object(
                    scan_fsdp, "_orig_all_gather_single", fake_all_gather
                ),
                unittest.mock.patch.object(
                    scan_fsdp, "_orig_reduce_scatter_single", fake_reduce_scatter
                ),
            ):
                whole = scan_fsdp.gather_slice(shard, spec)
                self.assertTrue(
                    torch.equal(whole, torch.cat([shard] * ranks, dim=2))
                )
                grad_out = torch.randn_like(whole)
                whole.backward(grad_out)

        # Both collectives went through the override: on dim 0, with the
        # group `spmd_types` was handed (not a name it resolved itself).
        self.assertEqual(
            [(kind, dim) for kind, dim, _ in seen],
            [("all_gather", 0), ("reduce_scatter", 0)],
        )
        for _, _, seen_group in seen:
            self.assertIs(seen_group, group)
        self.assertTrue(
            torch.equal(shard.grad, grad_out.chunk(ranks, dim=2)[0] * ranks)
        )

    def test_native_tpu_ag_dim_alignment_is_dtype_aware(self):
        # 8-bit FP8 tensors pack 32 rows per TPU sublane tile, so [32, 112, 4096]
        # (112 % 32 == 16) is aligned for BF16/FP32 (% 8) but not for FP8 (% 32).
        self.assertTrue(
            scan_fsdp._is_native_tpu_ag_dim_aligned((32, 112, 4096), 1, itemsize=2)
        )
        self.assertFalse(
            scan_fsdp._is_native_tpu_ag_dim_aligned((32, 112, 4096), 1, itemsize=1)
        )
        self.assertTrue(
            scan_fsdp._is_native_tpu_ag_dim_aligned((16, 224, 4096), 1, itemsize=1)
        )
        self.assertTrue(
            scan_fsdp._is_native_tpu_ag_dim_aligned((32, 32, 7168), 1, itemsize=1)
        )

    def test_native_reduce_scatter_dim_routing_and_alignment_fallback(self):
        # Under scan_native_all_gather_dim, aligned 3D TPU tensors scatter directly
        # via torch.ops.tpu._reduce_scatter_dim, while unaligned shards fall
        # back to movedim + _orig_reduce_scatter_single.
        native_calls = []
        fallback_calls = []

        class _FakeTpuTensor:

            def __init__(self, real: torch.Tensor):
                self._real = real
                self.device = types.SimpleNamespace(type="tpu")

            @property
            def shape(self):
                return self._real.shape

            @property
            def ndim(self):
                return self._real.ndim

            def element_size(self):
                return self._real.element_size()

            def contiguous(self):
                return self._real.contiguous()

            def movedim(self, src, dst):
                return self._real.movedim(src, dst)

        def fake_native_rs(x, reduce_op, scatter_dim, group_size, group_name):
            native_calls.append(
                (tuple(x.shape), reduce_op, scatter_dim, group_size, group_name)
            )
            return x.chunk(group_size, dim=scatter_dim)[0]

        def fake_fallback_rs(x, reduceOp, scatter_dim, group, tag=""):
            fallback_calls.append((tuple(x.shape), reduceOp, scatter_dim))
            return x.chunk(4, dim=0)[0]

        fake_tpu_ns = types.SimpleNamespace(
            _reduce_scatter_dim=types.SimpleNamespace(
                default=fake_native_rs
            )
        )
        with (
            unittest.mock.patch.object(
                scan_fsdp, "_native_all_gather_dim", True
            ),
            unittest.mock.patch.object(
                scan_fsdp, "_resolve_tpu_group", return_value=(4, "g0")
            ),
            unittest.mock.patch.object(
                scan_fsdp, "_orig_reduce_scatter_single", fake_fallback_rs
            ),
            unittest.mock.patch.object(
                torch.ops, "tpu", fake_tpu_ns, create=True
            ),
        ):
            # Aligned BF16: shard_shape=(32, 32, 1024) >= 1M elems, 32 % 8 == 0.
            aligned = torch.empty(
                32, 128, 1024, dtype=torch.bfloat16, device="meta"
            )
            out_native = scan_fsdp._movedim_reduce_scatter_tensor(
                _FakeTpuTensor(aligned), "sum", 1, "g0"
            )
            self.assertEqual(tuple(out_native.shape), (32, 32, 1024))
            self.assertEqual(
                native_calls, [((32, 128, 1024), "sum", 1, 4, "g0")]
            )
            self.assertEqual(fallback_calls, [])

            # Unaligned FP8: shard_shape=(32, 112, 1024) >= 1M elems, but
            # 112 % 32 != 0 -> falls back to movedim + _orig_reduce_scatter_single.
            unaligned_fp8 = torch.empty(
                32, 448, 1024, dtype=torch.float8_e4m3fn, device="meta"
            )
            out_fb = scan_fsdp._movedim_reduce_scatter_tensor(
                _FakeTpuTensor(unaligned_fp8), "sum", 1, "g0"
            )
            self.assertEqual(tuple(out_fb.shape), (32, 112, 1024))
            self.assertEqual(len(native_calls), 1)
            self.assertEqual(fallback_calls, [((448, 32, 1024), "sum", 0)])

    def test_mixed_precision_reduces_every_hop_in_reduce_dtype(self):
        # `param_dtype=bf16, reduce_dtype=f32`, with f32 and bf16 master
        # weights. Each hop is its own autograd Function, and autograd casts a
        # hop's incoming gradient to that hop's output dtype; a bf16 tensor
        # between two hops would round the first reduction's f32 result before
        # the second. Every backward collective must see an f32 input that is
        # not just bf16 values widened, and the gradient must match `main`'s
        # single-function arithmetic bitwise: grad -> f32 -> reduce-scatter ->
        # all-reduce on the shard axis -> all-reduce on the replicate axis ->
        # shard dtype. The all-reduce mock depends on its group so the test
        # also sees the order of the two axes.
        shard_ranks, rep_ranks = 4, 2
        seen = []

        def fake_reduce_scatter(x, reduceOp, scatter_dim, group, tag=""):
            seen.append(x)
            return sum(x.chunk(shard_ranks, dim=0))

        def fake_all_reduce(x, reduceOp, group, tag="", **_):
            seen.append(x)
            # The other rank's partial, not bf16-exact, and different per
            # axis so that reducing the axes in the wrong order shows.
            return x + x / 3 if group is rep_pg else x * 1.25 + 1 / 7

        def reference_grad(grad_out, sharded, groups, master_dtype):
            g = grad_out.float()
            if sharded:
                g = fake_reduce_scatter(g, "sum", 0, None)
            for group in groups:
                g = fake_all_reduce(g, "sum", group)
            return g.to(master_dtype)

        with _fake_pg(shard_ranks * rep_ranks):
            mesh = init_device_mesh(
                "cpu", (rep_ranks, shard_ranks), mesh_dim_names=("replicate", "fsdp")
            )
            rep_pg, pg = mesh.get_group(0), mesh.get_group(1)
            # (spec kwargs, all-reduce groups in `main`'s order)
            cases = {
                "fsdp": (dict(sharded=True), ()),
                "hsdp": (
                    dict(
                        sharded=True,
                        replicate_group_name=rep_pg.group_name,
                        replicate_group=rep_pg,
                    ),
                    (rep_pg,),
                ),
                "replicated_2_axes": (
                    dict(
                        sharded=False,
                        replicate_group_name=rep_pg.group_name,
                        replicate_group=rep_pg,
                    ),
                    (pg, rep_pg),
                ),
            }
            for master_dtype in (torch.float32, torch.bfloat16):
                for name, (kwargs, groups) in cases.items():
                    with self.subTest(name, master_dtype=master_dtype):
                        spec = scan_fsdp.ScanFSDPSpec(
                            group_name=pg.group_name,
                            group=pg,
                            param_dtype=torch.bfloat16,
                            reduce_dtype=torch.float32,
                            **kwargs,
                        )
                        torch.manual_seed(0)
                        shard = torch.randn(8, 16, dtype=master_dtype, requires_grad=True)
                        seen.clear()
                        with (
                            unittest.mock.patch.object(
                                scan_fsdp, "_orig_reduce_scatter_single", fake_reduce_scatter
                            ),
                            unittest.mock.patch.object(
                                scan_fsdp.funcol, "all_reduce", fake_all_reduce
                            ),
                        ):
                            whole = scan_fsdp.gather_slice(shard, spec)
                            self.assertEqual(whole.dtype, torch.bfloat16)
                            grad_out = torch.randn_like(whole)
                            whole.backward(grad_out)

                        self.assertEqual(len(seen), int(spec.sharded) + len(groups))
                        for x in seen:
                            self.assertEqual(x.dtype, torch.float32)
                        # Only the first reduction's input is bf16-valued (it is
                        # the bf16 grad widened); later ones are sums and must
                        # not be.
                        for x in seen[1:]:
                            self.assertFalse(torch.equal(x, x.bfloat16().float()))
                        seen.clear()
                        expected = reference_grad(grad_out, spec.sharded, groups, master_dtype)
                        self.assertEqual(shard.grad.dtype, master_dtype)
                        self.assertTrue(torch.equal(shard.grad, expected))

    def test_a_spec_without_its_resolved_group_is_refused(self):
        # Resolving a group by name is the C++ call Dynamo cannot trace inside
        # the scan body, so a spec that would force the body to do it has to
        # fail here, at construction, not later at trace time.
        with _fake_pg(2):
            mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",))
            group = mesh.get_group(0)
            with self.assertRaisesRegex(ValueError, "group_name and group"):
                scan_fsdp.ScanFSDPSpec(
                    group_name=group.group_name,
                    group=None,
                    param_dtype=None,
                    reduce_dtype=None,
                    sharded=True,
                )
            with self.assertRaisesRegex(ValueError, "replicate_group_name"):
                scan_fsdp.ScanFSDPSpec(
                    group_name=group.group_name,
                    group=group,
                    param_dtype=None,
                    reduce_dtype=None,
                    sharded=True,
                    replicate_group_name=group.group_name,
                )
            # And the no-mesh spec is still spellable.
            scan_fsdp.ScanFSDPSpec(
                group_name="",
                group=None,
                param_dtype=None,
                reduce_dtype=None,
                sharded=False,
            )

    def test_fold_survives_strides_that_change_between_trace_and_replay(self):
        # TorchTPU traces against fake strides and replays with its own. The
        # fused loss's `lm_head` gradient is contiguous in the first and
        # transposed in the second (128 or 256 ranks put it on Shard(0) with
        # 1002 or 501 rows/rank, so it folds), and a `.contiguous()` traced as
        # a no-op left `view` to fail at replay. Trace contiguous, replay
        # transposed.
        ranks = 4
        rows, cols = 26, 1024  # per rank; 26 rows -> k = 4
        with _fake_pg(ranks):
            mesh = init_device_mesh("cpu", (ranks,), mesh_dim_names=("fsdp",))
            group_name = mesh.get_group(0).group_name

            def fake_all_gather(x, gather_dim, group, tag=""):
                return torch.cat([x] * ranks, dim=0)

            def fake_reduce_scatter(x, reduceOp, scatter_dim, group, tag=""):
                return x.chunk(ranks, dim=0)[0] * ranks

            cases = (
                (
                    lambda x: scan_fsdp._movedim_all_gather_tensor(x, 0, group_name),
                    (rows, cols),
                    lambda x: torch.cat([x] * ranks, dim=0),
                ),
                (
                    lambda x: scan_fsdp._movedim_reduce_scatter_tensor(
                        x, "sum", 0, group_name
                    ),
                    (rows * ranks, cols),
                    lambda x: x.chunk(ranks, dim=0)[0] * ranks,
                ),
            )
            with (
                unittest.mock.patch.object(
                    scan_fsdp, "_orig_all_gather_single", fake_all_gather
                ),
                unittest.mock.patch.object(
                    scan_fsdp, "_orig_reduce_scatter_single", fake_reduce_scatter
                ),
            ):
                for collective, shape, expected in cases:
                    traced = make_fx(collective)(torch.zeros(shape))
                    transposed = torch.randn(shape[::-1]).t()
                    self.assertFalse(transposed.is_contiguous())
                    out = torch.fx.Interpreter(traced).run(transposed)
                    self.assertTrue(torch.equal(out, expected(transposed)))

    def test_the_layer_axis_is_never_chosen(self):
        for name, shape in Q235_STACKS.items():
            for degree in (128, 1024, 2048, 4096):
                self.assertNotEqual(_pick(shape, degree), 0, f"{name} @ {degree}")
        # And a stack with no other axis is refused, not sharded on dim 0.
        with self.assertRaises(ValueError):
            _pick((N_LAYERS,), 128)

    def test_configure_simple_fsdp_shard_dims_allows_narrow_hidden_axis_for_replication(
        self,
    ):
        # Llama 3 8B at 8192 ranks: `[128256, 4096]` has `128256 % 8192 != 0`
        # and `4096 < 8192`. Setting `_fsdp_shard_dim = 1` lets `data_parallel`
        # downgrade `Shard(1)` to `Replicate()`.
        model = nn.Module()
        model.tok_embeddings = nn.Embedding(128256, 4096, device="meta")
        model.lm_head = nn.Linear(4096, 128256, bias=False, device="meta")
        pdims = unittest.mock.MagicMock(dp_shard=8192, cp=1)
        with self.assertLogs(scan_fsdp.logger, level="WARNING") as cm:
            moved = scan_fsdp.configure_simple_fsdp_shard_dims(model, pdims)
        self.assertTrue(
            any(
                "tok_embeddings.weight" in msg and "replicate" in msg
                for msg in cm.output
            )
        )
        self.assertEqual(moved, ["tok_embeddings", "lm_head"])
        self.assertEqual(model.tok_embeddings._fsdp_shard_dim, 1)
        self.assertEqual(model.lm_head._fsdp_shard_dim, 1)
        with _fake_pg(8192):
            mesh = init_device_mesh("cpu", (8192,), mesh_dim_names=("fsdp",))
            data_parallel(
                model.tok_embeddings,
                mesh,
                "fully_shard",
                shard_dim=model.tok_embeddings._fsdp_shard_dim,
            )
            self.assertEqual(
                model.tok_embeddings._parameters["weight"].placements,
                (Replicate(),),
            )
        # Still refuses when `shape[1] >= fsdp_degree` and neither axis divides.
        bad = nn.Module()
        bad.tok_embeddings = nn.Embedding(128256, 6144, device="meta")
        with self.assertRaises(ValueError):
            scan_fsdp.configure_simple_fsdp_shard_dims(
                bad, unittest.mock.MagicMock(dp_shard=4096, cp=1)
            )

    def test_subtile_two_d_gather_and_scatter_fold_minor_axis_to_align_tiles(
        self,
    ):
        # For 2-D weight shards `[rows, cols]`, when `rows % 8 != 0` (e.g.
        # Llama 405B w1/w3 at 26 rows/rank, Qwen3 wqkv at 9 rows/rank, or
        # Llama 70B wk/wv at 4 cols/rank on gather_dim=1), `_movedim_*` folds
        # `k = 8 // gcd(rows, 8)` from `cols` into `rows` so XLA sees an
        # 8-row-aligned collective.
        ranks = 4
        with _fake_pg(ranks):
            mesh = init_device_mesh("cpu", (ranks,), mesh_dim_names=("fsdp",))
            group = mesh.get_group(0)
            for shape, gather_dim, expected_folded in (
                ((26, 1024), 0, (104, 256)),
                ((9, 1024), 0, (72, 128)),
                ((1024, 4), 1, (8, 512)),
            ):
                shard = (
                    torch.arange(shape[0] * shape[1], dtype=torch.float32)
                    .reshape(shape)
                    .requires_grad_(True)
                )
                seen_gather_shapes = []
                seen_scatter_shapes = []

                def fake_all_gather(x, gather_dim, group, tag=""):
                    self.assertEqual(gather_dim, 0)
                    seen_gather_shapes.append(tuple(x.shape))
                    return torch.cat([x] * ranks, dim=0)

                def fake_reduce_scatter(
                    x, reduceOp, scatter_dim, group, tag=""
                ):
                    self.assertEqual(scatter_dim, 0)
                    seen_scatter_shapes.append(tuple(x.shape))
                    return x.chunk(ranks, dim=0)[0] * ranks

                spec = scan_fsdp.ScanFSDPSpec(
                    group_name=group.group_name,
                    group=group,
                    param_dtype=None,
                    reduce_dtype=None,
                    sharded=True,
                    gather_dim=gather_dim,
                )
                with (
                    unittest.mock.patch.object(
                        scan_fsdp, "_orig_all_gather_single", fake_all_gather
                    ),
                    unittest.mock.patch.object(
                        scan_fsdp,
                        "_orig_reduce_scatter_single",
                        fake_reduce_scatter,
                    ),
                ):
                    whole = scan_fsdp.gather_slice(shard, spec)
                    expected_whole = torch.cat([shard] * ranks, dim=gather_dim)
                    self.assertEqual(
                        tuple(whole.shape), tuple(expected_whole.shape)
                    )
                    self.assertTrue(torch.equal(whole, expected_whole))
                    grad_out = torch.randn_like(whole)
                    whole.backward(grad_out)

                self.assertEqual(seen_gather_shapes, [expected_folded])
                self.assertEqual(
                    seen_scatter_shapes,
                    [(expected_folded[0] * ranks, expected_folded[1])],
                )
                expected_grad = (
                    grad_out.chunk(ranks, dim=gather_dim)[0] * ranks
                )
                self.assertTrue(torch.equal(shard.grad, expected_grad))


class TestQ235Placements(unittest.TestCase):
    """What ``data_parallel`` and the scan body's plan end up with."""

    def test_a_dict_places_exactly_like_the_int_it_repeats(self):
        # Every other `data_parallel` caller passes an int, so the dict has to
        # be a superset of that path and not a second one beside it.
        def placements(shard_dim):
            with _sharded_holder(128, shard_dim=shard_dim) as holder:
                return {n: p.placements for n, p in holder._parameters.items()}

        self.assertEqual(
            placements(1), placements({name: 1 for name in Q235_STACKS})
        )

    def test_an_already_distributed_parameter_is_refused(self):
        # A DTensor here means EP or TP ran first, and `ReplicateComputation`
        # would re-wrap it with the module-level axis, losing the per-stack one.
        with _fake_pg(8):
            mesh = init_device_mesh("cpu", (8,), mesh_dim_names=("fsdp",))
            holder = LayerStackHolder()
            holder.register_parameter(
                "w",
                nn.Parameter(
                    distribute_tensor(
                        torch.empty(4, 16, device="meta"), mesh, (Shard(1),)
                    )
                ),
            )
            with self.assertRaises(NotImplementedError):
                data_parallel(holder, mesh, "fully_shard", shard_dim={"w": 1})

    def test_hsdp_plans_off_the_shard_axis_not_the_whole_mesh(self):
        # `dp_replicate=16, dp_shard=128` is how 235B reaches 8k chips. Only the
        # shard axis splits the tensor, so only its width may pick the dim.
        with _fake_pg(2048):
            mesh = init_device_mesh(
                "cpu", (16, 128), mesh_dim_names=("dp_replicate", "fsdp")
            )
            holder = _shard(_holder(), mesh, "hybrid_shard")
            for name, spec in plan_stacked_gathers(holder).items():
                self.assertTrue(spec.sharded, name)
                self.assertEqual(spec.gather_dim, 0, name)  # dim 1 still divides


class TestFlattenedStacks(unittest.TestCase):
    """Past ``num_experts`` ranks, stacks ``[L, E, X, ...]`` become ``[L, E*X, ...]``."""

    def _flattened(self, holder):
        return sorted(holder.layer_shapes)

    def test_nothing_is_flattened_while_num_experts_divides(self):
        with _sharded_holder(128) as holder:
            self.assertEqual(self._flattened(holder), [])
            for name, shape in Q235_STACKS.items():
                self.assertEqual(tuple(holder._parameters[name].shape), shape, name)

    def test_axes_one_and_two_are_flattened(self):
        for world in (256, 2048):
            with self.subTest(world=world), _sharded_holder(world) as holder:
                self.assertEqual(self._flattened(holder), sorted(FLATTENED))
                plan = plan_stacked_gathers(holder)
                for name in FLATTENED:
                    layers, a, b, *rest = Q235_STACKS[name]
                    param = holder._parameters[name]
                    self.assertEqual(
                        tuple(param.shape), (layers, a * b, *rest), name
                    )
                    self.assertEqual(param.placements[-1], Shard(1), name)
                    self.assertEqual(
                        tuple(holder.layer_shapes[name]), (a, b, *rest)
                    )
                    # The point of flattening: no transpose around the gather.
                    self.assertEqual(plan[name].gather_dim, 0, name)
                for name in set(Q235_STACKS) - set(FLATTENED):
                    self.assertEqual(
                        tuple(holder._parameters[name].shape), Q235_STACKS[name]
                    )

    def test_a_shard_spanning_two_experts_is_not_flattened(self):
        # 192 ranks: neither 128 % 192 nor 192 % 128, so a rank's rows would
        # straddle experts and have no DTensor spelling in [E, X, ...].
        with _sharded_holder(192) as holder:
            self.assertEqual(self._flattened(holder), [])

    def test_reflattening(self):
        # The same degree again is a no-op; fewer ranks is refused.
        holder = _holder()
        first = holder.flatten_for(256)
        params = dict(holder._parameters)
        self.assertEqual(holder.flatten_for(256), first)
        self.assertEqual(dict(holder._parameters), params)
        with self.assertRaises(ValueError):
            holder.flatten_for(128)

    def test_an_already_sharded_stack_is_left_unflattened(self):
        # TP/EP distributed it first; flattening would need a redistribute.
        with _fake_pg(256):
            mesh = init_device_mesh("cpu", (256,), mesh_dim_names=("fsdp",))
            holder = LayerStackHolder()
            stack = distribute_tensor(
                torch.empty(2, 128, 512, 8, device="meta"), mesh, (Shard(2),)
            )
            holder.register_parameter("w1", nn.Parameter(stack))
            holder.flatten_for(256)
            self.assertEqual(
                tuple(holder._parameters["w1"].shape), (2, 128, 512, 8)
            )
            self.assertEqual(holder.layer_shapes, {})
            self.assertEqual(holder.plan_shard_dims(256), {"w1": 2})

    def test_layer_view_hsdp(self):
        # Under hybrid_shard the replicate axis stays in front, untouched.
        with _fake_pg(512):
            mesh = init_device_mesh(
                "cpu", (2, 256), mesh_dim_names=("dp_replicate", "fsdp")
            )
            holder = _shard(_holder(), mesh, "hybrid_shard")
            for name in FLATTENED:
                shape = holder.layer_shapes[name]
                view = holder.as_layer_shape(name, holder._parameters[name][0])
                self.assertEqual(tuple(view.shape), tuple(shape), name)
                self.assertEqual(
                    tuple(view.placements), (Replicate(), Shard(0), Shard(1))
                )
                # The same local rows, not a copy: 2 ranks per expert, so
                # rank 0 holds the first half of expert 0.
                self.assertEqual(
                    tuple(view.to_local().shape),
                    (1, shape[1] // 2, *shape[2:]),
                    name,
                )
            # One split mesh, built eagerly and shared by every view.
            self.assertEqual(len(holder.split_meshes), 1)

    def test_layer_view_writes_land_in_the_stack(self):
        # Real tensors: what init_states and load_state_dict do to a view has
        # to show up in the stack. [2 layers, 2 entries, 4, 3] over 4 ranks:
        # 2 ranks per entry, so rank 0 holds rows 0-1 of entry 0 of each layer.
        with _fake_pg(4):
            mesh = init_device_mesh("cpu", (4,), mesh_dim_names=("fsdp",))
            holder = _shard(_holder({"w1": (2, 2, 4, 3)}, device="cpu"), mesh)
            stack = holder._parameters["w1"]
            view = holder.as_layer_shape("w1", stack[0])
            self.assertEqual(tuple(view.shape), (2, 4, 3))

            with torch.no_grad():
                nn.init.constant_(view, 7.0)  # a DTensor op, like init_states
            torch.testing.assert_close(
                stack.to_local()[0], torch.full_like(stack.to_local()[0], 7.0)
            )
            self.assertEqual(stack.to_local()[1].abs().sum().item(), 0.0)

            src = torch.arange(6.0).reshape(1, 2, 3)
            with torch.no_grad():  # load_state_dict copies DTensor to DTensor
                view.copy_(
                    DTensor.from_local(
                        src,
                        view.device_mesh,
                        view.placements,
                        shape=view.shape,
                        stride=view.stride(),
                    )
                )
            torch.testing.assert_close(stack.to_local()[0], src.reshape(2, 3))


class TestReplicate1DParams(unittest.TestCase):
    """Tests `replicate_1d_params` replication + outside-scan grad AR hoisting."""

    def test_replicates_true_1d_norms_only_and_keeps_flattened_router_sharded(self):
        # DeepSeek-V3-like stacks at 512 ranks: router gate [58, 256, 7168]
        # gets flattened by `flatten_for(512)` into [58, 1835008] (ndim == 2!),
        # so `plan_shard_dims` MUST check `name in self.layer_shapes` BEFORE
        # `param.ndim == 2` and keep the router gate sharded on dim 1.
        dsv3_shapes = {
            "moe__router__gate__weight": (58, 256, 7168),
            "attention__wq_b__weight": (58, 24576, 1536),
            "attention_norm__weight": (58, 7168),
            "ffn_norm__weight": (58, 7168),
            "attention__q_norm__weight": (58, 1536),
            "attention__kv_norm__weight": (58, 512),
        }
        with _fake_pg(512):
            mesh = init_device_mesh("cpu", (512,), mesh_dim_names=("fsdp",))
            holder = LayerStackHolder(replicate_1d_params=True)
            for name, shape in dsv3_shapes.items():
                holder.register_parameter(
                    name, nn.Parameter(torch.zeros(shape, device="meta"))
                )
            holder.flatten_for(512)
            # Router gate is flattened to 2D; verify the trap condition holds!
            self.assertIn("moe__router__gate__weight", holder.layer_shapes)
            self.assertEqual(
                holder._parameters["moe__router__gate__weight"].ndim, 2
            )

            plan = holder.plan_shard_dims(512)
            self.assertEqual(plan["moe__router__gate__weight"], 1)
            self.assertEqual(plan["attention__wq_b__weight"], 1)
            for norm_name in (
                "attention_norm__weight",
                "ffn_norm__weight",
                "attention__q_norm__weight",
                "attention__kv_norm__weight",
            ):
                self.assertIsNone(plan[norm_name], norm_name)

            data_parallel(holder, mesh, "fully_shard", shard_dim=plan)
            self.assertEqual(
                tuple(holder._parameters["moe__router__gate__weight"].placements),
                (Shard(1),),
            )
            self.assertEqual(
                tuple(holder._parameters["attention__wq_b__weight"].placements),
                (Shard(1),),
            )
            for norm_name in (
                "attention_norm__weight",
                "ffn_norm__weight",
                "attention__q_norm__weight",
                "attention__kv_norm__weight",
            ):
                p = holder._parameters[norm_name]
                self.assertEqual(tuple(p.placements), (Replicate(),), norm_name)
                self.assertEqual(
                    tuple(p.to_local().shape), dsv3_shapes[norm_name], norm_name
                )

            fsdp_plan = plan_stacked_gathers(holder)
            self.assertTrue(fsdp_plan["moe__router__gate__weight"].sharded)
            self.assertTrue(fsdp_plan["attention__wq_b__weight"].sharded)
            for norm_name in (
                "attention_norm__weight",
                "ffn_norm__weight",
                "attention__q_norm__weight",
                "attention__kv_norm__weight",
            ):
                self.assertFalse(fsdp_plan[norm_name].sharded, norm_name)
                self.assertIsNotNone(fsdp_plan[norm_name].group, norm_name)

    def test_hoist_replicated_xs_preserves_fsdp_plan_and_reduces_once(self):
        # Verify `_hoist_replicated_xs`:
        # 1. Never mutates `self.fsdp_plan` across repeated calls.
        # 2. Strips collective groups from `body_plan` while preserving
        #    `param_dtype` (so per-layer bf16 cast stays inside the body).
        # 3. Triggers exactly one backward all-reduce on the full `[L, D]`
        #    stack outside the scan body, with exact gradient parity.
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            LayerStack,
        )

        class _NormLinear(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.norm_w = nn.Parameter(torch.ones(d))
                self.proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                return self.proj(x * self.norm_w)

        ranks = 4
        with _fake_pg(ranks):
            mesh = init_device_mesh("cpu", (ranks,), mesh_dim_names=("fsdp",))
            layers = nn.ModuleDict({str(i): _NormLinear(8) for i in range(3)})
            holder = LayerStackHolder(replicate_1d_params=True)
            stack = LayerStack(layers, holder)
            stack.unregister_and_allocate()
            holder.flatten_for(ranks)
            data_parallel(
                holder,
                mesh,
                "fully_shard",
                shard_dim=holder.plan_shard_dims(ranks),
            )
            stack.fsdp_plan = plan_stacked_gathers(holder)
            orig_plan = dict(stack.fsdp_plan)
            self.assertFalse(orig_plan["norm_w"].sharded)
            self.assertIsNotNone(orig_plan["norm_w"].group)

            # Call `_hoist_replicated_xs` twice: `self.fsdp_plan` must stay intact.
            for _ in range(2):
                xs = {
                    "norm_w": holder._parameters["norm_w"]
                    .to_local()
                    .detach()
                    .requires_grad_(True),
                    "proj__weight": holder._parameters["proj__weight"]
                    .to_local()
                    .detach()
                    .requires_grad_(True),
                }
                body_plan = stack._hoist_replicated_xs(xs)
                self.assertEqual(stack.fsdp_plan, orig_plan)
                self.assertIsNone(body_plan["norm_w"].group)
                self.assertEqual(body_plan["norm_w"].group_name, "")
                self.assertEqual(
                    body_plan["norm_w"].param_dtype, orig_plan["norm_w"].param_dtype
                )
                # Sharded stack stays untouched in body_plan.
                self.assertEqual(
                    body_plan["proj__weight"], orig_plan["proj__weight"]
                )

    @unittest.mock.patch(
        "torchtitan.distributed.parallelism_context.device_type", "cpu"
    )
    def test_scan_replicate_1d_params_gradient_parity_and_single_hoisted_ar(
        self,
    ):
        # End-to-end traced `use_scan=True` parity test (bf16 compute, fp32
        # master weights & fp32 grad reduce) on a 4-rank fake mesh:
        # - `replicate_1d_params=True` must emit ZERO 1D norm collectives inside
        #   the scan body and EXACTLY ONE `[L, D]` float32 all-reduce outside.
        # - Forward outputs and all parameter gradients (both 1D norm and 2D
        #   linear) must match the `replicate_1d_params=False` baseline.
        from torch._functorch import partitioners
        from torchtitan.experiments.tpu.components import scan_backward_patch
        from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
            LayerStack,
        )

        self.assertTrue(scan_backward_patch.apply_scan_reverse_backward_patch())

        class _NormLinear(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.norm_w = nn.Parameter(torch.ones(d))
                self.proj = nn.Linear(d, d, bias=False)

            def forward(self, x):
                return x + self.proj(x * self.norm_w)

        ranks = 4
        n_layers = 3
        dim = 8
        torch.manual_seed(17)
        # Repeat the per-rank chunk across `ranks` so `fake_ag` (`cat([t]*ranks)`)
        # reconstructs the exact same full tensor as the replicated parameter.
        init_norm = (
            torch.randn(n_layers, dim // ranks, dtype=torch.float32) * 0.2 + 1.0
        ).repeat(1, ranks)
        init_proj = (
            torch.randn(n_layers, dim // ranks, dim, dtype=torch.float32) * 0.1
        ).repeat(1, ranks, 1)
        x_base = torch.randn(2, 4, dim, dtype=torch.bfloat16)
        grad_out = torch.randn(2, 4, dim, dtype=torch.bfloat16)

        def _run(replicate_1d: bool):
            torch._dynamo.reset()
            ar_calls = []
            captured = []
            orig_partition = partitioners.min_cut_rematerialization_partition

            def capture_partition(joint, inputs, **kwargs):
                fw, bw = orig_partition(joint, inputs, **kwargs)
                captured.append((fw, bw))
                return fw, bw

            def fake_ag(t, gather_dim, group, tag=""):
                del gather_dim, group, tag
                return torch.cat([t] * ranks, dim=0)

            def fake_rs(t, reduceOp, scatter_dim, group, tag=""):
                del reduceOp, scatter_dim, group, tag
                # Multiply by `ranks` as if all `ranks` ranks held identical
                # gradients, matching `fake_ar` below.
                return t.chunk(ranks, dim=0)[0] * ranks

            def fake_ar(t, reduceOp, group, tag="", **_):
                del reduceOp, group, tag
                ar_calls.append((tuple(t.shape), t.dtype))
                return t * ranks

            with _fake_pg(ranks):
                mesh = init_device_mesh("cpu", (ranks,), mesh_dim_names=("fsdp",))
                layers = nn.ModuleDict(
                    {str(i): _NormLinear(dim) for i in range(n_layers)}
                )
                holder = LayerStackHolder(replicate_1d_params=replicate_1d)
                stack = LayerStack(layers, holder)
                stack.unregister_and_allocate()
                with torch.no_grad():
                    holder._parameters["norm_w"].copy_(init_norm)
                    holder._parameters["proj__weight"].copy_(init_proj)
                holder.flatten_for(ranks)
                data_parallel(
                    holder,
                    mesh,
                    "fully_shard",
                    shard_dim=holder.plan_shard_dims(ranks),
                    mp_policy=types.SimpleNamespace(
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                        param_dtype_override_fn=None,
                    ),
                )
                x = x_base.detach().clone().requires_grad_(True)
                with (
                    unittest.mock.patch.object(
                        scan_fsdp, "_orig_all_gather_single", fake_ag
                    ),
                    unittest.mock.patch.object(
                        scan_fsdp, "_orig_reduce_scatter_single", fake_rs
                    ),
                    unittest.mock.patch.object(
                        scan_fsdp.funcol, "all_reduce", fake_ar
                    ),
                    unittest.mock.patch.object(
                        partitioners,
                        "min_cut_rematerialization_partition",
                        capture_partition,
                    ),
                ):
                    out = stack.run(
                        x,
                        use_scan=True,
                        replicate_1d_params=replicate_1d,
                    )
                    (out * grad_out).sum().backward()
                norm_grad = holder._parameters["norm_w"].grad.to_local().clone()
                proj_grad = (
                    holder._parameters["proj__weight"].grad.to_local().clone()
                )
                return out.detach(), x.grad.clone(), norm_grad, proj_grad, captured, ar_calls

        out_ref, dx_ref, gnorm_ref, gproj_ref, cap_ref, ar_ref = _run(False)
        out_opt, dx_opt, gnorm_opt, gproj_opt, cap_opt, ar_opt = _run(True)

        # Forward and backward parity (note: `gnorm_ref` is rank 0's 1/ranks
        # slice of the full `[n_layers, dim]` gradient `gnorm_opt`).
        torch.testing.assert_close(out_opt, out_ref, rtol=0, atol=0)
        torch.testing.assert_close(dx_opt, dx_ref, rtol=0, atol=0)
        torch.testing.assert_close(gproj_opt, gproj_ref, rtol=0, atol=0)
        self.assertEqual(tuple(gnorm_opt.shape), (n_layers, dim))
        self.assertEqual(tuple(gnorm_ref.shape), (n_layers, dim // ranks))
        torch.testing.assert_close(
            gnorm_opt[:, : dim // ranks], gnorm_ref, rtol=0, atol=0
        )

        # Baseline runs 2 inside-scan gathers/scatters (norm + proj) and 0
        # outside all-reduces; optimized path runs ONLY 1 inside-scan
        # gather/scatter (proj only, zero 1D norm collectives inside scan) and
        # EXACTLY ONE hoisted `[n_layers, dim]` FP32 all-reduce outside scan.
        self.assertEqual(ar_ref, [])
        self.assertEqual(ar_opt, [((n_layers, dim), torch.float32)])
        self.assertTrue(cap_ref and cap_opt)

        def _count_ops(gm, substr):
            return sum(
                1 for n in gm.graph.nodes if substr in str(n.target)
            )

        fw_ref, bw_ref = cap_ref[0]
        fw_opt, bw_opt = cap_opt[0]
        # `fake_ag` emits `aten.cat` (2 in ref: norm + proj; 1 in opt: proj only).
        self.assertEqual(_count_ops(fw_ref, "aten.cat"), 2)
        self.assertEqual(_count_ops(fw_opt, "aten.cat"), 1)
        # `fake_rs` emits `aten.split` (2 in ref: norm + proj; 1 in opt: proj only).
        self.assertEqual(_count_ops(bw_ref, "aten.split"), 2)
        self.assertEqual(_count_ops(bw_opt, "aten.split"), 1)

    def test_scan_replicate_1d_params_config_requires_use_scan_layers(self):
        from torchtitan.experiments.tpu.graph_trainer.config import (
            apply_tpu_graph_trainer_model_transforms,
            TpuGraphTrainerCompileConfig,
        )
        from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import (
            TpuGraphTrainer,
        )

        cfg = TpuGraphTrainer.Config(
            model=None,
            compile=TpuGraphTrainerCompileConfig(
                use_scan_layers=False,
                scan_replicate_1d_params=True,
            ),
        )
        with self.assertRaisesRegex(
            ValueError, "scan_replicate_1d_params only applies with"
        ):
            apply_tpu_graph_trainer_model_transforms(cfg)


if __name__ == "__main__":
    absltest.main()
