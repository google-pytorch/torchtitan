"""Stacking must not change what the model computes, on the real device.

Structural claims -- FQNs, views, placements, checkpoints -- hold wherever the
tensors live, so ``test_layer_stack`` asserts them on CPU. Numerics do not. The
stacked layers run as one batched matmul per op instead of ``n_layers`` separate
ones: a different kernel, a different accumulation order. So the parity check is
repeated here on ``--device``, across ``--num_devices`` ranks, with the stacks
actually sharded.
"""

import copy
import functools
import itertools
from unittest.mock import patch

from absl import logging
from absl.testing import absltest
import torch
import torch.distributed._functional_collectives as funcol
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import (
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)

from torchtitan.config.configs import PrecisionConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import ParallelismContext
from torchtitan.experiments.graph_trainer.common_utils import apply_simple_fsdp
from torchtitan.experiments.graph_trainer.simple_fsdp import (
    data_parallel,
    disable_active_parametrization,
    MixedPrecisionPolicy,
)
from torchtitan.experiments.tpu.testing import base_distributed_device_test
from torchtitan.experiments.tpu.distributed import accelerator_device_type as device_type
from torchtitan.experiments.tpu.distributed import distributed
from torchtitan.experiments.tpu.graph_trainer.layer_stack import (
    LayerStack,
    shard_expert_stacks,
    STACK_ATTR,
    with_tpu_stacked_layers,
)
from torchtitan.experiments.tpu.graph_trainer.scan_fsdp import (
    gather_slice,
    plan_stacked_gathers,
)
# A module, not the class: a test class imported here would also run here.
from torchtitan.experiments.tpu.graph_trainer.tests import test_layer_stack
from torchtitan.experiments.tpu.graph_trainer.tests.test_layer_stack import (
    _build,
    _layer_loop,
    _moe_config,
    SEQ_LEN,
    TOKENS,
)
from torchtitan.models.common.moe import MoE
from torchtitan.models.deepseek_v3 import build_model_config as deepseek_v3_registry


def _models(device, world_size):
    """A plain model and a stacked one, built identically on ``device``."""
    # SimpleFSDP reads this to place its mesh, and a stack is a DTensor, so it
    # has to name the device the weights are actually on.
    import torchtitan.distributed.parallelism_context as parallelism_context  # pylint: disable=g-import-not-at-top

    parallelism_context.device_type = device.type
    plain = _build(stacked=False, device=device, world_size=world_size)
    stacked = _build(stacked=True, device=device, world_size=world_size)
    return plain, stacked


def forward_matches_unrolled(device, rank, world_size):
    """One batched matmul per op must give the same bits as n separate ones."""
    del rank
    plain, stacked = _models(device, world_size)
    tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,), device=device)
    torch.testing.assert_close(stacked(tokens), plain(tokens), rtol=0, atol=0)


def flattened_forward_matches_unrolled(device, rank, world_size):
    """A flattened stack must compute what the unrolled experts do.

    With 2 experts and at least 4 ranks, ``flatten_for`` stores the expert and
    router stacks as ``[L, E*X, ...]`` and the body views each gathered layer
    back to ``[E, X, ...]``. Getting that view wrong mixes rows across experts
    and still runs, so compare against the plain model bit for bit.
    """
    del rank
    if world_size < 4 or world_size % 2:
        logging.warning("skipped: 2 experts flatten only on an even mesh of >= 4")
        return
    import torchtitan.distributed.parallelism_context as parallelism_context  # pylint: disable=g-import-not-at-top

    parallelism_context.device_type = device.type
    plain = _build(
        stacked=False,
        config=_moe_config(num_experts=2),
        device=device,
        world_size=world_size,
    )
    stacked = _build(
        stacked=True,
        flatten=True,
        config=_moe_config(num_experts=2),
        device=device,
        world_size=world_size,
    )
    holder = getattr(stacked, STACK_ATTR)
    assert holder.layer_shapes, "nothing was flattened, so this checks nothing"

    # The two arms initialize on different meshes, so their random weights
    # differ; copy the plain one's. `distribute_tensor` places each whole
    # tensor on the stacked view's own mesh -- the split mesh, for a flattened
    # layer -- and `src_data_rank=None` slices locally, since every rank already
    # holds the whole tensor.
    want = {
        k: v.full_tensor() if isinstance(v, DTensor) else v
        for k, v in plain.state_dict().items()
    }
    stacked.load_state_dict({
        k: distribute_tensor(want[k], v.device_mesh, v.placements, src_data_rank=None)
        if isinstance(v, DTensor)
        else want[k]
        for k, v in stacked.state_dict().items()
    })

    tokens = torch.randint(0, plain.config.vocab_size, (TOKENS,), device=device)
    # `TOKENS` packs `TOKENS // SEQ_LEN` sequences; `_moe_config`'s RoPE cache
    # only covers `SEQ_LEN` positions.
    positions = torch.arange(SEQ_LEN, device=device).repeat(TOKENS // SEQ_LEN)
    # One forward at a time, so only one model's gathered weights are live.
    expected = plain(tokens, positions).detach()
    got = stacked(tokens, positions).detach()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def stacks_are_sharded_off_the_layer_axis(device, rank, world_size):
    """Sharding dim 0 would split one layer's weight across ranks.

    Worth repeating on a real mesh: with ``n_layers`` below the rank count,
    which is the usual case, a dim-0 shard silently falls back to ``Replicate``.
    """
    del rank
    _, stacked = _models(device, world_size)
    holder = getattr(stacked, STACK_ATTR)
    for name, stack in holder.named_parameters(recurse=False):
        expected_dim = 2 if "__w13__" in name else 1
        assert (
            len(stack.placements) == 1
            and isinstance(stack.placements[0], Shard)
            and stack.placements[0].dim >= 1
        ), f"{name} is {stack.placements}"
        assert stack.placements == (
            Shard(expected_dim),
        ), f"{name} is {stack.placements}, expected (Shard({expected_dim}),)"


def a_replicated_stack_still_sums_its_gradient(device, rank, world_size):
    """A stack too narrow to shard must still have its gradient summed.

    ``data_parallel`` downgrades ``Shard`` to ``Replicate`` when dim 1 is below
    the mesh size -- a norm weight on a wide mesh. There is then no gather for
    the body to differentiate through. Unrolled, the sum comes from
    ``to_local(grad_placements=Partial)``; the body reads the local tensor
    directly, so it has to ask for the sum itself. Skip it and every rank steps
    on its own microbatch's gradient, silently.
    """
    if world_size == 1:
        logging.warning("skipped: one rank, nothing to downgrade or sum")
        return
    mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("dp_shard",))
    holder = nn.Module()
    # Dim 1 is 1, so there is no way to split it across the ranks.
    holder.register_parameter(
        "narrow", nn.Parameter(torch.zeros(2, 1, 4, device=device))
    )
    data_parallel(holder, mesh, "fully_shard", shard_dim=1)

    param = holder._parameters["narrow"]
    assert param.placements == (Replicate(),), param.placements
    replica = param.to_local().detach().clone().requires_grad_(True)

    # Scaling by the rank makes an unsummed gradient visibly this rank's own.
    weight = gather_slice(replica[0], plan_stacked_gathers(holder)["narrow"])
    (weight.sum() * (rank + 1)).backward()

    summed = float(world_size * (world_size + 1) // 2)
    torch.testing.assert_close(
        replica.grad[0], torch.full_like(replica.grad[0], summed)
    )


def a_sharded_stack_gathers_and_reduces_like_unrolled(
    device, rank, world_size, shard_dim=1
):
    """The body's gather must compute what SimpleFSDP's does unrolled.

    ``_AllGatherReduceScatter`` hand-writes the pair ``redistribute`` gives the
    unrolled path, so the two can drift apart: a gather on the wrong axis, a
    reduce that never runs, a reduce in the wrong dtype. On one rank both
    collectives are the identity and every version passes, so this only means
    anything on a real mesh.
    """
    if world_size == 1:
        logging.warning("skipped: one rank, both collectives are the identity")
        return
    mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("dp_shard",))
    holder = nn.Module()
    # Two layers, and two axes the mesh splits evenly.
    holder.register_parameter(
        "stack",
        nn.Parameter(torch.randn(2, 4 * world_size, 2 * world_size, device=device)),
    )
    data_parallel(
        holder,
        mesh,
        "fully_shard",
        shard_dim=shard_dim,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        ),
    )
    param = holder._parameters["stack"]
    assert param.placements == (Shard(shard_dim),), param.placements

    # Unrolled: the weight SimpleFSDP hands layer 0, straight off the DTensor.
    want_shard = param.to_local().detach().clone().requires_grad_(True)
    want = (
        DTensor.from_local(want_shard, mesh, (Shard(shard_dim),))
        .redistribute(
            placements=[Replicate()],
            forward_dtype=torch.bfloat16,
            backward_dtype=torch.float32,
        )
        .to_local(grad_placements=[Partial()])[0]
    )

    # Scanned: what the body computes for the same row.
    got_shard = param.to_local().detach().clone().requires_grad_(True)
    got = funcol.wait_tensor(
        gather_slice(got_shard[0], plan_stacked_gathers(holder)["stack"])
    )

    assert got.dtype == torch.bfloat16, got.dtype
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    # Scaling by the rank makes an unsummed gradient visibly this rank's own.
    for gathered in (want, got):
        (gathered.float().sum() * (rank + 1)).backward()
    torch.testing.assert_close(got_shard.grad, want_shard.grad, rtol=0, atol=0)


def a_doubly_replicated_stack_sums_on_both_axes(device, rank, world_size):
    """A stack too narrow to shard is `Partial` on both axes, not one.

    `data_parallel` downgrades the shard placement to `Replicate` when dim 1 is
    below the shard degree -- a norm weight on any wide mesh, so this is the
    common case and not a corner. Under `hybrid_shard` that leaves the weight
    replicated twice over and a gradient owing a sum to each axis. Sum only the
    shard axis and each replicate peer keeps its own microbatch's gradient, so
    the two halves of the mesh hold different weights and nothing says so.
    """
    if world_size < 4 or world_size % 2:
        logging.warning("skipped: hybrid_shard needs an even mesh of at least 4")
        return
    shard_degree = world_size // 2
    mesh = init_device_mesh(
        device.type,
        (2, shard_degree),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    holder = nn.Module()
    # Dim 1 is 1, so there is no way to split it across the shard axis.
    holder.register_parameter(
        "narrow", nn.Parameter(torch.randn(2, 1, 4, device=device))
    )
    data_parallel(holder, mesh, "hybrid_shard", shard_dim=1)

    param = holder._parameters["narrow"]
    assert param.placements == (Replicate(), Replicate()), param.placements

    # Unrolled: replicated already, so SimpleFSDP's only contribution is asking
    # for the sum on both axes on the way back.
    want_local = param.to_local().detach().clone().requires_grad_(True)
    want = DTensor.from_local(
        want_local, mesh, (Replicate(), Replicate())
    ).to_local(grad_placements=[Partial(), Partial()])[0]

    # Scanned: what the body computes for the same row.
    got_local = param.to_local().detach().clone().requires_grad_(True)
    got = funcol.wait_tensor(
        gather_slice(got_local[0], plan_stacked_gathers(holder)["narrow"])
    )
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    # Scaling by the rank makes an unsummed gradient visibly this rank's own.
    for gathered in (want, got):
        (gathered.sum() * (rank + 1)).backward()
    torch.testing.assert_close(got_local.grad, want_local.grad, rtol=0, atol=0)


def a_hybrid_sharded_stack_sums_over_both_axes(device, rank, world_size):
    """Under ``hybrid_shard`` the gradient owes a sum on two axes, not one.

    The shard axis contributes the reduce-scatter the 1-D path already does.
    The replicate axis contributes an all-reduce on top, because every rank in
    it computed the same weight's gradient from a different microbatch. Drop
    that second sum and the run still trains and still reports a falling loss,
    on gradients that are `1/dp_replicate` of the truth.
    """
    if world_size < 4 or world_size % 2:
        logging.warning("skipped: hybrid_shard needs an even mesh of at least 4")
        return
    shard_degree = world_size // 2
    mesh = init_device_mesh(
        device.type,
        (2, shard_degree),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    holder = nn.Module()
    # Dim 1 divides by the shard axis but not by the whole mesh, which is the
    # case a plan that reads `mesh.size()` instead of the shard degree refuses.
    holder.register_parameter(
        "wide", nn.Parameter(torch.randn(2, shard_degree, 4, device=device))
    )
    data_parallel(holder, mesh, "hybrid_shard", shard_dim=1)

    param = holder._parameters["wide"]
    assert param.placements == (Replicate(), Shard(1)), param.placements

    # Unrolled: the weight SimpleFSDP hands layer 0, straight off the DTensor.
    want_shard = param.to_local().detach().clone().requires_grad_(True)
    want = (
        DTensor.from_local(want_shard, mesh, (Replicate(), Shard(1)))
        .redistribute(placements=[Replicate(), Replicate()])
        .to_local(grad_placements=[Partial(), Partial()])[0]
    )

    # Scanned: what the body computes for the same row.
    got_shard = param.to_local().detach().clone().requires_grad_(True)
    got = funcol.wait_tensor(
        gather_slice(got_shard[0], plan_stacked_gathers(holder)["wide"])
    )
    torch.testing.assert_close(got, want, rtol=0, atol=0)

    # Scaling by the rank makes an unsummed gradient visibly this rank's own.
    for gathered in (want, got):
        (gathered.sum() * (rank + 1)).backward()
    torch.testing.assert_close(got_shard.grad, want_shard.grad, rtol=0, atol=0)

def an_unevenly_sharded_stack_is_refused(device, rank, world_size):
    """A stack the mesh cannot split evenly must fail while the plan is built.

    ``distribute_tensor`` leaves the last rank a short shard, and the body's
    ``all_gather`` needs equal ones. Unrolled it still trains, because
    ``redistribute`` pads around its gather. So only the scan path has to
    refuse, and it should do that here rather than at a collective in the loop.
    """
    del rank
    if world_size == 1:
        logging.warning("skipped: one rank, every size divides by one")
        return
    mesh = init_device_mesh(device.type, (world_size,), mesh_dim_names=("dp_shard",))
    holder = nn.Module()
    # Above the mesh size, so it is sharded rather than downgraded, and one row
    # too many to split.
    holder.register_parameter(
        "uneven", nn.Parameter(torch.zeros(2, world_size + 1, 4, device=device))
    )
    data_parallel(holder, mesh, "fully_shard", shard_dim=1)

    assert holder._parameters["uneven"].placements == (Shard(1),)
    try:
        plan_stacked_gathers(holder)
    except ValueError as err:
        assert "uneven" in str(err), err
    else:
        raise AssertionError("an unevenly sharded stack was planned")


def an_unevenly_sharded_hybrid_stack_is_refused(device, rank, world_size):
    """The 1-D refusal has to survive the second mesh axis.

    Only the last axis shards the tensor, so only its degree decides whether the
    shards come out equal. A plan that asks the whole mesh instead gets the
    answer wrong in both directions.
    """
    del rank
    if world_size < 4 or world_size % 2:
        logging.warning("skipped: hybrid_shard needs an even mesh of at least 4")
        return
    shard_degree = world_size // 2
    mesh = init_device_mesh(
        device.type,
        (2, shard_degree),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    holder = nn.Module()
    # One row too many for the shard axis to split.
    holder.register_parameter(
        "uneven", nn.Parameter(torch.zeros(2, shard_degree + 1, 4, device=device))
    )
    data_parallel(holder, mesh, "hybrid_shard", shard_dim=1)

    assert holder._parameters["uneven"].placements == (Replicate(), Shard(1))
    try:
        plan_stacked_gathers(holder)
    except ValueError as err:
        # The degree it names has to be the shard axis, not the whole mesh:
        # asking the mesh refuses sizes that shard fine.
        assert "uneven" in str(err) and f"{shard_degree} ranks" in str(err), err
    else:
        raise AssertionError("an unevenly sharded hybrid stack was planned")


def deferred_grad_reduce_matches_in_step_across_ranks(device, rank, world_size):
    """A reduce-scatter one scan step late must sum the ranks as in-step does.

    ``test_layer_stack`` compares the two paths on one rank, where the
    reduce-scatter sums nothing: a carry scattered on the wrong axis, or never
    summed, passes there. Here each rank feeds its own tokens to the DeepSeek-V3
    scan model, with bf16 weights and an f32 reduce as in the recipes, and two
    microbatches accumulate before each rank compares its gradient shards.
    """
    if world_size == 1:
        logging.warning("skipped: one rank, the reduce-scatter sums nothing")
        return
    import torchtitan.distributed.parallelism_context as parallelism_context  # pylint: disable=g-import-not-at-top

    parallelism_context.device_type = device.type
    # Borrowed for its config helpers only; the launcher made the process group.
    recipe = test_layer_stack.TestDeepSeekV3()
    routed_experts = recipe._ROUTED_EXPERTS
    kwargs = dict(
        stacked=True,
        scan=True,
        segment_lengths=recipe._segment_lengths(recipe._config()),
        param_dtype="bfloat16",
        reduce_dtype="float32",
        device=device,
        world_size=world_size,
        # The w13 stack is [L, E, 2, F, D]. By default it is sharded on the 2
        # projections, which SimpleFSDP replicates on more than 2 ranks, and a
        # replicated stack cannot defer. F divides every mesh this runs on and
        # keeps w13 off the layer's leading axis.
        shard_dims={"feed_forward__routed_experts__w13__weight": 3},
    )
    in_step = _build(config=recipe._config(), **kwargs)
    deferred = _build(
        config=recipe._config(), deferred_grad_reduce=routed_experts, **kwargs
    )
    # `_build`'s init gives every rank's shard the same values. At 8 ranks each
    # rank holds one expert, so every expert has the same router row; the tied
    # scores send every token to the same experts, and the others get a zero
    # gradient: nothing to compare. Give the routed experts and the router the
    # same random weights on every rank, at the default Linear init std
    # (`param_init.py`), and load them into both models.
    torch.manual_seed(0)
    weights = in_step.state_dict()
    for key, value in weights.items():
        if (
            ".feed_forward.routed_experts." in key
            or ".feed_forward.router.gate." in key
        ):
            weights[key] = distribute_tensor(
                0.02 * torch.randn(value.shape, device=device),
                value.device_mesh,
                value.placements,
                src_data_rank=None,
            )
    for model in (in_step, deferred):
        model.load_state_dict(weights)

    carry_dtypes = {}
    defer = LayerStack._defer_grad_reduce

    def recording_defer(stack, xs, names):
        pending, shapes = defer(stack, xs, names)
        carry_dtypes.update({name: p.dtype for name, p in pending.items()})
        return pending, shapes

    torch.manual_seed(rank)
    microbatches = [
        torch.randint(0, in_step.config.vocab_size, (TOKENS,), device=device)
        for _ in range(2)
    ]
    with patch.object(LayerStack, "_defer_grad_reduce", recording_defer):
        for model in (in_step, deferred):
            # No `zero_grad`: the second microbatch accumulates onto the first.
            for tokens in microbatches:
                model(tokens).sum().backward()

    # w13 is sharded on F, so its carry is scattered on dim 2 of the layer, not
    # dim 0.
    moe_stack = deferred.layers.stacks[-1]
    assert moe_stack.fsdp_plan["feed_forward__routed_experts__w13__weight"].gather_dim == 2
    # The gathered weight's gradient is bf16 in both paths, so a bf16 carry
    # would match bit for bit too; only its dtype says it holds what the f32
    # reduce-scatter gets in-step.
    assert carry_dtypes == dict.fromkeys(routed_experts, torch.float32), (
        carry_dtypes
    )
    n_compared = 0
    for want_stack, got_stack in zip(
        in_step.layers.stacks, deferred.layers.stacks, strict=True
    ):
        for name in want_stack.names:
            key = name.replace(".", "__")
            want = want_stack.holder_of(name)._parameters[key].grad
            got = got_stack.holder_of(name)._parameters[key].grad
            torch.testing.assert_close(
                got.to_local(), want.to_local(), rtol=0, atol=0, msg=name
            )
            if name in routed_experts:
                # A zero gradient matches any reduction, right or wrong.
                assert want.to_local().count_nonzero(), name
                n_compared += 1
    assert n_compared == len(routed_experts), n_compared


def expert_stacks_checkpoint_roundtrip_with_ep(
    device, rank, world_size, *, dense_then_moe=False
):
    """Unrolled checkpoints round-trip through ``layer_expert_stacks`` at EP > 1.

    Loads a perturbed unrolled MoE checkpoint into a stacked model whose
    routed-expert stacks live on ``(edp_shard, ep)``, verifies the saved
    ``state_dict`` matches bit-for-bit, and checks that the in-body
    ``gather_slice`` recovers each EP rank's exact local experts per layer.

    ``dense_then_moe`` uses the DeepSeek-V3 debug model instead, stacked as a
    dense segment and then a MoE segment: only the second has an expert holder.
    """
    del rank
    if world_size < 4 or world_size % 2:
        logging.warning("skipped: EP=2 with edp_shard>=2 needs an even mesh of >= 4")
        return
    import torchtitan.distributed.parallelism_context as parallel_dims_mod  # pylint: disable=g-import-not-at-top

    parallel_dims_mod.device_type = device.type
    ep = 2
    parallelism_context = ParallelismContext(
        dp_replicate=1,
        dp_shard=world_size,
        cp=1,
        tp=1,
        pp=1,
        ep=ep,
        world_size=world_size,
    )
    precision = PrecisionConfig(
        param_dtype="float32", reduce_dtype="float32"
    )
    if dense_then_moe:
        cfg = deepseek_v3_registry(
            "debugmodel", attn_backend="sdpa", parallelism=ParallelismConfig()
        )
        for layer in cfg.layers:
            if isinstance(layer.feed_forward, MoE.Config):
                layer.feed_forward.load_balance_coeff = None  # Stacking refuses it.
        num_dense = sum(
            not isinstance(layer.feed_forward, MoE.Config) for layer in cfg.layers
        )
        segment_lengths = (num_dense, len(cfg.layers) - num_dense)
    else:
        cfg = _moe_config(num_experts=world_size)
        num_dense = 0
        segment_lengths = ()

    from torchtitan.experiments.graph_trainer.common_utils import disable_inplace_wgrad_accum  # pylint: disable=g-import-not-at-top

    disable_inplace_wgrad_accum(cfg)
    # Unrolled reference with deterministic per-tensor values so any layer or
    # expert load-mapping slip shows up immediately.
    with torch.device(device):
        plain = _layer_loop(cfg).build()
    torch.manual_seed(42)
    with torch.no_grad():
        for p in plain.parameters():
            p.copy_(torch.randn_like(p))
    want = {k: v.detach().clone() for k, v in plain.state_dict().items()}

    # Stacked model sharded on (edp_shard, ep) for routed experts and dp_shard for
    # dense stacks, zero-initialized so a no-op load cannot pass.
    with torch.device("meta"):
        stacked = with_tpu_stacked_layers(
            cfg, use_scan=True, segment_lengths=segment_lengths
        ).build()
    assert shard_expert_stacks(
        stacked, parallelism_context=parallelism_context, precision=precision
    )
    stacked = apply_simple_fsdp(
        stacked, parallelism_context=parallelism_context, precision=precision
    )
    stacked.to_empty(device=device)
    with torch.no_grad():
        for p in stacked.parameters():
            p.zero_()
        for b in stacked.buffers():
            b.zero_()

    stacked_sd = stacked.state_dict()
    assert set(stacked_sd.keys()) == set(want.keys()), (
        set(stacked_sd.keys()) ^ set(want.keys())
    )
    stacked.load_state_dict({
        k: distribute_tensor(
            want[k], v.device_mesh, v.placements, src_data_rank=None
        )
        if isinstance(v, DTensor)
        else want[k]
        for k, v in stacked_sd.items()
    })

    # Re-read state_dict and compare every parameter (including routed experts)
    # against the unrolled reference.
    got_sd = stacked.state_dict()
    for k, expected in want.items():
        got = got_sd[k].full_tensor() if isinstance(got_sd[k], DTensor) else got_sd[k]
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Verify the in-body gather over edp_shard reproduces this EP rank's exact
    # local experts for every layer.
    *dense_stacks, moe_stack = stacked.layers.stacks
    assert all(stack.expert_holder is None for stack in dense_stacks)
    expert_holder = moe_stack.expert_holder
    ep_mesh = parallelism_context.get_mesh("ep")
    ep_rank = ep_mesh.get_local_rank()
    plan = plan_stacked_gathers(expert_holder)
    for mangled, stack_param in expert_holder._parameters.items():
        layer_fqn = mangled.replace("__", ".")
        assert stack_param.device_mesh.mesh_dim_names == ("edp_shard", "ep"), mangled
        local_experts = stack_param.shape[1] // ep
        local_stack = stack_param.to_local()
        for layer_idx in range(local_stack.shape[0]):
            gathered = funcol.wait_tensor(
                gather_slice(local_stack[layer_idx], plan[mangled])
            )
            full_ref = want[f"layers.{num_dense + layer_idx}.{layer_fqn}"]
            expected_local = full_ref[
                ep_rank * local_experts : (ep_rank + 1) * local_experts
            ]
            torch.testing.assert_close(gathered, expected_local, rtol=0, atol=0)


def periodic_moe_pipeline_matches_unpipelined(device, rank, world_size):
    """2-microbatch MoE pipelining (mode=1/2/3 + barriers=2) matches mode=0 on TPU.

    Runs an 8-layer (2 x period=4) stacked Qwen3.5 MoE model under EP=2
    Ring-of-Experts on real TPU collectives and Pallas RoE kernels, verifying
    that forward outputs and every stacked parameter gradient match mode=0
    (and asserting that the staged pipeline path actually executed).
    """
    if device.type != "tpu" or world_size < 2 or world_size % 2 != 0:
        logging.warning(
            "skipped: periodic MoE pipeline RoE parity needs >= 2 even TPU chips"
        )
        return

    # pylint: disable=g-import-not-at-top
    import torchtitan.distributed.parallelism_context as parallel_dims_mod
    from torchtitan.experiments.tpu import qwen3_5 as tpu_qwen3_5
    from torchtitan.experiments.tpu.components.expert_parallel import (
        use_expert_parallel,
    )
    from torchtitan.experiments.tpu.components.unflatten_shim import (
        set_unflatten_seq_len,
    )
    from torchtitan.experiments.tpu.qwen3_5 import (
        config_registry as qwen35_recipes,
    )
    from torchtitan.experiments.tpu.qwen3_5.infra.parallelize import (
        apply_qwen3_5_simple_fsdp,
    )
    from torchtitan.models.common.moe import MoE
    # pylint: enable=g-import-not-at-top

    parallel_dims_mod.device_type = device.type
    ep = 2
    seq_len = 16
    tokens_per_rank = 4 * seq_len  # 64 tokens -> 32/microbatch, 16/subchunk.
    parallelism_context = ParallelismContext(
        dp_replicate=1,
        dp_shard=world_size,
        cp=1,
        tp=1,
        pp=1,
        ep=ep,
        world_size=world_size,
    )
    precision = PrecisionConfig(
        param_dtype="float32", reduce_dtype="float32"
    )

    cfg = tpu_qwen3_5.model_registry(
        "debugmodel_moe",
        seq_len=seq_len,
        converters=qwen35_recipes._TPU_MOE_CONVERTERS,
    )
    cfg.enable_weight_tying = False
    cfg.vocab_size = 256
    cfg.tok_embeddings.num_embeddings = 256
    cfg.lm_head.out_features = 256
    cfg.layers = list(cfg.layers) + [copy.deepcopy(layer) for layer in cfg.layers]
    for _, moe, _, _ in cfg.traverse(MoE.Config):
        moe.load_balance_coeff = None
        moe.router.aux_loss = None
    use_expert_parallel(
        cfg,
        ep_degree=ep,
        ep_transport="ring_of_experts",
        ep_capacity_factor=None,
    )

    from torchtitan.experiments.graph_trainer.common_utils import disable_inplace_wgrad_accum  # pylint: disable=g-import-not-at-top

    disable_inplace_wgrad_accum(cfg)
    with torch.device("meta"):
        model = with_tpu_stacked_layers(cfg, use_scan=False).build()
    assert shard_expert_stacks(
        model, parallelism_context=parallelism_context, precision=precision
    )
    model._parallelize(parallelism_context)
    model = apply_qwen3_5_simple_fsdp(
        model, parallelism_context=parallelism_context, precision=precision
    )
    model.to_empty(device=device)
    with torch.no_grad():
        for t in itertools.chain(model.parameters(), model.buffers()):
            t.zero_()
    torch.manual_seed(42)
    with disable_active_parametrization():
        model.init_weights(buffer_device=device)

    torch.manual_seed(123 + rank)
    tokens = torch.randint(0, cfg.vocab_size, (tokens_per_rank,), device=device)
    positions = torch.arange(seq_len, device=device).repeat(
        tokens_per_rank // seq_len
    )

    stack = model.layers.stacks[0]
    template0_routed = next(iter(stack.layers.values())).feed_forward.routed_experts
    stage_hits = {"dispatch": 0, "dispatch_ag": 0}
    orig_dispatch = template0_routed.ep_dispatch_stage
    orig_dispatch_ag = template0_routed.ep_dispatch_ag_stage

    def _counted_dispatch(*a, **kw):
        stage_hits["dispatch"] += 1
        return orig_dispatch(*a, **kw)

    def _counted_dispatch_ag(*a, **kw):
        stage_hits["dispatch_ag"] += 1
        return orig_dispatch_ag(*a, **kw)

    template0_routed.ep_dispatch_stage = _counted_dispatch
    template0_routed.ep_dispatch_ag_stage = _counted_dispatch_ag

    def _run_arm(mode: int, barriers: int):
        model.zero_grad(set_to_none=True)
        stage_hits["dispatch"] = 0
        stage_hits["dispatch_ag"] = 0
        stack.moe_pipeline = mode
        stack.moe_pipeline_barriers = barriers
        with set_unflatten_seq_len(seq_len):
            out = model(tokens, positions=positions)
            out.mean().backward()
        grads = {
            name: (
                p.grad.to_local().detach().clone()
                if isinstance(p.grad, DTensor)
                else p.grad.detach().clone()
            )
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        return out.detach().clone(), grads, dict(stage_hits)

    ref_out, ref_grads, ref_hits = _run_arm(0, 0)
    assert ref_hits == {"dispatch": 0, "dispatch_ag": 0}, ref_hits

    for mode, barriers in ((1, 0), (2, 0), (3, 0), (3, 2)):
        out, grads, hits = _run_arm(mode, barriers)
        if mode == 3:
            assert hits["dispatch_ag"] > 0, f"mode=3 did not execute: {hits}"
        else:
            assert hits["dispatch"] > 0, f"mode={mode} did not execute: {hits}"
        # GroupedExperts casts inputs/weights to BF16 inside torch._grouped_mm,
        # so across 8 stacked layers TPU MXU rounding between T=64 and T=32 can
        # drift by a few BF16 ULPs (~1.5e-3) on scattered entries. Check both
        # elementwise outputs and scale-invariant relative L2 norms (matching
        # `test_layer_stack.py`) so scattered near-zero ULP noise cannot flake
        # while any broken stage/gradient (O(1) error) fails immediately.
        assert torch.isfinite(out).all(), f"non-finite output (mode={mode}, barriers={barriers})"
        torch.testing.assert_close(
            out,
            ref_out,
            rtol=1e-2,
            atol=1e-2,
            msg=lambda s, m=mode, b=barriers: f"output mismatch for mode={m}, barriers={b}:\n{s}",
        )
        out_rel = ((out - ref_out).norm() / ref_out.norm().clamp_min(1e-6)).item()
        assert out_rel < 5e-3, (
            f"output rel L2 mismatch for mode={mode}, barriers={barriers}: "
            f"rel={out_rel:.6g}"
        )
        assert set(grads) == set(ref_grads), set(grads) ^ set(ref_grads)
        for name, want in ref_grads.items():
            got = grads[name]
            assert torch.isfinite(got).all(), (
                f"non-finite grad for {name} (mode={mode}, barriers={barriers})"
            )
            diff = (got - want).float()
            want_norm = want.float().norm().item()
            if want_norm < 1e-6:
                max_abs = diff.abs().max().item()
                assert max_abs < 1e-3, (
                    f"grad mismatch for {name} (mode={mode}, barriers={barriers}): "
                    f"max_abs={max_abs:.6g}, want_norm={want_norm:.6g}"
                )
            else:
                # Pipelined and unpipelined runs differ by rounding only; on
                # gradients this small a purely relative bound is noise. With
                # stacked w13 the difference norm reaches ~8e-5 on norms ~4e-3
                # on TPU v6e (Google3 presubmit) while staying under 1% on
                # TPU7x (OSS CI), and it varies with the seed.
                grad_rtol, grad_atol = 1e-2, 1e-4
                diff_norm = diff.norm().item()
                rel_err = diff_norm / want_norm
                assert diff_norm <= grad_atol + grad_rtol * want_norm, (
                    f"grad mismatch for {name} (mode={mode}, barriers={barriers}): "
                    f"rel_l2={rel_err:.6g}, diff_norm={diff_norm:.6g}, "
                    f"max_abs={diff.abs().max().item():.6g}, want_norm={want_norm:.6g}"
                )


class TestLayerStackDistributed(
    base_distributed_device_test.BaseDistributedDeviceTest
):
    """Each check runs inside the spawned workers, so it asserts there too.

    The launcher returns nothing, so a failure arrives as the child's re-raised
    exception, not as a diff printed here.
    """

    def _on_devices(self, worker):
        distributed.run_distributed(
            self.num_devices, self.accelerator_device_type, worker
        )

    def test_forward_matches_unrolled(self):
        self._on_devices(forward_matches_unrolled)

    def test_flattened_forward_matches_unrolled(self):
        self._on_devices(flattened_forward_matches_unrolled)

    def test_stacks_are_sharded_off_the_layer_axis(self):
        self._on_devices(stacks_are_sharded_off_the_layer_axis)

    def test_a_replicated_stack_still_sums_its_gradient(self):
        self._on_devices(a_replicated_stack_still_sums_its_gradient)

    def test_a_sharded_stack_gathers_and_reduces_like_unrolled(self):
        self._on_devices(a_sharded_stack_gathers_and_reduces_like_unrolled)

    def test_a_stack_sharded_off_dim_one_gathers_the_same_way(self):
        # What an expert stack falls back to once the mesh outgrows num_experts.
        self._on_devices(
            functools.partial(
                a_sharded_stack_gathers_and_reduces_like_unrolled, shard_dim=2
            )
        )

    def test_an_unevenly_sharded_stack_is_refused(self):
        self._on_devices(an_unevenly_sharded_stack_is_refused)

    def test_a_hybrid_sharded_stack_sums_over_both_axes(self):
        self._on_devices(a_hybrid_sharded_stack_sums_over_both_axes)

    def test_a_doubly_replicated_stack_sums_on_both_axes(self):
        self._on_devices(a_doubly_replicated_stack_sums_on_both_axes)

    def test_an_unevenly_sharded_hybrid_stack_is_refused(self):
        self._on_devices(an_unevenly_sharded_hybrid_stack_is_refused)

    def test_deferred_grad_reduce_matches_in_step_across_ranks(self):
        # On CPU ranks, as the other scan tests in this directory run: TorchTPU
        # runs this scan eagerly, and there its backward does not match the
        # layer loop (gradients off by 12-51%, deferred or not), and a bf16
        # cast in the body fails to materialize. The CPU launch hides the TPU
        # from every later worker through `os.environ`, so restore it.
        with patch.dict("os.environ"):
            distributed.run_distributed(
                self.num_devices,
                device_type.AcceleratorDeviceType.CPU,
                deferred_grad_reduce_matches_in_step_across_ranks,
            )

    def test_expert_stacks_checkpoint_roundtrip_with_ep(self):
        self._on_devices(expert_stacks_checkpoint_roundtrip_with_ep)

    def test_moe_segment_expert_stacks_checkpoint_roundtrip_with_ep(self):
        self._on_devices(
            functools.partial(
                expert_stacks_checkpoint_roundtrip_with_ep, dense_then_moe=True
            )
        )

    def test_periodic_moe_pipeline_matches_unpipelined(self):
        self._on_devices(periodic_moe_pipeline_matches_unpipelined)


if __name__ == "__main__":
    absltest.main()
