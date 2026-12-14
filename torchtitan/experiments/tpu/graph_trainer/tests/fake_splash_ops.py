# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Splash-like ``pallas::`` ops for the memory-policy and graph-split tests.

They register at import, so they live in one module that every test imports
by its package path. Registered from a test module instead, they ran twice:
pytest imports ``test_tpu_memory_policy`` under its bare name and
``test_graph_split`` imported it again by package path, and torch's
``custom_op`` destroys the first registration of a re-registered name
(``torch/_library/custom_ops.py`` ``get_library_allowing_overwrite``). Full
test runs then failed intermittently with "doesn't have a schema registered
yet" for these ops.
"""

import torch

_HEADS = 2


def _register_splash_like_op(name: str, model_layout: bool):
    """Register ``pallas::<name>``: (q, k, v) -> (output, LSE), like Splash.

    Like the real kernels, backward is a separate op that reads the saved
    output and LSE. The LSE is (batch, heads, seq); the output keeps the
    input layout, which is (batch, heads, seq, dim) for stock Splash and
    (batch, seq, heads, dim) for Tokamax.
    """

    def lse_of(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        lse = (q.float() * k.float()).sum(-1)
        return lse.transpose(1, 2).contiguous() if model_layout else lse

    @torch.library.custom_op(f"pallas::{name}", mutates_args=())
    def forward(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q * k + v, lse_of(q, k)

    @forward.register_fake
    def _(q, k, v):
        return torch.empty_like(q), lse_of(q, k)

    backward_name = name.replace("_fwd", "_bwd")

    @torch.library.custom_op(f"pallas::{backward_name}", mutates_args=())
    def backward_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        output: torch.Tensor,
        lse: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del v, output, lse
        return grad_output * k, grad_output * q, grad_output.clone()

    @backward_op.register_fake
    def _(q, k, v, output, lse, grad_output):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)

    def backward(ctx, grad_output, grad_lse):
        del grad_lse
        return backward_op(*ctx.saved_tensors, grad_output)

    forward.register_autograd(backward, setup_context=setup_context)
    return forward


_STOCK_STYLE_SPLASH = _register_splash_like_op(
    "splash_attn_fwd_0123456789abcdef", model_layout=False
)
# Same stock-style name pattern; returns Tokamax's model layout.
_MODEL_LAYOUT_SPLASH = _register_splash_like_op(
    "splash_attn_fwd_fedcba9876543210", model_layout=True
)


class _SplashCore:
    """Calls a Splash-like op the way ``layers.N.attention`` does."""

    def __init__(self, op, model_layout: bool) -> None:
        self.op = op
        self.model_layout = model_layout

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        tokens, dim = x.shape
        heads = x.reshape(1, tokens, _HEADS, dim // _HEADS)
        if not self.model_layout:
            heads = heads.transpose(1, 2)
        output, _ = self.op(heads, heads * 0.5, heads)
        if not self.model_layout:
            output = output.transpose(1, 2)
        return output.reshape(tokens, dim)


def _splash_cores():
    """Layers 0 and 2 use kernel layout, layer 1 model layout."""
    return (
        _SplashCore(_STOCK_STYLE_SPLASH, model_layout=False),
        _SplashCore(_MODEL_LAYOUT_SPLASH, model_layout=True),
        _SplashCore(_STOCK_STYLE_SPLASH, model_layout=False),
    )
