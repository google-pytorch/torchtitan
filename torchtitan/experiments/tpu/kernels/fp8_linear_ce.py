# Copyright 2026 The TorchTitan Authors. All Rights Reserved.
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
# ==============================================================================

"""Chunked FP8 Linear + exact FP32 Softmax Cross-Entropy Loss for TPU7x.

Avoids materializing full ``[B, V]`` logits in HBM (4+ GiB at B=16384,
V=248320) while executing the LM-head forward, backward recompute, dInput,
and dWeight GEMMs on the TPU7x FP8 MXU (``e4m3`` forward, ``e5m2`` gradient,
matching `fp8_linear.py` / MaxText ``fp8_full`` delayed-free per-axis scaling):

- Weights ``[H, V]`` are quantized column-wise (``axis=0``) ONCE outside the
  token-chunk scan (halving weight HBM reads across chunks).
- Hidden states ``x [B, H]`` are quantized row-wise (``axis=1``) ONCE outside
  the scan (via single-pass Pallas `fp8_linear.row_quantize` when aligned).
- Softmax, logsumexp, optional ``soft_cap`` / ``output_multiplier``, loss,
  and ``dlogits`` stay in FP32 per ``b_chunk_size`` chunk inside ``lax.scan``.
- Only ``(loss, lse)`` cross the forward/backward boundary (same contract as
  `linear_softmax_cross_entropy_loss`), so peak HBM stays bounded even at
  248K vocabulary.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import fp8_linear
from torchtitan.experiments.tpu.kernels import fp8_scale

FWD_DTYPE = jnp.float8_e4m3fn
BWD_DTYPE = jnp.float8_e5m2


def _quantize_weights_colwise(
    weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Column-wise e4m3 quantization of ``weights [H, V]`` over ``axis=0``."""
    w_f32 = weights.astype(jnp.float32)
    amax = jnp.max(jnp.abs(w_f32), axis=0, keepdims=True)
    scale = fp8_scale.scale_from_amax(amax, FWD_DTYPE)
    w_q = (w_f32 * (1.0 / scale)).astype(FWD_DTYPE)
    return w_q, scale


def _quantize_x_rowwise(
    x: jax.Array, *, interpret: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Row-wise e4m3 quantization of ``x [B, H]`` over ``axis=1``."""
    rows, cols = x.shape
    if rows >= 8 and rows % 8 == 0 and cols % 128 == 0:
        return fp8_linear.row_quantize(x, FWD_DTYPE, interpret=interpret)
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=1, keepdims=True)
    scale = fp8_scale.scale_from_amax(amax, FWD_DTYPE)
    x_q = (x_f32 * (1.0 / scale)).astype(FWD_DTYPE)
    return x_q, scale


def _resolve_chunk_size(num_tokens: int, requested: int) -> int:
    """Returns a chunk size <= ``requested`` that divides ``num_tokens``."""
    chunk = min(max(1, int(requested)), num_tokens)
    if num_tokens % chunk == 0:
        return chunk
    # Find largest power-of-two factor <= chunk, falling back to GCD.
    import math  # pylint: disable=g-import-not-at-top

    g = math.gcd(num_tokens, chunk)
    return g if g > 0 else num_tokens


def _apply_logit_transform(
    logits: jax.Array,
    *,
    soft_cap: float | None,
    output_multiplier: float,
) -> tuple[jax.Array, jax.Array | None]:
    """Applies ``cap * tanh(logits * mul / cap)`` in FP32.

    Returns ``(transformed_logits, tanh_val_or_None)``.
    """
    z = logits * output_multiplier if output_multiplier != 1.0 else logits
    if soft_cap is not None:
        t = jnp.tanh(z / soft_cap)
        return soft_cap * t, t
    return z, None


def fp8_linear_ce_fwd(
    x: jax.Array,
    labels: jax.Array,
    weights: jax.Array,
    *,
    b_block_size: int = 1024,
    reduction: str = "sum",
    soft_cap: float | None = None,
    output_multiplier: float = 1.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Chunked FP8 linear + exact FP32 cross-entropy forward pass.

    Args:
        x: Hidden states ``[B, H]``.
        labels: Integer target class indices ``[B]`` in ``[0, V)``.
        weights: LM-head weights ``[H, V]``.
        b_block_size: Token chunk size along ``B`` inside the scan.
        reduction: ``"sum"``, ``"mean"``, or ``"none"``.
        soft_cap: Optional tanh logit soft-cap.
        output_multiplier: Optional scalar multiplier applied before soft-cap.
        interpret: Run Pallas row quantization in interpret mode (CPU tests).

    Returns:
        ``(loss, lse)`` matching Tokamax's contract: ``loss`` has shape ``(1,)``
        for ``"sum"``/``"mean"`` or ``(B,)`` for ``"none"`` (FP32); ``lse`` has
        shape ``(B,)`` (FP32).
    """
    num_tokens, hidden = x.shape
    chunk = _resolve_chunk_size(num_tokens, b_block_size)
    num_chunks = num_tokens // chunk

    w_q, w_scale = _quantize_weights_colwise(weights)
    x_q, x_scale = _quantize_x_rowwise(x, interpret=interpret)

    x_q_chunks = x_q.reshape(num_chunks, chunk, hidden)
    x_s_chunks = x_scale.reshape(num_chunks, chunk, 1)
    label_chunks = labels.reshape(num_chunks, chunk)

    def _fwd_chunk(_, inputs):
        xq_c, xs_c, lbl_c = inputs
        raw_logits = (
            jax.lax.dot_general(
                xq_c,
                w_q,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * xs_c
            * w_scale
        )
        logits_c, _ = _apply_logit_transform(
            raw_logits, soft_cap=soft_cap, output_multiplier=output_multiplier
        )
        lse_c = jax.nn.logsumexp(logits_c, axis=-1)
        target_c = jnp.take_along_axis(
            logits_c, lbl_c[:, None], axis=-1
        ).squeeze(-1)
        loss_c = lse_c - target_c
        return None, (loss_c, lse_c)

    _, (loss_chunks, lse_chunks) = jax.lax.scan(
        _fwd_chunk, None, (x_q_chunks, x_s_chunks, label_chunks)
    )
    loss_rows = loss_chunks.reshape(num_tokens)
    lse = lse_chunks.reshape(num_tokens)

    if reduction == "none":
        loss = loss_rows.astype(jnp.float32)
    elif reduction == "mean":
        loss = jnp.mean(loss_rows, dtype=jnp.float32).reshape(1)
    elif reduction == "sum":
        loss = jnp.sum(loss_rows, dtype=jnp.float32).reshape(1)
    else:
        raise ValueError(f"Unsupported reduction: {reduction!r}")
    return loss, lse.astype(jnp.float32)


def fp8_linear_ce_bwd(
    dout: jax.Array,
    lse: jax.Array,
    x: jax.Array,
    labels: jax.Array,
    weights: jax.Array,
    *,
    b_block_size: int = 1024,
    reduction: str = "sum",
    soft_cap: float | None = None,
    output_multiplier: float = 1.0,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Chunked FP8 linear + exact FP32 cross-entropy backward pass.

    Recomputes per-chunk logits in FP8, computes exact FP32 softmax gradients
    using the saved ``lse``, and runs both ``dx`` and ``dw`` GEMMs in FP8
    (``e5m2`` ``dlogits`` x ``e4m3`` weights/activations) while accumulating
    ``grad_w`` in ``weights.dtype`` across chunks to keep HBM bounded.
    """
    num_tokens, hidden = x.shape
    vocab = weights.shape[1]
    chunk = _resolve_chunk_size(num_tokens, b_block_size)
    num_chunks = num_tokens // chunk

    if reduction == "none":
        dout_rows = dout.astype(jnp.float32).reshape(num_tokens)
    elif reduction == "mean":
        dout_rows = jnp.broadcast_to(
            dout.astype(jnp.float32).reshape(()) / num_tokens, (num_tokens,)
        )
    elif reduction == "sum":
        dout_rows = jnp.broadcast_to(
            dout.astype(jnp.float32).reshape(()), (num_tokens,)
        )
    else:
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    w_q, w_scale = _quantize_weights_colwise(weights)
    x_q, x_scale = _quantize_x_rowwise(x, interpret=interpret)

    x_q_chunks = x_q.reshape(num_chunks, chunk, hidden)
    x_s_chunks = x_scale.reshape(num_chunks, chunk, 1)
    label_chunks = labels.reshape(num_chunks, chunk)
    lse_chunks = lse.astype(jnp.float32).reshape(num_chunks, chunk)
    dout_chunks = dout_rows.reshape(num_chunks, chunk)
    vocab_arange = jnp.arange(vocab, dtype=jnp.int32)[None, :]

    def _bwd_chunk(dw_acc, inputs):
        xq_c, xs_c, lbl_c, lse_c, dout_c = inputs
        raw_logits = (
            jax.lax.dot_general(
                xq_c,
                w_q,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * xs_c
            * w_scale
        )
        logits_c, tanh_c = _apply_logit_transform(
            raw_logits, soft_cap=soft_cap, output_multiplier=output_multiplier
        )
        probs_c = jnp.exp(logits_c - lse_c[:, None])
        is_target = (vocab_arange == lbl_c[:, None]).astype(jnp.float32)
        dlogits_c = (probs_c - is_target) * dout_c[:, None]
        if tanh_c is not None:
            dlogits_c = dlogits_c * (1.0 - tanh_c * tanh_c)
        if output_multiplier != 1.0:
            dlogits_c = dlogits_c * output_multiplier

        # dInput: row-quantize (dlogits * w_scale) to e5m2, contract with w_q.
        v_dx = dlogits_c * w_scale
        dx_amax = jnp.max(jnp.abs(v_dx), axis=1, keepdims=True)
        dx_scale = fp8_scale.scale_from_amax(dx_amax, BWD_DTYPE)
        dx_dy_q = (v_dx * (1.0 / dx_scale)).astype(BWD_DTYPE)
        dx_c = (
            jax.lax.dot_general(
                dx_dy_q,
                w_q,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * dx_scale
        )

        # dWeight: col-quantize (dlogits * x_scale) to e5m2, contract with x_q.
        v_dw = dlogits_c * xs_c
        dw_amax = jnp.max(jnp.abs(v_dw), axis=0, keepdims=True)
        dw_scale = fp8_scale.scale_from_amax(dw_amax, BWD_DTYPE)
        dw_dy_q = (v_dw * (1.0 / dw_scale)).astype(BWD_DTYPE)
        dw_c = (
            jax.lax.dot_general(
                xq_c,
                dw_dy_q,
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * dw_scale
        )
        return (dw_acc + dw_c.astype(weights.dtype)).astype(weights.dtype), dx_c.astype(x.dtype)

    dw_init = jnp.zeros((hidden, vocab), dtype=weights.dtype)
    dw_acc, dx_chunks = jax.lax.scan(
        _bwd_chunk,
        dw_init,
        (x_q_chunks, x_s_chunks, label_chunks, lse_chunks, dout_chunks),
    )
    grad_x = dx_chunks.reshape(num_tokens, hidden).astype(x.dtype)
    grad_w = dw_acc
    return grad_x, grad_w


__all__ = [
    "fp8_linear_ce_bwd",
    "fp8_linear_ce_fwd",
]
