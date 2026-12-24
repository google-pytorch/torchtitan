"""Qwen3's attention sublayer on MaxLean's fused kernels (TPU lane, opt-in).

Replaces, per Qwen3 decoder block, the XLA ops of the attention sublayer around the attention kernel:

* `--qwen3.use_fused_attn_in`: attention_norm, the packed Q/K/V projection, q_norm / k_norm and RoPE
  (`gen_attn_in`, one kernel writing q, k, v head-major), and their backward (`gen_attn_bwd_q`, XLA's
  dq Wq^T, `gen_attn_bwd_kv`, `gen_wgrad_norm_*`).
* `--qwen3.use_fused_attn_out` (on top of the first): the output projection and the residual add,
  x + o Wo (`gen_attn_out`), and its backward (`gen_attn_out_bwd`, `gen_wgrad_heads`).

The attention core is unchanged: the block's inner attention (Tokamax Splash, splash_tbwd) runs on the
kernels' outputs in the model layout. The feed-forward half of the block is the block's own.

Numerics: the kernels round where MaxLean's program does (bf16 after the input norm, after each projection,
after the q / k norm and after RoPE; norms and RoPE in f32), which is where torchtitan's ops round too,
up to the order of operations inside each f32 step. Weight gradients come out bf16 (the dtype autograd gives
a bf16 compute weight's gradient). Full remat: the forward op also returns the pre-norm q and k that the
backward reads; under the scan's recompute-everything policy the backward replays the op to get them.

Supported: exactly the generated shape -- Qwen3-235B-A22B per device, 16 x 4096 tokens (T = 65536), dim
4096, 64 query / 4 KV heads of 128, bf16 activations and weights, the TPU lane's packed Q/K/V
(`TpuPackedQKVLinear`, no bias), q/k RMSNorm, CosSinRoPE without scaling, eps 1e-6, packed-document
positions given. `block_unsupported_reason` / `call_unsupported_reason` refuse everything else; there is
no fallback to the XLA path.
"""

import types

import jax
import jax.numpy as jnp
import torch
from torch.distributed.tensor import DTensor, Replicate
import torch_remat as remat
from torch_tpu._internal import pallas

from torchtitan.experiments.tpu.components import unflatten_shim
from torchtitan.experiments.tpu.components.bld_layout import _BLDBlock
from torchtitan.experiments.tpu.components.qkv import TpuPackedQKVLinear
from torchtitan.experiments.tpu.components.unflatten_shim import UnflattenShim
from torchtitan.experiments.tpu.kernels.maxlean_qwen3 import (
    gen_attn_bwd_kv,
    gen_attn_bwd_q,
    gen_attn_in,
    gen_attn_out,
    gen_attn_out_bwd,
    gen_wgrad_heads,
    gen_wgrad_norm_kv,
    gen_wgrad_norm_q,
)
from torchtitan.models.common.attention import GQAttention
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.models.qwen3.model import Qwen3TransformerBlock

# The shape the kernels are generated for (see gen_attn_in.INPUT_SPECS).
BATCH, SEQ_LEN, DIM = 16, 4096, 4096
NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 64, 4, 128
TOKENS = BATCH * SEQ_LEN
Q_ROWS = NUM_HEADS * HEAD_DIM
KV_ROWS = NUM_KV_HEADS * HEAD_DIM
_WQKV_SHAPE = (Q_ROWS + 2 * KV_ROWS, DIM)  # torch layout [out, in]
_WO_SHAPE = (DIM, Q_ROWS)
# The kernels' eps, 0x1.0c6f7ap-20 (f32 bits 358637bd).
EPS = 1e-6


# ---- JAX side: the kernels on torchtitan's layouts ---------------------------------------------
# torch weights are [out, in]; the kernels take [in, out] (wq, wk, wv, wo). The transposes are XLA
# copies of the gathered weight (75 MB for wqkv, 64 MB for wo), and the weight gradients come back
# through the same transposes.


def _wqkv_in_out(wqkv: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
  return (
      wqkv[:Q_ROWS].T,
      wqkv[Q_ROWS:Q_ROWS + KV_ROWS].T,
      wqkv[Q_ROWS + KV_ROWS:].T,
  )


def attn_in_fwd(
    x: jax.Array,
    nw: jax.Array,
    wqkv: jax.Array,
    qnw: jax.Array,
    knw: jax.Array,
    cs: jax.Array,
    sn: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """x [T, D], norm weights [D] / [HD], wqkv [Q+2KV, D], cs / sn [T, HD] f32 per-token RoPE tables.

  Returns q [T, H*HD], k [T, N*HD] (pre-norm projections, for the backward) and qr [B, H, S, HD],
  kr, vr [B, N, S, HD] (normed, rotated; q unscaled).
  """
  wq, wk, wv = _wqkv_in_out(wqkv)
  with jax.named_scope("maxlean_attn_in"):
    return gen_attn_in.run(
        x, nw.reshape(1, DIM), wq, wk, wv, qnw.reshape(1, HEAD_DIM),
        knw.reshape(1, HEAD_DIM), cs, sn,
    )


def attn_in_bwd(
    x: jax.Array,
    nw: jax.Array,
    wqkv: jax.Array,
    qnw: jax.Array,
    knw: jax.Array,
    cs: jax.Array,
    sn: jax.Array,
    q: jax.Array,
    k: jax.Array,
    dqr: jax.Array,
    dkr: jax.Array,
    dvr: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Gradients of attn_in_fwd's qr, kr, vr: (dx, d nw, d wqkv, d qnw, d knw)."""
  _, wk, wv = _wqkv_in_out(wqkv)
  nw2 = nw.reshape(1, DIM)
  with jax.named_scope("maxlean_attn_bwd_q"):
    dq, dqnw = gen_attn_bwd_q.run(q, dqr, qnw.reshape(1, HEAD_DIM), cs, sn)
  # dq Wq^T in XLA, bf16 out, as MaxLean's full-remat backward (the q-part kernel would stream Wq).
  dhq = jnp.dot(
      dq, wqkv[:Q_ROWS], preferred_element_type=jnp.float32
  ).astype(dq.dtype)
  with jax.named_scope("maxlean_attn_bwd_kv"):
    dx, dkv, dnw, dknw = gen_attn_bwd_kv.run(
        x, k, dkr, dvr, dhq, nw2, wk, wv, knw.reshape(1, HEAD_DIM), cs, sn
    )
  with jax.named_scope("maxlean_wgrad_norm"):
    dwq = gen_wgrad_norm_q.run(x, nw2, dq)
    dwkv = gen_wgrad_norm_kv.run(x, nw2, dkv)
  dwqkv = jnp.concatenate([dwq.T, dwkv.T], axis=0)
  return (
      dx,
      dnw.reshape(DIM),
      dwqkv,
      dqnw.reshape(HEAD_DIM),
      dknw.reshape(HEAD_DIM),
  )


def attn_out_fwd(o: jax.Array, wo: jax.Array, x: jax.Array) -> jax.Array:
  """x + o Wo^T: o [B, H, S, HD] head-major, wo [D, H*HD] (torch), x [T, D]."""
  with jax.named_scope("maxlean_attn_out"):
    return gen_attn_out.run(o, wo.T, x)


def attn_out_bwd(
    o: jax.Array, wo: jax.Array, dx2: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Gradients of attn_out_fwd's o and wo (x's is dx2 itself): (dO [B, H, S, HD], dWo [D, H*HD])."""
  with jax.named_scope("maxlean_attn_out_bwd"):
    do = gen_attn_out_bwd.run(dx2, wo.T)
  with jax.named_scope("maxlean_wgrad_heads"):
    dwo = gen_wgrad_heads.run(o, dx2)
  return do, dwo.T


# ---- torch ops and autograd --------------------------------------------------------------------

attn_in_op = pallas.jax_op("maxlean::qwen3_attn_in_fwd", attn_in_fwd)
attn_in_bwd_op = pallas.jax_op("maxlean::qwen3_attn_in_bwd", attn_in_bwd)
attn_out_op = pallas.jax_op("maxlean::qwen3_attn_out_fwd", attn_out_fwd)
attn_out_bwd_op = pallas.jax_op("maxlean::qwen3_attn_out_bwd", attn_out_bwd)


def _attn_in_setup_context(ctx, inputs, output):
  x, nw, wqkv, qnw, knw, cs, sn = inputs
  q, k = output[:2]
  ctx.save_for_backward(x, nw, wqkv, qnw, knw, cs, sn, q, k)


def _attn_in_backward(ctx, dq, dk, dqr, dkr, dvr):
  # q and k are outputs only so that the backward can read them; `attn_in` does not hand them out,
  # so nothing downstream contributes a gradient to them.
  del dq, dk
  x, nw, wqkv, qnw, knw, cs, sn, q, k = ctx.saved_tensors
  dx, dnw, dwqkv, dqnw, dknw = attn_in_bwd_op(
      x, nw, wqkv, qnw, knw, cs, sn, q, k,
      dqr.contiguous(), dkr.contiguous(), dvr.contiguous(),
  )
  return dx, dnw, dwqkv, dqnw, dknw, None, None


attn_in_op.register_autograd(
    _attn_in_backward, setup_context=_attn_in_setup_context
)


def _attn_out_setup_context(ctx, inputs, output):
  del output
  o, wo, _ = inputs
  ctx.save_for_backward(o, wo)


def _attn_out_backward(ctx, dx2):
  o, wo = ctx.saved_tensors
  dx2 = dx2.contiguous()
  do, dwo = attn_out_bwd_op(o, wo, dx2)
  return do, dwo, dx2


attn_out_op.register_autograd(
    _attn_out_backward, setup_context=_attn_out_setup_context
)


def attn_in(x, nw, wqkv, qnw, knw, cs, sn):
  """(qr, kr, vr): the normed, rotated q [B, H, S, HD] and k, v [B, N, S, HD] of x [T, D]."""
  _, _, qr, kr, vr = attn_in_op(x, nw, wqkv, qnw, knw, cs, sn)
  return qr, kr, vr


def attn_out(o, wo, x):
  """x + o Wo^T for the head-major attention output o [B, H, S, HD]."""
  return attn_out_op(o, wo, x)


# ---- the decoder block -------------------------------------------------------------------------


def _local(t: torch.Tensor, what: str) -> torch.Tensor:
  """A replicated compute tensor as a plain one; refuses a sharded DTensor."""
  if isinstance(t, DTensor):
    if not all(isinstance(p, Replicate) for p in t.placements):
      raise ValueError(
          f"maxlean_qwen3: {what} is a DTensor with placements {t.placements};"
          " the fused kernels need the whole (all-gathered) tensor."
      )
    return t.to_local()
  return t


# The checks below read module structure only, never parameters: with the graph trainer's
# `use_scan_layers` the layers hold none of their own (graph_trainer/layer_stack.py stacks them before
# FSDP), and a layer's weights exist only inside its forward, bound by `functional_call`.
def _norm_reason(norm, n: int, what: str) -> str | None:
  if not isinstance(norm, torch.nn.RMSNorm):
    return f"{what} is {type(norm).__name__}, not RMSNorm"
  if tuple(norm.normalized_shape) != (n,) or not norm.elementwise_affine:
    return f"{what} normalizes {tuple(norm.normalized_shape)} (affine: {norm.elementwise_affine}), not ({n},) with a weight"
  if norm.eps is None or abs(norm.eps - EPS) > 1e-12:
    return f"{what} has eps {norm.eps}; the kernels are generated for {EPS}"
  return None


def block_unsupported_reason(block: torch.nn.Module) -> str | None:
  """Why the fused kernels cannot compute this decoder block's attention sublayer, or None."""
  attn = getattr(block, "attention", None)
  if not isinstance(attn, GQAttention):
    return f"its attention is {type(attn).__name__}, not GQAttention"
  if "forward" in vars(block):
    return "its forward is already patched"
  for reason in (
      _norm_reason(getattr(block, "attention_norm", None), DIM, "attention_norm"),
      _norm_reason(attn.q_norm, HEAD_DIM, "q_norm"),
      _norm_reason(attn.k_norm, HEAD_DIM, "k_norm"),
  ):
    if reason is not None:
      return reason
  shape = (attn.n_heads, attn.n_kv_heads, attn.head_dim)
  if shape != (NUM_HEADS, NUM_KV_HEADS, HEAD_DIM):
    return (
        f"heads / kv heads / head dim are {shape}; the kernels are generated for"
        f" {(NUM_HEADS, NUM_KV_HEADS, HEAD_DIM)}"
    )
  qkv = attn.qkv_linear
  if not isinstance(qkv, TpuPackedQKVLinear) or qkv.k_eq_v:
    return (
        f"its Q/K/V projection is {type(qkv).__name__} (k_eq_v="
        f"{getattr(qkv, 'k_eq_v', None)}); the kernels read the packed [Q; K; V]"
        " weight of TpuPackedQKVLinear"
    )
  for lin, shape, what in (
      (qkv.wqkv_packed, _WQKV_SHAPE, "wqkv"),
      (attn.wo, _WO_SHAPE, "wo"),
  ):
    if (lin.out_features, lin.in_features) != shape:
      return f"{what} is {(lin.out_features, lin.in_features)}, not {shape}"
  rope = attn.rope
  if type(rope) is not CosSinRoPE or rope.config.scaling != "none":
    return (
        f"its RoPE is {type(rope).__name__} (scaling"
        f" {getattr(getattr(rope, 'config', None), 'scaling', None)}); the kernels"
        " rotate halves with unscaled cos / sin tables (CosSinRoPE)"
    )
  if attn.scaling is not None and abs(attn.scaling - HEAD_DIM**-0.5) > 1e-9:
    return f"its softmax scale is {attn.scaling}, not 1 / sqrt({HEAD_DIM})"
  return None


def call_unsupported_reason(x, positions, attention_masks) -> str | None:
  """Why the fused kernels cannot run on these block inputs, or None."""
  if isinstance(x, DTensor):
    return "the block input is a DTensor"
  if tuple(x.shape) != (TOKENS, DIM) or x.dtype != torch.bfloat16:
    return (
        f"the block input is {tuple(x.shape)} {x.dtype}; the kernels are generated"
        f" for ({TOKENS}, {DIM}) bf16 ({BATCH} x {SEQ_LEN} tokens per device)"
    )
  if unflatten_shim.get_unflatten_seq_len() != SEQ_LEN:
    return (
        f"the rows are {unflatten_shim.get_unflatten_seq_len()} tokens long;"
        f" the kernels are generated for {SEQ_LEN}"
    )
  if positions is None:
    return "no positions are given (the kernels take per-token RoPE positions)"
  if positions.numel() != TOKENS:
    return f"positions has {positions.numel()} entries, not {TOKENS}"
  if attention_masks is not None:
    return "a runtime attention mask is given"
  return None


def _weight(t: torch.Tensor, what: str, shape: tuple[int, ...]) -> torch.Tensor:
  """A weight as the forward sees it (gathered, compute dtype); refuses another shape or dtype."""
  t = _local(t, what)
  if t.dtype != torch.bfloat16 or tuple(t.shape) != shape:
    raise ValueError(
        f"maxlean_qwen3: {what} is {tuple(t.shape)} {t.dtype}; the kernels take {shape} bf16"
    )
  return t


def fused_attention_sublayer(
    block: torch.nn.Module,
    x: torch.Tensor,
    positions: torch.Tensor,
    segment_ids: torch.Tensor | None,
    *,
    attn_out_kernels: bool,
) -> torch.Tensor:
  """x + attention(attention_norm(x)) of a Qwen3 decoder block, for x [T, D]."""
  attn = block.attention
  if attn.qkv_linear.wqkv_packed.bias is not None or attn.wo.bias is not None:
    raise ValueError("maxlean_qwen3: a Q/K/V or output projection has a bias.")
  rope_TW = attn.rope.cache[_local(positions, "positions").reshape(-1)].float()
  qr, kr, vr = attn_in(
      x,
      _weight(block.attention_norm.weight, "attention_norm.weight", (DIM,)),
      _weight(attn.qkv_linear.wqkv_packed.weight, "wqkv_packed.weight", _WQKV_SHAPE),
      _weight(attn.q_norm.weight, "q_norm.weight", (HEAD_DIM,)),
      _weight(attn.k_norm.weight, "k_norm.weight", (HEAD_DIM,)),
      rope_TW[:, :HEAD_DIM].contiguous(),
      rope_TW[:, HEAD_DIM:].contiguous(),
  )
  # The inner attention reads [B, S, heads, HD] and transposes to head-major again inside its JAX
  # op; XLA cancels the two transposes.
  q, k, v = (t.transpose(1, 2) for t in (qr, kr, vr))
  if not isinstance(attn.inner_attention, UnflattenShim):
    q, k, v = (t.reshape(TOKENS, *t.shape[2:]) for t in (q, k, v))
  out = remat.region(
      attn.inner_attention,
      attn.remat_region_name("inner_attention"),
      recompute=attn.remat_should_recompute("inner_attention"),
  )(
      q,
      k,
      v,
      attention_masks=None,
      scale=attn.scaling,
      enable_gqa=attn.enable_gqa,
      positions=positions,
      segment_ids=segment_ids,
  )
  remat.recompute_needs_tensor(out)
  if attn_out_kernels:
    o = out.reshape(BATCH, SEQ_LEN, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    return attn_out(o.contiguous(), _weight(attn.wo.weight, "wo.weight", _WO_SHAPE), x)
  out = remat.region(
      attn.wo,
      attn.remat_region_name("wo"),
      recompute=attn.remat_should_recompute("wo"),
  )(out.reshape(TOKENS, NUM_HEADS * HEAD_DIM))
  return x + out


def fused_block_forward(
    self,
    x: torch.Tensor,
    attention_masks=None,
    positions: torch.Tensor | None = None,
    segment_ids: torch.Tensor | None = None,
    *,
    padding_mask: torch.Tensor | None = None,
):
  """Qwen3TransformerBlock.forward with the attention sublayer on the fused kernels."""
  reason = call_unsupported_reason(x, positions, attention_masks)
  if reason is not None:
    raise ValueError(f"maxlean_qwen3 fused attention: {reason}.")
  x = fused_attention_sublayer(
      self, x, positions, segment_ids,
      attn_out_kernels=self._maxlean_attn_out_kernels,
  )
  # The feed-forward half as the block's own forward: on the [B, L, D] view when the TPU [B, L]
  # block layout patched this block (see bld_layout.py), else on [T, D].
  if isinstance(self, _BLDBlock):
    x = x.view(BATCH, SEQ_LEN, DIM)
  if self.moe_enabled:
    x = x + self.moe(self.ffn_norm(x), padding_mask_T=padding_mask)
  else:
    x = x + self.feed_forward(self.ffn_norm(x))
  return x.reshape(TOKENS, DIM)


def use_fused_attention_patch(
    model: torch.nn.Module, *, attn_out_kernels: bool
) -> int:
  """Runs every Qwen3 decoder block's attention sublayer on the fused kernels.

  Patches the block instances' forward (after `apply_bld_layout`, whose [B, L] view the feed-forward
  half keeps). Returns the number of blocks patched; raises ValueError if a Qwen3 block is
  unsupported or the model has none.
  """
  patched = 0
  for name, module in model.named_modules():
    if not isinstance(module, Qwen3TransformerBlock):
      continue
    reason = block_unsupported_reason(module)
    if reason is not None:
      raise ValueError(f"maxlean_qwen3 fused attention: {name}: {reason}.")
    module._maxlean_attn_out_kernels = attn_out_kernels
    module.forward = types.MethodType(fused_block_forward, module)
    patched += 1
  if patched == 0:
    raise ValueError(
        "maxlean_qwen3 fused attention was requested but the model has no"
        " Qwen3TransformerBlock."
    )
  return patched
