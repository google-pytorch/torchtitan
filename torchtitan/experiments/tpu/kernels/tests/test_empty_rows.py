# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for ``kernels/empty_rows.py`` (uninitialized TPU row buffers).

The lowering test runs anywhere: it exports the JAX function for TPU and checks
that it is XLA's ``AllocateBuffer`` custom call, not a fill.
"""

from absl.testing import absltest
import jax
import jax.numpy as jnp

from torchtitan.experiments.tpu.kernels import empty_rows


class EmptyRowsTest(absltest.TestCase):

  def test_shape_and_dtype_follow_like(self):
    like = jax.ShapeDtypeStruct((3, 2, 128), jnp.bfloat16)
    out = jax.eval_shape(lambda x: empty_rows._empty_rows_jax(x, 7), like)
    self.assertEqual(out.shape, (7, 2, 128))
    self.assertEqual(out.dtype, jnp.bfloat16)

  def test_lowers_to_allocate_buffer_on_tpu(self):
    like = jax.ShapeDtypeStruct((16, 7168), jnp.bfloat16)
    exported = jax.export.export(
        jax.jit(lambda x: empty_rows._empty_rows_jax(x, 256)),
        platforms=("tpu",),
    )(like)
    text = exported.mlir_module()
    self.assertIn("AllocateBuffer", text)
    self.assertNotIn("stablehlo.broadcast", text)


if __name__ == "__main__":
  absltest.main()
