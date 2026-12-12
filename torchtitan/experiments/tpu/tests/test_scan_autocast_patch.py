"""Unit tests for letting `scan` fall through `AutocastPrivateUse1`.

CPU only. A CPU run never has TPU autocast active, so the end-to-end test uses
`AutocastCPU` as a stand-in: it makes that key a non-fallthrough key of `scan`
(which is what `AutocastPrivateUse1` is by default), shows the trace fails
under CPU autocast, and passes once the key falls through.
"""

from absl.testing import absltest
import torch
from torch._higher_order_ops.cond import cond_op
from torch._higher_order_ops.scan import scan, scan_op

from torchtitan.experiments.tpu.components import scan_autocast_patch


_KEY = getattr(torch._C.DispatchKey, "AutocastPrivateUse1", None)


class ScanAutocastPatchTest(absltest.TestCase):

    def setUp(self):
        super().setUp()
        if _KEY is None:
            self.skipTest("DispatchKey.AutocastPrivateUse1 is not available")
        # Every test starts from torch's default: scan does not fall through.
        self._keys = scan_op.non_fallthrough_keys
        self._cond_keys = cond_op.non_fallthrough_keys
        self._marked = scan_op.__dict__.get("_torchtitan_autocast_patched")
        scan_op.non_fallthrough_keys = self._keys.add(_KEY)
        scan_op.__dict__.pop("_torchtitan_autocast_patched", None)

    def tearDown(self):
        scan_op.non_fallthrough_keys = self._keys
        cond_op.non_fallthrough_keys = self._cond_keys
        scan_op.__dict__.pop("_torchtitan_autocast_patched", None)
        if self._marked is not None:
            scan_op._torchtitan_autocast_patched = self._marked
        torch._dynamo.reset()
        super().tearDown()

    def test_scan_falls_through_and_reapplying_is_a_no_op(self):
        self.assertTrue(scan_op.non_fallthrough_keys.has(_KEY))
        self.assertTrue(scan_autocast_patch.apply_scan_autocast_fallthrough_patch())
        self.assertFalse(scan_op.non_fallthrough_keys.has(_KEY))
        self.assertTrue(scan_autocast_patch.apply_scan_autocast_fallthrough_patch())
        self.assertFalse(scan_op.non_fallthrough_keys.has(_KEY))

    def test_only_scan_is_touched(self):
        cond_op.non_fallthrough_keys = self._cond_keys.add(_KEY)
        scan_autocast_patch.apply_scan_autocast_fallthrough_patch()
        self.assertTrue(cond_op.non_fallthrough_keys.has(_KEY))

    def test_a_real_kernel_for_the_key_is_kept(self):
        sentinel = object()
        scan_op.py_kernels[_KEY] = sentinel
        try:
            self.assertTrue(
                scan_autocast_patch.apply_scan_autocast_fallthrough_patch()
            )
            self.assertIs(scan_op.py_kernels[_KEY], sentinel)
            self.assertTrue(scan_op.non_fallthrough_keys.has(_KEY))
        finally:
            del scan_op.py_kernels[_KEY]
            scan_op._dispatch_cache.clear()

    def test_scan_traces_under_autocast_once_the_key_falls_through(self):
        key = torch._C.DispatchKey.AutocastCPU
        scan_op.non_fallthrough_keys = scan_op.non_fallthrough_keys.add(key)

        def body(carry, x):
            out = carry + x
            return out, out.new_zeros(())

        run = torch.compile(
            lambda c, xs: scan(body, c, xs), backend="eager", fullgraph=True
        )
        init, xs = torch.zeros(4), torch.ones(3, 4)
        torch._dynamo.reset()
        with self.assertRaises(Exception):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                run(init, xs)
        scan_op.fallthrough(key)  # What the patch does, for the key CPU has.
        torch._dynamo.reset()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, _ = run(init, xs)
        torch.testing.assert_close(out, torch.full((4,), 3.0))


if __name__ == "__main__":
    absltest.main()
