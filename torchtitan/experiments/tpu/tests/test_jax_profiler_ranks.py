"""``TT_JAX_PROFILE_RANKS``: which global ranks the JAX profiler traces."""

import os
import unittest
from unittest import mock

from torchtitan.experiments.tpu.profiling import jax_profiler


class TracesThisRankTest(unittest.TestCase):

  def test_default_traces_rank_zero_only(self):
    for rank, want in (("0", True), ("8", False)):
      with mock.patch.dict(os.environ, {"RANK": rank}):
        os.environ.pop("TT_JAX_PROFILE_RANKS", None)
        self.assertEqual(jax_profiler._traces_this_rank(), want, rank)

  def test_listed_ranks(self):
    # Ranks 0, 1, 8, 9: four ranks of one EP group on two hosts.
    for rank, want in (
        ("0", True),
        ("1", True),
        ("8", True),
        ("9", True),
        ("2", False),
        ("16", False),
    ):
      with mock.patch.dict(
          os.environ, {"RANK": rank, "TT_JAX_PROFILE_RANKS": "0, 1,8,9"}
      ):
        self.assertEqual(jax_profiler._traces_this_rank(), want, rank)


if __name__ == "__main__":
  unittest.main()
