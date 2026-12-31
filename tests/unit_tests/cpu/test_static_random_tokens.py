"""`TT_STATIC_RANDOM_TOKENS` (the graph trainer, `components/static_tokens.py`): one static uniform-random batch replaces every microbatch's
input and labels, one batch per microbatch of a step; off when unset."""

import itertools
import types

import pytest
import torch

from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.experiments.tpu.graph_trainer.tpu_graph_trainer import TpuGraphTrainer


def _trainer(ga=1):
  t = object.__new__(TpuGraphTrainer)
  t.gradient_accumulation_steps, t.num_pp_microbatches = ga, 1
  t.config = types.SimpleNamespace(training=types.SimpleNamespace(num_tokens_per_microbatch_per_dp_rank=8))
  t.metrics_processor = types.SimpleNamespace(ntokens_since_last_log=0, data_loading_times=[])
  return t


def _mbs(n):
  out = []
  for i in range(n):
    x = torch.arange(8, dtype=torch.int64).reshape(2, 4) + 10 * i
    out.append(TokenizedTrainingMicrobatch(input=x, labels=x + 1, positions=torch.zeros_like(x),
                                           padding_mask=torch.ones_like(x, dtype=torch.bool),
                                           num_valid_tokens=8))
  return out


def test_off_leaves_batches(monkeypatch):
  monkeypatch.delenv("TT_STATIC_RANDOM_TOKENS", raising=False)
  src = _mbs(3)
  got = list(itertools.islice(_trainer().microbatch_generator(src), len(src)))
  assert all(g is s for g, s in zip(got, src))


def test_on_static_uniform(monkeypatch):
  monkeypatch.setenv("TT_STATIC_RANDOM_TOKENS", "7")
  monkeypatch.setenv("TT_STATIC_RANDOM_VOCAB", "50")
  src = _mbs(3)
  got = list(itertools.islice(_trainer().microbatch_generator(src), len(src)))
  assert len(got) == 3
  for g, s in zip(got, src):
    assert g.input.shape == s.input.shape and g.input.dtype == s.input.dtype
    assert torch.equal(g.input, got[0].input) and torch.equal(g.labels, got[0].labels)
    assert torch.equal(g.positions, s.positions) and g.num_valid_tokens == s.num_valid_tokens
    assert int(g.input.min()) >= 0 and int(g.input.max()) < 50
  assert not torch.equal(got[0].input, src[0].input)
  again = list(itertools.islice(_trainer().microbatch_generator(_mbs(1)), 1))
  assert torch.equal(again[0].input, got[0].input)        # seeded


def test_full_causal_positions(monkeypatch):
  monkeypatch.delenv("TT_STATIC_RANDOM_TOKENS", raising=False)
  monkeypatch.setenv("TT_STATIC_FULL_CAUSAL", "4")
  src = _mbs(2)
  got = list(itertools.islice(_trainer().microbatch_generator(src), len(src)))
  for g, s in zip(got, src):
    assert torch.equal(g.positions, torch.arange(4).repeat(2, 1))   # one segment per row
    assert torch.equal(g.input, s.input) and torch.equal(g.labels, s.labels)


def test_full_causal_rejects_partial_rows(monkeypatch):
  monkeypatch.setenv("TT_STATIC_FULL_CAUSAL", "3")
  with pytest.raises(ValueError, match="not whole rows"):
    list(itertools.islice(_trainer().microbatch_generator(_mbs(1)), 1))


def test_ga1_matches_single_static_draw(monkeypatch):
  monkeypatch.setenv("TT_STATIC_RANDOM_TOKENS", "7")
  monkeypatch.setenv("TT_STATIC_RANDOM_VOCAB", "50")
  g = torch.Generator().manual_seed(7 * 1000003 + 0)    # the single-batch draw before per-microbatch batches
  inp = torch.randint(0, 50, (2, 4), generator=g, dtype=torch.int64)
  lab = torch.randint(0, 50, (2, 4), generator=g, dtype=torch.int64)
  got = list(itertools.islice(_trainer(ga=1).microbatch_generator(_mbs(3)), 3))
  for x in got:
    assert torch.equal(x.input, inp) and torch.equal(x.labels, lab)


def test_ga2_microbatches_differ_and_repeat_per_step(monkeypatch):
  monkeypatch.setenv("TT_STATIC_RANDOM_TOKENS", "7")
  monkeypatch.setenv("TT_STATIC_RANDOM_VOCAB", "50")
  one = list(itertools.islice(_trainer(ga=1).microbatch_generator(_mbs(1)), 1))[0]
  got = list(itertools.islice(_trainer(ga=2).microbatch_generator(_mbs(6)), 6))
  assert torch.equal(got[0].input, one.input) and torch.equal(got[0].labels, one.labels)
  assert not torch.equal(got[0].input, got[1].input) and not torch.equal(got[0].labels, got[1].labels)
  for i in range(2, 6):                                 # steps 2 and 3 repeat step 1's two batches
    assert torch.equal(got[i].input, got[i % 2].input) and torch.equal(got[i].labels, got[i % 2].labels)
