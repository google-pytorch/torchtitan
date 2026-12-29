# Copyright 2026 Google LLC

"""Tests for the fork's empty-histogram guard in ``QuantileBalancer``."""

import torch

from torchtitan.models.common.moe import QuantileBalancer

_NUM_EXPERTS = 4
_TOP_K = 2
_NUM_BINS = 16
_NUM_TOKENS = 24


def _balancer() -> QuantileBalancer:
    return QuantileBalancer.Config(
        num_experts=_NUM_EXPERTS, top_k=_TOP_K, num_bins=_NUM_BINS
    ).build()


def _observe(balancer, expert_bias_E, padding_mask_T):
    generator = torch.Generator().manual_seed(0)
    scores_TE = torch.rand(_NUM_TOKENS, _NUM_EXPERTS, generator=generator)
    # The k-th largest biased score of each token, as the router passes it.
    cutoff_T1 = (scores_TE + expert_bias_E).topk(_TOP_K, dim=-1).values[:, -1:]
    balancer.observe(scores_TE, cutoff_T1, expert_bias_E, padding_mask_T)


def _upstream_estimate(histogram_EB, expert_bias_E, top_k, num_bins):
    """``estimate_expert_bias`` as upstream pytorch/torchtitan#4577 computes it."""
    num_experts = histogram_EB.shape[0]
    counts_E = histogram_EB.sum(dim=-1, dtype=torch.int64)
    target_count_E = counts_E.float() * (top_k / num_experts)
    cumulative_counts_EB = histogram_EB.cumsum(dim=-1, dtype=torch.int64)
    target_rank_E = target_count_E.ceil().to(torch.int64)
    target_bin_E = (cumulative_counts_EB < target_rank_E.unsqueeze(-1)).sum(dim=-1)
    target_bin_E1 = target_bin_E.unsqueeze(-1)
    counts_in_bin_E = histogram_EB.gather(-1, target_bin_E1).squeeze(-1)
    counts_before_E = (
        cumulative_counts_EB.gather(-1, target_bin_E1).squeeze(-1) - counts_in_bin_E
    )
    fraction_E = (target_count_E - counts_before_E.float()) / counts_in_bin_E.float()
    bin_width = (expert_bias_E.max() - expert_bias_E.min() + 2.0) / num_bins
    quantile_position_E = target_bin_E.float() + fraction_E
    return (quantile_position_E - quantile_position_E.mean()) * bin_width


def test_all_padding_step_leaves_expert_bias_unchanged():
    balancer = _balancer()
    expert_bias_E = torch.tensor([0.3, -0.1, -0.2, 0.0])
    _observe(balancer, expert_bias_E, torch.ones(_NUM_TOKENS, dtype=torch.bool))

    histogram_EB = balancer.required_bias_histogram_EB
    assert histogram_EB.count_nonzero().item() == 0
    # Upstream's formula is 0 / 0 here.
    upstream_E = _upstream_estimate(histogram_EB, expert_bias_E, _TOP_K, _NUM_BINS)
    assert upstream_E.isnan().all()

    next_expert_bias_E = balancer.estimate_expert_bias(histogram_EB, expert_bias_E)
    assert torch.isfinite(next_expert_bias_E).all()
    torch.testing.assert_close(next_expert_bias_E, expert_bias_E, rtol=0, atol=0)

    # What the optimizer pre-hook does with the estimate.
    stored_bias_E = expert_bias_E.clone()
    stored_bias_E.copy_(next_expert_bias_E)
    torch.testing.assert_close(stored_bias_E, expert_bias_E, rtol=0, atol=0)


def test_estimate_with_observations_matches_upstream():
    for padding_mask_T in (
        None,
        torch.arange(_NUM_TOKENS) >= _NUM_TOKENS - 5,
    ):
        balancer = _balancer()
        expert_bias_E = torch.tensor([0.3, -0.1, -0.2, 0.0])
        _observe(balancer, expert_bias_E, padding_mask_T)

        histogram_EB = balancer.required_bias_histogram_EB
        num_valid = _NUM_TOKENS if padding_mask_T is None else _NUM_TOKENS - 5
        assert histogram_EB.sum(dim=-1).tolist() == [num_valid] * _NUM_EXPERTS

        expected_E = _upstream_estimate(histogram_EB, expert_bias_E, _TOP_K, _NUM_BINS)
        assert torch.isfinite(expected_E).all()
        torch.testing.assert_close(
            balancer.estimate_expert_bias(histogram_EB, expert_bias_E),
            expected_E,
            rtol=0,
            atol=0,
        )
