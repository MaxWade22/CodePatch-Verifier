"""Numerical & gradient unit tests for BCE ORM, Pairwise BT-RM, Temperature Scaling, Critique Logit, and Calibration."""

from __future__ import annotations

import math

import pytest

from eval.eval_calibration_fp import (
    compute_auprc,
    compute_auroc,
    compute_calibration_metrics,
    evaluate_verifier_calibration_and_fp,
)
from training.losses import (
    compute_critique_logit_score,
    compute_nll_from_logits,
    compute_pairwise_bt_loss,
    compute_weighted_bce_loss,
    fit_temperature_scaling,
    sigmoid_scalar,
)
from verifier.constants import TIER_2_MEDIUM_NEG, TIER_3_HARD_NEG, TIER_POSITIVE

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_critique_logit_score_stability_and_symmetry() -> None:
    assert abs(compute_critique_logit_score(2.0, 2.0) - 0.5) < 1e-12
    assert abs(compute_critique_logit_score(1002.0, 1000.0) - sigmoid_scalar(2.0)) < 1e-12
    assert abs(compute_critique_logit_score(-1000.0, -998.0) - sigmoid_scalar(-2.0)) < 1e-12
    assert compute_critique_logit_score(5.0, 1.0) > 0.98
    assert compute_critique_logit_score(1.0, 5.0) < 0.02


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    # Overconfident model: logits scaled by 5x -> T* should be > 1 and strictly lower NLL
    logits = [5.0, 4.0, 3.0, -4.0, -5.0, 3.5, -3.5, 2.5]
    labels = [1, 1, 1, 0, 0, 0, 1, 1]  # 2 misclassified overconfident points!

    res = fit_temperature_scaling(logits, labels)
    assert res["temperature"] > 1.2
    assert res["nll_after"] < res["nll_before"]
    assert abs(compute_nll_from_logits(logits, labels, res["temperature"]) - res["nll_after"]) < 1e-5


def test_auroc_auprc_and_ece_exactness() -> None:
    assert compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]) == 1.0
    assert compute_auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert compute_auprc([1, 1, 0, 0], [0.9, 0.8, 0.3, 0.1]) == 1.0

    cal = compute_calibration_metrics([1, 1, 0, 0], [0.95, 0.85, 0.15, 0.05], n_bins=5)
    assert cal["ece"] < 0.15
    assert cal["brier"] < 0.03

    pool = [
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 0, "unified_diff": "+a", "public_pass": True, "hidden_pass": True, "tier": TIER_POSITIVE},
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 1, "unified_diff": "+b", "public_pass": True, "hidden_pass": False, "tier": TIER_3_HARD_NEG},
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 2, "unified_diff": "+c", "public_pass": False, "hidden_pass": False, "tier": TIER_2_MEDIUM_NEG},
    ]
    scores = {("t1", 0): 2.0, ("t1", 1): -1.0, ("t1", 2): -2.0}
    rep = evaluate_verifier_calibration_and_fp(pool, scores)
    assert rep["auroc_overall"] == 1.0
    assert rep["auroc_pos_vs_tier3_hard_neg"] == 1.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local test env")
def test_weighted_bce_loss_and_hard_neg_gradient_ratio() -> None:
    logits = torch.tensor([0.5, 0.5], dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([0.0, 0.0], dtype=torch.float32)
    weights = torch.tensor([1.0, 2.0], dtype=torch.float32)

    loss = compute_weighted_bce_loss(logits, targets, weights=weights)
    loss.backward()
    assert logits.grad is not None
    # Sample 1 (Tier-3 Hard Neg, w=2.0) must receive exactly 2x gradient magnitude of Sample 0 (w=1.0)
    ratio = float((logits.grad[1] / logits.grad[0]).item())
    assert abs(ratio - 2.0) < 1e-5


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local test env")
def test_pairwise_bt_margin_loss_and_l2_reg() -> None:
    r_pos = torch.tensor([1.0, 0.5], dtype=torch.float32, requires_grad=True)
    r_neg = torch.tensor([0.2, 0.9], dtype=torch.float32, requires_grad=True)
    margin = torch.tensor([0.2, 0.35], dtype=torch.float32)

    loss, m = compute_pairwise_bt_loss(r_pos, r_neg, margin=margin, l2_reg=0.01)
    assert m["pair_acc"] == 0.5
    loss.backward()
    assert r_pos.grad is not None and r_neg.grad is not None
    # Pair 1 is misranked (r_pos=0.5 < r_neg=0.9), so r_pos should get negative grad (push up)
    # and r_neg should get positive grad (push down).
    assert float(r_pos.grad[1].item()) < 0.0
    assert float(r_neg.grad[1].item()) > 0.0
    assert math.isfinite(float(loss.item()))


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local test env")
def test_two_phase_bt_backward_matches_joint_backward() -> None:
    """Verify two-phase chain-rule pairwise backward produces bit-for-bit identical parameter grads."""
    torch.manual_seed(0)
    x_pos = torch.randn(1, 8)
    x_neg = torch.randn(1, 8)

    w_joint = torch.randn(8, 1, requires_grad=True)
    w_two = w_joint.detach().clone().requires_grad_(True)

    # Joint forward + backward
    rp_j = (x_pos @ w_joint).view(-1)
    rn_j = (x_neg @ w_joint).view(-1)
    loss_j, _ = compute_pairwise_bt_loss(rp_j, rn_j, margin=0.35, l2_reg=0.01)
    loss_j.backward()

    # Two-phase forward + backward
    with torch.no_grad():
        rp_det = (x_pos @ w_two).view(-1).detach()
        rn_det = (x_neg @ w_two).view(-1).detach()
    rp_leaf = rp_det.clone().requires_grad_(True)
    rn_leaf = rn_det.clone().requires_grad_(True)
    loss_2, _ = compute_pairwise_bt_loss(rp_leaf, rn_leaf, margin=0.35, l2_reg=0.01)
    g_pos, g_neg = torch.autograd.grad(loss_2, (rp_leaf, rn_leaf))

    ((x_pos @ w_two).view(-1) * g_pos.detach()).sum().backward()
    ((x_neg @ w_two).view(-1) * g_neg.detach()).sum().backward()

    assert torch.allclose(w_joint.grad, w_two.grad, atol=1e-6)


def test_build_same_task_pairs_prioritizes_hard_negatives() -> None:
    from training.train_pairwise_rm import build_same_task_pairs

    rows = [
        {"task_id": "t1", "hidden_pass": True, "tier": TIER_POSITIVE},
        {"task_id": "t1", "hidden_pass": False, "tier": TIER_3_HARD_NEG},
        {"task_id": "t1", "hidden_pass": False, "tier": TIER_3_HARD_NEG},
        {"task_id": "t1", "hidden_pass": False, "tier": TIER_2_MEDIUM_NEG},
        {"task_id": "t1", "hidden_pass": False, "tier": "tier1_easy_neg"},
        {"task_id": "t1", "hidden_pass": False, "tier": "tier1_easy_neg"},
    ]
    pairs, stats = build_same_task_pairs(rows, max_pairs_per_task=4, hard_neg_priority=True)
    assert len(pairs) == 4
    assert stats["tier3_hard_pairs"] == 2
    assert stats["tier2_medium_pairs"] == 1
    assert stats["tier1_easy_pairs"] == 1
    assert all(p.margin == 0.35 for p in pairs if p.neg_tier == TIER_3_HARD_NEG)

