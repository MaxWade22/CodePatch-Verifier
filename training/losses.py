"""Core mathematical objectives & calibration routines for CodePatch-Verifier.

Includes:
  1. Hard-Negative Weighted BCE Loss (Model 1: Pointwise Discriminative ORM)
  2. Post-hoc Temperature Scaling NLL optimizer (strictly fit on internal train_cal fold)
  3. Margin Bradley-Terry Loss + L2 Score Regularization (Model 2: Pairwise BT-RM)
  4. Numerically stable Generative Critique-RM continuous PASS/FAIL logit scoring (Model 3)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple


def sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def log_sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        return -math.log1p(math.exp(-x))
    return x - math.log1p(math.exp(x))


def compute_critique_logit_score(logit_pass: float, logit_fail: float) -> float:
    """Compute s_gen = exp(l_PASS) / (exp(l_PASS) + exp(l_FAIL)) = sigmoid(l_PASS - l_FAIL)."""
    return sigmoid_scalar(float(logit_pass) - float(logit_fail))


def compute_nll_from_logits(logits: Sequence[float], labels: Sequence[int], temperature: float = 1.0) -> float:
    """Binary negative log-likelihood at given temperature T > 0."""
    if not logits:
        return 0.0
    t = max(1e-6, float(temperature))
    total = 0.0
    for s, y in zip(logits, labels):
        z = float(s) / t
        if int(y) == 1:
            total += -log_sigmoid_scalar(z)
        else:
            total += -log_sigmoid_scalar(-z)
    return total / float(len(logits))


def fit_temperature_scaling(
    logits: Sequence[float],
    labels: Sequence[int],
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    max_iter: int = 80,
) -> Dict[str, float]:
    """Fit optimal scalar temperature T* > 0 minimizing NLL on calibration logits via Newton/bisection.

    Zero external optimizer dependencies; deterministic and convex in beta = 1/T.
    """
    if len(logits) != len(labels):
        raise ValueError(f"logits ({len(logits)}) and labels ({len(labels)}) length mismatch.")
    if not logits:
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0}

    nll_before = compute_nll_from_logits(logits, labels, temperature=1.0)

    # Optimize in log-space u = log(T) over [log(min_temp), log(max_temp)] using golden-section search
    # (1D unimodal / smooth objective, guaranteed bracketed global optimum with zero divergence risk).
    lo = math.log(min_temp)
    hi = math.log(max_temp)
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    def _obj(u: float) -> float:
        return compute_nll_from_logits(logits, labels, temperature=math.exp(u))

    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc = _obj(c)
    fd = _obj(d)

    for _ in range(max_iter):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = _obj(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = _obj(d)

    best_u = 0.5 * (lo + hi)
    best_t = math.exp(best_u)
    nll_after = compute_nll_from_logits(logits, labels, temperature=best_t)
    # Never worsen NLL relative to T=1.0
    if nll_after > nll_before:
        best_t = 1.0
        nll_after = nll_before

    return {
        "temperature": round(best_t, 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
    }


def compute_weighted_bce_loss(
    logits: Any,
    targets: Any,
    weights: Any = None,
    denom: Any = None,
) -> Any:
    """Hard-Negative Weighted BCE loss: mean_i(w_i * BCE(s_i, y_i)) with optional accumulation denom."""
    import torch.nn.functional as F

    logits_f = logits.float().view(-1)
    targets_f = targets.float().view(-1)
    per_sample = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
    if weights is not None:
        per_sample = per_sample * weights.float().view(-1)
    if denom is not None:
        return per_sample.sum() / denom
    return per_sample.mean()


def compute_pairwise_bt_loss(
    pos_scores: Any,
    neg_scores: Any,
    margin: Any = 0.2,
    l2_reg: float = 0.01,
    weights: Any = None,
    denom: Any = None,
) -> Tuple[Any, Dict[str, float]]:
    """Pairwise Bradley-Terry margin loss + L2 score regularization.

    L_BT = -E[log sigma(r+ - r- - m)] + lambda * E[(r+)^2 + (r-)^2]
    """
    import torch
    import torch.nn.functional as F

    r_pos = pos_scores.float().view(-1)
    r_neg = neg_scores.float().view(-1)
    m = margin.float().view(-1) if isinstance(margin, torch.Tensor) else float(margin)

    diff = r_pos - r_neg
    rank_loss = -F.logsigmoid(diff - m)
    reg_loss = float(l2_reg) * (r_pos.pow(2) + r_neg.pow(2))
    per_pair = rank_loss + reg_loss

    if weights is not None:
        per_pair = per_pair * weights.float().view(-1)

    total = per_pair.sum() / denom if denom is not None else per_pair.mean()
    with torch.no_grad():
        metrics = {
            "rank_loss": float(rank_loss.mean().item()),
            "reg_loss": float(reg_loss.mean().item()),
            "pair_acc": float((diff > 0.0).float().mean().item()),
            "mean_margin": float(diff.mean().item()),
        }
    return total, metrics
