"""Discrimination, Probability Calibration, and Weak-Test False-Positive Interception Evaluator.

Computes:
  - Overall AUROC & AUPRC
  - Tier-3 Hard Negative AUROC (Positive vs Weak-Test False Positive: public_pass=1, hidden_pass=0)
  - Non-Empty Negative AUROC (diagnoses whether the verifier beats length/empty-diff shortcuts)
  - Expected Calibration Error (ECE, 10-bin), Brier Score, and Binary NLL
  - Weak-Test False Positive Interception Rate at fixed thresholds and fixed TP-retention operating points
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from eval.eval_tts_scaling import evaluate_dual_gate, load_jsonl, load_scores_jsonl, sigmoid
from verifier.constants import TIER_1_EASY_NEG, TIER_2_MEDIUM_NEG, TIER_3_HARD_NEG, TIER_POSITIVE


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Exact Mann-Whitney U / trapezoidal AUROC with average-rank tie handling (zero external deps)."""
    if len(labels) != len(scores) or not labels:
        return None
    n_pos = sum(1 for y in labels if int(y) == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if int(paired[k][1]) == 1:
                rank_sum_pos += avg_rank
        i = j

    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u / float(n_pos * n_neg), 4)


def compute_auprc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Exact Average Precision (AUPRC) sorted by descending score."""
    if len(labels) != len(scores) or not labels:
        return None
    n_pos = sum(1 for y in labels if int(y) == 1)
    if n_pos == 0:
        return None

    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    ap = 0.0
    for idx, (_, y) in enumerate(paired, start=1):
        if int(y) == 1:
            tp += 1
            ap += tp / float(idx)
    return round(ap / float(n_pos), 4)


def compute_calibration_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute ECE, Brier Score, NLL, and reliability-diagram bin statistics."""
    n = len(labels)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "nll": 0.0, "bins": []}

    brier = 0.0
    nll = 0.0
    bins_conf: List[List[float]] = [[] for _ in range(n_bins)]
    bins_acc: List[List[int]] = [[] for _ in range(n_bins)]

    for y_raw, p_raw in zip(labels, probs):
        y = int(y_raw)
        p = min(1.0 - 1e-7, max(1e-7, float(p_raw)))
        brier += (p - y) ** 2
        nll += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
        b_idx = min(n_bins - 1, int(p * n_bins))
        bins_conf[b_idx].append(p)
        bins_acc[b_idx].append(y)

    ece = 0.0
    bin_rows: List[Dict[str, Any]] = []
    for b in range(n_bins):
        cnt = len(bins_conf[b])
        if cnt == 0:
            bin_rows.append(
                {
                    "bin_low": round(b / n_bins, 2),
                    "bin_high": round((b + 1) / n_bins, 2),
                    "count": 0,
                    "avg_conf": None,
                    "avg_acc": None,
                }
            )
            continue
        avg_c = sum(bins_conf[b]) / cnt
        avg_a = sum(bins_acc[b]) / cnt
        ece += (cnt / float(n)) * abs(avg_a - avg_c)
        bin_rows.append(
            {
                "bin_low": round(b / n_bins, 2),
                "bin_high": round((b + 1) / n_bins, 2),
                "count": cnt,
                "avg_conf": round(avg_c, 4),
                "avg_acc": round(avg_a, 4),
            }
        )

    return {
        "ece": round(ece, 4),
        "brier": round(brier / n, 4),
        "nll": round(nll / n, 4),
        "bins": bin_rows,
    }


def evaluate_fp_interception_at_tp_retention(
    pool_rows: Sequence[Dict[str, Any]],
    probs_map: Dict[Tuple[str, int], float],
    target_tp_retentions: Sequence[float] = (0.95, 0.90, 0.85),
) -> List[Dict[str, Any]]:
    """On public_pass=True candidates, find the highest threshold keeping >= target TP retention."""
    pub = [r for r in pool_rows if r.get("public_pass")]
    tp_probs = sorted(
        float(probs_map.get((str(r["task_id"]), int(r["sample_idx"])), 0.0))
        for r in pub
        if r.get("hidden_pass")
    )
    fp_probs = [
        float(probs_map.get((str(r["task_id"]), int(r["sample_idx"])), 0.0))
        for r in pub
        if not r.get("hidden_pass")
    ]
    out: List[Dict[str, Any]] = []
    for target in target_tp_retentions:
        if not tp_probs:
            out.append({"target_tp_retention": target, "tau": None, "fp_interception_rate": None, "actual_tp_retention": None})
            continue
        # Drop at most floor((1 - target) * len(tp_probs)) lowest-scoring true positives
        drop_idx = min(len(tp_probs) - 1, int(math.floor((1.0 - target) * len(tp_probs))))
        tau = tp_probs[drop_idx]
        kept_tp = sum(1 for p in tp_probs if p >= tau)
        caught_fp = sum(1 for p in fp_probs if p < tau)
        out.append(
            {
                "target_tp_retention": target,
                "tau": round(tau, 4),
                "actual_tp_retention": round(kept_tp / len(tp_probs), 4),
                "fp_interception_rate": round(caught_fp / max(1, len(fp_probs)), 4) if fp_probs else None,
                "caught_fp": caught_fp,
                "total_fp": len(fp_probs),
            }
        )
    return out


def evaluate_verifier_calibration_and_fp(
    pool_rows: Sequence[Dict[str, Any]],
    scores_map: Dict[Tuple[str, int], float],
    probs_map: Optional[Dict[Tuple[str, int], float]] = None,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Full discrimination + calibration + weak-test FP interception report."""
    eff_probs = probs_map if probs_map is not None else {k: sigmoid(v) for k, v in scores_map.items()}

    all_y: List[int] = []
    all_s: List[float] = []
    all_p: List[float] = []

    hard_y: List[int] = []
    hard_s: List[float] = []

    nonempty_y: List[int] = []
    nonempty_s: List[float] = []

    for r in pool_rows:
        key = (str(r["task_id"]), int(r["sample_idx"]))
        if key not in scores_map:
            continue
        y = 1 if r.get("hidden_pass") else 0
        s = float(scores_map[key])
        p = float(eff_probs[key])
        all_y.append(y)
        all_s.append(s)
        all_p.append(p)

        tier = str(r.get("tier", ""))
        if y == 1 or tier == TIER_3_HARD_NEG or (r.get("public_pass") and not r.get("hidden_pass")):
            hard_y.append(y)
            hard_s.append(s)
        if y == 1 or bool(str(r.get("unified_diff") or "").strip()):
            nonempty_y.append(y)
            nonempty_s.append(s)

    return {
        "num_scored": len(all_y),
        "num_positives": sum(all_y),
        "auroc_overall": compute_auroc(all_y, all_s),
        "auprc_overall": compute_auprc(all_y, all_s),
        "auroc_pos_vs_tier3_hard_neg": compute_auroc(hard_y, hard_s),
        "auroc_pos_vs_nonempty_neg": compute_auroc(nonempty_y, nonempty_s),
        "calibration": compute_calibration_metrics(all_y, all_p, n_bins=n_bins),
        "dual_gate": evaluate_dual_gate(pool_rows, eff_probs),
        "fp_interception_at_tp_retention": evaluate_fp_interception_at_tp_retention(pool_rows, eff_probs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Verifier AUROC, ECE, and Weak-Test FP Interception.")
    parser.add_argument("--pool", action="append", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for p in args.pool:
        rows.extend(load_jsonl(p))
    scores_map, probs_map = load_scores_jsonl(args.scores)

    report: Dict[str, Any] = {
        "combined": evaluate_verifier_calibration_and_fp(rows, scores_map, probs_map, n_bins=args.n_bins),
        "by_repo": {},
    }
    repos = sorted({str(r["repo_name"]) for r in rows})
    for repo in repos:
        sub = [r for r in rows if str(r["repo_name"]) == repo]
        report["by_repo"][repo] = evaluate_verifier_calibration_and_fp(sub, scores_map, probs_map, n_bins=args.n_bins)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["combined"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
