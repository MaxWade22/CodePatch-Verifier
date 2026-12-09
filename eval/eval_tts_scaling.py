"""Test-Time Scaling (N=1..16) evaluator with paired nested subsets & 95% Task-Cluster Bootstrap CI.

Evaluates baseline & verifier-guided selection strategies on the exact same frozen N=16 pool:
  1. Pass@1 (Greedy, sample_idx=0)
  2. Random@N (exact analytical expectation over samples[:N])
  3. Maj@N (AST/whitespace canonical diff-cluster majority vote)
  4. Weak-Filter + Random (filter public_pass=1, exact expected pass rate)
  5. Weak-Filter + Maj@N (filter public_pass=1, then diff-cluster majority vote)
  6. Verifier Best-of-N (argmax verifier score)
  7. Hybrid Verifier-Weighted Voting (argmax_cluster sum_{y in C} prob(y))
  8. Weak-Test + Verifier Best-of-N (filter public_pass=1, then argmax verifier score)
  9. Weak-Test + Verifier Dual Gate (reject weak-pass candidates below threshold tau -> FP interception)
 10. Oracle Pass@N + GapRecovery@N
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from verifier.constants import EMPTY_CLUSTER_KEY


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _is_nonempty_candidate(c: Dict[str, Any]) -> bool:
    cid = str(c.get("canonical_cluster_id") or "")
    if cid == EMPTY_CLUSTER_KEY:
        return False
    return bool(str(c.get("unified_diff") or "").strip())


def select_majority_vote(candidates: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Diff-cluster majority vote (Maj@N) ignoring empty diffs unless all candidates are empty."""
    if not candidates:
        return None
    nonempty = [c for c in candidates if _is_nonempty_candidate(c)]
    pool = nonempty if nonempty else list(candidates)

    counts: Counter[str] = Counter()
    first_rep: Dict[str, Dict[str, Any]] = {}
    for c in pool:
        cid = str(c.get("canonical_cluster_id") or c.get("diff_sha256") or EMPTY_CLUSTER_KEY)
        counts[cid] += 1
        if cid not in first_rep:
            first_rep[cid] = c

    # Deterministic tie-break: highest frequency, then earliest appearance in pool
    best_cid = max(counts.keys(), key=lambda cid: (counts[cid], -pool.index(first_rep[cid])))
    return first_rep[best_cid]


def select_best_of_n(
    candidates: Sequence[Dict[str, Any]],
    scores: Dict[Tuple[str, int], float],
) -> Optional[Dict[str, Any]]:
    """Pick candidate with highest verifier score (tie-break by earliest sample_idx)."""
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda c: (
            float(scores.get((str(c["task_id"]), int(c["sample_idx"])), -1e9)),
            -int(c["sample_idx"]),
        ),
    )


def select_hybrid_weighted_voting(
    candidates: Sequence[Dict[str, Any]],
    probs: Dict[Tuple[str, int], float],
) -> Optional[Dict[str, Any]]:
    """Hybrid Verifier-Weighted Voting: S(C_k) = sum_{y in C_k} p_phi(x, y), ignoring empty diffs if any valid exists."""
    if not candidates:
        return None
    nonempty = [c for c in candidates if _is_nonempty_candidate(c)]
    pool = nonempty if nonempty else list(candidates)

    cluster_mass: Dict[str, float] = defaultdict(float)
    cluster_members: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in pool:
        cid = str(c.get("canonical_cluster_id") or c.get("diff_sha256") or EMPTY_CLUSTER_KEY)
        p = float(probs.get((str(c["task_id"]), int(c["sample_idx"])), 0.0))
        cluster_mass[cid] += p
        cluster_members[cid].append(c)

    best_cid = max(
        cluster_mass.keys(),
        key=lambda cid: (cluster_mass[cid], len(cluster_members[cid]), -int(cluster_members[cid][0]["sample_idx"])),
    )
    # Within winning cluster, return highest-scoring member
    return select_best_of_n(cluster_members[best_cid], probs)


def expected_random_accuracy(candidates: Sequence[Dict[str, Any]]) -> float:
    """Exact expected hidden_pass accuracy when choosing uniformly at random."""
    if not candidates:
        return 0.0
    return sum(1.0 for c in candidates if c.get("hidden_pass")) / float(len(candidates))


def expected_weak_filter_random_accuracy(candidates: Sequence[Dict[str, Any]]) -> float:
    """Filter to public_pass=True; if non-empty pick uniformly among them, else fallback to Random@N."""
    if not candidates:
        return 0.0
    pub_ok = [c for c in candidates if c.get("public_pass")]
    if pub_ok:
        return expected_random_accuracy(pub_ok)
    return expected_random_accuracy(candidates)


def select_weak_filter_maj(candidates: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Filter to public_pass=True, then run diff-cluster majority vote (fallback to Maj@N)."""
    if not candidates:
        return None
    pub_ok = [c for c in candidates if c.get("public_pass")]
    return select_majority_vote(pub_ok if pub_ok else candidates)


def select_weak_filter_best_of_n(
    candidates: Sequence[Dict[str, Any]],
    scores: Dict[Tuple[str, int], float],
) -> Optional[Dict[str, Any]]:
    """Filter to public_pass=True, then pick argmax verifier score (fallback to Best-of-N)."""
    if not candidates:
        return None
    pub_ok = [c for c in candidates if c.get("public_pass")]
    return select_best_of_n(pub_ok if pub_ok else candidates, scores)


def compute_gap_recovery(method_rate: float, pass1_rate: float, oracle_rate: float) -> Optional[float]:
    """Compute GapRecovery@N = (FixRate_method - Pass@1) / (Oracle@N - Pass@1)."""
    denom = oracle_rate - pass1_rate
    if denom <= 1e-12:
        return None
    return round((method_rate - pass1_rate) / denom, 4)


def bootstrap_mean_ci(
    per_task_values: Sequence[float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and percentile 95% Task-Cluster Bootstrap CI over per-task scores."""
    vals = [float(v) for v in per_task_values]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    mean_v = sum(vals) / n
    if n == 1:
        return {"mean": round(mean_v, 4), "ci_low": round(mean_v, 4), "ci_high": round(mean_v, 4)}

    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_bootstrap):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_idx = max(0, min(n_bootstrap - 1, int(math.floor((alpha / 2.0) * n_bootstrap))))
    hi_idx = max(0, min(n_bootstrap - 1, int(math.floor((1.0 - alpha / 2.0) * n_bootstrap))))
    return {
        "mean": round(mean_v, 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
    }


def evaluate_dual_gate(
    candidates: Sequence[Dict[str, Any]],
    probs: Dict[Tuple[str, int], float],
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
) -> Dict[str, Any]:
    """Evaluate Weak-Test + Verifier Dual Gate false-positive interception on public_pass=True candidates."""
    pub_cands = [c for c in candidates if c.get("public_pass")]
    total_pub = len(pub_cands)
    total_fp = sum(1 for c in pub_cands if not c.get("hidden_pass"))
    total_tp = total_pub - total_fp

    sweep: List[Dict[str, Any]] = []
    for tau in thresholds:
        rejected_fp = 0
        rejected_tp = 0
        accepted_tp = 0
        accepted_fp = 0
        for c in pub_cands:
            p = float(probs.get((str(c["task_id"]), int(c["sample_idx"])), 0.0))
            is_tp = bool(c.get("hidden_pass"))
            if p < tau:
                if is_tp:
                    rejected_tp += 1
                else:
                    rejected_fp += 1
            else:
                if is_tp:
                    accepted_tp += 1
                else:
                    accepted_fp += 1
        sweep.append(
            {
                "tau": round(float(tau), 3),
                "fp_interception_rate": round(rejected_fp / max(1, total_fp), 4),
                "tp_retention_rate": round(accepted_tp / max(1, total_tp), 4),
                "accepted_precision": round(accepted_tp / max(1, accepted_tp + accepted_fp), 4),
                "rejected_fp": rejected_fp,
                "total_fp": total_fp,
                "accepted_tp": accepted_tp,
                "total_tp": total_tp,
            }
        )
    return {
        "total_public_pass": total_pub,
        "total_true_positives": total_tp,
        "total_false_positives": total_fp,
        "raw_weak_test_fp_rate": round(total_fp / max(1, total_pub), 4),
        "threshold_sweep": sweep,
    }


def evaluate_tts_pool(
    pool_rows: Sequence[Dict[str, Any]],
    n_values: Sequence[int] = (1, 2, 4, 8, 16),
    scores_map: Optional[Dict[Tuple[str, int], float]] = None,
    probs_map: Optional[Dict[Tuple[str, int], float]] = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate all baseline (and optional verifier-scored) TTS strategies across nested N."""
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in pool_rows:
        by_task[str(row["task_id"])].append(row)

    task_ids = sorted(by_task.keys())
    for tid in task_ids:
        by_task[tid].sort(key=lambda r: int(r["sample_idx"]))

    # Greedy Pass@1 vector (sample_idx == 0)
    pass1_vec = [1.0 if (by_task[tid] and by_task[tid][0].get("hidden_pass")) else 0.0 for tid in task_ids]
    pass1_ci = bootstrap_mean_ci(pass1_vec, n_bootstrap=n_bootstrap, seed=seed)

    # Weak-test pool diagnostics across all candidates
    all_cands = [r for tid in task_ids for r in by_task[tid]]
    pub_pass_total = sum(1 for c in all_cands if c.get("public_pass"))
    fp_total = sum(1 for c in all_cands if c.get("public_pass") and not c.get("hidden_pass"))
    tier_counts = dict(sorted(Counter(str(c.get("tier", "unknown")) for c in all_cands).items()))

    has_verifier = scores_map is not None
    eff_probs: Optional[Dict[Tuple[str, int], float]] = None
    if has_verifier:
        if probs_map is not None:
            eff_probs = probs_map
        else:
            eff_probs = {k: sigmoid(v) for k, v in scores_map.items()}

    results_by_n: Dict[str, Any] = {}
    for n in n_values:
        # Per-task binary/expected scores for nested prefix [:n]
        vecs: Dict[str, List[float]] = {
            "pass1_greedy": list(pass1_vec),
            "random_at_n": [],
            "maj_at_n": [],
            "weak_filter_random": [],
            "weak_filter_maj": [],
            "oracle_pass_n": [],
        }
        if has_verifier:
            vecs["verifier_bon"] = []
            vecs["hybrid_weighted_voting"] = []
            vecs["weak_filter_verifier_bon"] = []
            vecs["weak_filter_hybrid_voting"] = []

        for tid in task_ids:
            prefix = by_task[tid][:n]
            vecs["random_at_n"].append(expected_random_accuracy(prefix))
            m_pick = select_majority_vote(prefix)
            vecs["maj_at_n"].append(1.0 if (m_pick and m_pick.get("hidden_pass")) else 0.0)
            vecs["weak_filter_random"].append(expected_weak_filter_random_accuracy(prefix))
            wm_pick = select_weak_filter_maj(prefix)
            vecs["weak_filter_maj"].append(1.0 if (wm_pick and wm_pick.get("hidden_pass")) else 0.0)
            vecs["oracle_pass_n"].append(1.0 if any(c.get("hidden_pass") for c in prefix) else 0.0)

            if has_verifier and scores_map is not None and eff_probs is not None:
                b_pick = select_best_of_n(prefix, scores_map)
                vecs["verifier_bon"].append(1.0 if (b_pick and b_pick.get("hidden_pass")) else 0.0)
                h_pick = select_hybrid_weighted_voting(prefix, eff_probs)
                vecs["hybrid_weighted_voting"].append(1.0 if (h_pick and h_pick.get("hidden_pass")) else 0.0)
                wb_pick = select_weak_filter_best_of_n(prefix, scores_map)
                vecs["weak_filter_verifier_bon"].append(1.0 if (wb_pick and wb_pick.get("hidden_pass")) else 0.0)
                pub_ok = [c for c in prefix if c.get("public_pass")]
                wh_pick = select_hybrid_weighted_voting(pub_ok if pub_ok else prefix, eff_probs)
                vecs["weak_filter_hybrid_voting"].append(1.0 if (wh_pick and wh_pick.get("hidden_pass")) else 0.0)

        oracle_ci = bootstrap_mean_ci(vecs["oracle_pass_n"], n_bootstrap=n_bootstrap, seed=seed)
        n_entry: Dict[str, Any] = {}
        for name, vec in vecs.items():
            ci = bootstrap_mean_ci(vec, n_bootstrap=n_bootstrap, seed=seed)
            ci["gap_recovery"] = compute_gap_recovery(ci["mean"], pass1_ci["mean"], oracle_ci["mean"])
            n_entry[name] = ci
        results_by_n[str(n)] = n_entry

    report: Dict[str, Any] = {
        "num_tasks": len(task_ids),
        "total_candidates": len(all_cands),
        "repos": dict(sorted(Counter(by_task[tid][0]["repo_name"] for tid in task_ids).items())),
        "pass1_greedy": pass1_ci,
        "weak_oracle_diagnostics": {
            "public_pass_candidates": pub_pass_total,
            "weak_test_false_positives": fp_total,
            "weak_test_fp_rate": round(fp_total / max(1, pub_pass_total), 4),
            "tier_counts": tier_counts,
        },
        "scaling_by_n": results_by_n,
    }
    if has_verifier and eff_probs is not None:
        report["dual_gate"] = evaluate_dual_gate(all_cands, eff_probs)
    return report


def load_scores_jsonl(path: str | Path) -> Tuple[Dict[Tuple[str, int], float], Dict[Tuple[str, int], float]]:
    """Load verifier scores JSONL with keys (task_id, sample_idx, score[, prob])."""
    scores: Dict[Tuple[str, int], float] = {}
    probs: Dict[Tuple[str, int], float] = {}
    for row in load_jsonl(path):
        key = (str(row["task_id"]), int(row["sample_idx"]))
        sc = float(row["score"])
        scores[key] = sc
        probs[key] = float(row["prob"]) if "prob" in row and row["prob"] is not None else sigmoid(sc)
    return scores, probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Test-Time Scaling baselines and Verifier Best-of-N curves.")
    parser.add_argument("--pool", action="append", required=True, help="Frozen eval pool JSONL (may pass multiple).")
    parser.add_argument("--scores", default="", help="Optional Verifier scores JSONL.")
    parser.add_argument("--n-values", default="1,2,4,8,16")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Output JSON report path.")
    args = parser.parse_args()

    all_rows: List[Dict[str, Any]] = []
    for p in args.pool:
        all_rows.extend(load_jsonl(p))

    n_vals = [int(x.strip()) for x in args.n_values.split(",") if x.strip()]
    scores_map, probs_map = load_scores_jsonl(args.scores) if args.scores else (None, None)

    by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_rows:
        by_repo[str(r["repo_name"])].append(r)

    full_report: Dict[str, Any] = {
        "combined": evaluate_tts_pool(
            all_rows, n_values=n_vals, scores_map=scores_map, probs_map=probs_map,
            n_bootstrap=args.bootstrap, seed=args.seed,
        ),
        "by_repo": {},
    }
    for repo in sorted(by_repo.keys()):
        full_report["by_repo"][repo] = evaluate_tts_pool(
            by_repo[repo], n_values=n_vals, scores_map=scores_map, probs_map=probs_map,
            n_bootstrap=args.bootstrap, seed=args.seed,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact console table
    print("\n=== Test-Time Scaling Summary (Combined) ===")
    comb = full_report["combined"]
    diag = comb["weak_oracle_diagnostics"]
    print(
        f"Tasks={comb['num_tasks']} | Candidates={comb['total_candidates']} | "
        f"Weak-Test FP Rate={diag['weak_test_fp_rate']*100:.2f}% "
        f"({diag['weak_test_false_positives']}/{diag['public_pass_candidates']})"
    )
    for n_str, methods in comb["scaling_by_n"].items():
        parts = [f"N={int(n_str):2d}"]
        for mname in ("pass1_greedy", "random_at_n", "maj_at_n", "weak_filter_random", "verifier_bon", "hybrid_weighted_voting", "oracle_pass_n"):
            if mname in methods:
                parts.append(f"{mname}={methods[mname]['mean']*100:.1f}%")
        print("  " + " | ".join(parts))


if __name__ == "__main__":
    main()
