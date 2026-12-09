"""Exp 3B: Policy Candidate Budget (N) vs Verifier Critique Samples (K) Compute-Allocation Pareto Analysis.

Extracts nested Verifier K in {1, 2, 4} self-consistency scores from ``scores_grm_exec_k4.jsonl``
(using ``per_sample_probs[:K]``), evaluates every (N, K) pair on the frozen N=16 cross-repo pool,
computes approximate relative compute budget in units of 7B forward/generation cost, and plots
the Compute Allocation Pareto Frontier!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from eval.eval_tts_scaling import evaluate_tts_pool, load_jsonl


def _prob_to_logit(p: float) -> float:
    pc = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(pc / (1.0 - pc))


def build_nested_k_scores(
    k4_rows: List[Dict[str, Any]],
    k: int,
) -> Tuple[Dict[Tuple[str, int], float], Dict[Tuple[str, int], float]]:
    scores: Dict[Tuple[str, int], float] = {}
    probs: Dict[Tuple[str, int], float] = {}
    for r in k4_rows:
        key = (str(r["task_id"]), int(r["sample_idx"]))
        ps = list(r.get("per_sample_probs") or [r.get("prob", 0.5)])
        sub = ps[: max(1, min(k, len(ps)))]
        mean_p = sum(float(x) for x in sub) / float(len(sub))
        probs[key] = mean_p
        scores[key] = _prob_to_logit(mean_p)
    return scores, probs


def plot_pareto_figure(matrix: Dict[str, Any], output_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comb = matrix["combined"]
    n_vals = [1, 2, 4, 8, 16]
    k_vals = [1, 2, 4]
    colors = {1: "#1f77b4", 2: "#ff7f0e", 4: "#d62728"}
    markers = {1: "o", 2: "s", 4: "^"}
    offsets = {1: (-4, 7), 2: (4, -12), 4: (6, 2)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=200, sharey=True)
    for ax, metric, title in [
        (ax1, "bon", "Pure Critique-RM Best-of-N"),
        (ax2, "hybrid_vote", "Hybrid Critique-Weighted Voting"),
    ]:
        for k in k_vals:
            pts = [comb[f"K={k}"][f"N={n}"] for n in n_vals]
            xs = [p["rel_compute_cost"] for p in pts]
            ys = [p[metric] * 100.0 for p in pts]
            ax.plot(xs, ys, marker=markers[k], color=colors[k], linewidth=2.2, markersize=6.5, label=f"Verifier K={k}")
            for p in pts:
                if p["N"] in (4, 8, 16):
                    dx, dy = offsets[k]
                    if p["N"] == 16:
                        dx, dy = (-12, 7 if k != 2 else -14)
                    ax.annotate(
                        f"N={p['N']}",
                        (p["rel_compute_cost"], p[metric] * 100.0),
                        textcoords="offset points",
                        xytext=(dx, dy),
                        fontsize=8,
                        color=colors[k],
                        fontweight="bold",
                    )
        ora16 = comb["K=1"]["N=16"]["oracle"] * 100.0
        ax.axhline(ora16, color="#222222", linestyle="--", linewidth=1.2, alpha=0.7, label=f"Oracle Pass@16 ({ora16:.1f}%)")
        ax.set_xlabel("Relative Test-Time Compute Budget (Policy Rollout Equiv.)", fontsize=10)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.8)

    ax1.set_ylabel("Combined Cross-Repo Fix Rate (%)", fontsize=10.5)
    ax1.set_ylim(28, 79)
    fig.suptitle("Compute Allocation Pareto: Policy Samples (N) vs Verifier Critique Samples (K)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png)
    plt.close(fig)
    print(f"[SAVED] {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Policy N vs Verifier K compute allocation Pareto frontier.")
    parser.add_argument("--pool", action="append", default=[])
    parser.add_argument("--grm-k4-scores", default="")
    parser.add_argument("--grm-k1-scores", default="", help="Optional greedy K=1 scores JSONL (preferred for K=1).")
    parser.add_argument("--from-json", default="", help="Optional precomputed pareto_n_vs_k.json to re-plot only.")
    parser.add_argument("--output-json", default="")
    parser.add_argument("--output-png", default="")
    args = parser.parse_args()

    if args.from_json:
        matrix = json.loads(Path(args.from_json).read_text(encoding="utf-8"))
        if args.output_png:
            plot_pareto_figure(matrix, Path(args.output_png))
        return

    pool_rows: List[Dict[str, Any]] = []
    for p in args.pool:
        pool_rows.extend(load_jsonl(p))

    k4_rows = load_jsonl(args.grm_k4_scores)
    k1_rows = load_jsonl(args.grm_k1_scores) if args.grm_k1_scores and Path(args.grm_k1_scores).exists() else k4_rows

    # Typical token cost per 7B multi-turn policy episode (~5,500 generated+prefill equiv tokens;
    # ~1,800 generated output tokens) vs 1 critique (~250 generated output tokens, prefix-cached!).
    # Relative decode cost ratio: 1 critique ~ 0.15x of 1 multi-turn policy episode.
    CRITIQUE_REL_COST = 0.15

    n_vals = [1, 2, 4, 8, 16]
    k_vals = [1, 2, 4]
    matrix: Dict[str, Any] = {"combined": {}, "cachetools": {}, "colorama": {}}
    pareto_points: List[Dict[str, Any]] = []

    for k in k_vals:
        src = k1_rows if (k == 1 and args.grm_k1_scores and Path(args.grm_k1_scores).exists()) else k4_rows
        s_map, p_map = build_nested_k_scores(src, k)

        for scope_name, sub_pool in [
            ("combined", pool_rows),
            ("cachetools", [r for r in pool_rows if r["repo_name"] == "cachetools"]),
            ("colorama", [r for r in pool_rows if r["repo_name"] == "colorama"]),
        ]:
            rep = evaluate_tts_pool(sub_pool, n_values=n_vals, scores_map=s_map, probs_map=p_map, n_bootstrap=1000)
            matrix[scope_name][f"K={k}"] = {}
            for n in n_vals:
                m = rep["scaling_by_n"][str(n)]
                cost = round(n * (1.0 + k * CRITIQUE_REL_COST), 2)
                entry = {
                    "N": n,
                    "K": k,
                    "rel_compute_cost": cost,
                    "bon": m["verifier_bon"]["mean"],
                    "hybrid_vote": m["hybrid_weighted_voting"]["mean"],
                    "weak_bon": m["weak_filter_verifier_bon"]["mean"],
                    "oracle": m["oracle_pass_n"]["mean"],
                }
                matrix[scope_name][f"K={k}"][f"N={n}"] = entry
                if scope_name == "combined":
                    pareto_points.append(entry)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(matrix, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Policy N vs Verifier K Matrix (Combined 80 tasks) ===")
    for k in k_vals:
        line = [f"K={k}"]
        for n in n_vals:
            e = matrix["combined"][f"K={k}"][f"N={n}"]
            line.append(f"N={n:2d}: BoN={e['bon']*100:5.1f}% / Hyb={e['hybrid_vote']*100:5.1f}% (cost={e['rel_compute_cost']:4.1f})")
        print("  " + " | ".join(line))

    if args.output_png:
        plot_pareto_figure(matrix, Path(args.output_png))


if __name__ == "__main__":
    main()
