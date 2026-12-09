"""Generate publication-quality ablation figures for CodePatch-Verifier:
  1. Test-Time Scaling curves (N = 1, 2, 4, 8, 16) with 95% Bootstrap CI bands
  2. Reliability Diagram (pre- vs post-Temperature Scaling calibration curves)
  3. Compute Allocation Pareto frontier (Policy N vs Verifier Critique K)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def plot_tts_scaling_curves(
    reports: Dict[str, Dict[str, Any]],
    output_path: Path,
    title: str = "Test-Time Scaling (N=1..16)",
    metric_overrides: Dict[str, str] | None = None,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=200)
    styles = [
        ("oracle_pass_n", "Oracle Pass@N (Upper Bound)", "#111111", "--", "o"),
        ("weak_filter_random", "Weak-Public-Test Filter + Random", "#ff7f0e", "-.", "D"),
        ("maj_at_n", "Diff-Cluster Maj@N", "#2ca02c", ":", "v"),
        ("random_at_n", "Random@N", "#7f7f7f", ":", "x"),
    ]

    first_rep = next(iter(reports.values()))
    n_vals = sorted(int(k) for k in first_rep["scaling_by_n"].keys())

    # Plot Pass@1 horizontal dashed reference
    p1 = first_rep["pass1_greedy"]["mean"] * 100.0
    ax.axhline(p1, color="#9467bd", linestyle="--", linewidth=1.3, alpha=0.85, label=f"Pass@1 Greedy ({p1:.1f}%)")

    # Plot shared baselines once
    for key, label, color, ls, marker in styles:
        ys = [first_rep["scaling_by_n"][str(n)][key]["mean"] * 100.0 for n in n_vals]
        lo = [first_rep["scaling_by_n"][str(n)][key]["ci_low"] * 100.0 for n in n_vals]
        hi = [first_rep["scaling_by_n"][str(n)][key]["ci_high"] * 100.0 for n in n_vals]
        ax.plot(n_vals, ys, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.0)
        if key in ("oracle_pass_n", "maj_at_n"):
            ax.fill_between(n_vals, lo, hi, color=color, alpha=0.07)

    # Plot each verifier model curve
    palette = ["#d62728", "#1f77b4", "#17becf", "#e377c2", "#8c564b", "#bcbd22"]
    markers = ["s", "^", "P", "o", "D", "*"]
    overrides = metric_overrides or {}
    for idx, (m_label, rep) in enumerate(reports.items()):
        color = palette[idx % len(palette)]
        mk = markers[idx % len(markers)]
        chosen_metric = overrides.get(m_label)
        if chosen_metric:
            if chosen_metric in rep["scaling_by_n"][str(n_vals[0])]:
                ys = [rep["scaling_by_n"][str(n)][chosen_metric]["mean"] * 100.0 for n in n_vals]
                ax.plot(n_vals, ys, label=m_label, color=color, linestyle="-", marker=mk, linewidth=2.3)
        else:
            if "verifier_bon" in rep["scaling_by_n"][str(n_vals[0])]:
                ys = [rep["scaling_by_n"][str(n)]["verifier_bon"]["mean"] * 100.0 for n in n_vals]
                ax.plot(n_vals, ys, label=f"{m_label} (BoN)", color=color, linestyle="-", marker="^", linewidth=2.0)
            if "hybrid_weighted_voting" in rep["scaling_by_n"][str(n_vals[0])]:
                ys_h = [rep["scaling_by_n"][str(n)]["hybrid_weighted_voting"]["mean"] * 100.0 for n in n_vals]
                ax.plot(n_vals, ys_h, label=f"{m_label} (Weighted Vote)", color=color, linestyle="-.", marker="s", linewidth=1.8, alpha=0.85)

    ax.set_xscale("log", base=2)
    ax.set_xticks(n_vals)
    ax.set_xticklabels([str(n) for n in n_vals])
    ax.set_xlabel("Candidate Budget N (Number of Policy Rollouts)", fontsize=11)
    ax.set_ylabel("Hidden-Suite Fix Rate (%)", fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.94, ncol=1)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_reliability_diagram(cal_reports: Dict[str, Dict[str, Any]], output_path: Path, min_bin_count: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=200)
    ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1.5, label="Perfect Calibration")

    palette = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf"]
    markers = ["o", "s", "^", "D", "P", "v"]
    for idx, (label, rep) in enumerate(cal_reports.items()):
        cal = rep["calibration"]
        valid = [b for b in cal["bins"] if b["count"] >= min_bin_count]
        if not valid:
            valid = [b for b in cal["bins"] if b["count"] > 0]
        xs = [b["avg_conf"] for b in valid]
        ys = [b["avg_acc"] for b in valid]
        ax.plot(
            xs,
            ys,
            marker=markers[idx % len(markers)],
            markersize=6.5,
            linewidth=2.2,
            color=palette[idx % len(palette)],
            label=f"{label} (ECE={cal['ece']:.3f}, Brier={cal['brier']:.3f})",
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Predicted Pass Probability", fontsize=11)
    ax.set_ylabel("Empirical Hidden-Suite Pass Rate", fontsize=11)
    ax.set_title("Cross-Repo Verifier Reliability Diagram (bins n ≥ 8)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.94)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def _get_fp_at_tp(rep: Dict[str, Any], target: float) -> float:
    for item in rep.get("fp_interception_at_tp_retention", []):
        if abs(float(item.get("target_tp_retention", -1.0)) - target) < 1e-4:
            val = item.get("fp_interception_rate")
            return float(val) * 100.0 if val is not None else 0.0
    return 0.0


def plot_diff_vs_exec_ablation(cal_reports: Dict[str, Dict[str, Any]], output_path: Path) -> None:
    """Two-panel grouped bar chart illustrating Weak-Oracle Anchoring Bias:
    Left: Overall AUROC vs Tier-3 Weak-Test Hard-Negative AUROC
    Right: Weak-Test False Positive Interception Rate (@90% TP and @85% TP)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = list(cal_reports.keys())
    overall_auroc = [float(cal_reports[k].get("auroc_overall") or 0.0) * 100.0 for k in labels]
    tier3_auroc = [float(cal_reports[k].get("auroc_pos_vs_tier3_hard_neg") or 0.0) * 100.0 for k in labels]
    fp90 = [_get_fp_at_tp(cal_reports[k], 0.90) for k in labels]
    fp85 = [_get_fp_at_tp(cal_reports[k], 0.85) for k in labels]

    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=200)

    b1 = ax1.bar(x - w / 2, overall_auroc, w, label="Overall Cross-Repo AUROC", color="#1f77b4", alpha=0.9)
    b2 = ax1.bar(x + w / 2, tier3_auroc, w, label="Tier-3 Weak-Test Hard-Neg AUROC", color="#d62728", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax1.set_ylim(55, 106)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=16, ha="right", fontsize=9)
    ax1.set_ylabel("AUROC (%)", fontsize=10.5)
    ax1.set_title("Overall vs Tier-3 Hard-Neg Discrimination", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    b3 = ax2.bar(x - w / 2, fp90, w, label="FP Interception @90% TP Retention", color="#ff7f0e", alpha=0.9)
    b4 = ax2.bar(x + w / 2, fp85, w, label="FP Interception @85% TP Retention", color="#2ca02c", alpha=0.9)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax2.set_ylim(0, 108)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=16, ha="right", fontsize=9)
    ax2.set_ylabel("Weak-Test False Positives Caught (%)", fontsize=10.5)
    ax2.set_title("Weak-Test False Positive Interception (70 FP Patches)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Weak-Oracle Anchoring Bias & Paradigm Comparison (cachetools + colorama)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Test-Time Scaling, Reliability, and Ablation plots.")
    parser.add_argument(
        "--tts-report",
        action="append",
        default=[],
        help="LABEL=PATH or LABEL::METRIC=PATH (METRIC e.g. verifier_bon, hybrid_weighted_voting, weak_filter_hybrid_voting).",
    )
    parser.add_argument("--cal-report", action="append", default=[], help="LABEL=PATH to eval_calibration_fp.py JSON.")
    parser.add_argument("--plot-ablation-bar", action="store_true", help="Also plot Diff-only vs Execution-aware Tier-3/FP bar chart.")
    parser.add_argument("--split-key", default="combined", help="'combined' or repo name under by_repo.")
    parser.add_argument("--title", default="", help="Optional custom title for TTS plot.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.tts_report:
        reps: Dict[str, Dict[str, Any]] = {}
        overrides: Dict[str, str] = {}
        for item in args.tts_report:
            lhs, path = item.rsplit("=", 1)
            if "::" in lhs:
                label, metric = lhs.split("::", 1)
                overrides[label] = metric
            else:
                label = lhs
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            reps[label] = raw["combined"] if args.split_key == "combined" else raw["by_repo"][args.split_key]
        title = args.title or f"Cross-Repo Test-Time Scaling ({args.split_key}, N=1..16)"
        plot_tts_scaling_curves(reps, out_dir / f"tts_scaling_{args.split_key}.png", title=title, metric_overrides=overrides)
        print(f"[SAVED] {out_dir / f'tts_scaling_{args.split_key}.png'}")

    if args.cal_report:
        creps: Dict[str, Dict[str, Any]] = {}
        for item in args.cal_report:
            label, path = item.rsplit("=", 1)
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            creps[label] = raw["combined"] if args.split_key == "combined" else raw["by_repo"][args.split_key]
        plot_reliability_diagram(creps, out_dir / f"reliability_{args.split_key}.png")
        print(f"[SAVED] {out_dir / f'reliability_{args.split_key}.png'}")
        if args.plot_ablation_bar:
            plot_diff_vs_exec_ablation(creps, out_dir / f"ablation_diff_vs_exec_{args.split_key}.png")
            print(f"[SAVED] {out_dir / f'ablation_diff_vs_exec_{args.split_key}.png'}")


if __name__ == "__main__":
    main()
