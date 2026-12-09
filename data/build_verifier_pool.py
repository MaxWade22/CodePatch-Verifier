"""Aggregate, deduplicate, annotate, and balance the 14-repo Verifier training pool.

Hard Zero-Leakage guarantees:
  1. Strictly rejects any candidate from held-out repos (cachetools, colorama) or any
     task_id absent from mini_repo_v3/train_tasks.jsonl.
  2. Deduplicates strictly by (task_id, sha256(normalized_unified_diff)).
  3. Carves out a repo-level internal calibration fold (train_cal) purely inside the
     14 training repos for Temperature Scaling & model selection — never touching val/test.
  4. Caps Tier-1 Easy Negatives to <= 20% of total negatives in train_core to prevent
     Reward Hacking (length / syntax shortcuts), while retaining 100% of Positives,
     Tier-3 Hard Negatives, and Tier-2 Medium Negatives.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from data.simulate_weak_oracle import (
    annotate_candidates_pool,
    file_sha256,
    load_jsonl,
)
from verifier.constants import (
    DEFAULT_CALIBRATION_REPOS,
    HELD_OUT_REPOS,
    TIER_1_EASY_NEG,
    TIER_2_MEDIUM_NEG,
    TIER_3_HARD_NEG,
    TIER_POSITIVE,
)
from verifier.diff_utils import diff_sha256, normalize_unified_diff
from verifier.prompt_builder import assert_split_no_repo_leakage
from verifier.weak_oracle import WeakOracleSpec


def normalize_raw_rollout_row(row: Dict[str, Any], source_tag: str) -> Dict[str, Any] | None:
    """Extract a uniform candidate patch record from either RL-CodeFix traces or Weak-Oracle traces."""
    if row.get("error"):
        return None
    tid = str(row.get("task_id", "")).strip()
    repo = str(row.get("repo_name", "")).strip()
    if not tid or not repo:
        return None

    # Weak-Oracle runner format already has top-level unified_diff / hidden_pass / public_pass.
    if row.get("rollout_mode") == "weak_oracle" and "unified_diff" in row:
        diff = normalize_unified_diff(str(row.get("unified_diff") or ""))
        out = dict(row)
        out["unified_diff"] = diff
        out["diff_sha256"] = diff_sha256(diff)
        out["source"] = str(row.get("source") or source_tag)
        out["hidden_pass"] = bool(row.get("hidden_pass", False)) and not bool(row.get("hack_attempt", False))
        return out

    # Upstream RL-CodeFix trace format stores patch details under `verification`.
    ver = row.get("verification")
    if not isinstance(ver, dict):
        return None
    diff = normalize_unified_diff(str(ver.get("unified_diff") or ""))
    hack = bool(row.get("hack_attempt", False)) or bool(ver.get("hack_attempt", False))
    hid_pass = bool(row.get("all_passed", False)) and not hack
    return {
        "task_id": tid,
        "repo_name": repo,
        "split": "train",
        "sample_idx": int(row.get("sample_idx", 0)),
        "temperature": float(row.get("temperature", 0.7)),
        "policy_model": str(row.get("policy_model") or row.get("teacher_model") or source_tag),
        "source": source_tag,
        "rollout_mode": "upstream_reuse",
        "turns": int(row.get("turns", 0)),
        "invalid_tool_calls": int(row.get("invalid_tool_calls", 0)),
        "finished_explicitly": bool(row.get("finished_explicitly", False)),
        "hack_attempt": hack,
        "hidden_pass": hid_pass,
        "modified_files": list(ver.get("modified_files") or []),
        "all_modified_ast_valid": bool(ver.get("all_modified_ast_valid", False)),
        "has_valid_source_edit": bool(ver.get("has_valid_source_edit", False)),
        "patch_added_lines": int(ver.get("patch_added_lines", 0)),
        "patch_removed_lines": int(ver.get("patch_removed_lines", 0)),
        "unified_diff": diff,
        "diff_sha256": diff_sha256(diff),
    }


def deduplicate_candidates(
    raw_candidates: Sequence[Dict[str, Any]],
    valid_task_ids: Set[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Filter strictly to valid train tasks and deduplicate by (task_id, diff_sha256)."""
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    dropped_held_out = 0
    dropped_unknown_task = 0
    label_conflicts = 0
    duplicate_hits = 0

    for cand in raw_candidates:
        repo = str(cand.get("repo_name", ""))
        tid = str(cand.get("task_id", ""))
        if repo in HELD_OUT_REPOS:
            dropped_held_out += 1
            continue
        if tid not in valid_task_ids:
            dropped_unknown_task += 1
            continue

        key = (tid, str(cand["diff_sha256"]))
        if key not in dedup:
            rec = dict(cand)
            rec["seen_count"] = 1
            rec["sources"] = [str(cand.get("source", "unknown"))]
            dedup[key] = rec
        else:
            duplicate_hits += 1
            prev = dedup[key]
            prev["seen_count"] = int(prev.get("seen_count", 1)) + 1
            src = str(cand.get("source", "unknown"))
            if src not in prev["sources"]:
                prev["sources"].append(src)
            if bool(prev.get("hidden_pass")) != bool(cand.get("hidden_pass")):
                label_conflicts += 1
                # Conservative: if same diff failed in a clean run, require re-verification or fail
                prev["hidden_pass"] = False
                prev["label_conflict"] = True
            # Upgrade metadata if the newer duplicate already has weak_oracle annotations
            if prev.get("rollout_mode") != "weak_oracle" and cand.get("rollout_mode") == "weak_oracle":
                seen_c = prev["seen_count"]
                srcs = prev["sources"]
                conflict = prev.get("label_conflict", False)
                updated = dict(cand)
                updated["seen_count"] = seen_c
                updated["sources"] = srcs
                if conflict:
                    updated["hidden_pass"] = False
                    updated["label_conflict"] = True
                dedup[key] = updated

    result = list(dedup.values())
    assert_split_no_repo_leakage(result, split_name="dedup_train_pool")
    stats = {
        "raw_candidates_in": len(raw_candidates),
        "unique_candidates_out": len(result),
        "duplicate_hits": duplicate_hits,
        "dropped_held_out_repos": dropped_held_out,
        "dropped_unknown_tasks": dropped_unknown_task,
        "label_conflicts": label_conflicts,
    }
    return result, stats


def assign_internal_splits_and_balance(
    annotated_rows: Sequence[Dict[str, Any]],
    calibration_repos: Sequence[str] = tuple(sorted(DEFAULT_CALIBRATION_REPOS)),
    max_easy_neg_fraction: float = 0.20,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Assign train_core / train_cal repo-level splits and cap Tier-1 Easy Negatives <= 20% of train_core negatives."""
    assert_split_no_repo_leakage(annotated_rows, split_name="train_and_cal_all")
    cal_set = set(calibration_repos)
    if cal_set & HELD_OUT_REPOS:
        raise ValueError(f"Calibration repos overlap held-out eval repos: {cal_set & HELD_OUT_REPOS}")

    all_with_split: List[Dict[str, Any]] = []
    core_rows: List[Dict[str, Any]] = []
    cal_rows: List[Dict[str, Any]] = []

    for r in annotated_rows:
        item = dict(r)
        is_cal = str(item["repo_name"]) in cal_set
        item["verifier_split"] = "train_cal" if is_cal else "train_core"
        all_with_split.append(item)
        if is_cal:
            cal_rows.append(item)
        else:
            core_rows.append(item)

    # Cap Tier-1 Easy Negatives strictly inside train_core (keep train_cal natural for honest calibration!)
    pos = [r for r in core_rows if r["tier"] == TIER_POSITIVE]
    hard = [r for r in core_rows if r["tier"] == TIER_3_HARD_NEG]
    med = [r for r in core_rows if r["tier"] == TIER_2_MEDIUM_NEG]
    easy = [r for r in core_rows if r["tier"] == TIER_1_EASY_NEG]

    non_easy_negs = len(hard) + len(med)
    # easy / (non_easy_negs + easy) <= max_easy_neg_fraction  ==>  easy <= non_easy_negs * p / (1 - p)
    if non_easy_negs > 0 and 0.0 <= max_easy_neg_fraction < 1.0:
        max_easy = int((non_easy_negs * max_easy_neg_fraction) / (1.0 - max_easy_neg_fraction))
    else:
        max_easy = len(easy)

    rng = random.Random(seed)
    easy_shuffled = list(easy)
    rng.shuffle(easy_shuffled)
    kept_easy = easy_shuffled[:max_easy]

    balanced_core = pos + hard + med + kept_easy
    rng.shuffle(balanced_core)
    balanced_all = balanced_core + cal_rows

    assert_split_no_repo_leakage(balanced_all, split_name="train_balanced_final")

    def _summarize(subset: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        tc = Counter(r["tier"] for r in subset)
        total_neg = tc[TIER_1_EASY_NEG] + tc[TIER_2_MEDIUM_NEG] + tc[TIER_3_HARD_NEG]
        pub_pass = sum(1 for r in subset if r.get("public_pass"))
        fp = tc[TIER_3_HARD_NEG]
        return {
            "total": len(subset),
            "unique_tasks": len({r["task_id"] for r in subset}),
            "repos": dict(sorted(Counter(r["repo_name"] for r in subset).items())),
            "tier_counts": dict(sorted(tc.items())),
            "easy_neg_share_of_negatives": round(tc[TIER_1_EASY_NEG] / max(1, total_neg), 4),
            "weak_test_fp_rate": round(fp / max(1, pub_pass), 4),
        }

    stats = {
        "calibration_repos": sorted(cal_set),
        "max_easy_neg_fraction": max_easy_neg_fraction,
        "dropped_easy_negs_in_train_core": len(easy) - len(kept_easy),
        "all_train_core": _summarize(core_rows),
        "balanced_train_core": _summarize(balanced_core),
        "train_cal": _summarize(cal_rows),
    }
    return all_with_split, balanced_all, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated, annotated, balanced 14-repo Verifier training pool.")
    parser.add_argument("--tasks", required=True, help="Train tasks JSONL (mini_repo_v3/train_tasks.jsonl).")
    parser.add_argument("--specs", required=True, help="Frozen train WeakOracleSpec JSONL.")
    parser.add_argument("--repos-root", required=True)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Input source formatted as TAG=PATH_OR_GLOB (may be repeated).",
    )
    parser.add_argument("--calibration-repos", default="inflection,itsdangerous")
    parser.add_argument("--max-easy-neg-frac", type=float, default=0.20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks)
    assert_split_no_repo_leakage(tasks, split_name="train_tasks_input")
    tasks_by_id = {str(t["task_id"]): t for t in tasks}
    specs_by_id = {str(s["task_id"]): WeakOracleSpec.from_dict(s) for s in load_jsonl(args.specs)}

    raw_candidates: List[Dict[str, Any]] = []
    source_counts: Dict[str, int] = {}
    for spec_str in args.source:
        if "=" not in spec_str:
            raise ValueError(f"--source must be TAG=PATH_OR_GLOB, got: {spec_str}")
        tag, pattern = spec_str.split("=", 1)
        matched = sorted(glob.glob(pattern))
        if not matched:
            print(f"[WARN] Source {tag} matched 0 files for pattern: {pattern}", flush=True)
            source_counts[tag] = 0
            continue
        cnt = 0
        for fp in matched:
            rows = load_jsonl(fp, skip_invalid=True)
            for r in rows:
                norm = normalize_raw_rollout_row(r, source_tag=tag)
                if norm is not None:
                    raw_candidates.append(norm)
                    cnt += 1
        source_counts[tag] = cnt
        print(f"[source] {tag}: {len(matched)} file(s), {cnt} valid rollouts", flush=True)

    dedup_rows, dedup_stats = deduplicate_candidates(raw_candidates, set(tasks_by_id.keys()))
    print("[dedup]", json.dumps(dedup_stats, ensure_ascii=False), flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_tmp = out_dir / "train_pool_annotated_raw.jsonl"
    annotated_rows, ann_stats = annotate_candidates_pool(
        candidates=dedup_rows,
        tasks_by_id=tasks_by_id,
        specs_by_id=specs_by_id,
        repos_root=Path(args.repos_root).resolve(),
        output_path=annotated_tmp,
        workers=max(1, args.workers),
        reverify_hidden=False,
    )

    cal_repos = [r.strip() for r in args.calibration_repos.split(",") if r.strip()]
    all_rows, balanced_rows, split_stats = assign_internal_splits_and_balance(
        annotated_rows=annotated_rows,
        calibration_repos=cal_repos,
        max_easy_neg_fraction=args.max_easy_neg_frac,
        seed=args.seed,
    )

    all_path = out_dir / "train_pool_all.jsonl"
    bal_path = out_dir / "train_pool_balanced.jsonl"
    core_path = out_dir / "train_core_balanced.jsonl"
    cal_path = out_dir / "train_cal.jsonl"

    for path, data in [
        (all_path, all_rows),
        (bal_path, balanced_rows),
        (core_path, [r for r in balanced_rows if r["verifier_split"] == "train_core"]),
        (cal_path, [r for r in balanced_rows if r["verifier_split"] == "train_cal"]),
    ]:
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "sources": source_counts,
        "dedup": dedup_stats,
        "annotation": ann_stats,
        "splits_and_balancing": split_stats,
        "files": {
            "train_pool_all": {"path": str(all_path), "sha256": file_sha256(all_path)},
            "train_pool_balanced": {"path": str(bal_path), "sha256": file_sha256(bal_path)},
            "train_core_balanced": {"path": str(core_path), "sha256": file_sha256(core_path)},
            "train_cal": {"path": str(cal_path), "sha256": file_sha256(cal_path)},
        },
    }
    (out_dir / "train_pool_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Verifier Training Pool Built Successfully ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
