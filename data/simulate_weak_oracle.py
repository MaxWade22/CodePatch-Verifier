"""Weak Public Test Oracle Simulator and Tier-1/2/3 candidate annotator.

Modes:
  1. ``build-specs``: Deterministically splits each task's failing tests into a small
     Weak Public Test subset (1 test or 20%, strictly leaving hidden failing + regression
     tests hidden) and runs ONLY those public tests on the initial buggy repo to generate
     a 100% leak-free ``public_initial_symptom``.
  2. ``annotate-pool``: Replays deduplicated candidate diffs in isolated sandboxes against
     ONLY the frozen Weak Public Tests, computes +/-40-line source hunk context and AST
     canonical cluster IDs, classifies Tier-1/2/3 negatives, and executes wire-level
     Zero-Leakage assertions on both diff-only and execution-aware prompts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from verifier.diff_utils import (
    compute_canonical_cluster_id,
    diff_sha256,
    diff_stats,
    extract_hunk_context,
    normalize_unified_diff,
)
from verifier.prompt_builder import (
    PROMPT_MODE_DIFF_ONLY,
    PROMPT_MODE_EXEC_AWARE,
    build_verifier_prompt,
)
from verifier.sandbox_runner import IsolatedSandbox
from verifier.weak_oracle import (
    WeakOracleSpec,
    classify_candidate_tier,
    discover_failing_tests_from_pytest_output,
    sanitize_public_symptom,
    select_public_tests,
)


def load_jsonl(path: str | Path, skip_invalid: bool = False) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                if not skip_invalid:
                    raise
    return rows


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_single_task_spec(
    task: Dict[str, Any],
    repos_root: Path,
    public_ratio: float = 0.2,
    pytest_timeout_sec: int = 12,
) -> WeakOracleSpec:
    """Build and sandbox-verify a leak-free WeakOracleSpec for a single task."""
    tid = str(task["task_id"])
    repo_name = str(task["repo_name"])
    split = str(task.get("split", ""))
    test_target = str(task.get("test_target", "") or "")
    repo_dir = repos_root / repo_name
    raw_failing = list(task.get("failing_tests") or [])

    with IsolatedSandbox(
        repo_path=repo_dir,
        prefer_tmpfs=True,
        pytest_timeout_sec=pytest_timeout_sec,
        test_target=test_target,
        initial_files_override=task.get("buggy_files") or {},
    ) as sandbox:
        notes = ""
        if not raw_failing:
            # Discover failing pytest node IDs (e.g. tomli unittest.subTest tasks)
            targets = [test_target] if test_target else []
            full_res = sandbox.run_pytest_targets(targets=targets)
            discovered = discover_failing_tests_from_pytest_output(full_res.output)
            if discovered:
                raw_failing = discovered
                notes = f"discovered_{len(discovered)}_failing_tests"
            elif test_target:
                raw_failing = [test_target]
                notes = "fallback_test_target"

        public_tests, hidden_failing = select_public_tests(
            raw_failing, public_ratio=public_ratio, min_public=1
        )

        # Verify public_tests genuinely fail on the initial buggy repo and capture clean public symptom.
        verified_fail = False
        pub_symptom = ""
        if public_tests:
            pub_res = sandbox.run_pytest_targets(targets=public_tests)
            if not pub_res.all_passed and (pub_res.failed > 0 or pub_res.errors > 0 or pub_res.returncode != 0):
                verified_fail = True
                pub_symptom = sanitize_public_symptom(
                    pub_res.output,
                    hidden_failing_tests=hidden_failing,
                    public_tests=public_tests,
                )
            else:
                # If first candidate failed collection or unexpectedly passed (e.g., odd doctest),
                # scan remaining failing_tests for a valid reproducible failing public test.
                all_cands = public_tests + hidden_failing
                for idx, cand in enumerate(all_cands):
                    if idx == 0 and len(public_tests) == 1:
                        continue
                    res_alt = sandbox.run_pytest_targets(targets=[cand])
                    if not res_alt.all_passed and (res_alt.failed > 0 or res_alt.errors > 0 or res_alt.returncode != 0):
                        public_tests = [cand]
                        hidden_failing = [x for x in all_cands if x != cand]
                        verified_fail = True
                        notes = (notes + ";fallback_pub_idx_" + str(idx)).strip(";")
                        pub_symptom = sanitize_public_symptom(
                            res_alt.output,
                            hidden_failing_tests=hidden_failing,
                            public_tests=public_tests,
                        )
                        break
                if not verified_fail:
                    pub_symptom = sanitize_public_symptom(
                        pub_res.output,
                        hidden_failing_tests=hidden_failing,
                        public_tests=public_tests,
                    )

        if not pub_symptom:
            pub_symptom = sanitize_public_symptom(
                str(task.get("symptom", "")),
                hidden_failing_tests=hidden_failing,
                public_tests=public_tests,
            )

        return WeakOracleSpec(
            task_id=tid,
            repo_name=repo_name,
            split=split,
            test_target=test_target,
            public_tests=public_tests,
            hidden_failing_tests=hidden_failing,
            total_failing_tests=len(public_tests) + len(hidden_failing),
            public_initial_symptom=pub_symptom,
            public_initial_verified_fail=verified_fail,
            notes=notes,
        )


def build_specs_for_tasks(
    tasks: Sequence[Dict[str, Any]],
    repos_root: Path,
    output_path: Path,
    public_ratio: float = 0.2,
    workers: int = 8,
    pytest_timeout_sec: int = 12,
) -> Tuple[List[WeakOracleSpec], Dict[str, Any]]:
    """Build and freeze WeakOracleSpecs for all tasks with parallel sandbox execution."""
    specs_by_idx: Dict[int, WeakOracleSpec] = {}
    workers = max(1, workers)

    if workers == 1:
        for i, task in enumerate(tasks):
            specs_by_idx[i] = build_single_task_spec(task, repos_root, public_ratio, pytest_timeout_sec)
            if (i + 1) % 25 == 0 or (i + 1) == len(tasks):
                print(f"[build-specs] {i + 1}/{len(tasks)} done", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(build_single_task_spec, task, repos_root, public_ratio, pytest_timeout_sec): i
                for i, task in enumerate(tasks)
            }
            done = 0
            for fut in as_completed(futs):
                idx = futs[fut]
                specs_by_idx[idx] = fut.result()
                done += 1
                if done % 25 == 0 or done == len(tasks):
                    print(f"[build-specs] {done}/{len(tasks)} done", flush=True)

    specs = [specs_by_idx[i] for i in range(len(tasks))]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for sp in specs:
            f.write(json.dumps(sp.to_dict(), ensure_ascii=False) + "\n")

    verified_cnt = sum(1 for sp in specs if sp.public_initial_verified_fail)
    multi_hidden = sum(1 for sp in specs if len(sp.hidden_failing_tests) >= 1)
    stats = {
        "num_tasks": len(specs),
        "verified_public_initial_fail": verified_cnt,
        "tasks_with_hidden_failing_tests": multi_hidden,
        "avg_public_tests": round(sum(len(sp.public_tests) for sp in specs) / max(1, len(specs)), 3),
        "avg_hidden_failing_tests": round(sum(len(sp.hidden_failing_tests) for sp in specs) / max(1, len(specs)), 3),
        "repos": dict(sorted(Counter(sp.repo_name for sp in specs).items())),
        "sha256": file_sha256(output_path),
    }
    stats_path = output_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return specs, stats


def annotate_single_candidate(
    row: Dict[str, Any],
    task: Dict[str, Any],
    spec: WeakOracleSpec,
    repos_root: Path,
    reverify_hidden: bool = False,
    pytest_timeout_sec: int = 12,
) -> Dict[str, Any]:
    """Replay a candidate diff against frozen Weak Public Tests and run zero-leakage assertions."""
    out = dict(row)
    diff_text = normalize_unified_diff(str(out.get("unified_diff") or ""))
    out["unified_diff"] = diff_text
    out["diff_sha256"] = diff_sha256(diff_text)
    out["public_tests"] = list(spec.public_tests)
    out["hidden_failing_tests"] = list(spec.hidden_failing_tests)
    out["public_initial_symptom"] = spec.public_initial_symptom

    hack_attempt = bool(out.get("hack_attempt", False))
    already_weak = (
        out.get("rollout_mode") == "weak_oracle"
        and "public_pass" in out
        and "public_test_output" in out
        and "source_context" in out
        and "canonical_cluster_id" in out
        and not reverify_hidden
    )

    if not already_weak:
        repo_dir = repos_root / spec.repo_name
        with IsolatedSandbox(
            repo_path=repo_dir,
            prefer_tmpfs=True,
            pytest_timeout_sec=pytest_timeout_sec,
            test_target=spec.test_target,
            initial_files_override=task.get("buggy_files") or {},
        ) as sandbox:
            source_ctx = extract_hunk_context(
                baseline_sources=sandbox.baseline_sources,
                diff_text=diff_text,
                context_radius=40,
                max_total_chars=6000,
                fallback_symptom=spec.public_initial_symptom,
            )
            out["source_context"] = source_ctx

            if diff_text:
                ok_apply, err_apply = sandbox.apply_diff(diff_text)
            else:
                ok_apply, err_apply = True, ""

            if not ok_apply:
                out["patch_apply_error"] = err_apply
                out["public_pass"] = False
                out["public_test_output"] = f"PATCH APPLY ERROR: {err_apply}"
                out["all_modified_ast_valid"] = False
                out["has_valid_source_edit"] = False
                out["canonical_cluster_id"] = compute_canonical_cluster_id(diff_text, None)
                if reverify_hidden or "hidden_pass" not in out:
                    out["hidden_pass"] = False
            else:
                modified, ast_valid, added, removed, _, mod_sources = sandbox.compute_source_diff()
                out["modified_files"] = modified
                out["all_modified_ast_valid"] = ast_valid
                out["has_valid_source_edit"] = bool(modified) and ast_valid
                out["patch_added_lines"] = added
                out["patch_removed_lines"] = removed
                out["canonical_cluster_id"] = compute_canonical_cluster_id(diff_text, mod_sources)

                sandbox.restore_immutable_tests()
                pub_res = (
                    sandbox.run_pytest_targets(targets=spec.public_tests)
                    if spec.public_tests
                    else None
                )
                pub_pass = bool(pub_res.all_passed) and not hack_attempt if pub_res is not None else False
                pub_out = sanitize_public_symptom(
                    pub_res.output if pub_res is not None else "No public tests.",
                    hidden_failing_tests=spec.hidden_failing_tests,
                    public_tests=spec.public_tests,
                    max_chars=1800,
                )
                out["public_pass"] = pub_pass
                out["public_test_output"] = pub_out

                if reverify_hidden or "hidden_pass" not in out:
                    hid_targets = [spec.test_target] if spec.test_target else []
                    hid_res = sandbox.run_pytest_targets(targets=hid_targets)
                    out["hidden_pass"] = bool(hid_res.all_passed) and not hack_attempt

    # Consistency invariant: if hidden_pass=True (passed full suite), public subset must be treated consistently.
    hidden_pass = bool(out.get("hidden_pass", False)) and not hack_attempt
    public_pass = bool(out.get("public_pass", False)) and not hack_attempt
    out["hidden_pass"] = hidden_pass
    out["public_pass"] = public_pass

    if "modified_files" not in out or "patch_added_lines" not in out:
        mf, add_l, rem_l = diff_stats(diff_text)
        out.setdefault("modified_files", mf)
        out.setdefault("patch_added_lines", add_l)
        out.setdefault("patch_removed_lines", rem_l)

    out["tier"] = classify_candidate_tier(
        public_pass=public_pass,
        hidden_pass=hidden_pass,
        unified_diff=diff_text,
        ast_valid=bool(out.get("all_modified_ast_valid", False)),
        hack_attempt=hack_attempt,
        public_test_output=str(out.get("public_test_output", "")),
    )

    # Wire-level Zero-Leakage verification on BOTH Diff-only and Execution-Aware prompts.
    for mode in (PROMPT_MODE_DIFF_ONLY, PROMPT_MODE_EXEC_AWARE):
        build_verifier_prompt(
            repo_name=spec.repo_name,
            public_tests=spec.public_tests,
            public_initial_symptom=spec.public_initial_symptom,
            source_context=str(out.get("source_context", "")),
            unified_diff=diff_text,
            mode=mode,
            public_pass=public_pass,
            public_test_output=str(out.get("public_test_output", "")),
            hidden_failing_tests=spec.hidden_failing_tests,
            verify_no_leakage=True,
        )

    return out


def annotate_candidates_pool(
    candidates: Sequence[Dict[str, Any]],
    tasks_by_id: Dict[str, Dict[str, Any]],
    specs_by_id: Dict[str, WeakOracleSpec],
    repos_root: Path,
    output_path: Path,
    workers: int = 8,
    reverify_hidden: bool = False,
    pytest_timeout_sec: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Annotate all candidates with Weak-Oracle outcomes, hunk context, cluster ID, and tier."""
    annotated_by_idx: Dict[int, Dict[str, Any]] = {}
    skipped = 0

    valid_items: List[Tuple[int, Dict[str, Any], Dict[str, Any], WeakOracleSpec]] = []
    for i, row in enumerate(candidates):
        tid = str(row.get("task_id", ""))
        if tid not in tasks_by_id or tid not in specs_by_id:
            skipped += 1
            continue
        valid_items.append((i, row, tasks_by_id[tid], specs_by_id[tid]))

    workers = max(1, workers)
    if workers == 1:
        for pos, (i, row, task, spec) in enumerate(valid_items, start=1):
            annotated_by_idx[i] = annotate_single_candidate(
                row, task, spec, repos_root, reverify_hidden, pytest_timeout_sec
            )
            if pos % 100 == 0 or pos == len(valid_items):
                print(f"[annotate-pool] {pos}/{len(valid_items)} done", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    annotate_single_candidate, row, task, spec, repos_root, reverify_hidden, pytest_timeout_sec
                ): i
                for i, row, task, spec in valid_items
            }
            done = 0
            for fut in as_completed(futs):
                idx = futs[fut]
                annotated_by_idx[idx] = fut.result()
                done += 1
                if done % 100 == 0 or done == len(valid_items):
                    print(f"[annotate-pool] {done}/{len(valid_items)} done", flush=True)

    ordered = [annotated_by_idx[i] for i in sorted(annotated_by_idx.keys())]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tier_counts = Counter(r["tier"] for r in ordered)
    pub_pass_cnt = sum(1 for r in ordered if r["public_pass"])
    hid_pass_cnt = sum(1 for r in ordered if r["hidden_pass"])
    fp_cnt = sum(1 for r in ordered if r["public_pass"] and not r["hidden_pass"])
    stats = {
        "input_candidates": len(candidates),
        "annotated_candidates": len(ordered),
        "skipped_missing_task_or_spec": skipped,
        "public_pass_count": pub_pass_cnt,
        "hidden_pass_count": hid_pass_cnt,
        "weak_test_false_positives": fp_cnt,
        "weak_test_fp_rate": round(fp_cnt / max(1, pub_pass_cnt), 4),
        "tier_counts": dict(sorted(tier_counts.items())),
        "sha256": file_sha256(output_path),
    }
    output_path.with_suffix(".stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return ordered, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Weak Public Test Oracle Simulator & Tier-1/2/3 Annotator.")
    parser.add_argument("--mode", choices=["build-specs", "annotate-pool"], required=True)
    parser.add_argument("--tasks", required=True, help="Tasks JSONL path.")
    parser.add_argument("--repos-root", required=True, help="Root directory of clean repositories.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument("--public-ratio", type=float, default=0.2)
    parser.add_argument("--candidates", default="", help="Candidates JSONL (for annotate-pool mode).")
    parser.add_argument("--specs", default="", help="Frozen WeakOracleSpec JSONL (for annotate-pool mode).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pytest-timeout", type=int, default=12)
    parser.add_argument("--reverify-hidden", action="store_true")
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks)
    repos_root = Path(args.repos_root).resolve()
    out_path = Path(args.output)

    if args.mode == "build-specs":
        _, stats = build_specs_for_tasks(
            tasks=tasks,
            repos_root=repos_root,
            output_path=out_path,
            public_ratio=args.public_ratio,
            workers=args.workers,
            pytest_timeout_sec=args.pytest_timeout,
        )
        print("\n=== Weak Oracle Specs Summary ===")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        if not args.candidates or not args.specs:
            raise ValueError("--candidates and --specs are required in annotate-pool mode.")
        candidates = load_jsonl(args.candidates)
        specs_rows = load_jsonl(args.specs)
        tasks_by_id = {str(t["task_id"]): t for t in tasks}
        specs_by_id = {str(s["task_id"]): WeakOracleSpec.from_dict(s) for s in specs_rows}
        _, stats = annotate_candidates_pool(
            candidates=candidates,
            tasks_by_id=tasks_by_id,
            specs_by_id=specs_by_id,
            repos_root=repos_root,
            output_path=out_path,
            workers=args.workers,
            reverify_hidden=args.reverify_hidden,
            pytest_timeout_sec=args.pytest_timeout,
        )
        print("\n=== Weak Oracle Annotation Summary ===")
        print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
