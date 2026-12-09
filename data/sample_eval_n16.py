"""Freeze the N=16 cross-repo candidate evaluation pool on cachetools (val) & colorama (unseen test).

Sampling protocol:
  - Sample 0: greedy (temperature=0.0) -> exact Pass@1 baseline
  - Samples 1..N-1: stochastic (temperature=0.7) -> paired nested subsets for N in {1, 2, 4, 8, 16}
  - Strictly executed in Weak-Oracle Mode (policy agent NEVER sees or executes hidden tests).
  - Locked with SHA-256 manifest upon completion so every Verifier paradigm is evaluated
    on the exact same frozen candidate pool.
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from data.simulate_weak_oracle import file_sha256, load_jsonl
from verifier.constants import HELD_OUT_REPOS
from verifier.prompt_builder import (
    PROMPT_MODE_DIFF_ONLY,
    PROMPT_MODE_EXEC_AWARE,
    build_verifier_prompt,
)
from verifier.sandbox_runner import (
    OpenAICompatBackend,
    WeakOracleMultiTurnRunner,
    WeakOracleRunnerConfig,
)
from verifier.weak_oracle import WeakOracleSpec


def sample_eval_pool(
    tasks: List[Dict[str, Any]],
    specs_by_id: Dict[str, WeakOracleSpec],
    repos_root: Path,
    base_url: str,
    model: str,
    output_path: Path,
    n_samples: int = 16,
    greedy_temp: float = 0.0,
    stochastic_temp: float = 0.7,
    max_turns: int = 10,
    workers: int = 4,
    api_key: str = "EMPTY",
    resume: bool = True,
) -> Dict[str, Any]:
    """Run N=16 Weak-Oracle rollouts per eval task with thread-safe resume & SHA-256 locking."""
    # Verify we are sampling on strictly held-out evaluation repos (unless smoke testing).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_jsonl(output_path) if (resume and output_path.exists()) else []

    done_keys: Set[Tuple[str, int]] = set()
    clean_existing: List[Dict[str, Any]] = []
    for row in existing:
        if row.get("error"):
            continue
        key = (str(row["task_id"]), int(row["sample_idx"]))
        if key not in done_keys:
            done_keys.add(key)
            clean_existing.append(row)

    # Rewrite deduplicated clean lines on resume if errors were pruned
    if resume and output_path.exists() and len(clean_existing) != len(existing):
        with output_path.open("w", encoding="utf-8") as wf:
            for r in clean_existing:
                wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    mode = "a" if (resume and output_path.exists()) else "w"
    all_rows = list(clean_existing) if mode == "a" else []
    if mode == "w":
        done_keys.clear()

    lock = threading.Lock()
    jobs: List[Tuple[Dict[str, Any], int, float]] = []
    for task in tasks:
        tid = str(task["task_id"])
        for s_idx in range(n_samples):
            if (tid, s_idx) in done_keys:
                continue
            temp = greedy_temp if s_idx == 0 else stochastic_temp
            jobs.append((task, s_idx, temp))

    total_expected = len(tasks) * n_samples
    print(
        f"[sample_eval_n16] tasks={len(tasks)}, N={n_samples}, total={total_expected}, "
        f"already_done={len(done_keys)}, remaining={len(jobs)}",
        flush=True,
    )

    completed_new = 0
    errors_new = 0

    with output_path.open(mode, encoding="utf-8") as f:
        def _run_job(job: Tuple[Dict[str, Any], int, float]) -> None:
            nonlocal completed_new, errors_new
            task, s_idx, temp = job
            tid = str(task["task_id"])
            spec = specs_by_id[tid]
            repo_dir = repos_root / spec.repo_name

            backend = OpenAICompatBackend(
                base_url=base_url,
                model=model,
                api_key=api_key,
                temperature=temp,
                max_tokens=1024,
            )
            runner = WeakOracleMultiTurnRunner(
                backend=backend,
                config=WeakOracleRunnerConfig(max_turns=max_turns),
            )
            try:
                row = runner.run_episode(
                    task=task,
                    oracle_spec=spec,
                    repo_path=repo_dir,
                    sample_idx=s_idx,
                    temperature=temp,
                    policy_model=model,
                )
                row["public_tests"] = list(spec.public_tests)
                row["hidden_failing_tests"] = list(spec.hidden_failing_tests)
                row["public_initial_symptom"] = spec.public_initial_symptom

                # Wire-level Zero-Leakage verification on every single sampled eval candidate!
                for pm in (PROMPT_MODE_DIFF_ONLY, PROMPT_MODE_EXEC_AWARE):
                    build_verifier_prompt(
                        repo_name=spec.repo_name,
                        public_tests=spec.public_tests,
                        public_initial_symptom=spec.public_initial_symptom,
                        source_context=str(row.get("source_context", "")),
                        unified_diff=str(row.get("unified_diff", "")),
                        mode=pm,
                        public_pass=bool(row.get("public_pass", False)),
                        public_test_output=str(row.get("public_test_output", "")),
                        hidden_failing_tests=spec.hidden_failing_tests,
                        verify_no_leakage=True,
                    )
            except Exception as exc:
                row = {
                    "task_id": tid,
                    "repo_name": spec.repo_name,
                    "split": spec.split,
                    "sample_idx": s_idx,
                    "temperature": temp,
                    "policy_model": model,
                    "error": f"{type(exc).__name__}: {exc}"[:400],
                }
                with lock:
                    errors_new += 1

            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if not row.get("error"):
                    all_rows.append(row)
                completed_new += 1
                if completed_new % 16 == 0 or completed_new == len(jobs):
                    print(
                        f"[sample_eval_n16] progress={len(done_keys) + completed_new}/{total_expected} "
                        f"(new={completed_new}/{len(jobs)}, errors={errors_new}, last={tid}#s{s_idx} "
                        f"pub={row.get('public_pass')} hid={row.get('hidden_pass')} tier={row.get('tier')})",
                        flush=True,
                    )

        if workers <= 1:
            for job in jobs:
                _run_job(job)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_job, job) for job in jobs]
                for fut in as_completed(futs):
                    fut.result()

    # Sort output deterministically by (task_id order, sample_idx) once finished so SHA-256 is canonical
    task_order = {str(t["task_id"]): i for i, t in enumerate(tasks)}
    valid_rows = [r for r in all_rows if not r.get("error") and str(r["task_id"]) in task_order]
    # Deduplicate keeping last valid per (task_id, sample_idx)
    dedup_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in valid_rows:
        dedup_map[(str(r["task_id"]), int(r["sample_idx"]))] = r
    ordered_rows = [
        dedup_map[k]
        for k in sorted(dedup_map.keys(), key=lambda x: (task_order[x[0]], x[1]))
    ]
    with output_path.open("w", encoding="utf-8") as wf:
        for r in ordered_rows:
            wf.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary statistics & SHA-256 lock manifest
    by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in ordered_rows:
        by_task[str(r["task_id"])].append(r)

    pass1 = sum(1 for tid, rows in by_task.items() if rows and rows[0]["sample_idx"] == 0 and rows[0]["hidden_pass"])
    oracle_n = sum(1 for tid, rows in by_task.items() if any(r["hidden_pass"] for r in rows))
    pub_pass_cnt = sum(1 for r in ordered_rows if r["public_pass"])
    fp_cnt = sum(1 for r in ordered_rows if r["public_pass"] and not r["hidden_pass"])
    unique_diffs = len({(r["task_id"], r["diff_sha256"]) for r in ordered_rows})

    manifest = {
        "pool_path": str(output_path),
        "pool_sha256": file_sha256(output_path),
        "policy_model": model,
        "rollout_mode": "weak_oracle",
        "num_tasks": len(tasks),
        "n_samples": n_samples,
        "expected_rows": total_expected,
        "collected_rows": len(ordered_rows),
        "complete": len(ordered_rows) == total_expected,
        "errors_this_run": errors_new,
        "repos": dict(sorted(Counter(r["repo_name"] for r in ordered_rows).items())),
        "all_repos_held_out": all(r["repo_name"] in HELD_OUT_REPOS for r in ordered_rows),
        "pass1_greedy_count": pass1,
        "pass1_greedy_rate": round(pass1 / max(1, len(by_task)), 4),
        "oracle_pass_n_count": oracle_n,
        "oracle_pass_n_rate": round(oracle_n / max(1, len(by_task)), 4),
        "public_pass_candidates": pub_pass_cnt,
        "weak_test_false_positives": fp_cnt,
        "weak_test_fp_rate": round(fp_cnt / max(1, pub_pass_cnt), 4),
        "unique_task_diff_pairs": unique_diffs,
        "tier_counts": dict(sorted(Counter(r["tier"] for r in ordered_rows).items())),
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample & freeze N=16 cross-repo eval pool (Weak-Oracle mode).")
    parser.add_argument("--tasks", required=True, help="Eval tasks JSONL (val_tasks.jsonl or test_tasks.jsonl).")
    parser.add_argument("--specs", required=True, help="Frozen WeakOracleSpec JSONL for these eval tasks.")
    parser.add_argument("--repos-root", required=True, help="Root directory of clean repositories.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18970/v1")
    parser.add_argument("--model", required=True, help="Served vLLM model name.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--n-samples", type=int, default=16)
    parser.add_argument("--greedy-temp", type=float, default=0.0)
    parser.add_argument("--stochastic-temp", type=float, default=0.7)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output", required=True, help="Output frozen eval pool JSONL.")
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks)
    if args.limit > 0:
        tasks = tasks[: args.limit]
    specs_by_id = {str(s["task_id"]): WeakOracleSpec.from_dict(s) for s in load_jsonl(args.specs)}

    manifest = sample_eval_pool(
        tasks=tasks,
        specs_by_id=specs_by_id,
        repos_root=Path(args.repos_root).resolve(),
        base_url=args.base_url,
        model=args.model,
        output_path=Path(args.output),
        n_samples=args.n_samples,
        greedy_temp=args.greedy_temp,
        stochastic_temp=args.stochastic_temp,
        max_turns=args.max_turns,
        workers=max(1, args.workers),
        api_key=args.api_key,
        resume=not args.no_resume,
    )
    print("\n=== Frozen Eval Pool Manifest ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
