"""Incremental Weak-Oracle multi-temperature Pass@4 rollout sampler for the 14 training repositories.

Hard zero-leakage guard rejects any held-out repo (cachetools/colorama) before execution.
Uses alternating temperatures (default T=0.7 and T=0.9) in Weak-Oracle Mode to enrich the
10 newly added repos and actively harvest authentic Tier-3 Hard Negatives (public=1, hidden=0).
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

from data.simulate_weak_oracle import load_jsonl
from verifier.prompt_builder import assert_split_no_repo_leakage
from verifier.sandbox_runner import (
    OpenAICompatBackend,
    WeakOracleMultiTurnRunner,
    WeakOracleRunnerConfig,
)
from verifier.weak_oracle import WeakOracleSpec


def sample_train_rollouts(
    tasks: List[Dict[str, Any]],
    specs_by_id: Dict[str, WeakOracleSpec],
    repos_root: Path,
    base_url: str,
    model: str,
    output_path: Path,
    temperatures: Sequence[float] = (0.7, 0.7, 0.9, 0.9),
    max_turns: int = 10,
    workers: int = 4,
    api_key: str = "EMPTY",
    resume: bool = True,
) -> Dict[str, Any]:
    """Run multi-temperature Weak-Oracle rollouts on training tasks with strict repo-leakage check."""
    assert_split_no_repo_leakage(tasks, split_name="train_incremental_rollout")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_jsonl(output_path) if (resume and output_path.exists()) else []
    done_keys: Set[Tuple[str, int]] = {
        (str(r["task_id"]), int(r["sample_idx"]))
        for r in existing
        if not r.get("error")
    }

    mode = "a" if (resume and output_path.exists()) else "w"
    all_rows = [r for r in existing if not r.get("error")] if mode == "a" else []
    if mode == "w":
        done_keys.clear()

    k = len(temperatures)
    jobs: List[Tuple[Dict[str, Any], int, float]] = []
    for task in tasks:
        tid = str(task["task_id"])
        for s_idx, temp in enumerate(temperatures):
            if (tid, s_idx) in done_keys:
                continue
            jobs.append((task, s_idx, float(temp)))

    total_expected = len(tasks) * k
    print(
        f"[sample_train_rollouts] tasks={len(tasks)}, K={k}, temps={list(temperatures)}, "
        f"already_done={len(done_keys)}, remaining={len(jobs)}",
        flush=True,
    )

    lock = threading.Lock()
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
                row["source"] = "7b_sft_v2_weak_oracle_k4"
            except Exception as exc:
                row = {
                    "task_id": tid,
                    "repo_name": spec.repo_name,
                    "split": "train",
                    "sample_idx": s_idx,
                    "temperature": temp,
                    "policy_model": model,
                    "source": "7b_sft_v2_weak_oracle_k4",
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
                if completed_new % 20 == 0 or completed_new == len(jobs):
                    print(
                        f"[sample_train_rollouts] progress={len(done_keys) + completed_new}/{total_expected} "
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

    pub_cnt = sum(1 for r in all_rows if r.get("public_pass"))
    fp_cnt = sum(1 for r in all_rows if r.get("public_pass") and not r.get("hidden_pass"))
    stats = {
        "total_expected": total_expected,
        "valid_rows": len(all_rows),
        "errors_this_run": errors_new,
        "public_pass_count": pub_cnt,
        "hidden_pass_count": sum(1 for r in all_rows if r.get("hidden_pass")),
        "tier3_hard_neg_count": fp_cnt,
        "weak_test_fp_rate": round(fp_cnt / max(1, pub_cnt), 4),
        "tier_counts": dict(sorted(Counter(r.get("tier", "unknown") for r in all_rows).items())),
        "repos": dict(sorted(Counter(r.get("repo_name", "") for r in all_rows).items())),
    }
    output_path.with_suffix(".stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental Weak-Oracle Pass@4 rollout sampler on 14 train repos.")
    parser.add_argument("--tasks", required=True, help="Train tasks JSONL (mini_repo_v3/train_tasks.jsonl).")
    parser.add_argument("--specs", required=True, help="Frozen WeakOracleSpec JSONL for train tasks.")
    parser.add_argument("--repos-root", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18970/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--temperatures", default="0.7,0.7,0.9,0.9", help="Comma-separated sampling temperatures.")
    parser.add_argument("--repos-filter", default="", help="Optional comma-separated subset of train repos.")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks)
    assert_split_no_repo_leakage(tasks, split_name="train_incremental_cli")
    if args.repos_filter.strip():
        allowed = {r.strip() for r in args.repos_filter.split(",") if r.strip()}
        tasks = [t for t in tasks if t["repo_name"] in allowed]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    specs_by_id = {str(s["task_id"]): WeakOracleSpec.from_dict(s) for s in load_jsonl(args.specs)}
    temps = [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]

    stats = sample_train_rollouts(
        tasks=tasks,
        specs_by_id=specs_by_id,
        repos_root=Path(args.repos_root).resolve(),
        base_url=args.base_url,
        model=args.model,
        output_path=Path(args.output),
        temperatures=temps,
        max_turns=args.max_turns,
        workers=max(1, args.workers),
        api_key=args.api_key,
        resume=not args.no_resume,
    )
    print("\n=== Incremental Train Rollout Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
