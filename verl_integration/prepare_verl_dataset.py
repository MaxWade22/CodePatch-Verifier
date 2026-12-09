"""Phase 4 (Bonus): Build verl-compatible RLVR Parquet datasets from mini_repo_v3 train tasks.

Extracts the exact enclosing Python function/method around each task's ``target_lineno``
using Python AST so Qwen2.5-Coder-3B-Instruct can perform focused single-turn repository-level
bug repair within ``max_prompt_length=1536, max_response_length=768``, graded by real
repository pytest execution inside IsolatedSandbox via ``verl_integration/reward_fn.py``.

Zero-Leakage guaranteed: rejects cachetools / colorama at load time and splits strictly
within the 14 training repos (train_core -> verl_train.parquet, train_cal -> verl_val.parquet).
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data.simulate_weak_oracle import load_jsonl
from verifier.constants import DEFAULT_CALIBRATION_REPOS
from verifier.prompt_builder import assert_split_no_repo_leakage

VERL_SYSTEM_PROMPT = (
    "You are an expert Python software engineer fixing a bug in an open-source repository. "
    "Analyze the failing test output and the buggy function carefully. "
    "Think briefly inside <think>...</think>, then output ONLY the complete fixed Python "
    "function (preserving its exact name, signature, and top-level indentation) inside a single "
    "```python ... ``` code block."
)


def extract_enclosing_function(
    source: str,
    target_lineno: int,
    max_func_lines: int = 90,
) -> Optional[Tuple[str, int, int, str, int]]:
    """Locate the innermost def/async def enclosing ``target_lineno`` (1-based).

    Returns ``(func_name, start_lineno, end_lineno, func_source, base_indent)`` or None.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    lines = source.replace("\r\n", "\n").splitlines()
    best: Optional[ast.AST] = None
    best_span = 10**9

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", None)
            if start is None or end is None:
                continue
            if start <= target_lineno <= end:
                span = end - start + 1
                if span < best_span:
                    best = node
                    best_span = span

    if best is None or best_span > max_func_lines:
        return None

    start = int(best.lineno)
    end = int(best.end_lineno)
    raw_block = lines[start - 1 : end]
    if not raw_block:
        return None
    first_line = raw_block[0]
    base_indent = len(first_line) - len(first_line.lstrip(" "))
    return str(best.name), start, end, "\n".join(raw_block), base_indent


def build_verl_records(
    tasks: List[Dict[str, Any]],
    repos_root: str,
    calibration_repos: set[str],
    max_func_lines: int = 90,
    max_symptom_chars: int = 1200,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Convert mini_repo_v3 train tasks into verl RLVR records (train_core & train_cal)."""
    assert_split_no_repo_leakage(tasks, split_name="verl_rlvr_prepare")

    train_recs: List[Dict[str, Any]] = []
    val_recs: List[Dict[str, Any]] = []
    skipped = 0

    for task in tasks:
        tid = str(task["task_id"])
        repo = str(task["repo_name"])
        target_file = str(task.get("target_file", ""))
        target_lineno = int(task.get("target_lineno", 1))
        buggy_files = task.get("buggy_files") or {}
        if target_file not in buggy_files:
            skipped += 1
            continue

        buggy_src = str(buggy_files[target_file])
        extracted = extract_enclosing_function(buggy_src, target_lineno, max_func_lines=max_func_lines)
        if extracted is None:
            skipped += 1
            continue

        func_name, start_ln, end_ln, func_src, base_indent = extracted
        symptom = str(task.get("symptom") or "").strip()
        if len(symptom) > max_symptom_chars:
            symptom = "... [truncated] ...\n" + symptom[-max_symptom_chars:]

        user_prompt = (
            f"Repository: {repo}\n"
            f"File: {target_file} (lines {start_ln}-{end_ln})\n"
            f"Target Function: `{func_name}`\n\n"
            f"### Failing Test Output\n```text\n{symptom}\n```\n\n"
            f"### Current Buggy Function\n```python\n{func_src}\n```\n\n"
            f"Fix the bug in `{func_name}` and output the complete corrected function in a ```python``` block."
        )

        rec = {
            "data_source": "codepatch_rlvr",
            "prompt": [
                {"role": "system", "content": VERL_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "ability": "code_repair",
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps(
                    {
                        "task_id": tid,
                        "repo_name": repo,
                        "repos_root": repos_root,
                        "target_file": target_file,
                        "test_target": str(task.get("test_target", "") or ""),
                        "func_name": func_name,
                        "start_lineno": start_ln,
                        "end_lineno": end_ln,
                        "base_indent": base_indent,
                        "buggy_source": buggy_src,
                    },
                    ensure_ascii=False,
                ),
            },
            "extra_info": {
                "task_id": tid,
                "repo_name": repo,
                "split": "val" if repo in calibration_repos else "train",
                "verifier_weight": 0.0,
            },
        }
        if repo in calibration_repos:
            val_recs.append(rec)
        else:
            train_recs.append(rec)

    stats = {
        "input_tasks": len(tasks),
        "verl_train_rows": len(train_recs),
        "verl_val_rows": len(val_recs),
        "skipped_non_function_or_large": skipped,
    }
    return train_recs, val_recs, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare verl RLVR Parquet datasets from mini_repo_v3 train tasks.")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--repos-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-func-lines", type=int, default=90)
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks = load_jsonl(args.tasks)
    train_recs, val_recs, stats = build_verl_records(
        tasks=tasks,
        repos_root=args.repos_root,
        calibration_repos=set(DEFAULT_CALIBRATION_REPOS),
        max_func_lines=args.max_func_lines,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pq.write_table(pa.Table.from_pylist(train_recs), str(out_dir / "verl_train.parquet"))
    pq.write_table(pa.Table.from_pylist(val_recs), str(out_dir / "verl_val.parquet"))
    (out_dir / "verl_dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
