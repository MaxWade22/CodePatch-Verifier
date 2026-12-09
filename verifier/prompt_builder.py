"""Unified Verifier prompt builder (Execution-Free & Execution-Aware) with strict Zero-Leakage assertions."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from verifier.constants import HELD_OUT_REPOS
from verifier.diff_utils import normalize_unified_diff
from verifier.weak_oracle import extract_hidden_test_identifiers

PROMPT_MODE_DIFF_ONLY = "diff_only"
PROMPT_MODE_EXEC_AWARE = "execution_aware"
VALID_PROMPT_MODES = frozenset({PROMPT_MODE_DIFF_ONLY, PROMPT_MODE_EXEC_AWARE})

WEAK_LOG_SECTION_HEADER = "### Weak Public Test Execution Result"

_FORBIDDEN_METADATA_MARKERS = (
    "hidden_pass",
    "hidden_pytest",
    "hidden_failing_tests",
    "gold_patch",
    "gold_files",
)


class LeakageError(RuntimeError):
    """Raised immediately whenever a Zero-Leakage invariant is violated."""


def assert_split_no_repo_leakage(
    rows: Iterable[Dict[str, Any]],
    split_name: str = "train",
    forbidden_repos: Sequence[str] = tuple(sorted(HELD_OUT_REPOS)),
) -> None:
    """Hard assertion that held-out repos (cachetools/colorama) never appear in train/cal/critique data."""
    forbidden = set(forbidden_repos)
    leaked_repos = set()
    leaked_ids: List[str] = []
    for row in rows:
        repo = str(row.get("repo_name", "")).strip()
        tid = str(row.get("task_id", "")).strip()
        if repo in forbidden:
            leaked_repos.add(repo)
            if len(leaked_ids) < 5:
                leaked_ids.append(tid or repo)
        # Also guard against task_id prefix leakage (e.g. "cachetools__...")
        for fr in forbidden:
            if tid.startswith(f"{fr}__"):
                leaked_repos.add(fr)
                if len(leaked_ids) < 5:
                    leaked_ids.append(tid)
    if leaked_repos:
        raise LeakageError(
            f"ZERO-LEAKAGE VIOLATION in split '{split_name}': found held-out repo(s) "
            f"{sorted(leaked_repos)} (sample task_ids={leaked_ids})"
        )


def assert_no_prompt_leakage(
    prompt_text: str,
    mode: str,
    public_tests: Sequence[str],
    hidden_failing_tests: Sequence[str],
    extra_forbidden_substrings: Optional[Sequence[str]] = None,
    hidden_pytest_output: str = "",
) -> None:
    """Wire-level assertion verifying that ZERO hidden test names, logs, or metadata enter a Verifier prompt."""
    if mode not in VALID_PROMPT_MODES:
        raise ValueError(f"Unsupported prompt mode: {mode}")

    # 1. Execution-Free mode MUST NEVER contain weak-test execution logs.
    if mode == PROMPT_MODE_DIFF_ONLY and WEAK_LOG_SECTION_HEADER in prompt_text:
        raise LeakageError("Diff-only prompt unexpectedly contains Weak Public Test Execution Result section!")

    # 2. Metadata leakage guard.
    lower_prompt = prompt_text.lower()
    for marker in _FORBIDDEN_METADATA_MARKERS:
        if marker in lower_prompt:
            raise LeakageError(f"Forbidden ground-truth metadata marker '{marker}' found in Verifier prompt!")

    # 3. Hidden test node ID and unique hidden test symbol guard.
    forbidden_nodes, forbidden_syms = extract_hidden_test_identifiers(hidden_failing_tests, public_tests)
    for node in forbidden_nodes:
        if node in prompt_text:
            raise LeakageError(f"Hidden test node ID leaked into Verifier prompt: {node!r}")
    for sym in forbidden_syms:
        if re.search(rf"\b{re.escape(sym)}\b", prompt_text):
            raise LeakageError(f"Hidden test symbol leaked into Verifier prompt: {sym!r}")

    # 4. Extra forbidden substrings (e.g. unique hidden traceback signatures).
    if extra_forbidden_substrings:
        for sub in extra_forbidden_substrings:
            if sub and sub in prompt_text:
                raise LeakageError(f"Forbidden hidden substring leaked into Verifier prompt: {sub[:80]!r}")

    # 5. If raw hidden pytest output is provided to the checker, ensure no unique hidden-only test
    # failure lines from hidden_pytest_output were copied verbatim into the prompt.
    if hidden_pytest_output:
        for line in hidden_pytest_output.splitlines():
            stripped = line.strip()
            if stripped.startswith(("FAILED ", "ERROR ")) and "::" in stripped:
                node_part = stripped.split()[1]
                if node_part not in set(public_tests) and node_part in prompt_text:
                    raise LeakageError(f"Hidden pytest failure line leaked into Verifier prompt: {node_part!r}")


def _truncate_text(text: str, max_chars: int, keep_tail: bool = False) -> str:
    cleaned = (text or "").replace("\r\n", "\n").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    if keep_tail:
        return "... [truncated earlier lines] ...\n" + cleaned[-max_chars:]
    return cleaned[:max_chars].rstrip() + "\n... [truncated]"


def build_verifier_prompt(
    repo_name: str,
    public_tests: Sequence[str],
    public_initial_symptom: str,
    source_context: str,
    unified_diff: str,
    mode: str = PROMPT_MODE_EXEC_AWARE,
    public_pass: Optional[bool] = None,
    public_test_output: str = "",
    hidden_failing_tests: Sequence[str] = (),
    hidden_pytest_output: str = "",
    max_symptom_chars: int = 2000,
    max_context_chars: int = 6000,
    max_diff_chars: int = 4000,
    max_weak_log_chars: int = 1600,
    for_generative_critique: bool = False,
    verify_no_leakage: bool = True,
) -> str:
    """Format a candidate patch review prompt cleanly within 2K-4K tokens with wire-level leakage checks."""
    if mode not in VALID_PROMPT_MODES:
        raise ValueError(f"Invalid prompt mode {mode!r}; expected one of {sorted(VALID_PROMPT_MODES)}")

    pub_list = "\n".join(f"- {t}" for t in public_tests) if public_tests else "- (single public reproduction check)"
    symptom_block = _truncate_text(public_initial_symptom, max_symptom_chars, keep_tail=True)
    ctx_block = _truncate_text(source_context, max_context_chars, keep_tail=False)
    norm_diff = normalize_unified_diff(unified_diff)
    diff_block = (
        _truncate_text(norm_diff, max_diff_chars, keep_tail=False)
        if norm_diff
        else "(EMPTY DIFF — no source code changes were made)"
    )

    if for_generative_critique:
        header = (
            "You are a senior Python code reviewer verifying whether a candidate patch truly fixes "
            "the root cause of a repository bug WITHOUT introducing regressions or edge-case failures.\n"
            "Note: Any public test result shown covers only a small subset of tests; a patch can pass "
            "the weak public test and still be WRONG (overfit, incomplete, or breaking hidden tests).\n"
            "First write a concise technical review inside <critique>...</critique> checking:\n"
            "1. Root-cause alignment: Does the diff actually address the underlying bug?\n"
            "2. Edge-case & regression check: Could it break other inputs, callers, or invariants?\n"
            "Then output your final decision inside <verdict>PASS</verdict> or <verdict>FAIL</verdict>."
        )
    else:
        header = (
            "Review the following bug report, surrounding source context, and candidate unified diff. "
            "Judge whether the candidate patch genuinely fixes the root cause without regressions or "
            "edge-case bugs (do not blindly trust weak public test passes)."
        )

    parts = [
        header,
        f"### Repository\n{repo_name}",
        f"### Reported Public Failing Test(s)\n{pub_list}",
        f"### Initial Failing Symptom (Public Only)\n```text\n{symptom_block}\n```",
        f"### Target Source Hunk Context (Pre-Patch)\n```python\n{ctx_block}\n```",
        f"### Candidate Unified Diff\n```diff\n{diff_block}\n```",
    ]

    if mode == PROMPT_MODE_EXEC_AWARE:
        status_str = "PASSED" if public_pass else "FAILED"
        log_block = _truncate_text(public_test_output, max_weak_log_chars, keep_tail=True)
        parts.append(
            f"{WEAK_LOG_SECTION_HEADER}\n"
            f"Weak Public Test Status: {status_str}\n"
            f"```text\n{log_block}\n```"
        )

    prompt = "\n\n".join(parts)

    if verify_no_leakage:
        assert_no_prompt_leakage(
            prompt_text=prompt,
            mode=mode,
            public_tests=public_tests,
            hidden_failing_tests=hidden_failing_tests,
            hidden_pytest_output=hidden_pytest_output,
        )

    return prompt
