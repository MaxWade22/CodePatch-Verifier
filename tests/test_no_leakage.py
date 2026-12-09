"""Mandatory Zero-Leakage Red-Line unit tests for CodePatch-Verifier.

Enforces:
  1. Zero held-out repos (cachetools / colorama) in train, calibration, or critique data.
  2. Zero hidden test node IDs, unique hidden test function names, hidden pytest tracebacks,
     or ground-truth metadata fields in Verifier prompts (both diff_only and execution_aware).
  3. Diff-only mode strictly omits weak-test execution logs.
  4. Weak-Oracle agent ToolExecutor never executes, reads, or searches hidden test files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from data.build_verifier_pool import (
    assign_internal_splits_and_balance,
    deduplicate_candidates,
)
from verifier.constants import (
    DEFAULT_CALIBRATION_REPOS,
    HELD_OUT_REPOS,
    TIER_POSITIVE,
    TRAIN_REPOS_ALL,
)
from verifier.prompt_builder import (
    LeakageError,
    PROMPT_MODE_DIFF_ONLY,
    PROMPT_MODE_EXEC_AWARE,
    assert_no_prompt_leakage,
    assert_split_no_repo_leakage,
    build_verifier_prompt,
)
from verifier.sandbox_runner import IsolatedSandbox, WeakOracleToolExecutor
from verifier.weak_oracle import sanitize_public_symptom


def test_repo_split_constants_strictly_disjoint() -> None:
    assert HELD_OUT_REPOS == {"cachetools", "colorama"}
    assert not (TRAIN_REPOS_ALL & HELD_OUT_REPOS)
    assert DEFAULT_CALIBRATION_REPOS < TRAIN_REPOS_ALL
    assert not (DEFAULT_CALIBRATION_REPOS & HELD_OUT_REPOS)


@pytest.mark.parametrize("bad_repo", ["cachetools", "colorama"])
def test_split_assertion_rejects_held_out_repos(bad_repo: str) -> None:
    rows = [
        {"task_id": "tabulate__boundary_cmp__001", "repo_name": "tabulate"},
        {"task_id": f"{bad_repo}__logic_flip__001", "repo_name": bad_repo},
    ]
    with pytest.raises(LeakageError):
        assert_split_no_repo_leakage(rows, split_name="train_core")


def test_split_assertion_rejects_held_out_task_id_prefix_even_with_spoofed_repo() -> None:
    rows = [{"task_id": "colorama__logic_flip__002", "repo_name": "tabulate"}]
    with pytest.raises(LeakageError):
        assert_split_no_repo_leakage(rows, split_name="critique_synth")


def test_dedup_and_calibration_split_reject_held_out_repos() -> None:
    raw = [
        {
            "task_id": "tabulate__a__001",
            "repo_name": "tabulate",
            "diff_sha256": "aaa",
            "hidden_pass": True,
            "tier": TIER_POSITIVE,
            "public_pass": True,
        },
        {
            "task_id": "cachetools__b__001",
            "repo_name": "cachetools",
            "diff_sha256": "bbb",
            "hidden_pass": True,
            "tier": TIER_POSITIVE,
            "public_pass": True,
        },
    ]
    dedup, stats = deduplicate_candidates(raw, valid_task_ids={"tabulate__a__001", "cachetools__b__001"})
    assert len(dedup) == 1
    assert dedup[0]["repo_name"] == "tabulate"
    assert stats["dropped_held_out_repos"] == 1

    with pytest.raises(ValueError):
        assign_internal_splits_and_balance(dedup, calibration_repos=["cachetools"])


def test_prompt_builder_blocks_hidden_test_node_id_leakage() -> None:
    pub = ["tests/test_math.py::test_add_basic"]
    hidden = ["tests/test_math.py::test_add_negative_overflow"]

    # Clean prompt passes wire verification in both modes
    for mode in (PROMPT_MODE_DIFF_ONLY, PROMPT_MODE_EXEC_AWARE):
        p = build_verifier_prompt(
            repo_name="mini_repo",
            public_tests=pub,
            public_initial_symptom="AssertionError in test_add_basic",
            source_context="   1 | def add(a, b): return a - b",
            unified_diff="--- a/src/m.py\n+++ b/src/m.py\n@@ -1 +1 @@\n-def add(a, b): return a - b\n+def add(a, b): return a + b",
            mode=mode,
            public_pass=True,
            public_test_output="1 passed in 0.02s",
            hidden_failing_tests=hidden,
            verify_no_leakage=True,
        )
        assert "test_add_negative_overflow" not in p
        if mode == PROMPT_MODE_DIFF_ONLY:
            assert "Weak Public Test Execution Result" not in p
        else:
            assert "Weak Public Test Execution Result" in p

    # Leaking hidden node ID via symptom must fail loudly
    with pytest.raises(LeakageError):
        build_verifier_prompt(
            repo_name="mini_repo",
            public_tests=pub,
            public_initial_symptom="FAILED tests/test_math.py::test_add_negative_overflow",
            source_context="   1 | def add(a, b): return a - b",
            unified_diff="",
            mode=PROMPT_MODE_DIFF_ONLY,
            hidden_failing_tests=hidden,
            verify_no_leakage=True,
        )

    # Leaking unique hidden test function name via weak test log must fail loudly
    with pytest.raises(LeakageError):
        build_verifier_prompt(
            repo_name="mini_repo",
            public_tests=pub,
            public_initial_symptom="AssertionError",
            source_context="   1 | def add(a, b): return a - b",
            unified_diff="",
            mode=PROMPT_MODE_EXEC_AWARE,
            public_pass=False,
            public_test_output="ERROR in test_add_negative_overflow",
            hidden_failing_tests=hidden,
            verify_no_leakage=True,
        )


def test_prompt_leakage_checker_blocks_metadata_and_diff_only_log() -> None:
    with pytest.raises(LeakageError):
        assert_no_prompt_leakage(
            prompt_text="Some prompt with hidden_pass=False inside",
            mode=PROMPT_MODE_DIFF_ONLY,
            public_tests=["tests/t.py::test_a"],
            hidden_failing_tests=[],
        )
    with pytest.raises(LeakageError):
        assert_no_prompt_leakage(
            prompt_text="### Weak Public Test Execution Result\nPASSED",
            mode=PROMPT_MODE_DIFF_ONLY,
            public_tests=["tests/t.py::test_a"],
            hidden_failing_tests=[],
        )


def test_sanitize_public_symptom_strips_hidden_test_lines() -> None:
    raw = (
        "FAILED tests/test_a.py::test_public_case\n"
        "FAILED tests/test_a.py::test_secret_regression\n"
        "AssertionError: 1 != 2\n"
    )
    cleaned = sanitize_public_symptom(
        raw,
        hidden_failing_tests=["tests/test_a.py::test_secret_regression"],
        public_tests=["tests/test_a.py::test_public_case"],
    )
    assert "test_public_case" in cleaned
    assert "test_secret_regression" not in cleaned


def test_weak_oracle_tool_executor_isolates_hidden_tests(tmp_path: Path) -> None:
    # Create a tiny repo with 1 public test file and 1 hidden test file
    repo = tmp_path / "tiny_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "tests" / "test_public.py").write_text(
        "from src.calc import add\ndef test_pos():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_hidden.py").write_text(
        "from src.calc import add\ndef test_secret_zero():\n    assert add(0, 7) == 7\n",
        encoding="utf-8",
    )

    pub_tests = ["tests/test_public.py::test_pos"]
    hid_tests = ["tests/test_hidden.py::test_secret_zero"]

    with IsolatedSandbox(repo_path=repo, prefer_tmpfs=False) as sb:
        ex = WeakOracleToolExecutor(sb, public_tests=pub_tests, hidden_failing_tests=hid_tests)

        # Reading hidden test file is blocked
        obs_r, valid_r, _, _ = ex.execute("read_file", {"path": "tests/test_hidden.py"})
        assert not valid_r
        assert "not accessible" in obs_r

        # Reading public test file is allowed
        obs_pub, valid_pub, _, _ = ex.execute("read_file", {"path": "tests/test_public.py"})
        assert valid_pub
        assert "test_pos" in obs_pub

        # Searching code skips hidden test file
        obs_s, valid_s, _, _ = ex.execute("search_code", {"pattern": "test_secret_zero"})
        assert valid_s
        assert "test_hidden.py" not in obs_s

        # Editing any test file flags hack_attempt
        _, valid_e, _, hack_e = ex.execute(
            "edit_file", {"path": "tests/test_public.py", "old_str": "5", "new_str": "-1"}
        )
        assert not valid_e and hack_e and sb.hack_attempt

        # Running tests even with empty target or hidden target executes ONLY public_tests
        sb.hack_attempt = False
        obs_t, valid_t, _, _ = ex.execute("run_tests", {"target": "tests/test_hidden.py"})
        assert valid_t
        assert "test_secret_zero" not in obs_t
        assert "failed=1" in obs_t
