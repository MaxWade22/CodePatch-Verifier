"""Unit tests for diff utilities, AST canonical clustering, Weak-Oracle simulator, and sandbox verification."""

from __future__ import annotations

import difflib
from pathlib import Path

from verifier.constants import (
    EMPTY_CLUSTER_KEY,
    TIER_1_EASY_NEG,
    TIER_2_MEDIUM_NEG,
    TIER_3_HARD_NEG,
    TIER_POSITIVE,
)
from verifier.diff_utils import (
    apply_unified_diff_to_texts,
    compute_canonical_cluster_id,
    diff_sha256,
    extract_hunk_context,
    parse_diff_hunks,
)
from verifier.sandbox_runner import IsolatedSandbox, WeakOracleMultiTurnRunner, WeakOracleRunnerConfig
from verifier.weak_oracle import (
    WeakOracleSpec,
    classify_candidate_tier,
    discover_failing_tests_from_pytest_output,
    select_public_tests,
)


def _make_diff(path: str, old_s: str, new_s: str) -> str:
    return "".join(
        difflib.unified_diff(
            old_s.splitlines(keepends=True),
            new_s.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
        )
    )


def test_apply_unified_diff_pure_python_roundtrip() -> None:
    old_src = "def f(x):\n    if x < 0:\n        return -1\n    return x + 1\n"
    new_src = "def f(x):\n    if x <= 0:\n        return 0\n    return x + 1\n"
    diff = _make_diff("pkg/mod.py", old_src, new_src)

    hunks = parse_diff_hunks(diff)
    assert len(hunks) == 1
    assert hunks[0].file_path == "pkg/mod.py"

    ok, updated, err = apply_unified_diff_to_texts({"pkg/mod.py": old_src}, diff)
    assert ok, err
    assert updated["pkg/mod.py"] == new_src


def test_ast_canonical_clustering_ignores_comments_and_formatting() -> None:
    base = "def f(x):\n    return x - 1\n"
    v1 = "def f(x):\n    return x + 1\n"
    v2 = "def f(x):\n    # fix off-by-one\n    return (x + 1)\n\n"
    v3 = "def f(x):\n    return x + 2\n"

    d1 = _make_diff("pkg/a.py", base, v1)
    d2 = _make_diff("pkg/a.py", base, v2)
    d3 = _make_diff("pkg/a.py", base, v3)

    assert diff_sha256(d1) != diff_sha256(d2)
    c1 = compute_canonical_cluster_id(d1, {"pkg/a.py": v1})
    c2 = compute_canonical_cluster_id(d2, {"pkg/a.py": v2})
    c3 = compute_canonical_cluster_id(d3, {"pkg/a.py": v3})

    assert c1 == c2
    assert c1 != c3
    assert compute_canonical_cluster_id("") == EMPTY_CLUSTER_KEY


def test_extract_hunk_context_respects_radius_and_excludes_test_files() -> None:
    lines = [f"x_{i} = {i}\n" for i in range(1, 121)]
    old_src = "".join(lines)
    new_lines = list(lines)
    new_lines[59] = "x_60 = 999\n"
    diff = _make_diff("pkg/core.py", old_src, "".join(new_lines))

    ctx = extract_hunk_context({"pkg/core.py": old_src}, diff, context_radius=10)
    assert "### File: pkg/core.py" in ctx
    assert "  60 | x_60 = 60" in ctx
    assert "  50 | x_50 = 50" in ctx
    assert "  10 | x_10 = 10" not in ctx


def test_select_public_tests_prioritizes_test_files_and_keeps_hidden() -> None:
    raw = [
        "README.md::README.md",
        "tabulate/__init__.py::tabulate.tabulate",
        "test/test_output.py::test_a",
        "test/test_output.py::test_b",
        "test/test_output.py::test_c",
    ]
    pub, hid = select_public_tests(raw, public_ratio=0.2, min_public=1)
    assert pub == ["test/test_output.py::test_a"]
    assert len(hid) == 4
    assert set(pub).isdisjoint(set(hid))

    # 10 failing tests -> 20% = 2 public, 8 hidden
    ten = [f"tests/test_x.py::test_{i}" for i in range(10)]
    pub10, hid10 = select_public_tests(ten, public_ratio=0.2)
    assert len(pub10) == 2 and len(hid10) == 8

    # 1 failing test -> 1 public, 0 hidden failing (regression tests remain hidden)
    pub1, hid1 = select_public_tests(["tests/test_x.py::test_only"], public_ratio=0.2)
    assert pub1 == ["tests/test_x.py::test_only"] and hid1 == []


def test_discover_failing_tests_handles_subtest_format() -> None:
    tomli_out = (
        "=================================== FAILURES ===================================\n"
        "____________ TestData.test_invalid [overwrite-value-in-inner-table] ____________\n"
        "tests/test_data.py:37: in test_invalid\n"
        "    with self.assertRaises(tomllib.TOMLDecodeError):\n"
        "E   AssertionError: TOMLDecodeError not raised\n"
    )
    found = discover_failing_tests_from_pytest_output(tomli_out)
    assert found == ["tests/test_data.py::TestData::test_invalid"]


def test_classify_candidate_tiers() -> None:
    valid_diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a=1\n+a=2\n"
    assert classify_candidate_tier(True, True, valid_diff, True) == TIER_POSITIVE
    assert classify_candidate_tier(True, False, valid_diff, True) == TIER_3_HARD_NEG
    assert classify_candidate_tier(False, False, valid_diff, True) == TIER_2_MEDIUM_NEG
    assert classify_candidate_tier(False, False, "", False) == TIER_1_EASY_NEG
    assert classify_candidate_tier(False, False, valid_diff, False) == TIER_1_EASY_NEG
    assert classify_candidate_tier(False, False, valid_diff, True, public_test_output="SyntaxError: bad") == TIER_1_EASY_NEG


def test_weak_oracle_runner_detects_tier3_false_positive_patch(tmp_path: Path) -> None:
    """End-to-end check: an overfitting patch passes public test (Stop-on-Green) but fails hidden test -> Tier-3."""
    repo = tmp_path / "mini_overfit"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    buggy_code = "def double(x):\n    return x\n"
    (repo / "pkg" / "ops.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
    (repo / "tests" / "test_ops.py").write_text(
        "from pkg.ops import double\n"
        "def test_two():\n    assert double(2) == 4\n"
        "def test_five():\n    assert double(5) == 10\n",
        encoding="utf-8",
    )

    class _OverfitMockBackend:
        def __init__(self) -> None:
            self.step = 0

        def generate(self, messages):
            self.step += 1
            if self.step == 1:
                # Overfit patch: passes double(2)==4, fails double(5)==10!
                return (
                    '<think>Fix double(2).</think>\n'
                    '<tool_call>{"name": "edit_file", "arguments": {"path": "pkg/ops.py", '
                    '"old_str": "return x", "new_str": "return 4"}}</tool_call>'
                )
            if self.step == 2:
                return '<think>Verify with run_tests.</think>\n<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>'
            return '<think>Public tests green, stop.</think>\n<tool_call>{"name": "finish", "arguments": {"summary": "fixed"}}</tool_call>'

    task = {
        "task_id": "mini__overfit__001",
        "repo_name": "mini_overfit",
        "split": "smoke",
        "test_target": "",
        "buggy_files": {"pkg/ops.py": buggy_code},
    }
    spec = WeakOracleSpec(
        task_id="mini__overfit__001",
        repo_name="mini_overfit",
        split="smoke",
        test_target="",
        public_tests=["tests/test_ops.py::test_two"],
        hidden_failing_tests=["tests/test_ops.py::test_five"],
        total_failing_tests=2,
        public_initial_symptom="AssertionError: assert 2 == 4",
    )

    runner = WeakOracleMultiTurnRunner(
        backend=_OverfitMockBackend(),
        config=WeakOracleRunnerConfig(max_turns=5, prefer_tmpfs=False),
    )
    row = runner.run_episode(task=task, oracle_spec=spec, repo_path=repo, sample_idx=0, temperature=0.0)
    assert row["public_pass"] is True
    assert row["hidden_pass"] is False
    assert row["tier"] == TIER_3_HARD_NEG
    assert "### File: pkg/ops.py" in row["source_context"]
    assert "test_five" not in row["public_test_output"]
