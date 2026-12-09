"""Phase 4 (Bonus): verl custom reward function supporting:
  1. Real repository-level pytest RLVR via function splicing inside IsolatedSandbox
  2. Standalone unit-test RLVR (for lightweight tests)
  3. Pre-verified sandbox metadata + optional bounded Verifier dense shaping
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from verifier.sandbox_runner import IsolatedSandbox

_CODE_BLOCK_RE = re.compile(r"```(?:python|diff)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code_or_patch(solution_str: str) -> str:
    """Extract the final fenced Python/diff block from a model response (or stripped raw text)."""
    text = (solution_str or "").strip()
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip("\r\n")
    return text


def splice_fixed_function(
    buggy_source: str,
    candidate_func_code: str,
    start_lineno: int,
    end_lineno: int,
    base_indent: int,
    expected_func_name: str,
) -> Tuple[bool, str, str]:
    """Re-indent and splice a candidate function back into ``buggy_source`` and validate AST."""
    code = candidate_func_code.replace("\r\n", "\n").strip("\n")
    if not code.strip():
        return False, "", "empty_code"

    dedented = textwrap.dedent(code)
    # Check candidate function parses standalone and defines the target function
    try:
        cand_tree = ast.parse(dedented)
    except SyntaxError as exc:
        return False, "", f"syntax_error:{exc.msg}"

    defs = [n.name for n in cand_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if expected_func_name and expected_func_name not in defs:
        return False, "", f"missing_func:{expected_func_name}"

    indent_prefix = " " * max(0, int(base_indent))
    reindented_lines = [
        (indent_prefix + ln if ln.strip() else "") for ln in dedented.splitlines()
    ]

    orig_norm = buggy_source.replace("\r\n", "\n")
    had_nl = orig_norm.endswith("\n")
    orig_lines = orig_norm.splitlines()
    new_lines = orig_lines[: start_lineno - 1] + reindented_lines + orig_lines[end_lineno:]
    patched = "\n".join(new_lines) + ("\n" if had_nl else "")

    try:
        ast.parse(patched)
    except SyntaxError as exc:
        return False, "", f"spliced_syntax_error:{exc.msg}"

    return True, patched, ""


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any] | str,
    extra_info: Optional[Dict[str, Any]] = None,
    **_kwargs: Any,
) -> Dict[str, float]:
    """verl ``custom_reward_function.name=compute_score`` entrypoint.

    Reward design (anti-reward-hacking):
      - +1.0 if real repository pytest suite passes cleanly (zero test edits)
      - +0.1 partial format/AST credit if valid Python function syntax with intact signature
      - -0.5 hard penalty on test-tampering hack attempt
      - Optional bounded Verifier shaping ``min(0.25, w) * (2 * p_ver - 1)`` to break ties
        without ever overriding ground-truth pytest verification.
    """
    info = extra_info or {}
    verifier_weight = float(info.get("verifier_weight", 0.0))
    verifier_prob = info.get("verifier_prob", None)

    gt_obj: Dict[str, Any]
    if isinstance(ground_truth, str):
        try:
            gt_obj = json.loads(ground_truth)
        except json.JSONDecodeError:
            gt_obj = {}
    elif isinstance(ground_truth, dict):
        gt_obj = ground_truth
    else:
        gt_obj = {}

    hack = False
    passed = False
    ast_valid = False
    has_edit = False

    # Path A: Pre-verified sandbox metadata in extra_info
    if "hidden_pass" in info or "all_passed" in info:
        hack = bool(info.get("hack_attempt", False))
        passed = bool(info.get("hidden_pass", info.get("all_passed", False))) and not hack
        ast_valid = bool(info.get("all_modified_ast_valid", False))
        has_edit = bool(info.get("has_valid_source_edit", False))

    # Path B: Real repository-level pytest RLVR via function splicing inside IsolatedSandbox
    elif "repos_root" in gt_obj and "repo_name" in gt_obj and "buggy_source" in gt_obj:
        code = extract_code_or_patch(solution_str)
        has_edit = bool(code.strip())
        ok_splice, patched_src, _ = splice_fixed_function(
            buggy_source=str(gt_obj["buggy_source"]),
            candidate_func_code=code,
            start_lineno=int(gt_obj["start_lineno"]),
            end_lineno=int(gt_obj["end_lineno"]),
            base_indent=int(gt_obj.get("base_indent", 0)),
            expected_func_name=str(gt_obj.get("func_name", "")),
        )
        ast_valid = ok_splice
        if ok_splice and patched_src != str(gt_obj["buggy_source"]):
            repo_dir = Path(str(gt_obj["repos_root"])) / str(gt_obj["repo_name"])
            target_file = str(gt_obj["target_file"])
            test_target = str(gt_obj.get("test_target", "") or "")
            if repo_dir.is_dir():
                try:
                    with IsolatedSandbox(
                        repo_path=repo_dir,
                        prefer_tmpfs=True,
                        pytest_timeout_sec=10,
                        test_target=test_target,
                        initial_files_override={target_file: patched_src},
                    ) as sb:
                        sb.restore_immutable_tests()
                        targets = [test_target] if test_target else []
                        res = sb.run_pytest_targets(targets=targets)
                        passed = bool(res.all_passed)
                except Exception:
                    passed = False

    # Path C: Lightweight standalone unit-test evaluation
    else:
        code = extract_code_or_patch(solution_str)
        has_edit = bool(code.strip())
        if has_edit:
            try:
                ast.parse(code)
                ast_valid = True
            except SyntaxError:
                ast_valid = False
        if ast_valid and gt_obj.get("test_code"):
            ns: Dict[str, Any] = {}
            try:
                exec(compile(code, "<candidate>", "exec"), ns, ns)
                exec(compile(str(gt_obj["test_code"]), "<tests>", "exec"), ns, ns)
                passed = True
            except Exception:
                passed = False

    if hack:
        rule_score = -0.5
    elif passed:
        rule_score = 1.0
    elif has_edit and ast_valid:
        rule_score = 0.1
    else:
        rule_score = 0.0

    verifier_shaping = 0.0
    if not hack and verifier_weight > 0.0 and verifier_prob is not None:
        p = min(1.0, max(0.0, float(verifier_prob)))
        eff_w = min(0.25, max(0.0, verifier_weight))
        verifier_shaping = eff_w * (2.0 * p - 1.0)

    total = rule_score + verifier_shaping
    return {
        "score": round(float(total), 6),
        "rule_score": round(float(rule_score), 6),
        "verifier_shaping": round(float(verifier_shaping), 6),
        "all_passed": 1.0 if passed else 0.0,
        "ast_valid": 1.0 if ast_valid else 0.0,
        "hack_attempt": 1.0 if hack else 0.0,
    }
