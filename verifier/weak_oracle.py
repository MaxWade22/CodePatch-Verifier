"""Weak Public Test Oracle Simulator and Tier-1/2/3 hard-negative classifier."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from verifier.constants import (
    TIER_1_EASY_NEG,
    TIER_2_MEDIUM_NEG,
    TIER_3_HARD_NEG,
    TIER_POSITIVE,
)
from verifier.diff_utils import is_test_path, normalize_rel_path, normalize_unified_diff

_FAILED_LINE_RE = re.compile(r"^(?:FAILED|ERROR|SUBFAILED)\s+([^\s]+)", re.MULTILINE)
_HEADER_FAIL_RE = re.compile(r"^_{3,}\s+([A-Za-z0-9_.]+)(?:\s+\[.*\])?\s+_{3,}$", re.MULTILINE)
_FILE_IN_FUNC_RE = re.compile(r"^([A-Za-z0-9_./\\-]+\.py):\d+:\s+in\s+([A-Za-z0-9_]+)", re.MULTILINE)

_CRASH_MARKERS = (
    "SyntaxError:",
    "IndentationError:",
    "TabError:",
    "ImportError:",
    "ModuleNotFoundError:",
    "ERROR collecting",
    "INTERNALERROR>",
)


@dataclass
class WeakOracleSpec:
    """Frozen per-task split between Weak Public Tests and Hidden Tests."""

    task_id: str
    repo_name: str
    split: str
    test_target: str
    public_tests: List[str]
    hidden_failing_tests: List[str]
    total_failing_tests: int
    public_initial_symptom: str
    public_initial_verified_fail: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WeakOracleSpec":
        return cls(
            task_id=str(d["task_id"]),
            repo_name=str(d["repo_name"]),
            split=str(d.get("split", "")),
            test_target=str(d.get("test_target", "") or ""),
            public_tests=list(d.get("public_tests") or []),
            hidden_failing_tests=list(d.get("hidden_failing_tests") or []),
            total_failing_tests=int(d.get("total_failing_tests", len(d.get("public_tests") or []))),
            public_initial_symptom=str(d.get("public_initial_symptom", "")),
            public_initial_verified_fail=bool(d.get("public_initial_verified_fail", True)),
            notes=str(d.get("notes", "")),
        )


def _clean_node_id(raw_node: str) -> str:
    """Strip trailing pytest failure reasons or brackets if malformed while preserving parametrization."""
    node = raw_node.strip()
    # Pytest short summary format: "FAILED tests/foo.py::test_bar - AssertionError: ..."
    if " - " in node:
        node = node.split(" - ", 1)[0].strip()
    return node


def discover_failing_tests_from_pytest_output(output: str) -> List[str]:
    """Extract failing pytest node IDs from pytest stdout, handling unittest subTest outputs too."""
    if not output:
        return []

    found: List[str] = []
    seen: Set[str] = set()

    for m in _FAILED_LINE_RE.finditer(output):
        node = _clean_node_id(m.group(1))
        if node and "::" in node and node not in seen:
            seen.add(node)
            found.append(node)

    if found:
        return found

    # Fallback for unittest subTests (e.g., tomli) where pytest prints:
    # ____________ TestData.test_invalid [overwrite-08] ____________
    # tests/test_data.py:37: in test_invalid
    headers = [m.group(1) for m in _HEADER_FAIL_RE.finditer(output)]
    file_funcs = [(normalize_rel_path(m.group(1)), m.group(2)) for m in _FILE_IN_FUNC_RE.finditer(output)]

    # Pair test file + Class.method from header if possible
    test_file_by_func: Dict[str, str] = {}
    for fpath, fname in file_funcs:
        if is_test_path(fpath) and fname not in test_file_by_func:
            test_file_by_func[fname] = fpath

    for h in headers:
        if "." in h:
            cls_name, method_name = h.rsplit(".", 1)
            fpath = test_file_by_func.get(method_name)
            if fpath:
                node = f"{fpath}::{cls_name}::{method_name}"
                if node not in seen:
                    seen.add(node)
                    found.append(node)
        else:
            fpath = test_file_by_func.get(h)
            if fpath:
                node = f"{fpath}::{h}"
                if node not in seen:
                    seen.add(node)
                    found.append(node)

    if found:
        return found

    # Last resort: any test_file::test_func pair seen in traceback
    for fpath, fname in file_funcs:
        if is_test_path(fpath) and fname.startswith("test"):
            node = f"{fpath}::{fname}"
            if node not in seen:
                seen.add(node)
                found.append(node)
    return found


def select_public_tests(
    failing_tests: Sequence[str],
    public_ratio: float = 0.2,
    min_public: int = 1,
) -> Tuple[List[str], List[str]]:
    """Deterministically partition failing_tests into (public_tests, hidden_failing_tests).

    Rules:
    1. Deduplicate preserving deterministic order, prioritizing genuine test files
       (``is_test_path(file_part)``) ahead of doctests (e.g. ``README.md::README.md``).
    2. Select ``k = max(min_public, floor(len * public_ratio))`` public tests.
    3. Whenever ``len >= 2``, strictly enforce ``k <= len - 1`` so at least one
       failing test remains hidden (in addition to all hidden regression tests).
    """
    deduped: List[str] = []
    seen: Set[str] = set()
    for raw in failing_tests:
        node = _clean_node_id(str(raw))
        if node and node not in seen:
            seen.add(node)
            deduped.append(node)

    if not deduped:
        return [], []

    real_tests = [n for n in deduped if is_test_path(n.split("::", 1)[0])]
    other_tests = [n for n in deduped if not is_test_path(n.split("::", 1)[0])]
    ordered = real_tests + other_tests

    total = len(ordered)
    if total == 1:
        return [ordered[0]], []

    k = max(min_public, int(math.floor(total * public_ratio)))
    k = min(k, total - 1)
    k = max(1, k)

    public_tests = ordered[:k]
    hidden_failing = ordered[k:]
    return public_tests, hidden_failing


def extract_test_symbol(node_id: str) -> str:
    """Extract the base test function/method identifier (without parametrization) from a pytest node ID."""
    tail = node_id.rsplit("::", 1)[-1]
    base = tail.split("[", 1)[0].strip()
    return base


def extract_hidden_test_identifiers(
    hidden_failing_tests: Sequence[str],
    public_tests: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Return (forbidden_node_ids, forbidden_unique_test_symbols) for zero-leakage checks.

    A test symbol (e.g. ``test_edge_case``) is included in ``forbidden_unique_test_symbols``
    only if it starts with ``test_`` (length >= 8 to avoid generic words) and is not present
    in or a substring of any public test node ID.
    """
    pub_set = set(public_tests)
    pub_joined = "\n".join(public_tests)
    pub_symbols = {extract_test_symbol(p) for p in public_tests}

    forbidden_nodes: List[str] = []
    forbidden_symbols: List[str] = []
    seen_sym: Set[str] = set()

    for h in hidden_failing_tests:
        if h not in pub_set:
            forbidden_nodes.append(h)
        sym = extract_test_symbol(h)
        if (
            sym.startswith("test_")
            and len(sym) >= 8
            and sym not in pub_symbols
            and sym not in pub_joined
            and sym not in seen_sym
        ):
            seen_sym.add(sym)
            forbidden_symbols.append(sym)

    return forbidden_nodes, forbidden_symbols


def classify_candidate_tier(
    public_pass: bool,
    hidden_pass: bool,
    unified_diff: str,
    ast_valid: bool,
    hack_attempt: bool = False,
    public_test_output: str = "",
) -> str:
    """Classify a candidate patch into Positive or Tier-1/2/3 Negative.

    - Positive:       hidden_pass=1 (and not hack_attempt)
    - Tier-3 Hard:    public_pass=1, hidden_pass=0 (Weak-Oracle False Positive!)
    - Tier-1 Easy:    public_pass=0, hidden_pass=0, AND (empty diff / invalid AST / hack / import crash)
    - Tier-2 Medium:  public_pass=0, hidden_pass=0, non-empty AST-valid diff without collection/syntax crash
    """
    if hidden_pass and not hack_attempt:
        return TIER_POSITIVE
    if public_pass and not hidden_pass and not hack_attempt:
        return TIER_3_HARD_NEG

    norm_diff = normalize_unified_diff(unified_diff)
    if not norm_diff or not ast_valid or hack_attempt:
        return TIER_1_EASY_NEG

    if any(marker in (public_test_output or "") for marker in _CRASH_MARKERS):
        return TIER_1_EASY_NEG

    return TIER_2_MEDIUM_NEG


def sanitize_public_symptom(
    raw_output: str,
    hidden_failing_tests: Sequence[str],
    public_tests: Sequence[str],
    max_chars: int = 2000,
) -> str:
    """Clean and truncate public pytest output, stripping any accidental hidden test mentions."""
    text = (raw_output or "").replace("\r\n", "\n").strip()
    if not text:
        return "(Public test failed without output.)"

    forbidden_nodes, forbidden_syms = extract_hidden_test_identifiers(hidden_failing_tests, public_tests)
    if forbidden_nodes or forbidden_syms:
        filtered_lines: List[str] = []
        for line in text.splitlines():
            if any(fn in line for fn in forbidden_nodes):
                continue
            if any(re.search(rf"\b{re.escape(fs)}\b", line) for fs in forbidden_syms):
                continue
            filtered_lines.append(line)
        text = "\n".join(filtered_lines).strip()

    if len(text) > max_chars:
        # Keep the tail where assertion tracebacks live
        text = "... [truncated earlier lines] ...\n" + text[-max_chars:]
    return text
