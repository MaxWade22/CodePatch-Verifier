"""Diff parsing, pure-Python unified diff application, AST canonical clustering, and hunk context extraction."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from verifier.constants import EMPTY_CLUSTER_KEY

_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
_TRACEBACK_FILE_RE = re.compile(r"([A-Za-z0-9_./\\-]+\.py):(\d+):")


@dataclass(frozen=True)
class DiffHunk:
    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int


def normalize_rel_path(path: str) -> str:
    """Normalize a relative path to POSIX forward slashes without leading './'."""
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.rstrip("/") or "."


def is_test_path(rel_path: str) -> bool:
    """Return True if a relative path belongs to test files or test directories."""
    norm = normalize_rel_path(rel_path).lower()
    if norm == ".":
        return False
    parts = [p for p in norm.split("/") if p]
    if any(p in {"tests", "test"} for p in parts[:-1]):
        return True
    name = parts[-1]
    if name in {"tests", "test", "conftest.py"}:
        return True
    return name.startswith("test_") or name.endswith("_test.py")


def normalize_unified_diff(diff_text: str) -> str:
    """Normalize line endings and outer whitespace for consistent SHA-256 deduplication."""
    if not diff_text:
        return ""
    cleaned = diff_text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return cleaned


def diff_sha256(diff_text: str) -> str:
    """Compute SHA-256 hex digest of a normalized unified diff."""
    norm = normalize_unified_diff(diff_text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _strip_diff_prefix(path_token: str) -> str:
    tok = path_token.strip().split("\t", 1)[0].strip()
    if tok.startswith("a/") or tok.startswith("b/"):
        tok = tok[2:]
    return normalize_rel_path(tok)


def parse_diff_hunks(diff_text: str) -> List[DiffHunk]:
    """Parse file paths and line ranges of all hunks in a unified diff."""
    norm = normalize_unified_diff(diff_text)
    if not norm:
        return []

    hunks: List[DiffHunk] = []
    current_file: Optional[str] = None
    for line in norm.splitlines():
        if line.startswith("--- "):
            raw = line[4:].strip()
            if raw != "/dev/null":
                current_file = _strip_diff_prefix(raw)
        elif line.startswith("+++ "):
            raw = line[4:].strip()
            if raw != "/dev/null":
                current_file = _strip_diff_prefix(raw)
        elif line.startswith("@@ ") and current_file:
            m = _HUNK_RE.match(line)
            if m:
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                hunks.append(
                    DiffHunk(
                        file_path=current_file,
                        old_start=old_start,
                        old_count=old_count,
                        new_start=new_start,
                        new_count=new_count,
                    )
                )
    return hunks


def diff_stats(diff_text: str) -> Tuple[List[str], int, int]:
    """Return (sorted modified files, added_lines, removed_lines) from unified diff."""
    norm = normalize_unified_diff(diff_text)
    if not norm:
        return [], 0, 0
    files: List[str] = []
    seen = set()
    added = 0
    removed = 0
    for line in norm.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip()
            if raw != "/dev/null":
                p = _strip_diff_prefix(raw)
                if p not in seen:
                    seen.add(p)
                    files.append(p)
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return sorted(files), added, removed


def apply_unified_diff_to_texts(
    baseline_files: Dict[str, str],
    diff_text: str,
) -> Tuple[bool, Dict[str, str], str]:
    """Apply a standard unified diff purely in Python against an in-memory file map.

    Returns ``(ok, updated_modified_files, error_msg)`` where ``updated_modified_files``
    contains only the files touched by the diff with their post-patch text.
    """
    norm = normalize_unified_diff(diff_text)
    if not norm:
        return True, {}, ""

    lines = norm.splitlines()
    i = 0
    n = len(lines)
    updated: Dict[str, str] = {}

    while i < n:
        line = lines[i]
        if not line.startswith("--- "):
            i += 1
            continue

        old_raw = line[4:].strip()
        if i + 1 >= n or not lines[i + 1].startswith("+++ "):
            return False, {}, f"Malformed diff header at line {i + 1}: missing +++"
        new_raw = lines[i + 1][4:].strip()
        i += 2

        old_path = None if old_raw == "/dev/null" else _strip_diff_prefix(old_raw)
        new_path = None if new_raw == "/dev/null" else _strip_diff_prefix(new_raw)
        target_path = new_path or old_path
        if not target_path:
            return False, {}, "Diff header has /dev/null for both old and new paths"

        if old_path is None:
            orig_lines: List[str] = []
            had_trailing_nl = True
        else:
            if old_path in updated:
                orig_text = updated[old_path]
            elif old_path in baseline_files:
                orig_text = baseline_files[old_path]
            else:
                return False, {}, f"Baseline file missing for diff: {old_path}"
            orig_norm = orig_text.replace("\r\n", "\n").replace("\r", "\n")
            had_trailing_nl = orig_norm.endswith("\n") or orig_norm == ""
            orig_lines = orig_norm.splitlines()

        out_lines: List[str] = []
        src_idx = 0  # 0-based index into orig_lines

        while i < n and not lines[i].startswith("--- "):
            if lines[i].startswith("diff --git "):
                i += 1
                continue
            if not lines[i].startswith("@@ "):
                i += 1
                continue

            m = _HUNK_RE.match(lines[i])
            if not m:
                return False, {}, f"Malformed hunk header: {lines[i]}"
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            i += 1

            # Collect hunk body lines
            hunk_body: List[str] = []
            new_no_nl = False
            while i < n and not lines[i].startswith("@@ ") and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                hl = lines[i]
                if hl.startswith("\\ No newline at end of file"):
                    if hunk_body and hunk_body[-1].startswith("+"):
                        new_no_nl = True
                    i += 1
                    continue
                if hl == "" and i + 1 < n and (lines[i + 1].startswith("--- ") or lines[i + 1].startswith("diff --git ")):
                    i += 1
                    break
                hunk_body.append(hl)
                i += 1

            # Extract expected old lines from hunk for verification / small offset tolerance
            expected_old = [
                (hl[1:] if hl.startswith((" ", "-")) else hl)
                for hl in hunk_body
                if not hl.startswith("+")
            ]

            target_idx = max(0, old_start - 1) if old_count > 0 else min(len(orig_lines), old_start)
            # Verify match at target_idx; allow tiny +/- 2 line shift if exact match fails
            matched_idx: Optional[int] = None
            if expected_old:
                for delta in (0, -1, 1, -2, 2):
                    cand = target_idx + delta
                    if cand >= src_idx and cand + len(expected_old) <= len(orig_lines):
                        if orig_lines[cand : cand + len(expected_old)] == expected_old:
                            matched_idx = cand
                            break
                if matched_idx is None:
                    return False, {}, f"Hunk context mismatch in {target_path} near line {old_start}"
            else:
                matched_idx = max(src_idx, target_idx)

            out_lines.extend(orig_lines[src_idx:matched_idx])
            cur = matched_idx
            for hl in hunk_body:
                if hl.startswith(" "):
                    out_lines.append(orig_lines[cur])
                    cur += 1
                elif hl.startswith("-"):
                    cur += 1
                elif hl.startswith("+"):
                    out_lines.append(hl[1:])
                else:
                    # Treat bare line as context if exact match
                    if cur < len(orig_lines) and orig_lines[cur] == hl:
                        out_lines.append(orig_lines[cur])
                        cur += 1
                    else:
                        return False, {}, f"Unexpected hunk line in {target_path}: {hl[:80]!r}"
            src_idx = cur
            if new_no_nl:
                had_trailing_nl = False

        out_lines.extend(orig_lines[src_idx:])
        rebuilt = "\n".join(out_lines)
        if out_lines and had_trailing_nl:
            rebuilt += "\n"
        updated[target_path] = rebuilt

    return True, updated, ""


def canonicalize_whitespace_diff(diff_text: str) -> str:
    """Fallback diff canonicalization stripping line-number headers and collapsing whitespace."""
    norm = normalize_unified_diff(diff_text)
    if not norm:
        return ""
    kept: List[str] = []
    for line in norm.splitlines():
        if line.startswith(("+++ ", "--- ")):
            kept.append(line.split("\t", 1)[0].strip())
        elif line.startswith("@@ "):
            continue
        elif line.startswith(("+", "-")):
            body = line[1:].strip()
            if not body or body.startswith("#"):
                continue
            kept.append(line[0] + " ".join(body.split()))
    return "\n".join(kept)


def compute_canonical_cluster_id(
    diff_text: str,
    modified_sources: Optional[Dict[str, str]] = None,
) -> str:
    """Compute a semantic/syntactic equivalence cluster ID for Maj@N and Hybrid Weighted Voting.

    Priority:
    1. Empty diff -> ``EMPTY_CLUSTER_KEY``.
    2. If ``modified_sources`` are provided and all modified Python files parse cleanly,
       hash the AST dumps (``ast.dump(tree, include_attributes=False)``), making clustering
       invariant to comments, blank lines, formatting, and redundant parentheses.
    3. Otherwise fall back to whitespace/comment-stripped unified diff hash.
    """
    norm = normalize_unified_diff(diff_text)
    if not norm:
        return EMPTY_CLUSTER_KEY

    if modified_sources:
        ast_parts: List[str] = []
        all_ast_ok = True
        for rel_path in sorted(modified_sources.keys()):
            src = modified_sources[rel_path]
            if rel_path.endswith(".py"):
                try:
                    tree = ast.parse(src, filename=rel_path)
                    ast_parts.append(f"PY:{rel_path}:{ast.dump(tree, include_attributes=False)}")
                except SyntaxError:
                    all_ast_ok = False
                    break
            else:
                ast_parts.append(f"TXT:{rel_path}:{src.strip()}")
        if all_ast_ok and ast_parts:
            payload = "\n".join(ast_parts)
            return "ast_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    canon = canonicalize_whitespace_diff(norm)
    if not canon:
        return "ws_" + diff_sha256(norm)[:16]
    return "ws_" + hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def _merge_line_windows(windows: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not windows:
        return []
    ordered = sorted(windows)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def extract_hunk_context(
    baseline_sources: Dict[str, str],
    diff_text: str,
    context_radius: int = 40,
    max_total_chars: int = 6000,
    fallback_symptom: str = "",
) -> str:
    """Extract +/- context_radius lines of pre-patch source code around every modified hunk.

    Never reads or returns test file contents. When ``diff_text`` is empty, attempts to
    locate a non-test source file:lineno mentioned in ``fallback_symptom`` (public symptom only).
    """
    hunks = parse_diff_hunks(diff_text)
    windows_by_file: Dict[str, List[Tuple[int, int]]] = {}

    for h in hunks:
        if is_test_path(h.file_path):
            continue
        if h.file_path not in baseline_sources:
            continue
        start = max(1, h.old_start - context_radius)
        end = h.old_start + max(1, h.old_count) + context_radius
        windows_by_file.setdefault(h.file_path, []).append((start, end))

    if not windows_by_file and fallback_symptom:
        for m in _TRACEBACK_FILE_RE.finditer(fallback_symptom):
            raw_p = normalize_rel_path(m.group(1))
            lineno = int(m.group(2))
            if is_test_path(raw_p):
                continue
            matched_key = None
            if raw_p in baseline_sources:
                matched_key = raw_p
            else:
                for k in baseline_sources:
                    if raw_p.endswith("/" + k) or k.endswith("/" + raw_p):
                        matched_key = k
                        break
            if matched_key:
                start = max(1, lineno - context_radius)
                end = lineno + context_radius
                windows_by_file.setdefault(matched_key, []).append((start, end))
                break

    if not windows_by_file:
        return "(No modified source file context available.)"

    sections: List[str] = []
    total_chars = 0
    for rel_path in sorted(windows_by_file.keys()):
        lines = baseline_sources[rel_path].replace("\r\n", "\n").splitlines()
        total_lines = len(lines)
        merged = _merge_line_windows(windows_by_file[rel_path])
        for ws, we in merged:
            s = max(1, ws)
            e = min(total_lines, we)
            if s > e:
                continue
            block_lines = [f"### File: {rel_path} (lines {s}-{e} of {total_lines})"]
            for ln in range(s, e + 1):
                block_lines.append(f"{ln:4d} | {lines[ln - 1]}")
            block = "\n".join(block_lines)
            if total_chars + len(block) > max_total_chars:
                remaining = max(0, max_total_chars - total_chars)
                if remaining > 120:
                    sections.append(block[:remaining].rstrip() + "\n... [context truncated]")
                return "\n\n".join(sections)
            sections.append(block)
            total_chars += len(block) + 2

    return "\n\n".join(sections) if sections else "(No modified source file context available.)"
