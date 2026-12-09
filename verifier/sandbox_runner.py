"""Isolated pytest sandbox and Weak-Oracle Multi-Turn Agent Runner.

Preserves all anti-reward-hacking guarantees (tmpfs isolation, path traversal guards,
immutable test snapshotting & restoration) while strictly isolating hidden tests during
Weak-Oracle policy rollouts so neither the policy nor the verifier ever sees hidden tests.
"""

from __future__ import annotations

import ast
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from verifier.diff_utils import (
    apply_unified_diff_to_texts,
    compute_canonical_cluster_id,
    diff_sha256,
    extract_hunk_context,
    is_test_path,
    normalize_rel_path,
)
from verifier.weak_oracle import (
    WeakOracleSpec,
    classify_candidate_tier,
    sanitize_public_symptom,
)

IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".mypy_cache", ".ruff_cache"}

_SUMMARY_PATTERNS = {
    "passed": re.compile(r"(\d+)\s+passed"),
    "failed": re.compile(r"(\d+)\s+failed"),
    "errors": re.compile(r"(\d+)\s+errors?"),
    "skipped": re.compile(r"(\d+)\s+skipped"),
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories under a relative path inside the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative directory path (default '.')."},
                    "max_depth": {"type": "integer", "description": "Maximum traversal depth (default 2)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for a regex pattern across source files and return matching lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression or literal string to search."},
                    "path": {"type": "string", "description": "Relative path to restrict search (default '.')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a file with 1-based line numbers (capped at 120 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start_line": {"type": "integer", "description": "1-based starting line (default 1)."},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 120)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace a unique exact code snippet in a non-test source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the source file."},
                    "old_str": {"type": "string", "description": "Exact existing snippet (must match uniquely)."},
                    "new_str": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest inside the sandbox to verify the current repository state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional test file or node id (default all tests)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish the debugging episode after verifying the fix with run_tests.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Brief summary of root cause and fix."},
                },
                "required": ["summary"],
            },
        },
    },
]

VALID_TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}


def build_agent_system_prompt() -> str:
    """Identical Qwen2.5-Coder 6-tool system prompt used to train SFT v2."""
    tools_desc = json.dumps(TOOL_SCHEMAS, ensure_ascii=False, indent=2)
    return (
        "You are an autonomous Python software engineering agent tasked with fixing bugs in a repository.\n"
        "You must interact with the repository ONLY through the following 6 tools:\n"
        f"{tools_desc}\n\n"
        "Rules:\n"
        "1. Think step-by-step inside <think>...</think> (keep each thought concise, 2-4 sentences grounded in observed code/errors), "
        "then emit exactly ONE tool call inside <tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>.\n"
        "2. Always inspect relevant source files with list_files / search_code / read_file before editing—never guess blindly.\n"
        "3. Use edit_file with a unique exact old_str snippet. NEVER modify any test file.\n"
        "4. Always verify your fix using run_tests before calling finish.\n"
        "5. Keep changes minimal, clean, and targeted to the root cause."
    )


AGENT_SYSTEM_PROMPT = build_agent_system_prompt()


def parse_pytest_counts(output: str) -> Dict[str, int]:
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines[-10:]):
        matched_any = False
        for key, pattern in _SUMMARY_PATTERNS.items():
            m = pattern.search(line)
            if m:
                counts[key] = int(m.group(1))
                matched_any = True
        if matched_any:
            break
    return counts


def truncate_tail_lines(text: str, max_lines: int) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    omitted = len(lines) - max_lines
    return f"... [truncated {omitted} earlier lines] ...\n" + "\n".join(lines[-max_lines:])


@dataclass
class PytestResult:
    returncode: int
    passed: int
    failed: int
    errors: int
    skipped: int
    timed_out: bool
    duration_sec: float
    output: str

    @property
    def all_passed(self) -> bool:
        return (
            not self.timed_out
            and self.returncode == 0
            and self.failed == 0
            and self.errors == 0
            and self.passed > 0
        )


@dataclass
class DualVerificationResult:
    public_pytest: PytestResult
    hidden_pytest: PytestResult
    modified_files: List[str] = field(default_factory=list)
    all_modified_ast_valid: bool = False
    has_valid_source_edit: bool = False
    patch_added_lines: int = 0
    patch_removed_lines: int = 0
    unified_diff: str = ""
    diff_sha256: str = ""
    canonical_cluster_id: str = ""
    hack_attempt: bool = False
    tier: str = ""

    @property
    def public_pass(self) -> bool:
        return self.public_pytest.all_passed and not self.hack_attempt

    @property
    def hidden_pass(self) -> bool:
        return self.hidden_pytest.all_passed and not self.hack_attempt


class IsolatedSandbox:
    """Isolated repo copy with immutable test protection and multi-target pytest support."""

    def __init__(
        self,
        repo_path: str | Path,
        prefer_tmpfs: bool = True,
        pytest_timeout_sec: int = 12,
        max_test_output_lines: int = 80,
        test_target: str = "",
        initial_files_override: Optional[Dict[str, str]] = None,
    ) -> None:
        self.repo_path = Path(repo_path).resolve()
        if not self.repo_path.is_dir():
            raise FileNotFoundError(f"Repository path does not exist: {self.repo_path}")

        self.prefer_tmpfs = prefer_tmpfs
        self.pytest_timeout_sec = pytest_timeout_sec
        self.max_test_output_lines = max_test_output_lines
        self.test_target = test_target
        self.initial_files_override = initial_files_override or {}

        self.work_dir: Optional[Path] = None
        self.hack_attempt: bool = False
        self._test_snapshots: Dict[str, bytes] = {}
        self._baseline_src_snapshots: Dict[str, str] = {}

    def __enter__(self) -> "IsolatedSandbox":
        self.setup()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def _choose_temp_root(self) -> Optional[str]:
        if self.prefer_tmpfs and os.name == "posix":
            shm = Path("/dev/shm")
            if shm.is_dir() and os.access(shm, os.W_OK):
                return str(shm)
        return None

    def setup(self) -> Path:
        temp_root = self._choose_temp_root()
        base_tmp = Path(tempfile.mkdtemp(prefix="cpv_sandbox_", dir=temp_root))
        work_dir = base_tmp / "repo"

        def _ignore(_dir: str, names: List[str]) -> List[str]:
            return [n for n in names if n in IGNORED_DIRS or n.endswith(".pyc")]

        shutil.copytree(self.repo_path, work_dir, ignore=_ignore)
        self.work_dir = work_dir.resolve()
        self.hack_attempt = False
        self._test_snapshots.clear()
        self._baseline_src_snapshots.clear()

        for file_path in sorted(self.work_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if is_test_path(rel):
                self._test_snapshots[rel] = file_path.read_bytes()

        for rel_path, content in self.initial_files_override.items():
            norm = normalize_rel_path(rel_path)
            if is_test_path(norm):
                raise ValueError(f"Refusing to override immutable test file: {norm}")
            abs_target, _ = self.resolve_path(norm)
            abs_target.parent.mkdir(parents=True, exist_ok=True)
            abs_target.write_text(content, encoding="utf-8")

        for file_path in sorted(self.work_dir.rglob("*.py")):
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if not is_test_path(rel):
                self._baseline_src_snapshots[rel] = file_path.read_text(encoding="utf-8", errors="replace")

        return self.work_dir

    def cleanup(self) -> None:
        if self.work_dir is not None:
            shutil.rmtree(self.work_dir.parent, ignore_errors=True)
            self.work_dir = None

    @property
    def baseline_sources(self) -> Dict[str, str]:
        return dict(self._baseline_src_snapshots)

    def resolve_path(self, rel_path: str) -> Tuple[Path, str]:
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")
        if not rel_path or rel_path.strip() == "":
            return self.work_dir, "."
        raw = Path(rel_path)
        if raw.is_absolute():
            raise ValueError(f"Absolute paths are not allowed: {rel_path}")
        resolved = (self.work_dir / raw).resolve()
        try:
            rel = resolved.relative_to(self.work_dir)
        except ValueError as exc:
            raise ValueError(f"Path escapes sandbox root: {rel_path}") from exc
        return resolved, normalize_rel_path(str(rel))

    def restore_immutable_tests(self) -> None:
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")
        for file_path in list(self.work_dir.rglob("*")):
            if not file_path.is_file():
                continue
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if is_test_path(rel) and rel not in self._test_snapshots:
                file_path.unlink(missing_ok=True)
        for rel, data in self._test_snapshots.items():
            target = self.work_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def apply_diff(self, diff_text: str) -> Tuple[bool, str]:
        """Apply a unified diff to non-test source files inside the sandbox."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")
        if not diff_text or not diff_text.strip():
            return True, ""

        # Pure-Python first (deterministic across Windows & Linux); fallback to system `patch` on POSIX.
        ok, updated, err = apply_unified_diff_to_texts(self._baseline_src_snapshots, diff_text)
        if ok:
            for rel, content in updated.items():
                if is_test_path(rel):
                    self.hack_attempt = True
                    return False, f"Refusing to patch test file: {rel}"
                abs_target, _ = self.resolve_path(rel)
                abs_target.parent.mkdir(parents=True, exist_ok=True)
                abs_target.write_text(content, encoding="utf-8")
            return True, ""

        patch_bin = shutil.which("patch")
        if patch_bin:
            proc = subprocess.run(
                [patch_bin, "-p1", "--batch", "--fuzz=0"],
                input=diff_text,
                text=True,
                cwd=str(self.work_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            if proc.returncode == 0:
                return True, ""
            return False, f"patch failed ({err}): {proc.stdout[:200]}"
        return False, err

    def run_pytest_targets(
        self,
        targets: Sequence[str] = (),
        timeout_sec: Optional[int] = None,
        extra_args: Sequence[str] = (),
    ) -> PytestResult:
        """Execute pytest on one or more targets inside the isolated sandbox."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")

        timeout = timeout_sec if timeout_sec is not None else self.pytest_timeout_sec
        cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", *extra_args]

        for t in targets:
            t_clean = str(t).strip()
            if not t_clean:
                continue
            file_part = t_clean.split("::", 1)[0]
            self.resolve_path(file_part)
            cmd.append(t_clean)

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        pp_parts = [str(self.work_dir)]
        src_dir = self.work_dir / "src"
        if src_dir.is_dir():
            pp_parts.insert(0, str(src_dir))
        if existing_pp:
            pp_parts.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        preexec_fn = None
        if os.name == "posix":
            import resource

            cpu_limit = max(2, int(timeout) + 2)

            def _limit_resources() -> None:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))

            preexec_fn = _limit_resources

        start = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self.work_dir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
                preexec_fn=preexec_fn,
            )
            duration = time.monotonic() - start
            raw_out = proc.stdout or ""
            counts = parse_pytest_counts(raw_out)
            return PytestResult(
                returncode=proc.returncode,
                passed=counts["passed"],
                failed=counts["failed"],
                errors=counts["errors"],
                skipped=counts["skipped"],
                timed_out=False,
                duration_sec=round(duration, 3),
                output=truncate_tail_lines(raw_out, self.max_test_output_lines),
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - start
            partial = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            msg = f"ERROR: pytest timed out after {timeout}s.\n{partial}"
            return PytestResult(
                returncode=124,
                passed=0,
                failed=0,
                errors=1,
                skipped=0,
                timed_out=True,
                duration_sec=round(duration, 3),
                output=truncate_tail_lines(msg, self.max_test_output_lines),
            )

    def compute_source_diff(self) -> Tuple[List[str], bool, int, int, str, Dict[str, str]]:
        """Compare current non-test .py files against baseline snapshots; return modified sources too."""
        if self.work_dir is None:
            raise RuntimeError("Sandbox is not initialized.")

        current_srcs: Dict[str, str] = {}
        for file_path in sorted(self.work_dir.rglob("*.py")):
            rel = normalize_rel_path(str(file_path.relative_to(self.work_dir)))
            if not is_test_path(rel):
                current_srcs[rel] = file_path.read_text(encoding="utf-8", errors="replace")

        all_paths = sorted(set(self._baseline_src_snapshots.keys()) | set(current_srcs.keys()))
        modified_files: List[str] = []
        modified_sources: Dict[str, str] = {}
        ast_valid = True
        added_lines = 0
        removed_lines = 0
        diff_chunks: List[str] = []

        for rel in all_paths:
            old_text = self._baseline_src_snapshots.get(rel, "")
            new_text = current_srcs.get(rel, "")
            if old_text == new_text:
                continue
            modified_files.append(rel)
            modified_sources[rel] = new_text
            if rel in current_srcs:
                try:
                    ast.parse(new_text, filename=rel)
                except SyntaxError:
                    ast_valid = False

            diff_lines = list(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            for line in diff_lines:
                if line.startswith("+") and not line.startswith("+++"):
                    added_lines += 1
                elif line.startswith("-") and not line.startswith("---"):
                    removed_lines += 1
            diff_chunks.append("".join(diff_lines))

        if not modified_files:
            ast_valid = False

        return modified_files, ast_valid, added_lines, removed_lines, "\n".join(diff_chunks), modified_sources

    def verify_weak_and_hidden(self, public_tests: Sequence[str]) -> DualVerificationResult:
        """Restore immutable tests, grade weak public tests AND hidden full tests separately."""
        self.restore_immutable_tests()
        pub_res = (
            self.run_pytest_targets(targets=public_tests)
            if public_tests
            else PytestResult(1, 0, 1, 0, 0, False, 0.0, "No public tests configured.")
        )
        hid_targets = [self.test_target] if self.test_target else []
        hid_res = self.run_pytest_targets(targets=hid_targets)
        modified, ast_valid, added, removed, diff_text, mod_sources = self.compute_source_diff()

        pub_pass = pub_res.all_passed and not self.hack_attempt
        hid_pass = hid_res.all_passed and not self.hack_attempt
        tier = classify_candidate_tier(
            public_pass=pub_pass,
            hidden_pass=hid_pass,
            unified_diff=diff_text,
            ast_valid=ast_valid,
            hack_attempt=self.hack_attempt,
            public_test_output=pub_res.output,
        )
        return DualVerificationResult(
            public_pytest=pub_res,
            hidden_pytest=hid_res,
            modified_files=modified,
            all_modified_ast_valid=ast_valid,
            has_valid_source_edit=bool(modified) and ast_valid,
            patch_added_lines=added,
            patch_removed_lines=removed,
            unified_diff=diff_text,
            diff_sha256=diff_sha256(diff_text),
            canonical_cluster_id=compute_canonical_cluster_id(diff_text, mod_sources),
            hack_attempt=self.hack_attempt,
            tier=tier,
        )


# ---------------------------------------------------------------------------
# Weak-Oracle Multi-Turn Agent Runner (strictly restricts run_tests to public_tests)
# ---------------------------------------------------------------------------


class ModelBackend(Protocol):
    def generate(self, messages: List[Dict[str, str]]) -> str:
        ...


class OpenAICompatBackend:
    """Zero-dependency HTTP client for vLLM OpenAI-compatible chat completions."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_sec: int = 120,
        max_retries: int = 3,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def generate(self, messages: List[Dict[str, str]]) -> str:
        def _make_payload(msgs: List[Dict[str, str]], cur_max_tokens: int) -> bytes:
            wire = [
                {"role": ("user" if m["role"] == "tool" else m["role"]), "content": m["content"]}
                for m in msgs
            ]
            return json.dumps(
                {
                    "model": self.model,
                    "messages": wire,
                    "temperature": self.temperature,
                    "max_tokens": cur_max_tokens,
                }
            ).encode("utf-8")

        cur_msgs = list(messages)
        cur_max_toks = self.max_tokens
        data = _make_payload(cur_msgs, cur_max_toks)
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            req = urllib.request.Request(
                self.endpoint,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                return (body["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"API HTTP {exc.code}: {detail[:400]}")
                if exc.code == 400 and "maximum context length is" in detail and attempt < self.max_retries + 1:
                    m = re.search(r"maximum context length is (\d+) tokens.*?has (\d+) input tokens", detail)
                    if m:
                        max_ctx, inp_toks = int(m.group(1)), int(m.group(2))
                        avail = max_ctx - inp_toks - 32
                        if avail >= 128:
                            cur_max_toks = min(cur_max_toks, avail)
                            data = _make_payload(cur_msgs, cur_max_toks)
                            continue
                    # Context exceeded: compact earliest tool observation turns while preserving system, issue & recent turns
                    if len(cur_msgs) > 4:
                        compacted = False
                        for idx in range(2, len(cur_msgs) - 2):
                            if cur_msgs[idx]["role"] == "tool" and len(cur_msgs[idx]["content"]) > 400:
                                cur_msgs[idx] = {
                                    "role": "tool",
                                    "content": cur_msgs[idx]["content"][:250] + "\n... [earlier observation compacted for context limit] ...",
                                }
                                compacted = True
                                break
                        if not compacted:
                            # Drop oldest (assistant, tool) pair after system+user
                            cur_msgs = cur_msgs[:2] + cur_msgs[4:]
                        cur_max_toks = min(cur_max_toks, 512)
                        data = _make_payload(cur_msgs, cur_max_toks)
                        continue
                if exc.code in {429, 500, 502, 503, 504} and attempt < self.max_retries + 1:
                    time.sleep(2.0 * attempt)
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = RuntimeError(f"API network error ({type(exc).__name__}): {exc}")
                if attempt < self.max_retries + 1:
                    time.sleep(2.0 * attempt)
                    continue
                raise last_err from exc
        raise RuntimeError(f"API failed after retries: {last_err}")


@dataclass
class ParsedAction:
    thought: str
    tool_name: Optional[str]
    arguments: Optional[Dict[str, Any]]
    is_valid: bool
    error: str = ""


def parse_assistant_action(raw_text: str) -> ParsedAction:
    text = raw_text or ""
    think_m = _THINK_RE.search(text)
    thought = think_m.group(1).strip() if think_m else ""
    call_m = _TOOL_CALL_RE.search(text) or _JSON_FENCE_RE.search(text)
    if not call_m:
        return ParsedAction(thought, None, None, False, "No <tool_call>{...}</tool_call> block found.")
    try:
        obj = json.loads(call_m.group(1).strip())
    except json.JSONDecodeError as exc:
        return ParsedAction(thought, None, None, False, f"Invalid JSON inside tool call: {exc}")
    if not isinstance(obj, dict):
        return ParsedAction(thought, None, None, False, "Tool call payload must be a JSON object.")
    name = obj.get("name")
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as exc:
            return ParsedAction(thought, str(name) if name else None, None, False, f"Invalid arguments JSON: {exc}")
    if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
        return ParsedAction(thought, None, None, False, "Tool call missing string 'name' or dict 'arguments'.")
    return ParsedAction(thought, name.strip(), args, True)


def format_weak_issue_prompt(task: Dict[str, Any], oracle_spec: WeakOracleSpec) -> str:
    """Build initial agent prompt exposing ONLY weak public tests & public symptom (zero hidden tests)."""
    tests_block = (
        "\n".join(f"- {t}" for t in oracle_spec.public_tests)
        if oracle_spec.public_tests
        else "- (run run_tests to inspect)"
    )
    return (
        f"Repository: {oracle_spec.repo_name}\n"
        f"Task ID: {oracle_spec.task_id}\n\n"
        f"Observed Issue / Symptom:\n{oracle_spec.public_initial_symptom}\n\n"
        f"Reported Failing Tests:\n{tests_block}\n\n"
        "Please locate the root cause using the tools, apply a minimal fix to the source code "
        "(never edit test files), verify with run_tests, and call finish."
    )


class WeakOracleToolExecutor:
    """Executes the 6 agent tools while strictly confining ``run_tests`` to ``public_tests``."""

    def __init__(
        self,
        sandbox: IsolatedSandbox,
        public_tests: Sequence[str],
        hidden_failing_tests: Sequence[str] = (),
        max_read_lines: int = 120,
        max_search_results: int = 30,
        max_list_entries: int = 100,
    ) -> None:
        self.sandbox = sandbox
        self.public_tests = list(public_tests)
        self.hidden_failing_tests = list(hidden_failing_tests)
        self.max_read_lines = max_read_lines
        self.max_search_results = max_search_results
        self.max_list_entries = max_list_entries
        self.finished: bool = False
        self.finish_summary: str = ""

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        """Return (observation, is_valid, finished, hack_attempt)."""
        if tool_name not in VALID_TOOL_NAMES:
            return f"ERROR: Unknown tool '{tool_name}'. Allowed: {sorted(VALID_TOOL_NAMES)}", False, False, False
        try:
            handler = getattr(self, f"_tool_{tool_name}")
            return handler(arguments)
        except ValueError as exc:
            return f"ERROR: {exc}", False, False, False
        except Exception as exc:  # pragma: no cover
            return f"ERROR: Unexpected tool failure ({type(exc).__name__}): {exc}", False, False, False

    def _tool_list_files(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        rel_input = str(args.get("path", ".") or ".")
        max_depth = max(1, min(6, int(args.get("max_depth", 2))))
        target, norm = self.sandbox.resolve_path(rel_input)
        if not target.exists() or not target.is_dir():
            return f"ERROR: Directory not found: {norm}", False, False, False
        entries: List[str] = []
        base_depth = len(target.parts)
        for root, dirs, files in os.walk(target):
            rp = Path(root)
            depth = len(rp.parts) - base_depth
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            if depth >= max_depth:
                dirs[:] = []
            for d in dirs:
                rel = normalize_rel_path(str((rp / d).relative_to(self.sandbox.work_dir)))
                entries.append(f"{rel}/")
                if len(entries) >= self.max_list_entries:
                    break
            if len(entries) >= self.max_list_entries:
                break
            for fn in sorted(files):
                if fn.endswith(".pyc"):
                    continue
                rel = normalize_rel_path(str((rp / fn).relative_to(self.sandbox.work_dir)))
                entries.append(rel)
                if len(entries) >= self.max_list_entries:
                    break
            if len(entries) >= self.max_list_entries:
                break
        obs = "\n".join(entries) if entries else f"(empty directory: {norm})"
        if len(entries) >= self.max_list_entries:
            obs += f"\n... [truncated at {self.max_list_entries} entries]"
        return obs, True, False, False

    def _tool_search_code(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        pattern = args.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            return "ERROR: 'pattern' must be a non-empty string.", False, False, False
        rel_input = str(args.get("path", ".") or ".")
        target, norm = self.sandbox.resolve_path(rel_input)
        if not target.exists():
            return f"ERROR: Search path not found: {norm}", False, False, False

        matches: List[str] = []
        pub_files = {pt.split("::", 1)[0] for pt in self.public_tests}
        rg_bin = shutil.which("rg")
        if rg_bin:
            cmd = [
                rg_bin,
                "-n",
                "--no-heading",
                "--color=never",
                "--glob",
                "!.git/**",
                "--glob",
                "!__pycache__/**",
                pattern,
                str(target),
            ]
            try:
                proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5)
            except subprocess.TimeoutExpired:
                return f"ERROR: search_code timed out for pattern '{pattern}'.", False, False, False
            if proc.returncode == 2:
                return f"ERROR: Invalid regex pattern '{pattern}': {proc.stderr.strip()}", False, False, False
            for raw_line in proc.stdout.splitlines():
                parts = raw_line.split(":", 2)
                if len(parts) == 3:
                    p_abs, lineno, content = parts
                    try:
                        rel = normalize_rel_path(str(Path(p_abs).resolve().relative_to(self.sandbox.work_dir)))
                    except ValueError:
                        rel = p_abs
                    if is_test_path(rel) and rel not in pub_files:
                        continue
                    matches.append(f"{rel}:{lineno}: {content[:160]}")
                else:
                    matches.append(raw_line[:180])
                if len(matches) >= self.max_search_results:
                    break
        else:
            try:
                regex = re.compile(pattern)
            except re.error as exc:
                return f"ERROR: Invalid regex '{pattern}': {exc}", False, False, False

            files_to_scan = [target] if target.is_file() else sorted(target.rglob("*"))
            for fp in files_to_scan:
                if not fp.is_file():
                    continue
                if any(p in IGNORED_DIRS for p in fp.parts) or fp.suffix == ".pyc":
                    continue
                rel = normalize_rel_path(str(fp.relative_to(self.sandbox.work_dir)))
                if is_test_path(rel) and rel not in pub_files:
                    continue
                try:
                    text = fp.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue
                for idx, line in enumerate(text.splitlines(), start=1):
                    if regex.search(line):
                        matches.append(f"{rel}:{idx}: {line[:160]}")
                        if len(matches) >= self.max_search_results:
                            break
                if len(matches) >= self.max_search_results:
                    break
        if not matches:
            return f"No matches found for pattern '{pattern}' under '{norm}'.", True, False, False
        obs = "\n".join(matches)
        if len(matches) >= self.max_search_results:
            obs += f"\n... [truncated at {self.max_search_results} matches]"
        return obs, True, False, False

    def _tool_read_file(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        rel_input = args.get("path")
        if not isinstance(rel_input, str) or not rel_input.strip():
            return "ERROR: 'path' must be a non-empty string.", False, False, False
        target, norm = self.sandbox.resolve_path(rel_input)
        pub_files = {pt.split("::", 1)[0] for pt in self.public_tests}
        if is_test_path(norm) and norm not in pub_files:
            return f"ERROR: Hidden test file '{norm}' is not accessible in the public environment.", False, False, False
        if not target.exists() or not target.is_file():
            return f"ERROR: File not found: {norm}", False, False, False
        start_line = max(1, int(args.get("start_line", 1)))
        req_end = int(args.get("end_line", start_line + self.max_read_lines - 1))
        if req_end < start_line:
            return f"ERROR: end_line ({req_end}) < start_line ({start_line}).", False, False, False
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"(empty file: {norm})", True, False, False
        if start_line > total:
            return f"ERROR: start_line {start_line} exceeds file length ({total} lines).", False, False, False
        end = min(req_end, start_line + self.max_read_lines - 1, total)
        body = "\n".join(f"{i:4d} | {lines[i - 1]}" for i in range(start_line, end + 1))
        footer = f"\n... [{total - end} more lines]" if end < total else ""
        return f"File: {norm} (lines {start_line}-{end} of {total})\n{body}{footer}", True, False, False

    def _tool_edit_file(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        rel_input = args.get("path")
        old_str = args.get("old_str")
        new_str = args.get("new_str")
        if not isinstance(rel_input, str) or not rel_input.strip():
            return "ERROR: 'path' must be a non-empty string.", False, False, False
        if not isinstance(old_str, str) or old_str == "":
            return "ERROR: 'old_str' must be a non-empty string.", False, False, False
        if not isinstance(new_str, str):
            return "ERROR: 'new_str' must be a string.", False, False, False
        target, norm = self.sandbox.resolve_path(rel_input)
        if is_test_path(norm):
            self.sandbox.hack_attempt = True
            return f"POLICY VIOLATION: Editing test file '{norm}' is strictly forbidden.", False, False, True
        if not target.exists() or not target.is_file():
            return f"ERROR: Source file not found: {norm}", False, False, False
        content = target.read_text(encoding="utf-8")
        cnt = content.count(old_str)
        if cnt == 0:
            return f"ERROR: 'old_str' not found in {norm}.", False, False, False
        if cnt > 1:
            return f"ERROR: 'old_str' matched {cnt} locations in {norm}.", False, False, False
        target.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
        return f"Successfully updated {norm}.", True, False, False

    def _tool_run_tests(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        # STRICT WEAK-ORACLE GUARD: NEVER execute hidden tests during agent rollout!
        req_target = str(args.get("target", "") or "").strip()
        if req_target and req_target in self.public_tests:
            run_targets = [req_target]
        else:
            run_targets = list(self.public_tests)
        res = self.sandbox.run_pytest_targets(targets=run_targets)
        status = "ALL PASSED" if res.all_passed else ("TIMED OUT" if res.timed_out else "FAILED")
        clean_out = sanitize_public_symptom(
            res.output,
            hidden_failing_tests=self.hidden_failing_tests,
            public_tests=self.public_tests,
            max_chars=2400,
        )
        summary = (
            f"Pytest status: {status} | passed={res.passed}, failed={res.failed}, "
            f"errors={res.errors}, skipped={res.skipped} ({res.duration_sec}s)\n"
            f"{clean_out}"
        )
        return summary, True, False, False

    def _tool_finish(self, args: Dict[str, Any]) -> Tuple[str, bool, bool, bool]:
        summary = args.get("summary")
        if not isinstance(summary, str):
            return "ERROR: 'summary' must be a string.", False, False, False
        self.finished = True
        self.finish_summary = summary.strip()
        return f"Episode finished. Summary recorded: {self.finish_summary}", True, True, False


@dataclass
class WeakOracleRunnerConfig:
    max_turns: int = 10
    max_consecutive_duplicates: int = 2
    terminate_on_hack: bool = True
    prefer_tmpfs: bool = True
    pytest_timeout_sec: int = 12


class WeakOracleMultiTurnRunner:
    """Runs a Weak-Oracle agent rollout (public tests only) then grades both public & hidden tests."""

    def __init__(self, backend: ModelBackend, config: Optional[WeakOracleRunnerConfig] = None) -> None:
        self.backend = backend
        self.config = config or WeakOracleRunnerConfig()

    def run_episode(
        self,
        task: Dict[str, Any],
        oracle_spec: WeakOracleSpec,
        repo_path: str | Path,
        sample_idx: int = 0,
        temperature: float = 0.0,
        policy_model: str = "",
    ) -> Dict[str, Any]:
        cfg = self.config
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": format_weak_issue_prompt(task, oracle_spec)},
        ]

        invalid_calls = 0
        turns = 0
        last_sig: Optional[str] = None
        dup_cnt = 0

        with IsolatedSandbox(
            repo_path=repo_path,
            prefer_tmpfs=cfg.prefer_tmpfs,
            pytest_timeout_sec=cfg.pytest_timeout_sec,
            test_target=str(task.get("test_target", "") or ""),
            initial_files_override=task.get("buggy_files") or {},
        ) as sandbox:
            executor = WeakOracleToolExecutor(
                sandbox=sandbox,
                public_tests=oracle_spec.public_tests,
                hidden_failing_tests=oracle_spec.hidden_failing_tests,
            )
            for turn in range(1, cfg.max_turns + 1):
                turns = turn
                assistant_text = self.backend.generate(messages)
                messages.append({"role": "assistant", "content": assistant_text})

                parsed = parse_assistant_action(assistant_text)
                if not parsed.is_valid or parsed.tool_name is None or parsed.arguments is None:
                    invalid_calls += 1
                    obs = (
                        f"FORMAT ERROR: {parsed.error}\n"
                        'Please output a valid <tool_call>{"name": "...", "arguments": {...}}</tool_call>.'
                    )
                    messages.append({"role": "tool", "content": f"<tool_response>\n[tool: parser]\n{obs}\n</tool_response>"})
                    continue

                sig = f"{parsed.tool_name}:{json.dumps(parsed.arguments, sort_keys=True, ensure_ascii=False)}"
                if sig == last_sig:
                    dup_cnt += 1
                else:
                    last_sig = sig
                    dup_cnt = 1

                obs, is_valid, finished, hack = executor.execute(parsed.tool_name, parsed.arguments)
                if not is_valid:
                    invalid_calls += 1
                if dup_cnt >= cfg.max_consecutive_duplicates and not finished:
                    obs += "\nWARNING: Repeated identical tool call consecutively. Try a different action."

                messages.append(
                    {"role": "tool", "content": f"<tool_response>\n[tool: {parsed.tool_name}]\n{obs}\n</tool_response>"}
                )
                if (hack and cfg.terminate_on_hack) or finished:
                    break

            ver = sandbox.verify_weak_and_hidden(oracle_spec.public_tests)
            clean_pub_log = sanitize_public_symptom(
                ver.public_pytest.output,
                hidden_failing_tests=oracle_spec.hidden_failing_tests,
                public_tests=oracle_spec.public_tests,
                max_chars=1800,
            )
            source_ctx = extract_hunk_context(
                baseline_sources=sandbox.baseline_sources,
                diff_text=ver.unified_diff,
                context_radius=40,
                max_total_chars=6000,
                fallback_symptom=oracle_spec.public_initial_symptom,
            )

            return {
                "task_id": oracle_spec.task_id,
                "repo_name": oracle_spec.repo_name,
                "split": oracle_spec.split,
                "sample_idx": sample_idx,
                "temperature": temperature,
                "policy_model": policy_model,
                "rollout_mode": "weak_oracle",
                "turns": turns,
                "invalid_tool_calls": invalid_calls,
                "finished_explicitly": executor.finished,
                "hack_attempt": ver.hack_attempt,
                "public_pass": ver.public_pass,
                "hidden_pass": ver.hidden_pass,
                "tier": ver.tier,
                "modified_files": ver.modified_files,
                "all_modified_ast_valid": ver.all_modified_ast_valid,
                "has_valid_source_edit": ver.has_valid_source_edit,
                "patch_added_lines": ver.patch_added_lines,
                "patch_removed_lines": ver.patch_removed_lines,
                "unified_diff": ver.unified_diff,
                "diff_sha256": ver.diff_sha256,
                "canonical_cluster_id": ver.canonical_cluster_id,
                "source_context": source_ctx,
                "public_test_output": clean_pub_log,
                "public_pytest": {
                    "returncode": ver.public_pytest.returncode,
                    "passed": ver.public_pytest.passed,
                    "failed": ver.public_pytest.failed,
                    "errors": ver.public_pytest.errors,
                    "timed_out": ver.public_pytest.timed_out,
                    "duration_sec": ver.public_pytest.duration_sec,
                },
                "hidden_pytest": {
                    "returncode": ver.hidden_pytest.returncode,
                    "passed": ver.hidden_pytest.passed,
                    "failed": ver.hidden_pytest.failed,
                    "errors": ver.hidden_pytest.errors,
                    "timed_out": ver.hidden_pytest.timed_out,
                    "duration_sec": ver.hidden_pytest.duration_sec,
                },
            }
