"""Phase 3: Concurrent DeepSeek Critique Synthesizer with Strict Verdict-Consistency Rejection Sampling.

Zero-Leakage guarantees:
  1. Hard-asserts zero held-out repos (cachetools/colorama) and restricts strictly to train_core.
  2. Teacher receives ONLY the wire-verified Verifier prompt (ZERO hidden test names/logs/gold patch).
  3. Blind Rejection Sampling: retains ONLY critiques whose <verdict>PASS|FAIL</verdict> matches
     ground-truth hidden_pass 100%, filtering out hallucinated or rationalized reviews.
  4. Never logs, prints, or stores API keys.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from data.simulate_weak_oracle import load_jsonl
from verifier.constants import TIER_1_EASY_NEG, TIER_2_MEDIUM_NEG, TIER_3_HARD_NEG, TIER_POSITIVE
from verifier.prompt_builder import (
    PROMPT_MODE_EXEC_AWARE,
    assert_split_no_repo_leakage,
    build_verifier_prompt,
)

_CRITIQUE_RE = re.compile(r"<critique>(.*?)</critique>", re.DOTALL | re.IGNORECASE)
_VERDICT_RE = re.compile(r"<verdict>\s*(PASS|FAIL)\s*</verdict>", re.IGNORECASE)

CRITIQUE_SYSTEM_PROMPT = "You are a senior Python code reviewer verifying candidate bug-fix patches."


def parse_critique_response(raw_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract (critique_body, verdict) where verdict is 'PASS' or 'FAIL', else (None, None)."""
    text = (raw_text or "").strip()
    cm = _CRITIQUE_RE.search(text)
    vm = _VERDICT_RE.search(text)
    if not cm or not vm:
        return None, None
    crit = cm.group(1).strip()
    verdict = vm.group(1).strip().upper()
    if len(crit) < 20 or verdict not in {"PASS", "FAIL"}:
        return None, None
    return crit, verdict


def canonicalize_critique_target(critique_body: str, verdict: str) -> str:
    """Format exact target assistant string expected by Generative Critique-RM training & vLLM scoring."""
    return f"<critique>\n{critique_body.strip()}\n</critique>\n<verdict>{verdict}</verdict>"


def select_balanced_critique_candidates(
    rows: Sequence[Dict[str, Any]],
    target_total: int = 1800,
    max_easy_neg_ratio: float = 0.12,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Select a balanced ~1,800-sample subset strictly from train_core keeping 100% of Tier-3 Hard Negatives."""
    assert_split_no_repo_leakage(rows, split_name="critique_selection")
    core = [r for r in rows if str(r.get("verifier_split", "train_core")) == "train_core"]
    rng = random.Random(seed)

    pos = [r for r in core if r.get("hidden_pass")]
    hard = [r for r in core if not r.get("hidden_pass") and r.get("tier") == TIER_3_HARD_NEG]
    med = [r for r in core if not r.get("hidden_pass") and r.get("tier") == TIER_2_MEDIUM_NEG]
    easy = [r for r in core if not r.get("hidden_pass") and r.get("tier") == TIER_1_EASY_NEG]

    rng.shuffle(pos)
    rng.shuffle(hard)
    rng.shuffle(med)
    rng.shuffle(easy)

    # Keep ALL Tier-3 Hard Negatives; balance positives (~50%) vs negatives (~50%)
    half = target_total // 2
    picked_pos = pos[:half]
    neg_budget = target_total - len(picked_pos)

    picked_hard = hard[:neg_budget]
    rem_neg = max(0, neg_budget - len(picked_hard))

    easy_cap = min(len(easy), int(neg_budget * max_easy_neg_ratio))
    picked_med = med[: max(0, rem_neg - easy_cap)]
    rem_after_med = max(0, rem_neg - len(picked_med))
    picked_easy = easy[: min(easy_cap, rem_after_med)]

    # If still under target_total, top up from remaining med then pos
    selected = picked_pos + picked_hard + picked_med + picked_easy
    if len(selected) < target_total:
        used_ids = {id(x) for x in selected}
        extras = [x for x in (med + pos) if id(x) not in used_ids]
        selected.extend(extras[: target_total - len(selected)])

    rng.shuffle(selected)
    return selected


def call_deepseek_critique(
    user_prompt: str,
    api_key: str,
    base_url: str = "https://api.deepseek.com",
    model: str = "deepseek-flash",
    temperature: float = 0.2,
    max_tokens: int = 2560,
    timeout_sec: int = 120,
    max_retries: int = 4,
) -> str:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": CRITIQUE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return (body["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_err = RuntimeError(f"HTTP {exc.code}: {detail[:300]}")
            if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                time.sleep(2.0 * attempt)
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = RuntimeError(f"Network error ({type(exc).__name__}): {exc}")
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
                continue
            raise last_err from exc
    raise RuntimeError(f"DeepSeek API failed after {max_retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize rejection-sampled Critiques with DeepSeek API.")
    parser.add_argument("--train-pool", required=True, help="train_core_balanced.jsonl path.")
    parser.add_argument("--prompt-mode", default=PROMPT_MODE_EXEC_AWARE, choices=["diff_only", "execution_aware"])
    parser.add_argument("--target-total", type=int, default=1800)
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--max-attempts", type=int, default=2, help="Blind retries if verdict disagrees with truth.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Environment variable {args.api_key_env} is not set (source ~/.config/rl-codefix/env first).")

    rows = load_jsonl(args.train_pool)
    assert_split_no_repo_leakage(rows, split_name="synth_critiques_input")
    selected = select_balanced_critique_candidates(rows, target_total=args.target_total, seed=args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw_critiques.jsonl"
    sft_path = out_dir / "critique_train_sft.jsonl"

    existing_raw = load_jsonl(raw_path, skip_invalid=True) if raw_path.exists() else []
    done_keys: Set[Tuple[str, str]] = {
        (str(r["task_id"]), str(r["diff_sha256"]))
        for r in existing_raw
        if not r.get("api_error")
    }
    remaining = [r for r in selected if (str(r["task_id"]), str(r["diff_sha256"])) not in done_keys]
    print(
        f"[synth_critiques] selected={len(selected)}, already_done={len(done_keys)}, "
        f"remaining={len(remaining)}, mode={args.prompt_mode}, model={args.model}",
        flush=True,
    )

    lock = threading.Lock()
    all_raw = [r for r in existing_raw if not r.get("api_error")]
    processed_new = 0
    accepted_new = 0

    with raw_path.open("a" if raw_path.exists() else "w", encoding="utf-8") as rf:
        def _process(row: Dict[str, Any]) -> None:
            nonlocal processed_new, accepted_new
            user_prompt = build_verifier_prompt(
                repo_name=str(row["repo_name"]),
                public_tests=row.get("public_tests") or [],
                public_initial_symptom=str(row.get("public_initial_symptom") or ""),
                source_context=str(row.get("source_context") or ""),
                unified_diff=str(row.get("unified_diff") or ""),
                mode=args.prompt_mode,
                public_pass=bool(row.get("public_pass", False)),
                public_test_output=str(row.get("public_test_output") or ""),
                hidden_failing_tests=row.get("hidden_failing_tests") or [],
                for_generative_critique=True,
                verify_no_leakage=True,
            )
            gt_verdict = "PASS" if row.get("hidden_pass") else "FAIL"
            accepted = False
            crit_body: Optional[str] = None
            pred_verdict: Optional[str] = None
            raw_out = ""
            api_err = ""
            used_attempt = 0

            for att in range(1, max(1, args.max_attempts) + 1):
                used_attempt = att
                temp = 0.2 if att == 1 else 0.7
                try:
                    raw_out = call_deepseek_critique(
                        user_prompt=user_prompt,
                        api_key=api_key,
                        base_url=args.base_url,
                        model=args.model,
                        temperature=temp,
                        max_tokens=args.max_tokens,
                    )
                except Exception as exc:
                    api_err = str(exc)[:300]
                    break
                c_body, v_pred = parse_critique_response(raw_out)
                if c_body is not None and v_pred == gt_verdict:
                    crit_body = c_body
                    pred_verdict = v_pred
                    accepted = True
                    break
                crit_body, pred_verdict = c_body, v_pred

            rec: Dict[str, Any] = {
                "task_id": row["task_id"],
                "repo_name": row["repo_name"],
                "diff_sha256": row["diff_sha256"],
                "tier": row.get("tier", ""),
                "public_pass": bool(row.get("public_pass", False)),
                "hidden_pass": bool(row.get("hidden_pass", False)),
                "gt_verdict": gt_verdict,
                "pred_verdict": pred_verdict,
                "accepted": accepted,
                "attempts": used_attempt,
                "prompt_mode": args.prompt_mode,
                "teacher_model": args.model,
            }
            if api_err:
                rec["api_error"] = api_err
            if accepted and crit_body is not None and pred_verdict is not None:
                rec["messages"] = [
                    {"role": "system", "content": CRITIQUE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": canonicalize_critique_target(crit_body, pred_verdict)},
                ]
            else:
                rec["raw_preview"] = raw_out[:300]

            with lock:
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                rf.flush()
                if not api_err:
                    all_raw.append(rec)
                processed_new += 1
                if accepted:
                    accepted_new += 1
                if processed_new % 40 == 0 or processed_new == len(remaining):
                    print(
                        f"[synth_critiques] {processed_new}/{len(remaining)} new "
                        f"(accepted={accepted_new}/{processed_new} = {accepted_new/max(1,processed_new)*100:.1f}%)",
                        flush=True,
                    )

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_process, r) for r in remaining]
            for fut in as_completed(futs):
                fut.result()

    # Deduplicate & write final accepted SFT dataset
    dedup_acc: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in all_raw:
        if r.get("accepted") and r.get("messages"):
            dedup_acc[(str(r["task_id"]), str(r["diff_sha256"]))] = r

    accepted_rows = list(dedup_acc.values())
    assert_split_no_repo_leakage(accepted_rows, split_name="critique_sft_final")

    with sft_path.open("w", encoding="utf-8") as sf:
        for r in accepted_rows:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")

    tier_acc = Counter(r["tier"] for r in accepted_rows)
    tier_all = Counter(r["tier"] for r in all_raw)
    stats = {
        "total_processed": len(all_raw),
        "total_accepted": len(accepted_rows),
        "acceptance_rate": round(len(accepted_rows) / max(1, len(all_raw)), 4),
        "accepted_by_tier": dict(sorted(tier_acc.items())),
        "processed_by_tier": dict(sorted(tier_all.items())),
        "accepted_by_repo": dict(sorted(Counter(r["repo_name"] for r in accepted_rows).items())),
    }
    (out_dir / "critique_synth_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== Critique Synthesis Summary ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
