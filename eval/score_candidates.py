"""Unified batch candidate scoring CLI for all 3 Verifier paradigms:
  1. Scalar ORM / Pairwise BT-RM (QLoRA checkpoint + saved Temperature Scaling T*)
  2. Generative Critique-RM via vLLM OpenAI-compatible API with Prefix Caching,
     K-sample self-consistency, and continuous PASS/FAIL first-token logit scoring!
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from data.simulate_weak_oracle import load_jsonl
from training.losses import compute_critique_logit_score, sigmoid_scalar
from training.scalar_model import (
    format_verifier_chat_ids,
    load_trained_scalar_verifier,
    score_dataset_logits,
)
from verifier.prompt_builder import build_verifier_prompt


def score_with_scalar_checkpoint(
    pool_rows: List[Dict[str, Any]],
    checkpoint_dir: str | Path,
    prompt_mode_override: str = "",
    base_model_override: str = "",
) -> List[Dict[str, Any]]:
    backbone, score_head, tokenizer, meta = load_trained_scalar_verifier(
        checkpoint_dir=checkpoint_dir,
        base_model_override=base_model_override,
    )
    prompt_mode = prompt_mode_override or str(meta["prompt_mode"])
    max_seq_len = int(meta.get("max_seq_len", 3584))
    temp = float(meta.get("temperature", 1.0))

    seqs = [format_verifier_chat_ids(r, tokenizer, prompt_mode, max_seq_len) for r in pool_rows]
    t0 = time.monotonic()
    raw_logits = score_dataset_logits(backbone, score_head, seqs)
    elapsed = time.monotonic() - t0
    print(
        f"[score_scalar] Scored {len(pool_rows)} candidates in {elapsed:.1f}s "
        f"({len(pool_rows)/max(0.1, elapsed):.1f} cand/s, T*={temp:.4f}, mode={prompt_mode})",
        flush=True,
    )

    out: List[Dict[str, Any]] = []
    for r, logit in zip(pool_rows, raw_logits):
        out.append(
            {
                "task_id": r["task_id"],
                "repo_name": r["repo_name"],
                "sample_idx": int(r["sample_idx"]),
                "verifier_type": meta.get("verifier_type", "scalar"),
                "prompt_mode": prompt_mode,
                "score": round(float(logit), 6),
                "raw_prob": round(sigmoid_scalar(logit), 6),
                "prob": round(sigmoid_scalar(logit / max(1e-6, temp)), 6),
                "temperature": temp,
            }
        )
    return out


def _post_json(url: str, payload: Dict[str, Any], api_key: str = "EMPTY", timeout: int = 120) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_pass_fail_logits(top_logprobs: Dict[str, float]) -> Tuple[Optional[float], Optional[float]]:
    l_pass: Optional[float] = None
    l_fail: Optional[float] = None
    for tok, lp in top_logprobs.items():
        clean = tok.strip().upper()
        if clean.startswith("PASS"):
            l_pass = float(lp) if l_pass is None else max(l_pass, float(lp))
        elif clean.startswith("FAIL"):
            l_fail = float(lp) if l_fail is None else max(l_fail, float(lp))
    return l_pass, l_fail


def score_single_critique_vllm(
    row: Dict[str, Any],
    base_url: str,
    model: str,
    prompt_mode: str,
    k_samples: int = 1,
    critique_temp: float = 0.6,
    max_critique_tokens: int = 384,
    api_key: str = "EMPTY",
) -> Dict[str, Any]:
    """Two-step Generative Critique-RM scoring via vLLM with Prefix Caching:
      Step 1: Generate K critiques stopping right at `<verdict>` (temperature=0 if K=1 else critique_temp).
      Step 2: Request 1 token with logprobs=20 immediately after `<verdict>` to read exact P(PASS)/(P(PASS)+P(FAIL))!
    """
    user_prompt = build_verifier_prompt(
        repo_name=str(row["repo_name"]),
        public_tests=row.get("public_tests") or [],
        public_initial_symptom=str(row.get("public_initial_symptom") or ""),
        source_context=str(row.get("source_context") or ""),
        unified_diff=str(row.get("unified_diff") or ""),
        mode=prompt_mode,
        public_pass=bool(row.get("public_pass", False)),
        public_test_output=str(row.get("public_test_output") or ""),
        hidden_failing_tests=row.get("hidden_failing_tests") or [],
        for_generative_critique=True,
        verify_no_leakage=True,
    )
    sys_msg = "You are a senior Python code reviewer verifying candidate bug-fix patches."
    prefix_prompt = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    comp_url = base_url.rstrip("/") + "/completions"

    # Step 1: Generate K critiques stopping before verdict token
    step1_payload = {
        "model": model,
        "prompt": prefix_prompt,
        "n": k_samples,
        "temperature": 0.0 if k_samples == 1 else critique_temp,
        "max_tokens": max_critique_tokens,
        "stop": ["<verdict>", "</verdict>"],
    }
    resp1 = _post_json(comp_url, step1_payload, api_key=api_key)

    sample_probs: List[float] = []
    sample_margins: List[float] = []
    critiques: List[str] = []

    for ch in resp1.get("choices") or []:
        crit_text = (ch.get("text") or "").rstrip()
        if "</critique>" not in crit_text and "<critique>" in crit_text:
            crit_text = crit_text + "\n</critique>"
        critiques.append(crit_text)

        # Step 2: Force `<verdict>` prefix and inspect first-token top-20 logprobs
        verdict_prompt = prefix_prompt + crit_text + "\n<verdict>"
        step2_payload = {
            "model": model,
            "prompt": verdict_prompt,
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": 20,
        }
        resp2 = _post_json(comp_url, step2_payload, api_key=api_key)
        c2 = resp2["choices"][0]
        top_lp_list = (c2.get("logprobs") or {}).get("top_logprobs") or []
        top_lp = top_lp_list[0] if top_lp_list else {}
        l_pass, l_fail = _extract_pass_fail_logits(top_lp)

        if l_pass is not None and l_fail is not None:
            prob = compute_critique_logit_score(l_pass, l_fail)
            margin = l_pass - l_fail
        else:
            tok = (c2.get("text") or "").strip().upper()
            if l_pass is not None and l_fail is None:
                prob = min(0.9999, math.exp(l_pass))
                margin = math.log(prob / max(1e-6, 1.0 - prob))
            elif l_fail is not None and l_pass is None:
                prob = max(0.0001, 1.0 - math.exp(l_fail))
                margin = math.log(prob / max(1e-6, 1.0 - prob))
            elif tok.startswith("PASS"):
                prob, margin = 0.9, 2.197
            else:
                prob, margin = 0.1, -2.197

        sample_probs.append(prob)
        sample_margins.append(margin)

    mean_prob = sum(sample_probs) / max(1, len(sample_probs))
    mean_margin = sum(sample_margins) / max(1, len(sample_margins))
    return {
        "task_id": row["task_id"],
        "repo_name": row["repo_name"],
        "sample_idx": int(row["sample_idx"]),
        "verifier_type": f"generative_critique_rm_k{k_samples}",
        "prompt_mode": prompt_mode,
        "k_samples": k_samples,
        "score": round(mean_margin, 6),
        "prob": round(mean_prob, 6),
        "per_sample_probs": [round(p, 5) for p in sample_probs],
        "critique_preview": critiques[0][:400] if critiques else "",
    }


def score_with_critique_vllm(
    pool_rows: List[Dict[str, Any]],
    base_url: str,
    model: str,
    prompt_mode: str,
    k_samples: int = 1,
    critique_temp: float = 0.6,
    workers: int = 4,
    api_key: str = "EMPTY",
) -> List[Dict[str, Any]]:
    # Group by task_id order so vLLM Prefix Caching maximizes shared prompt KV-cache reuse!
    ordered_idx = sorted(range(len(pool_rows)), key=lambda i: (str(pool_rows[i]["task_id"]), int(pool_rows[i]["sample_idx"])))
    results_by_i: Dict[int, Dict[str, Any]] = {}
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(
                score_single_critique_vllm,
                pool_rows[i],
                base_url,
                model,
                prompt_mode,
                k_samples,
                critique_temp,
                384,
                api_key,
            ): i
            for i in ordered_idx
        }
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            results_by_i[i] = fut.result()
            done += 1
            if done % 64 == 0 or done == len(pool_rows):
                dt = time.monotonic() - t0
                print(
                    f"[score_critique K={k_samples}] {done}/{len(pool_rows)} ({done/max(0.1,dt):.2f} cand/s)",
                    flush=True,
                )
    return [results_by_i[i] for i in range(len(pool_rows))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score candidate pool using ORM, Pairwise BT-RM, or Generative Critique-RM.")
    parser.add_argument("--backend", choices=["scalar", "critique_vllm"], required=True)
    parser.add_argument("--pool", action="append", required=True, help="Candidate pool JSONL (may repeat).")
    parser.add_argument("--checkpoint", default="", help="Scalar verifier checkpoint dir (for scalar backend).")
    parser.add_argument("--base-model", default="", help="Optional base model path override.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18971/v1", help="vLLM URL (for critique_vllm).")
    parser.add_argument("--model", default="", help="vLLM served model name (for critique_vllm).")
    parser.add_argument("--prompt-mode", default="", choices=["", "diff_only", "execution_aware"])
    parser.add_argument("--k-samples", type=int, default=1)
    parser.add_argument("--critique-temp", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    pool_rows: List[Dict[str, Any]] = []
    for p in args.pool:
        pool_rows.extend(load_jsonl(p))

    if args.backend == "scalar":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for scalar backend.")
        scored = score_with_scalar_checkpoint(
            pool_rows=pool_rows,
            checkpoint_dir=args.checkpoint,
            prompt_mode_override=args.prompt_mode,
            base_model_override=args.base_model,
        )
    else:
        if not args.model or not args.prompt_mode:
            raise ValueError("--model and --prompt-mode are required for critique_vllm backend.")
        scored = score_with_critique_vllm(
            pool_rows=pool_rows,
            base_url=args.base_url,
            model=args.model,
            prompt_mode=args.prompt_mode,
            k_samples=args.k_samples,
            critique_temp=args.critique_temp,
            workers=args.workers,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[SAVED] {len(scored)} candidate scores -> {out_path}")


if __name__ == "__main__":
    main()
