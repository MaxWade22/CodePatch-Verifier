"""Model 1: Pointwise Discriminative ORM (Hard-Negative Weighted BCE + Post-hoc Temperature Scaling).

Zero-Leakage enforced:
  - Asserts zero held-out repos (cachetools/colorama) in both train_core and train_cal.
  - Fits Temperature Scaling strictly on train_cal (carved out of the 14 train repos).
  - Uses explicit gradient accumulation with PagedAdamW8bit & zero-padding Flash-SDPA (4090 24GB).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

from data.simulate_weak_oracle import load_jsonl
from eval.eval_calibration_fp import compute_auroc, compute_calibration_metrics
from training.losses import compute_weighted_bce_loss, fit_temperature_scaling, sigmoid_scalar
from training.scalar_model import (
    format_verifier_chat_ids,
    forward_scalar_logit,
    load_qlora_scalar_verifier,
    save_scalar_verifier,
    score_dataset_logits,
)
from verifier.constants import DEFAULT_TIER_WEIGHTS, TIER_3_HARD_NEG
from verifier.prompt_builder import assert_split_no_repo_leakage


def _build_cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def run_pointwise_orm_training(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    model_path = str(cfg["model_name_or_path"])
    train_rows = load_jsonl(cfg["train_file"])
    cal_rows = load_jsonl(cfg["cal_file"])
    prompt_mode = str(cfg.get("prompt_mode", "execution_aware"))
    max_seq_len = int(cfg.get("max_seq_len", 3584))
    tier_weights = dict(DEFAULT_TIER_WEIGHTS)
    tier_weights.update(cfg.get("tier_weights") or {})

    # MANDATORY ZERO-LEAKAGE CHECKS BEFORE GPU ALLOCATION
    assert_split_no_repo_leakage(train_rows, split_name="orm_train_core")
    assert_split_no_repo_leakage(cal_rows, split_name="orm_train_cal")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_seqs = [format_verifier_chat_ids(r, tokenizer, prompt_mode, max_seq_len) for r in train_rows]
    cal_seqs = [format_verifier_chat_ids(r, tokenizer, prompt_mode, max_seq_len) for r in cal_rows]
    train_labels = [1 if r.get("hidden_pass") else 0 for r in train_rows]
    cal_labels = [1 if r.get("hidden_pass") else 0 for r in cal_rows]
    train_weights = [float(tier_weights.get(str(r.get("tier", "")), 1.0)) for r in train_rows]

    lengths = sorted(len(s) for s in train_seqs)
    data_stats = {
        "prompt_mode": prompt_mode,
        "train_examples": len(train_rows),
        "train_positives": sum(train_labels),
        "train_tier3_hard_negs": sum(1 for r in train_rows if r.get("tier") == TIER_3_HARD_NEG),
        "cal_examples": len(cal_rows),
        "cal_positives": sum(cal_labels),
        "cal_tier3_hard_negs": sum(1 for r in cal_rows if r.get("tier") == TIER_3_HARD_NEG),
        "train_tok_p50": lengths[len(lengths) // 2] if lengths else 0,
        "train_tok_p90": lengths[int(0.9 * (len(lengths) - 1))] if lengths else 0,
        "train_tok_max": lengths[-1] if lengths else 0,
    }
    print("=== Pointwise ORM Dataset Stats ===")
    print(json.dumps(data_stats, indent=2, ensure_ascii=False), flush=True)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_stats.json").write_text(json.dumps(data_stats, indent=2), encoding="utf-8")

    if dry_run:
        print("[DRY-RUN PASS] Tokenization & zero-leakage assertions succeeded.")
        return data_stats

    backbone, score_head = load_qlora_scalar_verifier(
        model_path=model_path,
        qlora=bool(cfg.get("qlora", True)),
        lora_r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        lora_target_modules=cfg.get("lora_target_modules", "all-linear"),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        attn_implementation=str(cfg.get("attn_implementation", "sdpa")),
    )
    backbone.print_trainable_parameters()

    base_lr = float(cfg.get("learning_rate", 1e-4))
    head_lr = float(cfg.get("head_learning_rate", 5e-4))
    wd = float(cfg.get("weight_decay", 0.01))

    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(score_head.parameters())
    param_groups = [
        {"params": lora_params, "lr": base_lr, "weight_decay": wd},
        {"params": head_params, "lr": head_lr, "weight_decay": 0.0},
    ]

    if str(cfg.get("optim", "paged_adamw_8bit")) == "paged_adamw_8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(param_groups, betas=(0.9, 0.999), eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    epochs = int(math.ceil(float(cfg.get("num_train_epochs", 3.0))))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    logging_steps = int(cfg.get("logging_steps", 10))
    steps_per_epoch = math.ceil(len(train_rows) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.08))))

    device = next(score_head.parameters()).device
    global_step = 0
    best_cal_auroc = -1.0
    history: List[Dict[str, Any]] = []
    t_start = time.monotonic()

    for epoch in range(1, epochs + 1):
        backbone.train()
        score_head.train()
        indices = list(range(len(train_rows)))
        random.Random(seed + epoch).shuffle(indices)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro_in_window = 0

        for pos_i, idx in enumerate(indices):
            x = torch.tensor([train_seqs[idx]], dtype=torch.long, device=device)
            y = torch.tensor([train_labels[idx]], dtype=torch.float32, device=device)
            w = torch.tensor([train_weights[idx]], dtype=torch.float32, device=device)

            # Determine exact micro-batch divisor (handles final partial accumulation window cleanly!)
            rem_items = len(indices) - (pos_i - micro_in_window)
            cur_window = min(grad_accum, rem_items)

            logit = forward_scalar_logit(backbone, score_head, x)
            loss = compute_weighted_bce_loss(logit, y, weights=w) / float(cur_window)
            loss.backward()
            accum_loss += float(loss.item())
            micro_in_window += 1

            if micro_in_window == cur_window:
                lr_mult = _build_cosine_lr_multiplier(global_step, total_steps, warmup_steps)
                optimizer.param_groups[0]["lr"] = base_lr * lr_mult
                optimizer.param_groups[1]["lr"] = head_lr * lr_mult

                torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % logging_steps == 0 or global_step == total_steps:
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[ORM ep={epoch}/{epochs} step={global_step}/{total_steps}] "
                        f"loss={accum_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} peak_vram={peak_gb:.2f}GB",
                        flush=True,
                    )
                accum_loss = 0.0
                micro_in_window = 0

        # Evaluate strictly on internal train_cal fold (ZERO cachetools/colorama contact!)
        cal_logits = score_dataset_logits(backbone, score_head, cal_seqs)
        cal_probs_raw = [sigmoid_scalar(s) for s in cal_logits]
        temp_fit = fit_temperature_scaling(cal_logits, cal_labels)
        t_star = temp_fit["temperature"]
        cal_probs_cal = [sigmoid_scalar(s / t_star) for s in cal_logits]

        auroc_all = compute_auroc(cal_labels, cal_logits) or 0.0
        hard_idx = [
            i for i, r in enumerate(cal_rows)
            if cal_labels[i] == 1 or r.get("tier") == TIER_3_HARD_NEG
        ]
        auroc_hard = compute_auroc([cal_labels[i] for i in hard_idx], [cal_logits[i] for i in hard_idx])
        cal_raw = compute_calibration_metrics(cal_labels, cal_probs_raw)
        cal_post = compute_calibration_metrics(cal_labels, cal_probs_cal)

        ep_rec = {
            "epoch": epoch,
            "global_step": global_step,
            "cal_auroc": auroc_all,
            "cal_auroc_tier3": auroc_hard,
            "cal_ece_raw": cal_raw["ece"],
            "cal_ece_temp_scaled": cal_post["ece"],
            "cal_nll_raw": temp_fit["nll_before"],
            "cal_nll_temp_scaled": temp_fit["nll_after"],
            "temperature": t_star,
            "elapsed_sec": round(time.monotonic() - t_start, 1),
        }
        history.append(ep_rec)
        print(f"[ORM CAL ep={epoch}] {json.dumps(ep_rec)}", flush=True)

        meta = {
            "verifier_type": "pointwise_orm",
            "model_name_or_path": model_path,
            "prompt_mode": prompt_mode,
            "max_seq_len": max_seq_len,
            "temperature": t_star,
            "epoch": epoch,
            "cal_metrics": ep_rec,
        }
        if auroc_all >= best_cal_auroc:
            best_cal_auroc = auroc_all
            save_scalar_verifier(output_dir / "best_ckpt", backbone, score_head, tokenizer, meta)
        save_scalar_verifier(output_dir / "last_ckpt", backbone, score_head, tokenizer, meta)

    summary = {
        "verifier_type": "pointwise_orm",
        "prompt_mode": prompt_mode,
        "best_cal_auroc": best_cal_auroc,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "total_sec": round(time.monotonic() - t_start, 1),
        "history": history,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 1: Pointwise Weighted BCE ORM + Temperature Scaling.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--prompt-mode", default="", choices=["", "diff_only", "execution_aware"])
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.prompt_mode:
        cfg["prompt_mode"] = args.prompt_mode
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    run_pointwise_orm_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
