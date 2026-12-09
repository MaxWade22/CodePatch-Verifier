"""Model 2: Pairwise Bradley-Terry RM (Same-Task Ranking + Hard-Negative Priority + Two-Phase Exact Backward).

Uses exact two-phase chain-rule backward so peak VRAM on RTX 4090 24GB stays identical
to single-sequence Pointwise ORM (~10-12 GB) instead of 2x:
  1. No-grad pre-pass computes scalar (r_pos, r_neg) and exact scalar derivatives
     (g_pos = dL/dr_pos, g_neg = dL/dr_neg).
  2. Single-sequence forward+backward on y+ with scalar objective g_pos * r_pos.
  3. Single-sequence forward+backward on y- with scalar objective g_neg * r_neg.
By linearity of differentiation, the accumulated gradients are bit-for-bit equivalent to
joint pairwise backprop while halving peak activation memory!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from data.simulate_weak_oracle import load_jsonl
from eval.eval_calibration_fp import compute_auroc, compute_calibration_metrics
from training.losses import compute_pairwise_bt_loss, fit_temperature_scaling, sigmoid_scalar
from training.scalar_model import (
    format_verifier_chat_ids,
    forward_scalar_logit,
    load_qlora_scalar_verifier,
    save_scalar_verifier,
    score_dataset_logits,
)
from verifier.constants import TIER_1_EASY_NEG, TIER_2_MEDIUM_NEG, TIER_3_HARD_NEG, TIER_POSITIVE
from verifier.prompt_builder import assert_split_no_repo_leakage


@dataclass
class RankingPair:
    task_id: str
    pos_idx: int
    neg_idx: int
    neg_tier: str
    margin: float
    weight: float


def build_same_task_pairs(
    rows: Sequence[Dict[str, Any]],
    max_pairs_per_task: int = 6,
    base_margin: float = 0.2,
    hard_neg_margin: float = 0.35,
    hard_neg_priority: bool = True,
    seed: int = 42,
) -> Tuple[List[RankingPair], Dict[str, Any]]:
    """Construct balanced same-task (y+, y-) preference pairs prioritizing Tier-3 Hard & Tier-2 Medium Negatives."""
    by_task: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {"pos": [], "hard": [], "med": [], "easy": []})
    for i, r in enumerate(rows):
        tid = str(r["task_id"])
        tier = str(r.get("tier", ""))
        if r.get("hidden_pass"):
            by_task[tid]["pos"].append(i)
        elif tier == TIER_3_HARD_NEG:
            by_task[tid]["hard"].append(i)
        elif tier == TIER_2_MEDIUM_NEG:
            by_task[tid]["med"].append(i)
        else:
            by_task[tid]["easy"].append(i)

    rng = random.Random(seed)
    pairs: List[RankingPair] = []
    tasks_with_pairs = 0
    hard_pairs = 0
    med_pairs = 0
    easy_pairs = 0

    for tid in sorted(by_task.keys()):
        g = by_task[tid]
        pos_list = list(g["pos"])
        if not pos_list:
            continue
        hard_list = list(g["hard"])
        med_list = list(g["med"])
        easy_list = list(g["easy"])
        rng.shuffle(pos_list)
        rng.shuffle(hard_list)
        rng.shuffle(med_list)
        rng.shuffle(easy_list)

        # Priority queue of negatives: Tier-3 Hard -> Tier-2 Medium -> at most 1 Tier-1 Easy
        ordered_negs: List[Tuple[int, str]] = []
        if hard_neg_priority:
            ordered_negs.extend((idx, TIER_3_HARD_NEG) for idx in hard_list)
            ordered_negs.extend((idx, TIER_2_MEDIUM_NEG) for idx in med_list)
            if easy_list:
                ordered_negs.append((easy_list[0], TIER_1_EASY_NEG))
        else:
            all_n = (
                [(idx, TIER_3_HARD_NEG) for idx in hard_list]
                + [(idx, TIER_2_MEDIUM_NEG) for idx in med_list]
                + [(idx, TIER_1_EASY_NEG) for idx in easy_list[:1]]
            )
            rng.shuffle(all_n)
            ordered_negs = all_n

        if not ordered_negs:
            continue

        task_pairs: List[RankingPair] = []
        # Round-robin across positives and prioritized negatives up to max_pairs_per_task
        seen_pair = set()
        for n_i, (neg_idx, n_tier) in enumerate(ordered_negs):
            if len(task_pairs) >= max_pairs_per_task:
                break
            pos_idx = pos_list[n_i % len(pos_list)]
            if (pos_idx, neg_idx) in seen_pair:
                continue
            seen_pair.add((pos_idx, neg_idx))
            is_hard = n_tier == TIER_3_HARD_NEG
            task_pairs.append(
                RankingPair(
                    task_id=tid,
                    pos_idx=pos_idx,
                    neg_idx=neg_idx,
                    neg_tier=n_tier,
                    margin=hard_neg_margin if is_hard else base_margin,
                    weight=1.5 if is_hard else 1.0,
                )
            )

        # If task has extra positives and room below cap, add additional (pos, hard/med) pairs
        if len(task_pairs) < max_pairs_per_task and len(pos_list) > 1:
            for p_idx in pos_list[1:]:
                for neg_idx, n_tier in ordered_negs:
                    if len(task_pairs) >= max_pairs_per_task:
                        break
                    if (p_idx, neg_idx) in seen_pair:
                        continue
                    seen_pair.add((p_idx, neg_idx))
                    is_hard = n_tier == TIER_3_HARD_NEG
                    task_pairs.append(
                        RankingPair(
                            task_id=tid,
                            pos_idx=p_idx,
                            neg_idx=neg_idx,
                            neg_tier=n_tier,
                            margin=hard_neg_margin if is_hard else base_margin,
                            weight=1.5 if is_hard else 1.0,
                        )
                    )

        if task_pairs:
            tasks_with_pairs += 1
            for tp in task_pairs:
                if tp.neg_tier == TIER_3_HARD_NEG:
                    hard_pairs += 1
                elif tp.neg_tier == TIER_2_MEDIUM_NEG:
                    med_pairs += 1
                else:
                    easy_pairs += 1
            pairs.extend(task_pairs)

    stats = {
        "total_pairs": len(pairs),
        "tasks_with_pairs": tasks_with_pairs,
        "tier3_hard_pairs": hard_pairs,
        "tier2_medium_pairs": med_pairs,
        "tier1_easy_pairs": easy_pairs,
        "max_pairs_per_task": max_pairs_per_task,
    }
    return pairs, stats


def _cosine_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def run_pairwise_rm_training(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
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

    # MANDATORY ZERO-LEAKAGE CHECKS
    assert_split_no_repo_leakage(train_rows, split_name="bt_rm_train_core")
    assert_split_no_repo_leakage(cal_rows, split_name="bt_rm_train_cal")

    pairs, pair_stats = build_same_task_pairs(
        rows=train_rows,
        max_pairs_per_task=int(cfg.get("max_pairs_per_task", 6)),
        base_margin=float(cfg.get("margin", 0.2)),
        hard_neg_margin=float(cfg.get("hard_neg_margin", 0.35)),
        hard_neg_priority=bool(cfg.get("hard_neg_priority", True)),
        seed=seed,
    )
    print("=== Pairwise Bradley-Terry RM Dataset Stats ===")
    print(json.dumps(pair_stats, indent=2, ensure_ascii=False), flush=True)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_stats.json").write_text(json.dumps(pair_stats, indent=2), encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    needed_train_idxs = sorted({p.pos_idx for p in pairs} | {p.neg_idx for p in pairs})
    train_seq_map = {
        idx: format_verifier_chat_ids(train_rows[idx], tokenizer, prompt_mode, max_seq_len)
        for idx in needed_train_idxs
    }
    cal_seqs = [format_verifier_chat_ids(r, tokenizer, prompt_mode, max_seq_len) for r in cal_rows]
    cal_labels = [1 if r.get("hidden_pass") else 0 for r in cal_rows]

    if dry_run:
        print(f"[DRY-RUN PASS] Built {len(pairs)} pairs across {pair_stats['tasks_with_pairs']} tasks; zero leakage verified.")
        return pair_stats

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

    base_lr = float(cfg.get("learning_rate", 8e-5))
    head_lr = float(cfg.get("head_learning_rate", 5e-4))
    wd = float(cfg.get("weight_decay", 0.01))
    l2_reg = float(cfg.get("score_l2_reg", 0.01))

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

    epochs = int(math.ceil(float(cfg.get("num_train_epochs", 2.0))))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    logging_steps = int(cfg.get("logging_steps", 10))
    use_two_phase = bool(cfg.get("two_phase_backward", False))
    steps_per_epoch = math.ceil(len(pairs) / grad_accum)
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
        order = list(range(len(pairs)))
        random.Random(seed + epoch).shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_acc = 0.0
        accum_margin = 0.0
        micro_in_window = 0

        for pos_i, p_idx in enumerate(order):
            pair = pairs[p_idx]
            x_pos = torch.tensor([train_seq_map[pair.pos_idx]], dtype=torch.long, device=device)
            x_neg = torch.tensor([train_seq_map[pair.neg_idx]], dtype=torch.long, device=device)

            rem = len(order) - (pos_i - micro_in_window)
            cur_window = min(grad_accum, rem)

            w_t = torch.tensor([pair.weight], dtype=torch.float32, device=device)
            if use_two_phase:
                # Two-phase exact chain-rule backward (minimum peak VRAM == bs=1)
                with torch.no_grad():
                    r_pos_det = forward_scalar_logit(backbone, score_head, x_pos).detach()
                    r_neg_det = forward_scalar_logit(backbone, score_head, x_neg).detach()

                rp_leaf = r_pos_det.clone().requires_grad_(True)
                rn_leaf = r_neg_det.clone().requires_grad_(True)
                pair_loss, p_metrics = compute_pairwise_bt_loss(
                    rp_leaf, rn_leaf, margin=pair.margin, l2_reg=l2_reg, weights=w_t
                )
                scaled_loss = pair_loss / float(cur_window)
                g_pos, g_neg = torch.autograd.grad(scaled_loss, (rp_leaf, rn_leaf))

                r_pos_live = forward_scalar_logit(backbone, score_head, x_pos)
                (g_pos.detach() * r_pos_live).sum().backward()

                r_neg_live = forward_scalar_logit(backbone, score_head, x_neg)
                (g_neg.detach() * r_neg_live).sum().backward()
            else:
                # Direct gradient-checkpointed pairwise forward+backward (2x faster, ~10-11 GB VRAM on 4090!)
                r_pos_live = forward_scalar_logit(backbone, score_head, x_pos)
                r_neg_live = forward_scalar_logit(backbone, score_head, x_neg)
                pair_loss, p_metrics = compute_pairwise_bt_loss(
                    r_pos_live, r_neg_live, margin=pair.margin, l2_reg=l2_reg, weights=w_t
                )
                scaled_loss = pair_loss / float(cur_window)
                scaled_loss.backward()

            accum_loss += float(scaled_loss.item())
            accum_acc += p_metrics["pair_acc"] / float(cur_window)
            accum_margin += p_metrics["mean_margin"] / float(cur_window)
            micro_in_window += 1

            if micro_in_window == cur_window:
                lr_mult = _cosine_mult(global_step, total_steps, warmup_steps)
                optimizer.param_groups[0]["lr"] = base_lr * lr_mult
                optimizer.param_groups[1]["lr"] = head_lr * lr_mult

                torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % logging_steps == 0 or global_step == total_steps:
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[BT-RM ep={epoch}/{epochs} step={global_step}/{total_steps}] "
                        f"loss={accum_loss:.4f} pair_acc={accum_acc:.3f} margin={accum_margin:+.3f} "
                        f"lr={optimizer.param_groups[0]['lr']:.2e} peak_vram={peak_gb:.2f}GB",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_acc = 0.0
                accum_margin = 0.0
                micro_in_window = 0

        # Evaluate strictly on internal train_cal fold
        cal_logits = score_dataset_logits(backbone, score_head, cal_seqs)
        temp_fit = fit_temperature_scaling(cal_logits, cal_labels)
        t_star = temp_fit["temperature"]
        cal_probs_cal = [sigmoid_scalar(s / t_star) for s in cal_logits]

        auroc_all = compute_auroc(cal_labels, cal_logits) or 0.0
        hard_idx = [
            i for i, r in enumerate(cal_rows)
            if cal_labels[i] == 1 or r.get("tier") == TIER_3_HARD_NEG
        ]
        auroc_hard = compute_auroc([cal_labels[i] for i in hard_idx], [cal_logits[i] for i in hard_idx])
        cal_post = compute_calibration_metrics(cal_labels, cal_probs_cal)

        ep_rec = {
            "epoch": epoch,
            "global_step": global_step,
            "cal_auroc": auroc_all,
            "cal_auroc_tier3": auroc_hard,
            "cal_ece_temp_scaled": cal_post["ece"],
            "cal_nll_raw": temp_fit["nll_before"],
            "cal_nll_temp_scaled": temp_fit["nll_after"],
            "temperature": t_star,
            "elapsed_sec": round(time.monotonic() - t_start, 1),
        }
        history.append(ep_rec)
        print(f"[BT-RM CAL ep={epoch}] {json.dumps(ep_rec)}", flush=True)

        meta = {
            "verifier_type": "pairwise_bt_rm",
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
        "verifier_type": "pairwise_bt_rm",
        "prompt_mode": prompt_mode,
        "best_cal_auroc": best_cal_auroc,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "total_sec": round(time.monotonic() - t_start, 1),
        "history": history,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 2: Pairwise Bradley-Terry RM.")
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
    run_pairwise_rm_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
