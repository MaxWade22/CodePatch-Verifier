"""Model 3: Generative Critique-RM Trainer (Assistant-Only Masked LM-Head QLoRA SFT -> Lossless BF16 Merge).

Key 4090 24GB optimizations:
  - Strictly supervises ONLY assistant tokens (<critique>...</critique> + <verdict>PASS|FAIL</verdict> + <|im_end|>).
  - Projects lm_head ONLY on supervised token positions (~10x LM-head VRAM reduction).
  - Zero-padding bs=1 passes attention_mask=None (O(L) Flash-SDPA) + frozen embed/lm_head kept in BF16.
  - Performs lossless offline CPU BF16 merge so vLLM 0.12.0 serves Model 3 with Prefix Caching & logprobs=20.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from data.simulate_weak_oracle import load_jsonl
from verifier.prompt_builder import assert_split_no_repo_leakage

IGNORE_INDEX = -100


@dataclass
class CritiqueSFTItem:
    task_id: str
    input_ids: List[int]
    labels: List[int]
    supervised_tokens: int


def build_assistant_only_example(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 4096,
) -> CritiqueSFTItem | None:
    """Build exact Qwen ChatML input_ids and labels with label=-100 on system & user turns."""
    if len(messages) < 3 or messages[-1]["role"] != "assistant":
        return None
    prompt_msgs = list(messages[:-1])
    assistant_text = str(messages[-1]["content"]).strip()

    if hasattr(tokenizer, "apply_chat_template"):
        prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    else:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in prompt_msgs]
        prompt_str = "".join(parts) + "<|im_start|>assistant\n"

    prompt_ids: List[int] = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    eos_tok = tokenizer.eos_token or "<|im_end|>"
    ans_ids: List[int] = list(tokenizer.encode(assistant_text + eos_tok, add_special_tokens=False))
    if not ans_ids:
        return None

    # If prompt + answer exceeds max_seq_len, trim prompt middle while keeping full assistant target intact!
    if len(prompt_ids) + len(ans_ids) > max_seq_len:
        budget = max_seq_len - len(ans_ids)
        if budget < 256:
            return None
        head = budget // 3
        tail = budget - head
        prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]

    input_ids = prompt_ids + ans_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + list(ans_ids)
    assert len(input_ids) == len(labels)
    assert all(lb == IGNORE_INDEX for lb in labels[: len(prompt_ids)])
    assert all(lb != IGNORE_INDEX for lb in labels[len(prompt_ids) :])
    return CritiqueSFTItem(task_id="", input_ids=input_ids, labels=labels, supervised_tokens=len(ans_ids))


def _unwrap_backbone_and_lm_head(model: Any) -> Tuple[Any, Any]:
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "peft_config") and hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    return m.model, m.lm_head


def _cosine_mult(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def run_generative_rm_training(cfg: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    model_path = str(cfg["model_name_or_path"])
    rows = load_jsonl(cfg["train_file"])
    assert_split_no_repo_leakage(rows, split_name="grm_critique_train")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_seq_len = int(cfg.get("max_seq_len", 4096))
    items: List[CritiqueSFTItem] = []
    for r in rows:
        it = build_assistant_only_example(r.get("messages") or [], tokenizer, max_seq_len=max_seq_len)
        if it is not None:
            it.task_id = str(r.get("task_id", ""))
            items.append(it)

    lengths = sorted(len(x.input_ids) for x in items)
    total_toks = sum(lengths)
    sup_toks = sum(x.supervised_tokens for x in items)
    stats = {
        "input_rows": len(rows),
        "kept_items": len(items),
        "tok_p50": lengths[len(lengths) // 2] if lengths else 0,
        "tok_p90": lengths[int(0.9 * (len(lengths) - 1))] if lengths else 0,
        "tok_max": lengths[-1] if lengths else 0,
        "supervised_ratio": round(sup_toks / max(1, total_toks), 4),
    }
    print("=== Generative Critique-RM Dataset Stats ===")
    print(json.dumps(stats, indent=2), flush=True)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if dry_run:
        print("[DRY-RUN PASS] Assistant-only loss mask & zero-leakage checks passed.")
        return stats

    kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": str(cfg.get("attn_implementation", "sdpa")),
        "trust_remote_code": True,
    }
    if cfg.get("qlora", True):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.config.use_cache = False

    if cfg.get("qlora", True):
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # Keep frozen embed_tokens & lm_head in BF16 (saves ~2.2 GB on untied 7B!)
        for mod in (model.model.embed_tokens, model.lm_head):
            if hasattr(mod, "weight") and not mod.weight.requires_grad:
                mod.to(torch.bfloat16)

    lora_cfg = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("lora_target_modules", "all-linear"),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if cfg.get("gradient_checkpointing", True) and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    base_lr = float(cfg.get("learning_rate", 8e-5))
    wd = float(cfg.get("weight_decay", 0.01))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if str(cfg.get("optim", "paged_adamw_8bit")) == "paged_adamw_8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=base_lr, weight_decay=wd, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=wd, betas=(0.9, 0.999))

    epochs = int(math.ceil(float(cfg.get("num_train_epochs", 3.0))))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    logging_steps = int(cfg.get("logging_steps", 10))
    total_steps = math.ceil(len(items) / grad_accum) * epochs
    warmup_steps = max(1, int(total_steps * float(cfg.get("warmup_ratio", 0.08))))

    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    device = next(trainable_params[0] for _ in [0]).device
    global_step = 0
    t_start = time.monotonic()
    last_loss = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(items)))
        random.Random(seed + epoch).shuffle(order)

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        micro = 0

        for pos_i, idx in enumerate(order):
            it = items[idx]
            x = torch.tensor([it.input_ids], dtype=torch.long, device=device)
            y = torch.tensor([it.labels], dtype=torch.long, device=device)

            rem = len(order) - (pos_i - micro)
            cur_window = min(grad_accum, rem)

            # Masked LM-head forward: project ONLY supervised assistant token positions!
            hidden = backbone(input_ids=x, attention_mask=None, use_cache=False).last_hidden_state
            shift_h = hidden[:, :-1, :]
            shift_y = y[:, 1:]
            sup_mask = shift_y != IGNORE_INDEX
            active_h = shift_h[sup_mask]
            active_y = shift_y[sup_mask]
            active_logits = lm_head(active_h.to(lm_head.weight.dtype)).float()
            loss = F.cross_entropy(active_logits, active_y, reduction="mean") / float(cur_window)
            loss.backward()

            accum_loss += float(loss.item())
            micro += 1

            if micro == cur_window:
                lr_mult = _cosine_mult(global_step, total_steps, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = base_lr * lr_mult
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                last_loss = accum_loss

                if global_step % logging_steps == 0 or global_step == total_steps:
                    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[GRM ep={epoch}/{epochs} step={global_step}/{total_steps}] "
                        f"loss={accum_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} peak_vram={peak_gb:.2f}GB",
                        flush=True,
                    )
                accum_loss = 0.0
                micro = 0

    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    if cfg.get("save_merged", True):
        merged_dir = output_dir / "final_merged"
        print("[GRM MERGE] Freeing 4-bit GPU model & merging LoRA into BF16 base on CPU...", flush=True)
        del model, backbone, lm_head, optimizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cpu_base = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True
        )
        cpu_peft = PeftModel.from_pretrained(cpu_base, str(adapter_dir))
        merged = cpu_peft.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
        print(f"[SAVED] Merged Generative Critique-RM weights -> {merged_dir}", flush=True)

    summary = {
        "verifier_type": "generative_critique_rm",
        "final_loss": round(last_loss, 4),
        "peak_vram_gb": peak_vram,
        "total_sec": round(time.monotonic() - t_start, 1),
        "dataset_stats": stats,
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model 3: Generative Critique-RM.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train-file", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.train_file:
        cfg["train_file"] = args.train_file
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    run_generative_rm_training(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
