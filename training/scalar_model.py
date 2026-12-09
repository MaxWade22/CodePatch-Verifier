"""Shared QLoRA Scalar Verifier architecture (Qwen2.5-Coder-7B backbone + FP32 Linear score head).

Optimizations for RTX 4090 24GB:
  - Loads ``AutoModel`` (decoder backbone ONLY, omitting 152K-vocab ``lm_head`` -> saves ~1.1 GB VRAM).
  - 4-bit NF4 double-quant QLoRA (all-linear) + frozen ``embed_tokens`` kept in BF16 (~1.1 GB saved).
  - Zero-padding ``bs=1`` passes ``attention_mask=None`` so Qwen2 stays on O(L) Flash-SDPA fast path.
  - Supports exact two-phase chain-rule backward for Pairwise Bradley-Terry RM so peak VRAM
    equals single-sequence (~10-12 GB), never 2x.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from verifier.prompt_builder import build_verifier_prompt


def format_verifier_chat_ids(
    row: Dict[str, Any],
    tokenizer: Any,
    prompt_mode: str,
    max_seq_len: int = 3584,
) -> List[int]:
    """Build wire-verified Verifier prompt, apply Qwen chat template, and smart-truncate if needed."""
    prompt = build_verifier_prompt(
        repo_name=str(row["repo_name"]),
        public_tests=row.get("public_tests") or [],
        public_initial_symptom=str(row.get("public_initial_symptom") or ""),
        source_context=str(row.get("source_context") or ""),
        unified_diff=str(row.get("unified_diff") or ""),
        mode=prompt_mode,
        public_pass=bool(row.get("public_pass", False)),
        public_test_output=str(row.get("public_test_output") or ""),
        hidden_failing_tests=row.get("hidden_failing_tests") or [],
        verify_no_leakage=True,
    )
    messages = [
        {"role": "system", "content": "You are an expert Python code patch verifier."},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = f"<|im_start|>system\nYou are an expert Python code patch verifier.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    ids: List[int] = list(tokenizer.encode(text, add_special_tokens=False))
    if len(ids) > max_seq_len:
        # Preserve head (instructions + issue) and tail (diff + weak-test log + assistant prompt)
        head_keep = max_seq_len // 3
        tail_keep = max_seq_len - head_keep
        ids = ids[:head_keep] + ids[-tail_keep:]
    return ids


def load_qlora_scalar_verifier(
    model_path: str,
    qlora: bool = True,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    lora_target_modules: str | List[str] = "all-linear",
    gradient_checkpointing: bool = True,
    attn_implementation: str = "sdpa",
) -> Tuple[Any, Any]:
    """Instantiate QLoRA Qwen2 backbone (no lm_head) + FP32 Linear(hidden_size, 1) score head."""
    import torch
    import torch.nn as nn
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModel, BitsAndBytesConfig

    kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    if qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}

    backbone = AutoModel.from_pretrained(model_path, **kwargs)
    backbone.config.use_cache = False

    if qlora:
        backbone = prepare_model_for_kbit_training(
            backbone,
            use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # Keep frozen embed_tokens in BF16 (saves ~1.1 GB on 7B!)
        emb = getattr(backbone, "embed_tokens", None)
        if emb is not None and hasattr(emb, "weight") and not emb.weight.requires_grad:
            emb.to(torch.bfloat16)
    elif gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    if gradient_checkpointing and hasattr(backbone, "enable_input_require_grads"):
        backbone.enable_input_require_grads()

    hidden_size = int(backbone.config.hidden_size)
    device = next(backbone.parameters()).device
    score_head = nn.Linear(hidden_size, 1, bias=True, device=device, dtype=torch.float32)
    nn.init.normal_(score_head.weight, mean=0.0, std=0.02)
    nn.init.zeros_(score_head.bias)
    return backbone, score_head


def load_trained_scalar_verifier(
    checkpoint_dir: str | Path,
    base_model_override: str = "",
    qlora: bool = True,
    attn_implementation: str = "sdpa",
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Reload a saved Scalar Verifier (QLoRA adapter + FP32 score_head + metadata/temperature)."""
    import torch
    import torch.nn as nn
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    ckpt = Path(checkpoint_dir)
    meta = json.loads((ckpt / "verifier_meta.json").read_text(encoding="utf-8"))
    base_path = base_model_override or str(meta["model_name_or_path"])

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt / "adapter"), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: Dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    if qlora:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}

    base = AutoModel.from_pretrained(base_path, **kwargs)
    base.config.use_cache = False
    backbone = PeftModel.from_pretrained(base, str(ckpt / "adapter"))
    backbone.eval()

    hidden_size = int(backbone.config.hidden_size)
    device = next(backbone.parameters()).device
    score_head = nn.Linear(hidden_size, 1, bias=True, device=device, dtype=torch.float32)
    head_state = torch.load(str(ckpt / "score_head.pt"), map_location=device, weights_only=True)
    score_head.load_state_dict(head_state)
    score_head.eval()
    return backbone, score_head, tokenizer, meta


def forward_scalar_logit(backbone: Any, score_head: Any, input_ids: Any) -> Any:
    """Zero-padding bs=1 forward returning scalar FP32 logit from the final token hidden state."""
    # input_ids: (1, L) on GPU -> attention_mask=None keeps O(L) Flash-SDPA active!
    out = backbone(input_ids=input_ids, attention_mask=None, use_cache=False)
    last_hidden = out.last_hidden_state[:, -1, :].float()  # (1, H)
    logit = score_head(last_hidden).squeeze(-1)  # (1,)
    return logit


def save_scalar_verifier(
    output_dir: Path,
    backbone: Any,
    score_head: Any,
    tokenizer: Any,
    meta: Dict[str, Any],
) -> None:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "adapter"
    backbone.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    torch.save(score_head.state_dict(), str(output_dir / "score_head.pt"))
    (output_dir / "verifier_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def score_dataset_logits(
    backbone: Any,
    score_head: Any,
    token_seqs: Sequence[List[int]],
) -> List[float]:
    """Run eval-mode inference over pre-tokenized sequences, returning raw FP32 logits."""
    import torch

    backbone.eval()
    score_head.eval()
    device = next(score_head.parameters()).device
    logits_out: List[float] = []
    with torch.no_grad():
        for ids in token_seqs:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            s = forward_scalar_logit(backbone, score_head, x)
            logits_out.append(float(s.item()))
    return logits_out
