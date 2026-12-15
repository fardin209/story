#!/usr/bin/env python3
"""Local LoRA fine-tuning script optimized for 4 GB VRAM GPUs (e.g., NVIDIA GTX 1650).

Features:
- Uses Bangla-friendly multilingual models (Qwen2.5-0.5B-Instruct by default)
- Masks prompt tokens (-100) so the model learns Bangla story generation cleanly
- Handles Turing (GTX 1650) fp16 + fp32 LoRA weights safely without GradScaler errors
- Gradient checkpointing + gradient accumulation to fit inside 4 GB VRAM
- Saves adapter weights + training_metadata.json for one-click loading in app.py

Usage:
    python scripts/train_local.py
    python scripts/train_local.py --smoke-test
    python scripts/train_local.py --profile local_4gb_qwen3_06b --epochs 4
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import sys
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from story_ai.config import HARDWARE_PROFILES, OUTPUTS_DIR, PROCESSED_DATA_DIR, TrainingConfig
from story_ai.formatting import apply_chat_template_safe


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {path}.\n"
            "Run `python scripts/prepare_dataset.py` first!"
        )
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Bangla category-based story generator locally with LoRA."
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="local_4gb_qwen05b",
        choices=list(HARDWARE_PROFILES.keys()),
        help="Hardware/model preset profile (default: local_4gb_qwen05b).",
    )
    parser.add_argument("--base-model", type=str, default=None, help="Override base HuggingFace model ID.")
    parser.add_argument(
        "--prompt-format",
        type=str,
        default=None,
        choices=["chat", "completion"],
        help="Override prompt format ('chat' for Instruct models, 'completion' for base models).",
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=PROCESSED_DATA_DIR / "train.jsonl",
        help="Path to processed train.jsonl.",
    )
    parser.add_argument(
        "--val-file",
        type=Path,
        default=PROCESSED_DATA_DIR / "val.jsonl",
        help="Path to processed val.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "local-lora",
        help="Directory to save the trained LoRA adapter.",
    )
    parser.add_argument("--max-seq-length", type=int, default=None, help="Max token sequence length.")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs (default: 3.0).")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional hard cap on optimizer steps.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4).")
    parser.add_argument("--lora-r", type=int, default=None, help="LoRA rank r.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--use-4bit", action="store_true", help="Enable 4-bit QLoRA (requires bitsandbytes).")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 5-step training sanity check to verify GPU/pipeline before full training.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    profile = HARDWARE_PROFILES[args.profile]
    cfg = TrainingConfig(
        base_model=args.base_model or profile["base_model"],
        prompt_format=args.prompt_format or profile["prompt_format"],
        train_file=str(args.train_file),
        val_file=str(args.val_file),
        output_dir=str(args.output_dir),
        max_seq_length=args.max_seq_length or profile["max_seq_length"],
        per_device_train_batch_size=profile["per_device_train_batch_size"],
        gradient_accumulation_steps=args.grad_accum or profile["gradient_accumulation_steps"],
        num_train_epochs=args.epochs,
        max_steps=5 if args.smoke_test else args.max_steps,
        learning_rate=args.lr,
        lora_r=args.lora_r or profile["lora_r"],
        lora_alpha=(args.lora_r * 2) if args.lora_r else profile["lora_alpha"],
        use_4bit=args.use_4bit or profile.get("use_4bit", False),
        seed=args.seed,
        logging_steps=1,
        eval_steps=5 if args.smoke_test else 10,
        save_steps=5 if args.smoke_test else 25,
    )
    if "lora_target_modules" in profile:
        cfg.lora_target_modules = list(profile["lora_target_modules"])
    return cfg


def main() -> int:
    args = parse_args()
    cfg = build_config(args)

    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    except ImportError as exc:
        print(
            f"[ERROR] Missing required ML library: {exc}\n"
            "Set up the virtual environment first:\n"
            "  python -m venv .venv\n"
            "  .venv\\Scripts\\pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            "  .venv\\Scripts\\pip install -r requirements.txt"
        )
        return 1

    train_rows = _load_jsonl(Path(cfg.train_file))
    val_rows = _load_jsonl(Path(cfg.val_file)) if Path(cfg.val_file).exists() else []
    if not train_rows:
        print("[ERROR] train.jsonl is empty. Run prepare_dataset.py with valid Bangla stories.")
        return 1

    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8
    use_fp16 = use_cuda and not use_bf16

    print("\n=== StoryForge AI (Bangla) — Local LoRA Training ===")
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Device        : CUDA — {gpu_name} ({vram_gb:.1f} GB VRAM)")
        print(f"Precision     : {'bf16' if use_bf16 else 'fp16 (Turing-safe with fp32 LoRA)'}")
    else:
        print("Device        : CPU (CUDA not detected in PyTorch — training will be slow)")
        print("Precision     : fp32")
    print(f"Base model    : {cfg.base_model}")
    print(f"Prompt format : {cfg.prompt_format}")
    print(f"Train / Val   : {len(train_rows)} / {len(val_rows)} Bangla stories", flush=True)
    print(f"Max seq len   : {cfg.max_seq_length} tokens", flush=True)
    print(f"Output dir    : {cfg.output_dir}\n", flush=True)
    print("[TRAIN_STAGE] phase=tokenizer pct=5 msg=টোকেনাইজার ও ডেটাসেট প্রস্তুত হচ্ছে...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    class BanglaStoryDataset(Dataset):
        """Tokenizes Bangla story examples and masks prompt tokens with -100."""

        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.samples: list[dict[str, list[int]]] = []
            for row in rows:
                encoded = self._encode_row(row)
                if encoded is not None:
                    self.samples.append(encoded)

        def _encode_row(self, row: dict[str, Any]) -> dict[str, list[int]] | None:
            if cfg.prompt_format == "chat" and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                messages = row["messages"]
                prompt_messages = messages[:-1]
                prompt_text = apply_chat_template_safe(
                    tokenizer, prompt_messages, add_generation_prompt=True
                )
                full_text = apply_chat_template_safe(
                    tokenizer, messages, add_generation_prompt=False
                )
                prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                full_ids = tokenizer(
                    full_text,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=cfg.max_seq_length,
                )["input_ids"]
                if tokenizer.eos_token_id is not None and (not full_ids or full_ids[-1] != tokenizer.eos_token_id):
                    if len(full_ids) < cfg.max_seq_length:
                        full_ids.append(tokenizer.eos_token_id)

                prompt_len = min(len(prompt_ids), len(full_ids))
                labels = [-100] * prompt_len + full_ids[prompt_len:]
            else:
                text = row["text"]
                full_ids = tokenizer(
                    text,
                    truncation=True,
                    max_length=cfg.max_seq_length,
                )["input_ids"]
                labels = list(full_ids)

            # Skip samples where no target tokens remain after truncation
            if not any(tok != -100 for tok in labels):
                return None

            return {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> dict[str, list[int]]:
            return self.samples[idx]

    train_dataset = BanglaStoryDataset(train_rows)
    val_dataset = BanglaStoryDataset(val_rows) if val_rows else None

    if len(train_dataset) == 0:
        print("[ERROR] No usable training sequences after tokenization. Increase --max-seq-length.")
        return 1

    print("[TRAIN_STAGE] phase=model pct=10 msg=বেস মডেল GPU-তে লোড হচ্ছে...", flush=True)

    # Disable external HF hub kernel downloads so local training runs reliably offline
    model_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if "use_kernels" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters or True:
        model_kwargs["use_kernels"] = False

    if cfg.use_4bit and use_cuda:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
            )
            model_kwargs["device_map"] = "auto"
        except Exception as exc:
            print(f"[WARNING] 4-bit quantization unavailable ({exc}); falling back to fp16/fp32.")
            cfg.use_4bit = False

    if not cfg.use_4bit:
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
        try:
            model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype, **model_kwargs)
        except TypeError:
            model_kwargs.pop("use_kernels", None)
            model = AutoModelForCausalLM.from_pretrained(cfg.base_model, torch_dtype=dtype, **model_kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
        except TypeError:
            model_kwargs.pop("use_kernels", None)
            model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    if hasattr(model, "set_use_kernels"):
        try:
            model.set_use_kernels(False)
        except Exception:
            pass
    model.config.use_cache = False

    if not cfg.use_4bit and use_cuda:
        model.to("cuda")

    if cfg.use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
    elif cfg.gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Keep trainable LoRA weights in fp32 so PyTorch fp16 GradScaler works safely on GTX 1650
    if use_fp16:
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.float()

    model.print_trainable_parameters()

    def collate_fn(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_input_ids = []
        batch_mask = []
        batch_labels = []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

    # Handle transformers 4.x vs 5.x TrainingArguments differences
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
    warmup_key = "warmup_ratio" if "warmup_ratio" in ta_sig else "warmup_steps"
    has_val = val_dataset is not None and len(val_dataset) > 0

    training_kwargs: dict[str, Any] = {
        "output_dir": cfg.output_dir,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "learning_rate": cfg.learning_rate,
        warmup_key: cfg.warmup_ratio if warmup_key == "warmup_ratio" else max(1, int(cfg.warmup_ratio * 20)),
        "weight_decay": cfg.weight_decay,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "fp16": use_fp16,
        "bf16": use_bf16,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "save_total_limit": 2,
        eval_key: "steps" if has_val else "no",
        "eval_steps": cfg.eval_steps if has_val else None,
        "seed": cfg.seed,
        "report_to": "none",
        "dataloader_pin_memory": use_cuda,
        "remove_unused_columns": False,
    }
    if cfg.gradient_checkpointing:
        ckpt_key = "activation_checkpointing" if "activation_checkpointing" in ta_sig else "gradient_checkpointing"
        ckpt_kw_key = (
            "activation_checkpointing_kwargs"
            if "activation_checkpointing_kwargs" in ta_sig
            else "gradient_checkpointing_kwargs"
        )
        training_kwargs[ckpt_key] = True
        if ckpt_kw_key in ta_sig:
            training_kwargs[ckpt_kw_key] = {"use_reentrant": False}

    training_args = TrainingArguments(**training_kwargs)

    class _StructuredProgressCallback(TrainerCallback):
        """Emits fine-grained, machine-readable progress lines every micro-step and step."""

        def __init__(self) -> None:
            self._substeps_done = 0
            self._total_substeps = 0

        def on_train_begin(self, args, state, control, **kwargs):
            max_steps = max(1, int(state.max_steps or 1))
            grad_acc = max(1, int(args.gradient_accumulation_steps or 1))
            self._total_substeps = max_steps * grad_acc
            self._substeps_done = 0
            print(
                f"[TRAIN_BEGIN] total_steps={max_steps} total_substeps={self._total_substeps} "
                f"epochs={float(args.num_train_epochs):.1f}",
                flush=True,
            )

        def on_substep_end(self, args, state, control, **kwargs):
            self._substeps_done += 1
            max_steps = max(1, int(state.max_steps or 1))
            total_sub = max(self._substeps_done, self._total_substeps, 1)
            print(
                f"[TRAIN_SUBSTEP] substep={self._substeps_done} total_substeps={total_sub} "
                f"step={state.global_step} total_steps={max_steps} epoch={state.epoch or 0.0:.2f}",
                flush=True,
            )

        def on_step_end(self, args, state, control, **kwargs):
            max_steps = max(1, int(state.max_steps or 1))
            grad_acc = max(1, int(args.gradient_accumulation_steps or 1))
            # Keep substep counter aligned even if grad_accum == 1 (where on_substep_end may not fire)
            self._substeps_done = max(self._substeps_done, int(state.global_step) * grad_acc)
            total_sub = max(self._substeps_done, self._total_substeps, 1)
            print(
                f"[TRAIN_SUBSTEP] substep={self._substeps_done} total_substeps={total_sub} "
                f"step={state.global_step} total_steps={max_steps} epoch={state.epoch or 0.0:.2f}",
                flush=True,
            )

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if "loss" in logs:
                print(
                    f"[TRAIN_PROGRESS] step={state.global_step} total={state.max_steps} "
                    f"epoch={state.epoch or 0.0:.2f} loss={float(logs['loss']):.4f}",
                    flush=True,
                )
            if "eval_loss" in logs:
                print(f"[TRAIN_EVAL] eval_loss={float(logs['eval_loss']):.4f}", flush=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if has_val else None,
        data_collator=collate_fn,
        callbacks=[_StructuredProgressCallback()],
    )

    train_result = trainer.train()
    print("[TRAIN_STAGE] phase=saving pct=96 msg=ভ্যালিডেশন ও নতুন LoRA অ্যাডাপ্টার সেভ হচ্ছে...", flush=True)
    eval_metrics = trainer.evaluate() if has_val else {}

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    cfg.save(out_dir / "training_config.json")

    categories = sorted(
        {row.get("metadata", {}).get("category", "") for row in train_rows if row.get("metadata", {}).get("category")}
    )
    metadata = {
        "language": "bn",
        "base_model": cfg.base_model,
        "prompt_format": cfg.prompt_format,
        "categories": categories,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset) if has_val else 0,
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics["eval_loss"]), 4) if "eval_loss" in eval_metrics else None,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Training Complete! ===")
    print(f"Saved Bangla LoRA adapter to: {out_dir}")
    print(f"Final train loss            : {metadata['train_loss']}")
    if metadata["eval_loss"] is not None:
        print(f"Final eval loss             : {metadata['eval_loss']}")
    print("Launch the web UI with      : python app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
