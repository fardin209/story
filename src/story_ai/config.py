"""Configuration defaults and hardware profiles for StoryForge AI (Bangla Edition)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
SAVED_STORIES_DIR = PROJECT_ROOT / "saved_stories"

DEFAULT_SYSTEM_PROMPT = (
    "তুমি একজন দক্ষ বাংলা প্রাপ্তবয়স্ক কল্পকাহিনি লেখক। পাঠক বাংলায় অথবা বাংলিশে "
    "(Banglish / Romanized Bengali, যেমন: 'brishtir raate romantic golpo', 'nayok rafi') "
    "যেকোনোভাবে ক্যাটাগরি, মেজাজ, চরিত্র বা মূল ভাবনা দিলে তা নিখুঁতভাবে বুঝে শুরু থেকে শেষ পর্যন্ত "
    "একটি পূর্ণাঙ্গ, সাবলীল, আবেগঘন ও সুগঠিত বাংলা গল্প লেখো। প্রথমে '# শিরোনাম' দিয়ে শুরু করে "
    "কয়েকটি সুন্দর অনুচ্ছেদে চরিত্রের গভীরতা, পরিবেশের বর্ণনা ও স্বাভাবিক বাংলা সংলাপ ফুটিয়ে তোলো। "
    "অবশ্যই শুধুমাত্র শুদ্ধ বাংলা লিপিতে লিখবে — ইংরেজি, চাইনিজ, হিন্দি, বাংলিশ বা অন্য কোনো ভাষার একটি শব্দও ব্যবহার করবে না।"
)

BANGLISH_OUTPUT_SYSTEM_PROMPT = (
    "Tumi ekjon dokkho Bangla adult fiction lekhok. Pathok Bangla ba Banglish jevabei "
    "category, tone, character ba premise dik, ta bhalo kore bujhe shuru theke shesh porjonto "
    "ekti shundor, emotionally engaging ebong shugothito golpo lekho. Prothome '# Title' diye "
    "shuru kore koyekti sundor paragraph-e shabhabik Banglish (Romanized Bengali) bhashay "
    "golpoti sampurno lekho."
)

LENGTH_BUCKETS: dict[str, tuple[int, int]] = {
    "ছোট (Short)": (80, 350),
    "মাঝারি (Medium)": (351, 1000),
    "বড় (Long)": (1001, 12000),
}

LENGTH_ALIASES: dict[str, str] = {
    "short": "ছোট (Short)",
    "ছোট": "ছোট (Short)",
    "ছোট (short)": "ছোট (Short)",
    "medium": "মাঝারি (Medium)",
    "মাঝারি": "মাঝারি (Medium)",
    "মাঝারি (medium)": "মাঝারি (Medium)",
    "long": "বড় (Long)",
    "বড়": "বড় (Long)",
    "বড় (long)": "বড় (Long)",
}

# Bangla text typically uses more tokens per word than English (~2.5-3.5 tokens/word on Qwen/Gemma)
LENGTH_TOKEN_TARGETS: dict[str, int] = {
    "ছোট (Short)": 700,
    "মাঝারি (Medium)": 1400,
    "বড় (Long)": 2400,
}

DEFAULT_CATEGORIES: list[str] = [
    "রোমান্টিক গল্প",
    "থ্রিলার ও রহস্য",
    "ভৌতিক ও অতিপ্রাকৃত",
    "সামাজিক ও আবেগঘন",
    "কল্পবিজ্ঞান",
    "ডার্ক ফ্যান্টাসি",
]

DEFAULT_TONES: list[str] = [
    "রোমান্টিক ও আবেগঘন",
    "অন্তরঙ্গ ও সংবেদনশীল",
    "রহস্যময় ও টানটান",
    "গা ছমছমে ও ভৌতিক",
    "বাস্তবধর্মী ও গভীর",
    "হালকা ও রসিক",
]


@dataclass
class TrainingConfig:
    """Hyperparameters for Bangla LoRA / QLoRA fine-tuning."""

    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt_format: str = "chat"  # "chat" or "completion"
    train_file: str = str(PROCESSED_DATA_DIR / "train.jsonl")
    val_file: str = str(PROCESSED_DATA_DIR / "val.jsonl")
    output_dir: str = str(OUTPUTS_DIR / "local-lora")

    # Sequence & batch sizing (tuned for GTX 1650 4 GB VRAM by default)
    # Note: Bangla needs slightly longer token windows per word than English
    max_seq_length: int = 768
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 3.0
    max_steps: int = -1

    # Optimization
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    gradient_checkpointing: bool = True

    # LoRA parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Quantization & precision
    use_4bit: bool = False  # True on Colab/Linux with bitsandbytes; False for safe local Windows fallback
    seed: int = 42
    logging_steps: int = 5
    eval_steps: int = 25
    save_steps: int = 50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


@dataclass
class GenerationConfig:
    """Controls Bangla story sampling behavior at inference time."""

    max_new_tokens: int = 1000
    temperature: float = 0.82
    top_p: float = 0.92
    top_k: int = 50
    repetition_penalty: float = 1.12
    seed: int = -1  # -1 means random seed


# Models chosen specifically for strong Bangla (Bengali) UTF-8 tokenization and generation
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "local_4gb_qwen05b": {
        "description": "Local GTX 1650 (4 GB VRAM) — Qwen2.5-0.5B-Instruct LoRA (ungated, solid Bangla tokenizer)",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "prompt_format": "chat",
        "max_seq_length": 768,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_4bit": False,
    },
    "local_4gb_qwen3_06b": {
        "description": "Local GTX 1650 (4 GB VRAM) — Qwen3-0.6B LoRA (newer multilingual Bangla support)",
        "base_model": "Qwen/Qwen3-0.6B",
        "prompt_format": "chat",
        "max_seq_length": 768,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "lora_r": 16,
        "lora_alpha": 32,
        "use_4bit": False,
    },
    "colab_t4_qwen3b": {
        "description": "Colab T4 (16 GB) — Qwen2.5-3B-Instruct QLoRA (ungated; Q4 GGUF runs locally on GTX 1650!)",
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "prompt_format": "chat",
        "max_seq_length": 2048,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "lora_r": 32,
        "lora_alpha": 64,
        "use_4bit": True,
    },
    "colab_t4_qwen7b": {
        "description": "Colab T4 (16 GB) — Qwen2.5-7B-Instruct QLoRA (ungated, strong Bangla fluency)",
        "base_model": "Qwen/Qwen2.5-7B-Instruct",
        "prompt_format": "chat",
        "max_seq_length": 2048,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "lora_r": 32,
        "lora_alpha": 64,
        "use_4bit": True,
    },
    "colab_t4_gemma2_9b": {
        "description": "Colab T4 (16 GB) — Gemma-2-9B-IT QLoRA (best-in-class Bangla prose; requires free HF token)",
        "base_model": "google/gemma-2-9b-it",
        "prompt_format": "chat",
        "max_seq_length": 2048,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "lora_r": 32,
        "lora_alpha": 64,
        "use_4bit": True,
    },
    "colab_t4_gemma3_4b": {
        "description": "Colab T4 (16 GB) — Gemma-3-4B-IT QLoRA (excellent Bangla + Q4 GGUF fits GTX 1650!; requires HF token)",
        "base_model": "google/gemma-3-4b-it",
        "prompt_format": "chat",
        "max_seq_length": 2048,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "lora_r": 32,
        "lora_alpha": 64,
        "use_4bit": True,
    },
}
