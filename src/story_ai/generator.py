"""Multi-backend Bangla story inference engine & library helpers.

Supports three local inference backends behind one interface:
1. `transformers` — HuggingFace CausalLM + optional local/Colab LoRA adapter
2. `gguf`         — Local quantized .gguf models via llama-cpp-python (ideal for GTX 1650!)
3. `ollama`       — Local Ollama server via stdlib HTTP streaming (zero extra deps)
"""

from __future__ import annotations

from datetime import datetime
import inspect
import json
from pathlib import Path
import re
from threading import Event, Thread
from typing import Any, Iterator
import urllib.error
import urllib.request

from story_ai.bangla_constraint import (
    BanglaDFATable,
    build_bangla_dfa_table,
    create_bangla_logits_processor,
    strip_non_bangla_script,
)
from story_ai.config import (
    BANGLISH_OUTPUT_SYSTEM_PROMPT,
    DEFAULT_CATEGORIES,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TONES,
    GenerationConfig,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    SAVED_STORIES_DIR,
)
from story_ai.formatting import (
    StoryRequest,
    apply_chat_template_safe,
    build_continuation_messages,
    build_user_prompt,
    clean_generated_text,
    count_words,
    format_completion_prompt,
)


BANGLA_STORY_STARTERS: dict[str, list[dict[str, str]]] = {
    "রোমান্টিক গল্প": [
        {
            "title": "ধানমন্ডির বৃষ্টিভেজা ক্যাফে",
            "tone": "রোমান্টিক ও আবেগঘন",
            "tags": "বৃষ্টি, পুরোনো প্রেম, ঢাকা",
            "premise": "পাঁচ বছর পর বর্ষার সন্ধ্যায় পুরোনো এক ক্যাফেতে হঠাৎ দেখা হয় নিহা ও রাফির।",
        },
        {
            "title": "রাতের ট্রেনের সহযাত্রী",
            "tone": "অন্তরঙ্গ ও সংবেদনশীল",
            "tags": "রেলভ্রমণ, রাত, অচেনা আকর্ষণ",
            "premise": "চট্টগ্রামগামী রাতের ট্রেনের এসি কামরায় দীর্ঘ আলাপে কাছাকাছি আসে দুই অচেনা প্রাপ্তবয়স্ক মানুষ।",
        },
    ],
    "থ্রিলার ও রহস্য": [
        {
            "title": "পুরান ঢাকার বন্ধ তালা",
            "tone": "রহস্যময় ও টানটান",
            "tags": "গোয়েন্দা, পুরান ঢাকা, গুপ্তচিঠি",
            "premise": "এক প্রবীণ সাংবাদিকের মৃত্যুর পর তার আলমারির ভেতর পাওয়া যায় লাল কালিতে লেখা এক সাংকেতিক ডায়েরি।",
        },
        {
            "title": "রাত দুটোর অচেনা ফোনকল",
            "tone": "রহস্যময় ও টানটান",
            "tags": "ষড়যন্ত্র, রাত, আইনজীবী",
            "premise": "আদালতে যাওয়ার আগের রাতে এক অজানা নম্বর থেকে ফোন পেয়ে কর্পোরেট আইনজীবী নাদিয়া জানতে পারে তার ফাইলটি জাল।",
        },
    ],
    "ভৌতিক ও অতিপ্রাকৃত": [
        {
            "title": "বটতলার জমিদারবাড়ি",
            "tone": "গা ছমছমে ও ভৌতিক",
            "tags": "পুরোনো বাড়ি, অতিপ্রাকৃত, গ্রামবাংলা",
            "premise": "অমাবস্যার রাতে তথ্যচিত্রের শুটিং করতে গিয়ে প্রাচীন জমিদারবাড়ির দোতলায় নূপুরের শব্দ শোনে দুই বন্ধু।",
        },
        {
            "title": "কুয়াশাঘেরা খেয়াঘাট",
            "tone": "গা ছমছমে ও ভৌতিক",
            "tags": "নদী, কুয়াশা, নিঃশব্দ মাঝি",
            "premise": "শীতের মধ্যরাতে শেষ লঞ্চ মিস করে এক নিঃশব্দ মাঝির নৌকায় নদী পার হতে গিয়ে অদ্ভুত অভিজ্ঞতার মুখে পড়ে ফারহান।",
        },
    ],
    "সামাজিক ও আবেগঘন": [
        {
            "title": "অব্যক্ত চিঠির বাক্স",
            "tone": "বাস্তবধর্মী ও গভীর",
            "tags": "পরিবার, স্মৃতি, জীবনবোধ",
            "premise": "পুরোনো বাড়ি ছাড়ার আগে স্টোররুম থেকে মায়ের না-পাঠানো একগোছা নীল খামের চিঠি খুঁজে পায় অরিত্র।",
        },
    ],
    "কল্পবিজ্ঞান": [
        {
            "title": "স্মৃতির বণিক: ঢাকা ২০৮৪",
            "tone": "বাস্তবধর্মী ও গভীর",
            "tags": "ভবিষ্যৎ ঢাকা, স্মৃতি, সাইবারপাঙ্ক",
            "premise": "২০৮৪ সালের ঢাকায় যেখানে সুখস্মৃতি বিক্রি হয়, সেখানে এক স্মৃতি-সংগ্রাহকের হাতে আসে নব্বইয়ের দশকের বিরল এক বর্ষার দুপুর।",
        },
    ],
    "ডার্ক ফ্যান্টাসি": [
        {
            "title": "নক্ষত্রহীন প্রাসাদের শপথ",
            "tone": "রহস্যময় ও টানটান",
            "tags": "প্রাচীন শাপ, জাদু, নিষিদ্ধ রাজ্য",
            "premise": "শতবর্ষী এক অভিশাপ ভাঙতে নিষিদ্ধ নগরের তোরণ পেরিয়ে অচেনা রক্ষীর মুখোমুখি হয় এক বিদ্রোহী নাবিক।",
        },
    ],
}


def discover_lora_adapters(outputs_dir: Path = OUTPUTS_DIR) -> list[str]:
    """Find trained LoRA adapter directories under outputs/."""
    if not outputs_dir.exists():
        return []
    found: list[str] = []
    for child in sorted(outputs_dir.iterdir()):
        if child.is_dir() and (
            (child / "adapter_config.json").exists() or (child / "training_metadata.json").exists()
        ):
            found.append(str(child))
    return found


def discover_gguf_models(models_dir: Path = MODELS_DIR) -> list[str]:
    """Find .gguf model files under models/."""
    if not models_dir.exists():
        return []
    return [str(p) for p in sorted(models_dir.rglob("*.gguf"))]


def load_dataset_stats(processed_dir: Path = PROCESSED_DATA_DIR) -> dict[str, Any] | None:
    """Load dataset_stats.json if dataset preparation has been run."""
    stats_path = processed_dir / "dataset_stats.json"
    if not stats_path.exists():
        return None
    try:
        return json.loads(stats_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_available_categories(processed_dir: Path = PROCESSED_DATA_DIR) -> list[str]:
    """Return dataset categories merged with Bangla defaults."""
    stats = load_dataset_stats(processed_dir)
    cats: list[str] = []
    if stats and isinstance(stats.get("categories"), dict):
        cats.extend(stats["categories"].keys())
    for default_cat in DEFAULT_CATEGORIES:
        if default_cat not in cats:
            cats.append(default_cat)
    return cats


def load_available_tones(processed_dir: Path = PROCESSED_DATA_DIR) -> list[str]:
    """Return dataset tones merged with Bangla defaults."""
    stats = load_dataset_stats(processed_dir)
    tones: list[str] = []
    if stats and isinstance(stats.get("tones"), dict):
        tones.extend(stats["tones"].keys())
    for default_tone in DEFAULT_TONES:
        if default_tone not in tones:
            tones.append(default_tone)
    return tones


def save_story_markdown(req: StoryRequest, story_text: str, save_dir: Path = SAVED_STORIES_DIR) -> Path:
    """Save a generated Bangla story as a UTF-8 Markdown file."""
    save_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_cat = re.sub(r"[^\w\u0980-\u09FF-]+", "_", req.category).strip("_") or "story"
    file_path = save_dir / f"{ts}_{safe_cat}.md"

    header_lines = [
        f"# {req.title.strip() if req.title.strip() else req.category}",
        "",
        f"- **ক্যাটাগরি:** {req.category}",
    ]
    if req.tone:
        header_lines.append(f"- **মেজাজ:** {req.tone}")
    if req.length:
        header_lines.append(f"- **দৈর্ঘ্য:** {req.length}")
    if req.tags:
        header_lines.append(f"- **ট্যাগ:** {', '.join(req.tags)}")
    if req.characters:
        header_lines.append(f"- **চরিত্র:** {req.characters}")
    if req.setting:
        header_lines.append(f"- **পটভূমি:** {req.setting}")
    if req.premise:
        header_lines.append(f"- **মূল ভাবনা:** {req.premise}")
    header_lines.append(f"- **শব্দ সংখ্যা:** {count_words(story_text)}")
    header_lines.extend(["", "---", "", story_text.strip(), ""])

    file_path.write_text("\n".join(header_lines), encoding="utf-8")
    return file_path


def _parse_saved_markdown(path: Path) -> dict[str, Any]:
    """Extract structured title, metadata, and clean body from a saved story .md file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    parts = re.split(r"\r?\n---\r?\n", raw, maxsplit=1)
    header = parts[0] if len(parts) == 2 else ""
    body = parts[1].strip() if len(parts) == 2 else raw.strip()

    title = path.stem
    category = "সাধারণ গল্প"
    tone = ""
    length = ""
    tags = ""
    characters = ""
    setting = ""
    premise = ""

    for line in header.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
        elif stripped.startswith("- **ক্যাটাগরি:**"):
            category = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **মেজাজ:**"):
            tone = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **দৈর্ঘ্য:**"):
            length = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **ট্যাগ:**"):
            tags = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **চরিত্র:**"):
            characters = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **পটভূমি:**"):
            setting = stripped.split(":**", 1)[1].strip()
        elif stripped.startswith("- **মূল ভাবনা:**"):
            premise = stripped.split(":**", 1)[1].strip()

    plain_excerpt = re.sub(r"^#+\s*", "", body, flags=re.MULTILINE).replace("\n", " ").strip()
    if len(plain_excerpt) > 160:
        plain_excerpt = plain_excerpt[:160].rstrip() + "…"

    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return {
        "filename": path.name,
        "title": title,
        "category": category,
        "tone": tone,
        "length": length,
        "tags": tags,
        "characters": characters,
        "setting": setting,
        "premise": premise,
        "word_count": count_words(body),
        "excerpt": plain_excerpt,
        "body": body,
        "saved_at": mtime.strftime("%Y-%m-%d %H:%M"),
    }


def list_saved_stories_meta(save_dir: Path = SAVED_STORIES_DIR) -> list[dict[str, Any]]:
    """Return metadata summaries for all saved stories, newest first."""
    if not save_dir.exists():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(save_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = _parse_saved_markdown(path)
            meta_without_body = {k: v for k, v in meta.items() if k != "body"}
            items.append(meta_without_body)
        except Exception:
            continue
    return items


def read_saved_story(filename: str, save_dir: Path = SAVED_STORIES_DIR) -> dict[str, Any]:
    """Safely read a saved story markdown file by basename."""
    if Path(filename).name != filename or not filename.endswith(".md"):
        raise ValueError("Invalid story filename.")
    path = save_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Story not found: {filename}")
    return _parse_saved_markdown(path)


def delete_saved_story(filename: str, save_dir: Path = SAVED_STORIES_DIR) -> None:
    """Safely delete a saved story markdown file by basename."""
    if Path(filename).name != filename or not filename.endswith(".md"):
        raise ValueError("Invalid story filename.")
    path = save_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Story not found: {filename}")
    path.unlink()


class BanglaStoryEngine:
    """Manages model loading and streaming Bangla story generation."""

    def __init__(self) -> None:
        self.backend: str | None = None
        self.model_label: str = "কোনো মডেল লোড করা হয়নি"
        self.device_label: str = ""
        self.prompt_format: str = "chat"
        self.system_prompt: str = DEFAULT_SYSTEM_PROMPT

        # Transformers state
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self._bangla_dfa_table: BanglaDFATable | None = None

        # GGUF state
        self._llama: Any = None

        # Ollama state
        self._ollama_url: str = "http://localhost:11434"
        self._ollama_model: str = ""

    def get_hardware_info(self) -> dict[str, Any]:
        """Return detected GPU/CUDA status for UI display."""
        try:
            import torch

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                return {
                    "cuda": True,
                    "device": torch.cuda.get_device_name(0),
                    "vram_gb": round(props.total_memory / (1024**3), 1),
                    "torch_version": torch.__version__,
                }
            return {
                "cuda": False,
                "device": "CPU",
                "vram_gb": 0.0,
                "torch_version": torch.__version__,
            }
        except Exception:
            return {"cuda": False, "device": "CPU", "vram_gb": 0.0, "torch_version": ""}

    def get_status(self) -> dict[str, Any]:
        return {
            "loaded": self.backend is not None,
            "backend": self.backend,
            "model_label": self.model_label,
            "device": self.device_label,
            "prompt_format": self.prompt_format,
            "hardware": self.get_hardware_info(),
        }

    def unload(self) -> None:
        """Release currently loaded model weights from memory/VRAM."""
        self._hf_model = None
        self._hf_tokenizer = None
        self._bangla_dfa_table = None
        self._llama = None
        self.backend = None
        self.model_label = "কোনো মডেল লোড করা হয়নি"
        self.device_label = ""
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def load_transformers(
        self,
        base_model: str,
        adapter_path: str = "",
        prompt_format: str = "chat",
    ) -> str:
        """Load a HuggingFace model and optional PEFT LoRA adapter."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch/Transformers ইনস্টল করা নেই। README.md দেখে dependencies ইনস্টল করুন।"
            ) from exc

        self.unload()

        resolved_base = base_model.strip()
        resolved_format = prompt_format
        adapter_dir = Path(adapter_path.strip()) if adapter_path and adapter_path.strip() else None

        if adapter_dir and adapter_dir.exists():
            meta_file = adapter_dir / "training_metadata.json"
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if not resolved_base:
                    resolved_base = meta.get("base_model", "")
                resolved_format = meta.get("prompt_format", resolved_format)
            if not resolved_base:
                adapter_cfg = adapter_dir / "adapter_config.json"
                if adapter_cfg.exists():
                    resolved_base = json.loads(adapter_cfg.read_text(encoding="utf-8")).get(
                        "base_model_name_or_path", ""
                    )

        if not resolved_base:
            raise ValueError("একটি Base Model ID দিন (যেমন: Qwen/Qwen2.5-0.5B-Instruct)।")

        use_cuda = torch.cuda.is_available()
        # Native hardware bf16 requires Ampere+ (compute capability >= 8.0); GTX 1650 (7.5) is fastest in fp16
        use_bf16 = use_cuda and torch.cuda.get_device_capability(0)[0] >= 8
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

        tokenizer_source = (
            str(adapter_dir)
            if (adapter_dir and (adapter_dir / "tokenizer_config.json").exists())
            else resolved_base
        )
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
        try:
            model = AutoModelForCausalLM.from_pretrained(
                resolved_base, dtype=dtype, use_kernels=False, **load_kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(resolved_base, torch_dtype=dtype, **load_kwargs)
        if use_cuda:
            model.to("cuda")

        adapter_note = ""
        if adapter_dir and adapter_dir.exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            adapter_note = f" + LoRA ({adapter_dir.name})"

        model.config.use_cache = True
        model.eval()
        self._hf_model = model
        self._hf_tokenizer = tokenizer
        self.backend = "transformers"
        self.prompt_format = resolved_format

        self.device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
        self.model_label = f"{resolved_base}{adapter_note}"
        return f"মডেল লোড হয়েছে: {self.model_label} [{self.device_label}]"

    def load_gguf(self, gguf_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1) -> str:
        """Load a quantized .gguf model via llama-cpp-python (great for 4 GB GTX 1650!)."""
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python ইনস্টল করা নেই। `pip install llama-cpp-python` চালান অথবা Ollama ব্যাকএন্ড ব্যবহার করুন।"
            ) from exc

        path = Path(gguf_path.strip())
        if not path.exists():
            raise FileNotFoundError(f"GGUF ফাইল পাওয়া যায়নি: {path}")

        self.unload()
        self._llama = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self.backend = "gguf"
        self.prompt_format = "chat"
        self.device_label = f"GGUF (GPU layers: {n_gpu_layers})"
        self.model_label = path.name
        return f"GGUF মডেল লোড হয়েছে: {path.name}"

    def connect_ollama(self, model_name: str, base_url: str = "http://localhost:11434") -> str:
        """Connect to a running local Ollama server."""
        model_name = model_name.strip()
        if not model_name:
            raise ValueError("Ollama মডেলের নাম দিন (যেমন: bangla-story বা qwen2.5:3b)।")

        self.unload()
        url = base_url.rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                tags_data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"{url}-এ Ollama সার্ভার পাওয়া যায়নি। আগে `ollama serve` চালু করুন। ({exc})"
            ) from exc

        available = [m.get("name", "") for m in tags_data.get("models", [])]
        self.backend = "ollama"
        self._ollama_url = url
        self._ollama_model = model_name
        self.prompt_format = "chat"
        self.device_label = "Ollama Local"
        self.model_label = model_name

        warn = ""
        if available and not any(name == model_name or name.startswith(f"{model_name}:") for name in available):
            warn = f" (সতর্কতা: লোকাল তালিকায় নেই — {', '.join(available[:5])})"
        return f"Ollama সংযুক্ত হয়েছে: {model_name}{warn}"

    def _build_messages(
        self,
        req: StoryRequest,
        existing_story: str = "",
        continuation_direction: str = "",
        chapter_number: int = 0,
    ) -> list[dict[str, str]]:
        active_system = (
            BANGLISH_OUTPUT_SYSTEM_PROMPT
            if (req.output_script or "bangla").lower() == "banglish"
            else self.system_prompt
        )
        if existing_story.strip():
            return build_continuation_messages(
                req=req,
                existing_story=existing_story,
                direction=continuation_direction,
                system_prompt=active_system,
                chapter_number=chapter_number,
            )
        return [
            {"role": "system", "content": active_system},
            {"role": "user", "content": build_user_prompt(req)},
        ]

    def generate_deltas(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str = "",
        continuation_direction: str = "",
        stop_event: Event | None = None,
        chapter_number: int = 0,
    ) -> Iterator[str]:
        """Yield raw incremental text chunks (deltas) as they arrive from the model."""
        if not self.backend:
            raise RuntimeError(
                "আগে একটি মডেল লোড করুন — উপরের ডানদিকের 'মডেল লোড করুন' বাটনে ক্লিক করে মডেল সংযুক্ত করুন।"
            )

        if self.backend == "transformers":
            yield from self._delta_transformers(
                req, gen_cfg, existing_story, continuation_direction, stop_event, chapter_number
            )
        elif self.backend == "gguf":
            yield from self._delta_gguf(
                req, gen_cfg, existing_story, continuation_direction, stop_event, chapter_number
            )
        elif self.backend == "ollama":
            yield from self._delta_ollama(
                req, gen_cfg, existing_story, continuation_direction, stop_event, chapter_number
            )
        else:
            raise RuntimeError(f"Unknown backend: {self.backend}")

    def generate_stream(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str = "",
        continuation_direction: str = "",
        stop_event: Event | None = None,
    ) -> Iterator[str]:
        """Yield cumulative Bangla story text as tokens stream in."""
        prefix = f"{existing_story.strip()}\n\n" if existing_story.strip() else ""
        chunks: list[str] = []
        for piece in self.generate_deltas(
            req=req,
            gen_cfg=gen_cfg,
            existing_story=existing_story,
            continuation_direction=continuation_direction,
            stop_event=stop_event,
        ):
            chunks.append(piece)
            yield clean_generated_text(prefix + "".join(chunks))

    def _delta_transformers(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        stop_event: Event | None,
        chapter_number: int = 0,
    ) -> Iterator[str]:
        import torch
        from transformers import (
            LogitsProcessorList,
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        if gen_cfg.seed >= 0:
            torch.manual_seed(gen_cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(gen_cfg.seed)

        tokenizer = self._hf_tokenizer
        model = self._hf_model

        if self.prompt_format == "chat" and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = self._build_messages(req, existing_story, continuation_direction, chapter_number)
            prompt = apply_chat_template_safe(tokenizer, messages, add_generation_prompt=True)
        else:
            prompt = format_completion_prompt(req)
            if existing_story.strip():
                prompt = f"{prompt}{existing_story.strip()}\n\n"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": int(gen_cfg.max_new_tokens),
            "use_cache": True,
            "do_sample": gen_cfg.temperature > 0.0,
            "temperature": max(float(gen_cfg.temperature), 1e-4),
            "top_p": float(gen_cfg.top_p),
            "top_k": int(gen_cfg.top_k),
            "repetition_penalty": float(gen_cfg.repetition_penalty),
            "eos_token_id": eos_ids,
            "pad_token_id": tokenizer.pad_token_id,
        }

        # Strict Bangla-only token-level lock: mathematically blocks English/Chinese/Hindi/other scripts
        strict_bangla = (req.output_script or "bangla").lower() != "banglish"
        if strict_bangla:
            if self._bangla_dfa_table is None:
                model_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
                self._bangla_dfa_table = build_bangla_dfa_table(tokenizer, vocab_size=model_vocab)
            gen_kwargs["logits_processor"] = LogitsProcessorList(
                [create_bangla_logits_processor(self._bangla_dfa_table, model.device)]
            )

        if stop_event is not None:
            class _EventStopper(StoppingCriteria):
                def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                    return stop_event.is_set()

            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([_EventStopper()])

        error_holder: list[Exception] = []

        def _worker() -> None:
            try:
                with torch.inference_mode():
                    model.generate(**gen_kwargs)
            except Exception as exc:
                error_holder.append(exc)
            finally:
                streamer.end()

        thread = Thread(target=_worker, daemon=True)
        thread.start()

        for piece in streamer:
            if piece:
                cleaned_piece = piece.replace("<|end_of_story|>", "")
                if cleaned_piece:
                    yield cleaned_piece
            if stop_event is not None and stop_event.is_set():
                break

        thread.join(timeout=5)
        if error_holder:
            raise error_holder[0]

    def _delta_gguf(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        stop_event: Event | None,
        chapter_number: int = 0,
    ) -> Iterator[str]:
        messages = self._build_messages(req, existing_story, continuation_direction, chapter_number)
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": int(gen_cfg.max_new_tokens),
            "temperature": float(gen_cfg.temperature),
            "top_p": float(gen_cfg.top_p),
            "top_k": int(gen_cfg.top_k),
            "repeat_penalty": float(gen_cfg.repetition_penalty),
            "stream": True,
        }
        if gen_cfg.seed >= 0:
            kwargs["seed"] = int(gen_cfg.seed)

        strict_bangla = (req.output_script or "bangla").lower() != "banglish"
        for event in self._llama.create_chat_completion(**kwargs):
            if stop_event is not None and stop_event.is_set():
                break
            delta = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                cleaned_piece = delta.replace("<|end_of_story|>", "")
                if strict_bangla:
                    cleaned_piece = strip_non_bangla_script(cleaned_piece)
                if cleaned_piece:
                    yield cleaned_piece

    def _delta_ollama(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        stop_event: Event | None,
        chapter_number: int = 0,
    ) -> Iterator[str]:
        messages = self._build_messages(req, existing_story, continuation_direction, chapter_number)
        options: dict[str, Any] = {
            "num_predict": int(gen_cfg.max_new_tokens),
            "temperature": float(gen_cfg.temperature),
            "top_p": float(gen_cfg.top_p),
            "top_k": int(gen_cfg.top_k),
            "repeat_penalty": float(gen_cfg.repetition_penalty),
        }
        if gen_cfg.seed >= 0:
            options["seed"] = int(gen_cfg.seed)

        payload = json.dumps(
            {
                "model": self._ollama_model,
                "messages": messages,
                "stream": True,
                "options": options,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        http_req = urllib.request.Request(
            f"{self._ollama_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        strict_bangla = (req.output_script or "bangla").lower() != "banglish"
        try:
            with urllib.request.urlopen(http_req, timeout=180) as resp:
                for raw_line in resp:
                    if stop_event is not None and stop_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        cleaned_piece = piece.replace("<|end_of_story|>", "")
                        if strict_bangla:
                            cleaned_piece = strip_non_bangla_script(cleaned_piece)
                        if cleaned_piece:
                            yield cleaned_piece
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama স্ট্রিমিং ব্যর্থ হয়েছে: {exc}") from exc
