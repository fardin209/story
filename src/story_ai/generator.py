"""Multi-backend Bangla story inference engine.

Supports three local inference backends behind one interface:
1. `transformers` — HuggingFace CausalLM + optional local/Colab LoRA adapter
2. `gguf`         — Local quantized .gguf models via llama-cpp-python (ideal for GTX 1650!)
3. `ollama`       — Local Ollama server via stdlib HTTP streaming (zero extra deps)
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from threading import Thread
from typing import Any, Iterator
import urllib.error
import urllib.request

from story_ai.config import (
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
    if req.premise:
        header_lines.append(f"- **মূল ভাবনা:** {req.premise}")
    header_lines.append(f"- **শব্দ সংখ্যা:** {count_words(story_text)}")
    header_lines.extend(["", "---", "", story_text.strip(), ""])

    file_path.write_text("\n".join(header_lines), encoding="utf-8")
    return file_path


class BanglaStoryEngine:
    """Manages model loading and streaming Bangla story generation."""

    def __init__(self) -> None:
        self.backend: str | None = None
        self.model_label: str = "কোনো মডেল লোড করা হয়নি (No model loaded)"
        self.prompt_format: str = "chat"
        self.system_prompt: str = DEFAULT_SYSTEM_PROMPT

        # Transformers state
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

        # GGUF state
        self._llama: Any = None

        # Ollama state
        self._ollama_url: str = "http://localhost:11434"
        self._ollama_model: str = ""

    def unload(self) -> None:
        """Release currently loaded model weights from memory/VRAM."""
        self._hf_model = None
        self._hf_tokenizer = None
        self._llama = None
        self.backend = None
        self.model_label = "কোনো মডেল লোড করা হয়নি (No model loaded)"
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
                "PyTorch/Transformers not installed. Install dependencies from README.md first."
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
            raise ValueError("Please provide a Base Model ID (e.g., Qwen/Qwen2.5-0.5B-Instruct).")

        use_cuda = torch.cuda.is_available()
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

        tokenizer_source = str(adapter_dir) if (adapter_dir and (adapter_dir / "tokenizer_config.json").exists()) else resolved_base
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            resolved_base,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if use_cuda:
            model.to("cuda")

        adapter_note = ""
        if adapter_dir and adapter_dir.exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            adapter_note = f" + LoRA ({adapter_dir.name})"

        model.eval()
        self._hf_model = model
        self._hf_tokenizer = tokenizer
        self.backend = "transformers"
        self.prompt_format = resolved_format

        device_desc = torch.cuda.get_device_name(0) if use_cuda else "CPU"
        self.model_label = f"Transformers: {resolved_base}{adapter_note} [{device_desc}]"
        return f"✅ মডেল লোড হয়েছে: {self.model_label}"

    def load_gguf(self, gguf_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1) -> str:
        """Load a quantized .gguf model via llama-cpp-python (great for 4 GB GTX 1650!)."""
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError(
                "llama-cpp-python is not installed. Install it (`pip install llama-cpp-python`) "
                "or use the Ollama backend to run GGUF models."
            ) from exc

        path = Path(gguf_path.strip())
        if not path.exists():
            raise FileNotFoundError(f"GGUF file not found: {path}")

        self.unload()
        self._llama = Llama(
            model_path=str(path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self.backend = "gguf"
        self.prompt_format = "chat"
        self.model_label = f"GGUF (llama.cpp): {path.name}"
        return f"✅ GGUF মডেল লোড হয়েছে: {self.model_label}"

    def connect_ollama(self, model_name: str, base_url: str = "http://localhost:11434") -> str:
        """Connect to a running local Ollama server."""
        model_name = model_name.strip()
        if not model_name:
            raise ValueError("Please enter an Ollama model name (e.g., bangla-story or qwen2.5:3b).")

        self.unload()
        url = base_url.rstrip("/")
        try:
            req = urllib.request.Request(f"{url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                tags_data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {url}. Start Ollama first (`ollama serve`). Error: {exc}"
            ) from exc

        available = [m.get("name", "") for m in tags_data.get("models", [])]
        self.backend = "ollama"
        self._ollama_url = url
        self._ollama_model = model_name
        self.prompt_format = "chat"
        self.model_label = f"Ollama: {model_name} ({url})"

        warn = ""
        if available and not any(name == model_name or name.startswith(f"{model_name}:") for name in available):
            warn = f" (⚠️ Not in local Ollama list yet: {', '.join(available[:5])})"
        return f"✅ Ollama সংযুক্ত হয়েছে: {self.model_label}{warn}"

    def _build_messages(
        self,
        req: StoryRequest,
        existing_story: str = "",
        continuation_direction: str = "",
    ) -> list[dict[str, str]]:
        if existing_story.strip():
            return build_continuation_messages(
                req=req,
                existing_story=existing_story,
                direction=continuation_direction,
                system_prompt=self.system_prompt,
            )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": build_user_prompt(req)},
        ]

    def generate_stream(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str = "",
        continuation_direction: str = "",
    ) -> Iterator[str]:
        """Yield cumulative Bangla story text as tokens stream in."""
        if not self.backend:
            raise RuntimeError(
                "আগে একটি মডেল লোড করুন! বাম পাশের 'মডেল সেটিংস' থেকে একটি মডেল লোড করে আবার চেষ্টা করুন।"
            )

        prefix = f"{existing_story.strip()}\n\n" if existing_story.strip() else ""

        if self.backend == "transformers":
            yield from self._stream_transformers(req, gen_cfg, existing_story, continuation_direction, prefix)
        elif self.backend == "gguf":
            yield from self._stream_gguf(req, gen_cfg, existing_story, continuation_direction, prefix)
        elif self.backend == "ollama":
            yield from self._stream_ollama(req, gen_cfg, existing_story, continuation_direction, prefix)
        else:
            raise RuntimeError(f"Unknown backend: {self.backend}")

    def _stream_transformers(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        prefix: str,
    ) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        if gen_cfg.seed >= 0:
            torch.manual_seed(gen_cfg.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(gen_cfg.seed)

        tokenizer = self._hf_tokenizer
        model = self._hf_model

        if self.prompt_format == "chat" and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            messages = self._build_messages(req, existing_story, continuation_direction)
            prompt = apply_chat_template_safe(tokenizer, messages, add_generation_prompt=True)
        else:
            prompt = format_completion_prompt(req)
            if existing_story.strip():
                prompt = f"{prompt}{existing_story.strip()}\n\n"

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": int(gen_cfg.max_new_tokens),
            "do_sample": gen_cfg.temperature > 0.0,
            "temperature": max(float(gen_cfg.temperature), 1e-4),
            "top_p": float(gen_cfg.top_p),
            "top_k": int(gen_cfg.top_k),
            "repetition_penalty": float(gen_cfg.repetition_penalty),
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }

        error_holder: list[Exception] = []

        def _worker() -> None:
            try:
                with torch.no_grad():
                    model.generate(**gen_kwargs)
            except Exception as exc:
                error_holder.append(exc)

        thread = Thread(target=_worker, daemon=True)
        thread.start()

        chunks: list[str] = []
        for piece in streamer:
            chunks.append(piece)
            yield clean_generated_text(prefix + "".join(chunks))

        thread.join()
        if error_holder:
            raise error_holder[0]

    def _stream_gguf(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        prefix: str,
    ) -> Iterator[str]:
        messages = self._build_messages(req, existing_story, continuation_direction)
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

        chunks: list[str] = []
        for event in self._llama.create_chat_completion(**kwargs):
            delta = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                chunks.append(delta)
                yield clean_generated_text(prefix + "".join(chunks))

    def _stream_ollama(
        self,
        req: StoryRequest,
        gen_cfg: GenerationConfig,
        existing_story: str,
        continuation_direction: str,
        prefix: str,
    ) -> Iterator[str]:
        messages = self._build_messages(req, existing_story, continuation_direction)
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

        chunks: list[str] = []
        try:
            with urllib.request.urlopen(http_req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        chunks.append(piece)
                        yield clean_generated_text(prefix + "".join(chunks))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Ollama streaming failed: {exc}") from exc
