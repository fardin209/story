"""FastAPI server powering the KothaMahal Bangla Story Studio UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from story_ai.config import (
    GenerationConfig,
    LENGTH_BUCKETS,
    LENGTH_TOKEN_TARGETS,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_DATA_DIR,
)
from story_ai.dataset_utils import prepare_training_files
from story_ai.formatting import StoryRequest, clean_generated_text, count_words, normalize_tags
from story_ai.generator import (
    BANGLA_STORY_STARTERS,
    BanglaStoryEngine,
    delete_saved_story,
    discover_gguf_models,
    discover_lora_adapters,
    list_saved_stories_meta,
    load_available_categories,
    load_available_tones,
    load_dataset_stats,
    read_saved_story,
    save_story_markdown,
)


WEB_DIR = Path(__file__).resolve().parent / "web"


class LoadModelPayload(BaseModel):
    backend: str = Field(..., pattern="^(transformers|gguf|ollama)$")
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    adapter_path: str = ""
    prompt_format: str = "chat"
    gguf_path: str = ""
    gpu_layers: int = -1
    ollama_model: str = "bangla-story"
    ollama_url: str = "http://localhost:11434"


class GeneratePayload(BaseModel):
    category: str = "রোমান্টিক গল্প"
    tone: str = ""
    length: str = "মাঝারি (Medium)"
    tags: str = ""
    premise: str = ""
    title: str = ""
    max_new_tokens: int = Field(default=1000, ge=64, le=4096)
    temperature: float = Field(default=0.82, ge=0.0, le=1.6)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.12, ge=1.0, le=1.5)
    seed: int = -1
    existing_story: str = ""
    continuation_direction: str = ""


class SaveStoryPayload(BaseModel):
    category: str = "রোমান্টিক গল্প"
    tone: str = ""
    length: str = ""
    tags: str = ""
    premise: str = ""
    title: str = ""
    story: str


def _has_real_files(directory: Path) -> bool:
    return directory.exists() and any(
        p.is_file() and not p.name.startswith(".") for p in directory.rglob("*")
    )


def create_app(engine: BanglaStoryEngine | None = None) -> FastAPI:
    story_engine = engine or BanglaStoryEngine()
    app = FastAPI(title="কথামহল — StoryForge AI (Bangla Edition)", version="0.2.0")

    active_stop_lock = Lock()
    active_stop_event: dict[str, Event | None] = {"event": None}

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.middleware("http")
    async def no_cache_ui_assets(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    @app.get("/")
    async def serve_index() -> FileResponse:
        index_file = WEB_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI assets not found.")
        return FileResponse(str(index_file), media_type="text/html; charset=utf-8")

    @app.get("/api/bootstrap")
    async def get_bootstrap() -> dict[str, Any]:
        length_options = [
            {
                "value": label,
                "short_label": label.split(" (")[0],
                "min_words": bounds[0],
                "max_words": bounds[1],
                "tokens": LENGTH_TOKEN_TARGETS.get(label, 1000),
            }
            for label, bounds in LENGTH_BUCKETS.items()
        ]
        return {
            "model": story_engine.get_status(),
            "categories": load_available_categories(),
            "tones": load_available_tones(),
            "lengths": length_options,
            "adapters": discover_lora_adapters(),
            "gguf_models": discover_gguf_models(),
            "dataset_stats": load_dataset_stats(),
            "has_raw_files": _has_real_files(RAW_DATA_DIR),
            "starters": BANGLA_STORY_STARTERS,
            "stories": list_saved_stories_meta(),
        }

    @app.get("/api/models/discover")
    async def discover_models() -> dict[str, Any]:
        return {
            "adapters": discover_lora_adapters(),
            "gguf_models": discover_gguf_models(),
            "model": story_engine.get_status(),
        }

    @app.post("/api/model/load")
    async def load_model(payload: LoadModelPayload) -> dict[str, Any]:
        def _do_load() -> str:
            if payload.backend == "transformers":
                return story_engine.load_transformers(
                    base_model=payload.base_model,
                    adapter_path=payload.adapter_path,
                    prompt_format=payload.prompt_format,
                )
            if payload.backend == "gguf":
                return story_engine.load_gguf(
                    gguf_path=payload.gguf_path,
                    n_gpu_layers=payload.gpu_layers,
                )
            return story_engine.connect_ollama(
                model_name=payload.ollama_model,
                base_url=payload.ollama_url,
            )

        try:
            message = await asyncio.to_thread(_do_load)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"ok": True, "message": message, "model": story_engine.get_status()}

    @app.post("/api/model/unload")
    async def unload_model() -> dict[str, Any]:
        await asyncio.to_thread(story_engine.unload)
        return {"ok": True, "model": story_engine.get_status()}

    @app.post("/api/generate/stop")
    async def stop_generation() -> dict[str, bool]:
        with active_stop_lock:
            ev = active_stop_event.get("event")
            if ev is not None:
                ev.set()
        return {"stopped": True}

    @app.post("/api/generate/stream")
    async def generate_stream(payload: GeneratePayload, request: Request) -> StreamingResponse:
        req = StoryRequest(
            category=payload.category or "রোমান্টিক গল্প",
            tone=payload.tone,
            length=payload.length,
            tags=normalize_tags(payload.tags),
            premise=payload.premise,
            title=payload.title,
        )
        gen_cfg = GenerationConfig(
            max_new_tokens=payload.max_new_tokens,
            temperature=payload.temperature,
            top_p=payload.top_p,
            repetition_penalty=payload.repetition_penalty,
            seed=payload.seed,
        )

        stop_event = Event()
        with active_stop_lock:
            prev = active_stop_event.get("event")
            if prev is not None:
                prev.set()
            active_stop_event["event"] = stop_event

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        def _producer() -> None:
            prefix = f"{payload.existing_story.strip()}\n\n" if payload.existing_story.strip() else ""
            chunks: list[str] = []
            loop.call_soon_threadsafe(queue.put_nowait, ("start", {"continuing": bool(prefix)}))
            try:
                for delta in story_engine.generate_deltas(
                    req=req,
                    gen_cfg=gen_cfg,
                    existing_story=payload.existing_story,
                    continuation_direction=payload.continuation_direction,
                    stop_event=stop_event,
                ):
                    chunks.append(delta)
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        ("delta", {"delta": delta}),
                    )
                final_text = clean_generated_text(prefix + "".join(chunks))
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    (
                        "done",
                        {
                            "text": final_text,
                            "word_count": count_words(final_text),
                            "stopped": stop_event.is_set(),
                        },
                    ),
                )
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": str(exc)}))

        Thread(target=_producer, daemon=True).start()

        async def _sse():
            try:
                while True:
                    if await request.is_disconnected():
                        stop_event.set()
                        break
                    try:
                        event_name, data = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                    if event_name in ("done", "error"):
                        break
            finally:
                stop_event.set()
                with active_stop_lock:
                    if active_stop_event.get("event") is stop_event:
                        active_stop_event["event"] = None

        return StreamingResponse(
            _sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/stories")
    async def list_stories() -> dict[str, Any]:
        return {"stories": list_saved_stories_meta()}

    @app.post("/api/stories")
    async def save_story(payload: SaveStoryPayload) -> dict[str, Any]:
        if not payload.story.strip():
            raise HTTPException(status_code=400, detail="সংরক্ষণ করার মতো কোনো গল্প নেই।")
        req = StoryRequest(
            category=payload.category or "রোমান্টিক গল্প",
            tone=payload.tone,
            length=payload.length,
            tags=normalize_tags(payload.tags),
            premise=payload.premise,
            title=payload.title,
        )
        saved_path = save_story_markdown(req, payload.story)
        return {
            "ok": True,
            "filename": saved_path.name,
            "stories": list_saved_stories_meta(),
        }

    @app.get("/api/stories/{filename}")
    async def get_story(filename: str) -> dict[str, Any]:
        try:
            return read_saved_story(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/stories/{filename}")
    async def remove_story(filename: str) -> dict[str, Any]:
        try:
            delete_saved_story(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "stories": list_saved_stories_meta()}

    @app.post("/api/dataset/prepare")
    async def run_dataset_prepare() -> dict[str, Any]:
        source = RAW_DATA_DIR if _has_real_files(RAW_DATA_DIR) else (SAMPLE_DATA_DIR / "stories_sample.jsonl")
        try:
            stats = await asyncio.to_thread(
                prepare_training_files,
                input_path=source,
                output_dir=PROCESSED_DATA_DIR,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "dataset_stats": stats,
            "categories": load_available_categories(),
            "tones": load_available_tones(),
            "has_raw_files": _has_real_files(RAW_DATA_DIR),
        }

    return app
