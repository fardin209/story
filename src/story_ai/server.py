"""FastAPI server powering the KothaMahal Bangla Story Studio UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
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
from story_ai.dataset_utils import add_bulk_bangla_stories, add_raw_bangla_story, prepare_training_files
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
from story_ai.media_ingest import MediaIngestManager
from story_ai.tts import BANGLA_VOICES, synthesize_bangla_mp3
from story_ai.trainer_manager import (
    TrainJobConfig,
    TrainerManager,
    list_trained_adapters_meta,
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
    characters: str = ""
    setting: str = ""
    output_script: str = Field(default="bangla", pattern="^(bangla|banglish)$")
    max_new_tokens: int = Field(default=1000, ge=64, le=4096)
    temperature: float = Field(default=0.82, ge=0.0, le=1.6)
    top_p: float = Field(default=0.92, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.12, ge=1.0, le=1.5)
    seed: int = -1
    existing_story: str = ""
    continuation_direction: str = ""
    chapter_number: int = Field(default=0, ge=0, le=50)


class SaveStoryPayload(BaseModel):
    category: str = "রোমান্টিক গল্প"
    tone: str = ""
    length: str = ""
    tags: str = ""
    premise: str = ""
    title: str = ""
    characters: str = ""
    setting: str = ""
    story: str


class TtsPayload(BaseModel):
    text: str
    voice: str = "nabanita"
    rate: str = "+0%"


class AddDatasetStoryPayload(BaseModel):
    category: str
    title: str = ""
    tone: str = ""
    tags: str = ""
    premise: str = ""
    story: str
    auto_prepare: bool = False


class AddBulkStoriesPayload(BaseModel):
    category: str
    raw_text: str
    title: str = ""
    tone: str = ""
    tags: str = ""
    premise: str = ""
    split_long: bool = True
    target_chunk_words: int = Field(default=450, ge=120, le=2000)
    auto_prepare: bool = True


class YoutubeIngestPayload(BaseModel):
    url: str
    mode: str = Field(default="audio_whisper", pattern="^(audio_whisper|subtitles)$")
    whisper_model: str = Field(default="small", pattern="^(tiny|base|small|medium)$")


class StartTrainPayload(BaseModel):
    adapter_name: str = "my-bangla-lora"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt_format: str = Field(default="chat", pattern="^(chat|completion)$")
    speed_mode: str = Field(default="turbo", pattern="^(turbo|balanced|deep)$")
    category_filter: str = ""
    epochs: float = Field(default=3.0, ge=0.5, le=20.0)
    max_seq_length: int = Field(default=512, ge=256, le=2048)
    learning_rate: float = Field(default=3e-4, gt=1e-6, le=1e-2)
    lora_r: int = Field(default=8, ge=4, le=64)
    grad_accum: int = Field(default=2, ge=1, le=64)
    smoke_test: bool = False
    auto_prepare: bool = True
    seed: int = 42


class StartQueuePayload(BaseModel):
    auto_prepare: bool = True
    jobs: list[StartTrainPayload] = Field(default_factory=list)


def _has_real_files(directory: Path) -> bool:
    return directory.exists() and any(
        p.is_file() and not p.name.startswith(".") for p in directory.rglob("*")
    )


def create_app(engine: BanglaStoryEngine | None = None) -> FastAPI:
    story_engine = engine or BanglaStoryEngine()
    trainer_mgr = TrainerManager()
    ingest_mgr = MediaIngestManager()
    app = FastAPI(title="কথামহল — StoryForge AI (Bangla Edition)", version="0.4.0")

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
            "tts_voices": [
                {"key": k, "label": v["label"], "short": v["short"]}
                for k, v in BANGLA_VOICES.items()
            ],
            "train_status": trainer_mgr.get_status(),
            "trained_adapters": list_trained_adapters_meta(),
            "ingest_status": ingest_mgr.get_status(),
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
            characters=payload.characters,
            setting=payload.setting,
            output_script=payload.output_script,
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
                    chapter_number=payload.chapter_number,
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
            characters=payload.characters,
            setting=payload.setting,
            output_script=payload.output_script,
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

    @app.post("/api/dataset/add-story")
    async def add_dataset_story(payload: AddDatasetStoryPayload) -> dict[str, Any]:
        try:
            saved = await asyncio.to_thread(
                add_raw_bangla_story,
                category=payload.category,
                story=payload.story,
                title=payload.title,
                tone=payload.tone,
                tags=payload.tags,
                premise=payload.premise,
            )
            stats = None
            if payload.auto_prepare:
                stats = await asyncio.to_thread(
                    prepare_training_files,
                    input_path=RAW_DATA_DIR,
                    output_dir=PROCESSED_DATA_DIR,
                    min_words=40,
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "saved": saved,
            "dataset_stats": stats or load_dataset_stats(),
            "categories": load_available_categories(),
            "tones": load_available_tones(),
            "has_raw_files": True,
        }

    @app.post("/api/tts")
    async def text_to_speech(payload: TtsPayload) -> Response:
        try:
            mp3_bytes = await synthesize_bangla_mp3(
                text=payload.text,
                voice_key=payload.voice,
                rate=payload.rate,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return Response(
            content=mp3_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": 'inline; filename="bangla-story.mp3"'},
        )

    @app.get("/api/dataset/download/{split}")
    async def download_dataset_split(split: str) -> FileResponse:
        if split not in ("train", "val"):
            raise HTTPException(status_code=400, detail="Only 'train' or 'val' split can be downloaded.")
        file_path = PROCESSED_DATA_DIR / f"{split}.jsonl"
        if not file_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"{split}.jsonl এখনো তৈরি হয়নি। আগে 'ডেটাসেট প্রস্তুত করুন' চাপুন।",
            )
        return FileResponse(
            str(file_path),
            media_type="application/jsonl",
            filename=f"{split}.jsonl",
        )

    @app.get("/api/train/status")
    async def get_train_status() -> dict[str, Any]:
        return {
            "train_status": trainer_mgr.get_status(),
            "trained_adapters": list_trained_adapters_meta(),
            "adapters": discover_lora_adapters(),
        }

    @app.post("/api/train/start")
    async def start_training(payload: StartTrainPayload) -> dict[str, Any]:
        if trainer_mgr.is_running():
            raise HTTPException(
                status_code=409,
                detail="ইতিমধ্যেই একটি ট্রেইনিং চলছে। আগে সেটি শেষ হতে দিন অথবা থামান।",
            )

        # Free inference GPU memory so GTX 1650 has full 4 GB VRAM for LoRA training
        if story_engine.backend is not None:
            await asyncio.to_thread(story_engine.unload)

        if payload.auto_prepare:
            source = RAW_DATA_DIR if _has_real_files(RAW_DATA_DIR) else (SAMPLE_DATA_DIR / "stories_sample.jsonl")
            try:
                await asyncio.to_thread(
                    prepare_training_files,
                    input_path=source,
                    output_dir=PROCESSED_DATA_DIR,
                    min_words=40,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"ডেটাসেট প্রস্তুতি ব্যর্থ: {exc}") from exc

        try:
            job_cfg = TrainJobConfig(
                adapter_name=payload.adapter_name,
                base_model=payload.base_model,
                prompt_format=payload.prompt_format,
                speed_mode=payload.speed_mode,
                category_filter=payload.category_filter,
                epochs=payload.epochs,
                max_seq_length=payload.max_seq_length,
                learning_rate=payload.learning_rate,
                lora_r=payload.lora_r,
                grad_accum=payload.grad_accum,
                smoke_test=payload.smoke_test,
                seed=payload.seed,
            )
            status = trainer_mgr.start(job_cfg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "train_status": status,
            "model": story_engine.get_status(),
            "dataset_stats": load_dataset_stats(),
        }

    @app.post("/api/train/queue/add")
    async def add_to_train_queue(payload: StartTrainPayload) -> dict[str, Any]:
        job_cfg = TrainJobConfig(
            adapter_name=payload.adapter_name,
            base_model=payload.base_model,
            prompt_format=payload.prompt_format,
            speed_mode=payload.speed_mode,
            category_filter=payload.category_filter,
            epochs=payload.epochs,
            max_seq_length=payload.max_seq_length,
            learning_rate=payload.learning_rate,
            lora_r=payload.lora_r,
            grad_accum=payload.grad_accum,
            smoke_test=payload.smoke_test,
            seed=payload.seed,
        )
        status = trainer_mgr.enqueue(job_cfg)
        return {"ok": True, "train_status": status}

    @app.post("/api/train/queue/start")
    async def run_train_queue(payload: StartQueuePayload) -> dict[str, Any]:
        if story_engine.backend is not None:
            await asyncio.to_thread(story_engine.unload)

        if payload.auto_prepare:
            source = RAW_DATA_DIR if _has_real_files(RAW_DATA_DIR) else (SAMPLE_DATA_DIR / "stories_sample.jsonl")
            try:
                await asyncio.to_thread(
                    prepare_training_files,
                    input_path=source,
                    output_dir=PROCESSED_DATA_DIR,
                    min_words=40,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"ডেটাসেট প্রস্তুতি ব্যর্থ: {exc}") from exc

        extra_cfgs = [
            TrainJobConfig(
                adapter_name=j.adapter_name,
                base_model=j.base_model,
                prompt_format=j.prompt_format,
                speed_mode=j.speed_mode,
                category_filter=j.category_filter,
                epochs=j.epochs,
                max_seq_length=j.max_seq_length,
                learning_rate=j.learning_rate,
                lora_r=j.lora_r,
                grad_accum=j.grad_accum,
                smoke_test=j.smoke_test,
                seed=j.seed,
            )
            for j in payload.jobs
        ]
        try:
            status = trainer_mgr.start_queue(extra_jobs=extra_cfgs or None)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "train_status": status,
            "model": story_engine.get_status(),
            "dataset_stats": load_dataset_stats(),
        }

    @app.delete("/api/train/queue/{job_id}")
    async def delete_queue_item(job_id: str) -> dict[str, Any]:
        return {"ok": True, "train_status": trainer_mgr.remove_from_queue(job_id)}

    @app.post("/api/train/queue/clear")
    async def clear_train_queue() -> dict[str, Any]:
        return {"ok": True, "train_status": trainer_mgr.clear_queue()}

    @app.post("/api/train/stop")
    async def stop_training() -> dict[str, Any]:
        status = await asyncio.to_thread(trainer_mgr.stop)
        return {
            "ok": True,
            "train_status": status,
            "trained_adapters": list_trained_adapters_meta(),
        }

    @app.post("/api/dataset/add-bulk")
    async def add_bulk_dataset_stories(payload: AddBulkStoriesPayload) -> dict[str, Any]:
        try:
            saved = await asyncio.to_thread(
                add_bulk_bangla_stories,
                category=payload.category,
                raw_text=payload.raw_text,
                title=payload.title,
                tone=payload.tone,
                tags=payload.tags,
                premise=payload.premise,
                split_long=payload.split_long,
                target_chunk_words=payload.target_chunk_words,
            )
            stats = None
            if payload.auto_prepare:
                stats = await asyncio.to_thread(
                    prepare_training_files,
                    input_path=RAW_DATA_DIR,
                    output_dir=PROCESSED_DATA_DIR,
                    min_words=40,
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            "saved": saved,
            "dataset_stats": stats or load_dataset_stats(),
            "categories": load_available_categories(),
            "tones": load_available_tones(),
            "has_raw_files": True,
        }

    @app.get("/api/ingest/status")
    async def get_ingest_status() -> dict[str, Any]:
        return {"ingest_status": ingest_mgr.get_status()}

    @app.post("/api/ingest/youtube")
    async def start_youtube_ingest(payload: YoutubeIngestPayload) -> dict[str, Any]:
        if payload.mode == "audio_whisper" and story_engine.backend is not None:
            await asyncio.to_thread(story_engine.unload)
        try:
            status = ingest_mgr.start_youtube(
                url=payload.url,
                mode=payload.mode,
                whisper_model=payload.whisper_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "ingest_status": status, "model": story_engine.get_status()}

    @app.post("/api/ingest/audio")
    async def start_audio_ingest(
        files: list[UploadFile] = File(...),
        whisper_model: str = Form("small"),
    ) -> dict[str, Any]:
        if story_engine.backend is not None:
            await asyncio.to_thread(story_engine.unload)
        loaded_files = [(f.filename or "audio.mp3", await f.read()) for f in files]
        try:
            status = ingest_mgr.start_audio_files(
                files=loaded_files,
                whisper_model=whisper_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "ingest_status": status, "model": story_engine.get_status()}

    return app
