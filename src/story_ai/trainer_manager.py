"""Background subprocess & multi-job queue manager for local LoRA fine-tuning.

Running `scripts/train_local.py` in isolated child processes sequentially guarantees
that GTX 1650 (4 GB VRAM) is fully freed between queued jobs without CUDA OOM.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock, Thread
import time
from typing import Any
import uuid

from story_ai.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT


STAGE_RE = re.compile(r"\[TRAIN_STAGE\]\s+phase=(\S+)\s+pct=(\d+)\s+msg=(.+)")
BEGIN_RE = re.compile(r"\[TRAIN_BEGIN\]\s+total_steps=(\d+)\s+total_substeps=(\d+)\s+epochs=([0-9.]+)")
SUBSTEP_RE = re.compile(
    r"\[TRAIN_SUBSTEP\]\s+substep=(\d+)\s+total_substeps=(\d+)\s+step=(\d+)\s+total_steps=(\d+)\s+epoch=([0-9.]+)"
)
PROGRESS_RE = re.compile(
    r"\[TRAIN_PROGRESS\]\s+step=(\d+)\s+total=(\d+)\s+epoch=([0-9.]+)\s+loss=([0-9.naninf-]+)"
)
EVAL_RE = re.compile(r"\[TRAIN_EVAL\]\s+eval_loss=([0-9.naninf-]+)")
WEIGHT_LOAD_RE = re.compile(r"Loading weights:\s+(\d+)%")
HUB_DL_RE = re.compile(r"(\d{1,3})%\|")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class TrainJobConfig:
    adapter_name: str = "custom-lora"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt_format: str = "chat"
    speed_mode: str = "turbo"  # turbo | balanced | deep
    category_filter: str = ""
    epochs: float = 3.0
    max_seq_length: int = 512
    learning_rate: float = 3e-4
    lora_r: int = 8
    grad_accum: int = 2
    smoke_test: bool = False
    seed: int = 42


def sanitize_adapter_name(name: str) -> str:
    cleaned = SAFE_NAME_RE.sub("-", (name or "").strip()).strip("-_")
    return cleaned[:48] or "custom-lora"


def list_trained_adapters_meta(outputs_dir: Path = OUTPUTS_DIR) -> list[dict[str, Any]]:
    """Return metadata for all trained LoRA adapters in outputs/."""
    if not outputs_dir.exists():
        return []
    results: list[dict[str, Any]] = []
    for child in sorted(outputs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not child.is_dir():
            continue
        meta_path = child / "training_metadata.json"
        cfg_path = child / "adapter_config.json"
        if not meta_path.exists() and not cfg_path.exists():
            continue
        info: dict[str, Any] = {
            "name": child.name,
            "path": str(child),
            "base_model": "",
            "prompt_format": "chat",
            "categories": [],
            "train_samples": 0,
            "val_samples": 0,
            "train_loss": None,
            "eval_loss": None,
            "trained_at_utc": "",
        }
        if meta_path.exists():
            try:
                loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                info.update({k: v for k, v in loaded.items() if k in info})
            except Exception:
                pass
        elif cfg_path.exists():
            try:
                loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
                info["base_model"] = loaded.get("base_model_name_or_path", "")
            except Exception:
                pass
        results.append(info)
    return results


class TrainerManager:
    """Manages local LoRA training with a sequential multi-job batch queue."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._status: str = "idle"  # idle | running | completed | failed | stopped
        self._phase: str = "idle"
        self._percent: int = 0
        self._message: str = "ট্রেইনিংয়ের জন্য প্রস্তুত"
        self._logs: deque[str] = deque(maxlen=400)
        self._started_at: float | None = None
        self._train_loop_started_at: float | None = None
        self._finished_at: float | None = None
        self._step: int = 0
        self._total_steps: int = 0
        self._substep: int = 0
        self._total_substeps: int = 0
        self._epoch: float = 0.0
        self._loss: float | None = None
        self._eval_loss: float | None = None
        self._loss_history: list[dict[str, Any]] = []
        self._output_dir: str = ""
        self._adapter_name: str = ""
        self._base_model: str = ""
        self._prompt_format: str = "chat"
        self._speed_mode: str = "turbo"
        self._category_filter: str = ""
        self._stop_requested: bool = False

        # Multi-job training queue
        self._queue: list[dict[str, Any]] = []
        self._active_job_id: str | None = None
        self._queue_mode: bool = False

    def is_running(self) -> bool:
        with self._lock:
            return self._status == "running" and self._proc is not None and self._proc.poll() is None

    def _queue_summary_locked(self) -> tuple[list[dict[str, Any]], int, int, int]:
        serialized = [
            {
                "id": item["id"],
                "adapter_name": item["config"].adapter_name,
                "base_model": item["config"].base_model,
                "prompt_format": item["config"].prompt_format,
                "speed_mode": item["config"].speed_mode,
                "category_filter": item["config"].category_filter,
                "epochs": item["config"].epochs,
                "status": item["status"],
                "loss": item.get("loss"),
                "eval_loss": item.get("eval_loss"),
                "output_dir": item.get("output_dir", ""),
                "error": item.get("error", ""),
            }
            for item in self._queue
        ]
        total = len(self._queue)
        done = sum(1 for item in self._queue if item["status"] in ("completed", "failed", "stopped"))
        active_idx = next(
            (i + 1 for i, item in enumerate(self._queue) if item["id"] == self._active_job_id),
            done,
        )
        overall_pct = self._percent
        if total > 1:
            active_frac = (self._percent / 100.0) if self._status == "running" else 0.0
            overall_pct = min(100, int(round(((done + active_frac) / total) * 100)))
        return serialized, active_idx, total, overall_pct

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self._started_at is not None:
                end = self._finished_at if self._finished_at is not None else time.time()
                elapsed = max(0.0, end - self._started_at)
            pct = 100 if self._status == "completed" else self._percent

            eta_seconds: int | None = None
            if (
                self._status == "running"
                and self._phase == "training"
                and self._train_loop_started_at is not None
                and self._substep > 0
                and self._total_substeps > self._substep
            ):
                loop_elapsed = max(0.5, time.time() - self._train_loop_started_at)
                rate = loop_elapsed / self._substep
                eta_seconds = max(1, int(round(rate * (self._total_substeps - self._substep))))

            queue_items, queue_index, queue_total, overall_pct = self._queue_summary_locked()

            return {
                "status": self._status,
                "phase": self._phase,
                "message": self._message,
                "step": self._step,
                "total_steps": self._total_steps,
                "substep": self._substep,
                "total_substeps": self._total_substeps,
                "percent": pct,
                "overall_percent": overall_pct,
                "eta_seconds": eta_seconds,
                "epoch": round(self._epoch, 2),
                "loss": self._loss,
                "eval_loss": self._eval_loss,
                "loss_history": list(self._loss_history),
                "elapsed_seconds": int(elapsed),
                "output_dir": self._output_dir,
                "adapter_name": self._adapter_name,
                "base_model": self._base_model,
                "prompt_format": self._prompt_format,
                "speed_mode": self._speed_mode,
                "category_filter": self._category_filter,
                "queue": queue_items,
                "queue_index": queue_index,
                "queue_total": queue_total,
                "logs": list(self._logs),
            }

    def enqueue(self, cfg: TrainJobConfig) -> dict[str, Any]:
        """Add a job to the multi-train batch queue without starting it yet."""
        safe_cfg = TrainJobConfig(**{**asdict(cfg), "adapter_name": sanitize_adapter_name(cfg.adapter_name)})
        with self._lock:
            job = {
                "id": uuid.uuid4().hex[:8],
                "config": safe_cfg,
                "status": "queued",
                "loss": None,
                "eval_loss": None,
                "output_dir": str(OUTPUTS_DIR / safe_cfg.adapter_name),
                "error": "",
            }
            self._queue.append(job)
        return self.get_status()

    def remove_from_queue(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            self._queue = [
                item
                for item in self._queue
                if not (item["id"] == job_id and item["status"] != "running")
            ]
        return self.get_status()

    def clear_queue(self) -> dict[str, Any]:
        with self._lock:
            self._queue = [item for item in self._queue if item["status"] == "running"]
        return self.get_status()

    def start_queue(self, extra_jobs: list[TrainJobConfig] | None = None) -> dict[str, Any]:
        """Append optional jobs and start running all queued jobs sequentially."""
        if extra_jobs:
            for cfg in extra_jobs:
                self.enqueue(cfg)
        with self._lock:
            self._queue_mode = True
            self._stop_requested = False
            if self._status == "running" and self._proc is not None and self._proc.poll() is None:
                return self.get_status()
            next_job = next((j for j in self._queue if j["status"] == "queued"), None)
            if next_job is None:
                raise ValueError("কিউতে কোনো অপেক্ষমান ট্রেইনিং জব নেই। আগে '+ কিউতে যোগ করুন' চাপুন।")
            self._launch_job_locked(next_job)
        return self.get_status()

    def start(self, cfg: TrainJobConfig) -> dict[str, Any]:
        """Immediately start a single training job."""
        safe_cfg = TrainJobConfig(**{**asdict(cfg), "adapter_name": sanitize_adapter_name(cfg.adapter_name)})
        with self._lock:
            if self._status == "running" and self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("ইতিমধ্যেই একটি ট্রেইনিং চলছে। চাইলে '+ কিউতে যোগ করুন' দিয়ে পরেরটার জন্য যুক্ত করতে পারেন।")
            self._queue_mode = False
            self._stop_requested = False
            job = {
                "id": uuid.uuid4().hex[:8],
                "config": safe_cfg,
                "status": "queued",
                "loss": None,
                "eval_loss": None,
                "output_dir": str(OUTPUTS_DIR / safe_cfg.adapter_name),
                "error": "",
            }
            self._queue = [job]
            self._launch_job_locked(job)
        return self.get_status()

    def _launch_job_locked(self, job: dict[str, Any]) -> None:
        cfg: TrainJobConfig = job["config"]
        train_file = PROCESSED_DATA_DIR / "train.jsonl"
        if not train_file.exists():
            raise FileNotFoundError(
                "প্রসেসড ডেটাসেট (data/processed/train.jsonl) পাওয়া যায়নি। আগে ডেটাসেট প্রস্তুত করুন।"
            )

        safe_name = sanitize_adapter_name(cfg.adapter_name)
        out_dir = OUTPUTS_DIR / safe_name

        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "train_local.py"),
            "--base-model",
            cfg.base_model.strip(),
            "--prompt-format",
            cfg.prompt_format,
            "--speed-mode",
            cfg.speed_mode,
            "--train-file",
            str(PROCESSED_DATA_DIR / "train.jsonl"),
            "--val-file",
            str(PROCESSED_DATA_DIR / "val.jsonl"),
            "--output-dir",
            str(out_dir),
            "--epochs",
            str(cfg.epochs),
            "--max-seq-length",
            str(cfg.max_seq_length),
            "--lr",
            str(cfg.learning_rate),
            "--lora-r",
            str(cfg.lora_r),
            "--grad-accum",
            str(cfg.grad_accum),
            "--seed",
            str(cfg.seed),
        ]
        if cfg.category_filter and cfg.category_filter.strip():
            cmd.extend(["--category-filter", cfg.category_filter.strip()])
        if cfg.smoke_test:
            cmd.append("--smoke-test")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        job["status"] = "running"
        job["output_dir"] = str(out_dir)
        self._active_job_id = job["id"]

        self._logs.clear()
        self._loss_history.clear()
        self._status = "running"
        self._phase = "tokenizer"
        self._percent = 3
        cat_note = f" · {cfg.category_filter}" if cfg.category_filter else ""
        self._message = f"ট্রেইনিং শুরু হচ্ছে ({safe_name} · {cfg.speed_mode}{cat_note})..."
        self._started_at = time.time()
        self._train_loop_started_at = None
        self._finished_at = None
        self._step = 0
        self._total_steps = 5 if cfg.smoke_test else 0
        self._substep = 0
        self._total_substeps = 0
        self._epoch = 0.0
        self._loss = None
        self._eval_loss = None
        self._output_dir = str(out_dir)
        self._adapter_name = safe_name
        self._base_model = cfg.base_model.strip()
        self._prompt_format = cfg.prompt_format
        self._speed_mode = cfg.speed_mode
        self._category_filter = cfg.category_filter

        self._logs.append(f"$ {' '.join(cmd)}")

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )

        Thread(target=self._watch_process, args=(self._proc, job["id"]), daemon=True).start()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_requested = True
            self._queue_mode = False
            proc = self._proc
            if proc is not None and proc.poll() is None:
                self._message = "ট্রেইনিং থামানো হচ্ছে..."
                try:
                    proc.terminate()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                self._status = "stopped"
                self._phase = "idle"
                self._message = "ব্যবহারকারী ট্রেইনিং বন্ধ করেছেন।"
                self._finished_at = time.time()
                for item in self._queue:
                    if item["id"] == self._active_job_id:
                        item["status"] = "stopped"
                self._logs.append("[STOPPED] Training process terminated by user.")
        return self.get_status()

    def _watch_process(self, proc: subprocess.Popen[str], job_id: str) -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.replace("\r", "\n").strip()
            if not line:
                continue
            for sub in line.splitlines():
                sub = sub.strip()
                if not sub:
                    continue
                with self._lock:
                    m_stage = STAGE_RE.search(sub)
                    if m_stage:
                        self._phase = m_stage.group(1)
                        self._percent = max(self._percent, min(99, int(m_stage.group(2))))
                        self._message = m_stage.group(3).strip()

                    m_load = WEIGHT_LOAD_RE.search(sub)
                    if m_load and self._phase in ("tokenizer", "model"):
                        load_pct = int(m_load.group(1))
                        self._phase = "model"
                        self._percent = max(self._percent, 12 + int(load_pct * 0.10))
                        self._message = f"বেস মডেল GPU-তে লোড হচ্ছে ({load_pct}%)..."
                    elif self._phase in ("tokenizer", "model"):
                        m_dl = HUB_DL_RE.search(sub)
                        if m_dl and "Loading weights" not in sub:
                            dl_pct = min(100, int(m_dl.group(1)))
                            self._phase = "model"
                            self._percent = max(self._percent, 6 + int(dl_pct * 0.08))
                            self._message = f"মডেল ফাইল ডাউনলোড হচ্ছে ({dl_pct}%)..."

                    m_begin = BEGIN_RE.search(sub)
                    if m_begin:
                        self._phase = "training"
                        self._total_steps = int(m_begin.group(1))
                        self._total_substeps = int(m_begin.group(2))
                        self._train_loop_started_at = time.time()
                        self._percent = max(self._percent, 22)
                        self._message = f"ট্রেইনিং শুরু হয়েছে (মোট {self._total_steps} ধাপ)..."

                    m_sub = SUBSTEP_RE.search(sub)
                    if m_sub:
                        self._phase = "training"
                        if self._train_loop_started_at is None:
                            self._train_loop_started_at = time.time()
                        self._substep = int(m_sub.group(1))
                        self._total_substeps = max(self._substep, int(m_sub.group(2)), 1)
                        self._step = int(m_sub.group(3))
                        self._total_steps = max(self._step, int(m_sub.group(4)), 1)
                        self._epoch = float(m_sub.group(5))
                        ratio = self._substep / self._total_substeps
                        self._percent = max(self._percent, min(95, 22 + int(round(ratio * 73))))
                        loss_str = f" · Loss: {self._loss}" if self._loss is not None else ""
                        self._message = (
                            f"ট্রেইনিং চলছে — ধাপ {self._step}/{self._total_steps} "
                            f"(ব্যাচ {self._substep}/{self._total_substeps}){loss_str}"
                        )

                    m_prog = PROGRESS_RE.search(sub)
                    if m_prog:
                        self._phase = "training"
                        self._step = int(m_prog.group(1))
                        self._total_steps = max(self._step, int(m_prog.group(2)), 1)
                        self._epoch = float(m_prog.group(3))
                        try:
                            loss_val = round(float(m_prog.group(4)), 4)
                            self._loss = loss_val
                            self._loss_history.append({"step": self._step, "loss": loss_val})
                        except ValueError:
                            pass
                        step_pct = 22 + int(round((self._step / self._total_steps) * 73))
                        self._percent = max(self._percent, min(95, step_pct))
                        self._message = f"ট্রেইনিং চলছে — ধাপ {self._step}/{self._total_steps} · Loss: {self._loss}"

                    m_eval = EVAL_RE.search(sub)
                    if m_eval:
                        try:
                            self._eval_loss = round(float(m_eval.group(1)), 4)
                        except ValueError:
                            pass

                    self._logs.append(sub)

        rc = proc.wait()
        with self._lock:
            current_job = next((j for j in self._queue if j["id"] == job_id), None)
            if current_job is not None:
                current_job["loss"] = self._loss
                current_job["eval_loss"] = self._eval_loss
                if self._stop_requested:
                    current_job["status"] = "stopped"
                elif rc == 0:
                    current_job["status"] = "completed"
                else:
                    current_job["status"] = "failed"
                    current_job["error"] = f"exit code {rc}"

            # Auto-advance to the next queued job if queue mode is active
            next_job = (
                next((j for j in self._queue if j["status"] == "queued"), None)
                if (self._queue_mode and not self._stop_requested)
                else None
            )
            if next_job is not None:
                try:
                    self._launch_job_locked(next_job)
                    return
                except Exception as exc:
                    next_job["status"] = "failed"
                    next_job["error"] = str(exc)

            self._finished_at = time.time()
            if self._stop_requested:
                self._status = "stopped"
                self._phase = "idle"
                self._message = "ট্রেইনিং বন্ধ করা হয়েছে।"
            elif rc == 0 or any(j["status"] == "completed" for j in self._queue):
                completed_count = sum(1 for j in self._queue if j["status"] == "completed")
                self._status = "completed" if rc == 0 else "failed"
                self._phase = "completed" if rc == 0 else self._phase
                self._percent = 100 if rc == 0 else self._percent
                if self._total_steps > 0 and rc == 0:
                    self._step = self._total_steps
                if len(self._queue) > 1:
                    self._message = f"কিউ সম্পন্ন! {completed_count}/{len(self._queue)}টি মডেল ট্রেইন হয়েছে।"
                else:
                    self._message = f"ট্রেইনিং সফলভাবে সম্পন্ন! সেভ হয়েছে: outputs/{self._adapter_name}"
            else:
                self._status = "failed"
                self._message = f"ট্রেইনিং ব্যর্থ হয়েছে (exit code {rc}) — নিচের লগ দেখুন।"
