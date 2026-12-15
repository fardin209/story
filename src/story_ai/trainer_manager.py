"""Background subprocess manager for local LoRA fine-tuning from the web UI.

Running `scripts/train_local.py` in an isolated child process guarantees that
CUDA VRAM is completely released when training finishes or is cancelled.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock, Thread
import time
from typing import Any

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
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


@dataclass
class TrainJobConfig:
    adapter_name: str = "custom-lora"
    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    prompt_format: str = "chat"
    epochs: float = 3.0
    max_seq_length: int = 768
    learning_rate: float = 2e-4
    lora_r: int = 16
    grad_accum: int = 8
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
    """Manages a single active local LoRA training subprocess with live log/metric streaming."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._status: str = "idle"  # idle | running | completed | failed | stopped
        self._message: str = "ট্রেইনিংয়ের জন্য প্রস্তুত"
        self._logs: deque[str] = deque(maxlen=400)
        self._started_at: float | None = None
        self._train_loop_started_at: float | None = None
        self._finished_at: float | None = None
        self._phase: str = "idle"  # idle | tokenizer | model | training | saving | completed
        self._percent: int = 0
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
        self._stop_requested: bool = False

    def is_running(self) -> bool:
        with self._lock:
            return self._status == "running" and self._proc is not None and self._proc.poll() is None

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            elapsed = 0.0
            if self._started_at is not None:
                end = self._finished_at if self._finished_at is not None else time.time()
                elapsed = max(0.0, end - self._started_at)
            pct = self._percent
            if self._status == "completed":
                pct = 100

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

            return {
                "status": self._status,
                "phase": self._phase,
                "message": self._message,
                "step": self._step,
                "total_steps": self._total_steps,
                "substep": self._substep,
                "total_substeps": self._total_substeps,
                "percent": pct,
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
                "logs": list(self._logs),
            }

    def start(self, cfg: TrainJobConfig) -> dict[str, Any]:
        with self._lock:
            if self._status == "running" and self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("ইতিমধ্যেই একটি ট্রেইনিং চলছে। আগে সেটি শেষ হতে দিন বা থামান।")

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
            if cfg.smoke_test:
                cmd.append("--smoke-test")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            self._logs.clear()
            self._loss_history.clear()
            self._status = "running"
            self._phase = "tokenizer"
            self._percent = 3
            self._message = f"ট্রেইনিং শুরু হচ্ছে ({safe_name})..."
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
            self._stop_requested = False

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

            Thread(target=self._watch_process, args=(self._proc,), daemon=True).start()

        return self.get_status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._stop_requested = True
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
                self._message = "ব্যবহারকারী ট্রেইনিং বন্ধ করেছেন।"
                self._finished_at = time.time()
                self._logs.append("[STOPPED] Training process terminated by user.")
        return self.get_status()

    def _watch_process(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            # Handle tqdm carriage returns gracefully by keeping the last segment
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
                        # Map weight loading 0..100% -> overall 10..20%
                        self._phase = "model"
                        self._percent = max(self._percent, 10 + int(load_pct * 0.10))
                        self._message = f"বেস মডেল GPU-তে লোড হচ্ছে ({load_pct}%)..."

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
                        # Map training loop 0..100% -> overall 22..95%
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
            self._finished_at = time.time()
            if self._stop_requested:
                self._status = "stopped"
                self._phase = "idle"
                self._message = "ট্রেইনিং বন্ধ করা হয়েছে।"
            elif rc == 0:
                self._status = "completed"
                self._phase = "completed"
                self._percent = 100
                if self._total_steps > 0:
                    self._step = self._total_steps
                self._message = f"ট্রেইনিং সফলভাবে সম্পন্ন! সেভ হয়েছে: outputs/{self._adapter_name}"
            else:
                self._status = "failed"
                self._message = f"ট্রেইনিং ব্যর্থ হয়েছে (exit code {rc}) — নিচের লগ দেখুন।"
