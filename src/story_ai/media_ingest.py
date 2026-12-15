"""YouTube audio/subtitle and local audio-file Bangla story ingestion.

Downloads audio from a YouTube video using `yt-dlp` and transcribes Bangla speech
into clean Unicode text using `faster-whisper` (which decodes audio via PyAV,
so no external ffmpeg.exe installation is required on Windows).
"""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
from threading import Lock, Thread
import time
from typing import Any, Callable
from urllib.parse import urlparse

from story_ai.dataset_utils import bangla_script_ratio, clean_story_text
from story_ai.formatting import count_words, normalize_bangla_unicode


YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "music.youtube.com",
}

ALLOWED_WHISPER_MODELS = {"tiny", "base", "small", "medium"}
ALLOWED_AUDIO_EXTENSIONS = {".mp3", ".m4a", ".wav", ".ogg", ".webm", ".flac", ".aac", ".opus"}

_VTT_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}")
_VTT_TAG_RE = re.compile(r"<[^>]+>")


def is_valid_youtube_url(url: str) -> bool:
    """Validate that the input is an HTTP(S) YouTube URL."""
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in YOUTUBE_HOSTS


def parse_vtt_to_text(vtt_content: str) -> str:
    """Extract deduplicated clean prose from a WebVTT/SRT subtitle file."""
    lines: list[str] = []
    last_line = ""
    for raw in vtt_content.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        if _VTT_TIME_RE.match(line) or line.isdigit():
            continue
        line = _VTT_TAG_RE.sub("", line).strip()
        line = line.replace("&nbsp;", " ").replace("&amp;", "&").strip()
        line = normalize_bangla_unicode(line)
        if not line or line == last_line:
            continue
        # Avoid overlapping rolling auto-caption duplicates
        if last_line and line.startswith(last_line):
            delta = line[len(last_line):].strip()
            if delta:
                lines.append(delta)
            last_line = line
            continue
        lines.append(line)
        last_line = line

    joined = re.sub(r"\s+", " ", " ".join(lines)).strip()
    return clean_story_text(joined)


def _format_segments_to_paragraphs(segments: list[tuple[float, float, str]]) -> str:
    """Group Whisper speech segments into readable Bangla paragraphs."""
    paragraphs: list[str] = []
    current: list[str] = []
    prev_end = 0.0

    for start, end, text in segments:
        piece = normalize_bangla_unicode(text).strip()
        if not piece:
            continue
        pause = start - prev_end if prev_end > 0 else 0.0
        current.append(piece)
        prev_end = end
        # Start a new paragraph after a natural pause or ~5 segments
        if (pause >= 2.2 and len(current) >= 2) or len(current) >= 6:
            paragraphs.append(" ".join(current))
            current = []

    if current:
        paragraphs.append(" ".join(current))

    return clean_story_text("\n\n".join(paragraphs))


def transcribe_audio_with_whisper(
    audio_path: Path,
    model_size: str = "small",
    language: str = "bn",
    on_progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe a local audio file into Unicode Bangla prose using faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper ইনস্টল করা নেই। `.venv\\Scripts\\pip install faster-whisper` চালান।"
        ) from exc

    safe_size = model_size if model_size in ALLOWED_WHISPER_MODELS else "small"
    if on_progress:
        on_progress(35, f"Whisper ({safe_size}) মডেল লোড হচ্ছে...")

    # Try CUDA int8_float16 first if available, else fall back seamlessly to CPU int8
    model = None
    used_device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            try:
                model = WhisperModel(safe_size, device="cuda", compute_type="int8_float16")
                used_device = "cuda"
            except Exception:
                model = None
    except Exception:
        model = None

    if model is None:
        model = WhisperModel(safe_size, device="cpu", compute_type="int8")
        used_device = "cpu"

    if on_progress:
        on_progress(48, f"অডিও থেকে বাংলা কথা লেখা হচ্ছে ({used_device.upper()} · {safe_size})...")

    segments_iter, info = model.transcribe(
        str(audio_path),
        language=language or "bn",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 600},
        beam_size=3,
    )

    total_duration = float(getattr(info, "duration", 0.0) or 0.0)
    collected: list[tuple[float, float, str]] = []

    for seg in segments_iter:
        collected.append((float(seg.start), float(seg.end), str(seg.text)))
        if on_progress and total_duration > 0:
            ratio = min(1.0, float(seg.end) / total_duration)
            pct = 48 + int(ratio * 48)
            on_progress(pct, f"অডিও ট্রান্সক্রাইব চলছে ({int(ratio * 100)}%)...")

    text = _format_segments_to_paragraphs(collected)
    if not text:
        raise RuntimeError("অডিও থেকে কোনো স্পষ্ট বাংলা কথা শনাক্ত করা যায়নি।")

    return {
        "text": text,
        "word_count": count_words(text),
        "bangla_ratio": round(bangla_script_ratio(text), 3),
        "duration_seconds": int(total_duration),
        "device": used_device,
        "whisper_model": safe_size,
    }


def extract_story_from_youtube(
    url: str,
    mode: str = "audio_whisper",
    whisper_model: str = "small",
    on_progress: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Download audio (or Bangla subtitles) from YouTube and return clean Bangla story text."""
    if not is_valid_youtube_url(url):
        raise ValueError("সঠিক YouTube ভিডিও লিংক দিন (যেমন: https://www.youtube.com/watch?v=...)।")

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp ইনস্টল করা নেই। `.venv\\Scripts\\pip install yt-dlp` চালান।"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="kothamahal_yt_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        if mode == "subtitles":
            if on_progress:
                on_progress(20, "YouTube ভিডিও থেকে বাংলা সাবটাইটেল খোঁজা হচ্ছে...")
            sub_opts: dict[str, Any] = {
                "skip_download": True,
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": ["bn", "bn-BD", "bn-IN"],
                "subtitlesformat": "vtt",
                "outtmpl": str(tmp_path / "video.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
            }
            with yt_dlp.YoutubeDL(sub_opts) as ydl:
                info = ydl.extract_info(url.strip(), download=True)

            title = normalize_bangla_unicode(str(info.get("title") or "")).strip()
            duration = int(info.get("duration") or 0)
            vtt_files = sorted(tmp_path.glob("*.vtt"))
            if not vtt_files:
                raise RuntimeError(
                    "এই YouTube ভিডিওতে বাংলা সাবটাইটেল পাওয়া যায়নি। "
                    "'অডিও থেকে বাংলা (Whisper AI)' মোড বেছে আবার চেষ্টা করুন!"
                )
            text = parse_vtt_to_text(vtt_files[0].read_text(encoding="utf-8", errors="replace"))
            if not text:
                raise RuntimeError("সাবটাইটেল ফাইল থেকে কোনো বাংলা টেক্সট পাওয়া যায়নি।")
            return {
                "title": title,
                "text": text,
                "word_count": count_words(text),
                "bangla_ratio": round(bangla_script_ratio(text), 3),
                "duration_seconds": duration,
                "source_mode": "subtitles",
            }

        # Default: download audio-only track and transcribe via Whisper
        if on_progress:
            on_progress(12, "YouTube ভিডিওর অডিও ডাউনলোড হচ্ছে...")

        dl_opts: dict[str, Any] = {
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "outtmpl": str(tmp_path / "audio.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(dl_opts) as ydl:
            info = ydl.extract_info(url.strip(), download=True)

        title = normalize_bangla_unicode(str(info.get("title") or "")).strip()
        duration = int(info.get("duration") or 0)

        downloaded = [p for p in tmp_path.iterdir() if p.is_file() and p.name.startswith("audio.")]
        if not downloaded:
            raise RuntimeError("YouTube থেকে অডিও ডাউনলোড করা যায়নি।")

        result = transcribe_audio_with_whisper(
            audio_path=downloaded[0],
            model_size=whisper_model,
            language="bn",
            on_progress=on_progress,
        )
        return {
            "title": title,
            "text": result["text"],
            "word_count": result["word_count"],
            "bangla_ratio": result["bangla_ratio"],
            "duration_seconds": duration or result["duration_seconds"],
            "source_mode": f"whisper-{result['whisper_model']} ({result['device']})",
        }


class MediaIngestManager:
    """Runs YouTube / audio transcription in a background thread with live progress polling."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._status: str = "idle"  # idle | running | completed | failed
        self._percent: int = 0
        self._message: str = "ইউটিউব লিংক বা অডিও ফাইলের জন্য প্রস্তুত"
        self._result: dict[str, Any] | None = None
        self._error: str = ""
        self._started_at: float | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._status == "running"

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._status,
                "percent": self._percent,
                "message": self._message,
                "result": self._result,
                "error": self._error,
            }

    def _set_progress(self, pct: int, msg: str) -> None:
        with self._lock:
            self._percent = max(0, min(100, pct))
            self._message = msg

    def start_youtube(self, url: str, mode: str = "audio_whisper", whisper_model: str = "small") -> dict[str, Any]:
        if not is_valid_youtube_url(url):
            raise ValueError("সঠিক YouTube লিংক দিন (যেমন: https://www.youtube.com/watch?v=...)।")

        with self._lock:
            if self._status == "running":
                raise RuntimeError("ইতিমধ্যেই একটি ইউটিউব/অডিও প্রসেসিং চলছে — শেষ হওয়া পর্যন্ত অপেক্ষা করুন।")
            self._status = "running"
            self._percent = 5
            self._message = "ইউটিউব লিংক যাচাই হচ্ছে..."
            self._result = None
            self._error = ""
            self._started_at = time.time()

        def _worker() -> None:
            try:
                res = extract_story_from_youtube(
                    url=url,
                    mode=mode,
                    whisper_model=whisper_model,
                    on_progress=self._set_progress,
                )
                with self._lock:
                    self._status = "completed"
                    self._percent = 100
                    self._result = res
                    self._message = f"সম্পন্ন! মোট {res['word_count']} বাংলা শব্দ পাওয়া গেছে — নিচে রিভিউ করে সেভ করুন।"
            except Exception as exc:
                with self._lock:
                    self._status = "failed"
                    self._error = str(exc)
                    self._message = f"ত্রুটি: {exc}"

        Thread(target=_worker, daemon=True).start()
        return self.get_status()

    def start_audio_file(
        self,
        audio_bytes: bytes,
        filename: str,
        whisper_model: str = "small",
    ) -> dict[str, Any]:
        suffix = Path(filename or "audio.mp3").suffix.lower()
        if suffix not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"অসমর্থিত অডিও ফরম্যাট ({suffix})। .mp3, .m4a, .wav, .ogg বা .webm ফাইল দিন।"
            )
        if not audio_bytes:
            raise ValueError("অডিও ফাইলটি ফাঁকা।")

        with self._lock:
            if self._status == "running":
                raise RuntimeError("ইতিমধ্যেই একটি অডিও প্রসেসিং চলছে — শেষ হওয়া পর্যন্ত অপেক্ষা করুন।")
            self._status = "running"
            self._percent = 10
            self._message = "অডিও ফাইল প্রস্তুত করা হচ্ছে..."
            self._result = None
            self._error = ""
            self._started_at = time.time()

        clean_title = normalize_bangla_unicode(Path(filename).stem.replace("_", " ").replace("-", " ")).strip()

        def _worker() -> None:
            try:
                with tempfile.TemporaryDirectory(prefix="kothamahal_audio_") as tmp_dir:
                    temp_audio = Path(tmp_dir) / f"upload{suffix}"
                    temp_audio.write_bytes(audio_bytes)
                    res = transcribe_audio_with_whisper(
                        audio_path=temp_audio,
                        model_size=whisper_model,
                        language="bn",
                        on_progress=self._set_progress,
                    )
                res["title"] = clean_title
                res["source_mode"] = f"audio-whisper-{res['whisper_model']} ({res['device']})"
                with self._lock:
                    self._status = "completed"
                    self._percent = 100
                    self._result = res
                    self._message = f"সম্পন্ন! অডিও থেকে {res['word_count']} বাংলা শব্দ পাওয়া গেছে।"
            except Exception as exc:
                with self._lock:
                    self._status = "failed"
                    self._error = str(exc)
                    self._message = f"ত্রুটি: {exc}"

        Thread(target=_worker, daemon=True).start()
        return self.get_status()
