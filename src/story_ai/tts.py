"""Bangla neural Text-to-Speech narration powered by edge-tts."""

from __future__ import annotations

import re

from story_ai.formatting import normalize_bangla_unicode


BANGLA_VOICES: dict[str, dict[str, str]] = {
    "nabanita": {
        "id": "bn-BD-NabanitaNeural",
        "label": "নবনীতা (বাংলাদেশ · নারী কণ্ঠ)",
        "short": "নবনীতা (নারী)",
    },
    "pradeep": {
        "id": "bn-BD-PradeepNeural",
        "label": "প্রদীপ (বাংলাদেশ · পুরুষ কণ্ঠ)",
        "short": "প্রদীপ (পুরুষ)",
    },
    "tanishaa": {
        "id": "bn-IN-TanishaaNeural",
        "label": "তানিশা (বাংলা · নারী কণ্ঠ)",
        "short": "তানিশা (নারী)",
    },
    "bashkar": {
        "id": "bn-IN-BashkarNeural",
        "label": "ভাস্কর (বাংলা · পুরুষ কণ্ঠ)",
        "short": "ভাস্কর (পুরুষ)",
    },
}

ALLOWED_RATES = {"-15%", "-10%", "+0%", "+10%", "+20%"}


def strip_markdown_for_speech(text: str) -> str:
    """Clean markdown headings/bold markers so the Bangla narrator reads naturally."""
    cleaned = normalize_bangla_unicode(text or "")
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)
    cleaned = cleaned.replace("<|end_of_story|>", "").replace("\ufffd", "")
    cleaned = re.sub(r"\n{2,}", "।\n", cleaned)
    cleaned = re.sub(r"।\s*।+", "।", cleaned)
    return cleaned.strip()


async def synthesize_bangla_mp3(
    text: str,
    voice_key: str = "nabanita",
    rate: str = "+0%",
) -> bytes:
    """Synthesize Bangla prose into MP3 bytes using Microsoft Edge Neural TTS."""
    speech_text = strip_markdown_for_speech(text)
    if not speech_text:
        raise ValueError("অডিও তৈরি করার মতো কোনো বাংলা লেখা পাওয়া যায়নি।")

    # Guardrail against extremely huge single synthesis calls
    if len(speech_text) > 12000:
        speech_text = speech_text[:12000]

    voice_info = BANGLA_VOICES.get(voice_key, BANGLA_VOICES["nabanita"])
    safe_rate = rate if rate in ALLOWED_RATES else "+0%"

    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "edge-tts ইনস্টল করা নেই। `.venv\\Scripts\\pip install edge-tts` চালান।"
        ) from exc

    communicator = edge_tts.Communicate(
        text=speech_text,
        voice=voice_info["id"],
        rate=safe_rate,
    )
    audio_chunks: list[bytes] = []
    async for chunk in communicator.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            audio_chunks.append(chunk["data"])

    if not audio_chunks:
        raise RuntimeError("বাংলা অডিও তৈরি করা যায়নি। ইন্টারনেট সংযোগ পরীক্ষা করে আবার চেষ্টা করুন।")
    return b"".join(audio_chunks)
