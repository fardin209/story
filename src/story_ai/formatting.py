"""Shared Bangla prompt formatting for training and inference.

Keeping training and inference prompt construction in one module guarantees
zero prompt-format drift between fine-tuning and story generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any
import unicodedata

from story_ai.config import DEFAULT_SYSTEM_PROMPT, LENGTH_ALIASES, LENGTH_BUCKETS


BANGLA_WORD_RE = re.compile(r"[\u0980-\u09FF]+|[A-Za-z0-9]+")
_BN_DIGIT_MAP = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")


def to_bangla_digits(value: int | str) -> str:
    """Convert ASCII digits into Bengali numerals."""
    return str(value).translate(_BN_DIGIT_MAP)


@dataclass
class StoryRequest:
    """Structured prompt specification for generating or formatting a Bangla story."""

    category: str
    tone: str = ""
    length: str = "মাঝারি (Medium)"
    tags: list[str] = field(default_factory=list)
    premise: str = ""
    title: str = ""
    characters: str = ""
    setting: str = ""


def normalize_bangla_unicode(text: str) -> str:
    """Apply Unicode NFC normalization essential for consistent Bangla characters."""
    if not text:
        return ""
    text = text.lstrip("\ufeff")
    return unicodedata.normalize("NFC", text)


def count_words(text: str) -> int:
    """Count words accurately across Bangla (including around '।') and Latin tokens."""
    return len(BANGLA_WORD_RE.findall(text))


def normalize_category(category: str) -> str:
    """Normalize Bangla or English category names while preserving Bangla script."""
    cleaned = normalize_bangla_unicode(category)
    cleaned = re.sub(r"[_]+", " ", cleaned.strip())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return "সাধারণ গল্প"
    # Apply Title Case only for pure ASCII category labels; leave Bangla script untouched
    if cleaned.isascii():
        return cleaned.title()
    return cleaned


def normalize_length(length: str | None) -> str:
    """Map Bangla or English length labels to canonical length buckets."""
    if not length or not str(length).strip():
        return ""
    key = normalize_bangla_unicode(str(length)).strip().lower()
    return LENGTH_ALIASES.get(key, normalize_bangla_unicode(str(length)).strip())


def normalize_tags(tags: list[str] | str | None) -> list[str]:
    """Accept a list or comma/semicolon-separated string of Bangla/English tags."""
    if not tags:
        return []
    if isinstance(tags, str):
        raw_items = re.split(r"[,;|،]", tags)
    else:
        raw_items = list(tags)

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_items:
        tag = normalize_bangla_unicode(str(item))
        tag = re.sub(r"\s+", " ", tag.strip())
        key = tag.lower()
        if tag and key not in seen:
            seen.add(key)
            cleaned.append(tag)
    return cleaned


def infer_length_bucket(text: str) -> str:
    """Infer 'ছোট (Short)', 'মাঝারি (Medium)', or 'বড় (Long)' from word count."""
    words = count_words(text)
    for label, (_, upper) in LENGTH_BUCKETS.items():
        if words <= upper:
            return label
    return "বড় (Long)"


def build_user_prompt(req: StoryRequest) -> str:
    """Build a consistent Bangla user instruction from a StoryRequest."""
    lines = [
        "নিচের নির্দেশনা অনুযায়ী একটি প্রাপ্তবয়স্কদের জন্য বাংলা গল্প লেখো:",
        f"ক্যাটাগরি: {normalize_category(req.category)}",
    ]
    if req.tone and req.tone.strip():
        lines.append(f"মেজাজ (টোন): {normalize_bangla_unicode(req.tone).strip()}")
    length = normalize_length(req.length)
    if length:
        lines.append(f"দৈর্ঘ্য: {length}")
    tags = normalize_tags(req.tags)
    if tags:
        lines.append(f"থিম/ট্যাগ: {', '.join(tags)}")
    if req.characters and req.characters.strip():
        lines.append(f"প্রধান চরিত্রসমূহ: {normalize_bangla_unicode(req.characters).strip()}")
    if req.setting and req.setting.strip():
        lines.append(f"স্থান ও পটভূমি: {normalize_bangla_unicode(req.setting).strip()}")
    if req.premise and req.premise.strip():
        lines.append(f"মূল ভাবনা: {normalize_bangla_unicode(req.premise).strip()}")
    if req.title and req.title.strip():
        lines.append(f"প্রস্তাবিত শিরোনাম: {normalize_bangla_unicode(req.title).strip()}")
    lines.append("নির্দেশনা পুনরাবৃত্তি না করে সরাসরি '# শিরোনাম' দিয়ে গল্পটি লেখা শুরু করো।")
    return "\n".join(lines)


def build_assistant_response(story: str, title: str = "") -> str:
    """Format the Bangla story target output consistently."""
    body = normalize_bangla_unicode(story).strip()
    clean_title = normalize_bangla_unicode(title).strip()
    if clean_title and not body.startswith("#"):
        return f"# {clean_title}\n\n{body}"
    return body


def format_chat_record(
    record: dict[str, Any],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Convert a cleaned Bangla story dict into a chat-messages training record."""
    req = StoryRequest(
        category=record["category"],
        tone=record.get("tone", ""),
        length=normalize_length(record.get("length")) or infer_length_bucket(record["story"]),
        tags=normalize_tags(record.get("tags")),
        premise=record.get("premise", ""),
        title=record.get("title", ""),
    )
    user_prompt = build_user_prompt(req)
    assistant_reply = build_assistant_response(record["story"], title=req.title)

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_reply},
        ],
        "text": format_completion_text(req, assistant_reply),
        "metadata": {
            "category": normalize_category(req.category),
            "tone": normalize_bangla_unicode(req.tone).strip(),
            "length": normalize_length(req.length),
            "tags": normalize_tags(req.tags),
            "word_count": count_words(record["story"]),
        },
    }


def format_completion_prompt(req: StoryRequest) -> str:
    """Build a plain-text Bangla prompt for non-chat base models (e.g., Qwen2.5-7B base)."""
    tags = normalize_tags(req.tags)
    header = [
        "### গল্পের বিবরণ",
        f"ক্যাটাগরি: {normalize_category(req.category)}",
    ]
    if req.tone and req.tone.strip():
        header.append(f"মেজাজ: {normalize_bangla_unicode(req.tone).strip()}")
    length = normalize_length(req.length)
    if length:
        header.append(f"দৈর্ঘ্য: {length}")
    if tags:
        header.append(f"ট্যাগ: {', '.join(tags)}")
    if req.characters and req.characters.strip():
        header.append(f"চরিত্র: {normalize_bangla_unicode(req.characters).strip()}")
    if req.setting and req.setting.strip():
        header.append(f"পটভূমি: {normalize_bangla_unicode(req.setting).strip()}")
    if req.premise and req.premise.strip():
        header.append(f"মূল ভাবনা: {normalize_bangla_unicode(req.premise).strip()}")
    if req.title and req.title.strip():
        header.append(f"শিরোনাম: {normalize_bangla_unicode(req.title).strip()}")
    header.append("\n### গল্প\n")
    return "\n".join(header)


def format_completion_text(req: StoryRequest, story_body: str) -> str:
    """Combine completion prompt + Bangla story + stop marker for base-model SFT."""
    return f"{format_completion_prompt(req)}{story_body.strip()}\n<|end_of_story|>"


def build_continuation_messages(
    req: StoryRequest,
    existing_story: str,
    direction: str = "",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    chapter_number: int = 0,
) -> list[dict[str, str]]:
    """Build multi-turn chat messages to continue or add a new chapter to a Bangla story."""
    if chapter_number >= 2:
        bn_chap = to_bangla_digits(chapter_number)
        follow_up = (
            f"গল্পটির পরবর্তী নতুন অধ্যায় লেখো। শুরুতেই '## অধ্যায় {bn_chap}' শিরোনাম দিয়ে "
            "আগের চরিত্র, পটভূমি, ভাষাশৈলী ও কাহিনির ধারাবাহিকতা বজায় রেখে সম্পূর্ণ বাংলায় পরবর্তী অধ্যায়টি লেখো।"
        )
    else:
        follow_up = (
            "গল্পটি যেখান থেকে শেষ হয়েছে ঠিক সেখান থেকেই ধারাবাহিকভাবে এগিয়ে নিয়ে যাও। "
            "একই চরিত্র, ভাষাশৈলী ও আবহ বজায় রাখো এবং সম্পূর্ণ বাংলায় লেখো।"
        )
    if direction and direction.strip():
        follow_up += f" পরবর্তী ঘটনার দিকনির্দেশনা: {normalize_bangla_unicode(direction).strip()}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": build_user_prompt(req)},
        {"role": "assistant", "content": normalize_bangla_unicode(existing_story).strip()},
        {"role": "user", "content": follow_up},
    ]


def clean_generated_text(text: str) -> str:
    """Strip stop markers, incomplete UTF-8 replacement chars, and trailing artifacts."""
    cleaned = normalize_bangla_unicode(text)
    cleaned = cleaned.replace("<|end_of_story|>", "").replace("\ufffd", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def merge_system_into_user(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fold a leading system message into the first user message (needed by Gemma-2 templates)."""
    if not messages or messages[0].get("role") != "system":
        return messages
    system_text = messages[0].get("content", "").strip()
    rest = [dict(m) for m in messages[1:]]
    if rest and rest[0].get("role") == "user":
        rest[0]["content"] = f"{system_text}\n\n{rest[0]['content']}"
        return rest
    return [{"role": "user", "content": system_text}, *rest]


def apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Apply tokenizer.apply_chat_template with graceful fallback for Gemma (no system role)."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except Exception:
        adapted = merge_system_into_user(messages)
        return tokenizer.apply_chat_template(
            adapted,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

