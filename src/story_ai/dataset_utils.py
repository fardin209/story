"""Bangla dataset ingestion, Unicode validation, cleaning, and stratified splitting.

Uses only the Python standard library so dataset preparation works out of the box
on any Python environment without installing ML dependencies first.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
from typing import Any

from story_ai.config import DEFAULT_SYSTEM_PROMPT
from story_ai.formatting import (
    count_words,
    format_chat_record,
    infer_length_bucket,
    looks_like_banglish,
    normalize_bangla_unicode,
    normalize_category,
    normalize_length,
    normalize_tags,
)


BANGLA_CHAR_RE = re.compile(r"[\u0980-\u09FF]")
ALPHA_CHAR_RE = re.compile(r"[\u0980-\u09FFA-Za-z]")
# Common markers of non-Unicode Bijoy ANSI encoded Bangla text (mojibake)
BIJOY_HINT_RE = re.compile(r"[†‡•‰‹›™¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿]")


def bangla_script_ratio(text: str) -> float:
    """Return fraction of alphabetic characters that belong to the Bengali Unicode block."""
    alpha_chars = ALPHA_CHAR_RE.findall(text)
    if not alpha_chars:
        return 0.0
    bn_chars = BANGLA_CHAR_RE.findall(text)
    return len(bn_chars) / len(alpha_chars)


def looks_like_bijoy_ansi(text: str) -> bool:
    """Detect legacy Bijoy ANSI encoding (e.g. 'Avgvi †mvbvi evsjv') instead of Unicode."""
    if bangla_script_ratio(text) >= 0.2:
        return False
    return len(BIJOY_HINT_RE.findall(text)) >= 3


def clean_story_text(text: str) -> str:
    """Apply NFC Unicode normalization and normalize whitespace cleanly.

    Preserves legitimate Bangla ZWJ/ZWNJ (\\u200d/\\u200c) used in conjuncts.
    """
    if not text:
        return ""
    text = normalize_bangla_unicode(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_frontmatter_txt(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse optional key: value header lines separated by '---' in .txt files."""
    stripped = normalize_bangla_unicode(raw_text).lstrip()
    if stripped.startswith("---\n") or stripped.startswith("---\r\n"):
        parts = re.split(r"\r?\n---\r?\n", stripped[4:], maxsplit=1)
        if len(parts) == 2:
            header_block, body = parts
            meta: dict[str, str] = {}
            for line in header_block.splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    meta[key.strip().lower()] = val.strip()
            return meta, body
    return {}, raw_text


def load_raw_records(input_path: Path) -> list[dict[str, Any]]:
    """Load story records from a .jsonl, .json, .csv file, or a directory of files.

    Directory mode supports:
    - Category subfolders of .txt files:  <dir>/<ক্যাটাগরি>/<গল্পের_নাম>.txt
    - Mixed .jsonl / .json / .csv files inside <dir>
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    records: list[dict[str, Any]] = []

    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix == ".jsonl":
            records.extend(_load_jsonl(input_path))
        elif suffix == ".json":
            records.extend(_load_json(input_path))
        elif suffix == ".csv":
            records.extend(_load_csv(input_path))
        else:
            raise ValueError(f"Unsupported file type '{suffix}'. Use .jsonl, .json, .csv, or a folder.")
        return records

    for file_path in sorted(input_path.rglob("*")):
        if not file_path.is_file() or file_path.name.startswith("."):
            continue
        suffix = file_path.suffix.lower()
        if suffix == ".jsonl":
            records.extend(_load_jsonl(file_path))
        elif suffix == ".json":
            records.extend(_load_json(file_path))
        elif suffix == ".csv":
            records.extend(_load_csv(file_path))
        elif suffix == ".txt":
            rel_parts = file_path.relative_to(input_path).parts
            inferred_category = rel_parts[0] if len(rel_parts) >= 2 else "সাধারণ গল্প"
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
            meta, body = _parse_frontmatter_txt(raw_text)
            default_title = file_path.stem.replace("_", " ").replace("-", " ").strip()
            records.append(
                {
                    "category": meta.get("category") or meta.get("ক্যাটাগরি") or inferred_category,
                    "title": meta.get("title") or meta.get("শিরোনাম") or default_title,
                    "tone": meta.get("tone") or meta.get("মেজাজ") or "",
                    "length": meta.get("length") or meta.get("দৈর্ঘ্য") or "",
                    "tags": meta.get("tags") or meta.get("ট্যাগ") or "",
                    "premise": meta.get("premise") or meta.get("মূল ভাবনা") or "",
                    "story": body,
                    "_source": str(file_path),
                }
            )
    return records


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if isinstance(obj, dict):
                obj.setdefault("_source", f"{path}:{line_no}")
                rows.append(obj)
    return rows


def _load_json(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict) and isinstance(data.get("stories"), list):
        return [item for item in data["stories"] if isinstance(item, dict)]
    raise ValueError(f"{path} must contain a JSON array of story objects or {{'stories': [...]}}.")


def _load_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            normalized = {k.strip().lower(): (v or "") for k, v in row.items() if k is not None}
            normalized.setdefault("_source", str(path))
            rows.append(normalized)
    return rows


def validate_and_clean_records(
    raw_records: list[dict[str, Any]],
    min_words: int = 60,
    max_words: int = 12000,
    min_bangla_ratio: float = 0.60,
    allow_banglish: bool = True,
    deduplicate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Clean, validate Bangla Unicode (and optionally Banglish), filter, and deduplicate stories.

    Returns (cleaned_records, report_dict).
    """
    cleaned: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    dropped_reasons: Counter[str] = Counter()

    for raw in raw_records:
        story_raw = raw.get("story") or raw.get("গল্প") or raw.get("text") or raw.get("content") or ""
        category_raw = raw.get("category") or raw.get("ক্যাটাগরি") or raw.get("genre") or ""

        if not str(category_raw).strip():
            dropped_reasons["missing_category"] += 1
            continue

        story_clean = clean_story_text(str(story_raw))
        if not story_clean:
            dropped_reasons["missing_story"] += 1
            continue

        if looks_like_bijoy_ansi(story_clean):
            dropped_reasons["bijoy_ansi_not_unicode"] += 1
            continue

        bn_ratio = bangla_script_ratio(story_clean)
        is_banglish = allow_banglish and looks_like_banglish(story_clean)
        if bn_ratio < min_bangla_ratio and not is_banglish:
            dropped_reasons["low_bangla_script_ratio"] += 1
            continue

        word_count = count_words(story_clean)
        if word_count < min_words:
            dropped_reasons["too_short"] += 1
            continue
        if word_count > max_words:
            dropped_reasons["too_long"] += 1
            continue

        if deduplicate:
            fingerprint = hashlib.sha256(re.sub(r"\s+", " ", story_clean).encode("utf-8")).hexdigest()
            if fingerprint in seen_hashes:
                dropped_reasons["duplicate"] += 1
                continue
            seen_hashes.add(fingerprint)

        category = normalize_category(str(category_raw))
        tags = normalize_tags(raw.get("tags") or raw.get("ট্যাগ") or raw.get("subcategories"))
        length_label = (
            normalize_length(raw.get("length") or raw.get("দৈর্ঘ্য"))
            or infer_length_bucket(story_clean)
        )

        cleaned.append(
            {
                "category": category,
                "title": normalize_bangla_unicode(str(raw.get("title") or raw.get("শিরোনাম") or "")).strip(),
                "tone": normalize_bangla_unicode(str(raw.get("tone") or raw.get("মেজাজ") or "")).strip(),
                "length": length_label,
                "tags": tags,
                "premise": normalize_bangla_unicode(
                    str(raw.get("premise") or raw.get("মূল ভাবনা") or raw.get("prompt") or "")
                ).strip(),
                "story": story_clean,
                "word_count": word_count,
                "bangla_ratio": round(bn_ratio, 3),
            }
        )

    word_counts = [r["word_count"] for r in cleaned]
    bn_ratios = [r["bangla_ratio"] for r in cleaned]
    category_counts = Counter(r["category"] for r in cleaned)
    tone_counts = Counter(r["tone"] for r in cleaned if r["tone"])
    length_counts = Counter(r["length"] for r in cleaned)

    report = {
        "language": "bn",
        "total_raw": len(raw_records),
        "total_cleaned": len(cleaned),
        "total_dropped": len(raw_records) - len(cleaned),
        "dropped_reasons": dict(dropped_reasons),
        "categories": dict(sorted(category_counts.items())),
        "tones": dict(sorted(tone_counts.items())),
        "lengths": dict(sorted(length_counts.items())),
        "avg_bangla_script_ratio": round(statistics.mean(bn_ratios), 3) if bn_ratios else 0.0,
        "word_count_stats": {
            "min": min(word_counts) if word_counts else 0,
            "median": int(statistics.median(word_counts)) if word_counts else 0,
            "mean": round(statistics.mean(word_counts), 1) if word_counts else 0.0,
            "max": max(word_counts) if word_counts else 0,
        },
    }
    return cleaned, report


def stratified_split(
    records: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into train and validation sets stratified by category.

    Ensures every category with >= 2 examples contributes at least 1 example to
    validation while keeping single-example categories in training.
    """
    if not 0.0 < val_ratio < 0.5:
        raise ValueError("val_ratio must be strictly between 0.0 and 0.5.")

    rng = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_category[rec["category"]].append(rec)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []

    for category in sorted(by_category):
        group = list(by_category[category])
        rng.shuffle(group)
        if len(group) < 2:
            train_records.extend(group)
            continue
        n_val = max(1, int(round(len(group) * val_ratio)))
        n_val = min(n_val, len(group) - 1)
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    return train_records, val_records


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """Write a list of dicts to a UTF-8 JSONL file preserving Bangla characters."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def prepare_training_files(
    input_path: Path,
    output_dir: Path,
    val_ratio: float = 0.15,
    min_words: int = 60,
    max_words: int = 12000,
    min_bangla_ratio: float = 0.60,
    seed: int = 42,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Full pipeline: ingest -> clean/validate Bangla Unicode -> split -> format -> save JSONL + stats."""
    raw = load_raw_records(input_path)
    cleaned, report = validate_and_clean_records(
        raw,
        min_words=min_words,
        max_words=max_words,
        min_bangla_ratio=min_bangla_ratio,
        deduplicate=True,
    )
    if not cleaned:
        raise ValueError(
            f"No valid Bangla stories remained after cleaning "
            f"(raw={len(raw)}, dropped={report['dropped_reasons']})."
        )

    train_raw, val_raw = stratified_split(cleaned, val_ratio=val_ratio, seed=seed)

    train_formatted = [format_chat_record(r, system_prompt=system_prompt) for r in train_raw]
    val_formatted = [format_chat_record(r, system_prompt=system_prompt) for r in val_raw]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train_formatted, output_dir / "train.jsonl")
    write_jsonl(val_formatted, output_dir / "val.jsonl")

    stats = {
        **report,
        "train_count": len(train_formatted),
        "val_count": len(val_formatted),
        "val_ratio": val_ratio,
        "seed": seed,
        "source_path": str(input_path),
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return stats


def add_raw_bangla_story(
    category: str,
    story: str,
    title: str = "",
    tone: str = "",
    tags: str = "",
    premise: str = "",
    raw_dir: Path | None = None,
    min_words: int = 40,
    min_bangla_ratio: float = 0.60,
    allow_banglish: bool = True,
) -> dict[str, Any]:
    """Validate and save a single Bangla or Banglish story as UTF-8 .txt inside data/raw/<category>/."""
    from story_ai.config import RAW_DATA_DIR

    target_root = raw_dir or RAW_DATA_DIR
    clean_cat = normalize_category(category)
    clean_body = clean_story_text(story)

    if not clean_cat:
        raise ValueError("একটি ক্যাটাগরি নির্বাচন বা টাইপ করুন।")
    if not clean_body:
        raise ValueError("গল্পের মূল লেখা ফাঁকা রাখা যাবে না।")
    if looks_like_bijoy_ansi(clean_body):
        raise ValueError(
            "বিজয় (Bijoy ANSI) ফন্টের লেখা শনাক্ত হয়েছে! আগে ইউনিকোড বাংলায় (অভ্র/UTF-8) রূপান্তর করে দিন।"
        )

    bn_ratio = bangla_script_ratio(clean_body)
    is_banglish = allow_banglish and looks_like_banglish(clean_body)
    if bn_ratio < min_bangla_ratio and not is_banglish:
        raise ValueError(
            f"গল্পটি ইউনিকোড বাংলা অথবা বাংলিশ হতে হবে (বর্তমান বাংলা অক্ষর {bn_ratio * 100:.0f}%)।"
        )

    words = count_words(clean_body)
    if words < min_words:
        raise ValueError(f"গল্পটি বড্ড ছোট ({words} শব্দ) — ট্রেইনিংয়ের জন্য অন্তত {min_words} শব্দ লিখুন।")

    safe_cat_dir = re.sub(r'[<>:"/\\|?*]+', "_", clean_cat).strip(" .") or "সাধারণ গল্প"
    clean_title = normalize_bangla_unicode(title).strip()
    slug_source = clean_title or clean_body[:36]
    safe_slug = re.sub(r"[^\w\u0980-\u09FF-]+", "_", slug_source).strip("_")[:48] or "story"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    cat_dir = target_root / safe_cat_dir
    cat_dir.mkdir(parents=True, exist_ok=True)
    file_path = cat_dir / f"{ts}_{safe_slug}.txt"

    meta_lines = ["---", f"category: {clean_cat}"]
    if clean_title:
        meta_lines.append(f"title: {clean_title}")
    if tone and tone.strip():
        meta_lines.append(f"tone: {normalize_bangla_unicode(tone).strip()}")
    norm_tags = normalize_tags(tags)
    if norm_tags:
        meta_lines.append(f"tags: {', '.join(norm_tags)}")
    if premise and premise.strip():
        meta_lines.append(f"premise: {normalize_bangla_unicode(premise).strip()}")
    meta_lines.extend(["---", "", clean_body, ""])

    file_path.write_text("\n".join(meta_lines), encoding="utf-8")
    return {
        "path": str(file_path),
        "filename": file_path.name,
        "category": clean_cat,
        "word_count": words,
        "bangla_ratio": round(bn_ratio, 3),
    }


def split_bangla_story_chunks(
    text: str,
    target_words: int = 450,
    min_chunk_words: int = 80,
) -> list[str]:
    """Split a long Bangla transcript/story on sentence boundaries into training-sized chunks."""
    cleaned = clean_story_text(text)
    if not cleaned:
        return []
    if count_words(cleaned) <= int(target_words * 1.35):
        return [cleaned]

    # Split preserving Bangla dari (।), ?, ! and paragraph breaks
    raw_sentences = [
        s.strip()
        for s in re.split(r"(?<=[।?!])\s+|\n{2,}", cleaned)
        if s.strip()
    ]
    if not raw_sentences:
        return [cleaned]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in raw_sentences:
        sent_words = count_words(sent)
        if current and current_words + sent_words > target_words:
            chunks.append(" ".join(current).strip())
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        tail = " ".join(current).strip()
        if chunks and count_words(tail) < min_chunk_words:
            chunks[-1] = f"{chunks[-1]}\n\n{tail}".strip()
        else:
            chunks.append(tail)

    return chunks


def add_bulk_bangla_stories(
    category: str,
    raw_text: str,
    title: str = "",
    tone: str = "",
    tags: str = "",
    premise: str = "",
    split_long: bool = False,
    target_chunk_words: int = 450,
    raw_dir: Path | None = None,
    min_words: int = 40,
    min_bangla_ratio: float = 0.60,
) -> dict[str, Any]:
    """Ingest one or multiple Bangla stories (separated by '===') into data/raw/<category>/."""
    from story_ai.formatting import to_bangla_digits

    normalized = clean_story_text(raw_text)
    if not normalized:
        raise ValueError("গল্পের লেখা ফাঁকা রাখা যাবে না।")

    # Split multiple stories delimited by a line containing ===
    raw_parts = [p.strip() for p in re.split(r"\n\s*={3,}\s*\n", normalized) if p.strip()]
    if not raw_parts:
        raw_parts = [normalized]

    expanded: list[tuple[str, str]] = []
    base_title = normalize_bangla_unicode(title).strip()

    for idx, part in enumerate(raw_parts, start=1):
        part_title = base_title
        if len(raw_parts) > 1 and base_title:
            part_title = f"{base_title} (গল্প {to_bangla_digits(idx)})"

        if split_long:
            sub_chunks = split_bangla_story_chunks(part, target_words=target_chunk_words)
            for c_idx, chunk in enumerate(sub_chunks, start=1):
                c_title = (
                    f"{part_title} — পর্ব {to_bangla_digits(c_idx)}"
                    if (part_title and len(sub_chunks) > 1)
                    else part_title
                )
                expanded.append((c_title, chunk))
        else:
            expanded.append((part_title, part))

    saved_items: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, (item_title, item_body) in enumerate(expanded, start=1):
        try:
            saved = add_raw_bangla_story(
                category=category,
                story=item_body,
                title=item_title,
                tone=tone,
                tags=tags,
                premise=premise if len(expanded) == 1 else "",
                raw_dir=raw_dir,
                min_words=min_words,
                min_bangla_ratio=min_bangla_ratio,
            )
            saved_items.append(saved)
        except ValueError as exc:
            errors.append(f"অংশ {idx}: {exc}")

    if not saved_items:
        raise ValueError(errors[0] if errors else "কোনো বৈধ বাংলা গল্প সংরক্ষণ করা যায়নি।")

    return {
        "saved_count": len(saved_items),
        "skipped_count": len(errors),
        "total_words": sum(item["word_count"] for item in saved_items),
        "files": saved_items,
        "errors": errors,
    }
