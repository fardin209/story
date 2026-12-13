#!/usr/bin/env python3
"""Prepare raw Bangla story files (JSONL, JSON, CSV, or .txt category folders)
into clean, Unicode-validated train/validation JSONL files for fine-tuning.

Usage:
    python scripts/prepare_dataset.py --input data/sample/stories_sample.jsonl
    python scripts/prepare_dataset.py --input data/raw --output data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure UTF-8 printing on Windows terminals for Bangla text
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from story_ai.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SAMPLE_DATA_DIR
from story_ai.dataset_utils import prepare_training_files


def _has_real_files(directory: Path) -> bool:
    if not directory.exists():
        return False
    return any(p.is_file() and not p.name.startswith(".") for p in directory.rglob("*"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, validate Bangla Unicode, and split stories into train/val JSONL."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input file (.jsonl/.json/.csv) or folder (supports category subfolders of .txt files). "
        "Defaults to data/raw if populated, otherwise data/sample/stories_sample.jsonl.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Directory to write train.jsonl, val.jsonl, and dataset_stats.json (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Fraction of stories per category reserved for validation (default: 0.15).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=60,
        help="Drop stories shorter than this many words (default: 60).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=12000,
        help="Drop stories longer than this many words (default: 12000).",
    )
    parser.add_argument(
        "--min-bangla-ratio",
        type=float,
        default=0.60,
        help="Minimum fraction of Bengali Unicode letters required per story (default: 0.60).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val splitting (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.input is None:
        if _has_real_files(RAW_DATA_DIR):
            input_path = RAW_DATA_DIR
            print(f"[INFO] Found your dataset in {RAW_DATA_DIR}")
        else:
            input_path = SAMPLE_DATA_DIR / "stories_sample.jsonl"
            print(f"[INFO] data/raw is empty — using sample Bangla dataset: {input_path}")
    else:
        input_path = args.input

    stats = prepare_training_files(
        input_path=input_path,
        output_dir=args.output,
        val_ratio=args.val_ratio,
        min_words=args.min_words,
        max_words=args.max_words,
        min_bangla_ratio=args.min_bangla_ratio,
        seed=args.seed,
    )

    print("\n=== Bangla Dataset Preparation Complete ===")
    print(f"Source             : {stats['source_path']}")
    print(f"Raw stories loaded : {stats['total_raw']}")
    print(f"Cleaned & kept     : {stats['total_cleaned']}")
    print(f"Dropped            : {stats['total_dropped']}")
    if stats["dropped_reasons"]:
        print(f"Drop breakdown     : {stats['dropped_reasons']}")
        if stats["dropped_reasons"].get("bijoy_ansi_not_unicode"):
            print(
                "[WARNING] Legacy Bijoy ANSI text detected! Convert Bijoy text to Unicode (UTF-8 / Avro) "
                "before training, otherwise the model cannot learn Bangla properly."
            )
    print(f"Avg Bangla script  : {stats['avg_bangla_script_ratio'] * 100:.1f}%")
    print(f"Word count stats   : {stats['word_count_stats']}")
    print(f"Train / Val split  : {stats['train_count']} train / {stats['val_count']} val")
    print("\nCategories:")
    for cat, count in stats["categories"].items():
        print(f"  - {cat}: {count}")
    print(f"\nSaved files to     : {args.output}")
    print("  - train.jsonl  (upload this + val.jsonl to Colab, or train locally!)")
    print("  - val.jsonl")
    print("  - dataset_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
