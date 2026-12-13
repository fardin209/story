# Bangla Story Dataset Preparation Guide (বাংলা ডেটাসেট তৈরির গাইড)

Your fine-tuned AI is only as good as the Bangla stories you train it on. This guide explains how to prepare, format, and clean your dataset for **StoryForge AI (Bangla Edition)**.

---

## 1. Choose Your Input Format (3 Easy Options)

Drop your files into `data/raw/` using **any** of these formats (you can even mix them):

### Option A — Category Folders of `.txt` Files *(Easiest!)*
Create one subfolder per category inside `data/raw/` and put UTF-8 `.txt` stories inside:

```text
data/raw/
├── রোমান্টিক গল্প/
│   ├── বৃষ্টির_সন্ধ্যা.txt
│   └── শেষ_ট্রেন.txt
├── থ্রিলার ও রহস্য/
│   └── পুরান_ঢাকার_তালা.txt
└── ভৌতিক ও অতিপ্রাকৃত/
    └── জমিদারবাড়ি.txt
```

You can optionally add metadata at the top of any `.txt` file using `---`:

```text
---
category: রোমান্টিক গল্প
title: বৃষ্টির সন্ধ্যা
tone: রোমান্টিক ও আবেগঘন
length: মাঝারি
tags: বৃষ্টি, পুরোনো প্রেম, ঢাকা
premise: বহু বছর পর বৃষ্টির সন্ধ্যায় পুরোনো প্রেমিকের সাথে দেখা।
---

আপনার সম্পূর্ণ বাংলা গল্প এখানে লিখুন...
```

*(See [`data/sample/txt_folders_example/`](../data/sample/txt_folders_example/) for a working example.)*

### Option B — Spreadsheet / CSV (`template.csv`)
Edit [`data/sample/template.csv`](../data/sample/template.csv) in **Google Sheets** (recommended — preserves UTF-8 Bangla cleanly) and download as **CSV (`.csv`)** into `data/raw/`.

| Column | Required? | Example |
| :--- | :---: | :--- |
| `category` (or `ক্যাটাগরি`) | **Yes** | `রোমান্টিক গল্প` |
| `story` (or `গল্প`) | **Yes** | Full Bangla story text (UTF-8) |
| `title` (or `শিরোনাম`) | No | `ধানমন্ডির বৃষ্টিভেজা সন্ধ্যা` |
| `tone` (or `মেজাজ`) | No | `অন্তরঙ্গ ও সংবেদনশীল` |
| `length` (or `দৈর্ঘ্য`) | No | `ছোট` / `মাঝারি` / `বড়` (auto-calculated if empty) |
| `tags` (or `ট্যাগ`) | No | `বৃষ্টি, ঢাকা, পুরোনো প্রেম` |
| `premise` (or `মূল ভাবনা`) | No | 1–2 sentence story summary/hook |

> **Tip:** Leaving `premise` empty on ~30–50% of your stories is actually helpful! It teaches the AI to generate creative stories even when you only give it a **Category** with no extra prompt.

### Option C — JSONL (`stories.jsonl`)
One JSON object per line, UTF-8 encoded (see [`data/sample/stories_sample.jsonl`](../data/sample/stories_sample.jsonl)):

```json
{"category": "রোমান্টিক গল্প", "tone": "রোমান্টিক ও আবেগঘন", "tags": ["বৃষ্টি", "ঢাকা"], "premise": "বৃষ্টির সন্ধ্যায় পুরোনো ক্যাফেতে দেখা।", "story": "আষাঢ়ের সন্ধ্যা নামতেই..."}
```

---

## 2. Critical Bangla Encoding Rule: Unicode (UTF-8) Only!

Many older Bangla documents or scraped websites use **Bijoy ANSI** font encoding (which looks like `Avgvi †mvbvi evsjv` in a plain text editor). **LLMs cannot learn Bangla from Bijoy ANSI.**

- Always save files in **UTF-8 Unicode** (Avro Keyboard / Google Docs / modern web Bangla).
- `scripts/prepare_dataset.py` automatically:
  1. Applies **Unicode NFC normalization** (fixes split nuktas like `ড়`, `ঢ়`, `য়` and vowel signs).
  2. **Detects & drops Bijoy ANSI mojibake** (`bijoy_ansi_not_unicode`).
  3. **Checks Bengali Unicode script ratio** (default >= 60% Bengali characters) so stray English/corrupted rows are filtered out.
  4. **Deduplicates** exact duplicate stories and removes ultra-short fragments (`< 60` words).

If you have legacy Bijoy files, convert them to Unicode first using a Bijoy-to-Unicode converter before running `prepare_dataset.py`.

---

## 3. How Many Bangla Stories Do You Need?

| Dataset Size | What to Expect |
| :--- | :--- |
| **12–50 stories** | Pipeline smoke-test only (model will memorize or repeat patterns). |
| **100–300 stories** | Good LoRA style & category adaptation on **Qwen2.5-3B/7B** or **Gemma-3-4B/Gemma-2-9B**. |
| **500–2,000+ stories** | Strong, diverse Bangla narrative voice across multiple categories. |

### Quality Best Practices
- **Balance categories:** Try to keep at least 30–50+ stories per category so no single genre overwhelms the rest.
- **Length & Context:** Bangla uses ~2.5–3.5 tokens per word on Qwen/Gemma tokenizers:
  - `max_seq_length = 768` (local 4 GB) ≈ **220–300 Bangla words** per training sample.
  - `max_seq_length = 2048` (Colab T4 16 GB) ≈ **600–800 Bangla words** per training sample.
  - For very long stories (2,000+ words), split them into coherent chapters/parts or increase `MAX_SEQ_LENGTH` on Colab.
- **Clean artifacts:** Remove website watermarks, page numbers, "Part 1 / Next page" footers, and broken HTML tags.
- **Responsible & Legal Data Only:** Ensure all training stories depict **consenting adults (18+)** only, exclude any non-consensual or illegal content, and respect author copyrights/licenses.

---

## 4. Run Preparation Command

```powershell
# Process your stories in data/raw/
python scripts/prepare_dataset.py --input data/raw --output data/processed

# Or test immediately with the included Bangla sample dataset
python scripts/prepare_dataset.py --input data/sample/stories_sample.jsonl --output data/processed
```

This creates:
- `data/processed/train.jsonl` — Stratified training split (85%)
- `data/processed/val.jsonl` — Stratified validation split (15%)
- `data/processed/dataset_stats.json` — Category & health metrics (automatically read by `app.py`)
