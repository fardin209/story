"""Unit and end-to-end verification tests for StoryForge AI (Bangla Edition).

Uses only Python stdlib (unittest) so tests run cleanly before installing ML packages.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from story_ai.dataset_utils import (
    add_bulk_bangla_stories,
    add_raw_bangla_story,
    bangla_script_ratio,
    load_raw_records,
    looks_like_bijoy_ansi,
    prepare_training_files,
    split_bangla_story_chunks,
    stratified_split,
    validate_and_clean_records,
)
from story_ai.formatting import (
    StoryRequest,
    apply_chat_template_safe,
    build_continuation_messages,
    build_user_prompt,
    clean_generated_text,
    count_words,
    format_chat_record,
    looks_like_banglish,
    merge_system_into_user,
    normalize_bangla_unicode,
    normalize_category,
    normalize_tags,
    to_bangla_digits,
)
from story_ai.generator import read_saved_story, save_story_markdown
from story_ai.media_ingest import is_valid_youtube_url, parse_vtt_to_text
from story_ai.trainer_manager import (
    BEGIN_RE,
    PROGRESS_RE,
    STAGE_RE,
    SUBSTEP_RE,
    WEIGHT_LOAD_RE,
    sanitize_adapter_name,
)
from story_ai.tts import strip_markdown_for_speech


SAMPLE_BANGLA_BODY = (
    "আষাঢ়ের সন্ধ্যা নামতেই শহরের রাস্তাগুলো বৃষ্টির জলে ভিজে উঠল। "
    "পুরোনো ক্যাফের কাচের জানালার পাশে বসে নিহা চায়ের কাপ হাতে বাইরে তাকিয়ে ছিল। "
    "বহু বছর পর হঠাৎ দরজা খুলে ভেতরে ঢুকল রাফি, হাতে ভেজা ছাতা আর চোখে চেনা হাসি। "
    "দুজনের মাঝের দীর্ঘ নীরবতা ধীরে ধীরে গলে গেল পুরোনো গল্প আর বৃষ্টির মৃদু শব্দে। "
    "সেই সন্ধ্যায় তারা বুঝল, সময়ের ব্যবধান সব অনুভূতিকে মুছে ফেলতে পারে না। "
    "ক্যাফের মৃদু আলোয় তাদের নতুন অধ্যায় শুরু হলো নিঃশব্দ আশ্বাসে। "
    "রাতের আকাশে তখন মেঘ সরে গিয়ে হালকা বাতাস বইতে শুরু করেছে, আর শহরের আলো ঝলমল করছে।"
)


class TestBanglaFormatting(unittest.TestCase):
    def test_nfc_normalization_and_word_count(self) -> None:
        # Both precomposed ড় (U+09DC) and decomposed ড+় (U+09A1 U+09BC) must canonicalize identically
        precomposed = "ব\u09dc গল্প।"
        decomposed = "ব\u09a1\u09bc গল্প।"
        self.assertEqual(normalize_bangla_unicode(precomposed), normalize_bangla_unicode(decomposed))

        # Split vowel sign ে + া (U+09C7 U+09BE) must compose into ো (U+09CB) under NFC
        split_vowel = "ক\u09c7\u09beথায়"
        self.assertIn("\u09cb", normalize_bangla_unicode(split_vowel))
        self.assertEqual(count_words(normalize_bangla_unicode(decomposed)), 2)

    def test_normalize_category_preserves_bangla_and_titles_ascii(self) -> None:
        self.assertEqual(normalize_category("  রোমান্টিক   গল্প  "), "রোমান্টিক গল্প")
        self.assertEqual(normalize_category("romantic"), "রোমান্টিক গল্প")
        self.assertEqual(normalize_category("bhoutik"), "ভৌতিক ও অতিপ্রাকৃত")
        self.assertEqual(normalize_category("noir_thriller"), "Noir Thriller")

    def test_banglish_detection_prompt_and_dataset_support(self) -> None:
        sample_banglish = (
            "Brishtir sondhay ami ar Tisha Dhanmondi lake er pashe ekti purono cafe te boshe chilam. "
            "Onek bochor por amader dekha holo kintu chokh er kotha ekhono ager motoi chilo. "
            "Tokhon she aste kore bollo, tumi ki ekhono purono gaan shono? Ami heshe bollam, "
            "tumi chole jawar por theke kono kichu ar ager moto nei, kintu tomar kotha mone pore."
        )
        self.assertTrue(looks_like_banglish(sample_banglish))
        self.assertFalse(looks_like_banglish("Purely English technical report about server latency and caches."))

        req = StoryRequest(
            category="romantic",
            premise="bristi veja sondhay dhakar cafe te dekha",
            output_script="banglish",
        )
        prompt = build_user_prompt(req)
        self.assertIn("রোমান্টিক গল্প", prompt)
        self.assertIn("Banglish", prompt)

        with tempfile.TemporaryDirectory() as tmp:
            res = add_raw_bangla_story(
                category="romantic",
                title="Brishtir Sondha",
                story=sample_banglish,
                raw_dir=Path(tmp),
            )
            self.assertEqual(res["category"], "রোমান্টিক গল্প")
            self.assertTrue(Path(res["path"]).exists())

    def test_normalize_tags_handles_commas_and_dedup(self) -> None:
        tags = normalize_tags("বৃষ্টি, ঢাকা, বৃষ্টি; পুরোনো প্রেম")
        self.assertEqual(tags, ["বৃষ্টি", "ঢাকা", "পুরোনো প্রেম"])

    def test_prompt_and_chat_record_structure(self) -> None:
        rec = {
            "category": "রোমান্টিক গল্প",
            "title": "বৃষ্টির সন্ধ্যা",
            "tone": "রোমান্টিক ও আবেগঘন",
            "tags": ["বৃষ্টি", "ঢাকা"],
            "premise": "পুরোনো ক্যাফেতে দেখা।",
            "story": SAMPLE_BANGLA_BODY,
        }
        formatted = format_chat_record(rec)
        self.assertEqual(len(formatted["messages"]), 3)
        self.assertEqual(formatted["messages"][0]["role"], "system")
        self.assertIn("ক্যাটাগরি: রোমান্টিক গল্প", formatted["messages"][1]["content"])
        self.assertTrue(formatted["messages"][2]["content"].startswith("# বৃষ্টির সন্ধ্যা"))
        self.assertIn("<|end_of_story|>", formatted["text"])

    def test_gemma_system_role_fallback(self) -> None:
        class DummyGemmaTokenizer:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                if any(m["role"] == "system" for m in messages):
                    raise ValueError("System role not supported")
                return " | ".join(f"{m['role']}:{m['content']}" for m in messages)

        messages = [
            {"role": "system", "content": "সিস্টেম"},
            {"role": "user", "content": "ব্যবহারকারী"},
        ]
        merged = merge_system_into_user(messages)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["role"], "user")
        rendered = apply_chat_template_safe(DummyGemmaTokenizer(), messages)
        self.assertIn("সিস্টেম", rendered)
        self.assertIn("ব্যবহারকারী", rendered)

    def test_continuation_and_cleanup(self) -> None:
        req = StoryRequest(
            category="থ্রিলার ও রহস্য",
            tone="রহস্যময়",
            characters="ইমরান ও নাদিয়া",
            setting="পুরান ঢাকা",
        )
        prompt = build_user_prompt(req)
        self.assertIn("প্রধান চরিত্রসমূহ: ইমরান ও নাদিয়া", prompt)
        self.assertIn("স্থান ও পটভূমি: পুরান ঢাকা", prompt)

        msgs = build_continuation_messages(req, SAMPLE_BANGLA_BODY, direction="একটি নতুন সূত্র পাওয়া যায়।")
        self.assertEqual(len(msgs), 4)
        self.assertIn("একটি নতুন সূত্র", msgs[-1]["content"])

        chap_msgs = build_continuation_messages(req, SAMPLE_BANGLA_BODY, chapter_number=2)
        self.assertIn("## অধ্যায় ২", chap_msgs[-1]["content"])
        self.assertEqual(to_bangla_digits(24), "২৪")

        self.assertEqual(clean_generated_text("গল্প\n\n\n\nশেষ<|end_of_story|>\ufffd"), "গল্প\n\nশেষ")
        self.assertEqual(strip_markdown_for_speech("# শিরোনাম\n\n**বোল্ড** লেখা।"), "শিরোনাম।\nবোল্ড লেখা।")


class TestBanglaDatasetPipeline(unittest.TestCase):
    def test_bijoy_ansi_and_english_filtering(self) -> None:
        bijoy_text = "Avgvi †mvbvi evsjv, Avwg †Zvgvq fv‡jvevwm| wPiw`b †Zvgvi AvKvk †Zvgvi evZvm Avgvi cÖv‡Y evRvq euvwk|"
        self.assertTrue(looks_like_bijoy_ansi(bijoy_text))
        self.assertGreater(bangla_script_ratio(SAMPLE_BANGLA_BODY), 0.95)

        raw = [
            {"category": "রোমান্টিক গল্প", "story": SAMPLE_BANGLA_BODY},
            {"category": "রোমান্টিক গল্প", "story": SAMPLE_BANGLA_BODY},  # duplicate
            {"category": "রোমান্টিক গল্প", "story": bijoy_text * 5},  # Bijoy ANSI
            {"category": "রোমান্টিক গল্প", "story": "This is purely an English story " * 20},  # English
            {"category": "রোমান্টিক গল্প", "story": "খুব ছোট গল্প।"},  # too short
            {"category": "", "story": SAMPLE_BANGLA_BODY + " অতিরিক্ত বাক্য।"},  # missing category
        ]
        cleaned, report = validate_and_clean_records(raw, min_words=50)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(report["dropped_reasons"]["duplicate"], 1)
        self.assertEqual(report["dropped_reasons"]["bijoy_ansi_not_unicode"], 1)
        self.assertEqual(report["dropped_reasons"]["low_bangla_script_ratio"], 1)
        self.assertEqual(report["dropped_reasons"]["too_short"], 1)
        self.assertEqual(report["dropped_reasons"]["missing_category"], 1)

    def test_txt_folder_and_csv_ingestion(self) -> None:
        txt_records = load_raw_records(PROJECT_ROOT / "data" / "sample" / "txt_folders_example")
        self.assertEqual(len(txt_records), 1)
        self.assertEqual(txt_records[0]["category"], "রোমান্টিক গল্প")
        self.assertEqual(txt_records[0]["title"], "বৃষ্টির সন্ধ্যা")

        csv_records = load_raw_records(PROJECT_ROOT / "data" / "sample" / "template.csv")
        self.assertEqual(len(csv_records), 2)

    def test_stratified_split_zero_leakage(self) -> None:
        records = [
            {"category": "রোমান্টিক গল্প", "story": f"{SAMPLE_BANGLA_BODY} {i}"} for i in range(6)
        ] + [
            {"category": "থ্রিলার ও রহস্য", "story": f"{SAMPLE_BANGLA_BODY} খ {i}"} for i in range(4)
        ]
        train, val = stratified_split(records, val_ratio=0.25, seed=42)
        self.assertEqual(len(train) + len(val), 10)
        train_stories = {r["story"] for r in train}
        val_stories = {r["story"] for r in val}
        self.assertTrue(train_stories.isdisjoint(val_stories))
        val_cats = {r["category"] for r in val}
        self.assertEqual(val_cats, {"রোমান্টিক গল্প", "থ্রিলার ও রহস্য"})

    def test_end_to_end_prepare_script_on_sample_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "processed"
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "prepare_dataset.py"),
                "--input",
                str(PROJECT_ROOT / "data" / "sample" / "stories_sample.jsonl"),
                "--output",
                str(out_dir),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
            self.assertEqual(res.returncode, 0, msg=f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}")
            self.assertTrue((out_dir / "train.jsonl").exists())
            self.assertTrue((out_dir / "val.jsonl").exists())
            self.assertTrue((out_dir / "dataset_stats.json").exists())

            stats = json.loads((out_dir / "dataset_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["total_cleaned"], 12)
            self.assertGreater(stats["train_count"], 0)
            self.assertGreater(stats["val_count"], 0)
            self.assertGreater(stats["avg_bangla_script_ratio"], 0.90)

    def test_save_story_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            req = StoryRequest(
                category="রোমান্টিক গল্প",
                title="টেস্ট গল্প",
                tags=["বৃষ্টি"],
                characters="নিহা ও রাফি",
                setting="ধানমন্ডি",
            )
            saved = save_story_markdown(req, SAMPLE_BANGLA_BODY, save_dir=Path(tmp))
            self.assertTrue(saved.exists())
            parsed = read_saved_story(saved.name, save_dir=Path(tmp))
            self.assertEqual(parsed["category"], "রোমান্টিক গল্প")
            self.assertEqual(parsed["characters"], "নিহা ও রাফি")
            self.assertEqual(parsed["setting"], "ধানমন্ডি")
            self.assertIn("আষাঢ়ের সন্ধ্যা", parsed["body"])

    def test_add_raw_bangla_story_validation_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = add_raw_bangla_story(
                category="রোমান্টিক গল্প",
                title="নতুন গল্প",
                tone="রোমান্টিক",
                tags="বৃষ্টি, ঢাকা",
                story=SAMPLE_BANGLA_BODY,
                raw_dir=Path(tmp),
            )
            self.assertTrue(Path(res["path"]).exists())
            self.assertGreaterEqual(res["word_count"], 50)

            with self.assertRaises(ValueError):
                add_raw_bangla_story(
                    category="রোমান্টিক গল্প",
                    story="Avgvi †mvbvi evsjv, Avwg †Zvgvq fv‡jvevwm| wPiw`b †Zvgvi AvKvk|" * 5,
                    raw_dir=Path(tmp),
                )

            with self.assertRaises(ValueError):
                add_raw_bangla_story(
                    category="রোমান্টিক গল্প",
                    story="খুব ছোট গল্প।",
                    raw_dir=Path(tmp),
                )

    def test_bulk_text_split_and_youtube_helpers(self) -> None:
        self.assertTrue(is_valid_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ"))
        self.assertTrue(is_valid_youtube_url("https://youtu.be/dQw4w9WgXcQ"))
        self.assertFalse(is_valid_youtube_url("https://example.com/video"))
        self.assertFalse(is_valid_youtube_url("file:///etc/passwd"))

        sample_vtt = (
            "WEBVTT\nKind: captions\nLanguage: bn\n\n"
            "00:00:01.000 --> 00:00:03.000\n<c>বৃষ্টিভেজা</c> সন্ধ্যায়\n\n"
            "00:00:03.000 --> 00:00:05.000\nবৃষ্টিভেজা সন্ধ্যায় হঠাৎ দেখা হলো।\n"
        )
        parsed = parse_vtt_to_text(sample_vtt)
        self.assertEqual(parsed, "বৃষ্টিভেজা সন্ধ্যায় হঠাৎ দেখা হলো।")

        long_story = "\n\n".join([SAMPLE_BANGLA_BODY] * 6)
        chunks = split_bangla_story_chunks(long_story, target_words=180, min_chunk_words=40)
        self.assertGreaterEqual(len(chunks), 2)

        with tempfile.TemporaryDirectory() as tmp:
            bulk = f"{SAMPLE_BANGLA_BODY}\n===\n{SAMPLE_BANGLA_BODY} অতিরিক্ত সমাপ্তি।"
            res = add_bulk_bangla_stories(
                category="রোমান্টিক গল্প",
                raw_text=bulk,
                title="বাল্ক গল্প",
                split_long=False,
                raw_dir=Path(tmp),
            )
            self.assertEqual(res["saved_count"], 2)
            self.assertEqual(res["skipped_count"], 0)


class TestProjectIntegrity(unittest.TestCase):
    def test_all_python_files_compile(self) -> None:
        py_files = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "scripts" / "prepare_dataset.py",
            PROJECT_ROOT / "scripts" / "train_local.py",
            *sorted((PROJECT_ROOT / "src" / "story_ai").glob("*.py")),
        ]
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_colab_notebook_valid_json_and_python_cells(self) -> None:
        nb_path = PROJECT_ROOT / "notebooks" / "train_colab_qlora.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 10)
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                # Strip Colab shell/magic lines (! or %) before AST syntax check
                clean_lines = [
                    "" if line.lstrip().startswith(("!", "%")) else line
                    for line in src.splitlines()
                ]
                ast.parse("\n".join(clean_lines))

    def test_web_studio_assets_and_api_routes(self) -> None:
        web_dir = PROJECT_ROOT / "src" / "story_ai" / "web"
        self.assertTrue((web_dir / "index.html").exists())
        self.assertTrue((web_dir / "styles.css").exists())
        self.assertTrue((web_dir / "app.js").exists())

        try:
            from fastapi.testclient import TestClient
            from story_ai.server import create_app
        except ImportError:
            self.skipTest("fastapi/httpx not installed in base Python")

        client = TestClient(create_app())

        res_index = client.get("/")
        self.assertEqual(res_index.status_code, 200)
        self.assertIn("কথামহল", res_index.text)

        self.assertEqual(client.get("/static/styles.css").status_code, 200)
        self.assertEqual(client.get("/static/app.js").status_code, 200)

        boot = client.get("/api/bootstrap")
        self.assertEqual(boot.status_code, 200)
        data = boot.json()
        self.assertIn("categories", data)
        self.assertIn("lengths", data)
        self.assertIn("starters", data)
        self.assertFalse(data["model"]["loaded"])

        # Reject path traversal on saved story lookup
        bad = client.get("/api/stories/..%2FREADME.md")
        self.assertIn(bad.status_code, (400, 404))

        # TTS rejects empty text cleanly
        bad_tts = client.post("/api/tts", json={"text": "   "})
        self.assertEqual(bad_tts.status_code, 400)

        # Bootstrap exposes tts_voices and train_status
        self.assertGreaterEqual(len(data.get("tts_voices", [])), 2)
        self.assertIn("train_status", data)
        self.assertEqual(data["train_status"]["status"], "idle")

        # Train status & dataset download endpoints
        ts = client.get("/api/train/status")
        self.assertEqual(ts.status_code, 200)
        ts_json = ts.json()["train_status"]
        self.assertEqual(ts_json["status"], "idle")
        self.assertIn("phase", ts_json)
        self.assertIn("eta_seconds", ts_json)
        self.assertEqual(sanitize_adapter_name("my custom/lora!!"), "my-custom-lora")
        self.assertIsNotNone(STAGE_RE.search("[TRAIN_STAGE] phase=model pct=10 msg=লোড হচ্ছে"))
        self.assertIsNotNone(WEIGHT_LOAD_RE.search("Loading weights:  45%|████| 130/290"))
        self.assertIsNotNone(BEGIN_RE.search("[TRAIN_BEGIN] total_steps=5 total_substeps=40 epochs=3.0"))
        self.assertIsNotNone(
            SUBSTEP_RE.search("[TRAIN_SUBSTEP] substep=8 total_substeps=40 step=1 total_steps=5 epoch=0.60")
        )
        self.assertIsNotNone(PROGRESS_RE.search("[TRAIN_PROGRESS] step=1 total=5 epoch=0.60 loss=1.1234"))

        # Multi-train queue add / delete / clear API
        q_add = client.post(
            "/api/train/queue/add",
            json={"adapter_name": "turbo-test-1", "speed_mode": "turbo", "epochs": 2},
        )
        self.assertEqual(q_add.status_code, 200)
        q_items = q_add.json()["train_status"]["queue"]
        self.assertEqual(len(q_items), 1)
        self.assertEqual(q_items[0]["adapter_name"], "turbo-test-1")
        q_del = client.delete(f"/api/train/queue/{q_items[0]['id']}")
        self.assertEqual(q_del.status_code, 200)
        self.assertEqual(len(q_del.json()["train_status"]["queue"]), 0)

        bad_split = client.get("/api/dataset/download/secret")
        self.assertEqual(bad_split.status_code, 400)
        dl = client.get("/api/dataset/download/train")
        self.assertEqual(dl.status_code, 200)

        # Ingest status & YouTube URL validation
        ing = client.get("/api/ingest/status")
        self.assertEqual(ing.status_code, 200)
        self.assertEqual(ing.json()["ingest_status"]["status"], "idle")

        bad_yt = client.post("/api/ingest/youtube", json={"url": "https://not-youtube.example/123"})
        self.assertEqual(bad_yt.status_code, 400)

    def test_sse_delta_streaming_line_by_line(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from story_ai.generator import BanglaStoryEngine
            from story_ai.server import create_app
        except ImportError:
            self.skipTest("fastapi/httpx not installed in base Python")

        class FakeStreamingEngine(BanglaStoryEngine):
            def __init__(self) -> None:
                super().__init__()
                self.backend = "fake"
                self.model_label = "FakeBangla"

            def generate_deltas(
                self,
                req,
                gen_cfg,
                existing_story="",
                continuation_direction="",
                stop_event=None,
                chapter_number=0,
            ):
                for chunk in ["# বৃষ্টির সন্ধ্যা\n\n", "প্রথম লাইন লেখা হলো।\n\n", "দ্বিতীয় লাইন এল।"]:
                    yield chunk

        client = TestClient(create_app(engine=FakeStreamingEngine()))
        with client.stream("POST", "/api/generate/stream", json={"category": "রোমান্টিক গল্প"}) as resp:
            self.assertEqual(resp.status_code, 200)
            body = "".join(resp.iter_text())

        self.assertIn("event: start", body)
        self.assertIn("event: delta", body)
        self.assertIn("প্রথম লাইন লেখা হলো।", body)
        self.assertIn("event: done", body)

    def test_strict_bangla_dfa_blocks_non_bangla_scripts(self) -> None:
        from story_ai.bangla_constraint import (
            build_bangla_dfa_table,
            is_valid_strict_bangla_bytes,
            strip_non_bangla_script,
        )

        # Pure Bangla prose with conjuncts, Bengali digits, Dari, quotes, and Markdown must pass
        valid_bangla = "# বৃষ্টির সন্ধ্যা\n\n“রাফি ও নিহা ২০২৬ সালে পুরোনো ক্যাফেতে বসে চা খাচ্ছিল।” — শেষ॥"
        self.assertEqual(is_valid_strict_bangla_bytes(valid_bangla.encode("utf-8")), 0)

        # Non-Bangla scripts and Latin letters must be rejected at byte level
        for bad in ["Hello", "你好世界", "नमस्ते", "مرحبا", "Привет", "বাংলা English মিশ্রণ", "story 123"]:
            self.assertEqual(is_valid_strict_bangla_bytes(bad.encode("utf-8")), -1, msg=f"Should reject: {bad}")

        # Verify DFA table compilation on a SentencePiece-style dummy tokenizer
        class DummySP:
            eos_token_id = 0
            all_special_ids = [0]

            def __len__(self) -> int:
                return 7

            def get_vocab(self) -> dict[str, int]:
                return {
                    "<eos>": 0,
                    "▁বাংলা": 1,
                    "▁গল্প।": 2,
                    "▁Hello": 3,
                    "你好": 4,
                    "नमस्ते": 5,
                    "\n": 6,
                }

        table = build_bangla_dfa_table(DummySP())
        self.assertTrue(table.allowed[0][0])   # EOS
        self.assertTrue(table.allowed[0][1])   # বাংলা
        self.assertTrue(table.allowed[0][2])   # গল্প।
        self.assertFalse(table.allowed[0][3])  # English blocked
        self.assertFalse(table.allowed[0][4])  # Chinese blocked
        self.assertFalse(table.allowed[0][5])  # Hindi blocked
        self.assertTrue(table.allowed[0][6])   # newline

        # External backend fallback filter
        self.assertEqual(
            strip_non_bangla_script("বৃষ্টির Hello সন্ধ্যা 你好 নামাস্তে नमस्ते।"),
            "বৃষ্টির  সন্ধ্যা  নামাস্তে ।",
        )


if __name__ == "__main__":
    unittest.main()
