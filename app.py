#!/usr/bin/env python3
"""StoryForge AI (Bangla Edition) — Local Gradio Web UI.

Run:
    python app.py
    python app.py --port 7860
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import socket
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from story_ai.config import (
    GenerationConfig,
    LENGTH_BUCKETS,
    LENGTH_TOKEN_TARGETS,
    SAVED_STORIES_DIR,
)
from story_ai.formatting import StoryRequest, count_words, normalize_tags
from story_ai.generator import (
    BanglaStoryEngine,
    discover_gguf_models,
    discover_lora_adapters,
    load_available_categories,
    load_available_tones,
    load_dataset_stats,
    save_story_markdown,
)


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Hind+Siliguri:wght@400;500;600;700&display=swap');

.gradio-container {
    font-family: 'Hind Siliguri', 'Noto Sans Bengali', 'Kalpurush', 'Segoe UI', sans-serif !important;
    max-width: 1280px !important;
}

.story-canvas textarea {
    font-family: 'Hind Siliguri', 'Noto Sans Bengali', 'Kalpurush', serif !important;
    font-size: 17px !important;
    line-height: 1.9 !important;
}

.hero-banner {
    padding: 18px 22px;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.25);
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.92), rgba(51, 65, 85, 0.72));
    color: #f8fafc;
    margin-bottom: 10px;
}

.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: #f8fafc;
}

.hero-banner p {
    margin: 0;
    opacity: 0.88;
    font-size: 0.96rem;
}
"""


def _format_dataset_summary() -> tuple[str, list[list[str]]]:
    stats = load_dataset_stats()
    if not stats:
        return (
            "এখনো কোনো প্রসেসড ডেটাসেট পাওয়া যায়নি। আগে নিচের কমান্ডটি চালান:\n\n"
            "`python scripts/prepare_dataset.py`",
            [],
        )

    wc = stats.get("word_count_stats", {})
    summary = (
        f"### বাংলা ডেটাসেট সারাংশ\n"
        f"- **উৎস (Source):** `{stats.get('source_path', 'N/A')}`\n"
        f"- **মোট পরিষ্কার গল্প (Cleaned):** `{stats.get('total_cleaned', 0)}` "
        f"(Train: `{stats.get('train_count', 0)}` | Validation: `{stats.get('val_count', 0)}`)\n"
        f"- **বাদ পড়েছে (Dropped):** `{stats.get('total_dropped', 0)}` "
        f"{stats.get('dropped_reasons', {})}\n"
        f"- **গড় বাংলা লিপি অনুপাত:** `{stats.get('avg_bangla_script_ratio', 0) * 100:.1f}%`\n"
        f"- **শব্দ সংখ্যা (Min / Median / Mean / Max):** "
        f"`{wc.get('min', 0)}` / `{wc.get('median', 0)}` / `{wc.get('mean', 0)}` / `{wc.get('max', 0)}`"
    )
    rows = [[cat, str(cnt)] for cat, cnt in stats.get("categories", {}).items()]
    return summary, rows


def _list_saved_stories() -> list[str]:
    if not SAVED_STORIES_DIR.exists():
        return []
    return [p.name for p in sorted(SAVED_STORIES_DIR.glob("*.md"), reverse=True)]


def build_ui(engine: BanglaStoryEngine):
    import gradio as gr

    categories = load_available_categories()
    tones = load_available_tones()
    length_choices = list(LENGTH_BUCKETS.keys())
    adapters = discover_lora_adapters()
    gguf_files = discover_gguf_models()

    theme = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs = {"title": "StoryForge AI — বাংলা গল্প জেনারেটর"}
    if "theme" in blocks_sig:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_sig:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="hero-banner">
                <h1>StoryForge AI — বাংলা গল্প জেনারেটর</h1>
                <p>আপনার নিজের বাংলা ডেটাসেটে ট্রেইন করা এআই মডেল দিয়ে ক্যাটাগরি, মেজাজ ও দৈর্ঘ্য অনুযায়ী বাংলা প্রাপ্তবয়স্ক কল্পকাহিনি তৈরি করুন।</p>
            </div>
            """
        )

        with gr.Tabs():
            # ---------------- TAB 1: STORY STUDIO ----------------
            with gr.Tab("গল্প লিখুন (Story Studio)"):
                with gr.Row():
                    # Left Control Panel
                    with gr.Column(scale=5):
                        with gr.Accordion("১. মডেল সেটিংস (Model Loader)", open=True):
                            backend_radio = gr.Radio(
                                choices=[
                                    ("Transformers + LoRA (Local / Colab Adapter)", "transformers"),
                                    ("GGUF (llama.cpp — GTX 1650 ফাস্ট লোকাল)", "gguf"),
                                    ("Ollama (Local Server)", "ollama"),
                                ],
                                value="transformers",
                                label="ব্যাকএন্ড নির্বাচন করুন (Backend)",
                            )

                            # Transformers group
                            with gr.Group(visible=True) as tf_group:
                                base_model_tb = gr.Textbox(
                                    label="Base Model ID (HuggingFace)",
                                    value="Qwen/Qwen2.5-0.5B-Instruct",
                                    placeholder="Qwen/Qwen2.5-0.5B-Instruct বা adapter-এর সাথে ফাঁকা রাখুন",
                                )
                                adapter_dd = gr.Dropdown(
                                    choices=["(কোনো LoRA নয় — শুধু Base Model)", *adapters],
                                    value=adapters[0] if adapters else "(কোনো LoRA নয় — শুধু Base Model)",
                                    allow_custom_value=True,
                                    label="LoRA Adapter ফোল্ডার (outputs/ থেকে)",
                                )
                                prompt_fmt_radio = gr.Radio(
                                    choices=["chat", "completion"],
                                    value="chat",
                                    label="Prompt Format",
                                )

                            # GGUF group
                            with gr.Group(visible=False) as gguf_group:
                                gguf_dd = gr.Dropdown(
                                    choices=gguf_files,
                                    value=gguf_files[0] if gguf_files else None,
                                    allow_custom_value=True,
                                    label="GGUF ফাইল পাথ (models/*.gguf)",
                                    info="Colab থেকে এক্সপোর্ট করা .gguf ফাইল models/ ফোল্ডারে রাখুন",
                                )
                                gpu_layers_slider = gr.Slider(
                                    minimum=-1,
                                    maximum=60,
                                    step=1,
                                    value=-1,
                                    label="GPU Layers (-1 = সব লেয়ার GTX 1650 GPU-তে)",
                                )

                            # Ollama group
                            with gr.Group(visible=False) as ollama_group:
                                ollama_model_tb = gr.Textbox(
                                    label="Ollama মডেল নাম",
                                    value="bangla-story",
                                    placeholder="যেমন: bangla-story বা qwen2.5:3b",
                                )
                                ollama_url_tb = gr.Textbox(
                                    label="Ollama Server URL",
                                    value="http://localhost:11434",
                                )

                            with gr.Row():
                                load_btn = gr.Button("মডেল লোড করুন (Load Model)", variant="primary")
                                refresh_models_btn = gr.Button("রিফ্রেশ", size="sm")

                            model_status_md = gr.Markdown(f"**অবস্থা:** {engine.model_label}")

                        with gr.Group():
                            gr.Markdown("### ২. গল্পের নির্দেশনা (Story Specification)")
                            category_dd = gr.Dropdown(
                                choices=categories,
                                value=categories[0],
                                allow_custom_value=True,
                                label="ক্যাটাগরি (Category)",
                                info="তালিকা থেকে বেছে নিন অথবা নিজের যেকোনো বাংলা ক্যাটাগরি লিখুন",
                            )
                            tone_dd = gr.Dropdown(
                                choices=tones,
                                value=tones[0],
                                allow_custom_value=True,
                                label="মেজাজ / টোন (Tone)",
                            )
                            length_radio = gr.Radio(
                                choices=length_choices,
                                value=length_choices[0],
                                label="গল্পের দৈর্ঘ্য (Length)",
                            )
                            tags_tb = gr.Textbox(
                                label="থিম / ট্যাগ (ঐচ্ছিক — কমা দিয়ে আলাদা করুন)",
                                placeholder="যেমন: বৃষ্টি, পুরোনো প্রেম, ঢাকা, একাকী রাত",
                            )
                            premise_tb = gr.Textbox(
                                label="মূল ভাবনা / চরিত্র / পটভূমি (ঐচ্ছিক)",
                                lines=3,
                                placeholder="ফাঁকা রাখলে এআই নিজেই ক্যাটাগরি অনুযায়ী গল্পের প্লট তৈরি করবে...",
                            )
                            title_tb = gr.Textbox(
                                label="প্রস্তাবিত শিরোনাম (ঐচ্ছিক)",
                                placeholder="যেমন: শেষ ট্রেনের সহযাত্রী",
                            )

                        with gr.Accordion("৩. অ্যাডভান্সড জেনারেশন সেটিংস", open=False):
                            max_tokens_slider = gr.Slider(
                                minimum=128,
                                maximum=3000,
                                step=32,
                                value=LENGTH_TOKEN_TARGETS[length_choices[0]],
                                label="Max New Tokens (সর্বোচ্চ টোকেন)",
                            )
                            temp_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.5,
                                step=0.05,
                                value=0.82,
                                label="Temperature (সৃজনশীলতা — ০.৭ থেকে ০.৯৫ সেরা)",
                            )
                            top_p_slider = gr.Slider(
                                minimum=0.5,
                                maximum=1.0,
                                step=0.02,
                                value=0.92,
                                label="Top-P (Nucleus Sampling)",
                            )
                            rep_penalty_slider = gr.Slider(
                                minimum=1.0,
                                maximum=1.35,
                                step=0.02,
                                value=1.12,
                                label="Repetition Penalty (পুনরাবৃত্তি রোধ)",
                            )
                            seed_num = gr.Number(
                                value=-1,
                                precision=0,
                                label="Random Seed (-1 = প্রতিবার নতুন গল্প)",
                            )

                    # Right Story Canvas
                    with gr.Column(scale=7):
                        with gr.Row():
                            generate_btn = gr.Button("✨ নতুন গল্প তৈরি করুন (Generate)", variant="primary", scale=2)
                            clear_btn = gr.Button("মুছে ফেলুন (Clear)", scale=1)

                        story_output_tb = gr.Textbox(
                            label="তৈরি হওয়া বাংলা গল্প (Generated Bangla Story)",
                            lines=22,
                            elem_classes=["story-canvas"],
                            placeholder="এখানে আপনার বাংলা গল্প সরাসরি স্ট্রিম হয়ে লেখা হবে...",
                        )

                        word_count_md = gr.Markdown("**শব্দ সংখ্যা:** ০")

                        with gr.Row():
                            cont_direction_tb = gr.Textbox(
                                label="গল্প এগিয়ে নেওয়ার নির্দেশনা (ঐচ্ছিক)",
                                placeholder="যেমন: হঠাৎ পুরোনো চিঠির আসল রহস্য ফাঁস হয়ে যায়...",
                                scale=3,
                            )
                            continue_btn = gr.Button("➕ গল্প চালিয়ে যান (Continue)", variant="secondary", scale=1)

                        with gr.Row():
                            save_btn = gr.Button("💾 গল্প সংরক্ষণ করুন (Save .md)")
                            save_status_md = gr.Markdown("")

            # ---------------- TAB 2: DATASET INSPECTOR ----------------
            with gr.Tab("ডেটাসেট ও ক্যাটাগরি (Dataset Inspector)"):
                ds_summary_init, ds_rows_init = _format_dataset_summary()
                refresh_ds_btn = gr.Button("ডেটাসেট তথ্য রিফ্রেশ করুন", variant="secondary")
                ds_summary_md = gr.Markdown(ds_summary_init)
                ds_table = gr.Dataframe(
                    headers=["ক্যাটাগরি (Category)", "গল্পের সংখ্যা (Count)"],
                    value=ds_rows_init,
                    interactive=False,
                )

            # ---------------- TAB 3: SAVED STORIES ----------------
            with gr.Tab("সংরক্ষিত গল্প (Saved Stories)"):
                with gr.Row():
                    saved_dd = gr.Dropdown(
                        choices=_list_saved_stories(),
                        label="সংরক্ষিত ফাইল নির্বাচন করুন (saved_stories/)",
                        scale=3,
                    )
                    refresh_saved_btn = gr.Button("তালিকা রিফ্রেশ করুন", scale=1)
                saved_viewer_md = gr.Markdown("একটি সংরক্ষিত গল্প নির্বাচন করলে এখানে দেখাবে।")

        # ---------------- EVENT HANDLERS ----------------
        def _toggle_backend(choice: str):
            return (
                gr.update(visible=(choice == "transformers")),
                gr.update(visible=(choice == "gguf")),
                gr.update(visible=(choice == "ollama")),
            )

        backend_radio.change(
            _toggle_backend,
            inputs=[backend_radio],
            outputs=[tf_group, gguf_group, ollama_group],
        )

        def _sync_tokens_for_length(length_label: str):
            return LENGTH_TOKEN_TARGETS.get(length_label, 1000)

        length_radio.change(_sync_tokens_for_length, inputs=[length_radio], outputs=[max_tokens_slider])

        def _refresh_local_models():
            new_adapters = discover_lora_adapters()
            new_ggufs = discover_gguf_models()
            return (
                gr.update(choices=["(কোনো LoRA নয় — শুধু Base Model)", *new_adapters]),
                gr.update(choices=new_ggufs),
            )

        refresh_models_btn.click(_refresh_local_models, outputs=[adapter_dd, gguf_dd])

        def _load_model(
            backend: str,
            base_model: str,
            adapter: str,
            prompt_fmt: str,
            gguf_file: str | None,
            gpu_layers: int,
            ollama_model: str,
            ollama_url: str,
        ) -> str:
            try:
                if backend == "transformers":
                    clean_adapter = "" if not adapter or adapter.startswith("(কোনো") else adapter
                    return f"**অবস্থা:** {engine.load_transformers(base_model, clean_adapter, prompt_fmt)}"
                if backend == "gguf":
                    if not gguf_file:
                        return "**অবস্থা:** ⚠️ আগে একটি .gguf ফাইল নির্বাচন করুন।"
                    return f"**অবস্থা:** {engine.load_gguf(gguf_file, n_gpu_layers=int(gpu_layers))}"
                if backend == "ollama":
                    return f"**অবস্থা:** {engine.connect_ollama(ollama_model, ollama_url)}"
                return "**অবস্থা:** ⚠️ অজানা ব্যাকএন্ড।"
            except Exception as exc:
                return f"**অবস্থা:** ❌ ত্রুটি: {exc}"

        load_btn.click(
            _load_model,
            inputs=[
                backend_radio,
                base_model_tb,
                adapter_dd,
                prompt_fmt_radio,
                gguf_dd,
                gpu_layers_slider,
                ollama_model_tb,
                ollama_url_tb,
            ],
            outputs=[model_status_md],
        )

        def _run_generation(
            category: str,
            tone: str,
            length: str,
            tags: str,
            premise: str,
            title: str,
            max_tokens: int,
            temp: float,
            top_p: float,
            rep_penalty: float,
            seed: int,
            existing_story: str = "",
            direction: str = "",
        ):
            req = StoryRequest(
                category=category or "রোমান্টিক গল্প",
                tone=tone or "",
                length=length or "মাঝারি (Medium)",
                tags=normalize_tags(tags),
                premise=premise or "",
                title=title or "",
            )
            gen_cfg = GenerationConfig(
                max_new_tokens=int(max_tokens),
                temperature=float(temp),
                top_p=float(top_p),
                repetition_penalty=float(rep_penalty),
                seed=int(seed) if seed is not None else -1,
            )
            try:
                last_text = existing_story
                for partial in engine.generate_stream(
                    req=req,
                    gen_cfg=gen_cfg,
                    existing_story=existing_story,
                    continuation_direction=direction,
                ):
                    last_text = partial
                    yield partial, f"**শব্দ সংখ্যা:** {count_words(partial)}"
                if not last_text:
                    yield "", "**শব্দ সংখ্যা:** ০"
            except Exception as exc:
                yield existing_story, f"❌ **ত্রুটি:** {exc}"

        def _generate_new(
            category: str,
            tone: str,
            length: str,
            tags: str,
            premise: str,
            title: str,
            max_tokens: int,
            temp: float,
            top_p: float,
            rep_penalty: float,
            seed: int,
        ):
            yield from _run_generation(
                category,
                tone,
                length,
                tags,
                premise,
                title,
                max_tokens,
                temp,
                top_p,
                rep_penalty,
                seed,
                "",
                "",
            )

        generate_btn.click(
            _generate_new,
            inputs=[
                category_dd,
                tone_dd,
                length_radio,
                tags_tb,
                premise_tb,
                title_tb,
                max_tokens_slider,
                temp_slider,
                top_p_slider,
                rep_penalty_slider,
                seed_num,
            ],
            outputs=[story_output_tb, word_count_md],
        )

        continue_btn.click(
            _run_generation,
            inputs=[
                category_dd,
                tone_dd,
                length_radio,
                tags_tb,
                premise_tb,
                title_tb,
                max_tokens_slider,
                temp_slider,
                top_p_slider,
                rep_penalty_slider,
                seed_num,
                story_output_tb,
                cont_direction_tb,
            ],
            outputs=[story_output_tb, word_count_md],
        )

        clear_btn.click(lambda: ("", "**শব্দ সংখ্যা:** ০", ""), outputs=[story_output_tb, word_count_md, save_status_md])

        def _save_story(category: str, tone: str, length: str, tags: str, premise: str, title: str, story: str):
            if not story or not story.strip():
                return "⚠️ সংরক্ষণ করার মতো কোনো গল্প এখনো তৈরি হয়নি।", gr.update()
            req = StoryRequest(
                category=category or "রোমান্টিক গল্প",
                tone=tone or "",
                length=length or "",
                tags=normalize_tags(tags),
                premise=premise or "",
                title=title or "",
            )
            path = save_story_markdown(req, story)
            return f"✅ সংরক্ষিত হয়েছে: `{path.name}`", gr.update(choices=_list_saved_stories(), value=path.name)

        save_btn.click(
            _save_story,
            inputs=[category_dd, tone_dd, length_radio, tags_tb, premise_tb, title_tb, story_output_tb],
            outputs=[save_status_md, saved_dd],
        )

        def _refresh_dataset():
            summary, rows = _format_dataset_summary()
            return summary, rows, gr.update(choices=load_available_categories())

        refresh_ds_btn.click(_refresh_dataset, outputs=[ds_summary_md, ds_table, category_dd])

        def _read_saved_story(filename: str | None) -> str:
            if not filename:
                return "একটি সংরক্ষিত গল্প নির্বাচন করুন।"
            path = SAVED_STORIES_DIR / filename
            if not path.exists():
                return "ফাইলটি পাওয়া যায়নি।"
            return path.read_text(encoding="utf-8")

        saved_dd.change(_read_saved_story, inputs=[saved_dd], outputs=[saved_viewer_md])
        refresh_saved_btn.click(lambda: gr.update(choices=_list_saved_stories()), outputs=[saved_dd])

    return demo, theme


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the StoryForge AI Bangla Gradio web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Port number (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args()


def _pick_available_port(host: str, preferred: int) -> int:
    """Return `preferred` if bindable, else try common fallback ports or an OS-assigned port."""
    candidates = [preferred, 7861, 7862, 8501, 8000, 8080, 0]
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                chosen = sock.getsockname()[1]
                if chosen != preferred:
                    print(f"[INFO] Port {preferred} is unavailable; using open port {chosen} instead.")
                return chosen
            except OSError:
                continue
    return preferred


def main() -> int:
    args = parse_args()
    try:
        import gradio as gr
    except ImportError:
        print(
            "[ERROR] Gradio is not installed yet.\n"
            "Create your virtual environment and install dependencies:\n"
            "  python -m venv .venv\n"
            "  .venv\\Scripts\\pip install -r requirements.txt"
        )
        return 1

    engine = BanglaStoryEngine()
    demo, theme = build_ui(engine)

    chosen_port = _pick_available_port(args.host, args.port)
    launch_sig = inspect.signature(demo.launch).parameters
    launch_kwargs = {
        "server_name": args.host,
        "server_port": chosen_port,
        "share": args.share,
    }
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    if "theme" not in blocks_sig and "theme" in launch_sig:
        launch_kwargs["theme"] = theme
    if "css" not in blocks_sig and "css" in launch_sig:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
