#!/usr/bin/env python3
"""কথামহল (KothaMahal) — StoryForge AI Bangla Story Studio launcher.

Runs the bespoke FastAPI + SSE Bangla Studio Web UI on an open local port.

Usage:
    python app.py
    python app.py --port 7861
"""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _pick_available_port(host: str, preferred: int) -> int:
    """Return `preferred` if bindable, else try fallback ports or an OS-assigned port."""
    candidates = [preferred, 7861, 7862, 8501, 8000, 8080, 0]
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                chosen = sock.getsockname()[1]
                if chosen != preferred:
                    print(f"[INFO] Port {preferred} is unavailable; using open port {chosen} instead.", flush=True)
                return chosen
            except OSError:
                continue
    return preferred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the KothaMahal Bangla Story Studio Web UI.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Preferred port number (default: 7860).")
    parser.add_argument(
        "--autoload",
        type=str,
        default="",
        help="Optional HuggingFace model ID to preload on startup (e.g., Qwen/Qwen2.5-0.5B-Instruct).",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default="",
        help="Optional LoRA adapter folder to pair with --autoload.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import uvicorn
    except ImportError:
        print(
            "[ERROR] FastAPI / Uvicorn is not installed yet.\n"
            "Create your virtual environment and install dependencies:\n"
            "  python -m venv .venv\n"
            "  .venv\\Scripts\\pip install -r requirements.txt"
        )
        return 1

    from story_ai.generator import BanglaStoryEngine
    from story_ai.server import create_app

    engine = BanglaStoryEngine()
    if args.autoload:
        print(f"[INFO] Preloading {args.autoload}...", flush=True)
        try:
            msg = engine.load_transformers(args.autoload, adapter_path=args.adapter)
            print(f"[INFO] {msg}", flush=True)
        except Exception as exc:
            print(f"[WARNING] Autoload failed ({exc}); you can load a model from the UI.", flush=True)

    chosen_port = _pick_available_port(args.host, args.port)
    url = f"http://{args.host}:{chosen_port}"
    print(f"\n  কথামহল (KothaMahal) — Bangla Story Studio", flush=True)
    print(f"  Running on local URL: {url}\n", flush=True)

    app = create_app(engine=engine)
    uvicorn.run(app, host=args.host, port=chosen_port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
