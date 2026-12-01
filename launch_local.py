"""Launch the GNOME-inspired local Soñar2D Generator dashboard."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Soñar2D Generator locally.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: localhost only).")
    parser.add_argument("--port", type=int, default=7860, help="Local web UI port.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser automatically.")
    parser.add_argument("--share", action="store_true", help="Explicitly create a public Gradio share URL (not recommended for private assets).")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.host not in {"127.0.0.1", "localhost", "0.0.0.0", "::"}:
        parser.error("Use localhost or 0.0.0.0 for the bind address.")

    os.environ["SONAR2D_LOCAL_MODE"] = "1"
    # Configure cache before app.py imports any of the model backend modules.
    from sonar2d_generator.runtime import configure_model_cache, get_cache_root

    cache_dir = configure_model_cache()
    print("\nSoñar2D Generator — local workspace")
    print(f"Model cache: {cache_dir}")
    print(f"Cache root:  {get_cache_root()}")
    print(f"Bind:        {args.host}:{args.port}")
    if args.host in {"0.0.0.0", "::"}:
        print("WARNING: this bind address can expose the dashboard to other devices on your network. Use 127.0.0.1 for private local-only access.")
    if args.share:
        print("WARNING: --share creates a public internet URL. Do not use it for confidential assets.\n")

    try:
        import gradio as gr
        from app import demo
    except Exception as exc:
        print(f"Could not start the application: {exc}", file=sys.stderr)
        print("Install app/AI dependencies with: pip install -e '.[local,ai]'; then install PyTorch for your hardware and Accelerate with --no-deps.", file=sys.stderr)
        return 1

    launch_kwargs = {
        "server_name": args.host,
        "server_port": args.port,
        "inbrowser": not args.no_browser,
        "share": args.share,
        "show_error": True,
    }
    # Gradio 6 moved custom CSS from Blocks(...) to launch(...).
    try:
        major_version = int(str(gr.__version__).split(".", 1)[0])
    except Exception:
        major_version = 5
    if major_version >= 6:
        from local_dashboard import LOCAL_CSS
        launch_kwargs["css"] = LOCAL_CSS
    demo.queue(max_size=1).launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
