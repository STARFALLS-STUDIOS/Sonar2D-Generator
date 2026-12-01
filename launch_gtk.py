"""Launch the native GTK4/libadwaita Soñar2D desktop application."""
from __future__ import annotations

import os
import sys


def main() -> int:
    # These must be set before loading the app or any Diffusers/Transformers module.
    os.environ["SONAR2D_LOCAL_MODE"] = "1"
    os.environ["SONAR2D_SKIP_GRADIO_UI"] = "1"
    try:
        from sonar2d_generator.runtime import configure_model_cache
        configure_model_cache()
        from sonar2d_generator.gtk_app import main as gtk_main
        return gtk_main()
    except Exception as exc:
        print(f"Could not launch the native Soñar2D desktop app: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
