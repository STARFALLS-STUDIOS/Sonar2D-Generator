"""Install a per-user .desktop entry bound to the active Python environment."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_ID = "com.starfallsstudios.Sonar2DGenerator"
DESKTOP_DIR = Path.home() / ".local/share/applications"
ICON_DIR = Path.home() / ".local/share/icons/hicolor/scalable/apps"


def _desktop_quote(value: str) -> str:
    """Quote one Desktop Entry Exec argument using the freedesktop rules."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = escaped.replace("`", "\\`").replace("$", "\\$").replace("%", "%%")
    return f'"{escaped}"'


def main() -> int:
    desktop_source = ROOT / "share/applications" / f"{APP_ID}.desktop"
    icon_source = ROOT / "share/icons/hicolor/scalable/apps" / f"{APP_ID}.svg"
    if not desktop_source.is_file() or not icon_source.is_file():
        raise SystemExit("The desktop entry or app icon is missing from this source checkout.")
    DESKTOP_DIR.mkdir(parents=True, exist_ok=True)
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(icon_source, ICON_DIR / icon_source.name)
    lines = desktop_source.read_text(encoding="utf-8").splitlines()
    command = f"{_desktop_quote(sys.executable)} {_desktop_quote(str(ROOT / 'launch_gtk.py'))}"
    rewritten = []
    for line in lines:
        if line.startswith("Exec="):
            rewritten.append("Exec=" + command)
        elif line.startswith("Icon="):
            rewritten.append("Icon=" + str(ICON_DIR / icon_source.name))
        else:
            rewritten.append(line)
    target = DESKTOP_DIR / desktop_source.name
    target.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    try:
        subprocess.run(["update-desktop-database", str(DESKTOP_DIR)], check=False, capture_output=True)
    except FileNotFoundError:
        pass
    print(f"Installed application launcher: {target}")
    print("You can now find Soñar2D Generator in your desktop application menu.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
