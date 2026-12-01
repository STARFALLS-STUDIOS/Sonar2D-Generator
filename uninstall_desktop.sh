#!/usr/bin/env bash
set -euo pipefail
APP_ID="com.starfallsstudios.Sonar2DGenerator"
rm -f "${HOME}/.local/share/applications/${APP_ID}.desktop"
rm -f "${HOME}/.local/share/icons/hicolor/scalable/apps/${APP_ID}.svg"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${HOME}/.local/share/applications" >/dev/null 2>&1 || true
fi
echo "Removed the Soñar2D Generator desktop shortcut."
