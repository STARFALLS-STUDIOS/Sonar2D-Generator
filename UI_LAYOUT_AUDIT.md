# Soñar2D Generator v0.18.4 — GTK Overview layout audit

## Changes

- Replaced the single-row four-column metric grid with a bounded two-column, two-row grid. The grid now places Compute and Memory on the first row, then Swap and Model cache on the second row.
- Set metric labels to wrap at word/character boundaries and limited their preferred width so long values do not force the grid wider than the application content area.
- Enabled wrapping for system detail text, including long model-cache paths.
- Reduced Overview-only spacing and margins to keep the landing page within the normal desktop viewport. Other workflow pages retain their vertical scrolling where their forms are taller than the window.
- Restored a compact sidebar brand block containing the application icon and the product wordmark “Soñar2D”. The studio name and previous descriptive tagline are not displayed there.
- Kept STARFALLS STUDIOS attribution in the project metadata and About/licensing contexts.

## Validation

- Automated test suite: 191 passed.
- Python compilation: passed.
- Relative Markdown link scan: passed; no broken local links.
- Colab notebook JSON: valid.
- Debian/Ubuntu amd64 package built as `sonar2d-generator_0.18.4_amd64.deb`.
- Debian package metadata reports version `0.18.4-1`.
- Source archive excludes local build output, Python bytecode caches, pytest cache, and egg-info.

## Visual verification limitation

This build environment does not provide GTK4/libadwaita with a graphical display session. The layout is covered by code-level regression tests and the Debian package was built, but a live GTK screenshot at several window sizes must still be checked on the target GNOME desktop.


## v0.19.0 — visual rigging and shorter default workflow

- Replaced the default raw Humanoid rig JSON text area with a visual image-backed rig editor. Drag joints or edit normalized X/Y coordinates; raw JSON is behind an Advanced toggle.
- Added one-click humanoid Auto-rig using MediaPipe Pose Landmarker, plus fitted template coordinates for all rig profiles and explicit fallback messaging.
- Replaced the large default mount seat JSON editor with draggable rider seat anchors and X/Y/scale controls; JSON is optional.
- Collapsed advanced reconstruction, prop/hand, mount and detailed capture controls by default.
- The sidebar now uses the complete product wordmark “Soñar2D Generator”; studio attribution remains in About and legal metadata.
- The custom instructions editor is hidden unless the Custom preset is selected.
- Automated regression tests verify coordinate bounds, MediaPipe landmark mapping, fallback behaviour, visual-editor defaults, and JSON toggle presence.


## v0.19.0 — hassle-free visual rigging

- The top-left sidebar now uses the full product name “Soñar2D Generator” beside the app icon; the studio name stays in About and legal metadata.
- Animation Studio and Motion Capture open with an image-backed visual rig editor, not a large JSON textarea. Drag joints directly on the source image; X/Y are displayed in normalized 0–1 source-image coordinates.
- Auto-rigging maps MediaPipe's humanoid pose landmarks onto the Humanoid skeleton. When detection is unavailable, the app fits a profile template to visible image bounds and reports that manual review is required.
- Text rig editing and mount-seat JSON editing are hidden behind Advanced toggles. The mount page defaults to a visual draggable seat layout.
- Detailed capture settings, reconstruction, prop/hand layers and mount occlusion controls are collapsed by default.
- Motion instructions appear only for the Custom animation preset.

- Overview is explicitly selected in both the sidebar and Gtk.Stack at startup to avoid a blank initial page on GTK builds that do not auto-select the first child.


## v0.19.1 — character-space rig placement correction

- Fixed a Cairo context-state leak that applied the contain transform twice to rig and seat overlays.
- Drawing and pointer hit testing now share the same normalized-image to canvas transform.
- Joint/seat markers and labels remain readable at portrait-image fit scales.
- Added silhouette-aware humanoid fitting so a cape or tail does not pull the skeleton's body axis away from the character's torso.
