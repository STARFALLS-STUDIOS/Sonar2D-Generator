# Soñar2D Generator v0.24.1 — release audit

**Status: Public Alpha release candidate.** This build is based on the complete v0.24.0 source ZIP from the project Library. It adds the system-requirements documentation, version-specific Linux installation instructions, and automated GitHub prerelease publishing for v0.24.1. The animation, normals, and Level Forge implementation is otherwise unchanged from v0.24.0.

## Changes

- Added a dedicated README **System requirements** section covering the native Linux GTK desktop, optional Gradio browser interface, supported source Python versions, GTK dependencies, practical RAM/CPU/storage planning, and optional accelerator backends.
- Updated README and Linux package instructions to use the v0.24.1 `.deb` asset and an explicit prerelease URL rather than stale v0.21.0/latest-release links.
- Updated tag publishing to create a GitHub prerelease, keep it out of the stable latest pointer, and fail if release assets are missing; refreshed GitHub Actions to their current major versions.
- Distinguished CPU-capable workflows from AI video and Wan Control, which require a supported accelerator and do not fall back to CPU inference.
- Documented model-cache planning: approximately 19 GB per Wan checkpoint plus shared components and temporary download space; additional model caches are needed for Level Forge, reconstruction and Marigold normals.
- Explained CUDA, ROCm, conditional MPS, OpenCL image-processing scope, first-run internet requirements, and the fact that Godot itself is only needed to open/run exported projects.
- The RAM, VRAM, and disk figures are clearly labeled as planning guidance, not hard-coded guarantees or universal minimums.
- Bumped app, Python package, GTK, Debian and citation metadata to `0.24.1` for this README update.

## Verification

- **335 automated tests passed** (`python -m pytest -q`), including README requirements, version-specific release-link and prerelease-workflow regression coverage, and all existing regression tests.
- Python compilation passed for application modules and tests.
- The source ZIP, Python wheel and Debian package were rebuilt from the v0.24.1 tree; wheel and Debian metadata were inspected.
- SHA-256 checksums were generated for all three distributables.
- The GitHub prerelease is created automatically only after the v0.24.1 source commit and matching tag are pushed. No GitHub publication is claimed by this local build.

## Hardware qualification

This is a documentation/versioning update, not a new model-runtime qualification. Real CUDA/ROCm/MPS inference, live GTK desktop acceptance, and installation on a separate Debian/Ubuntu machine remain hardware/environment-specific checks. Refer to the README for conservative system planning notes and to the backend guides for exact compatibility checks.
