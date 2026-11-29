# Contributing

1. Open an issue for substantial changes before submitting a pull request.
2. Keep new source code compatible with GPLv3 (code); CC BY-SA 4.0 (original assets) and include any required notices.
3. Do not commit model weights, Hugging Face caches, personal artwork or generated exports.
4. Keep model weights' licenses separate from this repository's code license.
5. Run `pytest -q` before submitting.
6. Add deterministic tests for rig templates, pose interpolation, wind, loop seams, temporal normals, event timing and export.
7. Keep GPU-dependent model inference optional in CI; tests must not download large model checkpoints.
8. Document whether a feature is a heuristic, a 2D approximation or a model-backed inference step.
