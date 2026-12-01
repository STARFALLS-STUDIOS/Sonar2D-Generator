# Reference notes: sprite-gen 4.4.0

The uploaded `sprite-gen` 4.4.0 source was reviewed as a workflow reference. Useful ideas carried into Soñar2D are:

1. Keep video generation, frame sampling, alpha cleanup, loop handling and sprite-sheet packaging as separate pipeline stages.
2. Preserve a run manifest with model, prompt, seed, frame count and input-keyframe provenance.
3. Analyze frame-to-frame motion and loop seams before export instead of assuming that a generated clip is a good sprite animation.
4. Provide a contact-sheet / preview and per-frame artifacts for inspection and curation.
5. Keep canvas preparation and output dimensions deterministic across all frames.

The reference project can route generation through Grok Imagine and other hosted providers. Those providers and their API billing are **not** used in Soñar2D's AI engine. Soñar2D uses locally downloaded Wan2.1-Fun open weights through DiffSynth-Studio, with no hosted inference request or generation credit system. No `sprite-gen` source code was copied into this implementation; these are workflow design ideas only.

Soñar2D's frame-quality report is intentionally advisory. It flags static output, missing subject frames, large adjacent-frame changes and loop-seam risk, but it does not silently discard frames or claim that a numerical score proves visual identity consistency.
