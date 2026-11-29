# Custom animation and motion-aware sound

Soñar2D Generator offers three ways to create motion:

- **AI image-to-video:** use free-form natural-language motion instructions to describe an action, timing, camera and anatomical constraints.
- **Pose-guided 2D rig:** edit a subject-specific skeleton and optionally provide custom frame-indexed joint-angle keyframes. This is deterministic and helps keep the original sprite design consistent.
- **Grass / foliage wind:** set a root anchor and tune wind direction, gust frequency, strength and blade flutter.

For examples of prompts, JSON rigs, custom joint keyframes and their limitations, see [`RIGGING_AND_CONTROLS.md`](RIGGING_AND_CONTROLS.md).

## Motion-aware sound cue timing

Enable automatic sound analysis to propose cue times from the animation:

- Rigged animations use the known joint tracks. Foot joints produce footfall candidates; wing tips, fins, tails and leaves produce corresponding motion accents.
- AI video and foliage modes use frame-to-frame optical-flow energy peaks to propose accents.
- Each proposal includes an event type, frame index and heuristic confidence. These are saved in `motion_analysis.json`.
- The optional MOSS-SoundEffect v2 backend generates audio from a text description. Each generated WAV is placed at the proposed time and mixed into the animation soundtrack.

The automatic detector is not semantic action recognition or a physics engine. A tracked ankle reaching its lowest point is a foot-contact candidate, not proof that the foot touched the floor. Optical flow can detect movement peaks but cannot reliably name every event. Review suggestions and adjust the cue descriptions/timestamps before shipping.

You can add manual cues alongside automatic suggestions using one line per cue:

```text
start_seconds | duration_seconds | natural-language audio prompt
```

Example:

```text
0.00 | 0.25 | one heavy boot landing on wet soil
0.48 | 0.22 | a second boot landing on wet soil
0.90 | 0.60 | armor plates and torn cloth rattling during a sprint
```

The application validates each cue against the exported clip duration, writes individual WAV files, mixes overlapping cues and muxes the soundtrack into the MP4. The optional sound model is a third-party component; review its current upstream license, model card, setup requirements, and usage restrictions before installing or using it. See [`README-LICENSING.md`](../README-LICENSING.md) for the project license split.
