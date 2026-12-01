# Production sprite workflow

## Automatic layered reconstruction

For rigged animation, Soñar2D now extracts an editable layer package from the source alpha silhouette and the fitted skeleton. It writes grouped body parts (head, torso, left/right arms, left/right legs and residual silhouette/clothing), individual bone cutouts, masks, per-pixel skin weights, and a layer manifest. The color-frame animation uses inverse-mapped 2D linear-blend skeletal skinning.

The group masks use the head/neck region, the shoulder-to-hip torso hull, limb chains, and the remaining silhouette. This gives artists a much more useful starting point than slicing every pixel into a tiny nearest-bone island. Per-bone PNGs remain available for advanced editing and engine-side import.

## What still needs review

Automatic labels are inferred from a 2D silhouette and a rig. Long capes, layered coats, hair, chains, weapons and overlapping hands can cross anatomical regions and may be placed in the residual silhouette layer or the nearest limb group. Check the exported `character_layers/parts/groups/` and `character_layers/parts/` folders, correct the masks and z-order, and adjust pivots where necessary.

Short underlaps around joints are extended with local OpenCV inpainting. This is not full hidden-surface reconstruction. A single flat image cannot reveal the shape, texture or side of a limb hidden behind a torso or cape. For substantial occlusions, use the hidden-part reconstruction workflow and review the result, or provide separately drawn source layers. Do not treat inferred hidden surfaces as exact anatomy.

## Recommended hero-character layer stack

For detailed characters with long coats, armor, chains or capes, review or split the automatic layers into a deliberate draw order such as:

1. Rear cape / rear cloth
2. Rear arm and hand
3. Rear leg / boot
4. Torso and armor
5. Head / helmet / neck
6. Front leg / boot
7. Front arm / hand
8. Front cape panels and accessories
9. Weapons / tools and foreground hand cutouts

These layers can be refined manually using the included PNG masks. Keep pivots in normalized image coordinates and validate animation at the target game resolution.

## Skinning and frame generation

Soñar2D computes up to four bone influences per foreground pixel and applies inverse-mapped 2D linear-blend skinning. The old whole-sprite inverse-distance warp remains as a compatibility fallback. Idle foot-contact constraints and the existing action pose generator remain in place. Layer files and weights are exported with the color/normal sheets, `rig.json`, and `pose_sequence.json`.

## AI image-to-video versus deterministic animation

The v0.24.1 AI image-to-video mode uses the local Wan2.1-Fun 1.3B checkpoint with optional first/middle/final keyframes. It can still change identity, costume details, outlines or anatomy between the anchored frames, so treat it as expressive motion exploration and inspect every frame before production. For strict repeatability, use artist-supplied transparent-part Layered skeletal animation or Motion Capture. The middle keyframe is implemented as two linked conditioned segments, not as native three-frame conditioning in a single pass. See [AI image-to-video assessment](AI_VIDEO_ENGINE_ASSESSMENT.md) and [Two-engine workflow](TWO_ENGINE_WORKFLOW.md).
