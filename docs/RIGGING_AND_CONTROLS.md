# Rigging, custom motion and asset-specific controls

Soñar2D Generator has three generation engines:

1. **AI image-to-video** — generative motion from the uploaded image and a text instruction. It is flexible, but may change details or anatomy.
2. **Pose-guided 2D rig** — deterministic sprite deformation driven by an editable 2D skeleton. This keeps the exact source artwork more consistent, but does not reconstruct hidden geometry or separate overlapping body parts.
3. **Grass / foliage wind simulation** — anchored image-space bending for plants and foliage.

## Rig profiles

Built-in starter rigs are in `examples/rigs/`:

- `humanoid.json`
- `quadruped.json`
- `six_legged_insect.json`
- `serpent.json`
- `fish.json`
- `bird.json`
- `plant_grass.json`
- `hinged_prop.json`

These are normalized side-view templates, not automatic measurements of your uploaded image. Auto-rig and the visual editor store joint positions in normalized source-image coordinates. During export, Soñar2D now applies the same contain-fit scale and letterbox offsets to both the image and the rig; the exported `rig.json` records the output-canvas coordinate space and transform. Coordinates are normalized: `(0,0)` is the top-left and `(1,1)` is the bottom-right.

Humanoid procedural idle presets pin ankles and toes to their source ground anchors while a two-bone solver compensates at the knees. Walk/run in-place cycles use alternating stance windows. Explicit custom keyframes remain authoritative and bypass automatic contact constraints.

## Rig JSON format

A rig has a root joint and a connected parent-child tree. Each node has a unique name, an optional parent, normalized x/y position, and an optional role.

```json
{
  "profile": "Humanoid",
  "root": "pelvis",
  "nodes": [
    {"name":"pelvis", "parent":null, "x":0.50, "y":0.58, "role":"root"},
    {"name":"spine", "parent":"pelvis", "x":0.50, "y":0.43, "role":"torso"},
    {"name":"left_hip", "parent":"pelvis", "x":0.43, "y":0.60, "role":"hip"},
    {"name":"left_knee", "parent":"left_hip", "x":0.40, "y":0.75, "role":"knee"},
    {"name":"left_ankle", "parent":"left_knee", "x":0.38, "y":0.91, "role":"foot"}
  ]
}
```

For a complete, connected skeleton, begin with one of the files in `examples/rigs/` and adjust its joints. The deformation uses these points as a control mesh. Add joints around bends such as shoulders, elbows, hips, knees, tails, fins and wing tips. The app exports the rig and pose-guide sheet so you can inspect the motion.

### Practical rigging tips

- Use a transparent cutout with the full subject inside the canvas.
- Place the root at the torso/body center for characters and at the ground attachment point for plants.
- Put joints on actual bend locations, not at the center of a limb segment.
- Add more joints along long tails, serpentine bodies, stems and tentacles.
- For six-legged insects, use three hip/knee/foot chains on each side.
- For fish, add several spine/tail points and fin pivots.
- For a bird, add shoulder and wing-tip points on both sides.
- Flat sprites cannot reveal occluded limbs. If two limbs overlap, the 2D warp cannot infer which limb should pass in front. Split the sprite into layers in an external editor for production-quality articulation.

## Expanded action preset library (v0.6)

The main preset dropdown now includes 62 named action presets plus Custom, grouped conceptually as:

- **Locomotion:** idle, walk/crawl, run, sneak, strafe left/right.
- **Evasion and traversal:** duck/crouch, jump, backflip, front flip, slide, roll/tumble, dodge left/right/backward, hand-assisted run vault, hurdle jump, climb/mantle, wall run, crawl/prone and land/recovery.
- **Turning:** left-to-right, right-to-left, front-to-back and back-to-front 180° turns; all eight directional 90° quarter-turn transitions; and a full 360° spin.
- **Combat and interaction:** attack, one-handed slash, two-handed overhead strike, thrust/stab, aim/fire recoil, block/shield bash, tool chop, pickup/interact, throw/release, draw weapon and holster weapon.
- **Props and environmental assets:** open/close, break/destruction, rotate/spin, bounce, wind sway/flutter and pulse/glow.

The turn presets in **AI image-to-video** mode provide explicit view-transition instructions to the generative model. In **Pose-guided 2D rig** mode, turns use a 2.5D horizontal squash/flip cue around the edge-on midpoint. A single flat sprite cannot supply true front/back artwork; for an accurate full turnaround, provide multi-view source art or use a generative model and review the result. Quarter turns end near an edge-on silhouette because no destination-view artwork is available to the rig.

The duck, jump, slide, roll, dodge, vault and combat presets use a one-shot frame progression. The app enforces one-shot timing for these transitions even if the global Loop selector is still set to Loop. Gait presets remain periodic. The hand-assisted vault explicitly reaches with both arms, bends the elbows, tucks the legs and lifts the body over an implied obstacle; it does not simulate obstacle collision or world physics.

## Custom animation keyframes

Text prompts are supported in AI image-to-video mode. In Pose-guided 2D rig mode, use the optional `custom_pose_json` to animate named joints directly. Angles are local degrees at each joint and interpolate linearly between the keyframes.

```json
{
  "keyframes": [
    {"frame": 0, "angles": {"left_hip": -25, "right_hip": 25}},
    {"frame": 8, "angles": {"left_hip": 25, "right_hip": -25}},
    {"frame": 15, "angles": {"left_hip": -25, "right_hip": 25}}
  ]
}
```

See `examples/custom_pose_keyframes.json`. The `frame` values refer to zero-based output-frame indices. Add any joint names in your rig. A missing joint angle is treated as zero for that keyframe.

## Grass and foliage controls

The foliage engine applies spatially varying displacement based on distance above the root anchor. Set root anchor X/Y in normalized coordinates, wind direction, strength, gust cycles and blade flutter. The anchor stays fixed while tips receive increasing motion. It works best on transparent isolated plants; it is an image-space warp, not a 3D cloth or vegetation simulation.

## Automatic loop correction

AI video can return a clip whose last pose differs from its first pose. Loop correction crossfades the tail into the first frame over a configurable number of frames and verifies the endpoint pixel error. It does not make the motion physically periodic and can introduce a brief dissolve. The rig and wind engines use periodic procedural phases, so the automatic dissolve is intentionally skipped for these modes by default.

## Temporal normal consistency

Normal maps are estimated per frame with Marigold, then optionally stabilized by reprojecting neighboring normal vectors using dense optical flow and blending them in vector space. This reduces flicker where the same surface moves across frames. It may soften real rapid lighting/shape changes; lower the strength if that happens. Output is an estimated screen-space normal map, not exact mesh normals.

## Motion-aware sound event suggestions

- For rig animations, the app analyzes named foot, wing, fin, tail or foliage-tip trajectories to propose event times.
- For AI-video and foliage outputs, it analyzes frame-to-frame optical-flow energy and proposes movement accents.
- Suggested cue times, confidence values and event labels are saved to `motion_analysis.json`.
- MOSS-SoundEffect v2 generates each sound from its text description; the application places each generated WAV at the suggested timestamp and mixes the soundtrack.

This is not a semantic action-recognition or physics engine. A foot-joint peak is only a contact candidate; it is not proof that the foot touched the ground. Inspect/edit the cue list before final use. If no suitable events are detected, add manual cues in the timeline field.


## Weapon and tool handling (v0.6)

Open **Weapon, tool and handheld prop attachment**, upload a transparent PNG and select a Humanoid rig in Pose-guided 2D rig mode. The prop is attached per frame using the wrist joints in the current pose sequence. Controls include primary/secondary grip points, scale, angle offset, opacity and draw order.

Supported handling modes:

- Right hand or left hand: one grip point follows that wrist and its forearm direction.
- Two-handed grip: two normalized grip points on the prop are mapped to the right and left wrists using a similarity transform.
- Offhand / shield: follows the left wrist.
- Back mount / hip mount: follows the chest/spine or hip joint.
- Draw from holster: interpolates the item from the hip mount to the right hand.
- Holster to back: interpolates the item from the right hand to a chest/back mount.

Set the grip point to the exact place where the palm should hold the object. For long weapons, the primary grip is usually on the handle rather than the center. For two-handed items, set both grip points along the handle. The exported ZIP includes the combined color sprite sheet plus a separate prop/accessory sheet, per-frame accessory PNGs and `prop_attachment.json`.

**Occlusion note:** the app can composite the item behind or over the full character sprite. Best hand-over-grip results require a separate foreground hand/arm layer; a single flat character PNG cannot perfectly place fingers around a prop. Current attachment is 2D and does not include 3D perspective, collision, IK constraints or physical weapon simulation. One prop is attached per generation run.


## Mounted rider pose presets (v0.7)

Humanoid riders can use `Mounted idle / seat`, `Mounted riding / bounce`, `Mounted gallop / brace`, `Mounted melee attack`, `Mounted ranged attack`, and `Mounted steer / turn`. These pose tracks are designed to align with mount seat anchors in the multi-rider compositor. See `WEAPON_HAND_OCCLUSION_AND_MOUNTS.md`.


## Native visual rig editor and auto-rigging

The native GTK Animation Studio and Motion Capture pages now default to an image-backed visual rig editor. The editor draws the rig hierarchy over the selected source image. Drag a joint to move it; the selected joint also exposes normalized X and Y values in the 0–1 source-image coordinate space. Bone connections update as the joint moves.

Use **Auto-rig from character image** to estimate a starter rig. Humanoid images use the optional MediaPipe Pose Landmarker image task when available. Landmark coordinates are mapped from the source image directly to `pelvis`, `spine`, `chest`, `neck`, `head`, shoulders, elbows, wrists, hips, knees, ankles, and toes. Confidence-filtered or missing points retain the image-fitted template position. Other anatomy profiles use their template fitted to the visible alpha/content bounds. This is an initial coordinate estimate, not guaranteed segmentation or mesh reconstruction; visually inspect the result and drag joints as needed.

The JSON rig editor is intentionally hidden by default. Enable **Advanced: edit rig as JSON**, make changes, and select **Apply JSON to visual rig** to validate and display them. Mount composition follows the same usability pattern: rider seats are positioned in a visual canvas by default, while JSON remains under an advanced toggle.


## Silhouette-aware fitting for stylized humanoid artwork

The native rig editor fits its starter skeleton to the visible character artwork rather than simply centering the rig on the full image bounds. This is important for characters with asymmetric cloaks, tails, wings, feathers, or large accessories. For a clean alpha/flat-background sprite, Auto-rig prefers this silhouette fit before attempting MediaPipe, because painted helmets and costume shapes can confuse human-pose detectors. When MediaPipe Pose Landmarker is unavailable or cannot find reliable human landmarks, the fallback estimates a body axis from the head/torso region, arm anchors from horizontal silhouette bands, and separate left/right lower-limb anchors from the lower-body silhouette. The output is an initial pose for review, not a guaranteed semantic understanding of every costume layer.

The canvas displays the source image and rig in one shared image-space transform. Dragging a joint and drawing that joint use the same contain/letterbox transform, including when a tall sprite is displayed inside a wide editor. Joint handles remain a consistent screen-space size across different image dimensions.

For heavily layered costumes, long coats, or limbs hidden behind props, review the fitted joints and adjust them in the visual editor. A single flat image cannot reveal invisible anatomy or exact hidden joint positions.
