# Layered Skeletal Animation

This mode animates **user-supplied transparent PNG body parts**. It does not split a flattened image, invent missing limbs, or attempt hidden-surface reconstruction.

## Artwork preparation contract

Export every part as an RGBA PNG with transparency outside the visible artwork. Every file must use the **same full-canvas width and height and identical pixel registration**. Do not crop each part to its bounding box. If a character is 512×768, every body-part PNG is 512×768 even when most of that layer is transparent.

Separate each joint that must bend. For a humanoid, the default template expects:

```text
head.png
torso.png
upper_arm_left.png
forearm_left.png
hand_left.png
upper_arm_right.png
forearm_right.png
hand_right.png
thigh_left.png
shin_left.png
foot_left.png
thigh_right.png
shin_right.png
foot_right.png
```

Hair, cape panels, armor plates, belts, weapons, tools, shields, tails and other pieces can be added through the part manifest. Keep a few pixels of concealed overlap beneath neighboring parts at joints so a limb does not expose a gap during rotation. Put rear-facing parts behind the torso and foreground parts above it using `z_order` in the manifest.

The user can upload the PNG files individually or upload one ZIP containing them. The part manifest is pre-filled from the selected anatomy template. Each entry has a filename, a two-node bone binding, an optional pivot node, a z-order and a required flag. The editable rig JSON defines the normalized joint coordinates and parent hierarchy.

## Included anatomy templates

- Humanoid
- Quadruped
- Six-legged insect
- Serpent
- Fish
- Bird
- Plant / grass
- Hinged prop

A custom anatomy can add part entries to the manifest and bind them to nodes in the editable rig. Split every independently bending section into its own PNG. A single combined leg or arm cannot bend at an internal joint unless it is separated into segments.

## Animation behavior

The engine uses rigid 2D part transforms. Each part is rotated around its configured pivot using the corresponding rest and animated bone directions. The resulting parts are composited in z-order for every frame. Rigid part transforms deliberately preserve the artwork rather than stretching a whole flattened sprite.

Presets and custom pose keyframes use the existing rig animation system. The output archive contains:

```text
character_parts/
  source/                          # original supplied PNG parts
  animated/frame_000/<part>.png    # each part for each animation frame
  animated/frame_001/<part>.png
  sprite_sheets/<part>.png         # one transparent sprite sheet per part
  parts_manifest.json              # normalized input/output mapping
rig.json
pose_sequence.json
frame_quality_report.json
run_manifest.json
```

The application validates required files, duplicate names, transparent alpha, common canvas size, and bone references before starting. It cannot guarantee correct artistic occlusion automatically; edit the manifest's draw order or the artwork when two parts overlap incorrectly.

## Why this avoids the previous missing-limb failure

The earlier mode deformed one flattened image and tried to infer anatomy from the silhouette. This mode will not start until all required part images exist. Each part is transformed independently, and the QA report checks that the generated composite frames retain a visible subject. It does not silently drop a missing or blank limb.
