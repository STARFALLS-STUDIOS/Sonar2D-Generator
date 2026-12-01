# Weapon, tool and handheld prop system

Soñar2D Generator v0.7 adds a 2D prop attachment stage with optional foreground hand layers for the Pose-guided 2D rig engine. It is intended for swords, guns, shields, staffs, axes, pickaxes, torches, tools and other transparent sprite props.

## Quick setup

1. Select **Pose-guided 2D rig**.
2. Select the **Humanoid** rig and adjust the wrist/elbow coordinates in the rig JSON so they sit on the character's hands.
3. Upload a transparent PNG of the weapon/tool.
4. Select the handling style.
5. Set the primary grip point to the location where the hand holds the prop. Normalized coordinates range from 0 to 1, with (0,0) at the prop image's top-left.
6. For two-handed use, set the secondary grip point and align it with the other hand.
7. Generate. The combined color frames include the prop, and the export also includes a separate transparent accessory sheet/layer.

Example grip layouts are provided in `examples/prop_grips/` for a one-handed sword, two-handed greatsword, shield, rifle and torch. These are starting points; adjust the normalized grip points to the dimensions and orientation of your own prop PNG.

## Modes

| Handling style | Attachment behaviour |
|---|---|
| Right hand | Primary grip follows the right wrist and forearm direction |
| Left hand | Primary grip follows the left wrist and forearm direction |
| Two-handed grip | Two prop grip points follow right and left wrist joints |
| Offhand / shield | Primary grip follows the left wrist |
| Back mount | Prop follows chest/spine |
| Hip mount | Prop follows right hip |
| Draw from holster | Prop moves from hip mount to right hand over the clip |
| Holster to back | Prop moves from right hand to chest/back mount |

## Suggested animation presets

- **Draw weapon** + **Draw from holster**
- **Holster weapon** + **Holster to back**
- **One-handed weapon slash** + **Right hand**
- **Two-handed overhead strike** + **Two-handed grip**
- **Weapon thrust / stab** + **Right hand** or **Two-handed grip**
- **Aim / fire recoil** + **Right hand**
- **Block / shield bash** + **Offhand / shield**
- **Tool swing / chop** + **Right hand**
- **Pick up / interact** + **Right hand**
- **Throw / release** + **Right hand**

## Tips and limitations

- Use RGBA PNGs. If the prop image is opaque and background removal is enabled, the built-in CPU segmentation isolates it automatically; optional rembg can improve difficult backgrounds.
- For a horizontal sword sprite, the primary grip point is typically near the handle end. Use the angle offset to align the handle with the forearm.
- For a staff or greatsword, set the secondary grip point to the second hand position. If the object stretches too much, move the two source grip points closer together or adjust the scale.
- **Render prop over character** draws the whole prop over the character. Disable it to put the prop behind the full character sprite. A separate foreground hand layer is needed for exact finger-over-grip occlusion.
- This is a 2D attachment transform, not a 3D skeletal mesh, physics constraint, collision system or full inverse-kinematics solver. It supports one attached prop per generation run.
- This feature currently requires a Humanoid rig with `right_wrist`, `left_wrist`, and corresponding elbow joints.


## Foreground hand-over-handle occlusion (v0.7)

Paint the visible right hand and/or left hand in the main app's corresponding foreground mask editors. The selected pixels are extracted from the uploaded character, similarity-warped from source elbow/wrist landmarks to each animated pose, removed from the actor frame to prevent a doubled hand, then composited after the weapon/tool sprite. For a two-handed grip, paint both hands. The output includes `sprite_sheet_hand_foreground.png` and per-frame hand cutouts. Detailed setup and limitations are documented in `WEAPON_HAND_OCCLUSION_AND_MOUNTS.md`.
