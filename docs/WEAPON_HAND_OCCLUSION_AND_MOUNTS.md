# Weapon hand occlusion and multi-rider mounts (v0.7)

## Weapon/tool hand-over-handle occlusion

The weapon system now supports a foreground hand cutout, rather than only drawing a prop above or below the whole character.

1. Choose **Pose-guided 2D rig** with a **Humanoid** rig.
2. Upload the character and weapon/tool PNG.
3. In **Weapon, tool and handheld prop attachment**, paint only the visible pixels of the right hand in the right-hand editor. Paint the left hand separately in the left-hand editor.
4. For a one-handed item, paint the hand that grips it. For a two-handed item, paint both hands.
5. Set the prop grip coordinates so the handle lines up with the wrist(s), and generate.

For each frame Soñar2D Generator:

- extracts the selected hand pixels into an RGBA foreground layer;
- estimates a similarity transform from the source elbow/wrist vector to the animated elbow/wrist vector;
- warps the hand cutout to the animated hand pose;
- punches the warped hand silhouette out of the body frame so the original hand is not doubled;
- composites the prop at the selected body depth;
- composites the hand cutout last, so fingers/palm appear in front of the handle.

Exports include `sprite_sheet_accessory.png`, `sprite_sheet_hand_foreground.png`, per-frame `frames/accessory/` and `frames/hand_foreground/`, plus `prop_attachment.json` metadata.

### Masking tips

Paint the actual visible hand and a very small wrist cuff; do not paint the whole forearm or a large portion of the body. Use the correct side. If a two-handed grip crosses the hands, paint each side independently. The cutout is aligned by elbow/wrist landmarks with a similarity transform and a bounded scale change; very extreme poses, perspective changes, or a hand that changes side relative to the camera may still need a better source cutout or hand-specific keyframes. A separate hand cutout preserves original pixel detail; it does not synthesize unseen fingers.

If no hand mask is painted, the system retains the legacy whole-prop depth composition. That fallback is useful for items held behind the character but will not produce convincing finger-over-handle layering.

## Multi-character mount system

Choose **Mount / multi-rider composition** in the Animation engine.

### Inputs

- Main image: mount creature, animal or vehicle. For a horse, use a side-view transparent PNG with all visible legs and saddle area included.
- Rider images: upload **1–4 separate character images** using the multiple-file input. Transparent PNGs are preferred. Each rider gets an independent Humanoid rig and animation track.
- Mount rig: choose a non-humanoid profile, usually **Quadruped** for a horse or similar animal. Edit the rig JSON to align joints to the mount artwork.
- Mount action: choose a locomotion/idle preset from the main action dropdown (for example, walk or run).
- Rider action: choose mounted idle, bounce/riding, gallop/bracing, mounted melee, mounted ranged, or steer/turn.
- Seat layout: edit the normalized JSON coordinates that align each rider's pelvis to a seat/saddle point on the mount.

### Seat layout format

```json
{
  "version": 1,
  "coordinate_space": "normalized mount canvas",
  "seats": [
    {
      "name": "front_rider",
      "x": 0.60,
      "y": 0.33,
      "rider_anchor": [0.50, 0.56],
      "scale": 0.50,
      "rotation": 0.0,
      "z_order": 10
    },
    {
      "name": "rear_rider",
      "x": 0.39,
      "y": 0.35,
      "rider_anchor": [0.50, 0.56],
      "scale": 0.47,
      "rotation": 0.0,
      "z_order": 20
    }
  ]
}
```

- `x`, `y`: seat position on the mount canvas, normalized 0–1.
- `rider_anchor`: point on the rider image to align to the seat; `[0.50, 0.56]` approximates the default humanoid pelvis.
- `scale`: rider height as a fraction of the mount canvas height.
- `rotation`: rider rotation in degrees.
- `z_order`: ordering between riders; lower values are drawn first.

Starter layouts for one to four riders are in `examples/mount_seats/`. These are generic side-view starting points, not automatic saddle detection. Adjust anchors, scale and order to the particular mount illustration.

### Mount foreground occluder

The optional foreground editor lets you paint the mount parts that should cover the riders, for example the front saddle edge, neck/shoulder overlap, near-side saddle flap or foreground straps. Soñar2D Generator extracts this as a transparent source layer and deforms it with the same mount rig and motion sequence. The final layer order is:

1. mount base;
2. rider layers, sorted by seat `z_order`;
3. animated mount foreground occluder.

This gives a practical 2D depth composite without requiring 3D geometry. Paint only pixels that should cover the riders; do not select the full mount.

### Exports

The combined color/normal sheets and MP4 show the mount with all riders. The ZIP also contains separate `sprite_sheet_mount_base.png`, optional `sprite_sheet_mount_foreground.png`, and one `sprite_sheet_<rider_name>.png` for each rider, as well as individual transparent frame PNGs under `layers/`. `mount_layout.json` records rider names, chosen actions, rig profile, seat anchors and composition order.

### Current boundaries

- Supports one mount and up to four independently animated riders per output.
- Rider source artwork is rigged with the built-in Humanoid template; edit `default_rig("Humanoid")` in the source for a different rider skeleton.
- Mount and rider motion are independently generated and synchronized by frame index, not by a physics simulation. The rider bounce follows a procedural gait phase; it is not inferred from a physical saddle or contact solver.
- Seat anchors are manually adjustable. Automatic saddle detection, contact shadows, mount-specific IK, reins/hand constraints, and rider-specific weapon attachment within the mount panel are future work.
- For a convincing composition, use a side-view mount and riders drawn at compatible perspective and lighting. A single static image cannot reveal hidden limbs or exact back-side surfaces.
