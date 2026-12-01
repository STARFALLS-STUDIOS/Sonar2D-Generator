# Layered character reconstruction and skeletal skinning

## What happens automatically

When **Automatic layered character reconstruction + skeletal skinning** is enabled for a rigged animation, Soñar2D:

1. Uses the source alpha silhouette (or a conservative foreground proposal when the image is opaque).
2. Uses the editable rig to define parent-child bones.
3. Assigns visible pixels to the nearest bone influence and creates overlapping per-bone cutout layers.
4. Extends short joint underlaps and uses local OpenCV inpainting for a small amount of transparent space near the joints.
5. Builds artist-facing grouped layers for the head, torso, both arms, both legs, and residual silhouette/clothing; finer per-bone layers remain available for advanced editing.
6. Computes compact per-pixel bone weights and applies inverse-mapped 2D linear-blend skinning to each animation frame.
7. Exports grouped part PNGs, per-bone PNGs, masks, `layer_manifest.json`, and `skinning_weights.npz` in `character_layers/` inside the output archive.

The generated files are source assets for further refinement and can be used to build an engine-specific skeletal rig. Grouped layers are intended as the first review surface; per-bone cutouts and the weight map are retained for more detailed edits. Each group record identifies its bones, pivot/endpoint nodes and draw order. The visual skeleton and the layer manifest share normalized source-image coordinates.

## What the automatic decomposition can and cannot infer

The decomposition is rig-guided, not a universal semantic understanding model. It infers part regions from the foreground silhouette and skeleton edges. A long cloak, weapon, broad armor plate, hair, or overlapping hand may be assigned to the nearest bone even when an artist would separate it as an independent layer. The manifest marks every part as requiring review and reports the overlap/underlap values.

A single 2D image does not contain the hidden side of a limb or the back surface of a torso. Soñar2D only extrapolates short joint underlaps from neighboring visible pixels. It does **not** claim that this recovers true hidden anatomy. For a substantially occluded arm/leg, use the hidden-part reconstruction editor, inspect the generated layer, and correct its alpha and depth order.

## Recommended production cleanup

For a high-detail hero character, inspect at least:

- Rear/front arm and hand separation
- Thigh, shin and boot/foot separations
- Head/helmet, neck and torso boundaries
- Cape/coat tails as independent cloth layers
- Weapon/accessory layers and foreground hand overlays

Keep original artwork as the visual source of truth. Correct masks, pivots and z-order before treating the rig as final game content. Long coats, capes, chains and layered armor commonly need manually separated regions for reliable occlusion.

## Export layout

```text
character_layers/
  layer_manifest.json
  foreground_mask.png
  skinning_weights.npz
  parts/
    groups/
      head.png
      torso.png
      left_arm.png
      right_arm.png
      left_leg.png
      right_leg.png
      silhouette_extras.png
    pelvis__spine.png
    spine__chest.png
    ...
  masks/
    groups/
      head.png
      torso.png
      ...
    pelvis__spine.png
    spine__chest.png
    ...
```

The ZIP also contains `rig.json` and `pose_sequence.json`. The layer package is an editable intermediate, not a guarantee that a one-image reconstruction is ready for production without review.
