# Soñar2D Generator 0.4 feature map

| Feature requested | Implementation | Main module | Limitation |
|---|---|---|---|
| Pose-guided animation | Editable 2D skeleton trajectories + inverse-distance sprite warp | `sonar2d_generator/rigs.py` | Single-layer sprites can stretch; no hidden geometry reconstruction |
| Motion-aware synchronized sound | Rig-joint event proposals or optical-flow accents; generated WAVs placed at timestamps | `sonar2d_generator/motion_analysis.py`, `sonar2d_generator/audio_backend.py` | Heuristic event labels; review timestamps |
| Temporal normal consistency | Optical-flow reprojection, vector blending and renormalization | `sonar2d_generator/normals.py` | Can soften fast real shape changes |
| Automatic loop correction | Tail-to-start premultiplied-alpha crossfade with endpoint error report | `sonar2d_generator/looping.py` | A dissolve is not physical cycle reconstruction |
| Grass/foliage wind | Root-pinned spatial image warp with phase-lagged tips | `sonar2d_generator/wind.py` | 2D approximation, not 3D cloth/plant physics |
| Creature-specific controls | Quadruped, insect, serpent, fish, bird and custom rig profiles | `sonar2d_generator/rigs.py` | Edit starter joint coordinates to suit the source image |

The AI image-to-video backend remains a separate mode for more expressive motion. The deterministic pose and foliage modes are designed to work without loading the video diffusion model, which is helpful on Colab T4 sessions.

## Recommended use on a single-layer input image

For a character with visible articulated limbs, select **Pose-guided 2D rig**, choose Humanoid / Quadruped / Insect / Bird / Fish / Serpent, then adjust the starter rig's joint coordinates to match the image. The pose guide preview is the anatomy guide the deformation follows. For a flat asset where limbs overlap or disappear behind the torso, an externally layered sprite is still recommended: a 2D single image cannot provide missing pixels for newly exposed surfaces.
