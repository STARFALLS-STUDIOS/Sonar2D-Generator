# AI-assisted missing-part reconstruction

Soñar2D Generator 0.5 adds a generative repair stage before animation. It is intended for missing limbs, occluded appendages, damaged silhouettes, holes in clothing/armor, and other incomplete painted surfaces.

## How to use it

1. Upload the character/creature/prop image in the main image input.
2. Open **AI hidden-part reconstruction**. The mask editor is prefilled with the source image.
3. Paint magenta over the area where new pixels should be generated. Mark the intended silhouette area, not just a thin line.
4. Write a detailed prompt describing the missing part, side, pose, materials, colors, line quality and art style. Example:

   `the character's left forearm and gloved hand extending down and slightly outward, matching the existing black segmented armor, burgundy cloth lining, silver trim, cel-shaded game illustration, same camera angle and lighting`

5. Choose a compositing mode:
   - **Behind original (transparent sprite):** the generated region is placed under the original RGBA sprite. This is the best choice for a limb that emerges from behind the torso; the original torso remains in front. Use a transparent source image or enable background removal.
   - **Replace masked region:** generated pixels are placed over the original inside the mask. Use this for patching a damaged surface or completing a visible missing segment on an opaque image.
6. Enable **AI part reconstruction before animation**, then run generation. The corrected image becomes the input to the selected animation engine.
7. Review the reconstructed source preview. The export includes the corrected asset, generated-parts layer, mask, and reconstruction report.

## T4 Colab runtime

- Model: `stable-diffusion-v1-5/stable-diffusion-inpainting`.
- Diffusers loads the model in FP16, uses model CPU offload and VAE slicing/tiling where supported.
- Default working long edge: 512 pixels. Start with 10–25 inference steps.
- Weights are downloaded from Hugging Face on first use; they are not bundled in this source repository.
- To select another Diffusers-compatible Stable Diffusion inpainting checkpoint, set `SONAR2D_GENERATOR_INPAINT_MODEL_ID` before importing the app. Verify the replacement checkpoint's own license and input conventions.
- The inpainting stage unloads video, normals and audio pipelines first to reduce simultaneous GPU memory use.

## What this can and cannot do

The model can invent plausible pixels within a user-selected region, using the visible image and prompt as context. It can create a plausible missing hand, forearm, tail segment, antenna, fin, leaf or armor plate. It can also place a newly generated part under the original foreground sprite so the occlusion order is preserved.

It cannot know the true unseen side or exact original design from one image. The output is a model-generated interpretation, not factual recovery. Large or highly detailed limbs may require several masked passes. Review and repaint the mask/prompt if the generated part changes the character's identity, anatomy, costume or silhouette.

The tool does not yet automatically infer the mask, identify every hidden joint, or export independently rigged semantic layers for every body part. It exports the generated region as a separate transparent layer and uses the completed composite as the animation input. For limbs that need separate motion, adjust the rig to the completed silhouette; the current puppet rig still uses one composite sprite rather than a full multi-part mesh/skeleton editor.

## Model terms

The inpainting checkpoint is downloaded from a third-party model repository and is not included here. Its license, model-card conditions, and restrictions are separate from the project's code and asset licenses. Check the current upstream model card and terms before downloading, redistributing, or using the checkpoint, especially in a commercial workflow. See [`README-LICENSING.md`](../README-LICENSING.md) for the project's own license split.
