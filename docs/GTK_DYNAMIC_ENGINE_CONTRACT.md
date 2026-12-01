# Dynamic animation-engine contract

`sonar2d_generator.engine_contracts` is the single source of truth for engine input requirements and control visibility. Both the native GTK animation page and Gradio mode-change callback now consume this contract; the frontends do not maintain separate mode matrices.

The GTK adapter is `sonar2d_generator.gtk_engine_bridge.apply_engine_visibility(engine, widgets)`. Pass a mapping whose keys match `get_engine_ui_state(engine)["visible"]` and whose values are widgets implementing `set_visible(bool)`. The native page uses this adapter for its source, keyframe, part-upload, rig, prompt, reconstruction, prop, mount, loop, background-removal, normal and audio controls.

The contract exposes the following controls:

`start_sprite`, `middle_keyframe`, `final_keyframe`, `part_uploads`, `part_manifest`, `part_status`, `part_preview`, `anatomy`, `rig_editor`, `custom_pose`, `action`, `subject_type`, `prompt`, `reconstruction`, `camera_view`, `negative_prompt`, `background_key`, `background_removal`, `ai_settings`, `loop_settings`, `foliage_settings`, `mount_uploads`, `mount_settings`, `prop_settings`, `normal_maps`, `audio_settings` and `export_settings`.

The GTK page creates its engine panels once, passes available widgets to the adapter on the dropdown's `notify::selected` signal, and validates uploads before launching a job. Gradio uses `get_engine_ui_state` to update the equivalent groups and field groups on the mode dropdown's change event. The worker only receives decoded PIL images and normalized settings.

The layered engine requires `part_uploads` and does not consume a flattened `start_sprite`. The AI engine requires `start_sprite` and accepts optional `middle_keyframe` and `final_keyframe`. Mount mode requires the mount `start_sprite` plus one to four riders. Foliage mode requires one isolated `start_sprite`.

This adapter does not import GTK itself, so the animation package remains importable in Gradio, tests and headless Colab environments.
