"""Subject-aware prompt templates for 2D game-asset animation."""
from __future__ import annotations

SUBJECT_TYPES = {
    "Humanoid": (
        "Treat the input as one humanoid game character. Preserve its anatomy, costume, "
        "silhouette, face, accessories, proportions, and identity."
    ),
    "Non-humanoid creature": (
        "Treat the input as one non-humanoid creature. Preserve its species-specific anatomy, "
        "number and placement of limbs, head shape, tail, wings, fins, shell, scales, fur, and silhouette. "
        "Use movement appropriate to its anatomy; do not turn it into a humanoid."
    ),
    "Plant / grass / foliage": (
        "Treat the input as one plant, grass tuft, flower, shrub, branch, or foliage game asset. "
        "Keep roots, stem bases, and attachment points anchored unless the prompt says otherwise. "
        "Animate leaves, blades, petals, and flexible stems with plausible secondary motion. "
        "Do not invent a face, limbs, or a humanoid body."
    ),
    "Prop / object": (
        "Treat the input as one non-living game prop or object. Preserve its exact geometry, "
        "materials, colors, parts, hinges, joints, and silhouette. Animate only physically plausible "
        "parts or movement described by the user. Do not add limbs or a face."
    ),
    "Particle / visual effect": (
        "Treat the input as one isolated game visual effect. Preserve its overall style, palette, "
        "shape language, and transparent silhouette while animating its energy, particles, glow, "
        "smoke, sparks, or other visible effect components."
    ),
}

ACTIONS = {
    "Idle / subtle motion": "Create a subtle idle loop with small natural secondary motion; keep the asset's main position stable.",
    "Walk / crawl": "Create a readable locomotion cycle appropriate to this subject's anatomy: alternating steps, crawling, slithering, or another fitting gait.",
    "Run / fast locomotion": "Create a fast running cycle or equivalent locomotion appropriate to this subject's anatomy: energetic strides, bounds, wing beats, swimming strokes, or rapid movement.",
    "Sneak / stealth walk": "Create a low, careful stealth walk with bent knees, controlled foot placement, restrained arm swing and subtle head scanning.",
    "Strafe left": "Move laterally to the character's left while keeping the torso oriented toward the original facing direction; use side steps and balanced arm motion.",
    "Strafe right": "Move laterally to the character's right while keeping the torso oriented toward the original facing direction; use side steps and balanced arm motion.",
    "Duck / crouch": "Quickly lower into a defensive crouch, tuck the head and shoulders, bend both knees, hold briefly, then rise smoothly.",
    "Jump / hop": "Create one clear jump: anticipation, take-off, airborne apex with tucked legs, descent, landing compression and recovery.",
    "Backflip": "Perform one controlled backward flip with clear take-off, tucked rotation, full airborne rotation, landing and recovery; preserve anatomy.",
    "Front flip": "Perform one controlled forward flip with clear take-off, tucked rotation, full airborne rotation, landing and recovery; preserve anatomy.",
    "Slide": "Drop low and slide across the ground with one leg extended and the other bent, arms balancing, then slow and recover.",
    "Roll / tumble": "Perform one complete ground roll with tucked limbs, shoulder-led rotation and a controlled recovery to a stable stance.",
    "Dodge left": "Explosively evade to the character's left with a sharp lateral shift, torso lean, bent knees and rapid recovery.",
    "Dodge right": "Explosively evade to the character's right with a sharp lateral shift, torso lean, bent knees and rapid recovery.",
    "Dodge backward": "Quickly evade backward with a compact hop or step, protective arm position and balanced recovery.",
    "Run + vault over object (hand-assisted)": "Run toward an implied low obstacle, plant one or both hands on it, lift the legs and hips over it, clear the obstacle and land running. Show a distinct hand-support phase.",
    "Run + hurdle jump": "Run toward an implied low obstacle, drive one knee up, trail the other leg, clear the obstacle without hand contact and continue running.",
    "Climb / mantle": "Reach upward, grip an implied ledge, pull the torso up, bring a knee over and climb onto the surface.",
    "Wall run": "Perform a short lateral wall-run with alternating foot contacts and arms balancing, then push away and land.",
    "Crawl / prone": "Lower close to the ground and crawl forward using alternating arm pulls and leg pushes while keeping the torso low.",
    "Land / recovery": "Descend from a small jump, absorb impact in a deep knee bend, steady the torso and rise to a ready stance.",
    "Turn: Left to Right (180)": "Turn the character in place through a smooth 180-degree transition from facing left to facing right. Keep the feet planted where possible, rotate hips, torso, shoulders and head in a coherent sequence.",
    "Turn: Right to Left (180)": "Turn the character in place through a smooth 180-degree transition from facing right to facing left. Keep the feet planted where possible, rotate hips, torso, shoulders and head in a coherent sequence.",
    "Turn: Front to Back (180)": "Turn the character in place through a smooth 180-degree transition from facing the camera to showing its back. Preserve costume and silhouette throughout the turn.",
    "Turn: Back to Front (180)": "Turn the character in place through a smooth 180-degree transition from showing its back to facing the camera. Preserve costume and silhouette throughout the turn.",
    "Turn: Left to Front (90)": "Turn smoothly by 90 degrees from left-facing profile to front-facing, coordinating feet, hips, torso and head.",
    "Turn: Front to Right (90)": "Turn smoothly by 90 degrees from front-facing to right-facing profile, coordinating feet, hips, torso and head.",
    "Turn: Right to Back (90)": "Turn smoothly by 90 degrees from right-facing profile to back-facing, coordinating feet, hips, torso and head.",
    "Turn: Back to Left (90)": "Turn smoothly by 90 degrees from back-facing to left-facing profile, coordinating feet, hips, torso and head.",
    "Turn: Front to Left (90)": "Turn smoothly by 90 degrees from front-facing to left-facing profile, coordinating feet, hips, torso and head.",
    "Turn: Right to Front (90)": "Turn smoothly by 90 degrees from right-facing profile to front-facing, coordinating feet, hips, torso and head.",
    "Turn: Back to Right (90)": "Turn smoothly by 90 degrees from back-facing to right-facing profile, coordinating feet, hips, torso and head.",
    "Turn: Left to Back (90)": "Turn smoothly by 90 degrees from left-facing profile to back-facing, coordinating feet, hips, torso and head.",
    "Turn: Full 360 spin": "Perform one complete 360-degree turn in place, keeping balance and returning to the original facing direction.",
    "Attack / strike": "Create one clear attack or strike: anticipation, decisive action, follow-through and recovery.",
    "One-handed weapon slash": "Perform a readable one-handed weapon slash: chamber the weapon, swing through a clear arc, follow through and recover to guard.",
    "Two-handed overhead strike": "Grip a weapon with both hands, raise it overhead, strike downward with body weight and recover to a balanced guard.",
    "Weapon thrust / stab": "Draw the weapon back, step or lean forward into a straight thrust, extend the weapon arm and retract to guard.",
    "Aim / fire recoil": "Raise a held ranged weapon into an aiming pose, hold steady, produce a brief firing recoil and return to aim.",
    "Block / shield bash": "Raise the shield or guarding arm to block an incoming hit, absorb the impact and optionally follow with a short shield bash.",
    "Tool swing / chop": "Grip a tool, raise it with controlled shoulder and elbow motion, swing down into an implied material and recover.",
    "Pick up / interact": "Bend down, reach with the hand, grasp an implied object, lift it and return to a stable stance.",
    "Throw / release": "Wind the arm back, rotate the torso, accelerate the arm forward, release an implied object and follow through.",
    "Draw weapon": "Reach to the weapon's holster or back mount, grip it, draw it along a natural arc and bring it into a ready position.",
    "Holster weapon": "Lower the weapon, guide it toward its hip or back holster and release the grip after it is seated.",
    "Weapon-ready idle": "Hold a stable combat-ready idle stance with the weapon gripped, elbows relaxed, shoulders balanced and subtle breathing motion.",
    "Walk with weapon": "Walk with the weapon securely held in a ready but controlled carry position; keep the weapon arm steadier than the free arm.",
    "Run with weapon": "Run while maintaining a secure weapon grip; stabilize the weapon arm and use the free arm for counterbalance.",
    "Reload ranged weapon": "Perform a readable reload: stabilize the weapon, bring the support hand to the magazine or mechanism, operate it and return to aim.",
    "Weapon swap": "Reach for a second weapon, transfer or exchange the held item with clear hand choreography, then settle into a ready stance.",
    "Guard / parry counter": "Raise the weapon or arm to deflect an incoming strike, redirect it and follow with a short controlled counterattack.",
    "Carry / hold object": "Hold an object securely with both hands, keeping the elbows and shoulders engaged while making only subtle weight shifts.",
    "Mounted idle / seat": "Keep the rider seated securely on a mount. Hips stay aligned with the saddle, knees and thighs contact the mount, hands hold reins or a steady grip, and the torso breathes subtly.",
    "Mounted riding / bounce": "Animate a rider seated on a moving mount. Keep the pelvis anchored to the saddle, absorb the mount's vertical bounce through hips, knees and spine, keep lower legs wrapped against the mount, and stabilize the hands on reins.",
    "Mounted gallop / brace": "Animate a rider bracing during a fast gallop. The pelvis follows the saddle rhythm, torso leans slightly forward, knees flex to absorb impacts, lower legs stay against the mount and arms stabilize the reins.",
    "Mounted melee attack": "Keep the rider seated and balanced while performing a one-handed mounted melee strike. The free arm attacks with a clear arc, torso counter-rotates, and the hips remain aligned with the saddle.",
    "Mounted ranged attack": "Keep the rider seated and balanced while aiming and firing a ranged weapon from the mount. The support hand stabilizes the weapon, shoulders absorb recoil, and the pelvis follows the mount without leaving the saddle.",
    "Mounted steer / turn": "Keep the rider seated as the mount changes direction. The rider leans with the turn, shifts shoulders and hips together, and maintains contact with the saddle and reins.",
    "Get up from ground": "Rise from a prone or seated position: brace with one hand, draw the knees underneath, push up and regain balance.",
    "Dodge roll": "Evade with a compact diagonal roll, tuck the head and limbs, complete the rotation and return to a low ready stance.",
    "Sprint + slide": "Accelerate into a sprint, drop into a low ground slide, extend one leg, control friction and rise into a running stance.",
    "Fall / collapse": "Create a readable fall, collapse or defeat animation appropriate to the subject, then settle into a final pose.",
    "Wind sway / flutter": "Animate the flexible parts with a natural gust of wind: bend, flutter, overshoot and settle while attachment points remain stable.",
    "Rotate / spin": "Rotate or spin the object smoothly around the user-specified pivot while keeping its shape and design consistent.",
    "Bounce": "Create a clear squash-and-stretch bounce with anticipation, impact, compression, rebound and settling.",
    "Open / close": "Animate the object's existing hinged or moving parts opening and closing; preserve all parts and their attachment points.",
    "Break / destruction": "Animate the object breaking apart in a readable one-shot effect while preserving its original material and visual design.",
    "Pulse / glow": "Create a looping visual pulse with controlled changes in brightness, scale or energy while preserving the object's silhouette.",
    "Custom": "",
}

ONE_SHOT_ACTIONS = {
    "Duck / crouch", "Jump / hop", "Backflip", "Front flip", "Slide", "Roll / tumble",
    "Dodge left", "Dodge right", "Dodge backward", "Run + vault over object (hand-assisted)",
    "Run + hurdle jump", "Climb / mantle", "Wall run", "Land / recovery",
    "Turn: Left to Right (180)", "Turn: Right to Left (180)", "Turn: Front to Back (180)",
    "Turn: Back to Front (180)", "Turn: Left to Front (90)", "Turn: Front to Right (90)",
    "Turn: Right to Back (90)", "Turn: Back to Left (90)", "Turn: Front to Left (90)",
    "Turn: Right to Front (90)", "Turn: Back to Right (90)", "Turn: Left to Back (90)",
    "Turn: Full 360 spin", "Attack / strike", "One-handed weapon slash",
    "Two-handed overhead strike", "Weapon thrust / stab", "Block / shield bash", "Tool swing / chop",
    "Pick up / interact", "Throw / release", "Draw weapon", "Holster weapon", "Reload ranged weapon", "Break / destruction",
    "Weapon swap", "Guard / parry counter", "Get up from ground", "Dodge roll", "Sprint + slide", "Fall / collapse",
}

CAMERA_VIEWS = {
    "Side view": "side-view orthographic game sprite",
    "Front view": "front-view orthographic game sprite",
    "Three-quarter view": "three-quarter-view game sprite",
    "Top-down view": "top-down game sprite",
    "Keep input view": "same viewpoint and camera angle as the input image",
}

NEGATIVE_PROMPT = (
    "multiple subjects, duplicate object, extra limbs, missing limbs, malformed anatomy, "
    "changing design, changing colors, changing materials, changing identity, cropped silhouette, "
    "camera pan, camera zoom, scene cut, background change, flicker, jitter, blur, low resolution, "
    "text, watermark, logo"
)


ACTION_ALIASES = {
    "Idle": "Idle / subtle motion",
    "Walking": "Walk / crawl",
    "Running": "Run / fast locomotion",
    "Jumping": "Jump / hop",
    "Attack": "Attack / strike",
    "Death": "Fall / collapse",
    "Crouch": "Duck / crouch",
    "Slide": "Slide",
    "Roll": "Roll / tumble",
}


def is_one_shot_action(action: str, custom_prompt: str = "") -> bool:
    """Whether an authored preset or custom instruction should be requested as a one-shot."""
    canonical = ACTION_ALIASES.get(action, action) if "ACTION_ALIASES" in globals() else action
    if canonical in ONE_SHOT_ACTIONS:
        return True
    if canonical == "Custom":
        text = (custom_prompt or "").lower()
        return any(word in text for word in (
            "turn", "rotate", "jump", "hop", "vault", "hurdle", "dodge", "slide", "roll",
            "crouch", "duck", "attack", "strike", "slash", "draw weapon", "holster",
            "fall", "collapse", "climb", "land", "throw", "pick up", "reload", "parry",
        ))
    return False


def build_prompt(
    action: str,
    custom_prompt: str = "",
    subject_type: str = "Humanoid",
    camera_view: str = "Keep input view",
    loop_mode: str = "Loop",
) -> str:
    """Build a subject-aware animation prompt for characters, creatures, plants and props."""
    action = ACTION_ALIASES.get(action, action)
    if subject_type not in SUBJECT_TYPES:
        raise ValueError(f"Unknown subject type: {subject_type}")
    if camera_view not in CAMERA_VIEWS:
        raise ValueError(f"Unknown camera view: {camera_view}")
    if action == "Custom":
        motion = (custom_prompt or "").strip()
        if not motion:
            raise ValueError("Enter a custom animation prompt when using the Custom preset.")
    else:
        motion = (custom_prompt or "").strip() or ACTIONS.get(action, ACTIONS["Idle / subtle motion"])

    if loop_mode == "Loop" and not is_one_shot_action(action, custom_prompt):
        timing = "Create a loopable cycle whose final pose and motion phase approach the starting pose. Avoid a hard stop."
    else:
        timing = "Create a one-shot animation with a clear anticipation, action, follow-through and settled ending pose; do not force a loop."

    framing = (
        f"{CAMERA_VIEWS[camera_view]}, fixed camera, fixed viewpoint, no camera movement, "
        "no zoom, centered composition, entire subject visible, isolated single game asset."
    )
    style = (
        "2D illustrated video-game sprite animation. Preserve the input artwork's rendering style, "
        "silhouette, colors, materials, proportions, and identity. Plain simple background for later cutout. "
        "No scene changes, no extra subjects, smooth continuous motion."
    )
    return " ".join((motion, SUBJECT_TYPES[subject_type], timing, framing, style))
