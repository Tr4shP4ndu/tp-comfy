"""10-game: 2D game sprites. A character → MiniMax H3 first/last-frame video on a magenta backing → every Nth frame,
cut out → a transparent sprite sheet, the frames and a looping preview, plus a second team colour from the same frames.

The recipe (magenta backing, the same picture as first and last frame, every 3rd frame, a blue base colour for teams) is
from Andrew McAlister's article "2D Game Animation with Free, Locally Hosted AI (ComfyUI)" (anj.me, 16 December 2026),
rebuilt in the house layout with fewer, core nodes: one Crop Image to Mask for the whole backing step, BiRefNet for the
cut-out (no pink clean-up branch), premultiplied frames before scaling, and the team colour from core nodes (no LayerStyle)."""
from blocks import (FLUX3_SAMPLER, FLUX3_STEPS, G_FLOW, MATH1, combo, flow_note, flux3_loaders, helper_loader, helper_row, helper_text, house_workflow,
                    library_text, math_sockets, models_hood, prompt_step, str_sockets)
from wf import G_RESULT, WORKFLOWS, hf

H3 = "Comfy-Org/MiniMax-H3"
MAGENTA = "#FF00FF"
I2V = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "first_frame", "type": "IMAGE", "shape": 7},
       {"name": "last_frame", "type": "IMAGE", "shape": 7}]

CHARACTER_IDEA = ("a towering knight in heavy black plate armour with a closed horned helmet, a torn royal blue cape and a blue sash, "
                  "holding a huge jagged black greatsword in both hands with its tip on the ground")
CHARACTER_STYLE = ("Full-body 2D video game character design: {a}. Three-quarter side view facing right, standing in a relaxed ready pose, "
                   "the whole body from head to feet in frame with empty space around it. Clean cel-shaded modern 2D game art: "
                   "thick dark outlines, large flat areas of colour, two-tone hard shading, no gradients, no texture. "
                   "Any team-coloured clothing is pure royal blue (#2050C0), and no other part of the character is blue. "
                   "Plain flat bright magenta (#FF00FF) background, no ground, no shadow, no text, no other objects.")

MOVES = [
    ("Idle", "A seamless idle animation in place: slow rhythmic breathing, the chest and shoulders rising and falling, small shifts of weight "
             "from one leg to the other, one blink, a little secondary movement in the hair, cloth and straps. Both feet stay planted."),
    ("Ready stance", "A combat-ready idle in place: knees bent and weight low, the body bobbing gently up and down on each breath, "
                     "hands held up and ready in front of the chest, eyes fixed forward. Both feet stay planted."),
    ("Walk in place", "A walking cycle in place, as on a treadmill: the legs alternate in steady steps, the arms swing opposite to the legs, "
                      "the body rises a little on each step, the cloth sways. The character does not travel across the frame."),
    ("Run in place", "A running cycle in place, as on a treadmill: long fast strides, knees lifting high, arms pumping opposite to the legs, "
                     "the body leaning slightly forward and bobbing once per step, hair and cloth trailing behind. The character does not travel across the frame."),
    ("Sword strike", "A slow, heavy two-handed sword exercise with the weapon the character is already holding: both hands close on the grip and lift the blade back "
                     "over the shoulder, the hands beside the ear, the weight sinking onto the back foot. Then the character steps forward into a deep lunge and "
                     "lowers the heavy blade in front until it points straight ahead, both arms stretched, and stays in that pose. Hair and cloth follow the body."),
    ("Attack (punch)", "A big, clear punch with the whole body: first the character leans back and pulls the front fist back past the ear, "
                        "then lunges forward onto the front foot and throws the fist straight out to full stretch, the arm completely straight, "
                        "holds that pose for a moment, then pulls back into the starting pose."),
    ("Hit reaction", "The character flinches on their own: the head and upper body jerk backwards, one foot steps back, the knees buckle slightly "
                     "and the arms flail out to the sides, then the character steadies and comes back to the starting pose. Only this one character is in the picture."),
    ("Victory", "A short victory cheer in place: one fist pumps up into the air twice with a big grin, the body bouncing on the toes, "
                "then the arm comes back down to the starting pose."),
    ("Cast a spell", "Casting a spell: both hands draw back to the chest, then push forward with the fingers spread and hold there, "
                     "the cloth billowing slightly, then the arms return to the starting pose."),
]
MOVE = [n for n, _ in MOVES].index("Sword strike")
MOVE_PICKERS = [("MOVE", MOVES, MOVE)]

RULES = ("Full-body 2D cartoon animation of one character, side view, fixed orthographic camera that never moves, pans, zooms or cuts. "
         "The character stays centred at the same size on the same spot. Keep the exact design of the first frame: face, outfit, colours, "
         "proportions and outline thickness. Clean cel-shaded 2D animation with crisp dark outlines and flat colour areas. "
         "The background stays a flat, uniform, unlit bright magenta (#FF00FF) for the whole clip: no magenta or pink on the character, "
         "no rim light, glow, motion blur, ghosting, ground shadow, dust, particles, icons, text, effects or other characters.")
LOOP_RULE = ("The movement is continuous from the first frame to the last, with no pause or hold: the character arrives back in "
             "the exact starting pose only on the very last frame, so the animation loops seamlessly.")
ONCE_RULE = "The movement plays once and ends in a clear, held final pose."
POSE_RULE = "The movement ends exactly in the pose of the last frame, reached only on the very last frame."
ENDINGS = ["Loop (back to the first frame)", "Once (ends where it likes)", "To the KEY POSE", "To the KEY POSE and back"]

CUTOUTS = ["AI cut-out (BiRefNet: soft edges)", "Magenta key (hard edges)"]
TEAM_RED = 0xD83A2C


# ============================================================================
# The models row
# ============================================================================

def game_loaders(g, x, y):
    m = flux3_loaders(g, x, y)
    yy = g.bottom(m) + 80
    unet = g.node("UNETLoader", (x, yy), (440, 90), [("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 first/last-frame to video (int8)",
                  models=hf(H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (x, yy + 140), (440, 110), [("lora_name", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  what="adds the turbo LoRA (FAST: 8 steps)",
                  models=[{"name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "directory": "loras",
                           "url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}])
    clip = g.node("CLIPLoader", (x, yy + 300), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads its text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, yy + 460), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="the video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    bir = g.node("LoadBackgroundRemovalModel", (x, yy + 570), (440, 60), [("bg_removal_name", "birefnet_v2_dis5k_bf16.safetensors")],
                 what="loads BiRefNet v2, the cut-out",
                 models=hf("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"))
    patch = g.node("ModelPatchLoader", (x, yy + 680), (440, 60), [("name", "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors")],
                   what="loads the Fun ControlNet Union (FOLLOW ANIMATION)",
                   models=hf(H3, "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors", "model_patches"))
    g.link(unet, 0, lora, "model")
    m += [unet, lora, clip, vvae, bir, patch, g.set_("H3_CONTROL", patch, 0, (x + 470, yy + 690)), g.set_("H3_BASE", unet, 0, (x + 470, yy + 10)), g.set_("H3_FAST", lora, 0, (x + 470, yy + 150)),
          g.set_("H3_CLIP", clip, 0, (x + 470, yy + 310)), g.set_("H3_VVAE", vvae, 0, (x + 470, yy + 470)),
          g.set_("CUTOUT_MODEL", bir, 0, (x + 470, yy + 580))]
    return m + helper_loader(g, x, g.bottom(m) + 80)


# ============================================================================
# ① Your character → BACKING (the first frame: the character, centred, on magenta)
# ============================================================================

def character_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(
        ("MAKE_CHARACTER", "CHARACTER", "CHARACTER_IDEA", "CHARACTER_STYLE", "CHARACTER_SEED", "MODEL", "CLIP", "VAE", "CUTOUT_MODEL",
         "VIDEO_SIZE", "ROOM", "KEY_POSE"))}
    c1, c2, c3 = x + 270, x + 690, x + 1110
    fmt = g.node("StringFormat", (c1, y0), (380, 150), [("f_string", "{a}")], what="your idea inside the CHARACTER STYLE", sockets=str_sockets(1))
    enc = g.node("CLIPTextEncode", (c1, y0 + 190), (380, 140), [("text", "")], what="reads the character prompt")
    zero = g.node("ConditioningZeroOut", (c1, y0 + 370), (380, 60), [], what="empty negative (CFG 1)")
    latent = g.node("EmptyFlux2LatentImage", (c1, y0 + 470), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="a 1024 × 1024 canvas")
    ks = g.node("KSampler", (c2, y0), (380, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0),
                                                     ("sampler_name", FLUX3_SAMPLER), ("scheduler", "simple"), ("denoise", 1.0)],
                 what=f"draws the character ({FLUX3_STEPS} steps)")
    dec = g.node("VAEDecode", (c2, y0 + 340), (380, 60), [], what="latent → pixels")
    pick = g.node("ComfySwitchNode", (c2, y0 + 440), (380, 100), [("switch", False)], what="MAKE CHARACTER on = the drawn one, off = yours")
    cut = g.node("RemoveBackground", (c3, y0), (380, 90), [("resolution", 1024)], what="finds the character (BiRefNet)")
    crop = g.node("ImageCropToMask", (c3, y0 + 130), (380, 250), [("width", 640), ("height", 640), ("pad_factor", 1.4), ("grow_mask", 0), ("background", MAGENTA)],
                  what="crop to the character, add ROOM, put it on magenta")
    prev = g.node("PreviewImage", (c3, y0 + 420), (380, 420), [], what="the first frame")
    keep = g.node("SaveImage", (c2, y0 + 580), (380, 420), [("filename_prefix", "sprites/first_frame")],
                  what="the first frame: CHARACTER for more moves, or into 2-edit/edit for a KEY POSE")
    kfit = g.node("ImageScale", (c1, y0 + 640), (380, 160), [("upscale_method", "lanczos"), ("width", 640), ("height", 640), ("crop", "center")],
                  what="KEY POSE at VIDEO SIZE (key-pose endings only)")
    g.link(gets["CHARACTER_STYLE"], 0, fmt, "f_string", "STRING")
    g.link(gets["CHARACTER_IDEA"], 0, fmt, "values.a")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(fmt, 0, enc, "text", "STRING")
    g.link(enc, 0, zero, "conditioning")
    g.link(gets["MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(zero, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(gets["CHARACTER_SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    g.link(dec, 0, pick, "on_true")
    g.link(gets["CHARACTER"], 0, pick, "on_false")
    g.link(gets["MAKE_CHARACTER"], 0, pick, "switch", "BOOLEAN")
    g.link(gets["CUTOUT_MODEL"], 0, cut, "bg_removal_model")
    g.link(pick, 0, cut, "image")
    g.link(pick, 0, crop, "images")
    g.link(cut, 0, crop, "masks")
    g.link(gets["VIDEO_SIZE"], 0, crop, "width", "INT")
    g.link(gets["VIDEO_SIZE"], 0, crop, "height", "INT")
    g.link(gets["ROOM"], 0, crop, "pad_factor", "FLOAT")
    g.link(crop, 0, prev, "images")
    g.link(crop, 0, keep, "images")
    g.link(gets["KEY_POSE"], 0, kfit, "image")
    g.link(gets["VIDEO_SIZE"], 0, kfit, "width", "INT")
    g.link(gets["VIDEO_SIZE"], 0, kfit, "height", "INT")
    note = flow_note(g, x, y, c3 + 380 - x, """**MAKE CHARACTER on**: *FLUX 3 Klein* draws one from CHARACTER IDEA, wrapped in **CHARACTER STYLE** (bottom row: full body, side view, cel shading, blue team colour, magenta background). Off: your CHARACTER picture; the FLUX nodes then **don't run** (the *If/Else Switch* is lazy).

Either way, *Remove Background* (BiRefNet) finds the character and *Crop Image to Mask* does the whole backing in one node: crops to the character, adds **ROOM** around it (1.4 = the box is 1.4× the character), puts it on flat magenta and makes it VIDEO SIZE square. Any picture works: a PNG with transparency, a drawing on white, a photo of a figure. The first frame is saved (`sprites/first_frame`): make a **KEY POSE** from it in **2-edit/edit**, so both share the framing. *Upscale Image* sizes the key pose to match.""")
    members = [note, *gets.values(), fmt, enc, zero, latent, ks, dec, pick, keep, kfit, cut, crop, prev, g.set_("BACKING", crop, 0, (c3, y0 + 880)),
               g.set_("KEY_FRAME", kfit, 0, (c1, y0 + 840))]
    g.group(f"{num} Your character on the backing", members, G_FLOW)
    return members


# ============================================================================
# ③ Animate: BACKING + FINAL_PROMPT → FRAMES (MiniMax H3 first/last frame, 24 fps)
# ============================================================================

def animate_step(g, x, y, num):
    y0 = y + 350
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(
        ("BACKING", "KEY_FRAME", "FINAL_PROMPT", "RULES", "ENDING_INDEX", "DURATION", "VIDEO_SIZE", "FAST", "SEED", "H3_BASE", "H3_FAST", "H3_CLIP", "H3_VVAE",
         "FOLLOW_ANIMATION", "ANIMATION", "FOLLOW_STRENGTH", "H3_CONTROL"))}
    c1, c2, c3, cf, c4, c5 = (x + 270 + 420 * i for i in range(6))
    fmts = [g.node("StringFormat", (c1, y0 + k * 190), (380, 150), [("f_string", "{a}\n\n{b} " + rule)], what=f"move + RULES + {name}", sockets=str_sockets(2))
            for k, (rule, name) in enumerate(((LOOP_RULE, "loop"), (ONCE_RULE, "once"), (POSE_RULE, "key pose")))]
    is_loop = g.node("ComfyMathExpression", (c1, y0 + 570), (380, 110), [("expression", "a == 0")], what="ENDING Loop?", sockets=MATH1)
    is_pose = g.node("ComfyMathExpression", (c1, y0 + 720), (380, 110), [("expression", "a >= 2")], what="ENDING a key pose?", sockets=MATH1)
    p_other = g.node("ComfySwitchNode", (c1, y0 + 870), (380, 100), [("switch", False)], what="key pose or once (prompt)")
    p_pick = g.node("ComfySwitchNode", (c1, y0 + 1010), (380, 100), [("switch", True)], what="loop or the other (prompt)")
    sock = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "first_frame", "type": "IMAGE", "shape": 7},
            {"name": "last_frame", "type": "IMAGE", "shape": 7}]
    encs = [g.node("MiniMaxH3ImageToVideo", (c2, y0 + k * 300), (380, 260), [("prompt", ""), ("width", 640), ("height", 640), ("length", 73)],
                   what=what, sockets=sock)
            for k, what in enumerate(("Loop: the picture is first AND last frame", "Once: first frame only", "Key pose: first frame → KEY POSE"))]
    loop, once, pose = encs
    sw = {}
    for k, part in enumerate(("conditioning", "latent")):
        sw[part, "other"] = g.node("ComfySwitchNode", (c3, y0 + k * 280), (380, 100), [("switch", False)], what=f"key pose or once ({part})")
        sw[part, "pick"] = g.node("ComfySwitchNode", (c3, y0 + 140 + k * 280), (380, 100), [("switch", True)], what=f"loop or the other ({part})")
    frames = g.node("ComfyMathExpression", (c3, y0 + 580), (380, 130), [("expression", "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17")],
                    what="frames: 24 fps, in steps of 17", sockets=MATH1)
    st_q = g.node("PrimitiveInt", (c4, y0), (380, 90), [("value", 20), ("control_after_generate", "fixed")], what="steps without FAST")
    st_f = g.node("PrimitiveInt", (c4, y0 + 130), (380, 90), [("value", 8), ("control_after_generate", "fixed")], what="steps with FAST")
    ssw = g.node("ComfySwitchNode", (c4, y0 + 260), (380, 100), [("switch", True)], what="FAST on = 8 steps")
    msw = g.node("ComfySwitchNode", (c4, y0 + 400), (380, 100), [("switch", True)], what="FAST on = the turbo LoRA")
    sched = g.node("BasicScheduler", (c4, y0 + 540), (380, 130), [("scheduler", "simple"), ("steps", 8), ("denoise", 1.0)], what="the noise schedule")
    guide = g.node("BasicGuider", (c4, y0 + 710), (380, 70), [], what="follows the prompt and frames (no CFG)")
    noise = g.node("RandomNoise", (c5, y0), (380, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    sel = g.node("KSamplerSelect", (c5, y0 + 130), (380, 60), [("sampler_name", "res_multistep")], what="res_multistep")
    samp = g.node("SamplerCustomAdvanced", (c5, y0 + 230), (380, 140), [], what="makes the clip")
    vdec = g.node("VAEDecode", (c5, y0 + 410), (380, 60), [], what="the frames")
    shown = g.node("PreviewAny", (c5, y0 + 560), (380, 380), [], what="the whole prompt the model gets")
    # FOLLOW ANIMATION: the pose video → the Fun ControlNet patched onto the model; the clip takes the video's length
    comps = g.node("GetVideoComponents", (cf, y0), (380, 140), [], what="the pose video → frames")
    gfit = g.node("ImageScale", (cf, y0 + 180), (380, 160), [("upscale_method", "lanczos"), ("width", 640), ("height", 640), ("crop", "center")],
                  what="at VIDEO SIZE")
    gsize = g.node("GetImageSize", (cf, y0 + 380), (380, 110), [], what="how many frames")
    glen = g.node("ComfyMathExpression", (cf, y0 + 530), (380, 120), [("expression", "max(5, a - (a - 5) % 17)")], what="on the 17-frame grid",
                  sockets=MATH1)
    gcut = g.node("ImageFromBatch", (cf, y0 + 690), (380, 110), [("batch_index", 0), ("length", 22)], what="the frames the clip uses")
    lsw = g.node("ComfySwitchNode", (cf, y0 + 840), (380, 100), [("switch", False)], what="FOLLOW? the video's length : DURATION's")
    ctrl = g.node("MiniMaxH3FunControlNetApply", (cf, y0 + 980), (380, 200), [("strength", 0.8), ("start_percent", 0.0), ("end_percent", 1.0)],
                  what="the pose video steers the model (FOLLOW STRENGTH)")
    fsw = g.node("ComfySwitchNode", (cf, y0 + 1220), (380, 100), [("switch", False)], what="FOLLOW ANIMATION on = with the ControlNet")
    for f in fmts:
        g.link(gets["FINAL_PROMPT"], 0, f, "values.a")
        g.link(gets["RULES"], 0, f, "values.b")
    g.link(gets["ENDING_INDEX"], 0, is_loop, "values.a", "INT")
    g.link(gets["ENDING_INDEX"], 0, is_pose, "values.a", "INT")
    g.link(fmts[2], 0, p_other, "on_true")
    g.link(fmts[1], 0, p_other, "on_false")
    g.link(is_pose, 2, p_other, "switch", "BOOLEAN")
    g.link(fmts[0], 0, p_pick, "on_true")
    g.link(p_other, 0, p_pick, "on_false")
    g.link(is_loop, 2, p_pick, "switch", "BOOLEAN")
    g.link(p_pick, 0, shown, "source")
    g.link(gets["DURATION"], 0, frames, "values.a", "FLOAT")
    for n in encs:
        g.link(gets["H3_CLIP"], 0, n, "clip")
        g.link(gets["H3_VVAE"], 0, n, "vae")
        g.link(p_pick, 0, n, "prompt", "STRING")
        g.link(gets["VIDEO_SIZE"], 0, n, "width", "INT")
        g.link(gets["VIDEO_SIZE"], 0, n, "height", "INT")
        g.link(lsw, 0, n, "length", "INT")
        g.link(gets["BACKING"], 0, n, "first_frame")
    g.link(gets["BACKING"], 0, loop, "last_frame")
    g.link(gets["KEY_FRAME"], 0, pose, "last_frame")
    for k, part in enumerate(("conditioning", "latent")):
        g.link(pose, k, sw[part, "other"], "on_true")
        g.link(once, k, sw[part, "other"], "on_false")
        g.link(is_pose, 2, sw[part, "other"], "switch", "BOOLEAN")
        g.link(loop, k, sw[part, "pick"], "on_true")
        g.link(sw[part, "other"], 0, sw[part, "pick"], "on_false")
        g.link(is_loop, 2, sw[part, "pick"], "switch", "BOOLEAN")
    g.link(st_q, 0, ssw, "on_false")
    g.link(st_f, 0, ssw, "on_true")
    g.link(gets["FAST"], 0, ssw, "switch", "BOOLEAN")
    g.link(gets["H3_BASE"], 0, msw, "on_false")
    g.link(gets["H3_FAST"], 0, msw, "on_true")
    g.link(gets["FAST"], 0, msw, "switch", "BOOLEAN")
    g.link(gets["ANIMATION"], 0, comps, "video")
    g.link(comps, 0, gfit, "image")
    g.link(gets["VIDEO_SIZE"], 0, gfit, "width", "INT")
    g.link(gets["VIDEO_SIZE"], 0, gfit, "height", "INT")
    g.link(gfit, 0, gsize, "image")
    g.link(gsize, 2, glen, "values.a", "INT")
    g.link(gfit, 0, gcut, "image")
    g.link(glen, 1, gcut, "length", "INT")
    g.link(glen, 1, lsw, "on_true")
    g.link(frames, 1, lsw, "on_false")
    g.link(gets["FOLLOW_ANIMATION"], 0, lsw, "switch", "BOOLEAN")
    g.link(msw, 0, ctrl, "model")
    g.link(gets["H3_CONTROL"], 0, ctrl, "model_patch")
    g.link(gets["H3_VVAE"], 0, ctrl, "vae")
    g.link(gets["FOLLOW_STRENGTH"], 0, ctrl, "strength", "FLOAT")
    g.link(gcut, 0, ctrl, "control_video")
    g.link(ctrl, 0, fsw, "on_true")
    g.link(msw, 0, fsw, "on_false")
    g.link(gets["FOLLOW_ANIMATION"], 0, fsw, "switch", "BOOLEAN")
    g.link(fsw, 0, sched, "model")
    g.link(ssw, 0, sched, "steps", "INT")
    g.link(fsw, 0, guide, "model")
    g.link(sw["conditioning", "pick"], 0, guide, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    for a, b in ((noise, "noise"), (guide, "guider"), (sel, "sampler"), (sched, "sigmas")):
        g.link(a, 0, samp, b)
    g.link(sw["latent", "pick"], 0, samp, "latent_image")
    g.link(samp, 0, vdec, "samples")
    g.link(gets["H3_VVAE"], 0, vdec, "vae")
    note = flow_note(g, x, y, c5 + 380 - x, """**MiniMax H3 first/last frame to video** (ComfyUI's template *MiniMax H3: Image to Video*). **ENDING** picks what it gets:
- **Loop**: the **same picture as the first and the last frame**, so the clip ends where it began (idle, walk, run).
- **Once**: first frame only; the model ends where it likes.
- **To the KEY POSE**: your key pose is the last frame, and the model animates the way there. Big actions (a strike, a jump) need this: from a still picture alone the model either barely moves or adds swooshes and sparks.

*Format Text* adds the **RULES** (bottom row) and the ending's sentence to your move. **DURATION** × 24 fps, on the model's 17-frame grid (3 s = 73 frames). **FAST**: 8-step turbo LoRA, about a minute. The *If/Else Switch* nodes are lazy: only the chosen encoder runs. The model also makes sound; sprites don't need it, so it isn't decoded.

**FOLLOW ANIMATION on**: the pose video (a 3D animation rendered by `tools/rig/render_rig.py`) is scaled to VIDEO SIZE and patched onto the model through the **Fun ControlNet Union**, so the character moves exactly like the skeleton; the clip takes the video's length instead of DURATION. Off, none of it runs.""", h=380)
    members = [note, *gets.values(), *fmts, is_loop, is_pose, p_other, p_pick, *encs, *sw.values(), frames, st_q, st_f, ssw, msw, sched, guide,
               noise, sel, samp, vdec, shown, comps, gfit, gsize, glen, gcut, lsw, ctrl, fsw, g.set_("FRAMES", vdec, 0, (c5, y0 + 1000))]
    g.group(f"{num} Animate (MiniMax H3, first and last frame)", members, G_FLOW)
    return members


# ============================================================================
# ④ Frames → sprites: every Nth frame, cut out, premultiplied → SPRITE_RGB, SPRITE_ALPHA
# ============================================================================

def frames_step(g, x, y, num):
    y0 = y + 350
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("FRAMES", "EVERY_NTH", "ENDING_INDEX", "TRIM_START", "TRIM_END", "CUTOUT_INDEX", "CUTOUT_MODEL"))}
    c1, c2, c3, c4, c5 = (x + 270 + 420 * i for i in range(5))
    nth = g.node("VHS_SelectEveryNthImage", (c1, y0), (380, 110), [("select_every_nth", 3), ("skip_first_images", 0)], what="keeps every Nth frame")
    keep = g.node("ComfyMathExpression", (c1, y0 + 150), (380, 190), [("expression", "a - (b == 0) - c - d")],
                  what="how many stay: minus the trims (and the repeat of the first, Loop)", sockets=math_sockets(4))
    trim = g.node("ImageFromBatch", (c1, y0 + 380), (380, 110), [("batch_index", 0), ("length", 24)], what="from TRIM START, that many")
    is_back = g.node("ComfyMathExpression", (c1, y0 + 530), (380, 110), [("expression", "a == 3")], what="ENDING key pose and back?", sockets=MATH1)
    mid_n = g.node("ComfyMathExpression", (c1, y0 + 680), (380, 110), [("expression", "a - 2")], what="all but the first and last", sockets=MATH1)
    mid = g.node("ImageFromBatch", (c1, y0 + 830), (380, 110), [("batch_index", 1), ("length", 22)], what="the frames in between")
    rev = g.node("ReverseImageBatch", (c1, y0 + 980), (380, 60), [], what="backwards")
    both = g.node("ImageBatch", (c1, y0 + 1080), (380, 80), [], what="out, then back")
    bsw = g.node("ComfySwitchNode", (c1, y0 + 1200), (380, 100), [("switch", False)], what="and back: out and back, else as made")
    ai = g.node("RemoveBackground", (c2, y0), (380, 90), [("resolution", 1024)], what="AI cut-out on every frame (BiRefNet)")
    key = g.node("ColorToMask", (c2, y0 + 130), (380, 220), [("invert", True), ("red", 255), ("green", 0), ("blue", 255), ("threshold", 80), ("per_batch", 16)],
                 what="magenta key: everything not magenta")
    is_ai = g.node("ComfyMathExpression", (c2, y0 + 390), (380, 110), [("expression", "a == 0")], what="is CUTOUT the AI one?", sockets=MATH1)
    msw = g.node("ComfySwitchNode", (c2, y0 + 540), (380, 100), [("switch", True)], what="CUTOUT picks the mask")
    # the pink the backing leaves in hair and fur: min(red, blue) − green, taken out of red and blue
    ch = {k: g.node("ImageToMask", (c2, y0 + 680 + n * 120), (380, 90), [("channel", k)], what=f"the {k} channel") for n, k in enumerate(("red", "green", "blue"))}
    sub = lambda n, what: g.node("MaskComposite", (c2, y0 + 1050 + n * 210), (380, 170), [("x", 0), ("y", 0), ("operation", "subtract")], what=what)
    d_rb, low, pink = sub(0, "red − blue"), sub(1, "red − that = the lower of red and blue"), sub(2, "− green = only the pink")
    r_ok, b_ok = sub(3, "red without the pink"), sub(4, "blue without the pink")
    back = {k: g.node("MaskToImage", (c2, y0 + 2110 + n * 90), (380, 60), [], what=f"{k}, as a picture") for n, k in enumerate(("red", "green", "blue"))}
    clean = g.node("MergeImageChannels", (c2, y0 + 2390), (380, 110), [], what="the frames with no pink in the edges")
    shrink = g.node("GrowMask", (c3, y0), (380, 100), [("expand", -1), ("tapered_corners", True)], what="1 px in: no magenta edge")
    mimg = g.node("MaskToImage", (c3, y0 + 140), (380, 60), [], what="the mask as a picture")
    prem = g.node("ImageBlend", (c3, y0 + 240), (380, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="frames × alpha (premultiply)")
    prev = g.node("PreviewImage", (c3, y0 + 410), (380, 420), [], what="the cut-out frames")
    small = g.node("ImageScale", (c4, y0), (380, 160), [("upscale_method", "area"), ("width", 160), ("height", 160), ("crop", "disabled")],
                   what="motion check: small, so line shimmer averages out")
    n_1 = g.node("ComfyMathExpression", (c4, y0 + 200), (380, 110), [("expression", "a - 1")], what="frames − 1", sockets=MATH1)
    cur = g.node("ImageFromBatch", (c4, y0 + 350), (380, 110), [("batch_index", 1), ("length", 4096)], what="each frame from the 2nd")
    before = g.node("ImageFromBatch", (c4, y0 + 500), (380, 110), [("batch_index", 0), ("length", 24)], what="the frame before it")
    dif = g.node("ImageBlend", (c4, y0 + 650), (380, 130), [("blend_factor", 1.0), ("blend_mode", "difference")], what="what changed since the frame before")
    dr = g.node("ImageToMask", (c4, y0 + 820), (380, 90), [("channel", "red")], what="change in red")
    dg = g.node("ImageToMask", (c4, y0 + 950), (380, 90), [("channel", "green")], what="change in green")
    dsum = g.node("MaskComposite", (c5, y0), (380, 170), [("x", 0), ("y", 0), ("operation", "add")], what="red + green change")
    dcut = g.node("ThresholdMask", (c5, y0 + 210), (380, 90), [("value", 0.12)], what="white = moving")
    dimg = g.node("MaskToImage", (c5, y0 + 340), (380, 60), [], what="as a picture")
    grey = g.node("EmptyImage", (c5 + 420, y0), (380, 150), [("width", 160), ("height", 160), ("batch_size", 1), ("color", 0x505050)], what="grey")
    tile = g.node("ImageBlend", (c5 + 420, y0 + 190), (380, 130), [("blend_factor", 1.0), ("blend_mode", "screen")], what="still = grey (empty cells stay black)")
    strip = g.node("ImageConcatFromBatch", (c5, y0 + 440), (380, 140), [("num_columns", 12), ("match_image_size", False), ("max_resolution", 1920)],
                   what="12 per row, left to right")
    check = g.node("PreviewImage", (c5, y0 + 620), (380, 300), [], what="MOTION CHECK: plain grey tiles at the start / end = the trims")
    g.link(gets["FRAMES"], 0, nth, "images")
    g.link(gets["EVERY_NTH"], 0, nth, "select_every_nth", "INT")
    g.link(nth, 1, keep, "values.a", "INT")
    g.link(gets["ENDING_INDEX"], 0, keep, "values.b", "INT")
    g.link(gets["TRIM_END"], 0, keep, "values.c", "INT")
    g.link(gets["TRIM_START"], 0, keep, "values.d", "INT")
    g.link(nth, 0, trim, "image")
    g.link(gets["TRIM_START"], 0, trim, "batch_index", "INT")
    g.link(keep, 1, trim, "length", "INT")
    g.link(gets["ENDING_INDEX"], 0, is_back, "values.a", "INT")
    g.link(keep, 1, mid_n, "values.a", "INT")
    g.link(trim, 0, mid, "image")
    g.link(mid_n, 1, mid, "length", "INT")
    g.link(mid, 0, rev, "images")
    g.link(trim, 0, both, "image1")
    g.link(rev, 0, both, "image2")
    g.link(both, 0, bsw, "on_true")
    g.link(trim, 0, bsw, "on_false")
    g.link(is_back, 2, bsw, "switch", "BOOLEAN")
    g.link(gets["CUTOUT_MODEL"], 0, ai, "bg_removal_model")
    g.link(bsw, 0, ai, "image")
    g.link(bsw, 0, key, "images")
    g.link(gets["CUTOUT_INDEX"], 0, is_ai, "values.a", "INT")
    g.link(ai, 0, msw, "on_true")
    g.link(key, 0, msw, "on_false")
    g.link(is_ai, 2, msw, "switch", "BOOLEAN")
    g.link(msw, 0, shrink, "mask")
    g.link(shrink, 0, mimg, "mask")
    for n in ch.values():
        g.link(bsw, 0, n, "image")
    for top, bot, node in ((ch["red"], ch["blue"], d_rb), (ch["red"], d_rb, low), (low, ch["green"], pink), (ch["red"], pink, r_ok), (ch["blue"], pink, b_ok)):
        g.link(top, 0, node, "destination")
        g.link(bot, 0, node, "source")
    for k, src in (("red", r_ok), ("green", ch["green"]), ("blue", b_ok)):
        g.link(src, 0, back[k], "mask")
        g.link(back[k], 0, clean, k)
    g.link(clean, 0, prem, "image1")
    g.link(mimg, 0, prem, "image2")
    g.link(prem, 0, prev, "images")
    g.link(nth, 0, small, "image")
    g.link(nth, 1, n_1, "values.a", "INT")
    g.link(small, 0, cur, "image")
    g.link(small, 0, before, "image")
    g.link(n_1, 1, before, "length", "INT")
    g.link(cur, 0, dif, "image1")
    g.link(before, 0, dif, "image2")
    g.link(dif, 0, dr, "image")
    g.link(dif, 0, dg, "image")
    g.link(dr, 0, dsum, "destination")
    g.link(dg, 0, dsum, "source")
    g.link(dsum, 0, dcut, "mask")
    g.link(dcut, 0, dimg, "mask")
    g.link(dimg, 0, tile, "image1")
    g.link(grey, 0, tile, "image2")
    g.link(tile, 0, strip, "images")
    g.link(strip, 0, check, "images")
    note = flow_note(g, x, y, c5 + 380 - x, """*Select Every Nth Image* keeps every **EVERY NTH** frame: 3 of a 24 fps clip = **8 fps**, the classic sprite rate (73 frames → 25). The model does the move in a stretch of the clip and **holds still** before or after it (we measured 0 to 10 still frames at each end): a pause where a loop wraps, a sluggish attack. **TRIM START** and **TRIM END** cut them; with **Loop** the very last frame goes too (it's the first again). **Key pose and back**: the frames in between are added again backwards (*Reverse Image Batch*), so the move returns to the first pose.

**CUTOUT**: *Remove Background* (BiRefNet) on every frame gives soft, clean edges, with no pink fringe; the *magenta key* (*Color To Mask*) is the instant, hard-edged option. *Grow Mask* −1 pulls the edge in a pixel. Flying hair and fur let the backing shine through: whatever is **pink** (red and blue both above green) is taken out of every frame, so no part of the character may be pink or purple. The frames are then **premultiplied** (colour × alpha, *Image Blend* multiply): the magenta behind the edges becomes black, so shrinking can't bleed pink into the outline.

**Motion check** (right): each frame compared with the one before (*Image Blend* difference, small, then *Threshold Mask*), 12 tiles a row. White marks = moving, **plain grey = standing still** (black cells after the last tile are just empty). Plain grey tiles at the start = **TRIM START**; at the end = **TRIM END**.""", h=300)
    members = [note, *gets.values(), nth, keep, trim, is_back, mid_n, mid, rev, both, bsw, ai, key, is_ai, msw, *ch.values(), *back.values(), d_rb, low, pink, r_ok, b_ok, clean, shrink, mimg, prem, prev,
               small, n_1, cur, before, dif, dr, dg, dsum, dcut, dimg, grey, tile, strip, check,
               g.set_("SPRITE_RGB", prem, 0, (c3, y0 + 870)), g.set_("SPRITE_ALPHA", shrink, 0, (c3, y0 + 920))]
    g.group(f"{num} Frames to sprites (every Nth frame, trimmed, cut out)", members, G_FLOW)
    return members


# ============================================================================
# ⑤ Team colour: the blue parts → TEAM COLOUR, shading kept → TEAM_RGB
# ============================================================================

def team_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("SPRITE_RGB", "TEAM_COLOUR"))}
    c1, c2 = x + 270, x + 690
    blue = g.node("ImageToMask", (c1, y0), (380, 90), [("channel", "blue")], what="the blue channel")
    red = g.node("ImageToMask", (c1, y0 + 130), (380, 90), [("channel", "red")], what="the red channel")
    diff = g.node("MaskComposite", (c1, y0 + 260), (380, 170), [("x", 0), ("y", 0), ("operation", "subtract")], what="blue − red: only blue things stay")
    sel = g.node("ThresholdMask", (c1, y0 + 470), (380, 90), [("value", 0.2)], what="the blue parts, hard-edged")
    gray = g.node("MaskToImage", (c2, y0), (380, 60), [], what="the blue channel as grey: the shading")
    tint = g.node("ImageBlend", (c2, y0 + 100), (380, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="shading × TEAM COLOUR")
    comp = g.node("ImageCompositeMasked", (c2, y0 + 270), (380, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="the tinted parts back in")
    prev = g.node("PreviewImage", (c2, y0 + 480), (380, 420), [], what="the team version")
    g.link(gets["SPRITE_RGB"], 0, blue, "image")
    g.link(gets["SPRITE_RGB"], 0, red, "image")
    g.link(blue, 0, diff, "destination")
    g.link(red, 0, diff, "source")
    g.link(diff, 0, sel, "mask")
    g.link(blue, 0, gray, "mask")
    g.link(gray, 0, tint, "image1")
    g.link(gets["TEAM_COLOUR"], 0, tint, "image2")
    g.link(gets["SPRITE_RGB"], 0, comp, "destination")
    g.link(tint, 0, comp, "source")
    g.link(sel, 0, comp, "mask")
    g.link(comp, 0, prev, "images")
    note = flow_note(g, x, y, c2 + 380 - x, """A second team from **the same frames**, so both move identically. The character's team parts are blue (CHARACTER STYLE asks for it).

- **Which pixels**: blue − red (*Mask Composite* subtract) is high only where blue wins, in shadow and highlight alike; skin, leather, gold and black drop out. *Threshold Mask* makes it a clean selection.
- **The new colour**: the blue channel holds the shading (dark, mid, light), so grey from it × **TEAM COLOUR** (*Image Blend* multiply) gives the team colour in the same three tones. *Image Composite Masked* puts it back over the blue parts only.

Core nodes only: no colour-shift node pack needed.""")
    members = [note, *gets.values(), blue, red, diff, sel, gray, tint, comp, prev, g.set_("TEAM_RGB", comp, 0, (c2, y0 + 940))]
    g.group(f"{num} Team colour (the blue parts)", members, G_FLOW)
    return members


# ============================================================================
# ⑥ Result: sheet + frames + looping preview, for both colours; the raw clip
# ============================================================================

def sprite_outputs(g, x, y, rgb, alpha, size, cols, fps, sh, name):
    """One colour's outputs. sh: the shared Gets and maths (PIXEL_ART, COLOURS, k, 1/k, tile, zoom)."""
    p1, p2, p3, p4 = (x - 2080 + 420 * i for i in range(4))
    # --- pixel art (GridLock): shrink + one palette for every frame, then a 1 px outline, then re-indexed for the export.
    #     PIXEL ART off: GridLock gets an 8 px placeholder and exports nothing (an output node always runs).
    blank = g.node("EmptyImage", (p1, y), (380, 130), [("width", 8), ("height", 8), ("batch_size", 1), ("color", 0)], what="PIXEL ART off: an 8 px placeholder")
    solid = g.node("SolidMask", (p1, y + 170), (380, 100), [("value", 0.0), ("width", 8), ("height", 8)], what="its mask")
    ainv0 = g.node("InvertMask", (p1, y + 310), (380, 60), [], what="GridLock wants 1 = transparent")
    pin = g.node("ComfySwitchNode", (p1, y + 410), (380, 100), [("switch", False)], what="PIXEL ART? the frames : the placeholder")
    min_ = g.node("ComfySwitchNode", (p1, y + 550), (380, 100), [("switch", False)], what="PIXEL ART? their alpha : the placeholder's")
    gl_w = [("mode", "pixelize"), ("pixelize_size", 32), ("max_colors", 16), ("bg_remove", "off"), ("manual_pitch", 0.0), ("lock_batch_palette", True),
            ("bg_model", "corner"), ("bg_tolerance", 0.06), ("remove_corner_watermark", False), ("remove_enclosed_holes", False), ("remove_specks_max_px", 0),
            ("speck_mode", "isolated"), ("speck_min_gap_px", 4), ("remove_shadows", False), ("alpha_cutoff", 115)]
    gl1 = g.node("GridLockNormalize", (p2, y), (380, 560), gl_w, what="GridLock: shrinks to SPRITE SIZE, COLOURS colours, one palette for all frames")
    hard = g.node("InvertMask", (p3, y), (380, 60), [], what="the shape (1 = in)")
    grow = g.node("GrowMask", (p3, y + 100), (380, 100), [("expand", 1), ("tapered_corners", True)], what="1 px out: room for the outline")
    himg = g.node("MaskToImage", (p3, y + 240), (380, 60), [], what="the shape as a picture")
    dark = g.node("ImageBlend", (p3, y + 340), (380, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="black outside the shape: the outline")
    ginv = g.node("InvertMask", (p3, y + 510), (380, 60), [], what="shape + outline, 1 = transparent")
    gl2 = g.node("GridLockNormalize", (p4, y), (380, 560), [(k, v) if k not in ("mode", "manual_pitch") else (k, {"mode": "snap", "manual_pitch": 1.0}[k]) for k, v in gl_w],
                 what="GridLock again, pixel for pixel (snap, pitch 1): the outlined frames re-indexed for the export")
    pjoin = g.node("JoinImageWithAlpha", (p4, y + 600), (380, 80), [], what="pixel art RGBA")
    psw = g.node("ComfySwitchNode", (p4, y + 720), (380, 100), [("switch", False)], what="PIXEL ART on: these frames")
    assets = g.node("GridLockSaveAssets", (p4 + 420, y + 600), (380, 300), [("filename_prefix", f"sprites/{name}_pixel/{name}"), ("export_png", False),
                                                                         ("export_gpl", False), ("export_sheet_zip", False)],
                    what="PIXEL ART on: indexed PNGs, the .gpl palette and an Aseprite sheet (zip)")
    # --- the usual path
    inv = g.node("InvertMask", (x - 400, y + 120), (360, 60), [], what="Join wants 1 = transparent")
    join = g.node("JoinImageWithAlpha", (x, y), (360, 80), [], what="colour + alpha = RGBA")
    scale = g.node("ImageScale", (x, y + 120), (360, 160), [("upscale_method", "area"), ("width", 256), ("height", 256), ("crop", "disabled")],
                   what="to SPRITE SIZE (smooth)")
    sheet = g.node("ImageConcatFromBatch", (x, y + 320), (360, 140), [("num_columns", 6), ("match_image_size", False), ("max_resolution", 8192)],
                   what="lays the frames out in COLUMNS")
    save = g.node("SaveImage", (x + 400, y), (800, 560), [("filename_prefix", f"sprites/{name}_sheet")], what=f"the {name} sheet (PNG with transparency)")
    frames = g.node("SaveImage", (x, y + 500), (360, 300), [("filename_prefix", f"sprites/{name}_frames/frame")], what="every frame as its own PNG")
    anim = g.node("SaveAnimatedWEBP", (x + 1240, y), (420, 560), [("filename_prefix", f"sprites/{name}_preview"), ("fps", 8.0), ("lossless", True),
                                                               ("quality", 90), ("method", "default")], what="the loop at sprite speed")
    zoom = g.node("ImageScaleBy", (x + 1700, y), (380, 110), [("upscale_method", "nearest-exact"), ("scale_by", 1.0)], what="small sheets blown up to see the pixels")
    look = g.node("PreviewImage", (x + 1700, y + 150), (420, 420), [], what="the sheet, zoomed (not saved)")
    g.link(alpha, 0, ainv0, "mask")
    g.link(rgb, 0, pin, "on_true")
    g.link(blank, 0, pin, "on_false")
    g.link(ainv0, 0, min_, "on_true")
    g.link(solid, 0, min_, "on_false")
    for sw in (pin, min_):
        g.link(sh["PIXEL_ART"], 0, sw, "switch", "BOOLEAN")
    g.link(pin, 0, gl1, "image")
    g.link(min_, 0, gl1, "mask")
    g.link(size, 0, gl1, "pixelize_size", "INT")
    g.link(sh["COLOURS"], 0, gl1, "max_colors", "INT")
    g.link(gl1, 1, hard, "mask")
    g.link(hard, 0, grow, "mask")
    g.link(hard, 0, himg, "mask")
    g.link(gl1, 0, dark, "image1")
    g.link(himg, 0, dark, "image2")
    g.link(grow, 0, ginv, "mask")
    g.link(dark, 0, gl2, "image")
    g.link(ginv, 0, gl2, "mask")
    g.link(size, 0, gl2, "pixelize_size", "INT")
    g.link(sh["COLOURS+1"], 1, gl2, "max_colors", "INT")
    g.link(gl2, 0, pjoin, "image")
    g.link(gl2, 1, pjoin, "alpha")
    g.link(gl2, 2, assets, "gridlock_bundle")
    for w_ in ("export_png", "export_gpl", "export_sheet_zip"):
        g.link(sh["PIXEL_ART"], 0, assets, w_, "BOOLEAN")
    g.link(rgb, 0, join, "image")
    g.link(alpha, 0, inv, "mask")
    g.link(inv, 0, join, "alpha")
    g.link(join, 0, scale, "image")
    g.link(size, 0, scale, "width", "INT")
    g.link(size, 0, scale, "height", "INT")
    g.link(pjoin, 0, psw, "on_true")
    g.link(scale, 0, psw, "on_false")
    g.link(sh["PIXEL_ART"], 0, psw, "switch", "BOOLEAN")
    g.link(psw, 0, sheet, "images")
    g.link(cols, 0, sheet, "num_columns", "INT")
    g.link(sheet, 0, save, "images")
    g.link(psw, 0, frames, "images")
    g.link(psw, 0, anim, "images")
    g.link(fps, 0, anim, "fps", "FLOAT")
    g.link(sheet, 0, zoom, "image")
    g.link(sh["zoom"], 0, zoom, "scale_by", "FLOAT")
    g.link(zoom, 0, look, "images")
    return [blank, solid, ainv0, pin, min_, gl1, hard, grow, himg, dark, ginv, gl2, pjoin, psw, assets,
            inv, join, scale, sheet, save, frames, anim, zoom, look]


def result_step(g, x, y, num):
    y0 = y + 330
    names = ("SPRITE_RGB", "SPRITE_ALPHA", "TEAM_RGB", "SPRITE_ALPHA", "SPRITE_SIZE", "COLUMNS", "EVERY_NTH", "FRAMES", "PIXEL_ART", "COLOURS", "SPRITE_SIZE")
    gets = [g.get(n, (x, y0 + i * 50)) for i, n in enumerate(names)]
    rgb, alpha, team, alpha2, size, cols, nth, clip, pix, colours, size2 = gets
    fps = g.node("ComfyMathExpression", (x + 270, y0), (360, 110), [("expression", "24 / a")], what="sprite fps = 24 ÷ EVERY NTH", sockets=MATH1)
    plus1 = g.node("ComfyMathExpression", (x + 270, y0 + 150), (360, 110), [("expression", "a + 1")], what="COLOURS + the black outline", sockets=MATH1)
    zoom = g.node("ComfyMathExpression", (x + 270, y0 + 600), (360, 110), [("expression", "max(1, min(8, 256 // a))")], what="preview zoom (whole steps)", sockets=MATH1)
    g.link(nth, 0, fps, "values.a", "INT")
    g.link(size2, 0, zoom, "values.a", "INT")
    g.link(colours, 0, plus1, "values.a", "INT")
    sh = {"PIXEL_ART": pix, "COLOURS": colours, "COLOURS+1": plus1, "zoom": zoom}
    bx = x + 2750
    base = sprite_outputs(g, bx, y0, rgb, alpha, size, cols, fps, sh, "base")
    teamed = sprite_outputs(g, bx, y0 + 880, team, alpha2, size, cols, fps, sh, "team")
    make = g.node("CreateVideo", (x + 270, y0 + 880), (360, 130), [("fps", 24.0)], what="the raw clip, 24 fps")
    vid = g.node("SaveVideo", (x + 270, y0 + 1050), (360, 500), [("filename_prefix", "sprites/clip"), ("format", "auto"), ("format.codec", "auto")],
                 what="the clip on magenta, before cutting")
    g.link(clip, 0, make, "images")
    g.link(make, 0, vid, "video")
    note = flow_note(g, x, y, bx + 2120 - x, """Each colour becomes a **sheet** (PNG with transparency, COLUMNS frames a row), **every frame as a PNG** and a looping **WebP** at sprite speed (24 fps ÷ EVERY NTH), in `output/sprites/`. The raw clip on magenta is saved too.

**PIXEL ART** (left columns): *GridLock* shrinks the frames to SPRITE SIZE (32 or 64) with **COLOURS** colours, **one palette for all frames** (no flicker), picked by eye-like colour distance (brighter, cleaner colours than a plain Quantize), and a hard alpha (a pixel is in or out). A **1-pixel black outline** goes around the shape (*Grow Mask* + 1), then GridLock reads the frames again pixel for pixel to save them as game files in `output/sprites/base_pixel/` and `team_pixel/`: **indexed PNGs**, the **.gpl palette** (Aseprite, Pixelorama, GIMP) and a **sheet zip** with Aseprite's JSON. The zoomed preview on the right shows the pixels; the saved files stay at true size.""", h=300)
    members = gets + [fps, plus1, zoom, *base, *teamed, make, vid, note]
    g.group(f"{num} Result: sheets, frames, loop previews (output/sprites/)", members, G_RESULT)
    return members


# ============================================================================
# The workflow
# ============================================================================

def sprite_animation():
    rows = [
        ("Your character", """**MAKE CHARACTER** off: your **CHARACTER** picture is animated. Any picture of one full-body character works (a transparent PNG, a drawing on white). Paint the parts that change per team in **blue**.

On: **FLUX 3 Klein** draws one from **CHARACTER IDEA** (~25 s), in the game style of **CHARACTER STYLE** (bottom row). **CHARACTER SEED** is fixed so re-runs keep the same character; change it for another.

The sample: the Dragon Hunter of 5-sheets, redrawn as a game character in **2-edit/edit** (Qwen Image 2.1, *Everything new*). MAKE CHARACTER on draws a black knight.""", 1080,
         [("MAKE_CHARACTER", "PrimitiveBoolean", 70, [("value", False)], "on = draw one from the idea", None),
          ("CHARACTER", "LoadImage", 420, [("image", "sprite_hunter.png"), ("upload", "image")], "your character (full body)", None),
          ("CHARACTER_IDEA", "PrimitiveStringMultiline", 180, [("value", CHARACTER_IDEA)], "who to draw (MAKE CHARACTER on)", None),
          ("CHARACTER_SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "fixed")], "another number = another character", None)]),
        ("The move", """**MOVE**: a ready-made movement, written as body mechanics (the words are in **PROMPT LIBRARY**, bottom row).

**MOVE IDEA**: extra words added after it (*tired*, *slower*, *with the left arm*). Empty is fine. A weapon or prop must already be **in the character picture**: one that isn't pops into existence mid-move.

Describe **movement, not actions**: *lowers the heavy blade until it points ahead*, not *slashes*. Actions, and even words like *arc* or *fast swing*, make the model draw swooshes, dust and sparks. **Sword strike** still draws them on some seeds: the sample's SEED 21 is clean, so if you see one, try another. Don't list the effects you don't want either: naming them can bring them in.

**What works from the picture alone** (our tests): Idle, Ready stance, Walk, Run (Loop), Victory and Cast a spell (Once). **Hit reaction** is mild. **Sword strike** and **Attack (punch)** barely move: give them a **KEY POSE** (next rows) or FOLLOW ANIMATION. Never write *as if pushed* or *hit by*: the model draws whoever pushes (we got a giant fist flying in).""", 820,
         [("MOVE", "CustomCombo", 110, combo([n for n, _ in MOVES], MOVE), "adds its words to the prompt", None),
          ("MOVE_IDEA", "PrimitiveStringMultiline", 160, [("value", "")], "extra words for the move (optional)", None)]),
        ("Follow a 3D animation", """**FOLLOW ANIMATION** on: the character moves **exactly like a 3D animation** (a mocap punch, a walk cycle) instead of guessing from the words. Best for attacks, which don't animate well from a picture alone.

1. Render the move: `uv run tools/rig/render_rig.py character.glb Punch_Cross out/punch` (free CC0 moves: Quaternius *Universal Animation Library*; Mixamo files work too). It writes **out/punch.mp4** (the skeleton) and **out/punch_pose.png** (the first pose).
2. Put your character in that pose: **2-edit/edit**, IMAGE = `punch_pose.png`, REFERENCE 1 = your character, REFERENCES *1: this character, in my picture's pose*.
3. Load that picture as **CHARACTER** and the video as **ANIMATION**; keep ROOM and VIDEO SIZE as the script's (1.4, 640). ENDING Loop for loops (walk), Once for the rest. MOVE still describes the move.

**FOLLOW STRENGTH**: 0.8 follows closely; lower lets the model add its own motion. **Try it**: CHARACTER `sprite_hunter_guard.png` (the Hunter put in the guard pose that way), MOVE Attack (punch), ENDING Once, ROOM 1.4.""", 900,
         [("FOLLOW_ANIMATION", "PrimitiveBoolean", 70, [("value", False)], "on = follow the pose video", None),
          ("ANIMATION", "LoadVideo", 420, [("file", "sprite_follow_punch.mp4"), ("upload", "image")], "the pose video (render_rig.py)", None),
          ("FOLLOW_STRENGTH", "PrimitiveFloat", 90, [("value", 0.8)], "how closely it follows", None)]),
        helper_row("Pick a MOVE and it **looks at the character** and writes the full prompt: the design in detail (so the video keeps it), then the movement beat by beat.", default="Off"),
        ("How it ends, and how long", """**ENDING**:
- **Loop**: the character picture is also the **last** frame, so it loops (idle, walk, run, ready stance).
- **Once**: plays once and ends where it likes (a hit, a death).
- **To the KEY POSE**: ends in your **KEY POSE** picture: the way to do a big action (the strike at full stretch). Make the pose in **2-edit/edit** from `sprites/first_frame` (*the same character in a deep lunge, the sword pointing straight ahead, same style, magenta background*).
- **To the KEY POSE and back**: the same, then played backwards to the first pose, so an attack starts and ends at idle.

**TRIM START / TRIM END**: the model does the move in part of the clip and **stands still** before or after it: a pause where a loop wraps, a slow attack. These cut those frames. It changes from take to take (we measured 0 to 10 at each end): **④ → MOTION CHECK** shows it as plain grey tiles. Count them at the start and at the end, type the numbers, run again (only the cheap steps re-run).

**DURATION**: seconds. 3 s at 8 fps = 24 sprite frames (minus the trim). Short moves (a hit) work at 2 s.""", 1100,
         [("ENDING", "CustomCombo", 110, combo(ENDINGS, 3), "loop, once, or to a key pose", [("ENDING", 0), ("ENDING_INDEX", 1)]),
          ("KEY_POSE", "LoadImage", 380, [("image", "sprite_hunter_strike.png"), ("upload", "image")], "the last frame (key-pose endings)", None),
          ("TRIM_START", "PrimitiveInt", 100, [("value", 0), ("control_after_generate", "fixed")], "still frames cut from the start", None),
          ("TRIM_END", "PrimitiveInt", 100, [("value", 3), ("control_after_generate", "fixed")], "still frames cut from the end", None),
          ("DURATION", "PrimitiveFloat", 90, [("value", 2.0)], "seconds", None)]),
        ("Frame and sprites", """**VIDEO SIZE**: the square the model animates. Keep **640**: at 896 the magenta changed colour from frame to frame. **ROOM**: space around the character: 1.4 for idle, walk and run, **2.1** for the sample's sword over the head, so nothing leaves the frame. A KEY POSE must be framed with the same ROOM.

**EVERY NTH**: keep every Nth frame. 3 = 8 fps, 2 = 12 fps (smoother, more frames).

**SPRITE SIZE**: each frame's size in the sheet. **COLUMNS**: frames per row.

**PIXEL ART** on: hard edges, a 1-pixel outline and **COLOURS** colours, one palette for every frame (*GridLock*), plus game files in `output/sprites/base_pixel/`: indexed PNGs, a **.gpl palette** and an **Aseprite sheet** (zip with JSON). Use SPRITE SIZE **32** or **64**, ROOM **1.2** (so the character fills the tile) and EVERY NTH **6** (4 fps: pixel animations have few frames). **32 works; 16 is only a coloured blob**, a start for clean-up by hand (Aseprite).""", 900,
         [("VIDEO_SIZE", "PrimitiveInt", 100, [("value", 640), ("control_after_generate", "fixed")], "the square the model animates", None),
          ("ROOM", "PrimitiveFloat", 90, [("value", 2.1)], "space around the character", None),
          ("EVERY_NTH", "PrimitiveInt", 100, [("value", 3), ("control_after_generate", "fixed")], "3 = 8 fps", None),
          ("SPRITE_SIZE", "PrimitiveInt", 100, [("value", 256), ("control_after_generate", "fixed")], "pixels per frame", None),
          ("COLUMNS", "PrimitiveInt", 100, [("value", 6), ("control_after_generate", "fixed")], "frames per row", None),
          ("PIXEL_ART", "PrimitiveBoolean", 70, [("value", False)], "hard pixels, outline, few colours", None),
          ("COLOURS", "PrimitiveInt", 100, [("value", 16), ("control_after_generate", "fixed")], "pixel art palette size", None)]),
        ("Cut-out and team colour", """**CUTOUT**: **AI cut-out** (BiRefNet) gives soft, clean edges on any frame. **Magenta key** is instant with hard pixel edges, but can leave a pink rim where the model blurred the outline.

**TEAM COLOUR**: click the colour. The character's **blue** parts become this colour in the second sheet, with the same shading, on the very same frames.""", 360,
         [("CUTOUT", "CustomCombo", 110, combo(CUTOUTS, 0), "how the background goes", [("CUTOUT", 0), ("CUTOUT_INDEX", 1)]),
          ("TEAM_COLOUR", "EmptyImage", 150, [("width", 64), ("height", 64), ("batch_size", 1), ("color", TEAM_RED)], "the second team's colour", None)]),
        ("Quality and take", """**FAST** (on): the 8-step turbo LoRA, about 2 minutes. Off: 20 steps, ~5 minutes, a little richer.

**SEED**: another take of the same move. Takes differ a lot: change the number, run two or three and keep the best.""", 300,
         [("FAST", "PrimitiveBoolean", 70, [("value", True)], "on = 8-step turbo LoRA", None),
          ("SEED", "PrimitiveInt", 100, [("value", 21), ("control_after_generate", "fixed")], "same number = same take", None)]),
    ]
    texts = [("HELPER_INSTRUCTIONS", helper_text("sprite_helper"), "HELPER INSTRUCTIONS: what the prompt helper is told (Local and Qwen)"),
             ("PROMPT_LIBRARY", library_text(MOVE_PICKERS), "PROMPT LIBRARY: one line per move, MOVE · Name:: words"),
             ("RULES", RULES, "RULES: added to every move (camera, background, style)"),
             ("CHARACTER_STYLE", CHARACTER_STYLE, "CHARACTER STYLE: the game look of a drawn character ({a} = CHARACTER IDEA)")]
    return house_workflow(
        rows, models_hood(game_loaders, texts),
        [character_step,
         lambda g, x, y, n: prompt_step(g, x, y, pickers=["MOVE"], title=f"{n} Write the move", canvas=False, prompt="MOVE_IDEA",
                                        what_for="the animation", image="BACKING"),
         animate_step, frames_step, team_step, result_step],
        """# Sprite animation · a character to a game sprite sheet

One character picture becomes an **animated sprite**: a transparent sprite sheet, every frame as a PNG and a looping preview, in two team colours. Idle, walk, run, a sword strike, a punch, a hit, victory, a spell: pick a MOVE. The sample: the Dragon Hunter's sword strike, there and back.

## Read it left to right
1. **CONTROL PANEL**: your CHARACTER (or MAKE CHARACTER from an idea), the MOVE, the ENDING (loop, once, or to a KEY POSE) and DURATION, sprite size and frame rate, the cut-out and TEAM COLOUR.
2. **① Your character on the backing**: cropped, given room, put on flat magenta → **② Write the move** → **③ Animate** (MiniMax H3, ~2 min) → **④ Frames to sprites** (every 3rd frame, cut out) → **⑤ Team colour** → **⑥ Result** in `output/sprites/`.

## Why magenta, why first = last frame
Video models handle transparency badly, so the character is animated on a colour that appears nowhere on it (a green screen, in magenta) and cut out afterwards. Giving the model the same picture as the first **and** last frame makes the clip end where it began: a seamless loop.""",
        built="""## How this was built

The recipe is Andrew McAlister's (*2D Game Animation with Free, Locally Hosted AI (ComfyUI)*, anj.me, December 2026): magenta backing, the same picture as first and last frame, MiniMax H3, every 3rd frame, a blue base colour for teams. His workflow has 50 nodes and three node packs; rebuilt here with:

- **One node for the backing**: *Crop Image to Mask* replaces nine (scale, resize, mask, invert, canvas, composite…), and BiRefNet in front of it means any picture works, not only a transparent PNG.
- **BiRefNet cut-out** per frame instead of a magenta key plus a pink clean-up branch (the key stays as an option).
- **Premultiplied frames** before shrinking, so no pink rim, and **pink taken out of the edges** (flying hair and fur let the backing shine through).
- **Team colour from core nodes** (blue − red selection, blue-channel shading × colour) instead of the LayerStyle pack.
- **Key-pose endings** (our addition): MiniMax barely animates big actions from one picture, so a pose drawn in Edit becomes the last frame; *Reverse Image Batch* plays it back to idle.
- **A motion check and two trims**: the model moves in part of the clip and stands still the rest; the check shows where, the trims cut it.
- **PIXEL ART with GridLock** (rt030627-rgb/gridlock-, MIT): its palette keeps skin and highlights brighter than *Quantize*, one palette for all frames; our 1-pixel outline goes on after, then GridLock re-indexes the frames pixel for pixel (snap, pitch 1) and exports indexed PNGs, the .gpl palette and an Aseprite sheet.
- **The int8 text model** instead of NVFP4 (that one needs an RTX 50), a looping WebP preview, the frames as files, and the house prompt helper.

**Try this**: MAKE CHARACTER with your own idea; MOVE Run in place with EVERY NTH 2; MOVE Idle, ENDING Loop, ROOM 1.4, DURATION 3; PIXEL ART with SPRITE SIZE 64 and EVERY NTH 4; CUTOUT Magenta key for crisp pixel edges.""",
        license_="MiniMax H3 model license (revenue cap: read it before selling a game with these sprites). FLUX 3 [klein] licence for drawn characters. BiRefNet v2: Meta DINOv3 licence. GridLock nodes: MIT.")


def build():
    return [(WORKFLOWS / "10-game/sprite-animation/Sprite animation (MiniMax H3).json", sprite_animation())]
