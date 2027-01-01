"""4-video/ripple-edit, in the house layout: edit one frame of a shot (with Ideogram 4.6 from an instruction, or in any image
editor) and MiniMax H3 carries the edit through every frame, keeping the motion, timing and camera.

After WepeNerd's H3 Ripple workflow (ComfyUI-WepeNerd, MIT): Ripple Clip → Ripple Apply → H3 FL2VA with the Pika H3 Flex and
H3 Ripple LoRAs (6 steps, LCM, simple, CFG 1) → Ripple Output. Added: the anchor frame edited in the workflow by Ideogram 4.6 +
Snapback (2-edit/edit), the prompt helper and presets.

Tested on the 3090 on 2026-12-23 with ActionVFX practice footage (a hair whip on green, 8.45-16.45 s, 192 frames, 0.5 MP):
one anchor (frame 8) turned into a blue-hour sea cliff carried cleanly through the whole shot (~70 s for the edit, ~290 s for
the video); a second anchor edited separately showed a different cliff and the background changed layout half-way."""
import json

from blocks import G_FLOW, MATH1, body_step, combo, flow_note, helper_row, helper_text, house_workflow, library_text, models_hood, prompt_step, qwen_loader
from specs.models import ideogram_loaders
from wf import G_RESULT, WORKFLOWS, hf

H3 = "Comfy-Org/MiniMax-H3"
EDIT_WITH = ["Ideogram 4.6 (from the INSTRUCTION)", "My own edit (upload it on the card)"]
FILE = "Ripple edit (MiniMax H3, Ideogram 4.6).json"
RIPPLE_PROMPT = ("Edit propagation: each edited frame shows exactly how that moment of the video should look after the edit. Apply the same "
                 "changes to every frame of the clip, before, between and after the edited frames, so the edit stays consistent through the "
                 "whole video. Keep the guide video's motion, timing, camera movement, composition and all unedited content unchanged.")
KEEP_HER = "Remove the red tracking crosses. Keep her, every strand of her hair, her jacket and the light on her exactly as they are."
PRESETS = [
    ("Your own instruction only", ""),
    ("New background: sea cliff at blue hour", "Replace the green screen behind her with a windswept sea cliff at blue hour: a wide stormy sky of dark slate clouds "
     "with a thin band of fading orange light low on the horizon, the grey sea far below, dark wet rock and tall grass bending in the wind at the cliff edge, "
     "softly out of focus as with an 85mm lens. " + KEEP_HER),
    ("New background: rooftop at night in the rain", "Replace the green screen behind her with a city rooftop at night in the rain: wet concrete, a rusty "
     "railing, the lit windows and blurred neon signs of old apartment blocks far behind, rain falling through the light, softly out of focus as with an "
     "85mm lens. " + KEEP_HER),
    ("New background: misty pine forest", "Replace the green screen behind her with a misty pine forest at dawn: tall dark trunks fading into pale fog, "
     "ferns and wet moss low down, cold soft light, softly out of focus as with an 85mm lens. " + KEEP_HER),
    ("Hair: copper red", "Change her hair colour to a deep copper red, every curl and strand kept in exactly the same shape and place. Keep her face, her "
     "jacket, the light and everything else exactly as it is."),
    ("Jacket: mustard wool coat", "Change her dark jacket to a mustard-yellow wool coat with a wide collar, the same fit, folds and movement. Keep her face, "
     "her hair, the light and everything else exactly as it is."),
]
PICKERS = [("PRESET", PRESETS, 0)]


def switch(g, pos, what, on_true, on_false, when, slot_t=0, slot_f=0, when_slot=0, w=360):
    s = g.node("ComfySwitchNode", pos, (w, 100), [("switch", False)], what=what)
    g.link(on_true, slot_t, s, "on_true")
    g.link(on_false, slot_f, s, "on_false")
    g.link(when, when_slot, s, "switch", "BOOLEAN")
    return s


def loaders(g, x, y):
    m = ideogram_loaders(g, x, y)                    # MODEL, CLIP, VAE, HELPER_CLIP (Magic Prompt)
    m += qwen_loader(g, x, g.bottom(m) + 80)         # QWEN_HELPER_CLIP
    hy = g.bottom(m) + 120
    unet = g.node("UNETLoader", (x, hy), (440, 90), [("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 FL2VA (int8: bf16 is 40 GB, beyond a 24 GB card)",
                  models=hf(H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    flex = g.node("LoraLoaderModelOnly", (x, hy + 140), (440, 90), [("lora_name", "pika_h3_flex_fl2va_v1_bf16.safetensors"), ("strength_model", 1.0)],
                  what="Pika H3 Flex LoRA: 6 steps", models=hf(H3, "loras/pika_h3_flex_fl2va_v1_bf16.safetensors", "loras"))
    rip = g.node("LoraLoaderModelOnly", (x, hy + 280), (440, 90), [("lora_name", "minimax_H3_Ripple-v1.safetensors"), ("strength_model", 1.0)],
                 what="H3 Ripple LoRA: carries the edited frame through the shot", models=hf("WepeNerd/H3_Ripple", "minimax_H3_Ripple-v1.safetensors", "loras"))
    attn = g.node("ModelAttentionBackend", (x, hy + 420), (440, 80), [("attention", "comfy kitchen attention")], what="faster attention (as the original)")
    clip = g.node("CLIPLoader", (x, hy + 540), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads H3's text encoder (Qwen3-VL 32B, int8; the original's FP4 needs a newer GPU)",
                  models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, hy + 690), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="loads H3's video VAE",
                 models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    g.link(unet, 0, flex, "model")
    g.link(flex, 0, rip, "model")
    g.link(rip, 0, attn, "model")
    return m + [unet, flex, rip, attn, clip, vae, g.set_("H3_MODEL", attn, 0, (x + 470, hy + 430)), g.set_("H3_CLIP", clip, 0, (x + 470, hy + 550)),
                g.set_("H3_VAE", vae, 0, (x + 470, hy + 700))]


# ① The frame to edit: Ripple's anchor 1 at 2 MP for Ideogram

def prepare(g, x, y0, gets):
    scale = g.node("ImageScaleToTotalPixels", (x, y0), (370, 160), [("upscale_method", "lanczos"), ("megapixels", 2.0), ("resolution_steps", 32)],
                   what="the anchor frame → 2 MP, sides × 32 (Ideogram's size)")
    g.link(gets["ANCHOR"], 0, scale, "image")
    size = g.node("GetImageSize", (x, y0 + 200), (370, 90), [], what="its width and height")
    g.link(scale, 0, size, "image")
    ideo = g.node("ComfyMathExpression", (x, y0 + 330), (370, 110), [("expression", "a == 0")], what="EDIT WITH Ideogram?", sockets=MATH1)
    g.link(gets["EDIT_WITH"], 0, ideo, "values.a", "INT")
    prev = g.node("PreviewImage", (x + 410, y0), (520, 340), [], what="the frame to edit (anchor 1)")
    g.link(gets["ANCHOR"], 0, prev, "images")
    return [scale, size, ideo, prev, g.set_("PICTURE", scale, 0, (x, y0 + 480)), g.set_("SEEN", scale, 0, (x, y0 + 530)),
            g.set_("WIDTH", size, 0, (x, y0 + 580)), g.set_("HEIGHT", size, 1, (x, y0 + 630)), g.set_("IS_IDEOGRAM", ideo, 2, (x, y0 + 680))]


prepare_step = body_step("The frame to edit", """*H3 Ripple Clip* (in the panel) cuts the shot and hands over the frame at **marker 1**. It is scaled to 2 MP for Ideogram (the video itself is made at the clip's own **megapixels**; Ripple scales the edit back).""",
                         ["ANCHOR", "EDIT_WITH"], prepare, h=170)


# ② The instruction (Ideogram only)

def magic_local(g, x, y, gets, text, canvas):
    """PROMPT HELPER = Local: Ideogram's Magic Prompt looks at the frame and writes the JSON edit caption."""
    got = {n: g.get(n, (x, y + i * 50)) for i, n in enumerate(("PICTURE", "SEED"))}
    n = g.node("Ideogram46MagicPrompt", (x + 260, y), (420, 380),
               [("prompt", ""), ("seed", 42), ("control_after_generate", "fixed"), ("max_length", 8192), ("temperature", 0.7), ("top_k", 20), ("top_p", 0.8)],
               what="Local: Ideogram's Magic Prompt looks at the frame", sockets=[{"name": "clip", "type": "CLIP"},
                                                                                   {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"},
                                                                                   {"name": "images.image2", "type": "IMAGE", "shape": 7, "label": "image2"}])
    g.link(gets["HELPER_CLIP"], 0, n, "clip")
    g.link(text, 0, n, "prompt", "STRING")
    g.link(got["SEED"], 0, n, "seed", "INT")
    g.link(got["PICTURE"], 0, n, "images.image1")
    return [*got.values(), n], n


def instruction_step(g, x, y, num):
    return prompt_step(g, x, y, pickers=["PRESET"], title=f"{num} Write the edit (Ideogram)", image="SEEN", canvas=False, prompt="INSTRUCTION",
                       out="FINAL_INSTRUCTION", what_for="the edit", local=magic_local,
                       local_note="*Ideogram 4.6 Magic Prompt* looks at the frame and writes the JSON edit caption Ideogram was trained on")


# ③ Edit the frame: Ideogram 4.6 + Snapback

def edit(g, x, y0, gets):
    enc = g.node("CLIPTextEncode", (x, y0), (370, 160), [("text", "")], what="reads the caption (no LoRA)")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_INSTRUCTION"], 0, enc, "text", "STRING")
    ref = g.node("ReferenceMultiLatent", (x, y0 + 200), (370, 200), [("resolution", "keep resolution")], what="the frame as the picture to change",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                          {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                          {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    g.link(enc, 0, ref, "positive")
    g.link(gets["VAE"], 0, ref, "vae")
    g.link(gets["PICTURE"], 0, ref, "images.image0")
    cx = x + 410
    sched = g.node("Ideogram4Scheduler", (cx, y0), (360, 210), [("steps", 12), ("width", 1024), ("height", 1024), ("mu", 1.25), ("std", 2.25), ("alpha", 0.25)],
                   what="Ideogram 4.6's 12-step schedule")
    g.link(gets["WIDTH"], 0, sched, "width", "INT")
    g.link(gets["HEIGHT"], 0, sched, "height", "INT")
    noise = g.node("RandomNoise", (cx, y0 + 250), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    guider = g.node("BasicGuider", (cx, y0 + 380), (360, 70), [], what="follows the caption and the frame")
    g.link(gets["MODEL"], 0, guider, "model")
    g.link(ref, 0, guider, "conditioning")
    sampler = g.node("KSamplerSelect", (cx, y0 + 490), (360, 60), [("sampler_name", "euler")], what="euler")
    dx = cx + 400
    sca = g.node("SamplerCustomAdvanced", (dx, y0), (360, 140), [], what="draws it (12 steps)")
    for a, b in ((noise, "noise"), (guider, "guider"), (sampler, "sampler"), (sched, "sigmas")):
        g.link(a, 0, sca, b)
    g.link(ref, 2, sca, "latent_image")
    dec = g.node("VAEDecode", (dx, y0 + 180), (360, 60), [], what="latent → pixels")
    g.link(sca, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    snap = g.node("Ideogram46Snapback", (dx, y0 + 280), (360, 230), [("change_threshold", 15.0), ("blur", 8.0), ("feather", 60.0), ("shade_match", True)],
                  what="Snapback: the original pixels back wherever nothing changed",
                  sockets=[{"name": "image", "type": "IMAGE"}, {"name": "reference", "type": "IMAGE"}, {"name": "mask", "type": "MASK", "shape": 7}])
    g.link(dec, 0, snap, "image")
    g.link(gets["PICTURE"], 0, snap, "reference")
    shown = switch(g, (dx + 400, y0), "EDIT WITH Ideogram? the edit : the frame (Ideogram stays off)", snap, gets["PICTURE"], gets["IS_IDEOGRAM"], w=420)
    cmp_ = g.node("ImageCompare", (dx + 400, y0 + 140), (620, 420), [], what="the frame before / after (drag)")
    g.link(gets["PICTURE"], 0, cmp_, "image_a")
    g.link(shown, 0, cmp_, "image_b")
    return [enc, ref, sched, noise, guider, sampler, sca, dec, snap, shown, cmp_, g.set_("EDITED", snap, 0, (dx, y0 + 550))]


edit_step = body_step("Edit the frame (Ideogram 4.6)", """*Ideogram 4.6* changes the frame as the caption says (12 steps, about a minute); *Snapback* puts the original pixels back wherever it changed nothing, so the person and the hair stay exactly as filmed: only what the edit really touched reaches H3. Look at the before/after: **what this frame shows is what the whole shot becomes**.""",
                      ["FINAL_INSTRUCTION", "PICTURE", "WIDTH", "HEIGHT", "SEED", "IS_IDEOGRAM", "MODEL", "CLIP", "VAE"], edit, h=200)


# ④ Carry it through the shot: MiniMax H3 + Ripple

def carry(g, x, y0, gets):
    applies = []
    for k, what in enumerate(("with the Ideogram edit as anchor 1", "with the edits uploaded on the cards")):
        a = g.node("WN_RippleApply", (x, y0 + k * 330), (400, 290), [("prompt", RIPPLE_PROMPT)], what=f"Ripple Apply: the shot as a guide, {what}",
                   sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "ripple", "type": "WN_RIPPLE"},
                            {"name": "edited_images", "type": "IMAGE", "shape": 7}, {"name": "edited_anchor_1", "type": "IMAGE", "shape": 7},
                            {"name": "edited_anchor_2", "type": "IMAGE", "shape": 7}])
        g.link(gets["H3_CLIP"], 0, a, "clip")
        g.link(gets["H3_VAE"], 0, a, "vae")
        g.link(gets["RIPPLE"], 0, a, "ripple")
        applies.append(a)
    g.link(gets["EDITED"], 0, applies[0], "edited_anchor_1")
    cx = x + 440
    pos = switch(g, (cx, y0), "EDIT WITH Ideogram? : the cards (prompt)", applies[0], applies[1], gets["IS_IDEOGRAM"], w=380)
    lat = switch(g, (cx, y0 + 140), "EDIT WITH Ideogram? : the cards (latent)", applies[0], applies[1], gets["IS_IDEOGRAM"], slot_t=1, slot_f=1, w=380)
    noise = g.node("RandomNoise", (cx, y0 + 280), (380, 90), [("noise_seed", 123456), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    sampler = g.node("KSamplerSelect", (cx, y0 + 410), (380, 60), [("sampler_name", "lcm")], what="LCM")
    sched = g.node("BasicScheduler", (cx, y0 + 510), (380, 110), [("scheduler", "simple"), ("steps", 6), ("denoise", 1.0)], what="6 steps (Pika H3 Flex)")
    g.link(gets["H3_MODEL"], 0, sched, "model")
    guider = g.node("BasicGuider", (cx, y0 + 660), (380, 70), [], what="CFG 1, no negative")
    g.link(gets["H3_MODEL"], 0, guider, "model")
    g.link(pos, 0, guider, "conditioning")
    dx = cx + 420
    sca = g.node("SamplerCustomAdvanced", (dx, y0), (380, 140), [], what="H3 makes the shot (about 5 min for 8 s at 0.5 MP)")
    g.link(noise, 0, sca, "noise")
    g.link(guider, 0, sca, "guider")
    g.link(sampler, 0, sca, "sampler")
    g.link(sched, 0, sca, "sigmas")
    g.link(lat, 0, sca, "latent_image")
    dec = g.node("VAEDecode", (dx, y0 + 180), (380, 60), [], what="latent → frames")
    g.link(sca, 0, dec, "samples")
    g.link(gets["H3_VAE"], 0, dec, "vae")
    return [*applies, pos, lat, noise, sampler, sched, guider, sca, dec, g.set_("FRAMES", dec, 0, (dx, y0 + 280))]


carry_step = body_step("Carry it through the shot (MiniMax H3)", """*Ripple Apply* gives H3 the whole shot as a guide and the edited frame at its marker; H3 with the *H3 Ripple* LoRA redraws every frame so the edit holds **before and after** the marker while the motion, timing and camera stay. 6 steps with *Pika H3 Flex*. **EDIT WITH** picks which Apply runs: the Ideogram edit, or the edits you uploaded on the cards (then nothing of Ideogram loads).""",
                       ["RIPPLE", "EDITED", "IS_IDEOGRAM", "SEED", "H3_MODEL", "H3_CLIP", "H3_VAE"], carry, h=200)


def result_step(g, x, y, num):
    gets = [g.get("FRAMES", (x, 270)), g.get("RIPPLE", (x, 320))]
    out = g.node("WN_RippleOutput", (x + 270, 270), (420, 200), [("save", "shot + comparison"), ("filename_prefix", "ripple-edit/edit"), ("show_anchor_markers", False)],
                 what="removes Ripple's padding; saves the shot and a before | after to output/ripple-edit/")
    g.link(gets[0], 0, out, "images")
    g.link(gets[1], 0, out, "ripple")
    view = g.node("WN_SaveVideo", (x + 730, 270), (900, 560), [("fps", 24.0), ("filename_prefix", "ripple-edit/preview"), ("format", "MP4 · H.264"), ("crf", 15),
                                                               ("pingpong", False), ("save_output", False)], what="plays the before | after here")
    g.link(out, 3, view, "images")
    note = flow_note(g, x, 0, 1360, """Saved in **output/ripple-edit/**: the shot, and a **before | after** side by side (played below). The video has the clip's **megapixels** (0.5 MP ≈ 970 × 510 for a 2K plate); for delivery, upscale it in **7-finish**.""", h=220)
    members = [note, *gets, out, view]
    g.group(f"{num} Result", members, G_RESULT)
    return members


def ripple_workflow():
    markers = json.dumps([{"id": 1, "frame": 8, "edited": "", "edited_at": None}], separators=(",", ":"))
    rows = [
        ("The shot", """**SHOT** (*H3 Ripple Clip*): pick the video, then on its timeline:
- drag the **blue window** to the part to make (lengths of 17k + 5 frames at 24 fps; 192 frames = 8 s here),
- move **marker 1** to a frame that shows clearly what you want to change: the edit is made **on that frame**,
- **megapixels**: 0.5 is about 5 minutes for 8 s on a 3090; 1.0 is sharper and much slower,
- **crop** (preview it) to cut away a studio edge.

The example: ActionVFX's free green-screen practice plate, a hair whip from 8.45 s, the right 2.5% cropped (a studio wall at the edge).""", 1320,
         [("SHOT", "WN_RippleClip", 1150, [("video", "ripple_hair_whip.mov"), ("duration", 8.0), ("megapixels", 0.5), ("window_start", 0), ("markers", markers),
                                            ("crop", "[0,0,0.975,1]"), ("allow_upscale", False), ("resize_method", "lanczos"), ("output_width", 0), ("output_height", 0)],
           "the video, its window, marker 1 and the crop", [("RIPPLE", 1), ("ANCHOR", 4)])]),
        ("The edit", """**EDIT WITH**:
- **Ideogram 4.6**: the frame at marker 1 is changed by your **INSTRUCTION** (and PRESET) right here; look at its before/after in ③.
- **My own edit**: download the frame from its card on SHOT, change it in any editor (Photoshop, Krita, 2-edit/edit), and drop it back on the card.

**A big change to the whole frame** (a bombed street, winter, night): make the frame in **2-edit/edit** with **Qwen Image 2.1**, KEEP *Everything new*, and use *My own edit*. Ideogram is careful and changes too little. Put marker 1 in the **middle** of the shot, on a frame that shows as much of the place as possible.

**INSTRUCTION**: what to change in that frame, and what to keep. **One marker is best**: a second marker needs an edit showing exactly the same change (the same place, the same colour), or the shot drifts between the two.""", 760,
         [("EDIT_WITH", "CustomCombo", 110, combo(EDIT_WITH, 0), "Ideogram here, or your own edit on the card", [("EDIT_WITH", 1)]),
          ("INSTRUCTION", "PrimitiveStringMultiline", 200, [("value", "")], "what to change in the frame (Ideogram)", None),
          ("PRESET", "CustomCombo", 110, combo([n for n, _ in PRESETS], 1), "a ready-made edit", None)]),
        helper_row("For Ideogram, **Local** is **Ideogram's own Magic Prompt**: it looks at the frame and writes the edit caption Ideogram was trained on.", "Local"),
        ("Seed", """**SEED**: the Ideogram edit and H3's video. Same number = same result; change it for another take of the edit (check ③ before the 5-minute video).""", 300,
         [("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "fixed")], "same number = same result", None)])]
    return house_workflow(
        rows,
        models_hood(loaders, texts=[
            ("HELPER_INSTRUCTIONS", helper_text("ideogram_edit_helper"), "HELPER INSTRUCTIONS: what the Qwen helper is told (the JSON edit caption)"),
            ("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per preset, PRESET · Name:: the words")]),
        [prepare_step, instruction_step, edit_step, carry_step, result_step],
        """# Ripple edit · MiniMax H3 + Ideogram 4.6

Change **one frame** of a shot and the whole shot follows: a new background behind a green-screen performance, another hair colour, another coat. **MiniMax H3** with the *H3 Ripple* LoRA carries the edit **before and after** that frame and keeps the motion, the timing and the camera. The frame is edited right here by **Ideogram 4.6** from a sentence (with Snapback, so only what you asked for changes), or by you in any image editor.

**Why it matters for green screen:** curly hair flying across green is one of the hardest things to key. Ripple doesn't key: it redraws the shot with the new background behind every strand.

The example: ActionVFX's free practice plate of a hair whip on green, turned into a windswept sea cliff at blue hour. About **1 minute** for the frame, **5 minutes** for the 8-second shot on a 3090.

## Read it left to right
1. **CONTROL PANEL**: the shot (window, marker, crop), the edit, the helper, the seed.
2. **① The frame to edit** → **② Write the edit** → **③ Edit the frame** (check its before/after) → **④ Carry it through the shot** → **⑤ Result** (`output/ripple-edit/`), with before | after.

## Work in two passes
Ideogram's edit is cached: change the INSTRUCTION or SEED until ③ looks right, then let H3 make the shot. Changing only the marker or the window redoes everything after ①.""",
        next_note="""## Next →

- **Upscale and finish the shot**: **7-finish** (lens, film grain).
- **Key it instead** (when you need the plate itself): **6-mattes**.
- **Edit a still the same way**: **2-edit/edit**.""",
        built="""## How this was built

From WepeNerd's *H3 Ripple* workflow (ComfyUI-WepeNerd, MIT), same settings: *Ripple Clip* → *Ripple Apply* (its propagation prompt unchanged) → H3 FL2VA + Pika H3 Flex + H3 Ripple LoRA → *Model Attention Backend* → 6 steps, LCM, simple, CFG 1 → *Ripple Output*.

Changed: the H3 text encoder and VAE in **int8** (the original's FP4 encoder needs a newer GPU than a 3090). Added: the frame edited **in the workflow** by Ideogram 4.6 + Snapback (their *Local Editor* variant uses Qwen Image 2.1), the helper, presets, and a switch for your own edits.

**Tested**: one anchor carried a background cleanly through 192 frames; two anchors edited separately showed two different cliffs and the background changed layout half-way. With one marker, H3 invents the rest of the place as the camera turns.

**Try this**: PRESET *Hair: copper red* (a hard test: the hair moves fast); *Rooftop at night in the rain*; marker 1 on the turn to camera instead of the whip.""",
        license_="MiniMax H3 Community License (H3, Pika H3 Flex); H3 Ripple LoRA: no licence stated on its model page; Ideogram 4.6 Non-Commercial License; "
                 "Apache 2.0 (Qwen); WepeNerd nodes: MIT. The example plate: ActionVFX free practice footage (practice use; not in the repo).")


def build():
    return [(WORKFLOWS / "4-video/ripple-edit" / FILE, ripple_workflow())]
