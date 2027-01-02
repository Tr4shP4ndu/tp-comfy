"""9-shots, in the house layout: character and environment sheets combined into a new image (Qwen Image 2.1) or a video
(one workflow with a MODEL switch: MiniMax H3 reference-to-video or LTX-2.5 with the Ingredients IC-LoRA), each with the
optional lens and film finish."""
from blocks import (QUALITY_NOTE, body_step, final_loaders, final_step, quality_rows, CAMERA_MOVES, combo, defaults, FINISH_LICENSES_NOTE, FINISH_PANEL, G_FLOW, SHOTS, finish_rows, finish_steps, flow_note, helper_row, helper_text,
                    house_workflow, library_text, picker_rows, prompt_step, qwen21_loaders, shot_hood, video_result_step)
from wf import G_RESULT, WORKFLOWS, hf

CHARACTER, PLACE = "shots_hunter_sheet.jpg", "shots_forge.jpg"
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
PAGE = [("direction", "down"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")]
STITCH = [("direction", "down"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")]

IMAGE_PROMPT = ("The Dragon Hunter stands left of centre, seen from the knees up, holding a long red-hot sword level in front of her chest, one hand on the hilt and the other "
                "under the blade. Her head is bowed and her eyes are lowered to the glowing blade, its orange light on her face. The dragon furnace burns behind her on the right, "
                "sparks in the air")
VIDEO_PROMPT = ("Seen from the front, the Dragon Hunter walks slowly towards the camera down the middle of the forge, her face towards us the whole time, a huge sword resting on "
                "her shoulder and the dragon furnace burning behind her. She stops close to the camera and says quietly: \"Tonight, we wake it.\" The fire in the dragon's jaws flares up")
VIDEO_MODELS = ["MiniMax H3 (closest to the character)", "LTX-2.5 (closest to the place)"]
SHOT_PICKERS = [("SHOT", SHOTS, 1)]
CAMERA_PICKERS = [("CAMERA", CAMERA_MOVES, 2)]
PROMPT_NOTE = """**SHOT**: what happens, in a sentence. With the **PROMPT HELPER** on, an idea is enough (*the Hunter draws her sword and looks around*): the helper **looks at your references** and writes the full prompt, naming the clothes and the place the way the model needs. Use the character's name: the helper keeps it.

With the helper **Off**, write it in full yourself (the form is in **HELPER INSTRUCTIONS**, bottom row)."""
LIB = "PROMPT LIBRARY: one line per choice, KEY · Name:: words"


def shot_rows(prompt, pickers, what, title, note, helper="Local"):
    return [("The shot", PROMPT_NOTE, 520, [("SHOT_IDEA", "PrimitiveStringMultiline", 220, [("value", prompt)], what, None)]),
            helper_row("Type an idea (*the Hunter draws her sword and looks around*) and it **looks at both references** and writes the full prompt: who it is (face, hair, every piece of clothing), where, the action, the light" + (", the camera and the sound." if pickers is CAMERA_PICKERS else "."), default=helper)
            ] + picker_rows(title, note, pickers)


def reference_rows(char_note, place_note, split=False):
    return [("Your references", f"""The Dragon Hunter's character sheet and the Dragon Forge, both made in **5-sheets**.

**CHARACTER**: {char_note}

**PLACE**: {place_note}""", 900,
             [("CHARACTER", "LoadImage", 420, [("image", CHARACTER), ("upload", "image")], "a character sheet (or one picture)", None),
              ("PLACE", "LoadImage", 420, [("image", PLACE), ("upload", "image")], "where it happens", None)]
             + ([("SPLIT_SHEET", "PrimitiveBoolean", 70, [("value", True)], "on = a two-row 5-sheets sheet", None)] if split else []))]


VIDEO_FINISH_START = """

## The finish (optional)
The **FINISH PANEL** puts the lens and film look on the whole clip: FINISH (a preset), DEFOCUS (background blur from depth), CINEMA CROP. **Off by default**: depth and defocus on 5 seconds add about a minute. Or finish later in **7-finish/lens-film-finish**."""

# ============================================================================
# Shot from sheets · image (Qwen Image 2.1)
# ============================================================================


def shot_image_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("PLACE", "CHARACTER", "FINAL_PROMPT", "WORK_SIZE", "SEED", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    bx, cx = x + 270, x + 710
    enc = g.node("TextEncodeQwenImage21", (bx, y0), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                 what="place (image 1) + character (image 2) + the shot",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (bx, y0 + 260), (400, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                           ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="draws the shot (25 steps)")
    dec = g.node("VAEDecode", (bx, y0 + 600), (400, 60), [], what="latent → pixels")
    refs = g.node("ImageStitch", (cx, y0), (360, 170), STITCH, what="place over character")
    strip = g.node("ImageStitch", (cx, y0 + 210), (360, 170), [("direction", "left")] + STITCH[1:], what="references | shot")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["PLACE"], 0, enc, "images.image_1")
    g.link(gets["CHARACTER"], 0, enc, "images.image_2")
    g.link(gets["QWEN_VAE"], 0, enc, "vae")
    g.link(gets["FINAL_PROMPT"], 0, enc, "prompt", "STRING")
    g.link(gets["WORK_SIZE"], 0, enc, "resolution", "INT")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    g.link(gets["PLACE"], 0, refs, "image1")
    g.link(gets["CHARACTER"], 0, refs, "image2")
    g.link(dec, 0, strip, "image1")
    g.link(refs, 0, strip, "image2")
    note = flow_note(g, x, y, cx + 360 - x, """**Qwen Image 2.1** reads both pictures and the SHOT with its vision-language text model (Qwen3-VL) and also gets them as latents. *Image 1* (the place) sets the **camera and the size** of the new image; *image 2* (the character sheet) is only a reference for who it is. 25 steps at CFG 1. The strip on the right puts the references next to the shot, to compare likeness.""")
    members = [note, *gets.values(), enc, ks, dec, refs, strip, g.set_("DRAFT", dec, 0, (bx, y0 + 700)), g.set_("STRIP", strip, 0, (cx, y0 + 420))]
    g.group(f"{num} Make the shot (Qwen Image 2.1, two references)", members, G_FLOW)
    return members


def shot_image_result(g, x, y, num):
    gets = [g.get("FINISHED", (x, 0)), g.get("SHOT_IMAGE", (x, 1140)), g.get("FINISHED", (x, 1190)), g.get("STRIP", (x, 1900))]
    save = g.node("SaveImage", (x + 270, 0), (1000, 1080), [("filename_prefix", "shots/shot")], what="saved to output/shots/")
    cmp_ = g.node("ImageCompare", (x + 270, 1140), (1000, 700), [], what="before / after the finish (drag)")
    prev = g.node("PreviewImage", (x + 1320, 1140), (900, 600), [], what="references → shot")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.link(gets[3], 0, prev, "images")
    g.group(f"{num} Result", gets + [save, cmp_, prev], G_RESULT)
    return gets + [save, cmp_, prev]


def shot_image():
    rows = reference_rows(
        "the whole character sheet from **5-sheets/character-sheet** works best: every angle and the close-up tell the model who it is. One clean picture also works. It's only a reference: pose and framing come from the shot.",
        "**one view** of the location (not the whole sheet: a sheet would come out as a sheet). **The camera comes from this picture**: for a reverse shot or a top-down, use that panel of your environment sheet.") + shot_rows(
        IMAGE_PROMPT, SHOT_PICKERS, "what happens (an idea is enough with the helper)", "The framing",
        "**SHOT** adds a framing to the prompt (medium, close-up, over the shoulder…). The camera position still comes from PLACE: SHOT decides how close we are.", helper="Qwen") + [
        ("Size and take", QUALITY_NOTE + """

**WORK SIZE**: how big the references are read (1024 is the model's home; 1536 holds more detail, ~2× slower).

**SEED**: another take.""", 480,
         [*quality_rows(),
          ("WORK_SIZE", "PrimitiveInt", 100, [("value", 1024), ("control_after_generate", "fixed")], "long side the references are read at", None),
          ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "fixed")], "a new number = a new take", None)])]
    return house_workflow(
        rows, shot_hood(lambda g, x, y: (m := qwen21_loaders(g, x, y, why="the shot", full=True)) + final_loaders(g, x, g.bottom(m) + 80), helper=helper_text("shot_image_helper"),
                        texts=[("PROMPT_LIBRARY", library_text(SHOT_PICKERS), LIB)]),
        [lambda g, x, y, n: prompt_step(g, x, y, pickers=["SHOT"], title=f"{n} Write the prompt", canvas=False, prompt="SHOT_IDEA",
                                        what_for="the shot", stack=("PLACE", "CHARACTER")),
         shot_image_step, final_step("DRAFT", "SHOT_IMAGE"), *finish_steps("SHOT_IMAGE", False), shot_image_result],
        """# Shot from sheets · a new image

Your **character** (from **5-sheets/character-sheet**) and your **place** (a view from **5-sheets/environment-sheet**, or any picture) become **one new shot** that you describe. The sheets keep the character and the room the same from shot to shot: that's what makes a sequence look like one film.

## Read it left to right
1. **CONTROL PANEL**: CHARACTER, PLACE, the SHOT IDEA (a sentence), the framing. **FINISH PANEL**: the lens and film look (off to begin with: judge the picture first; DEFOCUS adds background blur from depth).
2. **① Write the prompt** (the helper looks at both references) → **② Make the shot** (~25 s) → **③ Defocus** → **④ Film look** → **⑤ Result** (`output/shots/`), with before/after the finish and the references next to the shot.

Then animate it in **4-video**, or make the shot as video directly in **9-shots/shot-video**.""",
        next_note="""## Next →

- **Make it move**: **4-video** with this shot as the start frame (use FINISH Off here and finish the clip in **7-finish/lens-film-finish**, so the grain moves).
- **Straight to video from the sheets**: **9-shots/shot-video**.
- **Fix a detail**: **2-edit/edit**.""",
        built="""## How this was built

The **2-edit/edit** workflow with its reference route always on: the same Qwen Image 2.1 encoder takes several images, here the place first (so it sets the frame) and the character sheet second. Then the library's lens and film finish (as in **1-create**).

**Why a sheet**: a single picture shows one side; the sheet shows front, side, back and close-ups, so the model keeps the face and outfit when the character turns.

**Try this**: the environment sheet's REVERSE or TOP-DOWN panel as PLACE (same room, new camera); FINISH Anamorphic 35mm with DEFOCUS Oval.""",
        extra_panels=[(FINISH_PANEL, finish_rows(finish="Off", defocus=0, crop=0))],
        license_=f"Qwen Research License (Qwen Image 2.1: research and non-commercial use). {FINISH_LICENSES_NOTE}")


# ============================================================================
# Shot from sheets · video (MiniMax H3)
# ============================================================================

H3 = "Comfy-Org/MiniMax-H3"
H3_TAGS = ("<Picture 1> is the character sheet of the main character: several views of the same person. "
           "<Picture 2> is the location where the shot takes place.\n")


def h3_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 reference-to-video (int8)", models=hf(H3, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (x, y + 140), (440, 110), [("lora_name", "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  what="adds the turbo LoRA (FAST: 4 steps)", models=hf(H3, "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 300), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads the text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 460), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="the video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 570), (440, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], what="the audio VAE",
                  models=hf(H3, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    return [unet, lora, clip, vvae, avae, g.set_("H3_BASE", unet, 0, (x + 470, y + 10)), g.set_("H3_FAST", lora, 0, (x + 470, y + 150)),
            g.set_("H3_CLIP", clip, 0, (x + 470, y + 310)), g.set_("H3_VVAE", vvae, 0, (x + 470, y + 470)), g.set_("H3_AVAE", avae, 0, (x + 470, y + 580))]


def h3_step(g, x, y, num, frames_out="H3_FRAMES", audio_out="H3_AUDIO"):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("CHARACTER", "PLACE", "FINAL_PROMPT", "DURATION", "WIDTH", "HEIGHT", "FAST", "SEED", "H3_BASE", "H3_FAST", "H3_CLIP", "H3_VVAE", "H3_AVAE"))}
    c1, c2, c3 = x + 270, x + 690, x + 1110
    frames = g.node("ComfyMathExpression", (c1, y0), (380, 130), [("expression", "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17")],
                    what="frames: 24 fps, in steps of 17", sockets=M1)
    ref2v = g.node("MiniMaxH3ReferenceToVideo", (c1, y0 + 170), (380, 320), [("prompt", ""), ("width", 864), ("height", 480), ("length", 124), ("ref_image_size", "match")],
                   what="the references + the shot", sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7},
                                                               {"name": "audio_vae", "type": "VAE", "shape": 7},
                                                               {"name": "ref_images.ref_image_0", "type": "IMAGE", "shape": 7, "label": "ref_image_0"},
                                                               {"name": "ref_images.ref_image_1", "type": "IMAGE", "shape": 7, "label": "ref_image_1"}])
    st_q = g.node("PrimitiveInt", (c1, y0 + 530), (380, 90), [("value", 20), ("control_after_generate", "fixed")], what="steps without FAST")
    st_f = g.node("PrimitiveInt", (c1, y0 + 660), (380, 90), [("value", 4), ("control_after_generate", "fixed")], what="steps with FAST")
    ssw = g.node("ComfySwitchNode", (c2, y0), (380, 100), [("switch", True)], what="FAST on = 4 steps")
    msw = g.node("ComfySwitchNode", (c2, y0 + 140), (380, 100), [("switch", True)], what="FAST on = the turbo LoRA")
    sched = g.node("BasicScheduler", (c2, y0 + 280), (380, 130), [("scheduler", "simple"), ("steps", 4), ("denoise", 1.0)], what="the noise schedule")
    guide = g.node("BasicGuider", (c2, y0 + 450), (380, 70), [], what="follows the references (no CFG)")
    noise = g.node("RandomNoise", (c2, y0 + 560), (380, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    sel = g.node("KSamplerSelect", (c2, y0 + 690), (380, 60), [("sampler_name", "res_multistep")], what="res_multistep")
    samp = g.node("SamplerCustomAdvanced", (c3, y0), (380, 140), [], what="makes picture and sound together")
    vdec = g.node("VAEDecode", (c3, y0 + 180), (380, 60), [], what="the frames")
    adec = g.node("VAEDecodeAudio", (c3, y0 + 280), (380, 60), [], what="the sound")
    g.link(gets["DURATION"], 0, frames, "values.a", "FLOAT")
    g.link(gets["H3_CLIP"], 0, ref2v, "clip")
    g.link(gets["H3_VVAE"], 0, ref2v, "vae")
    g.link(gets["H3_AVAE"], 0, ref2v, "audio_vae")
    g.link(gets["CHARACTER"], 0, ref2v, "ref_images.ref_image_0")
    g.link(gets["PLACE"], 0, ref2v, "ref_images.ref_image_1")
    tags = g.node("StringFormat", (c1, y0 + 790), (380, 170), [("f_string", H3_TAGS + "{a}")], what="says which picture is which, then the shot",
                  sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}])
    g.link(gets["FINAL_PROMPT"], 0, tags, "values.a")
    g.link(tags, 0, ref2v, "prompt", "STRING")
    g.link(gets["WIDTH"], 0, ref2v, "width", "INT")
    g.link(gets["HEIGHT"], 0, ref2v, "height", "INT")
    g.link(frames, 1, ref2v, "length", "INT")
    g.link(st_q, 0, ssw, "on_false")
    g.link(st_f, 0, ssw, "on_true")
    g.link(gets["FAST"], 0, ssw, "switch", "BOOLEAN")
    g.link(gets["H3_BASE"], 0, msw, "on_false")
    g.link(gets["H3_FAST"], 0, msw, "on_true")
    g.link(gets["FAST"], 0, msw, "switch", "BOOLEAN")
    g.link(msw, 0, sched, "model")
    g.link(ssw, 0, sched, "steps", "INT")
    g.link(msw, 0, guide, "model")
    g.link(ref2v, 0, guide, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    for a, b in ((noise, "noise"), (guide, "guider"), (sel, "sampler"), (sched, "sigmas")):
        g.link(a, 0, samp, b)
    g.link(ref2v, 1, samp, "latent_image")
    g.link(samp, 0, vdec, "samples")
    g.link(gets["H3_VVAE"], 0, vdec, "vae")
    g.link(samp, 0, adec, "samples")
    g.link(gets["H3_AVAE"], 0, adec, "vae")
    note = flow_note(g, x, y, c3 + 380 - x, """*Format Text* puts the fixed line *<Picture 1> is the character sheet… <Picture 2> is the location…* in front of the shot, so the tags are always right. **MiniMax H3 reference to video**: the pictures go into the text model *and*, through the VAE, into the video's latent, where they ride along every step. `ref_image_size: match` shrinks them to the video's size (faster); `max` keeps them big (better likeness, slower). **FAST** switches to the turbo LoRA and 4 steps. *res_multistep* on a *simple* schedule, no CFG; picture and sound are decoded from the same latent.""")
    members = [note, *gets.values(), frames, ref2v, tags, st_q, st_f, ssw, msw, sched, guide, noise, sel, samp, vdec, adec,
               g.set_(frames_out, vdec, 0, (c3, y0 + 380)), g.set_(audio_out, adec, 0, (c3, y0 + 430))]
    g.group(f"{num} Make the shot (MiniMax H3)", members, G_FLOW)
    return members


# ============================================================================
# Shot from sheets · video (LTX-2.5 Ingredients)
# ============================================================================

LTX = "Lightricks/LTX-2.5"


def ltx_ingredients_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5, the video model", models=hf(LTX, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, y + 140), (440, 110), [("lora_name", "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors"), ("strength_model", 1.0)],
                  what="adds the Ingredients IC-LoRA (made for LTX-2.5)",
                  models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients", "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, y + 300), (440, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  what="loads the text model (Gemma 4 12B)", models=hf(LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 460), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="the video VAE",
                  models=hf(LTX, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 570), (440, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], what="the audio VAE",
                  models=hf(LTX, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    return [unet, lora, clip, vvae, avae, g.set_("LTX_MODEL", lora, 0, (x + 470, y + 150)), g.set_("IC_DOWNSCALE", lora, 1, (x + 470, y + 200)),
            g.set_("LTX_CLIP", clip, 0, (x + 470, y + 310)), g.set_("LTX_VVAE", vvae, 0, (x + 470, y + 470)), g.set_("LTX_AVAE", avae, 0, (x + 470, y + 580))]


def sheet_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("CHARACTER", "PLACE", "DURATION", "SPLIT_SHEET"))}
    bx = x + 270
    size = g.node("GetImageSize", (bx, y0), (380, 100), [], what="the character sheet's size")
    half = g.node("ComfyMathExpression", (bx, y0 + 140), (380, 110), [("expression", "a // 2")], what="half its height", sockets=M1)
    rows_ = []
    for k, pos in enumerate(("top", "bottom")):
        r = g.node("ImageResizeKJv2", (bx, y0 + 290 + k * 270), (380, 230),
                   defaults("ImageResizeKJv2", width=1024, height=512, upscale_method="lanczos", keep_proportion="crop", crop_position=pos, divisible_by=2),
                   what=f"the sheet's {pos} row")
        g.link(gets["CHARACTER"], 0, r, "image")
        g.link(size, 0, r, "width", "INT")
        g.link(half, 1, r, "height", "INT")
        rows_.append(r)
    g.link(gets["CHARACTER"], 0, size, "image")
    g.link(size, 1, half, "values.a")
    side = g.node("ImageStitch", (bx + 410, y0), (360, 170), [("direction", "right")] + PAGE[1:], what="the two rows side by side")
    split = g.node("ComfySwitchNode", (bx + 410, y0 + 210), (360, 100), [("switch", True)], what="SPLIT SHEET on = rows side by side")
    stitch = g.node("ImageStitch", (bx + 410, y0 + 350), (360, 170), PAGE, what="the place on top, the character below")
    pad = g.node("ResizeAndPadImage", (bx + 410, y0 + 560), (360, 150), [("target_width", 960), ("target_height", 544), ("padding_color", "black"),
                                                                         ("interpolation", "lanczos")], what="fitted on a black 960 × 544 page")
    row_h = g.node("ComfyMathExpression", (bx + 1230, y0), (380, 110), [("expression", "min(floor(960 * b / a / 2) * 2, 264)")],
                   what="how tall the character row is at 960 wide", sockets=[{**M1[0]}, {**M1[0], "name": "values.b", "label": "b"}])
    rs = g.node("GetImageSize", (bx + 820, y0 + 820), (360, 100), [], what="the character row's size")
    row = g.node("ImageResizeKJv2", (bx + 1230, y0 + 150), (380, 230),
                 defaults("ImageResizeKJv2", width=960, height=176, upscale_method="lanczos", keep_proportion="pad", pad_color="0, 0, 0", divisible_by=2),
                 what="the character row, 960 wide")
    rest = g.node("ComfyMathExpression", (bx + 1230, y0 + 420), (380, 110), [("expression", "544 - 8 - a")], what="the height left for the place", sockets=M1)
    top = g.node("ImageResizeKJv2", (bx + 1230, y0 + 570), (380, 230),
                 defaults("ImageResizeKJv2", width=960, height=360, upscale_method="lanczos", keep_proportion="crop", crop_position="center", divisible_by=2),
                 what="the place, trimmed to fill the rest: no empty margins")
    pre = g.node("LTXVPreprocess", (bx + 410, y0 + 750), (360, 80), [("img_compression", 18)], what="light compression, like video")
    flen = g.node("ComfyMathExpression", (bx + 820, y0), (360, 110), [("expression", "1 + floor(a * 24 / 8) * 8")], what="seconds → frames (8n + 1)",
                  sockets=M1)
    rep = g.node("RepeatImageBatch", (bx + 820, y0 + 150), (360, 90), [("amount", 121)], what="the sheet on every frame")
    g.link(rows_[0], 0, side, "image1")
    g.link(rows_[1], 0, side, "image2")
    g.link(side, 0, split, "on_true")
    two = g.node("ImageStitch", (bx + 820, y0 + 400), (360, 170), [("direction", "right")] + PAGE[1:], what="a single picture, twice")
    four = g.node("ImageStitch", (bx + 820, y0 + 610), (360, 170), [("direction", "right")] + PAGE[1:], what="and twice again: a wide row")
    for dst, src in ((two, gets["CHARACTER"]), (four, two)):
        g.link(src, 0, dst, "image1")
        g.link(src, 0, dst, "image2")
    g.link(four, 0, split, "on_false")
    g.link(gets["SPLIT_SHEET"], 0, split, "switch", "BOOLEAN")
    g.link(split, 0, rs, "image")
    g.link(rs, 0, row_h, "values.a")
    g.link(rs, 1, row_h, "values.b")
    g.link(split, 0, row, "image")
    g.link(row_h, 1, row, "height", "INT")
    g.link(row_h, 1, rest, "values.a")
    g.link(gets["PLACE"], 0, top, "image")
    g.link(rest, 1, top, "height", "INT")
    g.link(top, 0, stitch, "image1")
    g.link(row, 0, stitch, "image2")
    g.link(stitch, 0, pad, "image")
    g.link(pad, 0, pre, "image")
    g.link(gets["DURATION"], 0, flen, "values.a", "FLOAT")
    g.link(pre, 0, rep, "image")
    g.link(flen, 1, rep, "amount", "INT")
    note = flow_note(g, x, y, 1880, "The **reference sheet** is built for you: a 5-sheets character sheet is cut into its two rows, laid side by side (**SPLIT SHEET**; a single picture is repeated four times instead), put under the place on a 16:9 page, lightly compressed like a video frame and repeated for every frame of the shot. The place is **trimmed at the top and bottom** so the page is full: the video copies empty margins as black bars.")
    members = [note, *gets.values(), size, half, *rows_, side, two, four, split, rs, row_h, row, rest, top, stitch, pad, pre, flen, rep, g.set_("SHEET", pre, 0, (bx + 410, y0 + 870)),
               g.set_("GUIDE", rep, 0, (bx + 820, y0 + 280)), g.set_("LENGTH", flen, 1, (bx + 820, y0 + 330))]
    g.group(f"{num} The reference sheet (LTX-2.5)", members, G_FLOW)
    return members


def ltx_ingredients_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("FINAL_PROMPT", "GUIDE", "LENGTH", "SEED", "LTX_MODEL", "IC_DOWNSCALE", "LTX_CLIP", "LTX_VVAE", "LTX_AVAE"))}
    c1, c2, c3 = x + 270, x + 690, x + 1110
    pos = g.node("CLIPTextEncode", (c1, y0), (380, 120), [("text", "")], what="reads the shot")
    neg = g.node("CLIPTextEncode", (c1, y0 + 160), (380, 120), [("text", "")], what="empty negative")
    cond = g.node("LTXVConditioning", (c1, y0 + 320), (380, 100), [("frame_rate", 24.0)], what="24 fps")
    empty = g.node("EmptyLTXVLatentVideo", (c1, y0 + 460), (380, 150), [("width", 960), ("height", 544), ("length", 121), ("batch_size", 1)],
                   what="empty video, 960 × 544")
    fps = g.node("PrimitiveFloat", (c1, y0 + 650), (380, 80), [("value", 24.0)], what="24 fps")
    aud = g.node("LTXVEmptyLatentAudio", (c1, y0 + 770), (380, 130), [("frames_number", 121), ("batch_size", 1)], what="empty sound track")
    guide = g.node("LTXAddVideoICLoRAGuide", (c2, y0), (380, 340),
                   [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"), ("use_tiled_encode", False),
                    ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)], what="the sheet as the IC-LoRA guide")
    cat = g.node("LTXVConcatAVLatent", (c2, y0 + 380), (380, 70), [], what="video + sound together")
    cfg = g.node("CFGGuider", (c2, y0 + 490), (380, 130), [("cfg", 1.0)], what="CFG 1")
    noise = g.node("RandomNoise", (c2, y0 + 660), (380, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    samp = g.node("KSamplerSelect", (c2, y0 + 790), (380, 60), [("sampler_name", "euler_ancestral_cfg_pp")], what="euler ancestral cfg++")
    sig = g.node("ManualSigmas", (c3, y0), (380, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], what="8 distilled steps")
    sca = g.node("SamplerCustomAdvanced", (c3, y0 + 140), (380, 140), [], what="makes picture and sound together")
    sep = g.node("LTXVSeparateAVLatent", (c3, y0 + 320), (380, 70), [], what="video and sound apart")
    crop = g.node("LTXVCropGuides", (c3, y0 + 430), (380, 100), [], what="removes the guide frames")
    vdec = g.node("VAEDecodeTiled", (c3, y0 + 570), (380, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 128), ("temporal_overlap", 32)],
                  what="the frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (c3, y0 + 760), (380, 70), [], what="the sound")
    g.link(gets["LTX_CLIP"], 0, pos, "clip")
    g.link(gets["FINAL_PROMPT"], 0, pos, "text", "STRING")
    g.link(gets["LTX_CLIP"], 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(gets["LENGTH"], 0, empty, "length", "INT")
    g.link(cond, 0, guide, "positive")
    g.link(cond, 1, guide, "negative")
    g.link(gets["LTX_VVAE"], 0, guide, "vae")
    g.link(empty, 0, guide, "latent")
    g.link(gets["GUIDE"], 0, guide, "image")
    g.link(gets["IC_DOWNSCALE"], 0, guide, "latent_downscale_factor", "FLOAT")
    g.link(gets["LTX_AVAE"], 0, aud, "audio_vae")
    g.link(gets["LENGTH"], 0, aud, "frames_number", "INT")
    g.link(fps, 0, aud, "frame_rate")
    g.link(guide, 2, cat, "video_latent")
    g.link(aud, 0, cat, "audio_latent")
    g.link(gets["LTX_MODEL"], 0, cfg, "model")
    g.link(guide, 0, cfg, "positive")
    g.link(guide, 1, cfg, "negative")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    for a, b in ((noise, "noise"), (cfg, "guider"), (samp, "sampler"), (sig, "sigmas"), (cat, "latent_image")):
        g.link(a, 0, sca, b)
    g.link(sca, 0, sep, "av_latent")
    g.link(guide, 0, crop, "positive")
    g.link(guide, 1, crop, "negative")
    g.link(sep, 0, crop, "latent")
    g.link(crop, 2, vdec, "samples")
    g.link(gets["LTX_VVAE"], 0, vdec, "vae")
    g.link(sep, 1, adec, "samples")
    g.link(gets["LTX_AVAE"], 0, adec, "audio_vae")
    note = flow_note(g, x, y, c3 + 380 - x, """**LTX-2.5 + the Ingredients IC-LoRA**: the repeated sheet is attached as in-context frames, and the LoRA has learnt to *draw from* it rather than copy it. Gemma 4 12B reads the SHOT; 8 distilled steps (CFG 1, *euler ancestral cfg++*) make picture and sound together; the guide frames are cropped off before decoding.""")
    members = [note, *gets.values(), pos, neg, cond, empty, fps, aud, guide, cat, cfg, noise, samp, sig, sca, sep, crop, vdec, adec,
               g.set_("LTX_FRAMES", vdec, 0, (c3, y0 + 870)), g.set_("LTX_AUDIO", adec, 0, (c3, y0 + 920))]
    g.group(f"{num} Make the shot (LTX-2.5 Ingredients, 8 steps)", members, G_FLOW)
    return members


# ============================================================================
# Shot from sheets · video: both models in one workflow
# ============================================================================


def video_loaders(g, x, y):
    return h3_loaders(g, x, y) + ltx_ingredients_loaders(g, x + 760, y)


def which_model_body(g, x, y, gets):
    is_h3 = g.node("ComfyMathExpression", (x, y), (380, 110), [("expression", "a == 0")], what="is it MiniMax H3?", sockets=M1)
    words = g.node("ComfySwitchNode", (x, y + 160), (380, 100), [("switch", True)], what="what the helper is told, for that model")
    g.link(gets["MODEL_INDEX"], 0, is_h3, "values.a")
    g.link(gets["LTX_INSTRUCTIONS"], 0, words, "on_false")
    g.link(gets["HELPER_INSTRUCTIONS"], 0, words, "on_true")
    g.link(is_h3, 2, words, "switch", "BOOLEAN")
    return [is_h3, words, g.set_("USE_H3", is_h3, 2, (x + 420, y)), g.set_("MODEL_INSTRUCTIONS", words, 0, (x + 420, y + 160))]


def choose_video_body(g, x, y, gets):
    out = []
    for i, (name, what) in enumerate((("FRAMES", "the frames of the model you chose"), ("AUDIO", "and its sound"))):
        sw = g.node("ComfySwitchNode", (x, y + i * 150), (380, 100), [("switch", True)], what=what)
        g.link(gets[f"LTX_{name}"], 0, sw, "on_false")
        g.link(gets[f"H3_{name}"], 0, sw, "on_true")
        g.link(gets["USE_H3"], 0, sw, "switch", "BOOLEAN")
        out += [sw, g.set_(name, sw, 0, (x + 420, y + i * 150))]
    return out


def shot_video():
    rows = reference_rows(
        "the character sheet from **5-sheets/character-sheet** (every angle and the close-ups). One clean picture also works: then turn **SPLIT SHEET** off.",
        "**one view** of the location, or one panel of an environment sheet. The camera is free: describe it, or pick it in CAMERA.\n\n"
        "**SPLIT SHEET** (only LTX-2.5): on for a two-row 5-sheets character sheet, off for a single picture.", split=True) + shot_rows(
        VIDEO_PROMPT, CAMERA_PICKERS, "what happens (an idea is enough with the helper)", "The camera",
        "**CAMERA** adds a camera move to the prompt, in film language (the words are in **PROMPT LIBRARY**, bottom row). **None** = only what you wrote.", helper="Qwen") + [
        ("Model, length and quality", """**MODEL**: *MiniMax H3* keeps the face, armour and jewellery closest to the sheet. *LTX-2.5* keeps the place closest to your picture, and now the face and war paint too, with simpler armour. Only the one you pick is loaded.

**DURATION**: seconds (5 is the sweet spot).

**SIZE** (only MiniMax H3): 0.5 megapixels is quick; 0.98 is its official 768p and about 3× slower. LTX-2.5 is always 960 × 544.

**FAST** (only MiniMax H3, on): the 4-step turbo LoRA. Off = 20 steps: richer light, same likeness, slower.

**SEED**: another take.""", 800,
         [("MODEL", "CustomCombo", 110, combo(VIDEO_MODELS), "which model makes the shot", [("MODEL_NAME", 0), ("MODEL_INDEX", 1)]),
          ("DURATION", "PrimitiveFloat", 90, [("value", 5.0)], "seconds", None),
          ("SIZE", "ResolutionSelector", 190, [("aspect_ratio", "16:9 (Widescreen)"), ("megapixels", 0.5), ("multiple", 32)], "shape and megapixels (MiniMax H3)",
           [("WIDTH", 0), ("HEIGHT", 1)]),
          ("FAST", "PrimitiveBoolean", 70, [("value", True)], "on = 4-step turbo LoRA (MiniMax H3)", None),
          ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "same number = same take", None)])]
    return house_workflow(
        rows, shot_hood(video_loaders, helper=helper_text("shot_video_helper"),
                        texts=[("LTX_INSTRUCTIONS", helper_text("shot_ltx_helper"), "HELPER INSTRUCTIONS for LTX-2.5 (it reads one sheet, not two pictures)"),
                               ("PROMPT_LIBRARY", library_text(CAMERA_PICKERS), LIB)]),
        [body_step("Which model?", "MODEL becomes a yes / no answer, so only the model you chose is loaded and run. The prompt helper also gets the instructions that fit that model.",
                   ("MODEL_INDEX", "HELPER_INSTRUCTIONS", "LTX_INSTRUCTIONS"), which_model_body, w=950),
         sheet_step,
         lambda g, x, y, n: prompt_step(g, x, y, pickers=["CAMERA"], title=f"{n} Write the prompt", canvas=False, prompt="SHOT_IDEA", what_for="the shot",
                                        image="SHEET", stack=("CHARACTER", "PLACE"), stack_when="USE_H3", instructions="MODEL_INSTRUCTIONS"),
         h3_step, ltx_ingredients_step,
         body_step("Choose the result", "The frames and the sound of the MODEL you chose go on to the finish.",
                   ("H3_FRAMES", "LTX_FRAMES", "H3_AUDIO", "LTX_AUDIO", "USE_H3"), choose_video_body, w=950),
         *finish_steps("FRAMES", True), video_result_step("shots/shot")],
        """# Shot from sheets · straight to video · pick your model

Your **character sheet** and a **picture of the place** go in, you describe the shot, and out comes a **video with sound** in which both match. No start frame needed: the model directs the shot. Words in quotes are spoken.

## Read it left to right
1. **CONTROL PANEL**: CHARACTER, PLACE, the SHOT IDEA, CAMERA, MODEL, length and quality.
2. **① Which model? → ② The reference sheet (LTX) → ③ Write the prompt → ④ MiniMax H3 → ⑤ LTX-2.5 → ⑥ Choose → ⑦ Defocus → ⑧ Film look → ⑨ Result** (`output/shots/`).

## Which one?
We gave both the same Hunter, the same forge and the same idea:
- **MiniMax H3** (about 2 minutes): the war paint, the armour and the tooth necklace stay as on the sheet. The default.
- **LTX-2.5** (about 2½ minutes): the forge stays almost exactly as in the picture, face paint and jewellery hold, the armour gets simpler. Free for commercial use under $10M yearly revenue.

Compared with **shot-image → 4-video**: freer camera and action, less control over the exact first frame.""" + VIDEO_FINISH_START,
        next_note="""## Next →

- **Upscale**: **7-finish/upscale-video** (then the finish, so the grain stays fine).
- **Cut the character out**: **6-mattes**.
- **Another line or voice**: **8-face-body/lipsync**.
- **A precise first frame instead**: **9-shots/shot-image** → **4-video**.""",
        built="""## How this was built

**MiniMax H3**: ComfyUI's template *MiniMax H3 Reference to Video*. Changed: the int8 32B text model instead of NVFP4 (that one needs an RTX 50), FAST on by default, and a fixed line in front of the prompt that says which picture is which.

**LTX-2.5**: Lightricks' example *IC-LoRA Ingredients (single stage, distilled)*. Changed: int8 models, and the one reference sheet it reads is **built in the graph** from your two pictures. The character's two rows go side by side and the place is trimmed to fill the page: empty margins come back as black bars in the video. A single picture is repeated four times for the same reason. The LoRA is the one made for LTX-2.5, at its maker's strength (**1.0**), with the sheet on a black page and the prompt in the two parts it was trained on (*Reference sheet: … Generated video: …*).

**Worth knowing**: say which way the character faces (*seen from the front*). With only *walks towards the camera*, both models sometimes began with a back view.

**Try this**: the same SEED with the other MODEL; the REVERSE panel of the environment sheet as PLACE; two cuts in one idea (MiniMax H3); SIZE 0.98.""",
        extra_panels=[(FINISH_PANEL, finish_rows(finish="Off", defocus=0, crop=0))],
        license_=f"MiniMax H3: MiniMax H3 model license. LTX-2.5 and Ingredients IC-LoRA: LTX-2.x Community License (free commercial use under $10M yearly revenue). {FINISH_LICENSES_NOTE}")


def build():
    return [(WORKFLOWS / "9-shots/shot-image/Shot from sheets - image (Qwen Image 2.1).json", shot_image()),
            (WORKFLOWS / "9-shots/shot-video/Shot from sheets - video (pick your model).json", shot_video())]
