"""2-edit, in the house layout: change an existing image (Qwen Image 2.1) and see it from new angles (Qwen Image Edit 2511 +
Multiple-Angles LoRA: tested against Qwen Image 2.1 on 2026-12-18, only 2511 + the LoRA turns the camera to an exact angle)."""
from blocks import (G_FLOW, combo, flow_note, helper_row, helper_text, house_workflow, library_text, models_hood, prompt_step,
                    qwen21_loaders, shot_hood)
from wf import G_RESULT, WORKFLOWS, hf

# ============================================================================
# Edit (Qwen Image 2.1)
# ============================================================================

CHANGES = [
    ("Your own instruction only", ""),
    ("Night", "Make it night: a dark sky, the street lights, windows and practical lamps switched on and glowing, wet reflections, realistic night lighting."),
    ("Blue hour", "Relight it for blue hour just after sunset: a deep blue sky, the first lights on in the windows, cool ambient light with warm practicals."),
    ("Golden hour", "Relight it for golden hour: a low warm sun from the side, long soft shadows, warm highlights on every surface."),
    ("Overcast", "Relight it under a heavy overcast sky: soft flat light, muted colours, no hard shadows."),
    ("Rain", "Make it rain: falling rain, wet shiny surfaces, puddles with reflections, a grey sky."),
    ("Fog", "Fill the scene with thick atmospheric fog: the background fading into haze, the lights blooming softly."),
    ("Winter", "Change the season to winter: fresh snow on the ground and ledges, cold blue light, breath fog."),
    ("Period fix", "Remove every modern object (cars, signs, antennas, cables, plastic) and replace it with a period-correct equivalent."),
    ("Remove people", "Remove all the people, filling in the background naturally where they were."),
    ("Clean plate", "Remove the main subject completely and fill in the background behind it naturally: a clean plate."),
    ("Black and white noir", "Turn it into a black-and-white film noir frame: high-contrast monochrome, hard key light, deep blacks."),
    ("Concept art painting", "Turn it into a painterly concept-art illustration for a film, loose confident brush strokes, keeping the composition and the light."),
    ("Anime background", "Turn it into hand-painted anime background art, clean shapes and soft gradients, keeping the composition."),
]
PICKERS = [("CHANGE", CHANGES, 0)]


def edit_instruction_step(g, x, y, num):
    return prompt_step(g, x, y, pickers=["CHANGE"], title=f"{num} Write the instruction", image="IMAGE", canvas=False, prompt="INSTRUCTION",
                       out="FINAL_INSTRUCTION", what_for="the edit",
                       stack=("IMAGE", "REFERENCE"), stack_when="USE_REFERENCE")


def edit_model_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("IMAGE", "REFERENCE", "FINAL_INSTRUCTION", "WORK_SIZE", "USE_REFERENCE", "SEED", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    bx, cx, dx = x + 270, x + 710, x + 1110
    socks = [{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
             {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}]
    enc1 = g.node("TextEncodeQwenImage21", (bx, y0), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                  what="your image + the instruction", sockets=socks[:2] + socks[3:])
    enc2 = g.node("TextEncodeQwenImage21", (bx, y0 + 260), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                  what="your image + the reference + the instruction", sockets=socks)
    for enc in (enc1, enc2):
        g.link(gets["QWEN_CLIP"], 0, enc, "clip")
        g.link(gets["IMAGE"], 0, enc, "images.image_1")
        g.link(gets["QWEN_VAE"], 0, enc, "vae")
        g.link(gets["FINAL_INSTRUCTION"], 0, enc, "prompt", "STRING")
        g.link(gets["WORK_SIZE"], 0, enc, "resolution", "INT")
    g.link(gets["REFERENCE"], 0, enc2, "images.image_2")
    sw = [g.node("ComfySwitchNode", (cx, y0 + i * 140), (360, 100), [("switch", False)], what=f"USE REFERENCE IMAGE on = with it ({part})")
          for i, part in enumerate(("positive", "negative", "latent"))]
    for i, s in enumerate(sw):
        g.link(enc1, i, s, "on_false")
        g.link(enc2, i, s, "on_true")
        g.link(gets["USE_REFERENCE"], 0, s, "switch", "BOOLEAN")
    ks = g.node("KSampler", (dx, y0), (380, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                     ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="redraws it with the change (25 steps)")
    dec = g.node("VAEDecode", (dx, y0 + 340), (380, 60), [], what="latent → pixels")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    for i, part in enumerate(("positive", "negative", "latent_image")):
        g.link(sw[i], 0, ks, part)
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    note = flow_note(g, x, y, dx + 380 - x, """**Qwen Image 2.1** reads your image *and* the instruction together (its text model, Qwen3-VL, can see pictures), then redraws the image with the change in 25 steps. Two encoders: one with your image only, one also with the **REFERENCE IMAGE**; the three switches pick one (USE REFERENCE IMAGE) and the other never runs. **WORK SIZE** is the long side the model works at.""")
    members = [note, *gets.values(), enc1, enc2, *sw, ks, dec, g.set_("EDITED", dec, 0, (dx, y0 + 440))]
    g.group(f"{num} Make the change (Qwen Image 2.1)", members, G_FLOW)
    return members


def edit_keep_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("EDITED", "IMAGE", "MASK", "ONLY_MASKED"))}
    bx, cx = x + 270, x + 670
    fit = g.node("ResizeImageMaskNode", (bx, y0), (370, 150), [("resize_type", "match size"), ("resize_type.crop", "disabled"), ("scale_method", "lanczos")],
                 what="the edit back to your image's size", sockets=[{"name": "input", "type": "*"}, {"name": "resize_type.match", "type": "IMAGE,MASK"}])
    grow = g.node("GrowMaskWithBlur", (bx, y0 + 190), (370, 300),
                  [("expand", 8), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 8.0),
                   ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], what="grows and softens your painting")
    comp = g.node("ImageCompositeMasked", (cx, y0), (370, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="the edit only inside the painting")
    pick = g.node("ComfySwitchNode", (cx, y0 + 210), (370, 100), [("switch", False)], what="ONLY CHANGE PAINTED AREA on = pasted")
    g.link(gets["EDITED"], 0, fit, "input")
    g.link(gets["IMAGE"], 0, fit, "resize_type.match")
    g.link(gets["MASK"], 0, grow, "mask")
    g.link(gets["IMAGE"], 0, comp, "destination")
    g.link(fit, 0, comp, "source")
    g.link(grow, 0, comp, "mask")
    g.link(gets["EDITED"], 0, pick, "on_false")
    g.link(comp, 0, pick, "on_true")
    g.link(gets["ONLY_MASKED"], 0, pick, "switch", "BOOLEAN")
    note = flow_note(g, x, y, cx + 370 - x, """Only with **ONLY CHANGE PAINTED AREA** on: the edit is resized to your image and pasted through your painted mask, grown and softened (Lesson 4's technique), so nothing outside it moves. Off: the full edit.""")
    members = [note, *gets.values(), fit, grow, comp, pick, g.set_("FINAL_IMAGE", pick, 0, (cx, y0 + 350))]
    g.group(f"{num} Keep the rest (ONLY CHANGE PAINTED AREA on)", members, G_FLOW)
    return members


def before_after_result(prefix, what):
    def step(g, x, y, num):
        gets = [g.get("FINAL_IMAGE", (x, 0)), g.get("IMAGE", (x, 1140)), g.get("FINAL_IMAGE", (x, 1190))]
        save = g.node("SaveImage", (x + 270, 0), (900, 1080), [("filename_prefix", prefix)], what=what)
        cmp_ = g.node("ImageCompare", (x + 270, 1140), (900, 700), [], what="before / after (drag)")
        g.link(gets[0], 0, save, "images")
        g.link(gets[1], 0, cmp_, "image_a")
        g.link(gets[2], 0, cmp_, "image_b")
        g.group(f"{num} Result", gets + [save, cmp_], G_RESULT)
        return gets + [save, cmp_]
    return step


def edit_workflow():
    rows = [
        ("Your image", """**IMAGE**: the picture to change: a still from **1-create**, a frame from your film, a render, a photo.

**To change one area**: right-click the image → **Open in MaskEditor**, paint over it, **Save**, and switch **ONLY CHANGE PAINTED AREA** on. The example already has the modern SUV painted.""", 560,
         [("IMAGE", "LoadImage", 460, [("image", "edit_street.png"), ("upload", "image")], "the picture to change (paint here, optional)",
           [("IMAGE", 0), ("MASK", 1)])]),
        ("The change", """**INSTRUCTION**: what to change, like a note to a retoucher: **what** and **where**. With the **PROMPT HELPER** on, a short note is enough (*swap the SUV for a camel cart*): the helper looks at your image and writes the precise instruction.

**CHANGE**: a ready-made edit added to it (night, blue hour, golden hour, rain, fog, winter, period fix, remove people, clean plate, noir, concept art), or *Your own instruction only*.

Small steps beat one long instruction: edit, load the result, edit again.""", 640,
         [("INSTRUCTION", "PrimitiveStringMultiline", 200,
           [("value", "replace the modern silver SUV on the right with a wooden cart loaded with rolled rugs and water jars, a camel harnessed to it")], "your own words", None),
          ("CHANGE", "CustomCombo", 110, combo([n for n, _ in CHANGES]), "a ready-made edit", None)]),
        helper_row("Type a short note (*make it night*, *remove the car*) and it **looks at your image** and writes the exact instruction the edit model follows: what, where, how it is lit, and what must stay the same."),
        ("Options", """**USE REFERENCE IMAGE**: on = the model also sees **REFERENCE IMAGE**; call it *the second image* (*replace the SUV with the vehicle from the second image*). For a product, a prop, an outfit, a face or a style. On, the model tends to bring the reference in even if you don't mention it: keep it off unless you need it.

**ONLY CHANGE PAINTED AREA**: on = the edit is pasted back only where you painted: the rest stays pixel-identical.

**SEED**: randomize = a new variation each run.

**WORK SIZE**: the long side the model works at. **1024** is quick (~20 s); **0** keeps your image's size (sharper on big images, much slower).""", 900,
         [("USE_REFERENCE_IMAGE", "PrimitiveBoolean", 70, [("value", False)], "on = also see the reference", [("USE_REFERENCE", 0)]),
          ("REFERENCE_IMAGE", "LoadImage", 380, [("image", "edit_reference_rover.jpg"), ("upload", "image")], "a second picture", [("REFERENCE", 0)]),
          ("ONLY_CHANGE_PAINTED_AREA", "PrimitiveBoolean", 70, [("value", False)], "on = keep the rest pixel-identical", [("ONLY_MASKED", 0)]),
          ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "same number = same result", None),
          ("WORK_SIZE", "PrimitiveInt", 100, [("value", 1024), ("control_after_generate", "fixed")], "long side in pixels, 0 = your image's", None)])]
    return house_workflow(
        rows,
        shot_hood(lambda g, x, y: qwen21_loaders(g, x, y, why="the edit model", full=True), helper=helper_text("edit_helper"), finish=False,
                  texts=[("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per ready-made edit, CHANGE · Name:: the words")]),
        [edit_instruction_step, edit_model_step, edit_keep_step, before_after_result("edit/edit", "saved to output/edit/")],
        """# Edit · Qwen Image 2.1

Change an existing image with a sentence: **replace**, **add**, **remove**, **restyle**, **relight**, change the season or the time of day, fix a period detail, make a clean plate, bring in a product or prop from another picture. Everything you don't mention stays as it was.

The example is a **continuity fix** from our sample film *The Cartographer*: a desert market street with one modern SUV that doesn't belong in that world, painted in the mask; the edit swaps it for a cart. The **REFERENCE IMAGE** is the film's sand rover, for *replace the SUV with the vehicle from the second image*.

**Qwen Image 2.1** won our side-by-side test for keeping the rest of the picture intact. About **20 seconds** per edit.

**If the result comes back unchanged and over-sharpened**, that seed missed the edit: change **SEED** and run again. We saw it on a dark night shot (seed 7 missed, seed 11 made the change); spelling the change out as a pose or an object helps too.

## Read it left to right
1. **CONTROL PANEL**: your IMAGE, the INSTRUCTION (a short note is enough), a ready-made CHANGE, the PROMPT HELPER, options.
2. **① Write the instruction** (the helper looks at your image) → **② Make the change** → **③ Keep the rest** (only with a painted area) → **④ Result** (`output/edit/`), with before/after.

## Edit again
Load the result (*Load Image (from Outputs)* → `edit/`) and give the next instruction.""",
        next_note="""## Next →

- **Two reference pictures, a person or a face from a reference, text, pixel-exact keep**: **2-edit/edit-ideogram** (Ideogram 4.6, slower).
- **Same subject from other angles**: **2-edit/angles**.
- **New studio light on the same picture** (key, fill, rim in 3D): **2-edit/studio-light**.
- **Fire, smoke, rain, lit by the scene**: **2-edit/add-fx**.
- **The lens and film look**: **7-finish/lens-film-finish (image)**.
- **VFX passes** of the edited image: **3-passes/passes**.""",
        built="""## How this was built

ComfyUI's template **Qwen Image 2.1: Image Edit**, unpacked: the 2.1 model with its speed-up cache, Qwen3-VL 8B as the text model (it reads your image too), *Text Encode Qwen Image 2.1* making the conditioning **and** the starting latent from your image(s), 25 steps at CFG 1.

The template's prompt enhancer is replaced by the library's helper (Local or Qwen) with edit-specific instructions that look at your image. Added: CHANGE presets, the reference toggle (two encoders + switches) and the paint-to-limit paste-back.

**Try this**: USE REFERENCE IMAGE on with *replace the SUV with the vehicle from the second image*; CHANGE *Night* with an empty INSTRUCTION; KSampler steps 25 → 12 (faster, a bit rougher); WORK SIZE 0 on a big photo.""",
        license_="Qwen Research License (Qwen Image 2.1): research and non-commercial use.")


# ============================================================================
# Angles (Qwen Edit 2511 + Multiple-Angles LoRA)
# ============================================================================

VIEWS = [("front", 0), ("right", 90), ("back", 180), ("left", 270)]


def angles_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "qwen_image_edit_2511_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads Qwen Image Edit 2511",
                  models=hf("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors", "diffusion_models"))
    angles = g.node("LoraLoaderModelOnly", (x, y + 140), (440, 110), [("lora_name", "qwen-image-edit-2511-multiple-angles-lora.safetensors"), ("strength_model", 1.0)],
                    what="adds the Multiple Angles LoRA (camera moves)",
                    models=[{"name": "qwen-image-edit-2511-multiple-angles-lora.safetensors", "directory": "loras",
                             "url": "https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/resolve/main/qwen-image-edit-2511-multiple-angles-lora.safetensors"}])
    shift = g.node("ModelSamplingAuraFlow", (x, y + 300), (440, 80), [("shift", 3.1), ("sampling", "flow")], what="the noise schedule (shift 3.1)")
    norm = g.node("CFGNorm", (x, y + 420), (440, 80), [("strength", 1.0), ("pre_cfg", False)], what="keeps the colours steady")
    light = g.node("LoraLoaderModelOnly", (x, y + 540), (440, 110), [("lora_name", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"), ("strength_model", 1.0)],
                   what="adds the Lightning LoRA (4 steps instead of 40)",
                   models=[{"name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "directory": "loras",
                            "url": "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"}])
    clip = g.node("CLIPLoader", (x, y + 700), (440, 110), [("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  what="loads the text model (Qwen 2.5 VL 7B)",
                  models=hf("Comfy-Org/HunyuanVideo_1.5_repackaged", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 860), (440, 60), [("vae_name", "qwen_image_vae.safetensors")], what="loads the VAE (latent ↔ pixels)",
                 models=hf("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae"))
    for a, b in ((unet, angles), (angles, shift), (shift, norm), (norm, light)):
        g.link(a, 0, b, "model")
    return [unet, angles, shift, norm, light, clip, vae, g.set_("ANGLES_MODEL", light, 0, (x + 470, y + 550)),
            g.set_("CLIP", clip, 0, (x + 470, y + 710)), g.set_("VAE", vae, 0, (x + 470, y + 870))]


def edit_plus(g, pos, what):
    return g.node("TextEncodeQwenImageEditPlus", pos, (360, 170), [("prompt", "")], what=what,
                  sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "image1", "type": "IMAGE", "shape": 7}])


def angles_prepare_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("IMAGE", "CLIP", "VAE"))}
    bx = x + 270
    scale = g.node("FluxKontextImageScale", (bx, y0), (360, 60), [], what="to a size the model likes")
    venc = g.node("VAEEncode", (bx, y0 + 100), (360, 60), [], what="pixels → latent (the starting point)")
    neg = edit_plus(g, (bx, y0 + 200), "the negative prompt (empty)")
    neg_m = g.node("FluxKontextMultiReferenceLatentMethod", (bx, y0 + 410), (360, 80), [("reference_latents_method", "index_timestep_zero")],
                   what="how to treat the reference")
    g.link(gets["IMAGE"], 0, scale, "image")
    g.link(scale, 0, venc, "pixels")
    g.link(gets["VAE"], 0, venc, "vae")
    g.link(gets["CLIP"], 0, neg, "clip")
    g.link(gets["VAE"], 0, neg, "vae")
    g.link(scale, 0, neg, "image1")
    g.link(neg, 0, neg_m, "conditioning")
    note = flow_note(g, x, y, 630, "Your subject is resized to a size Qwen Edit was trained on and encoded as the **starting latent**; the empty negative prompt sees it too.")
    members = [note, *gets.values(), scale, venc, neg, neg_m, g.set_("SCALED", scale, 0, (bx, y0 + 530)), g.set_("START_LATENT", venc, 0, (bx, y0 + 580)),
               g.set_("NEGATIVE", neg_m, 0, (bx, y0 + 630))]
    g.group(f"{num} Prepare the subject", members, G_FLOW)
    return members


def angles_views_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("CAMERA_PROMPT", "EXTRA", "SEED", "SCALED", "START_LATENT", "NEGATIVE", "ANGLES_MODEL", "CLIP", "VAE"))}
    members, decoded = [], {}
    for i, (name, deg) in enumerate([("your camera", None)] + VIEWS):
        cx = x + 270 + i * 400
        col = []
        if deg is None:
            src, slot = gets["CAMERA_PROMPT"], 0
        else:
            cam = g.node("CameraAngle", (cx, y0), (360, 160), [("horizontal_angle", deg), ("vertical_angle", 0), ("zoom", 5.0), ("view", "")],
                         what=f"the {name} view ({deg}°)")
            src, slot = cam, 1
            col.append(cam)
        join = g.node("StringConcatenate", (cx, y0 + 200), (360, 150), [("string_a", ""), ("string_b", ""), ("delimiter", ". ")],
                      what=f"{name}: the angle + EXTRA")
        pos = edit_plus(g, (cx, y0 + 390), f"{name}: encode with the subject")
        pos_m = g.node("FluxKontextMultiReferenceLatentMethod", (cx, y0 + 600), (360, 80), [("reference_latents_method", "index_timestep_zero")],
                       what="how to treat the reference")
        ks = g.node("KSampler", (cx, y0 + 720), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 4), ("cfg", 1.0),
                                                              ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what=f"{name}: 4 steps")
        dec = g.node("VAEDecode", (cx, y0 + 1060), (360, 60), [], what="latent → pixels")
        g.link(src, slot, join, "string_a", "STRING")
        g.link(gets["EXTRA"], 0, join, "string_b", "STRING")
        g.link(gets["CLIP"], 0, pos, "clip")
        g.link(gets["VAE"], 0, pos, "vae")
        g.link(gets["SCALED"], 0, pos, "image1")
        g.link(join, 0, pos, "prompt", "STRING")
        g.link(pos, 0, pos_m, "conditioning")
        g.link(gets["ANGLES_MODEL"], 0, ks, "model")
        g.link(pos_m, 0, ks, "positive")
        g.link(gets["NEGATIVE"], 0, ks, "negative")
        g.link(gets["START_LATENT"], 0, ks, "latent_image")
        g.link(gets["SEED"], 0, ks, "seed", "INT")
        g.link(ks, 0, dec, "samples")
        g.link(gets["VAE"], 0, dec, "vae")
        decoded[name] = dec
        members += col + [join, pos, pos_m, ks, dec]
    sx = x + 270 + 5 * 400
    stitches = [g.node("ImageStitch", (sx, y0 + i * 200), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16),
                                                                       ("spacing_color", "white")], what=w)
                for i, w in enumerate(("front | right", "+ back", "+ left: the sheet"))]
    gt = g.get("TURNAROUND", (sx, y0 + 620))
    pick = g.node("ComfySwitchNode", (sx, y0 + 680), (340, 100), [("switch", False)], what="TURNAROUND SHEET on = the sheet")
    g.link(decoded["front"], 0, stitches[0], "image1")
    g.link(decoded["right"], 0, stitches[0], "image2")
    g.link(stitches[0], 0, stitches[1], "image1")
    g.link(decoded["back"], 0, stitches[1], "image2")
    g.link(stitches[1], 0, stitches[2], "image1")
    g.link(decoded["left"], 0, stitches[2], "image2")
    g.link(decoded["your camera"], 0, pick, "on_false")
    g.link(stitches[2], 0, pick, "on_true")
    g.link(gt, 0, pick, "switch", "BOOLEAN")
    note = flow_note(g, x, y, sx + 340 - x, """Five columns: **your CAMERA ANGLE**, and **front / right / back / left** for the sheet. Each turns its angle into words the angles LoRA understands (*right side view, eye level, medium shot*), adds **EXTRA INSTRUCTION**, encodes it with your subject and draws it in 4 steps. The switch on the right only asks for what it needs: with TURNAROUND SHEET off, **only your angle runs**; on, the four views are stitched into a sheet.""")
    members = [note, *gets.values(), *members, *stitches, gt, pick, g.set_("FINAL_IMAGE", pick, 0, (sx, y0 + 820))]
    g.group(f"{num} Draw the view(s) (4 steps each)", members, G_FLOW)
    return members


def angles_result_step(g, x, y, num):
    gf = g.get("FINAL_IMAGE", (x, 0))
    save = g.node("SaveImage", (x + 270, 0), (1000, 1100), [("filename_prefix", "angles/view")], what="saved to output/angles/")
    g.link(gf, 0, save, "images")
    g.group(f"{num} Result", [gf, save], G_RESULT)
    return [gf, save]


def angles_workflow():
    rows = [
        ("Your subject", """**SUBJECT**: one clear subject (a person, product, building, room), well lit, ideally on a plain background. Full body for characters.

A result from **1-create** (Load Image (from Outputs)) or any photo.""", 480,
         [("SUBJECT", "LoadImage", 420, [("image", "angles_ada.jpg"), ("upload", "image")], "the subject", [("IMAGE", 0)])]),
        ("The camera", """**CAMERA ANGLE**: drag the camera in the 3D preview, or type:
- **horizontal**: 0 front, 90 right side, 180 back, 270 left side
- **vertical**: negative = from below, positive = from above
- **zoom**: 0 wide … 10 close-up

**EXTRA INSTRUCTION** (optional): anything else, *keep the satchel visible*, *she holds the compass in one hand*.

**TURNAROUND SHEET**: on = front, right, back and left side by side (about 26 s), for **5-sheets**.

**SEED**: a view drifts (a side view half turned to the back)? Run again with another seed.""", 860,
         [("CAMERA_ANGLE", "CameraAngle", 420, [("horizontal_angle", 90), ("vertical_angle", 0), ("zoom", 5.0), ("view", "")], "where the camera is",
           [("CAMERA_PROMPT", 1)]),
          ("EXTRA_INSTRUCTION", "PrimitiveStringMultiline", 130, [("value", "")], "anything else (optional)", [("EXTRA", 0)]),
          ("TURNAROUND_SHEET", "PrimitiveBoolean", 70, [("value", False)], "on = four views as a sheet", [("TURNAROUND", 0)]),
          ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "same number = same view", None)])]
    return house_workflow(
        rows, models_hood(angles_loaders), [angles_prepare_step, angles_views_step, angles_result_step],
        """# Angles · Qwen Image Edit 2511 + Multiple Angles

See the same subject (a person, product, building, room) from a **new camera angle**: from the side, from behind, from above, closer or wider. Identity, clothes and details are kept. Or a **turnaround sheet**: front, right, back, left.

**Why this model:** we tested Qwen Image 2.1 on the same job. It manages a close-up, but its *side view* barely turns and *from above* doesn't move the camera; Qwen Edit 2511 with the **Multiple Angles LoRA** turns to the exact angle you set.

## Read it left to right
1. **CONTROL PANEL**: your SUBJECT and the CAMERA.
2. **① Prepare the subject** → **② Draw the view(s)** → **③ Result** (`output/angles/`).

About **10 seconds** per view (4-step Lightning LoRA).""",
        next_note="""## Next →

- **Character and environment sheets**: **5-sheets** builds on the turnaround.
- **Change something in a view**: **2-edit/edit**.
- **Make a view move**: **4-video**.""",
        built="""## How this was built

ComfyUI's template **Generate Multiple Angles with 3D Camera Node** (Qwen Edit 2511 + Multiple Angles LoRA), unpacked: a chain of model patches (the angles LoRA, *ModelSamplingAuraFlow* 3.1, *CFGNorm*, the 4-step **Lightning** LoRA), *Flux Kontext Image Scale*, *Text Encode Qwen Image Edit Plus* with the subject as image1, 4 steps at CFG 1.

Added: the turnaround (four fixed *Camera Angle* nodes stitched into a sheet) behind a lazy switch.

**Try this**: vertical 45 (from above); zoom 9 (close-up); horizontal 135 (back three-quarter); EXTRA *she looks over her shoulder*.""",
        license_="Apache 2.0 (Qwen Image Edit 2511, its Lightning and Multiple-Angles LoRAs).")


def build():
    return [(WORKFLOWS / "2-edit/edit/Edit (Qwen Image 2.1).json", edit_workflow()),
            (WORKFLOWS / "2-edit/angles/Angles (Qwen Edit 2511).json", angles_workflow())]
