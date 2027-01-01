"""2-edit, in the house layout: change an existing image (Qwen Image 2.1) and see it from new angles (Qwen Image Edit 2511 +
Multiple-Angles LoRA: tested against Qwen Image 2.1 on 2026-12-18, only 2511 + the LoRA turns the camera to an exact angle)."""
from blocks import (G_FLOW, flow_note, house_workflow, models_hood)
from lesson_style import house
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
    ("Bomb damage, same light", "Add heavy bomb damage to this exact photo, as if just after an air raid, and change nothing else about it: the same light, sky, clouds, "
     "shadows and colours. Collapsed roofs, cracked brick walls, blown-out windows black inside, scorch marks, rubble, broken bricks and dust over the road and "
     "the pavements. Every vehicle stays where it is in its own colour, dented and dusty with shattered windows. Nobody is in the picture: the place is deserted. "
     "Clear air: no smoke, no fire, no haze. Every object stays in exactly the same place."),
    ("Period fix", "Remove every modern object (cars, signs, antennas, cables, plastic) and replace it with a period-correct equivalent."),
    ("Remove people", "Remove all the people, filling in the background naturally where they were."),
    ("Clean plate", "Remove the main subject completely and fill in the background behind it naturally: a clean plate."),
    ("Black and white noir", "Turn it into a black-and-white film noir frame: high-contrast monochrome, hard key light, deep blacks."),
    ("Concept art painting", "Turn it into a painterly concept-art illustration for a film, loose confident brush strokes, keeping the composition and the light."),
    ("Anime background", "Turn it into hand-painted anime background art, clean shapes and soft gradients, keeping the composition."),
]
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
        ("Your subject", """**SUBJECT**: one clear subject (a person, product, building, room), well lit, ideally on a plain or dark, empty background. Full body for characters.

A result from **1-create** (Load Image (from Outputs)) or any photo.""", 480,
         [("SUBJECT", "LoadImage", 420, [("image", "angles_knight.jpg"), ("upload", "image")], "the subject", [("IMAGE", 0)])]),
        ("The camera", """**CAMERA ANGLE**: drag the camera in the 3D preview, or type:
- **horizontal**: 0 front, 90 right side, 180 back, 270 left side
- **vertical**: negative = from below, positive = from above
- **zoom**: 0 wide … 10 close-up

**EXTRA INSTRUCTION** (optional): anything else, *keep the sword in his hands*, *the cloak blows in the wind*.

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

**Try this**: vertical 45 (from above); zoom 9 (close-up); horizontal 135 (back three-quarter); EXTRA *he looks over his shoulder*.""",
        license_="Apache 2.0 (Qwen Image Edit 2511, its Lightning and Multiple-Angles LoRAs).")


def build():
    return [(WORKFLOWS / "2-edit/angles/Angles (Qwen Edit 2511).json", house(angles_workflow(), "angles/view"))]
