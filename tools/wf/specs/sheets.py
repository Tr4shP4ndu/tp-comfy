"""5-sheets: character and environment sheets, every panel a camera angle and/or an instruction on Qwen Edit 2511."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
EDIT_SOCKETS = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "image1", "type": "IMAGE", "shape": 7}]


def qwen_angles_models(g, x, y):
    unet = g.node("UNETLoader", (x, y), (420, 90), [("unet_name", "qwen_image_edit_2511_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors", "diffusion_models"))
    angles = g.node("LoraLoaderModelOnly", (x, y + 130), (420, 90), [("lora_name", "qwen-image-edit-2511-multiple-angles-lora.safetensors"), ("strength_model", 1.0)],
                    title="Multiple Angles LoRA", models=[{"name": "qwen-image-edit-2511-multiple-angles-lora.safetensors", "directory": "loras",
                                                          "url": "https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/resolve/main/qwen-image-edit-2511-multiple-angles-lora.safetensors"}])
    shift = g.node("ModelSamplingAuraFlow", (x, y + 260), (420, 80), [("shift", 3.1), ("sampling", "flow")])
    norm = g.node("CFGNorm", (x, y + 380), (420, 80), [("strength", 1.0), ("pre_cfg", False)])
    light = g.node("LoraLoaderModelOnly", (x, y + 500), (420, 90), [("lora_name", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"), ("strength_model", 1.0)],
                   title="Lightning LoRA (4 steps)", models=[{"name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "directory": "loras",
                                                              "url": "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"}])
    clip = g.node("CLIPLoader", (x, y + 630), (420, 110), [("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/HunyuanVideo_1.5_repackaged", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 780), (420, 60), [("vae_name", "qwen_image_vae.safetensors")],
                 models=hf("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae"))
    for a, b in ((unet, angles), (angles, shift), (shift, norm), (norm, light)):
        g.link(a, 0, b, "model")
    return [unet, angles, shift, norm, light, clip, vae], light, clip, vae


def sheet_workflow(spec):
    g = Graph()
    g.note((-660, -60), (600, 1150), spec["start_note"], title="START HERE")

    n1 = g.note((0, 0), (400, 420), spec["subject_note"], title="Your subject")
    load = g.node("LoadImage", (CX, 0), (560, 420), [("image", spec["asset"]), ("upload", "image")], title=spec["subject_title"], style=USER)
    name = g.node("PrimitiveStringMultiline", (CX, 460), (560, 90), [("value", spec["name"])], title="NAME (sheet title)", style=USER)
    s_img = g.set_("SUBJECT", load, 0, (CX, 590))
    s_name = g.set_("NAME", name, 0, (CX + 280, 590))
    g.group("① Subject", [n1, load, name, s_img, s_name], G_STEP)

    y = 760
    n2 = g.note((0, y), (400, 440), spec["variants_note"], title=spec["variants_title"])
    variants, vsets = [], []
    for i, (title, default) in enumerate(spec["variants"]):
        v = g.node("PrimitiveStringMultiline", (CX, y + i * 130), (560, 100), [("value", default)], title=title, style=USER)
        variants.append(v)
        vsets.append(g.set_(f"VARIANT_{i + 1}", v, 0, (CX + 600, y + i * 130 + 30)))
    seed = g.node("PrimitiveInt", (CX, y + 400), (560, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    vsets.append(g.set_("SEED", seed, 0, (CX + 600, y + 430)))
    g.group(f"② {spec['variants_title']}", [n2] + variants + [seed] + vsets, G_STEP)

    HY = y + 680
    models, model, clip, vae = qwen_angles_models(g, 0, HY)
    x = 470
    gi = g.get("SUBJECT", (x, HY))
    gs = g.get("SEED", (x, HY + 50))
    gvars = [g.get(f"VARIANT_{i + 1}", (x, HY + 100 + i * 50)) for i in range(len(spec["variants"]))]
    scale = g.node("FluxKontextImageScale", (x, HY + 300), (360, 50), [])
    venc = g.node("VAEEncode", (x, HY + 390), (360, 50), [])
    neg = g.node("TextEncodeQwenImageEditPlus", (x, HY + 480), (360, 160), [("prompt", "")], title="Negative (empty)", sockets=EDIT_SOCKETS)
    neg_m = g.node("FluxKontextMultiReferenceLatentMethod", (x, HY + 680), (360, 80), [("reference_latents_method", "index_timestep_zero")])
    g.link(gi, 0, scale, "image")
    g.link(scale, 0, venc, "pixels")
    g.link(vae, 0, venc, "vae")
    g.link(clip, 0, neg, "clip")
    g.link(vae, 0, neg, "vae")
    g.link(scale, 0, neg, "image1")
    g.link(neg, 0, neg_m, "conditioning")
    hood = models + [gi, gs] + gvars + [scale, venc, neg, neg_m]

    labelled = []
    for i, panel in enumerate(spec["panels"]):
        cx = 880 + i * 400
        cam = g.node("CameraAngle", (cx, HY), (360, 150), [("horizontal_angle", panel["h"]), ("vertical_angle", panel.get("v", 0)),
                                                          ("zoom", panel.get("zoom", 5.0)), ("view", "")], title=f"{panel['label']}: camera")
        join = g.node("StringConcatenate", (cx, HY + 190), (360, 140), [("string_a", ""), ("string_b", panel.get("text", "")), ("delimiter", ". ")],
                      title=f"{panel['label']}: camera + instruction")
        pos = g.node("TextEncodeQwenImageEditPlus", (cx, HY + 370), (360, 160), [("prompt", "")], title=f"{panel['label']}: encode", sockets=EDIT_SOCKETS)
        pos_m = g.node("FluxKontextMultiReferenceLatentMethod", (cx, HY + 570), (360, 80), [("reference_latents_method", "index_timestep_zero")])
        ks = g.node("KSampler", (cx, HY + 690), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 4), ("cfg", 1.0),
                                                            ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title=f"{panel['label']}: 4 steps")
        dec = g.node("VAEDecode", (cx, HY + 1030), (360, 50), [])
        lab = g.node("AddLabel", (cx, HY + 1120), (360, 300), [("text_x", 16), ("text_y", 10), ("height", 56), ("font_size", 36), ("font_color", "white"),
                                                               ("label_color", "#111111"), ("font", "TTNorms-Black.otf"), ("text", panel["label"]), ("direction", "down")],
                      title=f"{panel['label']}: label")
        g.link(cam, 1, join, "string_a", "STRING")
        if "variant" in panel:
            g.link(gvars[panel["variant"]], 0, join, "string_b", "STRING")
        g.link(clip, 0, pos, "clip")
        g.link(vae, 0, pos, "vae")
        g.link(scale, 0, pos, "image1")
        g.link(join, 0, pos, "prompt", "STRING")
        g.link(pos, 0, pos_m, "conditioning")
        g.link(model, 0, ks, "model")
        g.link(pos_m, 0, ks, "positive")
        g.link(neg_m, 0, ks, "negative")
        g.link(venc, 0, ks, "latent_image")
        g.link(gs, 0, ks, "seed", "INT")
        g.link(ks, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        g.link(dec, 0, lab, "image")
        labelled.append(lab)
        hood += [cam, join, pos, pos_m, ks, dec, lab]

    # layout: rows of four, then the title on top
    sx = 880 + len(spec["panels"]) * 400
    rows = []
    for r in range(0, len(labelled), 4):
        prev = labelled[r]
        for k, nxt in enumerate(labelled[r + 1:r + 4]):
            st = g.node("ImageStitch", (sx, HY + (r // 4) * 640 + k * 190), (340, 160),
                        [("direction", "right"), ("match_image_size", True), ("spacing_width", 12), ("spacing_color", "white")], title=f"row {r // 4 + 1}")
            g.link(prev, 0, st, "image1")
            g.link(nxt, 0, st, "image2")
            hood.append(st)
            prev = st
        rows.append(prev)
    sheet = rows[0]
    for k, row in enumerate(rows[1:]):
        st = g.node("ImageStitch", (sx + 380, HY + k * 190), (340, 160), [("direction", "down"), ("match_image_size", True), ("spacing_width", 12),
                                                                         ("spacing_color", "white")], title="stack the rows")
        g.link(sheet, 0, st, "image1")
        g.link(row, 0, st, "image2")
        hood.append(st)
        sheet = st
    gn = g.get("NAME", (sx + 380, HY + 220))
    title = g.node("AddLabel", (sx + 380, HY + 270), (340, 300), [("text_x", 24), ("text_y", 18), ("height", 110), ("font_size", 72), ("font_color", "white"),
                                                                  ("label_color", "#111111"), ("font", "TTNorms-Black.otf"), ("text", spec["name"]), ("direction", "up")],
                   title="Title")
    g.link(sheet, 0, title, "image")
    g.link(gn, 0, title, "text", "STRING")
    s_sheet = g.set_("SHEET", title, 0, (sx + 380, HY + 610))
    hood += [gn, title, s_sheet]
    g.group(f"Model · Qwen Edit 2511 + Angles + Lightning · {len(spec['panels'])} panels × 4 steps", hood, G_HOOD)

    RX = 1700
    gsh = g.get("SHEET", (RX, 0))
    save = g.node("SaveImage", (RX + 260, 0), (1100, 1200), [("filename_prefix", spec["prefix"])], title="SHEET (saved)")
    g.link(gsh, 0, save, "images")
    g.group("③ Sheet", [gsh, save], G_RESULT)

    g.note((-660, HY - 60), (600, 520), """## Under the hood

The **2-edit/angles** machinery, run once per panel. Each panel column: **CameraAngle** (its view) → joined with its instruction → encoded together with your subject image → 4 sampling steps → decoded → **Add Label** (KJNodes) writes the caption underneath.

**Stitch Images** puts four panels in a row, stacks the rows, and **Add Label** adds the title on top.

All panels share one SEED, so lighting and style stay consistent across the sheet.""", title="Under the hood")
    add_teaching_notes(g, spec["teach"], hood_y=HY, right_x=RX + 1400)
    return g


CHARACTER = {
    "asset": "sheet_character.jpg", "name": "MAYA", "prefix": "sheets/character", "subject_title": "CHARACTER",
    "start_note": """# Character sheet

One picture of a character in, a **model sheet** out: front, right, back and left views, a close-up, and three expressions, labelled, with the character's name on top. The reference that keeps a character consistent across images and video.

## How to use it
1. **① Subject**: one clear picture of the character, full body, plain background if possible. Type the **NAME**.
2. **② Expressions**: three expressions for the close-ups.
3. **Run** (about a minute: 8 panels × 4 steps). Saved to `output/sheets/`.

A panel came out wrong? Run again with another SEED, or fix that view in **2-edit/angles** and swap it in.""",
    "subject_note": """**The character.** Full body, standing, facing roughly forward, evenly lit; a plain background works best.

Make one in **1-create/film-still** or **1-create/anime** (*full-body studio photo of …, plain grey background*), or use any photo or illustration.""",
    "variants_title": "Expressions",
    "variants_note": """**Three expressions** for the close-up panels: a few words each. *smiling warmly*, *laughing*, *surprised, eyebrows raised*, *angry, frowning*, *tired*, *thinking, looking to the side*.

**SEED**: one seed for the whole sheet; change it for a new take of every panel.""",
    "variants": [("EXPRESSION 1", "She is smiling warmly"), ("EXPRESSION 2", "She looks surprised, eyebrows raised, mouth slightly open"),
                 ("EXPRESSION 3", "She looks serious and focused")],
    "panels": [{"label": "FRONT", "h": 0}, {"label": "RIGHT", "h": 90}, {"label": "BACK", "h": 180}, {"label": "LEFT", "h": 270},
               {"label": "CLOSE-UP", "h": 0, "zoom": 9.0, "text": "Head and shoulders, neutral expression"},
               {"label": "EXPRESSION 1", "h": 0, "zoom": 9.0, "variant": 0}, {"label": "EXPRESSION 2", "h": 0, "zoom": 9.0, "variant": 1},
               {"label": "EXPRESSION 3", "h": 0, "zoom": 9.0, "variant": 2}],
    "teach": {
        "license": "Apache 2.0 (Qwen Image Edit 2511 and its LoRAs).",
        "built_note": """## How this was built

The machinery of **2-edit/angles**, generalised: a list of panels, each a camera (CameraAngle: horizontal, vertical, zoom) plus an optional instruction. Close-ups are **zoom 9**; expressions are a close-up plus *She is …*.

**Add Label** and **Stitch Images** do the layout, so the whole sheet comes out of one run.

**Try this**: change an expression; NAME to your character's; a cartoon or 3D character as the subject; zoom 7 for half-body expression panels.""",
        "next_note": """## Next →

- **Bring the character into new scenes**: **2-edit/edit** with *USE REFERENCE IMAGE* (the sheet or one panel as the reference), or **9-shots**.
- **Animate a panel**: **4-video**.
- **An environment for them**: **5-sheets/environment-sheet**.""",
    },
}

ENVIRONMENT = {
    "asset": "sheet_library.jpg", "name": "THE OLD LIBRARY", "prefix": "sheets/environment", "subject_title": "ENVIRONMENT",
    "start_note": """# Environment sheet

One picture of a place in, a **location sheet** out: the original view, the reverse angle, both sides, a top-down view, and three moods (night, golden hour, rain), labelled. For planning shots and keeping a location consistent.

## How to use it
1. **① Subject**: one wide picture of the place, ideally without people. Type the **NAME**.
2. **② Moods**: three lighting or weather variations.
3. **Run** (about a minute). Saved to `output/sheets/`.

Unseen parts of the place (behind the camera) are invented, in the same style: check the reverse angle against your idea of the space.""",
    "subject_note": """**The place.** A wide establishing view, interior or exterior, without people if possible.

Make one in **1-create/architecture** (*Wide shot of an empty …, no people*), or use a photo or concept art.""",
    "variants_title": "Moods",
    "variants_note": """**Three moods** for the bottom row, written as edits: *Make it night, lit only by the desk lamps*, *Golden hour sunlight through the windows*, *It's raining heavily outside, grey light*, *Covered in snow*, *Abandoned, dusty, cobwebs*.

**SEED**: one for the whole sheet.""",
    "variants": [("MOOD 1", "Make it night, lit only by the warm desk lamps and moonlight through the windows"),
                 ("MOOD 2", "Golden hour: low warm sunlight streaming through the windows"),
                 ("MOOD 3", "It is raining heavily outside: rain streaks run down the window glass, cool grey daylight, the room itself stays dry")],
    "panels": [{"label": "ESTABLISHING", "h": 0, "zoom": 3.0, "text": "Keep the same view"}, {"label": "REVERSE", "h": 180, "zoom": 3.0},
               {"label": "LEFT", "h": 270, "zoom": 3.0}, {"label": "RIGHT", "h": 90, "zoom": 3.0},
               {"label": "TOP-DOWN", "h": 0, "v": 60, "zoom": 2.0}, {"label": "MOOD 1", "h": 0, "zoom": 3.0, "variant": 0},
               {"label": "MOOD 2", "h": 0, "zoom": 3.0, "variant": 1}, {"label": "MOOD 3", "h": 0, "zoom": 3.0, "variant": 2}],
    "teach": {
        "license": "Apache 2.0 (Qwen Image Edit 2511 and its LoRAs).",
        "built_note": """## How this was built

The same panel machinery as the character sheet, with scene cameras: **zoom 3** (wide), **horizontal 180** for the reverse angle, **vertical 60** for top-down. The mood panels are the original view plus an edit instruction.

**Try this**: add a panel idea of your own by changing a MOOD to *as a miniature model on a table*; vertical 30 for a high angle; your own concept art as the subject.""",
        "next_note": """## Next →

- **Put a character in it**: **2-edit/edit** with a reference image, or **9-shots**.
- **Animate a view**: **4-video** (a slow push-in on the establishing shot).
- **Passes of a view** for VFX set-up: **3-passes/passes**.""",
    },
}


def build():
    return [(WORKFLOWS / "5-sheets/character-sheet/Character sheet (Qwen Edit 2511).json", sheet_workflow(CHARACTER)),
            (WORKFLOWS / "5-sheets/environment-sheet/Environment sheet (Qwen Edit 2511).json", sheet_workflow(ENVIRONMENT))]
