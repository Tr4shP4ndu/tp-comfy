"""2-edit: change an existing image (Qwen Image 2.1 Edit) and see it from new angles (Qwen Image Edit 2511 + Multiple-Angles LoRA)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX, SX = 430, 830


def edit_workflow():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Edit · Qwen Image 2.1

Change an existing image with a sentence: **replace**, **add**, **remove**, **restyle**, **relight**, change clothes, add text, put someone or something from another picture into it. Everything you don't mention stays as it was.

**Qwen Image 2.1 Edit** won our side-by-side test for keeping the rest of the picture intact. About **20 seconds** per edit at the default work size.

## How to use it
1. **① Image**: the picture to change (a library result: swap in *Load Image (from Outputs)*).
2. **② Instruction**: what to change, as one or two clear sentences.
3. **③ Options**, all optional:
   - **USE REFERENCE IMAGE**: also give it a second picture ("put the fox from the second image on the counter").
   - **ONLY CHANGE PAINTED AREA**: paint a mask on the image (right-click → Open in MaskEditor) and only that area is replaced, the rest stays pixel-identical.
4. **Run**. Result and before/after on the right, saved to `output/edit/`.

## Edit again
Happy with it? Load the result (*Load Image (from Outputs)* → `edit/`) and give the next instruction. Small steps beat one long instruction.""", title="START HERE")

    # ① Image
    n1 = g.note((0, 0), (400, 420), """**The image to change.** Any photo, render or library result.

- **choose file to upload**, or drag an image onto the node.
- For **ONLY CHANGE PAINTED AREA**: right-click this node → **Open in MaskEditor**, paint over the area, **Save**. The painted mask travels with the image.""", title="Your image")
    load = g.node("LoadImage", (CX, 0), (520, 440), [("image", "edit_cafe.jpg"), ("upload", "image")], title="IMAGE", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 470))
    s_mask = g.set_("MASK", load, 1, (CX + 260, 470))
    g.group("① Image", [n1, load, s_img, s_mask], G_STEP)

    # ② Instruction
    y = 620
    n2 = g.note((0, y), (400, 420), """**Write it like an instruction to a retoucher.**

- Say **what** and **where**: *Replace the chalkboard sign with a potted cactus.*
- Text goes in quotes: *Add a pink neon sign on the back wall that reads "OPEN LATE".*
- End with *Keep everything else the same.* It helps.
- References: *the fox from the second image*, *the jacket from image 2*.
- Other ideas: *make it night*, *change the season to winter*, *remove the people in the background*, *turn it into a watercolor*, *make him smile*.""",
               title="How to write the instruction")
    instr = g.node("PrimitiveStringMultiline", (CX, y), (520, 260),
                   [("value", "Replace the chalkboard sign with a small potted cactus in a terracotta pot. Keep everything else the same.")],
                   title="INSTRUCTION", style=USER)
    s_instr = g.set_("INSTRUCTION", instr, 0, (CX, y + 290))
    g.group("② Instruction", [n2, instr, s_instr], G_STEP)

    # ③ Options
    y = 1200
    n3 = g.note((0, y), (400, 560), """**USE REFERENCE IMAGE**: on = the model also sees **REFERENCE IMAGE** (refer to it as *the second image*). Use it to bring in a person, product, outfit or style.

**ONLY CHANGE PAINTED AREA**: on = the edit is pasted back only where you painted (with a soft edge), so the rest is untouched. Paint the mask first.

**SEED**: randomize = a new variation each run; fixed = repeat.

**WORK SIZE**: the size the model works at (long side about this many pixels). **1024** is fast (~20 s); **0** keeps your image's own size: sharper on big images, but much slower (2.5 MP ≈ 2.5 min).""",
               title="Options")
    use_ref = g.node("PrimitiveBoolean", (CX, y), (400, 70), [("value", False)], title="USE REFERENCE IMAGE", style=USER)
    ref = g.node("LoadImage", (CX, y + 110), (400, 380), [("image", "edit_reference_fox.jpg"), ("upload", "image")], title="REFERENCE IMAGE", style=USER)
    masked = g.node("PrimitiveBoolean", (CX + 440, y), (380, 70), [("value", False)], title="ONLY CHANGE PAINTED AREA", style=USER)
    seed = g.node("PrimitiveInt", (CX + 440, y + 110), (380, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    size = g.node("PrimitiveInt", (CX + 440, y + 240), (380, 90), [("value", 1024), ("control_after_generate", "fixed")], title="WORK SIZE", style=USER)
    s_use = g.set_("USE_REFERENCE", use_ref, 0, (CX + 440, y + 380))
    s_ref = g.set_("REFERENCE", ref, 0, (CX + 440, y + 430))
    s_masked = g.set_("ONLY_MASKED", masked, 0, (CX + 440, y + 480))
    s_seed = g.set_("SEED", seed, 0, (CX + 680, y + 380))
    s_size = g.set_("WORK_SIZE", size, 0, (CX + 680, y + 430))
    g.group("③ Options", [n3, use_ref, ref, masked, seed, size, s_use, s_ref, s_masked, s_seed, s_size], G_STEP)

    # ---- under the hood: model
    HY = 1980
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "qwen_image_2.1_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Qwen-Image-2.1", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models"))
    cache = g.node("QwenImage21Cache", (0, HY + 130), (420, 100), [("device", "auto"), ("dtype", "default")], title="Qwen 2.1 cache (speed-up)")
    clip = g.node("CLIPLoader", (0, HY + 270), (420, 110), [("clip_name", "qwen3vl_8b_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/Qwen-Image-2.1", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (0, HY + 420), (420, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")],
                 models=hf("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    g.link(unet, 0, cache, "model")

    x = 470
    gi, gr, gt, gw, gu, gs = (g.get(n, (x, HY + i * 50)) for i, n in
                              enumerate(("IMAGE", "REFERENCE", "INSTRUCTION", "WORK_SIZE", "USE_REFERENCE", "SEED")))
    x = 730
    enc_sockets = [{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                   {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}]
    enc1 = g.node("TextEncodeQwenImage21", (x, HY), (400, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                  title="Encode: image + instruction", sockets=enc_sockets[:2] + enc_sockets[3:])
    enc2 = g.node("TextEncodeQwenImage21", (x, HY + 240), (400, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                  title="Encode: image + reference + instruction", sockets=enc_sockets)
    for enc in (enc1, enc2):
        g.link(clip, 0, enc, "clip")
        g.link(gi, 0, enc, "images.image_1")
        g.link(vae, 0, enc, "vae")
        g.link(gt, 0, enc, "prompt", "STRING")
        g.link(gw, 0, enc, "resolution", "INT")
    g.link(gr, 0, enc2, "images.image_2")
    sw = [g.node("ComfySwitchNode", (x + 440, HY + i * 130), (320, 100), [("switch", False)], title=f"USE REFERENCE? · {part}")
          for i, part in enumerate(("positive", "negative", "latent"))]
    for i, s in enumerate(sw):
        g.link(enc1, i, s, "on_false")
        g.link(enc2, i, s, "on_true")
        g.link(gu, 0, s, "switch", "BOOLEAN")
    ks = g.node("KSampler", (x + 800, HY), (360, 300),
                [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0), ("sampler_name", "euler"),
                 ("scheduler", "simple"), ("denoise", 1.0)], title="Sample · 25 steps")
    dec = g.node("VAEDecode", (x + 800, HY + 340), (360, 50), [])
    g.link(cache, 0, ks, "model")
    g.link(sw[0], 0, ks, "positive")
    g.link(sw[1], 0, ks, "negative")
    g.link(sw[2], 0, ks, "latent_image")
    g.link(gs, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    s_edit = g.set_("EDITED", dec, 0, (x + 800, HY + 430))
    g.group("Model · Qwen Image 2.1 Edit (25 steps)", [unet, cache, clip, vae, gi, gr, gt, gw, gu, gs, enc1, enc2] + sw + [ks, dec, s_edit], G_HOOD)

    # ---- under the hood: paste back only the painted area
    mx = 2280
    ge, gi2, gm, go = (g.get(n, (mx, HY + i * 50)) for i, n in enumerate(("EDITED", "IMAGE", "MASK", "ONLY_MASKED")))
    fit = g.node("ResizeImageMaskNode", (mx + 260, HY), (340, 130), [("resize_type", "match size"), ("resize_type.crop", "disabled"), ("scale_method", "lanczos")],
                 title="Edited → original size",
                 sockets=[{"name": "input", "type": "*"}, {"name": "resize_type.match", "type": "IMAGE,MASK"}])
    grow = g.node("GrowMaskWithBlur", (mx + 260, HY + 170), (340, 300), [("expand", 8), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 8.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], title="Grow + soften the mask")
    comp = g.node("ImageCompositeMasked", (mx + 640, HY), (340, 160), [("x", 0), ("y", 0), ("resize_source", False)], title="Paste the edit inside the mask")
    pick = g.node("ComfySwitchNode", (mx + 640, HY + 200), (340, 100), [("switch", False)], title="ONLY CHANGE PAINTED AREA? pasted : full edit")
    g.link(ge, 0, fit, "input")
    g.link(gi2, 0, fit, "resize_type.match")
    g.link(gm, 0, grow, "mask")
    g.link(gi2, 0, comp, "destination")
    g.link(fit, 0, comp, "source")
    g.link(grow, 0, comp, "mask")
    g.link(ge, 0, pick, "on_false")
    g.link(comp, 0, pick, "on_true")
    g.link(go, 0, pick, "switch", "BOOLEAN")
    s_final = g.set_("FINAL_IMAGE", pick, 0, (mx + 640, HY + 340))
    g.group("Only the painted area (when switched on)", [ge, gi2, gm, go, fit, grow, comp, pick, s_final], G_HOOD)

    # Result
    RX = 1460
    gf = g.get("FINAL_IMAGE", (RX, 0))
    gb = g.get("IMAGE", (RX, 1140))
    gf2 = g.get("FINAL_IMAGE", (RX, 1190))
    save = g.node("SaveImage", (RX + 260, 0), (900, 1080), [("filename_prefix", "edit/edit")], title="RESULT (saved to output/edit/)")
    cmp_ = g.node("ImageCompare", (RX + 260, 1140), (900, 700), [], title="Before / after (drag the slider)")
    g.link(gf, 0, save, "images")
    g.link(gb, 0, cmp_, "image_a")
    g.link(gf2, 0, cmp_, "image_b")
    g.group("④ Result", [gf, gb, gf2, save, cmp_], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Model group**: the Qwen Image 2.1 edit model reads your image *and* your instruction together, then redraws the image with the change.
- Two **encoders**: one sees only your image, one also sees the reference. Three **switches** pick which one the sampler uses (USE REFERENCE IMAGE); the other encoder never runs.
- **Only the painted area**: the edit is resized back to your image's size and pasted through your mask, grown and softened by Grow Mask With Blur (the technique from Tutorial 06). With the toggle off, the full edit goes to the result.

Nothing to change here for normal use.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Qwen Research License (Qwen Image 2.1): research and non-commercial use.",
        "built_note": """## How this was built

Started from ComfyUI's template **Qwen Image 2.1: Image Edit**, unpacked:

- **UNETLoader → QwenImage21Cache**: the 2.1 model with its speed-up cache.
- **CLIPLoader** (Qwen3-VL 8B): a vision-language model: it *reads your image* as well as the instruction.
- **TextEncodeQwenImage21**: makes the conditioning **and** the starting latent from your image(s); *resolution* = WORK SIZE.
- **KSampler**: 25 steps, cfg 1, euler.

Left out from the template: its prompt enhancer (a 9B model that rewrites your instruction).
Added: the reference toggle (two encoders + switches) and the paint-to-limit paste-back.

Compared with **Qwen Image Edit 2511** (used in *angles*): 2511 is faster (4 steps with the Lightning LoRA) and has more community LoRAs; 2.1 keeps the untouched parts more faithfully.

**Try this**: steps 25 → 12 (faster, a bit rougher); WORK SIZE 0 on a big photo; an instruction with two changes vs two runs with one change each.""",
        "next_note": """## Next →

- **Same subject from other angles**: **2-edit/angles**.
- **VFX passes** of the edited image: **3-passes/passes**.
- **Keep editing**: Load Image (from Outputs) → `edit/…`, new instruction.

Results: `output/edit/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


def angles_workflow():
    g = Graph()
    g.note((-660, -60), (600, 1150), """# Angles · Qwen Image Edit 2511 + Multiple Angles

See the same subject (a person, product, building, room) from a **new camera angle**: from the side, from behind, from above, closer or wider. The identity, clothes and details are kept.

## How to use it
1. **① Subject**: a clear picture of the subject. A plain background works best for characters and products.
2. **② Camera**: drag the camera in **CAMERA ANGLE**'s 3D preview, or type the angles:
   - **horizontal**: 0 front, 90 right side, 180 back, 270 left side
   - **vertical**: negative = from below, positive = from above
   - **zoom**: 0 wide … 10 close-up
3. **TURNAROUND SHEET** on: instead of one view, it renders **front, right, back, left** and lays them out as a sheet (for character and product sheets, see 5-sheets).
4. **Run**. Saved to `output/angles/`.

About **10 seconds** per view (4-step Lightning LoRA).""", title="START HERE")

    n1 = g.note((0, 0), (400, 380), """**The subject.** One clear subject, well lit, ideally on a plain background. Full body for characters.

Use a result from **1-create** (Load Image (from Outputs)) or any photo.""", title="Your subject")
    load = g.node("LoadImage", (CX, 0), (520, 400), [("image", "angles_character.jpg"), ("upload", "image")], title="SUBJECT", style=USER)
    s_img = g.set_("IMAGE", load, 0, (CX, 430))
    g.group("① Subject", [n1, load, s_img], G_STEP)

    y = 580
    n2 = g.note((0, y), (400, 500), """**CAMERA ANGLE** writes the shot as words the angles LoRA understands (e.g. *right side view, slightly from above, medium shot*). Drag in the 3D preview or type numbers.

**EXTRA INSTRUCTION** (optional): anything else, e.g. *keep the backpack visible*.

**TURNAROUND SHEET**: on = four views (0°, 90°, 180°, 270°) at the same height and zoom, side by side. About 26 s.

Views aren't always perfect (a side view can drift towards a back view): run again with another **SEED**, or fix one view on its own and swap it in.""", title="Camera")
    cam = g.node("CameraAngle", (CX, y), (520, 420), [("horizontal_angle", 90), ("vertical_angle", 0), ("zoom", 5.0), ("view", "")],
                 title="CAMERA ANGLE", style=USER)
    extra = g.node("PrimitiveStringMultiline", (CX, y + 460), (520, 120), [("value", "")], title="EXTRA INSTRUCTION (optional)", style=USER)
    sheet = g.node("PrimitiveBoolean", (CX, y + 620), (520, 70), [("value", False)], title="TURNAROUND SHEET", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 730), (520, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    s_cam = g.set_("CAMERA_PROMPT", cam, 1, (CX, y + 860))
    s_extra = g.set_("EXTRA", extra, 0, (CX + 260, y + 860))
    s_sheet = g.set_("TURNAROUND", sheet, 0, (CX, y + 910))
    s_seed = g.set_("SEED", seed, 0, (CX + 260, y + 910))
    g.group("② Camera", [n2, cam, extra, sheet, seed, s_cam, s_extra, s_sheet, s_seed], G_STEP)

    # ---- model: Qwen Edit 2511 + Lightning + angles LoRA
    HY = 1700
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "qwen_image_edit_2511_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/Qwen-Image-Edit_ComfyUI", "split_files/diffusion_models/qwen_image_edit_2511_int8_convrot.safetensors", "diffusion_models"))
    angles_lora = g.node("LoraLoaderModelOnly", (0, HY + 130), (420, 90),
                         [("lora_name", "qwen-image-edit-2511-multiple-angles-lora.safetensors"), ("strength_model", 1.0)], title="Multiple Angles LoRA",
                         models=[{"name": "qwen-image-edit-2511-multiple-angles-lora.safetensors", "directory": "loras",
                                  "url": "https://huggingface.co/fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA/resolve/main/qwen-image-edit-2511-multiple-angles-lora.safetensors"}])
    shift = g.node("ModelSamplingAuraFlow", (0, HY + 260), (420, 80), [("shift", 3.1), ("sampling", "flow")])
    norm = g.node("CFGNorm", (0, HY + 380), (420, 80), [("strength", 1.0), ("pre_cfg", False)])
    light = g.node("LoraLoaderModelOnly", (0, HY + 500), (420, 90),
                   [("lora_name", "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"), ("strength_model", 1.0)], title="Lightning LoRA (4 steps)",
                   models=[{"name": "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", "directory": "loras",
                            "url": "https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning/resolve/main/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"}])
    clip = g.node("CLIPLoader", (0, HY + 630), (420, 110), [("clip_name", "qwen_2.5_vl_7b_fp8_scaled.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf("Comfy-Org/HunyuanVideo_1.5_repackaged", "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (0, HY + 780), (420, 60), [("vae_name", "qwen_image_vae.safetensors")],
                 models=hf("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "vae"))
    for a, b in ((unet, angles_lora), (angles_lora, shift), (shift, norm), (norm, light)):
        g.link(a, 0, b, "model")

    x = 470
    gi, gc, ge, gs = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("IMAGE", "CAMERA_PROMPT", "EXTRA", "SEED")))
    scale = g.node("FluxKontextImageScale", (x, HY + 230), (360, 50), [], title="Scale to a size the model likes")
    venc = g.node("VAEEncode", (x, HY + 320), (360, 50), [])
    g.link(gi, 0, scale, "image")
    g.link(scale, 0, venc, "pixels")
    g.link(vae, 0, venc, "vae")
    neg = g.node("TextEncodeQwenImageEditPlus", (x, HY + 420), (360, 160), [("prompt", "")], title="Negative (empty)",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "image1", "type": "IMAGE", "shape": 7}])
    neg_m = g.node("FluxKontextMultiReferenceLatentMethod", (x, HY + 620), (360, 80), [("reference_latents_method", "index_timestep_zero")])
    g.link(clip, 0, neg, "clip")
    g.link(vae, 0, neg, "vae")
    g.link(scale, 0, neg, "image1")
    g.link(neg, 0, neg_m, "conditioning")

    # one view per angle: the camera's own angle, plus four fixed ones for the sheet
    views = [("camera", None)] + [(name, deg) for name, deg in (("front", 0), ("right", 90), ("back", 180), ("left", 270))]
    decoded = {}
    vx = 880
    for i, (name, deg) in enumerate(views):
        cx = vx + i * 400
        nodes = []
        if deg is None:
            prompt_src = gc
        else:
            cam_fixed = g.node("CameraAngle", (cx, HY), (360, 150), [("horizontal_angle", deg), ("vertical_angle", 0), ("zoom", 5.0), ("view", "")],
                               title=f"{name} ({deg}°)")
            prompt_src = cam_fixed
            nodes.append(cam_fixed)
        join = g.node("StringConcatenate", (cx, HY + 190), (360, 140), [("string_a", ""), ("string_b", ""), ("delimiter", ". ")],
                      title=f"{name}: angle + extra instruction")
        pos = g.node("TextEncodeQwenImageEditPlus", (cx, HY + 370), (360, 160), [("prompt", "")], title=f"{name}: encode",
                     sockets=[{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE", "shape": 7}, {"name": "image1", "type": "IMAGE", "shape": 7}])
        pos_m = g.node("FluxKontextMultiReferenceLatentMethod", (cx, HY + 570), (360, 80), [("reference_latents_method", "index_timestep_zero")])
        ks = g.node("KSampler", (cx, HY + 690), (360, 300),
                    [("seed", 7), ("control_after_generate", "fixed"), ("steps", 4), ("cfg", 1.0), ("sampler_name", "euler"),
                     ("scheduler", "simple"), ("denoise", 1.0)], title=f"{name}: 4 steps")
        dec = g.node("VAEDecode", (cx, HY + 1030), (360, 50), [])
        g.link(prompt_src, 1 if deg is not None else 0, join, "string_a", "STRING")
        g.link(ge, 0, join, "string_b", "STRING")
        g.link(clip, 0, pos, "clip")
        g.link(vae, 0, pos, "vae")
        g.link(scale, 0, pos, "image1")
        g.link(join, 0, pos, "prompt", "STRING")
        g.link(pos, 0, pos_m, "conditioning")
        g.link(light, 0, ks, "model")
        g.link(pos_m, 0, ks, "positive")
        g.link(neg_m, 0, ks, "negative")
        g.link(venc, 0, ks, "latent_image")
        g.link(gs, 0, ks, "seed", "INT")
        g.link(ks, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        decoded[name] = dec
        nodes += [join, pos, pos_m, ks, dec]
        if i == 0:
            first_view_nodes = nodes
        else:
            first_view_nodes += nodes
    sx = vx + 5 * 400
    row1 = g.node("ImageStitch", (sx, HY), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                  title="front | right")
    row2 = g.node("ImageStitch", (sx, HY + 200), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                  title="+ back")
    row3 = g.node("ImageStitch", (sx, HY + 400), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16), ("spacing_color", "white")],
                  title="+ left: the sheet")
    gt = g.get("TURNAROUND", (sx, HY + 600))
    pick = g.node("ComfySwitchNode", (sx, HY + 650), (340, 100), [("switch", False)], title="TURNAROUND? sheet : one view")
    g.link(decoded["front"], 0, row1, "image1")
    g.link(decoded["right"], 0, row1, "image2")
    g.link(row1, 0, row2, "image1")
    g.link(decoded["back"], 0, row2, "image2")
    g.link(row2, 0, row3, "image1")
    g.link(decoded["left"], 0, row3, "image2")
    g.link(decoded["camera"], 0, pick, "on_false")
    g.link(row3, 0, pick, "on_true")
    g.link(gt, 0, pick, "switch", "BOOLEAN")
    s_final = g.set_("FINAL_IMAGE", pick, 0, (sx, HY + 790))
    g.group("Model · Qwen Edit 2511 + Angles + Lightning (4 steps per view)",
            [unet, angles_lora, shift, norm, light, clip, vae, gi, gc, ge, gs, scale, venc, neg, neg_m] + first_view_nodes
            + [row1, row2, row3, gt, pick, s_final], G_HOOD)

    RX = 1460
    gf = g.get("FINAL_IMAGE", (RX, 0))
    save = g.node("SaveImage", (RX + 260, 0), (1000, 1100), [("filename_prefix", "angles/view")], title="RESULT (saved to output/angles/)")
    g.link(gf, 0, save, "images")
    g.group("③ Result", [gf, save], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **Models**: Qwen Image Edit 2511, then two LoRAs: **Multiple Angles** (teaches it camera moves) and **Lightning** (4 steps instead of 40).
- **CameraAngle** turns the angle numbers into a shot description; it's joined with your extra instruction and encoded together with the subject image.
- Five sampler columns: your camera angle, and front / right / back / left for the sheet. The switch at the end only asks for what it needs, so with TURNAROUND off **only your angle runs**.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (Qwen Image Edit 2511, its Lightning and Multiple-Angles LoRAs).",
        "built_note": """## How this was built

Started from ComfyUI's template **Generate Multiple Angles with 3D Camera Node** (Qwen Edit 2511 + Multiple Angles LoRA), unpacked:

- **UNETLoader → Multiple Angles LoRA → ModelSamplingAuraFlow (3.1) → CFGNorm → Lightning LoRA**: a chain of model patches. LoRAs are small add-ons that teach a model something new.
- **FluxKontextImageScale**: resizes the subject to a size the model was trained on.
- **TextEncodeQwenImageEditPlus**: encodes the instruction *with* the image (image1); **FluxKontextMultiReferenceLatentMethod** tells the model how to treat that reference.
- **KSampler**: 4 steps, cfg 1 (thanks to Lightning).

Added: the turnaround (four fixed CameraAngle nodes, ImageStitch into a sheet) and the lazy switch.

**Try this**: vertical 45 (from above); zoom 9 (close-up); horizontal 135 (back three-quarter); EXTRA *she is smiling*.""",
        "next_note": """## Next →

- **Character and environment sheets**: **5-sheets** builds on the turnaround.
- **Change something in a view**: **2-edit/edit**.
- **Make a view move**: **4-video**.

Results: `output/angles/`.""",
    }, hood_y=HY, right_x=RX + 1300)
    return g


def build():
    return [(WORKFLOWS / "2-edit/edit/Edit (Qwen Image 2.1).json", edit_workflow()),
            (WORKFLOWS / "2-edit/angles/Angles (Qwen Edit 2511).json", angles_workflow())]
