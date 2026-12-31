"""2-edit/edit-ideogram, in the house layout: change an existing image with Ideogram 4.6 Dev (bf16), with up to two reference
pictures, Snapback (only the pixels that changed are kept) and SAM 3.1 to limit the change to an area named in a word.

One pipeline in place of the nine copies of the community "Ideogram 4.6 all in one" workflow, core nodes only. Tested on the
3090 on 2026-12-22 against 2-edit/edit (Qwen Image 2.1): outside the edited coat Ideogram + Snapback moved the picture by
1.5/255 on average (0.1% of the pixels by more than 10), Qwen by 8.6/255 (26%)."""
from blocks import G_FLOW, MATH1, combo, flow_note, helper_text, house_workflow, library_text, math_sockets, models_hood, prompt_step, qwen_loader
from specs.models import ideogram_loaders
from wf import G_RESULT, WORKFLOWS, hf

PRESETS = [
    ("Your own instruction only", ""),
    ("Replace the person (REFERENCE 1)", "Replace the person in image 1 with the person from image 2: their face, hair, build and clothes come from image 2, and they take exactly the same pose, position and size in the frame. Keep the background, the props and the light of image 1 unchanged."),
    ("Face from REFERENCE 1", "Give the person in image 1 the face of the person in image 2: the same facial features, eyes, skin tone and hair. Keep their expression, the head angle, the light on the face, the clothes and everything else of image 1 unchanged."),
    ("Character from REFERENCE 1 in this pose (KEEP: Everything)", "Put the character from image 2 into the exact pose of the figure in image 1, in the same place, facing the same way. Keep the character's own face, proportions, outfit, colours and drawing style from image 2, and the flat background of image 1, with no shadow."),
    ("Person into this scene, in this pose (REFERENCE 1 and 2)", "Place the person from image 2 in the scene of image 1, in the open space in the foreground, full body, at a natural size for where they stand. Image 3 is only a pose guide (a coloured stick figure, a mannequin or a person): copy the position of the body, head, arms, hands and legs, nothing else. Do not copy its body shape, proportions, muscles, shoulders or surface: the person keeps exactly the build, face, hair and clothes of image 2, fitting naturally as in image 2. If the pose sits or leans, give them something from the scene to sit or lean on. Light them like the scene, with their shadow on the floor. Keep the scene of image 1 unchanged."),
    ("Outfit from REFERENCE 1", "Dress the person in image 1 in the outfit from image 2, fitted to their body and pose, with the folds and the light of the scene. Keep their face, hair, pose and the background unchanged."),
    ("Product in hand (REFERENCE 1)", "The person in image 1 holds the product from image 2 naturally in one hand, its shape, colours and label exactly as in image 2, lit by the light of the scene. Keep everything else of image 1 unchanged."),
    ("Change the text", "Replace the main text in the picture with the words in quotes, in the same lettering style, colour, size and perspective, as if it had always been there."),
    ("Remove it", "Remove what the instruction names and fill in what was behind it naturally, continuing the surrounding textures and light."),
    ("Night (KEEP: Everything)", "Make it night: a dark sky, the lamps and windows switched on and glowing, realistic night light and reflections. Keep the composition, the people and every object where they are."),
    ("Rain (KEEP: Everything)", "Make it rain: falling rain, wet shiny surfaces and puddles with reflections, a grey sky. Keep the composition, the people and every object where they are."),
    ("Film poster (NEW CANVAS on)", "Turn the picture into a film poster in the new frame: keep the main subject unchanged, extend the scene to fill the frame, and add the title in quotes in large, elegant capitals."),
]
PICKERS = [("PRESET", PRESETS, 0)]
REFS = ["None", "REFERENCE 1", "REFERENCE 1 and 2"]
KEEPS = ["Snapback (automatic)", "Only the AREA (SAM 3 finds it)", "Only the painted area", "Everything (no Snapback)"]
ID = "ideogram-ai/Ideogram-4.6-dev-Comfy"


def switch(g, pos, what, on_true, on_false, when, slot_t=0, slot_f=0, when_slot=0, w=360):
    s = g.node("ComfySwitchNode", pos, (w, 100), [("switch", False)], what=what)
    g.link(on_true, slot_t, s, "on_true")
    g.link(on_false, slot_f, s, "on_false")
    g.link(when, when_slot, s, "switch", "BOOLEAN")
    return s


def edit_ideogram_loaders(g, x, y):
    m = ideogram_loaders(g, x, y)
    m += qwen_loader(g, x, g.bottom(m) + 80)
    sy = g.bottom(m) + 80
    sam = g.node("CheckpointLoaderSimple", (x, sy), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                 what="loads SAM 3.1, finds the AREA (KEEP: Only the AREA)",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    return m + [sam, g.set_("SAM_MODEL", sam, 0, (x + 470, sy + 10)), g.set_("SAM_CLIP", sam, 1, (x + 470, sy + 60))]


def prepare_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate(("IMAGE", "REF_1", "REF_2", "REFERENCES", "OUTPUT_MP", "NEW_CANVAS", "CANVAS_W", "CANVAS_H"))}
    bx, cx, dx = x + 270, x + 670, x + 1070
    scales = []
    for i, (src, mp, what) in enumerate((("IMAGE", 2.0, "your image → OUTPUT SIZE, sides × 32"), ("REF_1", 1.0, "REFERENCE 1 → 1 MP"),
                                         ("REF_2", 1.0, "REFERENCE 2 → 1 MP"))):
        s = g.node("ImageScaleToTotalPixels", (bx, y0 + i * 200), (370, 160), [("upscale_method", "lanczos"), ("megapixels", mp), ("resolution_steps", 32)], what=what)
        g.link(gets[src], 0, s, "image")
        scales.append(s)
    g.link(gets["OUTPUT_MP"], 0, scales[0], "megapixels", "FLOAT")
    size = g.node("GetImageSize", (bx, y0 + 620), (370, 90), [], what="its width and height")
    g.link(scales[0], 0, size, "image")
    no_ref = g.node("ComfyMathExpression", (cx, y0), (370, 110), [("expression", "a == 0")], what="no reference?", sockets=MATH1)
    one_ref = g.node("ComfyMathExpression", (cx, y0 + 150), (370, 110), [("expression", "a == 1")], what="one reference?", sockets=MATH1)
    for m in (no_ref, one_ref):
        g.link(gets["REFERENCES"], 0, m, "values.a", "INT")
    st = []
    for i, (a, b, what) in enumerate(((scales[0], scales[1], "image 1 | image 2"), (None, scales[2], "+ image 3"))):
        s = g.node("ImageStitch", (cx, y0 + 300 + i * 210), (370, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 16),
                                                                         ("spacing_color", "white")], what=what)
        g.link(a if a is not None else st[0], 0, s, "image1")
        g.link(b, 0, s, "image2")
        st.append(s)
    seen1 = switch(g, (cx, y0 + 740), "one reference? 1 | 2 : 1 | 2 | 3", st[0], st[1], one_ref, when_slot=2, w=370)
    seen = switch(g, (cx, y0 + 880), "no reference? your image alone", scales[0], seen1, no_ref, when_slot=2, w=370)
    w_sw = switch(g, (dx, y0), "NEW CANVAS? its width : your image's", gets["CANVAS_W"], size, gets["NEW_CANVAS"])
    h_sw = switch(g, (dx, y0 + 140), "NEW CANVAS? its height : your image's", gets["CANVAS_H"], size, gets["NEW_CANVAS"], slot_f=1)
    note = flow_note(g, x, y, dx + 360 - x, """Your image is scaled to **OUTPUT SIZE** (megapixels, both sides a multiple of 32, as Ideogram wants), the references to 1 megapixel. The helper gets them **side by side** (image 1 | image 2 | image 3, as many as **REFERENCES** says). The size of the result is your image's, or the **NEW CANVAS** shape when it is on.""")
    sets = [g.set_("PICTURE", scales[0], 0, (bx, y0 + 750)), g.set_("R1", scales[1], 0, (bx, y0 + 800)), g.set_("R2", scales[2], 0, (bx, y0 + 850)),
            g.set_("NO_REFS", no_ref, 2, (bx, y0 + 900)), g.set_("ONE_REF", one_ref, 2, (bx, y0 + 950)), g.set_("SEEN", seen, 0, (cx, y0 + 1020)),
            g.set_("WIDTH", w_sw, 0, (dx, y0 + 280)), g.set_("HEIGHT", h_sw, 0, (dx, y0 + 330))]
    members = [note, *gets.values(), *scales, size, no_ref, one_ref, *st, seen1, seen, w_sw, h_sw, *sets]
    g.group(f"{num} Prepare the pictures", members, G_FLOW)
    return members


def magic_prompt_local(g, x, y, gets, text, canvas):
    """PROMPT HELPER = Local: Ideogram's Magic Prompt sees your image and the references (three nodes for 0, 1, 2 references;
    the switches run only the one REFERENCES picks)."""
    got = {n: g.get(n, (x, y + i * 50)) for i, n in enumerate(("PICTURE", "R1", "R2", "NO_REFS", "ONE_REF", "SEED"))}
    mx = x + 260
    nodes = []
    for k in range(3):
        socks = ([{"name": "clip", "type": "CLIP"}]
                 + [{"name": f"images.image{i + 1}", "type": "IMAGE", "shape": 7, "label": f"image{i + 1}"} for i in range(k + 2)])
        n = g.node("Ideogram46MagicPrompt", (mx, y + k * 420), (420, 380),
                   [("prompt", ""), ("seed", 42), ("control_after_generate", "fixed"), ("max_length", 8192), ("temperature", 0.7), ("top_k", 20), ("top_p", 0.8)],
                   what=f"Local: Ideogram's Magic Prompt, your image{['', ' + REFERENCE 1', ' + REFERENCE 1 and 2'][k]}", sockets=socks)
        g.link(gets["HELPER_CLIP"], 0, n, "clip")
        g.link(text, 0, n, "prompt", "STRING")
        g.link(got["SEED"], 0, n, "seed", "INT")
        for i, src in enumerate(("PICTURE", "R1", "R2")[:k + 1]):
            g.link(got[src], 0, n, f"images.image{i + 1}")
        nodes.append(n)
    s1 = switch(g, (mx + 450, y), "one reference? : two", nodes[1], nodes[2], got["ONE_REF"])
    s0 = switch(g, (mx + 450, y + 140), "no reference? : with them", nodes[0], s1, got["NO_REFS"])
    return [*got.values(), *nodes, s1, s0], s0


def instruction_step(g, x, y, num):
    return prompt_step(g, x, y, pickers=["PRESET"], title=f"{num} Write the instruction", image="SEEN", canvas=False, prompt="INSTRUCTION",
                       out="FINAL_INSTRUCTION", what_for="the edit", local=magic_prompt_local,
                       local_note="*Ideogram 4.6 Magic Prompt*: the text encoder with Ideogram's LoRA looks at your image and the references and writes the JSON edit caption Ideogram was trained on")


def model_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(
        ("FINAL_INSTRUCTION", "PICTURE", "R1", "R2", "NO_REFS", "ONE_REF", "NEW_CANVAS", "WIDTH", "HEIGHT", "SEED", "MODEL", "CLIP", "VAE"))}
    bx, cx, dx, ex = x + 270, x + 670, x + 1070, x + 1470
    enc = g.node("CLIPTextEncode", (bx, y0), (370, 160), [("text", "")], what="reads the caption (no LoRA)")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_INSTRUCTION"], 0, enc, "text", "STRING")
    rmls = []
    for k in range(3):
        socks = ([{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                  {"name": "vae", "type": "VAE", "shape": 7}]
                 + [{"name": f"images.image{i}", "type": "IMAGE", "shape": 7, "label": f"image{i}"} for i in range(k + 2)])
        r = g.node("ReferenceMultiLatent", (bx, y0 + 200 + k * 260), (370, 220), [("resolution", "keep resolution")],
                   what=f"your image{['', ' + REFERENCE 1', ' + REFERENCE 1 and 2'][k]} as references", sockets=socks)
        g.link(enc, 0, r, "positive")
        g.link(gets["VAE"], 0, r, "vae")
        for i, src in enumerate(("PICTURE", "R1", "R2")[:k + 1]):
            g.link(gets[src], 0, r, f"images.image{i}")
        rmls.append(r)
    picks, inner = {}, []
    for j, (slot, part) in enumerate(((0, "conditioning"), (2, "latent"))):
        s1 = switch(g, (cx, y0 + j * 280), f"one reference? : two ({part})", rmls[1], rmls[2], gets["ONE_REF"], slot_t=slot, slot_f=slot)
        s0 = switch(g, (cx, y0 + 140 + j * 280), f"no reference? : with them ({part})", rmls[0], s1, gets["NO_REFS"], slot_t=slot)
        picks[part] = s0
        inner.append(s1)
    empty = g.node("EmptyFlux2LatentImage", (cx, y0 + 580), (360, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="a blank NEW CANVAS")
    g.link(gets["WIDTH"], 0, empty, "width", "INT")
    g.link(gets["HEIGHT"], 0, empty, "height", "INT")
    lat = switch(g, (cx, y0 + 750), "NEW CANVAS? blank : your image's size", empty, picks["latent"], gets["NEW_CANVAS"])
    sched = g.node("Ideogram4Scheduler", (dx, y0), (360, 210), [("steps", 12), ("width", 1024), ("height", 1024), ("mu", 1.25), ("std", 2.25), ("alpha", 0.25)],
                   what="Ideogram 4.6's 12-step schedule for this size")
    g.link(gets["WIDTH"], 0, sched, "width", "INT")
    g.link(gets["HEIGHT"], 0, sched, "height", "INT")
    noise = g.node("RandomNoise", (dx, y0 + 250), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
    guider = g.node("BasicGuider", (dx, y0 + 380), (360, 70), [], what="follows the caption and the references")
    g.link(gets["MODEL"], 0, guider, "model")
    g.link(picks["conditioning"], 0, guider, "conditioning")
    sampler = g.node("KSamplerSelect", (dx, y0 + 490), (360, 60), [("sampler_name", "euler")], what="euler")
    sca = g.node("SamplerCustomAdvanced", (ex, y0), (360, 140), [], what="draws it (12 steps)")
    for a, b in ((noise, "noise"), (guider, "guider"), (sampler, "sampler"), (sched, "sigmas"), (lat, "latent_image")):
        g.link(a, 0, sca, b)
    dec = g.node("VAEDecode", (ex, y0 + 180), (360, 60), [], what="latent → pixels")
    g.link(sca, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    note = flow_note(g, x, y, ex + 360 - x, """The caption is encoded **without** the Magic Prompt LoRA, then *Reference Multi Latent* adds your image (and the references) as pictures the model looks at; it also hands over an empty latent of your image's size. Three of them, for 0, 1 and 2 references: the switches run only the one **REFERENCES** picks. With **NEW CANVAS** on, the drawing starts from a blank latent of the new shape. 12 steps of Ideogram's own schedule, about **55 seconds** on a 3090.""")
    members = [note, *gets.values(), enc, *rmls, *inner, *picks.values(), empty, lat, sched, noise, guider, sampler, sca, dec,
               g.set_("EDITED", dec, 0, (ex, y0 + 280))]
    g.group(f"{num} Make the change (Ideogram 4.6)", members, G_FLOW)
    return members


def keep_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("EDITED", "PICTURE", "MASK", "AREA", "KEEP", "NEW_CANVAS", "SAM_MODEL", "SAM_CLIP", "GROW"))}
    bx, cx, dx = x + 270, x + 670, x + 1070
    word = g.node("CLIPTextEncode", (bx, y0), (370, 160), [("text", "")], what="the AREA word for SAM 3.1")
    g.link(gets["SAM_CLIP"], 0, word, "clip")
    g.link(gets["AREA"], 0, word, "text", "STRING")
    det = g.node("SAM3_Detect", (bx, y0 + 200), (370, 200), [("threshold", 0.5), ("refine_iterations", 2), ("individual_masks", False)],
                 what="finds it in your image (a mask)")
    g.link(gets["SAM_MODEL"], 0, det, "model")
    g.link(gets["PICTURE"], 0, det, "image")
    g.link(word, 0, det, "conditioning")
    fit = g.node("ResizeImageMaskNode", (bx, y0 + 440), (370, 150), [("resize_type", "match size"), ("resize_type.crop", "disabled"), ("scale_method", "lanczos")],
                 what="your painted mask → the picture's size", sockets=[{"name": "input", "type": "*"}, {"name": "resize_type.match", "type": "IMAGE,MASK"}])
    g.link(gets["MASK"], 0, fit, "input")
    g.link(gets["PICTURE"], 0, fit, "resize_type.match")
    is_auto = g.node("ComfyMathExpression", (cx, y0), (360, 110), [("expression", "a == 0")], what="Snapback (automatic)?", sockets=MATH1)
    is_area = g.node("ComfyMathExpression", (cx, y0 + 150), (360, 110), [("expression", "a == 1")], what="Only the AREA?", sockets=MATH1)
    is_raw = g.node("ComfyMathExpression", (cx, y0 + 300), (360, 120), [("expression", "(a == 3) + b > 0")], what="Everything, or a NEW CANVAS?",
                    sockets=math_sockets(2))
    for m in (is_auto, is_area, is_raw):
        g.link(gets["KEEP"], 0, m, "values.a", "INT")
    g.link(gets["NEW_CANVAS"], 0, is_raw, "values.b", "BOOLEAN")
    mask = switch(g, (cx, y0 + 460), "Only the AREA? SAM's mask : your painting", det, fit, is_area, when_slot=2)
    grow = g.node("GrowMask", (cx, y0 + 600), (360, 110), [("expand", 24), ("tapered_corners", True)],
                  what="grows it by GROW pixels at full size: the edit may spill past the old outline")
    g.link(mask, 0, grow, "mask")
    g.link(gets["GROW"], 0, grow, "expand", "INT")
    snaps = []
    for k, (thr, feather, what) in enumerate(((15.0, 60.0, "keeps only the pixels that changed"), (255.0, 24.0, "keeps the edit only inside the mask"))):
        s = g.node("Ideogram46Snapback", (dx, y0 + k * 270), (370, 230), [("change_threshold", thr), ("blur", 8.0), ("feather", feather), ("shade_match", True)],
                   what=what, sockets=[{"name": "image", "type": "IMAGE"}, {"name": "reference", "type": "IMAGE"}, {"name": "mask", "type": "MASK", "shape": 7}])
        g.link(gets["EDITED"], 0, s, "image")
        g.link(gets["PICTURE"], 0, s, "reference")
        snaps.append(s)
    g.link(grow, 0, snaps[1], "mask")
    s1 = switch(g, (dx, y0 + 560), "automatic? : inside the mask", snaps[0], snaps[1], is_auto, when_slot=2, w=370)
    final = switch(g, (dx, y0 + 700), "Everything / NEW CANVAS? the raw edit", gets["EDITED"], s1, is_raw, when_slot=2, w=370)
    note = flow_note(g, x, y, dx + 370 - x, """Ideogram redraws the whole picture, so a little of everything drifts. **Snapback** puts your original pixels back wherever the edit did not change anything (a blurred difference above 15 out of 255), blending the border and matching the shade. With **KEEP: Only the AREA**, *SAM 3.1* finds the **AREA** word in your image and the edit is kept only there; **Only the painted area** uses your painting instead. Either mask first **grows by GROW pixels** (at full size, rounded corners), so a bigger collar or loose hair isn't cut off at the old outline. **Everything** (and every **NEW CANVAS**) keeps the raw edit. The switches run only the path **KEEP** picks: SAM never loads otherwise.""")
    members = [note, *gets.values(), word, det, fit, is_auto, is_area, is_raw, mask, grow, *snaps, s1, final, g.set_("FINAL_IMAGE", final, 0, (dx, y0 + 840))]
    g.group(f"{num} Keep the rest (Snapback)", members, G_FLOW)
    return members


def result_step(g, x, y, num):
    gets = [g.get("FINAL_IMAGE", (x, 0)), g.get("PICTURE", (x, 1140)), g.get("FINAL_IMAGE", (x, 1190))]
    save = g.node("SaveImage", (x + 270, 0), (900, 1080), [("filename_prefix", "edit-ideogram/edit")], what="saved to output/edit-ideogram/")
    cmp_ = g.node("ImageCompare", (x + 270, 1140), (900, 700), [], what="before / after (drag)")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.group(f"{num} Result", gets + [save, cmp_], G_RESULT)
    return gets + [save, cmp_]


def edit_ideogram_workflow():
    rows = [
        ("Your image", """**IMAGE**: the picture to change, *image 1*: a still from **1-create**, a frame from your film, a render, a photo.

**To limit the change by hand**: right-click the image → **Open in MaskEditor**, paint over the area, **Save**, and set **KEEP** to *Only the painted area*.""", 520,
         [("IMAGE", "LoadImage", 440, [("image", "finish_image.jpg"), ("upload", "image")], "image 1, the picture to change (paint here, optional)",
           [("IMAGE", 0), ("MASK", 1)])]),
        ("The change", """**INSTRUCTION**: what to change, in plain words: **what**, **where**, and **from which picture** (*image 1* is your image, *image 2* is REFERENCE 1, *image 3* REFERENCE 2). With the helper on, a short note is enough.

**PRESET**: a ready-made instruction added to yours: replace a person, a face or an outfit from a reference, put a character in this pose, **put a person into this scene in a pose** (image 1 the scene, image 2 who, image 3 the pose), a product in the hand, change the text, remove something, night, rain, a film poster.

To change **text** in the picture, write the new words in double quotes.""", 640,
         [("INSTRUCTION", "PrimitiveStringMultiline", 200,
           [("value", "Change her mustard coat to a deep crimson wool coat. Keep her face, grey hair, the green scarf, the map, the lantern and the whole alley unchanged.")],
           "your own words", None),
          ("PRESET", "CustomCombo", 110, combo([n for n, _ in PRESETS]), "a ready-made instruction", None)]),
        ("Let it write the caption", """**PROMPT HELPER** turns your note into the long JSON caption Ideogram 4.6 was trained on, after **looking at your image and the references**.

- **Off**: your words go to the model as typed (spell everything out).
- **Local** (free, private, the default): **Ideogram's own Magic Prompt**, its text encoder with a LoRA, on this GPU.
- **Qwen** (free, private): **Qwen 3.5 9B** on this GPU writes the same JSON, told by **HELPER INSTRUCTIONS** (bottom row).

Its result shows in **② → Preview as Text**; to keep it exactly, paste it into INSTRUCTION and set the helper **Off**.""", 560,
         [("PROMPT_HELPER", "CustomCombo", 110, combo(["Off", "Local", "Qwen"], 1), "Off, Local (Magic Prompt) or Qwen", [("PROMPT_HELPER", 1)])]),
        ("Other pictures", """**REFERENCES**: how many other pictures the model sees: *None*, *REFERENCE 1* (= *image 2*) or *REFERENCE 1 and 2* (*image 3*). Only the ones you pick are used.

A reference brings in **a person** (to replace someone, or just their face), **a character** to put in this pose, **an outfit**, **a product** to hold, a prop, **a pose**. The examples: the Warden from *The Cartographer* and our perfume bottle.

**A pose picture**: a coloured stick figure (OpenPose skeleton) from a 3D move: `pose_sit.png`, `pose_kneel.png`, `pose_present.png`, or your own with `tools/rig/render_rig.py … --still`. A photo of anyone in the pose works too. The skeleton works best: it has no body, so none is copied (with a grey mannequin the person got its padded shoulders). For a seated or leaning pose, say **where** in INSTRUCTION (*He sits on the edge of the counter on the left*), or they stand.""", 1100,
         [("REFERENCES", "CustomCombo", 110, combo(REFS), "how many references", [("REFERENCES", 1)]),
          ("REFERENCE_1", "LoadImage", 380, [("image", "replace_warden.jpg"), ("upload", "image")], "image 2", [("REF_1", 0)]),
          ("REFERENCE_2", "LoadImage", 380, [("image", "product_bottle.png"), ("upload", "image")], "image 3", [("REF_2", 0)])]),
        ("What may change", """**KEEP**:
- **Snapback (automatic)**: your original pixels come back wherever the edit changed nothing. Best for most edits.
- **Only the AREA**: SAM 3.1 finds the **AREA** word (*coat*, *the car*, *sign*) and the edit is kept only there.
- **Only the painted area**: the same with your painting on **IMAGE**.
- **Everything**: the raw edit, for changes of the whole picture (night, rain, a style), which Snapback would partly undo.

**GROW**: how many pixels the area grows past its outline, so an edit that is bigger than the old thing (a fur collar, a hat, longer hair) isn't trimmed flat. 0 = the exact outline.

If nothing changes with *Only the AREA*, SAM didn't find the word: try a simpler one.""", 760,
         [("KEEP", "CustomCombo", 110, combo(KEEPS), "what may change", [("KEEP", 1)]),
          ("AREA", "PrimitiveString", 70, [("value", "coat")], "one word SAM finds (KEEP: Only the AREA)", None),
          ("GROW", "PrimitiveInt", 70, [("value", 24)], "pixels the area grows past its outline", None)]),
        ("Options", """**NEW CANVAS**: on = a new frame of the **CANVAS** shape (a poster, a vertical version) that still uses your image and the references; Snapback is off.

**OUTPUT SIZE**: megapixels of the result (2 = about 1920 × 1080 for a wide image). Larger is slower.

**SEED**: randomize = a new variation each run; it also changes the helper's caption.""", 620,
         [("NEW_CANVAS", "PrimitiveBoolean", 70, [("value", False)], "on = a new frame", None),
          ("CANVAS", "ResolutionSelector", 170, [("aspect_ratio", "9:16 (Portrait Widescreen)"), ("megapixels", 2.0), ("multiple", 32)], "the new frame's shape",
           [("CANVAS_W", 0), ("CANVAS_H", 1)]),
          ("OUTPUT_SIZE", "PrimitiveFloat", 70, [("value", 2.0)], "megapixels", [("OUTPUT_MP", 0)]),
          ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "randomize")], "same number = same result", None)])]
    return house_workflow(
        rows,
        models_hood(edit_ideogram_loaders, texts=[
            ("HELPER_INSTRUCTIONS", helper_text("ideogram_edit_helper"), "HELPER INSTRUCTIONS: what the Qwen helper is told (the JSON edit caption)"),
            ("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per preset, PRESET · Name:: the words")]),
        [prepare_step, instruction_step, model_step, keep_step, result_step],
        """# Edit · Ideogram 4.6

Change an existing image with a sentence, and bring in **other pictures**: replace a person with someone from a reference, swap just the face or the outfit, put a character into this pose, put a product in someone's hand, change the **text** on a sign, remove something, make a poster.

**Why this one, next to 2-edit/edit (Qwen Image 2.1):** we measured both on the same coat edit. Outside the coat, Ideogram with **Snapback** moved the picture by **1.5 out of 255** on average (0.1% of the pixels by more than 10); Qwen by **8.6** (26% of the pixels). Ideogram also takes **two reference pictures** and writes text well. It is slower: about **55 seconds** per edit on a 3090, against Qwen's 20.

The example, from our sample film *The Cartographer*: Ada in the lantern alley, her coat turned crimson. Try **PRESET** *Replace the person* with **REFERENCES** *REFERENCE 1* to put the Warden in her place, or *Product in hand* with **angles_ada.jpg** as IMAGE and REFERENCE 1 the bottle.

## Read it left to right
1. **CONTROL PANEL**: IMAGE, INSTRUCTION and PRESET, the helper, the references, what may change, options.
2. **① Prepare the pictures** → **② Write the instruction** (the helper looks at all the pictures) → **③ Make the change** → **④ Keep the rest** (Snapback, SAM's area or your painting) → **⑤ Result** (`output/edit-ideogram/`), with before/after.

## Edit again
Load the result (*Load Image (from Outputs)* → `edit-ideogram/`) and give the next instruction: Snapback stops the picture drifting over repeated edits.""",
        next_note="""## Next →

- **Faster, no references needed**: **2-edit/edit** (Qwen Image 2.1).
- **Same subject from other angles**: **2-edit/angles**.
- **New studio light on the same picture** (key, fill, rim in 3D): **2-edit/studio-light**.
- **Replace a person in a video**: **8-face-body/replace**.
- **The lens and film look**: **7-finish/lens-film-finish (image)**.""",
        built="""## How this was built

From Ideogram's ComfyUI edit example, and a community *Ideogram 4.6 all in one* workflow (nine copies of one pipeline, with image paths typed in and seven extra node packs). Here it is **one pipeline, core nodes only**: *Ideogram 4.6 Magic Prompt* (its text encoder + LoRA, looking at the pictures) → *CLIP Text Encode* without the LoRA → *Reference Multi Latent* (your image and the references) → *Ideogram 4 Scheduler*, 12 steps, euler → *Ideogram 4.6 Snapback*.

Replaced: their loaders from typed-in paths by *Load Image*, their SAM 3 pack by core *SAM 3 Detect*, their group bypassers by the REFERENCES / KEEP / NEW CANVAS switches (lazy: what isn't picked doesn't run), their comparer by core *Image Compare*. Added: the Qwen helper, presets, painted masks.

Also added: **GROW** (their note warns not to grow SAM's mask, because their SAM pack grew it at its low resolution, into a block; core *SAM 3 Detect* returns a full-size mask, which *Grow Mask* grows smoothly), and pose skeletons from `tools/rig/render_rig.py --still` for their chapter 7 (background + person + pose): any moment of any 3D move, from the front, three-quarter or side, in place of hunting for a photo of someone in the pose.

**Try this**: IMAGE *scene_waystation.jpg*, REFERENCES *REFERENCE 1 and 2*, REFERENCE 2 *pose_sit.png*, PRESET *Person into this scene, in this pose*, INSTRUCTION *He sits on the edge of the counter on the left*; KEEP *Only the AREA* with AREA *coat*; REFERENCES *REFERENCE 1* + PRESET *Replace the person*; NEW CANVAS on + PRESET *Film poster* with *"THE CARTOGRAPHER"* in the instruction; Snapback's *change_threshold* 15 → 8 (keeps more of the edit).""",
        license_="Ideogram 4.6 Non-Commercial License (non-commercial use only); SAM License (SAM 3.1); Apache 2.0 (Qwen 3.5).")


def build():
    return [(WORKFLOWS / "2-edit/edit-ideogram/Edit (Ideogram 4.6 bf16).json", edit_ideogram_workflow())]
