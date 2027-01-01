"""0-tutorials: small lessons, each teaching one idea with cinematic subjects, on FLUX 3 Klein (the library's image
model), plus Anima and Qwen Image 2.1 in Lesson 3 (image to image against edit models), Ming-Image 0.2 Design-Layer in
Lesson 9 and MOSS-Image Base in Lesson 10.

Lessons 01 and 02 are made by hand in ComfyUI: they set the look, and they are not built here (HAND_MADE). The others are
written with Graph below, then lesson_style.restyle() gives them that same look: models first, one note above each group,
TYPE-Name Set/Get nodes, a large preview, Save Image off at the end. The steps, CFG and canvas are the ones 01 and 02 use."""
import json

from blocks import (BOKEH, QWEN_HELPER, QWEN_HELPER_REPO, qwen_writer, textgen, FINISHES, FLUX3_CLIP, FLUX3_REPO, FLUX3_SAMPLER, FLUX3_STEPS, FLUX3_UNET, FLUX3_VAE, G_FLOW,
                    G_PANEL, UPSAMPLER, UPSAMPLER_SYSTEM, anima_loaders, combo, defaults, helper_text, math_sockets, qwen21_loaders)
import lesson_style
from wf import G_HOOD, G_RESULT, USER, WORKFLOWS, Graph, hf

DIR = WORKFLOWS / "0-tutorials"
STATION = "tutorial_station.jpg"
SHOP, SHOP_MASK = "tutorial_teashop.jpg", "tutorial_teashop_mask.png"
STEPS, CFG = 20, 2.0       # the KSampler settings of lessons 01 and 02
COL = 700               # one step column: 440-wide nodes + the gap


def lesson_graph():
    g = Graph()
    g.strict = False  # lessons wire across groups on purpose: you see where everything goes
    g.names, g.titles = {}, {}
    return g


def tag(g, n, name=None, title=None):
    """What restyle() can't work out by itself: the name of a node's Set (a (name, slot) pair for a later output) and its label."""
    if name:
        key = (n["id"], name[1]) if isinstance(name, tuple) else n["id"]
        g.names[key] = name[0] if isinstance(name, tuple) else name
    if title is not None:
        g.titles[n["id"]] = title


def start(g, text, h=1200):
    g.note((-720, -60), (640, h), text, title="START HERE")


def flux3(g, x, y):
    """The three FLUX 3 Klein loaders, as every lesson uses them."""
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", FLUX3_UNET), ("weight_dtype", "default")],
                  what="loads FLUX 3 Klein (the model that draws)", models=hf(FLUX3_REPO, f"diffusion_models/{FLUX3_UNET}", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 140), (440, 110), [("clip_name", FLUX3_CLIP), ("type", "flux3"), ("device", "default")],
                  what="loads the text encoder (reads the prompt)", models=hf(FLUX3_REPO, f"text_encoders/{FLUX3_CLIP}", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 300), (440, 60), [("vae_name", FLUX3_VAE)],
                 what="loads the VAE (latent ↔ pixels)", models=hf(FLUX3_REPO, f"vae/{FLUX3_VAE}", "vae"))
    return unet, clip, vae


def models_row(g, y, x=0, extra=()):
    """The three FLUX 3 loaders in one group (restyle() puts it first)."""
    unet, clip, vae = flux3(g, x, y)
    g.group("Models · loaded once, nothing to change", [unet, clip, vae, *extra], G_HOOD)
    return unet, clip, vae


def prompt_node(g, pos, text, what="PROMPT: what you want", size=(440, 220)):
    return g.node("CLIPTextEncode", pos, size, [("text", text)], what=what, style=USER)


def negative(g, pos, size=(440, 60)):
    return g.node("ConditioningZeroOut", pos, size, [], what="empty negative")


def latent(g, pos, w=1024, h=1024, batch=1, what="the blank canvas (width × height)", style=None, size=(440, 130)):
    return g.node("EmptyFlux2LatentImage", pos, size, [("width", w), ("height", h), ("batch_size", batch)], what=what, style=style)


def ksampler(g, pos, steps=STEPS, seed=42, control="randomize", denoise=1.0, what=None, size=(440, 300), cfg=CFG):
    return g.node("KSampler", pos, size, [("seed", seed), ("control_after_generate", control), ("steps", steps), ("cfg", cfg),
                                          ("sampler_name", FLUX3_SAMPLER), ("scheduler", "simple"), ("denoise", denoise)],
                  what=what or f"draws the image in {steps} steps")


def decode(g, pos, size=(440, 60)):
    return g.node("VAEDecode", pos, size, [], what="latent → pixels")


def save(g, pos, prefix, size=(620, 660), what="saves to output/tutorials/"):
    return g.node("SaveImage", pos, size, [("filename_prefix", f"tutorials/{prefix}")], what=what)


def wire(g, model, positive, neg, lat, ks, dec, vae):
    g.link(model, 0, ks, "model")
    g.link(positive, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")


# ============================================================================
# 03 · Image to image, and the right model for the job
# ============================================================================

METHODS = ["Image to image (FLUX 3)", "Image to image (Anima, anime model)", "Edit model (FLUX 3)", "Edit model (Qwen Image 2.1)"]


def lesson_img2img():
    g = lesson_graph()
    start(g, """# Lesson 3 · Image to image

**Goal:** turn a film frame into **anime background art**, and find out why the usual way loses your picture, and which kind of model keeps it.

Pick a **METHOD**, Run, and drag the before / after. Only the method you picked runs.

## The four methods
| METHOD | How it works | The buildings |
|---|---|---|
| **Image to image (FLUX 3)** | adds noise to your picture and redraws from there | **change**: other shapes, other places |
| **Image to image (Anima)** | the same, with a model trained on anime | **change** too, but the look is real anime |
| **Edit model (FLUX 3)** | the model *looks at* your picture while it draws a new one | **stay** |
| **Edit model (Qwen Image 2.1)** | the same idea, a stronger editor | **stay**, with the most painted look |

## Why image to image drifts
The noise wipes out detail before the model draws. **DENOISE** says how much:

- **0.3–0.5**: the layout stays, but so does the photo look.
- **0.55–0.65**: the new style arrives and the small shapes start to move.
- **0.75**: full anime, and another building.

So you always trade the style against the picture. An **edit model** has no such trade: it starts from pure noise but keeps your picture beside it as a **reference**.

## The right model for the job
- **A new look, the same picture** → an edit model.
- **A loose variation, a sketch into a picture** → image to image.
- **Anime from nothing** → Anima (**1-create/anime**).

Each model also reads differently: FLUX 3 wants **sentences**, Anima wants **tags**, an edit model wants an **instruction** (what to change *and what to keep*). That's why there are three prompts.

Every model brings its own text encoder and VAE: never mix them.

Qwen Image 2.1 and Anima are for **non-commercial** work. For client work use the FLUX 3 edit, and check its licence.""", h=1700)
    load = g.node("LoadImage", (0, 0), (460, 460), [("image", STATION), ("upload", "image")], what="your picture", style=USER)
    method = g.node("CustomCombo", (0, 520), (460, 200), combo(METHODS, 2), what="METHOD: how to restyle it", style=USER)
    denoise = g.node("PrimitiveFloat", (0, 780), (460, 90), [("value", 0.75)], what="DENOISE: image to image only", style=USER)
    style = g.node("PrimitiveStringMultiline", (520, 0), (460, 260),
                   [("value", "1990s cel-animated anime background art: an abandoned research station on a frozen coastline at blue hour, half buried in snow, "
                              "one warm amber light glowing in a window. Low fog drifts across cracked ice, cold teal shadows against the warm light. "
                              "Hand-painted gouache sky, clean ink lines, flat cel shading, soft painted haze.")],
                   what="DESCRIPTION: for FLUX 3 image to image", style=USER)
    tags = g.node("PrimitiveStringMultiline", (520, 320), (460, 200),
                  [("value", "masterpiece, best quality, anime screencap, no humans, scenery, abandoned research station, frozen coastline, blue hour, snow, "
                             "one glowing window, cracked ice, mountains, fog, 1990s cel animation, painted background")],
                  what="TAGS: for Anima", style=USER)
    instr = g.node("PrimitiveStringMultiline", (520, 580), (460, 260),
                   [("value", "Repaint this photograph as 1990s cel-animated anime background art: clean ink lines, flat cel shading, a hand-painted gouache sky, "
                              "soft painted haze. Keep the dark blue-hour light and the cold teal colours. Keep the composition, the camera angle, every building, "
                              "the mast, the mountains, the cracks in the ice and the warm lit window exactly where they are. Remove the lens flares.")],
                   what="INSTRUCTION: for the edit models", style=USER)
    scale = g.node("ImageScaleToTotalPixels", (1040, 0), (440, 160), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                   what="to 1 megapixel")
    g.group("CONTROL PANEL", [load, method, denoise, style, tags, instr, scale], G_PANEL)
    g.link(load, 0, scale, "image")
    tag(g, scale, name="IMG-Input")
    for n, name in ((method, "Method"), (denoise, "Denoise"), (style, "TEXT-Description"), (tags, "TEXT-Tags"), (instr, "TEXT-Instruction")):
        tag(g, n, name=(name, 1) if n is method else name)

    # the models: one column per family
    hy = 3000
    unet, clip, vae = flux3(g, 0, hy)
    am = [n for n in anima_loaders(g, 700, hy) if n["type"] != "SetNode"]
    qw = [n for n in qwen21_loaders(g, 1400, hy, why="the Qwen edit", full=True) if n["type"] != "SetNode"]
    g.group("Models · one column per family", [unet, clip, vae, *am, *qw], G_HOOD)
    a_model, a_clip, a_vae = am[1], am[2], am[3]
    q_model, q_clip, q_vae = qw[-3], qw[-2], qw[-1]
    for n, name, title in ((unet, "MODEL-Flux3", "FLUX 3"), (clip, "CLIP-Flux3", "FLUX 3"), (vae, "VAE-Flux3", "FLUX 3"), (am[0], None, "Anima"),
                           (a_model, "MODEL-Anima", "Anima Turbo"), (a_clip, "CLIP-Anima", "Anima"), (a_vae, "VAE-Anima", "Anima"), (qw[0], None, "Qwen Image 2.1"),
                           (q_model, "MODEL-Qwen", ""), (q_clip, "CLIP-Qwen", "Qwen Image 2.1"), (q_vae, "VAE-Qwen", "Qwen Image 2.1")):
        tag(g, n, name=name, title=title)

    outs = []
    # 1 and 2: image to image, on two models
    rows = ((style, unet, clip, vae, STEPS, CFG, FLUX3_SAMPLER, "FLUX 3"), (tags, a_model, a_clip, a_vae, 12, 1.0, "euler", "Anima"))
    for i, (text, model, c, v, steps, cfg, sampler, label) in enumerate(rows):
        x = (3 + i) * COL * 2
        note = g.note((x, -200), (600, 160), (
            "**Image to image, FLUX 3.** *VAE Encode* turns your picture into a latent, the KSampler covers it with noise (**DENOISE**) and redraws it. "
            "What the noise hides, the model makes up." if i == 0 else
            "**Image to image, Anima.** The same three steps with a model that only knows anime: a better style, the same drift. Its Turbo LoRA draws in 12 steps."),
            title="What these do")
        enc = g.node("CLIPTextEncode", (x, 0), (440, 120), [("text", "")], what="reads it")
        neg = negative(g, (x, 170))
        lat = g.node("VAEEncode", (x, 280), (440, 60), [], what="pixels → latent")
        ks = g.node("KSampler", (x + 520, 0), (440, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", steps), ("cfg", cfg), ("sampler_name", sampler),
                                                          ("scheduler", "simple"), ("denoise", 0.75)], what="redraws it")
        dec = decode(g, (x + 520, 350))
        g.link(c, 0, enc, "clip")
        g.link(text, 0, enc, "text", "STRING")
        g.link(enc, 0, neg, "conditioning")
        g.link(scale, 0, lat, "pixels")
        g.link(v, 0, lat, "vae")
        wire(g, model, enc, neg, lat, ks, dec, v)
        g.link(denoise, 0, ks, "denoise", "FLOAT")
        g.group(f"Image to image · {label}", [note, enc, neg, lat, ks, dec], G_FLOW)
        for n in (enc, neg, lat, ks, dec):
            tag(g, n, title=label)
        tag(g, dec, name=f"IMG-Img2img {label}")
        outs.append(dec)

    # 3: FLUX 3 as an edit model
    x = 10 * COL
    note = g.note((x, -200), (600, 160), "**Edit, FLUX 3.** *Reference Multi Latent* puts your picture beside the instruction; the canvas is **empty** noise, denoise 1. "
                  "The model copies the layout from the reference and only changes what you ask.", title="What these do")
    enc = g.node("CLIPTextEncode", (x, 0), (440, 120), [("text", "")], what="reads the instruction")
    neg = negative(g, (x, 170))
    size = g.node("GetImageSize", (x, 280), (440, 100), [], what="your picture's size")
    lat = latent(g, (x, 430), what="an empty canvas, the same size")
    ref = g.node("ReferenceMultiLatent", (x + 520, 0), (440, 160), [("resolution", "keep resolution")], what="shows the model your picture",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                          {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                          {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    ks = g.node("KSampler", (x + 520, 210), (440, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", STEPS), ("cfg", 1.0), ("sampler_name", "euler"),
                                                        ("scheduler", "simple"), ("denoise", 1.0)], what="draws the new picture")
    dec = decode(g, (x + 520, 560))
    g.link(clip, 0, enc, "clip")
    g.link(instr, 0, enc, "text", "STRING")
    g.link(enc, 0, neg, "conditioning")
    g.link(scale, 0, size, "image")
    g.link(size, 0, lat, "width", "INT")
    g.link(size, 1, lat, "height", "INT")
    g.link(enc, 0, ref, "positive")
    g.link(neg, 0, ref, "negative")
    g.link(vae, 0, ref, "vae")
    g.link(scale, 0, ref, "images.image0")
    g.link(unet, 0, ks, "model")
    g.link(ref, 0, ks, "positive")
    g.link(ref, 1, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.group("Edit model · FLUX 3", [note, enc, neg, size, lat, ref, ks, dec], G_FLOW)
    for n in (enc, neg, ks, dec):
        tag(g, n, title="FLUX 3 Edit")
    tag(g, dec, name="IMG-Edit FLUX 3")
    outs.append(dec)

    # 4: Qwen Image 2.1
    x = 12 * COL
    note = g.note((x, -200), (600, 160), "**Edit, Qwen Image 2.1.** One node does it all: *Text Encode Qwen Image 2.1* reads the instruction **and** looks at the picture, "
                  "and gives the empty canvas in the right size.", title="What these do")
    enc = g.node("TextEncodeQwenImage21", (x, 0), (440, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)], what="your picture + the instruction",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (x + 520, 0), (440, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0), ("sampler_name", "euler"),
                                                      ("scheduler", "simple"), ("denoise", 1.0)], what="draws the new picture")
    dec = decode(g, (x + 520, 350))
    g.link(q_clip, 0, enc, "clip")
    g.link(instr, 0, enc, "prompt", "STRING")
    g.link(scale, 0, enc, "images.image_1")
    g.link(q_vae, 0, enc, "vae")
    g.link(q_model, 0, ks, "model")
    for i, part in enumerate(("positive", "negative", "latent_image")):
        g.link(enc, i, ks, part)
    g.link(ks, 0, dec, "samples")
    g.link(q_vae, 0, dec, "vae")
    g.group("Edit model · Qwen Image 2.1", [note, enc, ks, dec], G_FLOW)
    for n in (ks, dec):
        tag(g, n, title="Qwen Edit")
    tag(g, dec, name="IMG-Edit Qwen")
    outs.append(dec)

    # METHOD picks one; the switches are lazy, so the others never run
    x = 14 * COL
    note = g.note((x, -200), (600, 160), "**One switch per method.** *Math Expression* asks *is METHOD number 0, 1, 2?* and each **If/Else Switch** passes on its picture or asks the "
                  "next one. The switches are lazy: a method you didn't pick isn't even loaded.", title="What these do")
    members, nxt = [note], outs[3]
    for i in (2, 1, 0):
        is_i = g.node("ComfyMathExpression", (x, i * 200), (440, 110), [("expression", f"a == {i}")], what=f"is it method {i + 1}?", sockets=math_sockets(1))
        sw = g.node("ComfySwitchNode", (x + 520, i * 200), (440, 100), [("switch", False)], what=f"method {i + 1}, or the next")
        g.link(method, 1, is_i, "values.a", "INT")
        g.link(is_i, 2, sw, "switch", "BOOLEAN")
        g.link(outs[i], 0, sw, "on_true")
        g.link(nxt, 0, sw, "on_false")
        tag(g, is_i, title=f"Method {i + 1}?")
        tag(g, sw, title=f"Method {i + 1}")
        members += [is_i, sw]
        nxt = sw
    tag(g, nxt, name="IMG-Out")
    g.group("Pick the method", members, G_FLOW)

    x = 16 * COL
    cmp_ = g.node("ImageCompare", (x, 0), (620, 600), [], what="before / after (drag)")
    sv = save(g, (x + 700, 0), "restyle", size=(620, 620))
    g.group("③ Result", [cmp_, sv], G_RESULT)
    g.link(nxt, 0, sv, "images")
    g.link(scale, 0, cmp_, "image_a")
    g.link(nxt, 0, cmp_, "image_b")
    return g


# ============================================================================
# 04 · Masks: change one part only
# ============================================================================

def lesson_masks():
    g = lesson_graph()
    start(g, """# Lesson 4 · Masks: change one part only

**Goal:** redraw one area of a picture and leave the rest untouched. This is *inpainting*. There are two masks to try, and **DRAW MY OWN MASK** picks one:

## Off: the ready-made mask
It covers the chalkboard sign, and the prompt asks to remove it: a **clean plate**, an everyday VFX job. Run it first.

## On: draw your own
1. Go to **Painter**. It shows the picture (empty? Run once).
2. **Brush over the area you want to change**: anywhere, any shape. The colour doesn't matter, only where you paint. The eraser and **Clear** are in the tools under the picture.
3. Write what should appear there in **PROMPT: my own mask**. It's an instruction: what to add, change or remove. The example adds a black cat.
4. Turn **DRAW MY OWN MASK** on and Run.

Give it room: paint the whole shape the new thing needs, a bit larger rather than smaller. A cat needs a cat-sized area. Nothing painted = nothing changes.

## What a mask is
A black-and-white picture: **white = change, black = keep**, grey = partly. *Grow Mask With Blur* makes it a little bigger (*expand*) and softens its edge (*blur_radius*), so the new part blends in.

## Two things that make it fit
- **It crops first.** On the whole picture the model puts the cat where *it* likes, often outside your mask. So we cut out the area around the mask, enlarge it, redraw it and put it back: your area is then **the middle of the picture**, with more detail.
- **It sees what's there.** *Reference Multi Latent* shows the model the crop (the edit model from Lesson 3), so the counter, the light and the perspective carry on. Without it the model only guesses, and the new part looks pasted on.

The mask still decides: outside it, every pixel stays the original.

## Your own picture
Load it in **Load Image**, draw on it in **Painter**, turn **DRAW MY OWN MASK** on. The ready-made mask only fits the tea shop.""", h=1500)
    load = g.node("LoadImage", (0, 0), (460, 460), [("image", SHOP), ("upload", "image")], what="your picture", style=USER)
    own = g.node("PrimitiveBoolean", (0, 520), (460, 70), [("value", False)], what="DRAW MY OWN MASK: off = the ready-made one", style=USER)
    p_ready = g.node("PrimitiveStringMultiline", (0, 650), (460, 160),
                     [("value", "Remove the chalkboard sign. Continue the empty wooden counter and the shop behind it where the sign was. Keep everything else exactly as it is.")],
                     what="PROMPT: ready-made mask", style=USER)
    p_own = g.node("PrimitiveStringMultiline", (0, 860), (460, 160),
                   [("value", "Add a small black cat sitting on the counter in the middle of the picture, looking at the camera, lit by the warm lamp. Keep everything else exactly as it is.")], what="PROMPT: my own mask", style=USER)
    painter = g.node("Painter", (520, 0), (900, 1000), [("mask", ""), ("width", 1024), ("height", 1024), ("bg_color", "#000000")], what="draw your mask on the picture",
                     style=USER)
    file_mask = g.node("LoadImageMask", (1480, 0), (460, 400), [("image", SHOP_MASK), ("channel", "red"), ("upload", "image")], what="the ready-made mask (the sign)")
    pick = g.node("ComfySwitchNode", (1480, 460), (440, 100), [("switch", False)], what="which mask")
    pick_p = g.node("ComfySwitchNode", (1480, 620), (440, 100), [("switch", False)], what="which prompt")
    g.group("CONTROL PANEL", [load, own, p_ready, p_own, painter, file_mask, pick, pick_p], G_PANEL)
    tag(g, load, name="IMG-Input", title="Your Picture")
    tag(g, own, title="Draw My Own Mask")
    tag(g, p_ready, title="Prompt, Ready-Made Mask")
    tag(g, p_own, title="Prompt, My Own Mask")
    tag(g, painter, title="Draw Your Mask Here")
    tag(g, file_mask, title="Ready-Made Mask")
    tag(g, pick, name="MASK-Picked", title="Mask")
    tag(g, pick_p, name="TEXT-Prompt", title="Prompt")

    x = 4 * COL
    crop = g.node("ImageCropByMaskAndResize", (x, 0), (440, 230), [("base_resolution", 1024), ("padding", 96), ("min_crop_resolution", 384), ("max_crop_resolution", 8192)],
                  what="cuts out the area around the mask, enlarged")
    grow = g.node("GrowMaskWithBlur", (x, 290), (440, 310),
                  [("expand", 20), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 16.0),
                   ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", True)], what="grows and softens the mask")
    see = g.node("MaskToImage", (x + 520, 0), (440, 60), [], what="so we can look at it")
    pv = g.node("PreviewImage", (x + 520, 120), (440, 420), [], what="the mask after grow + soften")
    g.group("① Crop, and clean up the mask", [crop, grow, see, pv], G_FLOW)
    tag(g, crop, name="IMG-Crop", title="Around the Mask")
    tag(g, crop, name=("BBOX-Crop", 2))
    tag(g, grow, name="MASK-Clean")
    tag(g, pv, title="Mask")

    x = 6 * COL
    pos = g.node("CLIPTextEncode", (x, 0), (440, 120), [("text", "")], what="reads the prompt")
    neg = negative(g, (x, 170))
    enc = g.node("VAEEncode", (x, 280), (440, 60), [], what="pixels → latent")
    noise_mask = g.node("SetLatentNoiseMask", (x, 390), (440, 70), [], what="redraw only inside the mask")
    ref = g.node("ReferenceMultiLatent", (x + 520, 0), (440, 160), [("resolution", "keep resolution")], what="shows the model the area",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                          {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                          {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    ks = g.node("KSampler", (x + 520, 210), (440, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", STEPS), ("cfg", 1.0), ("sampler_name", "euler"),
                                                        ("scheduler", "simple"), ("denoise", 1.0)], what="redraws the masked area")
    dec = decode(g, (x + 520, 560))
    comp = g.node("ImageUncropByMask", (x + 520, 670), (440, 110), [], what="puts the new part back, through the mask")
    g.group("② Redraw inside the mask", [pos, neg, enc, noise_mask, ref, ks, dec, comp], G_FLOW)
    tag(g, comp, name="IMG-Out")

    x = 8 * COL
    cmp_ = g.node("ImageCompare", (x, 0), (620, 600), [], what="before / after (drag)")
    sv = save(g, (x + 700, 0), "inpaint", size=(620, 620))
    g.group("③ Result", [cmp_, sv], G_RESULT)

    unet, clip, vae = models_row(g, g.bottom() + 260)

    g.link(load, 0, painter, "image")
    g.link(file_mask, 0, pick, "on_false")
    g.link(painter, 1, pick, "on_true")
    g.link(own, 0, pick, "switch", "BOOLEAN")
    g.link(p_ready, 0, pick_p, "on_false")
    g.link(p_own, 0, pick_p, "on_true")
    g.link(own, 0, pick_p, "switch", "BOOLEAN")
    g.link(load, 0, crop, "image")
    g.link(pick, 0, crop, "mask")
    g.link(crop, 1, grow, "mask")
    g.link(grow, 0, see, "mask")
    g.link(see, 0, pv, "images")
    g.link(clip, 0, pos, "clip")
    g.link(pick_p, 0, pos, "text", "STRING")
    g.link(pos, 0, neg, "conditioning")
    g.link(crop, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(enc, 0, noise_mask, "samples")
    g.link(grow, 0, noise_mask, "mask")
    g.link(pos, 0, ref, "positive")
    g.link(neg, 0, ref, "negative")
    g.link(vae, 0, ref, "vae")
    g.link(crop, 0, ref, "images.image0")
    g.link(unet, 0, ks, "model")
    g.link(ref, 0, ks, "positive")
    g.link(ref, 1, ks, "negative")
    g.link(noise_mask, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(load, 0, comp, "destination")
    g.link(dec, 0, comp, "source")
    g.link(grow, 0, comp, "mask")
    g.link(crop, 2, comp, "bbox")
    g.link(comp, 0, sv, "images")
    g.link(load, 0, cmp_, "image_a")
    g.link(comp, 0, cmp_, "image_b")
    return g


# ============================================================================
# 05 · Batches, grids and frames
# ============================================================================

def lesson_batches():
    g = lesson_graph()
    start(g, """# Lesson 5 · Batches, grids and frames

**Goal:** make several images at once, lay them out in a grid, and see that a video is just a batch of images. Here: four **takes** of one shot, as a director's contact sheet.

## Batch size
*Empty Flux 2 Latent* has **batch_size**: 4 makes four different images in one run (each gets its own noise).

## Picking from a batch
**Get Image from Batch** takes images out by position (index 0 is the first).

## Grids
**Stitch Images** puts two images side by side (right) or on top of each other (down). Two side-by-side pairs stitched *down* = a 2×2 contact sheet.

## Frames
**Create Video** turns a batch of images into a video at a frame rate; **Save Video** writes the file. Here the four images become a 2 fps slideshow. Video models (LTX, MiniMax H3) generate the whole batch *together*, so the frames agree: that's the jump from images to video.""", h=1200)
    pos = prompt_node(g, (0, 0), "A lone cartographer in a long coat raises a brass lantern in a vast ice canyon at blue hour, one warm amber light against towering "
                                 "walls of dark ice. Low fog drifts along the canyon floor. Cold teal shadows against the warm light, soft volumetric haze. "
                                 "Wide shot from a low angle, anamorphic 40mm lens, shallow depth of field, oval bokeh, Kodak Vision3 500T, subtle film grain.", size=(460, 220))
    lat = latent(g, (0, 280), 1024, 576, 4, what="BATCH: batch_size 4 = four takes", style=USER, size=(460, 130))
    g.group("CONTROL PANEL", [pos, lat], G_PANEL)

    x = COL
    neg = negative(g, (x, 0))
    ks = ksampler(g, (x, 110), what="draws all four at once")
    dec = decode(g, (x, 460))
    pv = g.node("PreviewImage", (x, 570), (440, 440), [], what="all four (click to flip through)")
    g.group("① Four takes in one run", [neg, ks, dec, pv], G_FLOW)

    x = 2 * COL
    picks = [g.node("ImageFromBatch", (x, i * 150), (440, 100), [("batch_index", i), ("length", 1)], what=f"take {i + 1}") for i in range(4)]
    stitch = [("right", "1 | 2"), ("right", "3 | 4"), ("down", "stack the rows: 2×2")]
    top, bottom, grid = [g.node("ImageStitch", (x + 560, i * 210), (440, 160),
                                [("direction", d), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "white")], what=w)
                         for i, (d, w) in enumerate(stitch)]
    sv = save(g, (x + 1120, 0), "grid", size=(620, 660), what="the contact sheet")
    g.group("② A 2×2 contact sheet of the takes", picks + [top, bottom, grid, sv], G_RESULT)

    y = g.bottom(picks + [top, bottom, grid, sv]) + 260
    video = g.node("CreateVideo", (x, y), (440, 90), [("fps", 2.0)], what="the batch as frames, 2 fps")
    save_v = g.node("SaveVideo", (x + 560, y), (560, 560), [("filename_prefix", "Batches/Frames"), ("format", "auto"), ("format.codec", "auto")],
                    what="saves the slideshow")
    g.group("③ The same batch as video frames", [video, save_v], G_RESULT)

    unet, clip, vae = models_row(g, g.bottom([pv]) + 260)

    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    wire(g, unet, pos, neg, lat, ks, dec, vae)
    g.link(dec, 0, pv, "images")
    for p in picks:
        g.link(dec, 0, p, "image")
    g.link(picks[0], 0, top, "image1")
    g.link(picks[1], 0, top, "image2")
    g.link(picks[2], 0, bottom, "image1")
    g.link(picks[3], 0, bottom, "image2")
    g.link(top, 0, grid, "image1")
    g.link(bottom, 0, grid, "image2")
    g.link(grid, 0, sv, "images")
    g.link(dec, 0, video, "images")
    g.link(video, 0, save_v, "video")

    return g


# ============================================================================
# 06 · Better prompts with a helper
# ============================================================================

def lesson_prompts():
    g = lesson_graph()
    start(g, """# Lesson 6 · Better prompts with a helper

**Goal:** let a language model write your prompt, and see that **longer is not better**. One short **IDEA** goes three ways, same seed:

1. **As typed**: your words, straight to the model.
2. **The long way**: FLUX 3's own prompt writer with its official instructions. It writes 200 words and lists every object.
3. **The director's way**: Qwen 3.5 with **our** instructions. Under 90 words: one subject, one light, two colours, one lens.

## What to look for
- **As typed** is clean but plain: you didn't mention the light, so you get flat daylight.
- **The long way** is crowded: a boat, patches, a cup, a spool, a second needle, none of it asked for. The official instructions want *an actual photograph* with *ordinary* details, and forbid mood; the model then has to fit in every item on the list. With other ideas that turns **strange**: a lighthouse came out as two.
- **The director's way** keeps your idea and adds only what a cinematographer would decide.

## The recipe (works without a helper too)
1. **Subject and place**, in one sentence.
2. **One light**: the time of day and where it comes from.
3. **Air and colour**: fog, dust or snow; cold shadows against warm light.
4. **Camera**: shot size, angle, lens, film stock.

Say what the picture shows, never what it doesn't: *no people* puts people in the model's head.

## Make it yours
The instructions are plain English in **Director's Instructions**. The two examples at the end matter most: the helper copies their style. **Swap in two of your own favourite prompts** and it will write like you.

Both helpers run on this GPU: free, private, no sign-in.""", h=1600)
    idea = g.node("PrimitiveStringMultiline", (0, 0), (460, 200), [("value", "an old fisherman mending his net by a lantern")],
                  what="IDEA: a few words is enough", style=USER)
    seed = g.node("PrimitiveInt", (0, 260), (460, 100), [("value", 7), ("control_after_generate", "fixed")], what="SEED: the same for all three", style=USER)
    lat = latent(g, (0, 420), 1216, 832, what="CANVAS: the same for all three", style=USER, size=(460, 130))
    g.group("CONTROL PANEL", [idea, seed, lat], G_PANEL)
    tag(g, idea, name="TEXT-Idea")

    rows_y = [0, 700, 1400]
    hy = 2400
    helper_clip = g.node("CLIPLoader", (0, hy + 420), (440, 110), [("clip_name", UPSAMPLER), ("type", "flux3"), ("device", "default")],
                         what="loads FLUX 3's prompt writer", models=hf(FLUX3_REPO, f"text_encoders/{UPSAMPLER}", "text_encoders"))
    qwen_clip = g.node("CLIPLoader", (0, hy + 580), (440, 110), [("clip_name", QWEN_HELPER), ("type", "stable_diffusion"), ("device", "default")],
                       what="loads Qwen 3.5 9B", models=hf(QWEN_HELPER_REPO, f"text_encoders/{QWEN_HELPER}", "text_encoders"))
    unet, clip, vae = models_row(g, hy, extra=[helper_clip, qwen_clip])
    tag(g, clip, title="Text Encoder")
    tag(g, helper_clip, title="Long Helper")
    tag(g, qwen_clip, title="Director Helper")

    x = COL
    brief = g.node("PrimitiveStringMultiline", (x, 0), (760, 800), [("value", helper_text("director_helper"))], what="DIRECTOR'S INSTRUCTIONS: short, with examples", style=USER)
    official = g.node("PrimitiveStringMultiline", (x, 860), (760, 400), [("value", UPSAMPLER_SYSTEM)], what="OFFICIAL INSTRUCTIONS: from FLUX 3's template")
    g.group("The helpers' instructions", [brief, official], G_FLOW)
    tag(g, brief, name="TEXT-Director", title="Director's Instructions")
    tag(g, official, name="TEXT-Official", title="Official Instructions")

    x = COL * 3
    as_typed = g.node("PreviewAny", (x, rows_y[0]), (460, 200), [], what="1 · as typed")
    local = textgen(g, (x, rows_y[1]), (460, 420), "2 · the long way")
    qwen = qwen_writer(g, (x, rows_y[2]), (460, 420), "3 · the director's way")
    x2 = x + 560
    shown = [g.node("PreviewAny", (x2, rows_y[1]), (460, 420), [], what="2 · the long prompt"),
             g.node("PreviewAny", (x2, rows_y[2]), (460, 420), [], what="3 · the director's prompt")]
    g.group("① Three prompts from one idea", [as_typed, local, qwen] + shown, G_FLOW)
    names = ("1 As Typed", "2 Long", "3 Director")
    for n, t in ((as_typed, names[0]), (local, names[1]), (qwen, names[2]), (shown[0], names[1]), (shown[1], names[2])):
        tag(g, n, title=t)
    tag(g, local, name="TEXT-Long")
    tag(g, qwen, name="TEXT-Short")

    x3 = x2 + COL
    work, saves = [], []
    for row, src in enumerate((idea, local, qwen)):
        y = rows_y[row]
        enc = g.node("CLIPTextEncode", (x3, y), (440, 120), [("text", "")], what="reads the prompt")
        neg = negative(g, (x3, y + 170))
        ks = ksampler(g, (x3 + 520, y), control="fixed", what="draws it")
        dec = decode(g, (x3 + 520, y + 350))
        sv = save(g, (x3 + 1200 + row * 700, 0), names[row][2:].lower().replace(" ", "-"), size=(600, 620))
        g.link(clip, 0, enc, "clip")
        g.link(src, 0, enc, "text", "STRING")
        g.link(enc, 0, neg, "conditioning")
        wire(g, unet, enc, neg, lat, ks, dec, vae)
        g.link(seed, 0, ks, "seed", "INT")
        g.link(dec, 0, sv, "images")
        for n in (enc, neg, ks, dec, sv):
            tag(g, n, title=names[row])
        tag(g, dec, name=f"IMG-{names[row][2:]}")
        work += [enc, neg, ks, dec]
        saves.append(sv)
    g.group("② Three images, same seed and canvas", work, G_FLOW)
    g.group("③ Side by side", saves, G_RESULT)

    g.link(idea, 0, as_typed, "source")
    g.link(helper_clip, 0, local, "clip")
    g.link(idea, 0, local, "prompt", "STRING")
    g.link(official, 0, local, "system_prompt")
    g.link(local, 0, shown[0], "source")
    g.link(qwen_clip, 0, qwen, "clip")
    g.link(idea, 0, qwen, "prompt", "STRING")
    g.link(brief, 0, qwen, "system_prompt")
    g.link(qwen, 0, shown[1], "source")
    return g


# ============================================================================
# 07 · Lens and film finish
# ============================================================================

ANAMORPHIC = dict(FINISHES)["Anamorphic 35mm"]


def lesson_lens():
    g = lesson_graph()
    start(g, """# Lesson 7 · Lens and film finish

**Goal:** see why a generated image looks *digital* and a film frame doesn't, and add what a real camera adds, one step at a time, previewing each:

1. **Depth**: how far away everything is (*Depth Pro 2*, Apple).
2. **Defocus**: blur by distance, like a real lens at an **F STOP**, with **oval anamorphic bokeh** (*Realistic Bokeh*). The character stays sharp to the edge, the deck near them stays almost sharp, and the blur grows with distance.
3. **Lens**: barrel distortion, colour fringes, vignette, **halation** (the red glow film gets around bright lights) (*ER Lens Effects*).
4. **Glow**: light blooming out of the highlights, stretched sideways like anamorphic glass (*ER Glow*).
5. **Grain** and the **2.39 : 1 crop** (*ER Regrain*, *Image Crop*).

## If the edge of the character looks smeared
Then the depth is the wrong way round. *Depth Pro 2* paints **near = bright**; *Realistic Bokeh* expects **near = dark**, so **depth_invert** must be **on**. Off, it believes the harbour is in front of the character and blurs it *over* the jacket. Every depth tool picks its own direction: check this first.

## F STOP
**1.4** very soft, **2.0** a cinema close-up, **2.8** you can still read the place, **5.6** almost all sharp. Too much blur is what makes it look fake: start at 2.8.

## Settings as text
The ER nodes take their settings as **JSON** text: `{"vignette": 0.35, "halation": 0.2}`. Change a number, Run: only that node and the ones after it re-run.

## In the library
**1-create** workflows have this as **Control · Lens and Film Look**, with presets (Anamorphic 35mm, Spherical, Vintage, 16mm, Product, Anime glow); **7-finish/lens-film-finish** puts it on **your own image or clip**.

**First time?** `make install W=0-tutorials` adds the two node packs (Realistic Bokeh, ER VFX Nodepack, both MIT). Depth Pro 2 downloads its weights on the first run.""", h=1500)
    prompt = prompt_node(g, (0, 0), "A lone figure in a hooded parka stands on the deck of an abandoned icebreaker at blue hour, close to the camera. Far behind, "
                                    "strings of warm amber work lights glow along a frozen harbour. Low fog drifts over the ice, cold teal shadows against the warm "
                                    "lights, soft volumetric haze. Medium shot, 40mm lens, Kodak Vision3 500T, subtle film grain.", what="PROMPT: the shot", size=(460, 220))
    seed = g.node("PrimitiveInt", (0, 280), (460, 100), [("value", 3), ("control_after_generate", "fixed")], what="SEED", style=USER)
    fstop = g.node("PrimitiveFloat", (0, 440), (460, 90), [("value", 2.8)], what="F STOP: lower = blurrier background", style=USER)
    g.group("CONTROL PANEL", [prompt, seed, fstop], G_PANEL)

    hy = 2100
    unet, clip, vae = flux3(g, 0, hy)
    dl = [g.node("DepthPro2Loader", (560, hy), (440, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                 what="loads Depth Pro 2 (Apple): how far away everything is"),
          g.node("LoadBackgroundRemovalModel", (560, hy + 180), (440, 60), [("bg_removal_name", "birefnet_v2_dis5k_bf16.safetensors")],
                 what="loads BiRefNet: finds the main subject",
                 models=hf("Comfy-Org/BiRefNet-v2", "background_removal/birefnet_v2_dis5k_bf16.safetensors", "background_removal"))]
    g.group("Models · loaded once, nothing to change", [unet, clip, vae, *dl], G_HOOD)

    x = COL
    neg = negative(g, (x, 0))
    lat = latent(g, (x, 110), 1536, 768, what="the canvas: 2 : 1, cropped to 2.39 at the end")
    ks = ksampler(g, (x, 290), seed=3, control="fixed")
    dec = decode(g, (x, 640))
    raw = g.node("PreviewImage", (x, 750), (440, 300), [], what="straight from the model: everything sharp")
    g.group("① Make the shot", [neg, lat, ks, dec, raw], G_FLOW)

    x = 2 * COL
    depth = g.node("DepthPro2Estimate", (x, 0), (440, 200), defaults("DepthPro2Estimate", estimate_focal_length=True), what="how far away everything is")
    subject = g.node("RemoveBackground", (x, 250), (440, 80), [], what="finds the main subject (where to focus)")
    dpv = g.node("PreviewImage", (x, 380), (440, 300), [], what="the depth: near is bright, far is dark")
    g.group("② Depth and focus", [depth, subject, dpv], G_FLOW)

    x = 3 * COL
    bokeh = g.node("RealisticBokehDOF", (x, 0), (440, 1150),
                   defaults("RealisticBokehDOF", bokeh_shape="anamorphic", f_stop=2.8, **BOKEH),
                   what="blurs by distance: an anamorphic lens at F STOP",
                   sockets=[{"name": "image", "type": "IMAGE"}, {"name": "depth_map", "type": "IMAGE"}, {"name": "focus_mask", "type": "MASK", "shape": 7}])
    bpv = g.node("PreviewImage", (x, 1200), (440, 300), [], what="after the defocus")
    g.group("③ Defocus (anamorphic bokeh)", [bokeh, bpv], G_FLOW)

    x = 4 * COL
    lens = g.node("ERLensEffects", (x, 0), (440, 300), [("params", json.dumps(ANAMORPHIC["lens"]))], what="distortion, fringes, vignette, halation")
    glow = g.node("ERGlow", (x, 350), (440, 300), [("params", json.dumps(ANAMORPHIC["glow"]))], what="glow, stretched sideways (aspect 3)")
    lpv = g.node("PreviewImage", (x, 700), (440, 300), [], what="after lens and glow")
    g.group("④ Lens and glow", [lens, glow, lpv], G_FLOW)

    x = 5 * COL
    grain = g.node("ERRegrain", (x, 0), (440, 300), [("params", json.dumps(dict(ANAMORPHIC["grain"], amount=0.05)))], what="film grain (500T, fast film)")
    crop = g.node("ImageResizeKJv2", (x, 350), (440, 330),
                  defaults("ImageResizeKJv2", width=1536, height=642, upscale_method="lanczos", keep_proportion="crop", crop_position="center"),
                  what="trims to 2.39 : 1 (scope)")
    g.group("⑤ Grain and crop", [grain, crop], G_FLOW)

    x = 6 * COL
    sv = save(g, (x, 0), "finish", size=(760, 420))
    before = g.node("ImageResizeKJv2", (x, 480), (440, 330),
                  defaults("ImageResizeKJv2", width=1536, height=642, upscale_method="lanczos", keep_proportion="crop", crop_position="center"),
                  what="the raw shot, same crop")
    cmp_ = g.node("ImageCompare", (x, 860), (760, 420), [], what="before / after (drag)")
    g.group("⑥ Result", [sv, before, cmp_], G_RESULT)

    # made last, so the node ids in NAMES and TITLES stay the same
    free = g.node("VRAM_Debug", (2 * COL, 730), (440, 200), [("empty_cache", True), ("gc_collect", True), ("unload_all_models", True)],
                  what="frees the GPU: Depth Pro 2 needs 4 GB of its own")
    next(b for b in g.groups if b["title"].startswith("②"))["bounding"][3] += 400

    g.link(clip, 0, prompt, "clip")
    g.link(prompt, 0, neg, "conditioning")
    wire(g, unet, prompt, neg, lat, ks, dec, vae)
    g.link(seed, 0, ks, "seed", "INT")
    g.link(dec, 0, raw, "images")
    g.link(dl[0], 0, depth, "model")
    g.link(dec, 0, free, "image_pass")
    g.link(free, 1, depth, "image")
    g.link(dl[1], 0, subject, "bg_removal_model")
    g.link(dec, 0, subject, "image")
    g.link(depth, 0, dpv, "images")
    g.link(dec, 0, bokeh, "image")
    g.link(depth, 0, bokeh, "depth_map")
    g.link(subject, 0, bokeh, "focus_mask")
    g.link(fstop, 0, bokeh, "f_stop", "FLOAT")
    g.link(bokeh, 0, bpv, "images")
    g.link(bokeh, 0, lens, "images")
    g.link(lens, 0, glow, "images")
    g.link(glow, 0, lpv, "images")
    g.link(glow, 0, grain, "images")
    g.link(grain, 0, crop, "image")
    g.link(crop, 0, sv, "images")
    g.link(dec, 0, before, "image")
    g.link(before, 0, cmp_, "image_a")
    g.link(crop, 0, cmp_, "image_b")

    return g


# ============================================================================
# 08 · VFX elements: a fire that sits in the shot
# ============================================================================

FIRE_GLOW = {"threshold": 0.7, "size": 1.5, "gain": 0.5, "tint_hue": 28, "tint_sat": 0.3, "blend": 1, "mix": 0.5}


def lesson_vfx():
    g = lesson_graph()
    start(g, """# Lesson 8 · VFX elements: a fire that sits in the shot

**Goal:** put a fire into a shot so that it looks like it was there. The **plate** is a cold night with an oil drum; the **element** is a campfire filmed on black. Both come from FLUX 3.

Laying fire over the whole picture never looks real. Four things make it belong:

1. **It burns in something.** The fire is sized and placed **in the drum**, not over the frame.
2. **Something is in front of it.** The drum hides the bottom of the flames. *SAM 3.1* finds it from the word in **IN FRONT**, and that mask cuts the fire: a **holdout**.
3. **It lights the scene.** An orange light around the fire falls on the snow and the tractor. This is what people forget, and the first thing the eye notices.
4. **It covers what's behind it.** *Screen* alone adds light on light: over a grey sky the flames turn pale and pink. So the plate goes **dark under the flames first**, then the fire is added.

## Controls
- **FIRE SIZE**, **FIRE X**, **FIRE Y**: size, and the fire's left and top edge in pixels. Bigger X = right, bigger Y = down. Change the plate and you place the fire again.
- **FIRELIGHT**: how strongly the fire lights the scene. 0 = off: try it once, to see what it does.
- **IN FRONT**: what hides the fire, in plain words (*oil drum*, *car*, *stone wall*).
- **FINISH WITH FLUX**: on, an edit model (Lesson 3) goes over the finished comp and adds what's tedious by hand, like the firelight on the snow around the drum. Off = your own comp.

## Choosing the element
**Scale has to match.** Shrink a huge blaze into a drum and it looks like a toy: small, busy flames. Ask for a *campfire filmed close up*: a few large tongues.

## In the library
**6-mattes/elements**: more elements, moving ones, and the comp for clips. **2-edit/edit**: the fire drawn straight into the picture.""", h=1800)
    plate_p = prompt_node(g, (0, 0), "A rusty open-topped oil drum stands alone in the snow in front of an abandoned snow tractor, on a vast frozen plain long after sunset, "
                                     "almost night. The drum is close to the camera and slightly left of centre, nothing is burning. Dark jagged mountains behind under a "
                                     "heavy black-blue sky, low fog drifting across the snow. Deep cold teal shadows, very dim moonlight, soft volumetric haze. Eye-level "
                                     "medium wide shot, camera at the height of the drum's rim, anamorphic 40mm lens, Kodak Vision3 500T, subtle film grain.",
                          what="PLATE: the shot", size=(460, 260))
    elem_p = prompt_node(g, (0, 320), "VFX stock element: a small campfire filmed close up against a pure black background, a few large loose tongues of yellow and orange "
                                      "flame, soft and slightly motion-blurred, bright yellow-white at the base and deep orange at the tips, about as wide as it is tall, "
                                      "rising from the bottom centre of the frame, a few sparks above. Wide empty black space on both sides, nothing else in the frame.",
                         what="ELEMENT: fire on pure black", size=(460, 260))
    front = g.node("PrimitiveString", (0, 640), (460, 80), [("value", "oil drum")], what="IN FRONT: what hides the fire", style=USER)
    size = g.node("PrimitiveFloat", (520, 0), (460, 90), [("value", 0.65)], what="FIRE SIZE: 1 = as generated", style=USER)
    fx = g.node("PrimitiveInt", (520, 150), (460, 100), [("value", 396), ("control_after_generate", "fixed")], what="FIRE X: bigger = right", style=USER)
    fy = g.node("PrimitiveInt", (520, 310), (460, 100), [("value", 14), ("control_after_generate", "fixed")], what="FIRE Y: bigger = down", style=USER)
    light = g.node("PrimitiveFloat", (520, 470), (460, 90), [("value", 3.5)], what="FIRELIGHT: 0 = none, up to 5", style=USER)
    finish = g.node("PrimitiveBoolean", (520, 620), (460, 70), [("value", False)], what="FINISH WITH FLUX: on = an edit model goes over it", style=USER)
    g.group("CONTROL PANEL", [plate_p, elem_p, front, size, fx, fy, light, finish], G_PANEL)
    for n, name, title in ((plate_p, "CLIP-Plate", "Plate"), (elem_p, "CLIP-Element", "Element"), (front, "TEXT-In Front", "In Front"), (size, "Fire Size", "Fire Size"),
                           (fx, "Fire X", "Fire X"), (fy, "Fire Y", "Fire Y"), (light, "Firelight", "Firelight"), (finish, "BOOLEAN-Finish", "Finish With FLUX")):
        tag(g, n, name=name, title=title)

    sam = g.node("CheckpointLoaderSimple", (0, 3500), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1: finds things by name",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    unet, clip, vae = models_row(g, 3000, extra=[sam])
    tag(g, sam, name=("MODEL-SAM", 0))
    tag(g, sam, name=("CLIP-SAM", 1))

    # the plate and the element
    x, members, decs = COL * 2, [], []
    for i, (p, label, seed, w) in enumerate(((plate_p, "Plate", 11, 1920), (elem_p, "Element", 9, 1088))):
        y = i * 780
        neg = negative(g, (x, y))
        lat = latent(g, (x, y + 110), w, 1088, what=f"the canvas of the {label.lower()}")
        ks = ksampler(g, (x + 520, y), seed=seed, control="fixed", what=f"draws the {label.lower()}")
        dec = decode(g, (x + 520, y + 350))
        g.link(clip, 0, p, "clip")
        g.link(p, 0, neg, "conditioning")
        wire(g, unet, p, neg, lat, ks, dec, vae)
        for n in (neg, lat, ks, dec):
            tag(g, n, title=label)
        tag(g, dec, name=f"IMG-{label}")
        members += [neg, lat, ks, dec]
        decs.append(dec)
    plate, elem = decs
    g.group("① The plate and the element", members, G_FLOW)

    # place it, cut it
    x = COL * 4
    note = g.note((x, -200), (600, 160), "**Put the fire in the drum.** *Image Crop* cuts off the logs at the bottom (a **garbage matte**), the fire is sized and laid on a black frame as big as "
                  "the plate. *SAM 3.1* masks the drum, *Grow Mask With Blur* pulls the edge in to the front rim, so the flames start **inside**, and the holdout paints that area black: the drum ends up **in front**.", title="What these do")
    crop = g.node("ImageCrop", (x, 0), (440, 180), [("width", 1088), ("height", 740), ("x", 0), ("y", 0)], what="cuts off the logs")
    scaled = g.node("ImageScaleBy", (x, 230), (440, 110), [("upscale_method", "lanczos"), ("scale_by", 0.65)], what="FIRE SIZE")
    black = g.node("EmptyImage", (x, 390), (440, 180), [("width", 1920), ("height", 1088), ("batch_size", 1), ("color", 0)], what="a black frame, the plate's size")
    placed = g.node("ImageCompositeMasked", (x, 620), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="the fire in its place")
    word = g.node("CLIPTextEncode", (x + 520, 0), (440, 120), [("text", "")], what="IN FRONT, for SAM")
    det = g.node("SAM3_Detect", (x + 520, 170), (440, 200), [("threshold", 0.5), ("refine_iterations", 2), ("individual_masks", False)], what="masks the drum")
    hold = g.node("ImageCompositeMasked", (x + 520, 420), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="the holdout: no fire where the drum is")
    hpv = g.node("PreviewImage", (x + 520, 640), (440, 300), [], what="the fire, cut by the drum")
    front_m = g.node("GrowMaskWithBlur", (x + 520, 1000), (440, 310),
                     [("expand", -18), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 4.0),
                      ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], what="lets the fire into the opening")
    g.group("② Put the fire in the drum", [note, crop, scaled, black, placed, word, det, front_m, hold, hpv], G_FLOW)
    for n, t in ((black, "Black"), (placed, "Place the Fire"), (word, "In Front"), (hold, "Holdout"), (hpv, "The Fire, Cut")):
        tag(g, n, title=t)
    tag(g, black, name="IMG-Black")
    g.link(det, 0, front_m, "mask")
    tag(g, front_m, name="MASK-In Front", title="Down to the Front Rim")
    tag(g, hold, name="IMG-Fire")
    g.link(elem, 0, crop, "image")
    g.link(crop, 0, scaled, "image")
    g.link(size, 0, scaled, "scale_by", "FLOAT")
    g.link(black, 0, placed, "destination")
    g.link(scaled, 0, placed, "source")
    g.link(fx, 0, placed, "x", "INT")
    g.link(fy, 0, placed, "y", "INT")
    g.link(sam, 1, word, "clip")
    g.link(front, 0, word, "text", "STRING")
    g.link(sam, 0, det, "model")
    g.link(plate, 0, det, "image")
    g.link(word, 0, det, "conditioning")
    g.link(placed, 0, hold, "destination")
    g.link(black, 0, hold, "source")
    g.link(front_m, 0, hold, "mask")
    g.link(hold, 0, hpv, "images")

    # the light
    x = COL * 6
    note = g.note((x, -200), (600, 160), "**Light the scene.** The fire's own shape, made small, grown and blurred, becomes a soft round light; an orange frame shows through it. **Multiplied** by the plate's "
                  "brightness, it lands on the snow and skips the shadows. The drum's front stays dark: it faces away from the flames.", title="What these do")
    key = g.node("ImageToMask", (x, 0), (440, 90), [("channel", "red")], what="the fire's shape (its brightness)")
    small = g.node("ResizeImageMaskNode", (x, 140), (440, 150), [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 0.2), ("scale_method", "area")],
                   what="small, so the blur reaches far", sockets=[{"name": "input", "type": "*"}])
    soft = g.node("GrowMaskWithBlur", (x, 340), (440, 310),
                  [("expand", 70), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 55.0),
                   ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], what="a wide soft light")
    big = g.node("ResizeImageMaskNode", (x, 700), (440, 170), [("resize_type", "scale dimensions"), ("resize_type.width", 1920), ("resize_type.height", 1088),
                                                                ("resize_type.crop", "disabled"), ("scale_method", "bilinear")], what="back to the plate's size",
                 sockets=[{"name": "input", "type": "*"}])
    orange = g.node("EmptyImage", (x + 520, 0), (440, 180), [("width", 1920), ("height", 1088), ("batch_size", 1), ("color", 0xFF7A22)], what="the colour of firelight")
    glow = g.node("ImageCompositeMasked", (x + 520, 230), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="orange light on black")
    grey_m = g.node("ImageToMask", (x + 520, 450), (440, 90), [("channel", "green")], what="the plate's brightness")
    grey = g.node("MaskToImage", (x + 520, 590), (440, 60), [], what="as a grey picture")
    mult = g.node("ImageBlend", (x + 1040, 0), (440, 160), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="light × surface")
    amount = g.node("ERGrade", (x + 1040, 210), (440, 260), [("multiply", 3.5), ("offset", 0.0), ("gamma", 1.0),
                                                             ("points", '{"bp": [0.0, 0.0, 0.0], "wp": [1.0, 1.0, 1.0], "lift": [0.0, 0.0, 0.0], "gain": [1.0, 1.0, 1.0]}')],
                    what="FIRELIGHT: how strong")
    nofront = g.node("ImageCompositeMasked", (x + 1040, 520), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="none on the drum's front")
    lit = g.node("ImageBlend", (x + 1040, 740), (440, 160), [("blend_factor", 1.0), ("blend_mode", "screen")], what="added to the plate")
    g.group("③ Light the scene", [note, key, small, soft, big, orange, glow, grey_m, grey, mult, amount, nofront, lit], G_FLOW)
    for n, t in ((key, "Shape of the Fire"), (small, "Smaller"), (big, "Full Size"), (orange, "Firelight Colour"), (glow, "The Light"), (grey_m, "Brightness of the Plate"),
                 (mult, "Light × Plate"), (nofront, "Not on the Drum"), (lit, "Add the Light")):
        tag(g, n, title=t)
    tag(g, key, name="MASK-Fire")
    tag(g, lit, name="IMG-Lit Plate")
    g.link(hold, 0, key, "image")
    g.link(key, 0, small, "input")
    g.link(small, 0, soft, "mask")
    g.link(soft, 0, big, "input")
    g.link(black, 0, glow, "destination")
    g.link(orange, 0, glow, "source")
    g.link(big, 0, glow, "mask")
    g.link(plate, 0, grey_m, "image")
    g.link(grey_m, 0, grey, "mask")
    g.link(grey, 0, mult, "image1")
    g.link(glow, 0, mult, "image2")
    g.link(mult, 0, amount, "images")
    g.link(light, 0, amount, "multiply", "FLOAT")
    g.link(amount, 0, nofront, "destination")
    g.link(black, 0, nofront, "source")
    g.link(front_m, 0, nofront, "mask")
    g.link(plate, 0, lit, "image1")
    g.link(nofront, 0, lit, "image2")

    # the comp
    x = COL * 9
    note = g.note((x, -200), (600, 160), "**Add the fire.** First the plate goes black where the flames are (their brightness is the mask), then **Screen** adds the fire: deep orange instead of pale pink. "
                  "*ER Glow* lets the brightest part bleed a little, as in a real lens.", title="What these do")
    dark = g.node("ImageCompositeMasked", (x, 0), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="dark under the flames")
    screen = g.node("ImageBlend", (x, 220), (440, 160), [("blend_factor", 1.0), ("blend_mode", "screen")], what="Screen: the fire added")
    bloom = g.node("ERGlow", (x, 430), (440, 300), [("params", json.dumps(FIRE_GLOW))], what="the glow around the flames")
    g.group("④ Add the fire", [note, dark, screen, bloom], G_FLOW)
    tag(g, dark, title="Dark Under the Flames")
    tag(g, screen, title="Screen the Fire")
    tag(g, bloom, name="IMG-Comp")
    g.link(lit, 0, dark, "destination")
    g.link(black, 0, dark, "source")
    g.link(key, 0, dark, "mask")
    g.link(dark, 0, screen, "image1")
    g.link(hold, 0, screen, "image2")
    g.link(screen, 0, bloom, "images")

    # the optional finish
    x = COL * 10
    note = g.note((x, -200), (600, 160), "**Finish with FLUX** (only with the switch on). FLUX 3 as an edit model, as in Lesson 3: your comp is the reference, the instruction asks for the light a fire "
                  "brings, and to keep everything else.", title="What these do")
    fin_p = prompt_node(g, (x, 0), "Finish this visual effects shot: the fire burns inside the oil drum, its warm light falls on the snow around the drum and on the near side of the "
                                   "tractor. Keep the flames exactly as they are, the same shape and size. Keep the composition, the drum, the tractor, the mountains and the cold blue night exactly "
                                   "as they are.", what="FINISH: what to add, what to keep")
    neg = negative(g, (x, 340))
    lat = latent(g, (x, 450), 1920, 1088, what="an empty canvas")
    ref = g.node("ReferenceMultiLatent", (x + 520, 0), (440, 160), [("resolution", "keep resolution")], what="shows the model your comp",
                 sockets=[{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7},
                          {"name": "vae", "type": "VAE", "shape": 7}, {"name": "images.image0", "type": "IMAGE", "shape": 7, "label": "image0"},
                          {"name": "images.image1", "type": "IMAGE", "shape": 7, "label": "image1"}])
    ks = ksampler(g, (x + 520, 210), steps=FLUX3_STEPS, cfg=1.0, control="fixed", what="draws the finish")
    dec = decode(g, (x + 520, 560))
    sw = g.node("ComfySwitchNode", (x + 520, 670), (440, 100), [("switch", False)], what="FINISH WITH FLUX on, or your comp")
    g.group("⑤ Finish with FLUX (optional)", [note, fin_p, neg, lat, ref, ks, dec, sw], G_FLOW)
    for n in (fin_p, neg, lat, ks, dec):
        tag(g, n, title="Finish")
    tag(g, sw, name="IMG-Out")
    g.link(clip, 0, fin_p, "clip")
    g.link(fin_p, 0, neg, "conditioning")
    g.link(fin_p, 0, ref, "positive")
    g.link(neg, 0, ref, "negative")
    g.link(vae, 0, ref, "vae")
    g.link(bloom, 0, ref, "images.image0")
    g.link(unet, 0, ks, "model")
    g.link(ref, 0, ks, "positive")
    g.link(ref, 1, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(bloom, 0, sw, "on_false")
    g.link(dec, 0, sw, "on_true")
    g.link(finish, 0, sw, "switch", "BOOLEAN")

    x = COL * 12
    cmp_ = g.node("ImageCompare", (x, 0), (760, 460), [], what="plate / comp (drag)")
    sv = save(g, (x + 900, 0), "fire", size=(760, 460), what="the comp")
    g.group("⑥ Result", [cmp_, sv], G_RESULT)
    g.link(plate, 0, cmp_, "image_a")
    g.link(sw, 0, cmp_, "image_b")
    g.link(sw, 0, sv, "images")
    return g


# ============================================================================
# 09 · Split a design into layers
# ============================================================================

MING_REPO = "Comfy-Org/Ming-Image"
POSTER = "tutorial_poster.jpg"
POSTER_LAYERS = """Layer 1: A round navy-blue emblem with a gold ring and an eight-pointed gold compass star, centered above the title.
Layer 2: The film title at the bottom, reading "THE" in small wide-spaced capitals and "CARTOGRAPHER" below it in large cream engraved capitals.
Layer 3: A thin double gold line forming a rectangular frame just inside the edges of the poster.
Layer 4: The tagline at the top, reading "EVERY MAP ENDS SOMEWHERE" in small wide-spaced gold capitals.
Layer 5: A woman with a grey-streaked dark braid, a dark green scarf, an ochre coat and a brown leather satchel, one hand resting on the counter.
Layer 6: Background. A vast sandstone hall at night with arches, a staircase, a curved stone counter with brass lamps, tall windows and a potted palm, darkening towards the bottom."""
LAYER_BRIEF = "Decompose this image into {a} layers with the following specifications:\n\nNumber of layers: {a}\n{b}"


def lesson_layers():
    g = lesson_graph()
    start(g, """# Lesson 9 · Split a design into layers

**Goal:** take a **finished, flat poster** apart into transparent layers (emblem, title, frame, tagline, figure, background), move them around in ComfyUI, and save a **PSD**.

The model is **Ming-Image 0.2 Design-Layer** (Ant Group, 6B, MIT licence: fine for client work). It was trained on posters, ads, UI and characters. It doesn't cut holes: it **repaints** each element whole, and fills in what was hidden behind it.

## You write the layer list
This is the difference from **3-passes/layers** (Qwen-Image-Layered), where you only choose *how many*. Here every layer gets a line:

`Layer 2: The film title at the bottom, reading "THE" in small…`

- **Front to back**: Layer 1 is on top, the last one is always the **Background**.
- **One element per line**: what it is, its colour, where it sits. About 8 to 25 words.
- **Quote every word** of lettering exactly as it's written.
- **Keep lettering lines apart**: with the title and the tagline next to each other in the list, the model mixed them up. Put another element between them, as here, or merge them into one line.
- **Each thing once**: if the satchel is in the woman's line, leave it out of the others.
- **LAYERS** must equal the number of lines.

## Read it left → right
**Load the models** → **Control and Logic** → **Write the brief** (your list in the wording the model was trained on) → **Split into layers** → **Separate the frames** → **Your layers**: a preview, a layer editor, a PSD → **Save Image**: the PNGs, off until you want them.

## SIZE
The model works at two sizes: **1.0** megapixel (1024 class, the default) or **0.25** (512 class: small, good for testing a list). On an RTX 3090, these six layers took about **5 minutes** at 1.0 and **1 minute** at 0.25. More layers also take longer: each one is a full picture.

## The PSD, honestly
*D2 Save PSD* writes each layer as a **solid** picture plus a hidden black-and-white **_mask_** layer. Opened as it is, the top layer hides everything. The note above **Your layers** says how to turn the masks on.

**First time?** `make install W=0-tutorials` fetches the model (12 GB), its text encoder (19.5 GB) and the PSD node; then restart ComfyUI.

**License:** MIT (Ming-Image).""", h=2000)

    image = g.node("LoadImage", (0, 0), (460, 520), [("image", POSTER), ("upload", "image")], what="IMAGE: the flat design to take apart", style=USER)
    layers = g.node("PrimitiveInt", (0, 570), (460, 100), [("value", 6), ("control_after_generate", "fixed")], what="LAYERS: how many lines the list has", style=USER)
    brief = g.node("PrimitiveStringMultiline", (0, 720), (460, 460), [("value", POSTER_LAYERS)], what="LAYER LIST: one line each, front to back", style=USER)
    size = g.node("PrimitiveFloat", (0, 1230), (460, 90), [("value", 1.0)], what="SIZE: megapixels, 1.0 or 0.25", style=USER)
    seed = g.node("PrimitiveInt", (0, 1370), (460, 100), [("value", 42), ("control_after_generate", "fixed")], what="SEED: another split", style=USER)
    g.group("CONTROL PANEL", [image, layers, brief, size, seed], G_PANEL)

    x = COL
    fmt = g.node("StringFormat", (x, 0), (440, 200), [("f_string", LAYER_BRIEF)], what="{a} = LAYERS, {b} = LAYER LIST",
                 sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "shape": 7, "label": "b"},
                          {"name": "values.c", "type": "*", "label": "c"}])
    shown = g.node("PreviewAny", (x, 250), (440, 360), [], what="the brief the model gets")
    n1 = g.note((x, 660), (440, 400), """**① Write the brief.** The model was trained on one exact wording: *Decompose this image into N layers…*, then *Number of layers: N*, then the list. *Format Text* (Lesson 2) writes it for you, so the number is only in one place: **LAYERS**.

If LAYERS and the list disagree, the model has a frame without a description, or a description without a frame: expect an empty or doubled layer.""", title="What these do")
    g.group("① Write the brief", [fmt, shown, n1], G_FLOW)

    x = 2 * COL
    scale = g.node("ImageScaleToTotalPixels", (x, 0), (440, 130), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                   what="to SIZE, sides in steps of 16")
    dims = g.node("GetImageSize", (x, 180), (440, 100), [], what="its width and height")
    enc = g.node("TextEncodeMingImageEdit", (x, 330), (440, 200), [("prompt", "")], what="reads the brief and looks at the poster",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}, {"name": "vae", "type": "VAE", "shape": 7}])
    neg = g.node("ConditioningZeroOut", (x, 580), (440, 60), [], what="the same poster with an empty brief")
    lat = g.node("EmptyQwenImageLayeredLatentImage", (x, 690), (440, 160), [("width", 1024), ("height", 1024), ("layers", 6), ("batch_size", 1)],
                 what="one blank frame per layer, plus one")
    x2 = x + 520
    shift = g.node("ModelSamplingFlux", (x2, 0), (440, 160), [("max_shift", 1.15), ("base_shift", 0.5), ("width", 1024), ("height", 1024)],
                   what="noise schedule for this size")
    ks = g.node("KSampler", (x2, 210), (440, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 12), ("cfg", 2.0),
                                                    ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)],
                what="paints all the layers together, 12 steps")
    n2 = g.note((x2, 560), (440, 480), """**② Split.** The poster goes in twice: the **text encoder** looks at it while reading your brief, and the **VAE** turns it into a clean reference the model keeps in view.

The empty latent is like a very short video: frame 0 for the whole poster, then **one frame per layer**. All are painted together, which is how the model knows that what's on one layer must be missing from the others.

**12 steps, CFG 2** are the authors' settings. CFG 2 compares your brief with an empty one, so each step runs the model twice.""", title="What these do")
    g.group("② Split into layers", [scale, dims, enc, neg, lat, shift, ks, n2], G_FLOW)

    x = 3 * COL + 520
    cut = g.node("LatentCutToBatch", (x, 0), (440, 100), [("dim", "t"), ("slice_size", 1)], what="frames → a batch of pictures")
    dec = g.node("VAEDecode", (x, 150), (440, 60), [], what="latent → pixels with transparency")
    whole = g.node("ImageFromBatch", (x, 260), (440, 100), [("batch_index", 0), ("length", 1)], what="frame 0: the whole poster, repainted")
    only = g.node("ImageFromBatch", (x, 410), (440, 100), [("batch_index", 1), ("length", 6)], what="frames 1 to LAYERS: the layers")
    rev = g.node("ReverseImageBatch", (x, 560), (440, 60), [], what="back to front, for the layer editor")
    stack = g.node("AddLayer", (x, 670), (440, 380),
                   [("name", ""), ("x", 0), ("y", 0), ("opacity", 1.0), ("blend_mode", "normal"), ("rotation", 0.0), ("width", 0), ("height", 0),
                    ("z_index", 0), ("flip_h", False), ("flip_v", False)], what="the batch → a stack of layers")
    n3 = g.note((x, 1100), (440, 340), """**③ Separate the frames.** Ming's VAE decodes to **RGBA**: colour plus transparency.

The batch comes out **front to back**, like your list. *D2 Save PSD* expects that order. *Add Layer* stacks the other way (the first picture is the bottom one), so its copy goes through **Reverse Image Batch**.""", title="What these do")
    g.group("③ Separate the frames", [cut, dec, whole, only, rev, stack, n3], G_FLOW)

    x = 4 * COL + 520
    cmp_ = g.node("ImageCompare", (x, 0), (620, 660), [], what="your poster | the model's repaint (frame 0)")
    sv = save(g, (x, 720), "16_layer", size=(620, 660), what="LAYERS as PNGs, front to back")
    comp = g.node("ImageCompositor", (x + 680, 0), (620, 660), [("compositor", {})], what="the layer editor: move, hide, restack")
    psd = g.node("D2 Save PSD", (x + 680, 720), (620, 180), [("filename_prefix", "Split-Layers/PSD"), ("file_mode", "single_file"),
                                                             ("alpha_name", "_mask_"), ("alpha_name_mode", "simple")],
                 what="one PSD, each layer with its mask", sockets=[{"name": "images", "type": "IMAGE"}])
    n4 = g.note((x + 680, 950), (620, 420), """**Your layers.**

- **Save Image** (the last group, off by default): `Output_00001_.png` is Layer 1 (the front), and so on. Real transparency: drop them into any editor, Nuke or After Effects.
- **Create Layered Image** (*experimental* in ComfyUI): after a run, open its editor to move, scale, hide or restack the layers, then Run again to get your version.
- **D2 Save PSD**: a `.psd` in `output/Split-Layers/`. It numbers from the **bottom**: its *Layer 1* is the background, the last line of your list.
- **Masks in Photoshop**: **File → Scripts → Browse** → `d2_automask.jsx`, in the node pack's *Photoshop script* folder, turns every hidden *_mask_* layer into a real layer mask.

First check the comparison: if frame 0 doesn't look like your poster, the layers won't either. Fix the list or try another SEED.""", title="What these do")
    g.group("④ Your layers · output/tutorials/", [cmp_, sv, comp, psd, n4], G_RESULT)

    hy = g.bottom() + 260
    unet = g.node("UNETLoader", (0, hy), (440, 90), [("unet_name", "ming_image_0.2_design_layer_bf16.safetensors"), ("weight_dtype", "default")],
                  what="loads Ming-Image 0.2 Design-Layer",
                  models=hf(MING_REPO, "diffusion_models/ming_image_0.2_design_layer_bf16.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (0, hy + 140), (440, 110),
                  [("clip_name", "ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  what="loads its text encoder, the Layer version (19.5 GB)",
                  models=hf(MING_REPO, "text_encoders/ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (0, hy + 300), (440, 60), [("vae_name", "ming_image_vae_bf16.safetensors")], what="loads the VAE (latent ↔ RGBA pixels)",
                 models=hf(MING_REPO, "vae/ming_image_vae_bf16.safetensors", "vae"))
    g.group("Models · loaded once, nothing to change", [unet, clip, vae], G_HOOD)

    g.link(brief, 0, fmt, "values.b")
    g.link(layers, 0, fmt, "values.a")
    g.link(fmt, 0, shown, "source")
    g.link(image, 0, scale, "image")
    g.link(size, 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, dims, "image")
    g.link(clip, 0, enc, "clip")
    g.link(scale, 0, enc, "images.image_1")
    g.link(vae, 0, enc, "vae")
    g.link(fmt, 0, enc, "prompt", "STRING")
    g.link(enc, 0, neg, "conditioning")
    g.link(unet, 0, shift, "model")
    for target in (lat, shift):
        g.link(dims, 0, target, "width", "INT")
        g.link(dims, 1, target, "height", "INT")
    g.link(layers, 0, lat, "layers", "INT")
    g.link(shift, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(lat, 0, ks, "latent_image")
    g.link(seed, 0, ks, "seed", "INT")
    g.link(ks, 0, cut, "samples")
    g.link(cut, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, whole, "image")
    g.link(dec, 0, only, "image")
    g.link(layers, 0, only, "length", "INT")
    g.link(only, 0, rev, "images")
    g.link(rev, 0, stack, "image")
    g.link(scale, 0, cmp_, "image_a")
    g.link(whole, 0, cmp_, "image_b")
    g.link(only, 0, sv, "images")
    g.link(stack, 0, comp, "layers")
    g.link(only, 0, psd, "images")

    return g


# ============================================================================
# 10 · Train your own LoRA
# ============================================================================

MOSS_REPO = "Comfy-Org/MOSS-Image"
LORA_SET, LORA_FILE = "tutorial_lora_set.jpg", "moss/ada_adareyne_moss.safetensors"


def lesson_lora():
    g = lesson_graph()
    start(g, """# Lesson 10 · Train your own LoRA

**Goal:** teach a model one new thing (a person, a product, a style) and check that it learned that, and **only** that.

A **LoRA** is a small file (170 MB here) that sits on top of a big model (10 GB) and nudges it. The model itself never changes. Our example is **Ada**, the cartographer of this library: 28 pictures, and a made-up word, **adareyne**, that now means her.

Training isn't a graph: it runs in **ZenTrainer** (MIT), an app inside your ComfyUI. This lesson is the recipe (the two groups after **Control and Logic**) and the test you run afterwards (the rest).

## Do it in this order
1. Read **Choose the pictures, write the captions**: the pictures and their captions. They matter more than any setting.
2. Follow **Train it** to train. On an RTX 3090 the first 450 steps took us **about 13 minutes** with previews. Allow an hour for all 1750, and up to two with **class preservation**.
3. In **Control and Logic**, pick your file in **Lora**, write your trigger word in **Prompt**, and press **Run**.
4. Look at **Compare**. Top row: is it her? Bottom row: is somebody else still somebody else?

**Lora** shows an error until you've trained one: the file isn't part of the download.

## Before you train a person
Only train on someone who said yes, and keep the file to what they agreed to. Ada doesn't exist. Her pictures were made with Qwen Image 2.1, which is for research and non-commercial use, so treat her LoRA as an exercise. For client work, use your own photos.""", h=1500)

    pos_ada = g.node("PrimitiveStringMultiline", (0, 0), (460, 200),
                     [("value", "Film still, adareyne at the helm of a sailing boat at dusk, wearing a navy fisherman's jumper, medium shot")],
                     what="PROMPT: your trigger word in a new place", style=USER)
    pos_other = g.node("PrimitiveStringMultiline", (0, 250), (460, 160),
                       [("value", "A photo of a young man with short red hair sitting in a cafe")],
                       what="SOMEONE ELSE: no trigger word", style=USER)
    lora = g.node("LoraLoaderModelOnly", (0, 460), (460, 130), [("lora_name", LORA_FILE), ("strength_model", 1.0)],
                  what="LORA: your file and its STRENGTH", style=USER)
    seed = g.node("PrimitiveInt", (0, 640), (460, 100), [("value", 7), ("control_after_generate", "fixed")], what="SEED: the same for all four", style=USER)
    g.group("CONTROL PANEL", [pos_ada, pos_other, lora, seed], G_PANEL)

    hy = 1800
    unet = g.node("UNETLoader", (0, hy), (440, 90), [("unet_name", "moss_image_base_bf16.safetensors"), ("weight_dtype", "default")],
                  what="loads MOSS-Image Base (the version to train on)",
                  models=hf(MOSS_REPO, "diffusion_models/moss_image_base_bf16.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (520, hy), (440, 110), [("clip_name", "qwen3.5_9b_bf16.safetensors"), ("type", "moss_image"), ("device", "default")],
                  what="loads the text encoder (Qwen 3.5 9B)", models=hf(MOSS_REPO, "text_encoders/qwen3.5_9b_bf16.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (1040, hy), (440, 60), [("vae_name", "flux2-vae.safetensors")], what="loads the VAE (latent ↔ pixels)",
                 models=hf(MOSS_REPO, "vae/flux2-vae.safetensors", "vae"))
    g.group("Models · loaded once, nothing to change", [unet, clip, vae], G_HOOD)
    g.link(unet, 0, lora, "model")

    x = COL
    pics = g.node("LoadImage", (x, 0), (620, 520), [("image", LORA_SET), ("upload", "image")], what="12 of Ada's 28 training pictures (only to look at)")
    howto = g.note((x, 570), (620, 760), """## Pictures: 15 to 40
- **The same person, everything else different**: clothes, places, light, distance, angle. What never changes is what the model learns, so one red coat in every picture becomes part of her.
- Ada's set: 9 close-ups, 11 medium, 5 full length, 3 in her usual coat.
- Throw out bad ones. We remade 5 of 28: in two she appeared twice.

## Captions: one `.txt` per picture, same name
Name everything that should **stay changeable**. Leave out what should **stick to the word**.

> *adareyne is seated at a table in a café, framed in a medium shot … She wears a maroon knit sweater …*

It says sweater, café and light, so those stay free. It **doesn't** say grey hair, braid or wrinkles: those become *adareyne*. Our first captions did describe her hair, and had to be rewritten.

**The trigger word** is invented on purpose. *Ada* already means something to the model; *adareyne* means nothing yet.""", title="Pictures and captions")
    g.group("① Choose the pictures, write the captions", [pics, howto], G_FLOW)

    x = 2 * COL
    train = g.note((x, 0), (620, 960), """## In ZenTrainer
1. Put the pictures and captions in a folder in `data/input/`, such as `ada_lora`.
2. Open ZenTrainer: the **lotus** in ComfyUI's top bar, or `/zentrainer/` after ComfyUI's address.
3. **New run → Simple**, choose a **character** recipe for **MOSS-Image**, your folder, a name and the trigger word. It can write the captions too: read them all.
4. Write 4 or 5 **preview prompts**: your subject in new places, and at least one **other person without the trigger**.
5. Train. ComfyUI's queue waits until it's done.

## The settings we used
| Setting | Value | Why |
|---|---|---|
| Model | MOSS-Image **Base** | made to be trained; Apache 2.0 |
| Type | LoKr, factor 4, blocks 24–41 | a compact kind of LoRA |
| Steps | 1750 | a ceiling: you may stop earlier |
| Size | 768, then 1024 px | shapes first, detail later |
| Optimizer | Automagic3, 0.0005 | finds its own learning rate |
| Preview and save | every 250 steps | so you can choose |

## When to stop
Trust the **previews**, not the loss: loss jumps around. Stop when it looks like your subject and still obeys the prompt. More steps can make it stiff, with the same pose and clothes each time.

The file lands in `output/zentrainer/loras/` and shows up in **Lora** (press **R** to refresh the list).""", title="Train")
    bleed = g.note((x, 1000), (620, 480), """## The usual problem: everyone turns into her
After 250 steps our first run already drew Ada. But a *young man with red hair* got **her face and her age**. That's **bleed**: the model learned "people look like this" instead of "adareyne looks like this".

**The fix is Class preservation** (Advanced): every other step, the model also practises *woman*, *man* and *person* as they were. In our second run the young man lost her face, but Ada was learned more slowly.

The LoRA here comes from the **first** run, stopped at step 451, so you can see bleed for yourself in **Compare**.""", title="Watch out: bleed")
    g.group("② Train it (in ZenTrainer)", [train, bleed], G_FLOW)

    x3 = 3 * COL
    slg = [g.node("SkipLayerGuidanceDiTSimple", (x3, i * 230), (440, 180),
                  [("double_layers", ""), ("single_layers", "22"), ("start_percent", 0.0), ("end_percent", 1.0)], what=w)
           for i, w in enumerate(("MOSS alone", "MOSS + your LoRA"))]
    g.link(unet, 0, slg[0], "model")
    g.link(lora, 0, slg[1], "model")
    encs = [g.node("CLIPTextEncode", (x3, 460 + i * 170), (440, 120), [("text", "")], what=w) for i, w in enumerate(("reads PROMPT", "reads SOMEONE ELSE", "empty negative"))]
    lat = latent(g, (x3, 970), 1216, 832, what="the canvas, 1 megapixel")
    for e in encs:
        g.link(clip, 0, e, "clip")
    g.link(pos_ada, 0, encs[0], "text", "STRING")
    g.link(pos_other, 0, encs[1], "text", "STRING")
    g.group("③ Two models, two prompts", [*slg, *encs, lat], G_FLOW)

    x4 = 4 * COL
    names = [("PROMPT · without", 0, 0, "17_ada_without"), ("PROMPT · with the LoRA", 0, 1, "17_ada_with"),
             ("SOMEONE ELSE · without", 1, 0, "17_other_without"), ("SOMEONE ELSE · with the LoRA", 1, 1, "17_other_with")]
    members, saves = [], []
    for i, (what, p, m, prefix) in enumerate(names):
        ks = g.node("KSampler", (x4, i * 440), (440, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 2.5),
                    ("sampler_name", "er_sde"), ("scheduler", "simple"), ("denoise", 1.0)], what=what)
        dec = decode(g, (x4, i * 440 + 340))
        wire(g, slg[m], encs[p], encs[2], lat, ks, dec, vae)
        g.link(seed, 0, ks, "seed", "INT")
        sv = save(g, (x4 + 560 + m * 700, p * 620), prefix, size=(660, 560), what=what)
        g.link(dec, 0, sv, "images")
        members += [ks, dec]
        saves.append(sv)
    g.group("④ Draw all four (same seed, same settings)", members, G_FLOW)
    g.group("⑤ Compare: left without, right with the LoRA", saves, G_RESULT)

    return g


HAND_MADE = ["01 Your first image", "02 Controls - dropdowns, toggles, switches"]   # edit these in ComfyUI: the build leaves them alone

LESSONS = [("03 Image to image - and the right model", lesson_img2img, "Image-To-Image"), ("04 Masks - change one part only", lesson_masks, "Masks"),
           ("05 Batches, grids and frames", lesson_batches, "Batches"), ("06 Better prompts with a helper", lesson_prompts, "Prompt-Helper"),
           ("07 Lens and film finish", lesson_lens, "Film-Finish"), ("08 VFX elements - a fire in the shot", lesson_vfx, "VFX-Elements"),
           ("09 Split a design into layers", lesson_layers, "Split-Layers"), ("10 Train your own LoRA", lesson_lora, "Train-LoRA")]

# What restyle() can't work out by itself, for the lessons that don't tag() their nodes. Keys are node ids in the order the
# lesson makes them; (id, slot) for a second output.
NAMES = {
    "07": {15: "IMG-Depth", 16: "MASK-Subject", 4: "F-Stop", 18: "IMG-Defocused", 21: "IMG-Glow", 24: "IMG-Final"},
    "09": {2: "IMG-Poster", 3: "Layers", 4: "TEXT-Layer List", 7: "TEXT-Brief", 10: "IMG-Scaled", 16: "LATENT-Layers", 20: "IMG-Repaint", 21: "IMG-Layers",
           23: "LAYERS-Stack"},
    "10": {2: "TEXT-Prompt", 3: "TEXT-Someone Else", 4: "MODEL-Lora", 13: "MODEL-Without", 14: "MODEL-With", 15: "CLIP-Prompt", 16: "CLIP-Someone Else",
           17: "CLIP-Negative", 20: "IMG-Prompt without", 23: "IMG-Prompt with", 26: "IMG-Other without", 29: "IMG-Other with"},
}
TITLES = {
    "07": {14: "Raw", 17: "Depth", 19: "Defocus", 22: "Lens and Glow", 24: "Final Crop", 26: "Raw Crop"},
    "09": {20: "Whole Poster", 21: "Layers"},
    "10": {13: "Without", 14: "With LoRA", 15: "Prompt", 16: "Someone Else", 17: "Negative",
           **{19 + 3 * i + j: n for i, n in enumerate(("Prompt without", "Prompt with", "Other without", "Other with")) for j in range(3)}},
}
GROUPS = {"CONTROL PANEL": "Control and Logic", "CONTROL PANEL · everything you change is here": "Control and Logic",
          "① Prompt, canvas and seed (shared)": "Control and Logic", "The helper's instructions (edit to change how it writes)": "Helper Instructions",
          "② Bigger (BIGGER on)": "Bigger", "④ Your layers · output/tutorials/": "Your layers", "③ Result": "Look at it", "④ Result": "Look at it",
          "⑥ Result": "Look at it", "③ Result · output/tutorials/": "Look at it", "③ Side by side": "Look at it"}


def build():
    out = []
    for name, fn, folder in LESSONS:
        g, k = fn(), name[:2]
        g = lesson_style.restyle(g, folder, {**NAMES.get(k, {}), **g.names}, {**TITLES.get(k, {}), **g.titles}, GROUPS)
        out.append((DIR / f"{name}.json", g))
    return out
