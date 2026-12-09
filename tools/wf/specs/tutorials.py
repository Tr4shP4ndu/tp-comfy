"""0-tutorials: small lessons, each teaching one idea, all on Z-Image-Turbo so they run in seconds."""
from wf import G_HOOD, G_RESULT, G_STEP, NOTE, USER, WORKFLOWS, Graph, hf

DIR = WORKFLOWS / "0-tutorials"
CAFE, CAFE_MASK = "tutorial_cafe.jpg", "tutorial_cafe_mask.png"
G_LESSON = "#3f789e"
SOLUTION = {"color": "#233", "bgcolor": "#355"}


def lesson_graph():
    g = Graph()
    g.strict = False  # lessons wire across groups on purpose: you see where everything goes
    return g


def start(g, text, h=1100):
    g.note((-660, -60), (600, h), text, title="START HERE")


def challenge(g, pos, text, solution, w=520):
    c = g.note(pos, (w, 380), text, title="Your turn")
    s = g.node("MarkdownNote", (pos[0], pos[1] + 420), (w, 360), [("text", solution)], title="Solution (expand me)",
               style=SOLUTION, collapsed=True)
    return c, s


def zimage(g, x, y, titles=True):
    """The four Z-Image-Turbo loaders, as every lesson uses them."""
    unet = g.node("UNETLoader", (x, y), (400, 90), [("unet_name", "z_image_turbo_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  title="Load Diffusion Model" if titles else None,
                  models=hf("Comfy-Org/z_image_turbo", "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (x, y + 130), (400, 110), [("clip_name", "qwen_3_4b_fp8_mixed.safetensors"), ("type", "lumina2"), ("device", "default")],
                  title="Load CLIP (text encoder)" if titles else None,
                  models=hf("Comfy-Org/z_image_turbo", "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, y + 280), (400, 60), [("vae_name", "ae.safetensors")], title="Load VAE" if titles else None,
                 models=hf("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", "vae"))
    shift = g.node("ModelSamplingAuraFlow", (x, y + 380), (400, 80), [("shift", 3.0), ("sampling", "flow")], title="Model sampling (shift 3)")
    g.link(unet, 0, shift, "model")
    return unet, clip, vae, shift


def ksampler(g, pos, steps=8, seed=42, control="randomize", denoise=1.0, title=None, size=(400, 300)):
    return g.node("KSampler", pos, size, [("seed", seed), ("control_after_generate", control), ("steps", steps), ("cfg", 1.0),
                                          ("sampler_name", "res_multistep"), ("scheduler", "simple"), ("denoise", denoise)], title=title)


def save(g, pos, prefix, size=(600, 640), title=None):
    return g.node("SaveImage", pos, size, [("filename_prefix", f"tutorials/{prefix}")], title=title)


# ============================================================================
# 01 · Your first image
# ============================================================================

def lesson01():
    g = lesson_graph()
    start(g, """# Lesson 1 · Your first image

**Goal:** know what's on the screen and make your first image.

## Nodes, sockets, links
Every box is a **node**: it does one job (load a model, turn text into numbers, draw, save).

- Dots on the **left** are **inputs**, on the **right** **outputs**.
- A **link** (wire) carries data from an output to an input. The colour is the data type: purple MODEL, yellow CLIP, red VAE, orange CONDITIONING, pink LATENT, blue IMAGE. Only the same colours connect.
- **Widgets** are the settings inside a node: text, numbers, dropdowns.

## Run it
Press **Run** (top right) or **Ctrl+Enter**. Nodes light up as they run. The image appears in **Save Image** and is saved to `output/tutorials/`.

## Read it left to right
① load the models → ② encode the prompt → ③ sample: noise becomes an image in 8 steps → ④ save.

## Moving around
- Drag empty canvas to pan, scroll to zoom, **.** (period) to fit everything.
- **Double-click** empty canvas to search and add a node.
- Drag from an output into empty space: it suggests nodes that accept it.
- **Ctrl+Z** undo. Right-click a node for its options.""")

    unet, clip, vae, shift = zimage(g, 0, 0)
    n1 = g.note((0, 520), (400, 420), """**① Load the models.** An image model is three parts:

- **Load Diffusion Model**: the model that draws (Z-Image-Turbo).
- **Load CLIP**: the *text encoder*. It reads your prompt and turns it into numbers the drawing model understands.
- **Load VAE**: translates between pixels and the model's small working format, the *latent*.
- **Model sampling (shift)**: a Z-Image setting: how its steps are spread between big shapes and fine detail.""", title="What these do")
    g.group("① Load the models", [unet, clip, vae, shift, n1], G_LESSON)

    pos = g.node("CLIPTextEncode", (480, 0), (440, 240),
                 [("text", "A red fox curled up asleep in fresh snow at dawn, soft pink light, shallow depth of field, photorealistic.")],
                 title="Prompt (what you want)", style=USER)
    neg = g.node("ConditioningZeroOut", (480, 290), (440, 60), [], title="Negative: nothing (Turbo models skip it)")
    n2 = g.note((480, 400), (440, 380), """**② Say what you want.** *CLIP Text Encode* turns your prompt into **conditioning** (orange): the instructions for the sampler.

The sampler also takes a **negative** conditioning: what to avoid. Turbo models like Z-Image ignore it, so it is just *zeroed out* here.

Write prompts as full sentences: subject, setting, light, style.""", title="What these do")
    g.group("② Say what you want", [pos, neg, n2], G_LESSON)

    latent = g.node("EmptySD3LatentImage", (1000, 0), (400, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)],
                    title="Empty latent (the canvas size)")
    ks = ksampler(g, (1000, 180))
    dec = g.node("VAEDecode", (1000, 520), (400, 50), [])
    n3 = g.note((1000, 620), (400, 400), """**③ Make the image.**

- **Empty latent**: a blank canvas of random noise at the size you want (width × height).
- **KSampler**: the drawing loop. In each of its **8 steps** it removes some noise, guided by the prompt, until an image is left. The **seed** decides the starting noise; *randomize* gives a new one every run.
- **VAE Decode**: turns the finished latent into pixels (blue IMAGE).""", title="What these do")
    g.group("③ Make the image", [latent, ks, dec, n3], G_LESSON)

    sv = save(g, (1480, 0), "01_first")
    g.group("④ Look at it", [sv], G_RESULT)

    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    g.link(shift, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, sv, "images")

    challenge(g, (1480, 720), """## Your turn

1. Change the **prompt** to something of your own and Run.
2. Make it landscape: Empty latent **width 1344, height 768**.
3. In KSampler set **control after generate** to **fixed** and Run twice: the same image both times. Change one word of the prompt: same composition, small change.
4. Find your images: the **Queue** / **Assets** panel on the left, or `output/tutorials/` on the server.""",
              """**3.** The seed is the starting noise. Same seed + same settings = same image; that's how you make controlled comparisons.

**4.** Every Save Image writes to `output/<filename_prefix>_00001_.png`; the prefix here is `tutorials/01_first`.""")
    return g


# ============================================================================
# 02 · How diffusion works: steps, seed, sampler
# ============================================================================

def lesson02():
    g = lesson_graph()
    start(g, """# Lesson 2 · How diffusion works

**Goal:** see what the sampler actually does, and what steps, seed, sampler and CFG mean.

One prompt and one seed go into **four KSamplers** that only differ in **steps** (1, 2, 4, 8). Run it and compare the four previews.

## What you'll see
- **1 step**: blurry shapes and colours. The model has only made one guess from pure noise.
- **2–4 steps**: composition and big shapes settle, details appear.
- **8 steps**: finished. Turbo models are *distilled* to finish in about 8; normal models need 20–50.

## The settings in a KSampler
- **seed**: the starting noise. Same seed = same image.
- **steps**: how many denoising passes.
- **cfg**: how strongly to follow the prompt vs the negative. Turbo models use **1**; normal models 3–7.
- **sampler_name**: the maths of each step (euler, res_multistep, dpmpp_2m...). Changes texture and detail a bit.
- **scheduler**: how the noise level drops from step to step (simple, karras, beta...).
- **denoise**: how much noise to add at the start. 1.0 = from scratch; lower values keep an input image (Lesson 5).

*Preview Image* shows a result without saving it.""")
    unet, clip, vae, shift = zimage(g, 0, 0)
    pos = g.node("CLIPTextEncode", (480, 0), (420, 200),
                 [("text", "A lighthouse on a rocky cliff during a storm, huge waves crashing, dramatic clouds, cinematic.")],
                 title="Prompt", style=USER)
    neg = g.node("ConditioningZeroOut", (480, 250), (420, 60), [])
    latent = g.node("EmptySD3LatentImage", (480, 360), (420, 130), [("width", 768), ("height", 768), ("batch_size", 1)])
    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    g.group("Shared: models, prompt, canvas", [unet, clip, vae, shift, pos, neg, latent], G_LESSON)

    members = []
    for i, steps in enumerate((1, 2, 4, 8)):
        x = 1000 + i * 460
        ks = ksampler(g, (x, 0), steps=steps, control="fixed", title=f"{steps} step{'s' if steps > 1 else ''}", size=(420, 300))
        dec = g.node("VAEDecode", (x, 350), (420, 50), [])
        pv = g.node("PreviewImage", (x, 450), (420, 460), [], title=f"after {steps} step{'s' if steps > 1 else ''}")
        g.link(shift, 0, ks, "model")
        g.link(pos, 0, ks, "positive")
        g.link(neg, 0, ks, "negative")
        g.link(latent, 0, ks, "latent_image")
        g.link(ks, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        g.link(dec, 0, pv, "images")
        members += [ks, dec, pv]
    g.group("Same prompt and seed, more and more steps", members, G_RESULT)

    challenge(g, (1000, 1000), """## Your turn

1. Change the **seed** on all four (same number on each). New composition, same progression.
2. On the 8-step one, set **sampler_name** to **euler**, then **dpmpp_2m**. Compare the texture.
3. Set its **cfg** to 3: Turbo models overcook (harsh, oversaturated) above 1.""",
              """**1.** Seed = composition. Steps = how finished.

**3.** Distilled (turbo) models were trained with guidance built in, so extra CFG pushes them too far. That's why every Turbo workflow here uses cfg 1.""", w=900)
    return g


# ============================================================================
# 03 · Keep it tidy: groups, notes, named links, subgraphs
# ============================================================================

def lesson03():
    g = lesson_graph()
    g.strict = True
    start(g, """# Lesson 3 · Keep it tidy

**Goal:** organise a workflow so you (and others) can read it later. This is Lesson 1's graph, organised the way every workflow in this library is.

## Groups
The coloured boxes. Select nodes and press **Ctrl+G** to group them; drag the title to move everything inside. Right-click the title → **Edit Group** → colour / title.

## Notes
Double-click the canvas → search **Note** (or **Markdown Note**). Use them to say what a part does and what to change.

## Named links (Set / Get)
Instead of long wires: **Set_MODEL** stores a value under a name, **Get_MODEL** reads it anywhere. Same name = connected.
- Right-click a Get → **Go to setter**. Right-click a Set → **Show connections**.
- Quick way: **Shift + middle-click** on an output creates a Set/Get pair (KJNodes setting).

## Collapse, bypass, mute
- **Alt+C**: collapse a node to its title.
- **Ctrl+B**: *bypass*: the node passes its input straight through.
- **Ctrl+M**: *mute*: the node and what depends on it don't run.

## Subgraphs
Select several nodes → right-click → **Convert to Subgraph**. They become one node; double-click it to go inside. Inside, right-click a widget → **Promote** to show it on the outside. This is how ComfyUI's own templates hide their machinery.

## Tidy wiring
- Click the dot in the middle of a link to add a **reroute** point.
- **Settings → Lite Graph → Link Render Mode**: Straight / Linear / Spline, or **PCB** with Cable Management.""")
    unet, clip, vae, shift = zimage(g, 0, 0)
    s_model = g.set_("MODEL", shift, 0, (0, 520))
    s_clip = g.set_("CLIP", clip, 0, (240, 520))
    s_vae = g.set_("VAE", vae, 0, (0, 570))
    g.group("Models (stored as MODEL, CLIP, VAE)", [unet, clip, vae, shift, s_model, s_clip, s_vae], G_HOOD)

    gc = g.get("CLIP", (560, 0))
    pos = g.node("CLIPTextEncode", (800, 0), (420, 200),
                 [("text", "A tiny greenhouse on a windowsill full of succulents, morning light, macro photo.")], title="Prompt", style=USER)
    neg = g.node("ConditioningZeroOut", (800, 250), (420, 60), [])
    gm = g.get("MODEL", (560, 380))
    latent = g.node("EmptySD3LatentImage", (800, 360), (420, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
    ks = ksampler(g, (1260, 0))
    gv = g.get("VAE", (1260, 350))
    dec = g.node("VAEDecode", (1260, 400), (400, 50), [])
    g.link(gc, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    g.link(gm, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(gv, 0, dec, "vae")
    s_img = g.set_("IMAGE", dec, 0, (1260, 500))
    g.group("Generate (reads MODEL, CLIP, VAE by name)", [gc, pos, neg, gm, latent, ks, gv, dec, s_img], G_LESSON)

    gi = g.get("IMAGE", (1760, 0))
    sv = save(g, (2000, 0), "03_tidy")
    g.link(gi, 0, sv, "images")
    g.group("Result", [gi, sv], G_RESULT)

    c, s = challenge(g, (2000, 720), """## Your turn

1. Select the four loader nodes → right-click → **Convert to Subgraph**. Name it *Z-Image models*. Double-click it to look inside, then use the breadcrumb at the top to come back.
2. Collapse the Set nodes (**Alt+C**) and bypass **Prompt** (Ctrl+B): Run, and read the error. Un-bypass.
3. Make your own named link: drag a **Set** node in (double-click → search *Set*), connect *Empty latent* to it, name it *CANVAS*; add a **Get** next to KSampler and pick *CANVAS*.""",
                     """**1.** Subgraph inputs/outputs appear automatically for every wire that crossed the selection.

**2.** Bypassing the prompt breaks the chain: the sampler gets CLIP instead of CONDITIONING. Bypass is for nodes whose input and output are the same type (an upscaler, a filter).

**3.** That's exactly how this library's workflows connect controls to machinery.""")
    return g


# ============================================================================
# 04 · Controls: primitives, dropdowns, switches, text
# ============================================================================

def lesson04():
    g = lesson_graph()
    start(g, """# Lesson 4 · Controls

**Goal:** build the kind of controls the library's workflows have: a dropdown, a toggle, a number, and text that is put together from pieces.

## Primitive nodes
*Primitive String / Int / Float / Boolean* hold one value. Connect one to a node's widget and the widget turns into an input: now one control can drive many nodes, and you can give it a clear title.

## The pieces here
- **SUBJECT** (*Custom Combo*): a dropdown you define yourself; edit its option fields to add choices.
- **PROMPT TEMPLATE**: text with a **{a}** placeholder. *Format Text* replaces {a} with the chosen subject.
- **FINAL QUALITY** (*Primitive Boolean*): a toggle. A **Switch** passes *on_true* or *on_false* on: here 8 steps or 4.
- **SEED** (*Primitive Int*): its *control after generate* makes it randomize every run.
- **Preview Any** shows the finished prompt text.

## Switches are lazy
A Switch only asks for the input it needs: whatever feeds the other side **doesn't run**. The library uses this for the upscaler: with UPSCALE off, the upscaler never runs.""", h=1060)
    unet, clip, vae, shift = zimage(g, 0, 0, titles=False)
    g.group("Models", [unet, clip, vae, shift], G_HOOD)

    subject = g.node("CustomCombo", (480, 0), (380, 200),
                     [("choice", "vintage film camera"), ("index", 0), ("option1", "vintage film camera"), ("option2", "bonsai tree"),
                      ("option3", "cup of espresso"), ("option4", "glass chess piece"), ("option5", "")], title="SUBJECT", style=USER)
    template = g.node("PrimitiveStringMultiline", (480, 240), (380, 180),
                      [("value", "A {a} on a weathered wooden table by a window, soft morning light, shallow depth of field, product photo.")],
                      title="PROMPT TEMPLATE", style=USER)
    quality = g.node("PrimitiveBoolean", (480, 460), (380, 70), [("value", False)], title="FINAL QUALITY", style=USER)
    seed = g.node("PrimitiveInt", (480, 570), (380, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    g.group("Controls", [subject, template, quality, seed], G_STEP)

    fmt = g.node("StringFormat", (940, 0), (360, 150), [("f_string", "{a}")], title="Format Text: put SUBJECT into {a}",
                 sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
    shown = g.node("PreviewAny", (940, 190), (360, 160), [], title="The finished prompt")
    draft = g.node("PrimitiveInt", (940, 400), (360, 90), [("value", 4), ("control_after_generate", "fixed")], title="DRAFT STEPS")
    final = g.node("PrimitiveInt", (940, 530), (360, 90), [("value", 8), ("control_after_generate", "fixed")], title="FINAL STEPS")
    switch = g.node("ComfySwitchNode", (940, 660), (360, 100), [("switch", False)], title="Switch: FINAL QUALITY ? 8 : 4")
    g.group("Logic", [fmt, shown, draft, final, switch], G_LESSON)

    pos = g.node("CLIPTextEncode", (1380, 0), (380, 120), [("text", "")], title="Encode prompt")
    neg = g.node("ConditioningZeroOut", (1380, 170), (380, 50), [])
    latent = g.node("EmptySD3LatentImage", (1380, 270), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)])
    ks = ksampler(g, (1380, 450), size=(380, 300))
    dec = g.node("VAEDecode", (1380, 800), (380, 50), [])
    g.group("Generate", [pos, neg, latent, ks, dec], G_LESSON)
    sv = save(g, (1840, 0), "04_controls")
    g.group("Result", [sv], G_RESULT)

    # f_string comes from the template primitive; the subject fills {a}
    g.link(template, 0, fmt, "f_string", "STRING")
    g.link(subject, 0, fmt, "values.a")
    g.link(fmt, 0, shown, "source")
    g.link(draft, 0, switch, "on_false")
    g.link(final, 0, switch, "on_true")
    g.link(quality, 0, switch, "switch", "BOOLEAN")
    g.link(clip, 0, pos, "clip")
    g.link(fmt, 0, pos, "text", "STRING")
    g.link(pos, 0, neg, "conditioning")
    g.link(shift, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(seed, 0, ks, "seed", "INT")
    g.link(switch, 0, ks, "steps", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, sv, "images")

    challenge(g, (1840, 720), """## Your turn

1. Add a subject: type *paper origami crane* into SUBJECT's empty option field, pick it, Run.
2. Run with FINAL QUALITY off, then on (SEED fixed): 4 vs 8 steps.
3. Make a **SQUARE** toggle: two Primitive Ints (1024 and 1344), a Switch, into Empty latent's **width**.""",
                     """**3.** Drag from the Switch output onto the *width* widget of Empty latent: the widget becomes an input. Do the same for height with another switch (1024 / 768) driven by the same toggle.""")
    return g


# ============================================================================
# 05 · Image to image
# ============================================================================

def lesson05():
    g = lesson_graph()
    start(g, """# Lesson 5 · Image to image

**Goal:** start from an existing image instead of noise, and control how much of it changes.

## How it works
1. **Load Image** reads a picture (here a café photo from the library).
2. **Scale to 1 megapixel**: models work best near the size they were trained on.
3. **VAE Encode**: pixels → latent (the opposite of VAE Decode).
4. **KSampler** with **denoise below 1**: it adds only *part* of the noise and redraws from there, so the original's composition survives.

## DENOISE
| denoise | result (Z-Image-Turbo) |
|---|---|
| 0.3–0.5 | same picture, cleaner or new finish |
| 0.6–0.7 | the style starts to change |
| **0.75** (default) | new style, same layout |
| 0.85–0.95 | loosely inspired by the original |
| 1.0 | the original is ignored |

Turbo models only take 8 steps, so they need more denoise to restyle than classic 20–30 step models (where 0.5–0.6 is typical).

## Your own images
Click **choose file to upload** on Load Image, or right-click → **Open Image**. To reuse a result from another workflow, swap in **Load Image (from Outputs)**: it lists everything in `output/`.""", h=1040)
    unet, clip, vae, shift = zimage(g, 0, 0, titles=False)
    g.group("Models", [unet, clip, vae, shift], G_HOOD)

    load = g.node("LoadImage", (480, 0), (400, 420), [("image", CAFE), ("upload", "image")], title="Load Image", style=USER)
    denoise = g.node("PrimitiveFloat", (480, 470), (400, 80), [("value", 0.75)], title="DENOISE", style=USER)
    prompt = g.node("CLIPTextEncode", (480, 600), (400, 200),
                    [("text", "A watercolor painting of a barista pouring coffee behind a café window, loose washes of color, "
                              "paper texture, hand-painted chalkboard sign.")], title="Prompt: the new style", style=USER)
    g.group("Your image and settings", [load, denoise, prompt], G_STEP)

    scale = g.node("ImageScaleToTotalPixels", (960, 0), (380, 160),
                   [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)], title="Scale to 1 megapixel")
    enc = g.node("VAEEncode", (960, 210), (380, 50), [], title="VAE Encode (pixels → latent)")
    neg = g.node("ConditioningZeroOut", (960, 310), (380, 50), [])
    ks = ksampler(g, (960, 410), denoise=0.75, title="KSampler (denoise from DENOISE)", size=(380, 300))
    dec = g.node("VAEDecode", (960, 760), (380, 50), [])
    g.group("Image to image", [scale, enc, neg, ks, dec], G_LESSON)

    sv = save(g, (1420, 0), "05_img2img", size=(560, 600))
    cmp_ = g.node("ImageCompare", (1420, 650), (560, 560), [], title="Before / after (drag)")
    g.group("Result", [sv, cmp_], G_RESULT)

    g.link(load, 0, scale, "image")
    g.link(scale, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(clip, 0, prompt, "clip")
    g.link(prompt, 0, neg, "conditioning")
    g.link(shift, 0, ks, "model")
    g.link(prompt, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(enc, 0, ks, "latent_image")
    g.link(denoise, 0, ks, "denoise", "FLOAT")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, sv, "images")
    g.link(scale, 0, cmp_, "image_a")
    g.link(dec, 0, cmp_, "image_b")

    challenge(g, (2060, 0), """## Your turn

1. Run with DENOISE **0.4**, **0.75** and **0.9** (set the KSampler seed to fixed). Watch the layout dissolve.
2. Change the prompt to *a 1980s anime still* or *a pencil sketch*.
3. Load one of your own images from Lesson 1: swap Load Image for **Load Image (from Outputs)** (double-click → search).""",
                     """**1.** Denoise is "how far back into the noise do we go". The less noise added, the more of the original structure is left for the model to follow.

This is also how the library's upscaler *Best* works: SeedVR2 re-draws an enlarged image at a low effective denoise.""")
    return g


# ============================================================================
# 06 · Masks: change one part only
# ============================================================================

def lesson06():
    g = lesson_graph()
    start(g, """# Lesson 6 · Masks: change one part only

**Goal:** paint (or load) a mask, clean it up, and redraw only that area. This is *inpainting*. Here it **removes the chalkboard sign**: a clean plate, an everyday VFX job.

## A mask
A black-and-white image: white = change, black = keep. Grey values = partly.

## Clean-up tools
- **Grow Mask With Blur** (KJNodes): *expand* grows the mask (negative shrinks it) so the edit covers the edges; *blur_radius* softens its edge so the paste-back blends. Core has **Grow Mask** for the first half; core's **Feather Mask** sounds like the second but only fades the mask towards the *image borders*.
- Also worth knowing: **Threshold Mask** (hard black/white), **Combine Masks** (add, subtract, intersect), **Invert Mask**.

## Inpainting, step by step
1. **VAE Encode** the whole image.
2. **Set Latent Noise Mask**: tells the sampler to redraw only inside the mask.
3. **KSampler**, denoise 1.0: the masked area is redrawn from scratch, guided by the prompt and by everything around it.
4. **Composite** the new pixels onto the original through the softened mask, so everything outside stays pixel-identical.

## Paint your own mask
Right-click **Load Image** → **Open in MaskEditor**, paint, Save. Then flip **USE MY PAINTED MASK** on.""", h=1080)
    unet, clip, vae, shift = zimage(g, 0, 0, titles=False)
    g.group("Models", [unet, clip, vae, shift], G_HOOD)

    load = g.node("LoadImage", (480, 0), (400, 420), [("image", CAFE), ("upload", "image")], title="Load Image (paint here)", style=USER)
    file_mask = g.node("LoadImageMask", (480, 470), (400, 380), [("image", CAFE_MASK), ("channel", "red"), ("upload", "image")],
                       title="Ready-made mask (the chalkboard)")
    painted = g.node("PrimitiveBoolean", (480, 900), (400, 70), [("value", False)], title="USE MY PAINTED MASK", style=USER)
    prompt = g.node("CLIPTextEncode", (480, 1010), (400, 180),
                    [("text", "An empty wooden counter behind a café window, nothing standing on it, the café interior softly out of focus behind.")],
                    title="Prompt: what goes in the masked area", style=USER)
    g.group("Image, mask and prompt", [load, file_mask, painted, prompt], G_STEP)

    pick = g.node("ComfySwitchNode", (960, 0), (360, 100), [("switch", False)], title="Painted mask or ready-made one")
    grow = g.node("GrowMaskWithBlur", (960, 150), (360, 300), [("expand", 12), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 12.0), ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], title="Grow + soften the mask")
    pv_mask = g.node("MaskToImage", (960, 500), (360, 50), [])
    pv = g.node("PreviewImage", (960, 600), (360, 380), [], title="The mask after grow + soften")
    g.group("Clean up the mask", [pick, grow, pv_mask, pv], G_LESSON)

    enc = g.node("VAEEncode", (1400, 0), (380, 50), [])
    noise_mask = g.node("SetLatentNoiseMask", (1400, 100), (380, 70), [], title="Only redraw inside the mask")
    neg = g.node("ConditioningZeroOut", (1400, 220), (380, 50), [])
    ks = ksampler(g, (1400, 320), denoise=1.0, size=(380, 300))
    dec = g.node("VAEDecode", (1400, 670), (380, 50), [])
    comp = g.node("ImageCompositeMasked", (1400, 770), (380, 160), [("x", 0), ("y", 0), ("resize_source", False)],
                  title="Paste back through the mask")
    g.group("Inpaint", [enc, noise_mask, neg, ks, dec, comp], G_LESSON)

    sv = save(g, (1860, 0), "06_inpaint", size=(560, 600))
    cmp_ = g.node("ImageCompare", (1860, 650), (560, 560), [], title="Before / after (drag)")
    g.group("Result", [sv, cmp_], G_RESULT)

    g.link(file_mask, 0, pick, "on_false")
    g.link(load, 1, pick, "on_true")
    g.link(painted, 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, grow, "mask")
    g.link(grow, 0, pv_mask, "mask")
    g.link(pv_mask, 0, pv, "images")
    g.link(load, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(enc, 0, noise_mask, "samples")
    g.link(grow, 0, noise_mask, "mask")
    g.link(clip, 0, prompt, "clip")
    g.link(prompt, 0, neg, "conditioning")
    g.link(shift, 0, ks, "model")
    g.link(prompt, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(noise_mask, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(load, 0, comp, "destination")
    g.link(dec, 0, comp, "source")
    g.link(grow, 0, comp, "mask")
    g.link(comp, 0, sv, "images")
    g.link(load, 0, cmp_, "image_a")
    g.link(comp, 0, cmp_, "image_b")

    challenge(g, (2500, 0), """## Your turn

1. Set the KSampler seed to **fixed** and Run with a few seeds: each fills the gap differently, nothing outside the mask moves.
2. Paint your own mask over the **coffee cup** (MaskEditor), flip USE MY PAINTED MASK on, prompt *a glass of orange juice*.
3. Set **expand** and **blur_radius** to **0**: see the hard seam. That's why the clean-up matters.
4. Now try to **add** something: *a plate of croissants on the counter*, or a sign that reads *"OPEN"*. Notice how often it's ignored or misspelled.""",
                     """**2.** The painted mask lives inside Load Image's second output (MASK).

**4.** Plain inpainting with an 8-step model fills the hole with whatever fits the scene: great for removing, unreliable for adding a specific object or text. For edits that understand the whole scene (exact text, replace, add, remove, relight), the library's **2-edit/edit** uses a dedicated edit model; this lesson shows the classic technique underneath.""")
    return g


# ============================================================================
# 07 · Batches, grids and frames
# ============================================================================

def lesson07():
    g = lesson_graph()
    start(g, """# Lesson 7 · Batches, grids and frames

**Goal:** make several images at once, lay them out in a grid, and see that a video is just a batch of images.

## Batch size
*Empty latent* has **batch_size**: 4 makes four different images in one run (each gets its own noise).

## Picking from a batch
**Get Image from Batch** takes images out by position (index 0 is the first).

## Grids
**Stitch Images** puts two images side by side (right) or on top of each other (down). Two side-by-side pairs stitched *down* = a 2×2 contact sheet.

## Frames
**Create Video** turns a batch of images into a video at a frame rate; **Save Video** writes the file. Here the four images become a 2 fps slideshow. Video models (LTX, MiniMax H3, Wan) generate the whole batch *together*, so the frames are consistent: that's the jump from images to video.""", h=1000)
    unet, clip, vae, shift = zimage(g, 0, 0, titles=False)
    g.group("Models", [unet, clip, vae, shift], G_HOOD)

    pos = g.node("CLIPTextEncode", (480, 0), (400, 200),
                 [("text", "A paper boat floating on a rain puddle in a city street, reflections of neon signs, close-up.")], title="Prompt", style=USER)
    neg = g.node("ConditioningZeroOut", (480, 250), (400, 50), [])
    latent = g.node("EmptySD3LatentImage", (480, 350), (400, 130), [("width", 768), ("height", 768), ("batch_size", 4)],
                    title="Empty latent, batch_size 4", style=USER)
    ks = ksampler(g, (480, 530), size=(400, 300))
    dec = g.node("VAEDecode", (480, 880), (400, 50), [])
    pv = g.node("PreviewImage", (480, 980), (400, 420), [], title="All four (click to flip through)")
    g.group("Four images in one run", [pos, neg, latent, ks, dec, pv], G_LESSON)

    picks = [g.node("ImageFromBatch", (960, i * 130), (340, 100), [("batch_index", i), ("length", 1)], title=f"Image {i + 1}")
             for i in range(4)]
    top = g.node("ImageStitch", (1340, 0), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "white")],
                 title="1 | 2")
    bottom = g.node("ImageStitch", (1340, 200), (340, 160), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "white")],
                    title="3 | 4")
    grid = g.node("ImageStitch", (1340, 400), (340, 160), [("direction", "down"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "white")],
                  title="stack: 2×2 grid")
    sv = save(g, (1720, 0), "07_grid", size=(560, 620), title="Contact sheet")
    g.group("A 2×2 contact sheet", picks + [top, bottom, grid, sv], G_RESULT)

    video = g.node("CreateVideo", (960, 780), (340, 80), [("fps", 2.0)], title="Create Video (2 fps)")
    save_v = g.node("SaveVideo", (1340, 780), (520, 520), [("filename_prefix", "tutorials/07_frames"), ("format", "auto"), ("format.codec", "auto")])
    g.group("The same batch as video frames", [video, save_v], G_STEP)

    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    g.link(shift, 0, ks, "model")
    g.link(pos, 0, ks, "positive")
    g.link(neg, 0, ks, "negative")
    g.link(latent, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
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

    challenge(g, (2360, 0), """## Your turn

1. batch_size **8** and fps **4**: a two-second slideshow.
2. Make a 1×4 strip: stitch all four **right**.
3. Change Image 4's *batch_index* to 0: the first image twice.""",
                     """Batches are how video models think: a 5-second clip at 24 fps is a batch of ~121 frames, generated together so they agree with each other.""")
    return g


# ============================================================================
# 08 · Reading an official template
# ============================================================================

def lesson08():
    g = lesson_graph()
    start(g, """# Lesson 8 · Reading an official template

**Goal:** take any of ComfyUI's built-in templates and turn it into a workflow you understand and control. Every workflow in this library was made this way.

## 1 · Find one
**Workflow → Browse Templates** (or the Templates icon on the left). Categories: Image, Image Tools, Video, Video Tools, Audio, 3D. Each card names the model.

## 2 · Get its models
Opening a template whose models are missing shows a **missing models** dialog with download links and the folder each file goes in. In this setup: add them to a `deps.yaml` and `make install W=...`, or let the dialog download them.

## 3 · Look inside
Many templates are one big **subgraph** node. Double-click to enter, or right-click → **Unpack Subgraph** to flatten it.

## 4 · Find the controls
Which widgets would you actually change? Prompt, size, seed, steps, strength. Pull those out into Primitive nodes (Lesson 4) with clear titles.

## 5 · Organise
Group the machinery, add notes, connect controls with named links (Lesson 3).

## 6 · Test
Run with defaults, then each option. Keep the seed fixed when comparing.""", h=1020)
    g.note((0, 0), (640, 1020), """## Example: the Z-Image template → *Image Generation (Z-Image-Turbo)*

**The template** (*Z-Image-Turbo Int8: Text to Image*) is one subgraph node with: UNETLoader, CLIPLoader, VAELoader, ModelSamplingAuraFlow (shift 3), CLIPTextEncode, ConditioningZeroOut, EmptySD3LatentImage, KSampler (8 steps, cfg 1, res_multistep), VAEDecode, SaveImage.

**What the library version added**

| Added | Why |
|---|---|
| PROMPT, IMAGE SIZE, SEED as green controls with notes | the things you change, in one place |
| LOOK + a library of style words (Format Text → Extract Text → Concatenate) | a cinematic look without rewriting the prompt |
| Resolution Selector (aspect + megapixels) | sizes the model likes, without maths |
| UPSCALE / BEST QUALITY toggles → RealESRGAN or SeedVR2, lazy switches | bigger final images; the unused upscaler never runs |
| Set/Get named links, grey machinery groups | readable at a glance |
| Before/after compare, "Prompt sent to the model" | see what happened |

**Same models, same sampler settings**: nothing about how the image is made changed, only how you control and read it.""",
           title="Worked example")
    g.note((700, 0), (560, 1020), """## Your turn

1. Open **Browse Templates → Image Tools → Depth Estimation: Depth Anything 3**.
2. Unpack its subgraph. Find: the model loader, the depth node, the output.
3. Which widget would you make a green control? (Hint: the input image.)
4. Save it as your own (**Workflow → Save As** → `my/depth`), add a group and a note.

When you're done, compare with this library's **3-passes/passes**, which started from that same template.

## Where to go next
- **1-create**: Z-Image (fast, cinematic), Krea 2 (realistic photos), Ming (design and text).
- **2-edit**: change, add or replace things in an image.
- **3-passes**: depth, normals, lines, pose and masks for VFX.""", title="Your turn")
    return g


LESSONS = [("01 Your first image", lesson01), ("02 How diffusion works", lesson02), ("03 Keep it tidy", lesson03),
           ("04 Controls - dropdowns, toggles, switches", lesson04), ("05 Image to image", lesson05),
           ("06 Masks - change one part only", lesson06), ("07 Batches, grids and frames", lesson07),
           ("08 Reading an official template", lesson08)]


def build():
    return [(DIR / f"{name}.json", fn()) for name, fn in LESSONS]
