"""0-tutorials: small lessons, each teaching one idea with professional subjects (film stills, environments,
architecture, anime, VFX), on FLUX 3 Klein (the library's image model), plus Anima for anime in Lesson 12.

Same house layout as the rest of the library, kept visible for learning: read left → right (① ② ③ …), the models that
never change sit in a row at the bottom, nodes keep ComfyUI's own name followed by what they do, and from Lesson 4 on the
green controls live in one CONTROL PANEL. Lessons wire across groups on purpose (you see where everything goes)."""
import json

from blocks import (CLAUDE_MODEL, FINISHES, FLUX3_CLIP, FLUX3_REPO, FLUX3_SAMPLER, FLUX3_STEPS, FLUX3_UNET, FLUX3_VAE, G_FLOW, G_PANEL,
                    UPSAMPLER, UPSAMPLER_SYSTEM, anima_loaders, combo, defaults)
from wf import G_HOOD, G_RESULT, USER, WORKFLOWS, Graph, hf

DIR = WORKFLOWS / "0-tutorials"
CAFE, CAFE_MASK = "tutorial_cafe.jpg", "tutorial_cafe_mask.png"
SOLUTION = {"color": "#233", "bgcolor": "#355"}
COL = 700               # one step column: 440-wide nodes + the gap


def lesson_graph():
    g = Graph()
    g.strict = False  # lessons wire across groups on purpose: you see where everything goes
    return g


def start(g, text, h=1200):
    g.note((-720, -60), (640, h), text, title="START HERE")


def challenge(g, pos, text, solution, w=520):
    c = g.note(pos, (w, 400), text, title="Your turn")
    s = g.node("MarkdownNote", (pos[0], pos[1] + 440), (w, 360), [("text", solution)], title="Solution (expand me)",
               style=SOLUTION, collapsed=True)
    return c, s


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
    """The models at the bottom: nothing to change there."""
    unet, clip, vae = flux3(g, x, y)
    g.group("Models · loaded once, nothing to change", [unet, clip, vae, *extra], G_HOOD)
    return unet, clip, vae


def prompt_node(g, pos, text, what="PROMPT: what you want", size=(440, 220)):
    return g.node("CLIPTextEncode", pos, size, [("text", text)], what=what, style=USER)


def negative(g, pos, size=(440, 60)):
    return g.node("ConditioningZeroOut", pos, size, [], what="empty negative (FLUX 3 runs at CFG 1)")


def latent(g, pos, w=1024, h=1024, batch=1, what="the blank canvas (width × height)", style=None, size=(440, 130)):
    return g.node("EmptyFlux2LatentImage", pos, size, [("width", w), ("height", h), ("batch_size", batch)], what=what, style=style)


def ksampler(g, pos, steps=FLUX3_STEPS, seed=42, control="randomize", denoise=1.0, what=None, size=(440, 300)):
    return g.node("KSampler", pos, size, [("seed", seed), ("control_after_generate", control), ("steps", steps), ("cfg", 1.0),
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


READING = """## How every workflow here is laid out
- Read it **left → right**: the numbered groups ① ② ③ run in that order.
- **Green** nodes are the ones you change. The **grey** group at the bottom loads the models: nothing to change there.
- Every node keeps ComfyUI's own name, then what it does: *Load Diffusion Model - loads FLUX 3 Klein*. Search for the first part (double-click the canvas) to add one yourself."""


# ============================================================================
# 01 · Your first image
# ============================================================================

def lesson01():
    g = lesson_graph()
    start(g, f"""# Lesson 1 · Your first image

**Goal:** know what's on the screen and make your first **film still** with **FLUX 3 Klein**, the library's image model: a rainy night street through an anamorphic lens, in a widescreen frame.

## Nodes, sockets, links
Every box is a **node**: it does one job (load a model, read the prompt, draw, save).

- Dots on the **left** are **inputs**, on the **right** **outputs**.
- A **link** (wire) carries data from an output to an input. The colour is the data type: purple MODEL, yellow CLIP, red VAE, orange CONDITIONING, pink LATENT, blue IMAGE. Only the same colours connect.
- **Widgets** are the settings inside a node: text, numbers, dropdowns.

## Run it
Press **Run** (top right) or **Ctrl+Enter**. Nodes light up as they run; the image appears in **Save Image** and lands in `output/tutorials/`. The first run loads the models (~30 s), then each image takes about 5 s.

{READING}

## Moving around
- Drag empty canvas to pan, scroll to zoom, **.** (period) to fit everything.
- **Double-click** empty canvas to search and add a node.
- Drag from an output into empty space: it suggests nodes that accept it.
- **Ctrl+Z** undo. Right-click a node for its options.

**First time?** FLUX 3 Klein is gated: accept its license on Hugging Face, put `HF_TOKEN` in `.env`, then `make install W=0-tutorials`.""", h=1500)

    unet, clip, vae = flux3(g, 0, 0)
    n1 = g.note((0, 440), (440, 440), """**① Load the models.** An image model comes in three parts:

- **Load Diffusion Model**: the model that draws (FLUX 3 Klein).
- **Load CLIP**: the *text encoder*. It reads your prompt and turns it into numbers the drawing model understands (a small Qwen language model).
- **Load VAE**: translates between pixels and the model's small working format, the *latent*.""", title="What these do")
    g.group("① Load the models", [unet, clip, vae, n1], G_HOOD)

    x = COL
    pos = prompt_node(g, (x, 0), "Cinematic film still: a woman in a red raincoat waits under a flickering neon sign on a rain-soaked Tokyo side "
                                 "street at night, steam rising from a grate, reflections on the wet asphalt. Shot on an anamorphic 40mm lens, "
                                 "shallow depth of field, oval bokeh, Kodak Vision3 500T, subtle film grain.")
    neg = negative(g, (x, 270))
    n2 = g.note((x, 380), (440, 400), """**② Say what you want.** *CLIP Text Encode* turns your prompt into **conditioning** (orange): the instructions for the sampler.

The sampler also takes a **negative** conditioning: what to avoid. FLUX 3 Klein is *distilled* to run without one (CFG 1), so it is just *zeroed out*.

Write prompts like a cinematographer: **subject, setting, light, lens, film stock**. *Anamorphic 40mm*, *shallow depth of field* and *500T* all change the picture.""", title="What these do")
    g.group("② Say what you want", [pos, neg, n2], G_FLOW)

    x = 2 * COL
    lat = latent(g, (x, 0), 1536, 640, what="the canvas: 1536 × 640, a 2.4:1 widescreen frame")
    ks = ksampler(g, (x, 180))
    dec = decode(g, (x, 530))
    n3 = g.note((x, 640), (440, 420), f"""**③ Make the image.**

- **Empty Flux 2 Latent**: a blank canvas of random noise at your size (width × height). **1536 × 640** is the cinema *scope* shape (about 2.4 : 1) at one megapixel, the size FLUX 3 likes.
- **KSampler**: the drawing loop. In each of its **{FLUX3_STEPS} steps** it removes some noise, guided by the prompt, until an image is left. The **seed** decides the starting noise; *randomize* gives a new one every run.
- **VAE Decode**: turns the finished latent into pixels (blue IMAGE).""", title="What these do")
    g.group("③ Make the image", [lat, ks, dec, n3], G_FLOW)

    sv = save(g, (3 * COL, 0), "01_first")
    g.group("④ Look at it", [sv], G_RESULT)

    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    wire(g, unet, pos, neg, lat, ks, dec, vae)
    g.link(dec, 0, sv, "images")

    challenge(g, (3 * COL + 760, 0), """## Your turn

1. Change the **prompt** to a shot of your own: keep the *lens* and *film stock* words, change the subject.
2. Make it a vertical **poster**: Empty Flux 2 Latent **width 832, height 1216**.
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
    start(g, f"""# Lesson 2 · How diffusion works

**Goal:** see what the sampler actually does, and what steps, seed, sampler and CFG mean.

One **environment establishing shot** and one **SEED** go into **four KSamplers** that only differ in **steps** (1, 4, 8, {FLUX3_STEPS}). Run it and compare the four previews, left to right.

## What you'll see
- **1 step**: blurry shapes and colours. The model has made one guess from pure noise.
- **4–8 steps**: composition and big shapes settle, details appear.
- **{FLUX3_STEPS} steps**: finished. Distilled models like FLUX 3 Klein finish in about {FLUX3_STEPS}; undistilled ones need 30–50.

## The settings in a KSampler
- **seed**: the starting noise. Same seed = same image. Here one green **SEED** node feeds all four.
- **steps**: how many denoising passes.
- **cfg**: how strongly to follow the prompt vs the negative. Distilled models use **1**; others 3–7.
- **sampler_name**: the maths of each step (er_sde, euler, dpmpp_2m…). Changes texture and detail a bit.
- **scheduler**: how the noise level drops from step to step (simple, karras, beta…).
- **denoise**: how much noise to add at the start. 1.0 = from scratch; lower keeps an input image (Lesson 5).

*Preview Image* shows a result without saving it.""", h=1400)
    seed = g.node("PrimitiveInt", (0, 0), (440, 100), [("value", 42), ("control_after_generate", "fixed")], what="SEED: the same for all four",
                  style=USER)
    pos = prompt_node(g, (0, 150), "Wide establishing shot: an ancient stone monastery on a cliff edge above a sea of clouds at sunrise, "
                                    "tiny pilgrims on the stairway, epic scale, matte painting, cinematic, volumetric light.")
    neg = negative(g, (0, 420))
    lat = latent(g, (0, 530), 1024, 576, what="the canvas: 16:9, small for speed")
    g.group("① Prompt, canvas and seed (shared)", [seed, pos, neg, lat], G_PANEL)

    members, samplers = [], []
    for i, steps in enumerate((1, 4, 8, FLUX3_STEPS)):
        x = COL + i * 560
        label = f"{steps} step{'s' if steps > 1 else ''}"
        ks = ksampler(g, (x, 0), steps=steps, control="fixed", what=f"stops after {label}", size=(460, 300))
        dec = decode(g, (x, 350), size=(460, 60))
        pv = g.node("PreviewImage", (x, 460), (460, 480), [], what=f"after {label}")
        g.link(seed, 0, ks, "seed", "INT")
        g.link(dec, 0, pv, "images")
        members += [ks, dec, pv]
        samplers.append((ks, dec))
    g.group("② Same prompt and seed, more and more steps (left → right)", members, G_RESULT)

    hy = g.bottom() + 260
    unet, clip, vae = models_row(g, hy)
    g.link(clip, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    for ks, dec in samplers:
        wire(g, unet, pos, neg, lat, ks, dec, vae)

    challenge(g, (COL, hy), """## Your turn

1. Change **SEED** (one node, all four follow). New composition, same progression.
2. On the 15-step one, set **sampler_name** to **euler**, then **dpmpp_2m**. Compare the texture.
3. Set its **cfg** to 3: distilled models overcook (harsh, oversaturated) above 1.""",
              """**1.** Seed = composition. Steps = how finished. One control feeding many nodes is how every library workflow's **CONTROL PANEL** works (Lesson 4).

**3.** Distilled models were trained with guidance built in, so extra CFG pushes them too far. That's why FLUX 3 Klein runs at cfg 1 everywhere here.""",
              w=900)
    return g



# ============================================================================
# 03 · Keep it tidy: groups, notes, titles, named links, subgraphs
# ============================================================================

def lesson03():
    g = lesson_graph()
    g.strict = True
    start(g, """# Lesson 3 · Keep it tidy

**Goal:** organise a workflow so you (and others) can read it later. This is Lesson 1's graph making an **architecture interior**, organised the way every workflow in this library is: **left → right**, the models at the **bottom**, no wire crossing between groups.

## Groups
The coloured boxes. Select nodes and press **Ctrl+G** to group them; drag the title to move everything inside. Right-click the title → **Edit Group** → colour / title.

## Titles: name - what it does
Double-click a node's title to rename it. Keep ComfyUI's own name at the front and add what it does: *KSampler - draws the image in 15 steps*. You still know which node it is (and can search for it), and anyone can read what it's for.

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
Select several nodes → right-click → **Convert to Subgraph**. They become one node; double-click to go inside. Inside, right-click a widget → **Promote** to show it outside. ComfyUI's own templates hide their machinery this way.""", h=1600)
    # Bottom row first, so the steps can Get what it Sets
    hy = 900
    unet, clip, vae = flux3(g, 0, hy)
    sets = [g.set_("MODEL", unet, 0, (480, hy + 10)), g.set_("CLIP", clip, 0, (480, hy + 150)), g.set_("VAE", vae, 0, (480, hy + 310))]
    g.group("Models (stored as MODEL, CLIP, VAE) · nothing to change", [unet, clip, vae] + sets, G_HOOD)

    gc = g.get("CLIP", (0, 0))
    pos = prompt_node(g, (260, 0), "Architectural photograph of a minimalist concrete living room with floor-to-ceiling windows overlooking a "
                                    "misty pine forest, soft overcast light, oak floor, a single designer lounge chair, editorial interior "
                                    "photography, 24mm tilt-shift lens, straight verticals.")
    neg = negative(g, (260, 270))
    g.link(gc, 0, pos, "clip")
    g.link(pos, 0, neg, "conditioning")
    s_pos, s_neg = g.set_("POSITIVE", pos, 0, (260, 380)), g.set_("NEGATIVE", neg, 0, (500, 380))
    g.group("① Say what you want", [gc, pos, neg, s_pos, s_neg], G_FLOW)

    x = 260 + COL + 100
    gets = [g.get(n, (x, i * 50)) for i, n in enumerate(("MODEL", "POSITIVE", "NEGATIVE", "VAE"))]
    lat = latent(g, (x + 260, 0))
    ks = ksampler(g, (x + 260, 180))
    dec = decode(g, (x + 260, 530))
    wire(g, gets[0], gets[1], gets[2], lat, ks, dec, gets[3])
    s_img = g.set_("IMAGE", dec, 0, (x + 260, 630))
    g.group("② Make the image (reads MODEL, POSITIVE, NEGATIVE, VAE by name)", gets + [lat, ks, dec, s_img], G_FLOW)

    x += 260 + COL
    gi = g.get("IMAGE", (x, 0))
    sv = save(g, (x + 260, 0), "03_tidy")
    g.link(gi, 0, sv, "images")
    g.group("③ Result", [gi, sv], G_RESULT)

    challenge(g, (x + 260 + 700, 0), """## Your turn

1. Select the three loaders at the bottom → right-click → **Convert to Subgraph**. Name it *FLUX 3 models*. Double-click it to look inside, then use the breadcrumb at the top to come back.
2. Rename **VAE Decode - latent → pixels** to your own words, keeping *VAE Decode* at the front.
3. Bypass the **Prompt** node (Ctrl+B): Run and read the error. Un-bypass.
4. Make your own named link: add a **Set** node (double-click → search *Set*), connect *Empty Flux 2 Latent* to it, name it *CANVAS*; add a **Get** next to KSampler and pick *CANVAS*.""",
                     """**1.** Subgraph inputs/outputs appear automatically for every wire that crossed the selection.

**3.** Bypassing the prompt breaks the chain: the sampler gets CLIP instead of CONDITIONING. Bypass is for nodes whose input and output are the same type (an upscaler, a filter).

**4.** That's exactly how the library's control panels feed the steps.""")
    return g


# ============================================================================
# 04 · Controls: the control panel, dropdowns, toggles, switches
# ============================================================================

def lesson04():
    g = lesson_graph()
    start(g, f"""# Lesson 4 · The control panel

**Goal:** build what every library workflow has on its left: a **CONTROL PANEL** where everything you change lives, so you never dig through the machinery. Two dropdowns speak **film grammar** (the SHOT and the LENS), a toggle, a number, and text put together from pieces.

## Primitive nodes
*Text / Int / Float / Boolean* (search *Primitive*) hold one value. Connect one to a node's widget and the widget becomes an input: one control can drive many nodes, and it gets a clear title.

## The controls here
- **SHOT** and **LENS** (*Custom Combo*): dropdowns you define yourself; type into the empty option field to add a choice.
- **PROMPT TEMPLATE** (*Text (Multiline)*): text with **{{a}}** and **{{b}}** placeholders. *Format Text* puts the shot and the lens there.
- **FINAL QUALITY** (*Boolean*): a toggle. An *If/Else Switch* passes *on_true* or *on_false* on: {FLUX3_STEPS} steps or 6.
- **SEED** (*Int*): *control after generate* = randomize gives a new image every run.

## Switches are lazy
A switch only asks for the input it needs: whatever feeds the other side **doesn't run**. The library uses this everywhere: the upscaler runs only with UPSCALE on, the prompt helper only when it's not Off.

**Read it left → right:** control panel → ① the logic → ② make the image → ③ result. Models at the bottom.""", h=1400)
    subject = g.node("CustomCombo", (0, 0), (460, 210),
                     combo(["wide establishing shot", "medium shot", "close-up", "over-the-shoulder shot"], 2),
                     what="SHOT: how close the camera is", style=USER)
    lens = g.node("CustomCombo", (0, 260), (460, 210),
                  combo(["anamorphic 40mm lens, oval bokeh, horizontal lens flares", "spherical 35mm lens, natural perspective",
                         "85mm portrait lens, creamy background blur", "18mm wide-angle lens, deep focus"]),
                  what="LENS: the look of the glass", style=USER)
    template = g.node("PrimitiveStringMultiline", (0, 530), (460, 200),
                      [("value", "Cinematic film still, {a}: an astronaut in a scuffed white suit stands in a flooded cathedral, "
                                 "shafts of light through broken stained glass. Shot on an {b}, Kodak Vision3 film.")],
                      what="PROMPT TEMPLATE: {a} = SHOT, {b} = LENS", style=USER)
    quality = g.node("PrimitiveBoolean", (0, 790), (460, 70), [("value", False)], what="FINAL QUALITY: off = quick draft", style=USER)
    seed = g.node("PrimitiveInt", (0, 920), (460, 100), [("value", 7), ("control_after_generate", "randomize")], what="SEED: new image each run",
                  style=USER)
    g.group("CONTROL PANEL", [subject, lens, template, quality, seed], G_PANEL)

    x = COL
    fmt = g.node("StringFormat", (x, 0), (440, 150), [("f_string", "{a}")], what="puts SHOT into {a}, LENS into {b}",
                 sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "shape": 7, "label": "b"},
                          {"name": "values.c", "type": "*", "label": "c"}])
    shown = g.node("PreviewAny", (x, 200), (440, 180), [], what="the finished prompt")
    draft = g.node("PrimitiveInt", (x, 440), (440, 100), [("value", 6), ("control_after_generate", "fixed")], what="DRAFT STEPS")
    final = g.node("PrimitiveInt", (x, 600), (440, 100), [("value", FLUX3_STEPS), ("control_after_generate", "fixed")], what="FINAL STEPS")
    switch = g.node("ComfySwitchNode", (x, 760), (440, 100), [("switch", False)], what=f"FINAL QUALITY ? {FLUX3_STEPS} : 6 steps")
    g.group("① The logic", [fmt, shown, draft, final, switch], G_FLOW)

    x = 2 * COL
    pos = g.node("CLIPTextEncode", (x, 0), (440, 120), [("text", "")], what="reads the finished prompt")
    neg = negative(g, (x, 170))
    lat = latent(g, (x, 280), 1344, 768, what="the canvas: 16:9")
    ks = ksampler(g, (x, 460), what="draws it (steps from the switch)")
    dec = decode(g, (x, 810))
    g.group("② Make the image", [pos, neg, lat, ks, dec], G_FLOW)
    sv = save(g, (3 * COL, 0), "04_controls")
    g.group("③ Result", [sv], G_RESULT)

    unet, clip, vae = models_row(g, g.bottom() + 260)

    g.link(template, 0, fmt, "f_string", "STRING")
    g.link(subject, 0, fmt, "values.a")
    g.link(lens, 0, fmt, "values.b")
    g.link(fmt, 0, shown, "source")
    g.link(draft, 0, switch, "on_false")
    g.link(final, 0, switch, "on_true")
    g.link(quality, 0, switch, "switch", "BOOLEAN")
    g.link(clip, 0, pos, "clip")
    g.link(fmt, 0, pos, "text", "STRING")
    g.link(pos, 0, neg, "conditioning")
    wire(g, unet, pos, neg, lat, ks, dec, vae)
    g.link(seed, 0, ks, "seed", "INT")
    g.link(switch, 0, ks, "steps", "INT")
    g.link(dec, 0, sv, "images")

    challenge(g, (3 * COL + 760, 0), """## Your turn

1. Add a shot: type *low-angle shot* into SHOT's empty option field, pick it, Run. Then try every LENS with SEED fixed.
2. Run with FINAL QUALITY off, then on (SEED fixed): 6 vs 15 steps.
3. Make a **SQUARE** toggle in the control panel: two *Int* nodes (1024 and 1344), an *If/Else Switch*, into Empty Flux 2 Latent's **width**.""",
                     """**1.** This is how the library's **1-create/film-still** builds its prompt: SHOT, LENS and LOOK dropdowns, each a line in a library of words.

**3.** Drag from the switch output onto the *width* widget of Empty Flux 2 Latent: the widget becomes an input. Do the same for height with another switch (1024 / 768) driven by the same toggle. Put the new toggle in the CONTROL PANEL group so it lives with the others.""")
    return g


# ============================================================================
# 05 · Image to image
# ============================================================================

def lesson05():
    g = lesson_graph()
    start(g, """# Lesson 5 · Image to image

**Goal:** start from an existing image instead of noise, and control how much of it changes. Here a café photo becomes **anime concept art**: same layout, new medium.

## How it works (left → right)
1. **Load Image** reads a picture (here a café photo from the library).
2. **Scale Image to Total Pixels**: models work best near the size they were trained on (1 megapixel).
3. **VAE Encode**: pixels → latent (the opposite of VAE Decode).
4. **KSampler** with **denoise below 1**: it adds only *part* of the noise and redraws from there, so the original's composition survives.

## DENOISE
| denoise | result (FLUX 3 Klein, 15 steps) |
|---|---|
| 0.3–0.5 | same picture, cleaner or a new finish |
| 0.6–0.7 | the new style creeps in from the edges |
| **0.75** (default) | new style, same layout |
| 0.85–0.95 | loosely inspired by the original |
| 1.0 | the original is ignored |

## Your own images
Click **choose file to upload** on Load Image, or right-click → **Open Image**. To reuse a result from another workflow, swap in **Load Image (from Outputs)**: it lists everything in `output/`.""", h=1300)
    load = g.node("LoadImage", (0, 0), (460, 460), [("image", CAFE), ("upload", "image")], what="your picture", style=USER)
    denoise = g.node("PrimitiveFloat", (0, 520), (460, 90), [("value", 0.75)], what="DENOISE: how much changes", style=USER)
    prompt = prompt_node(g, (0, 670), "A 1990s cel-animated anime film still of a cozy café behind a big window, hand-painted background art, "
                                      "soft watercolor clouds of steam, warm evening light, clean ink lines, flat cel shading.",
                         what="PROMPT: the new style", size=(460, 220))
    g.group("CONTROL PANEL", [load, denoise, prompt], G_PANEL)

    x = COL
    scale = g.node("ImageScaleToTotalPixels", (x, 0), (440, 160), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 16)],
                   what="to 1 megapixel")
    enc = g.node("VAEEncode", (x, 210), (440, 60), [], what="pixels → latent")
    g.group("① Prepare the picture", [scale, enc], G_FLOW)

    x = 2 * COL
    neg = negative(g, (x, 0))
    ks = ksampler(g, (x, 110), what="redraws it (denoise from DENOISE)")
    dec = decode(g, (x, 460))
    g.group("② Redraw it", [neg, ks, dec], G_FLOW)

    x = 3 * COL
    sv = save(g, (x, 0), "05_img2img", size=(620, 620))
    cmp_ = g.node("ImageCompare", (x, 680), (620, 600), [], what="before / after (drag)")
    g.group("③ Result", [sv, cmp_], G_RESULT)

    unet, clip, vae = models_row(g, g.bottom() + 260)

    g.link(load, 0, scale, "image")
    g.link(scale, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(clip, 0, prompt, "clip")
    g.link(prompt, 0, neg, "conditioning")
    wire(g, unet, prompt, neg, enc, ks, dec, vae)
    g.link(denoise, 0, ks, "denoise", "FLOAT")
    g.link(dec, 0, sv, "images")
    g.link(scale, 0, cmp_, "image_a")
    g.link(dec, 0, cmp_, "image_b")

    challenge(g, (3 * COL + 760, 0), """## Your turn

1. Run with DENOISE **0.4**, **0.75** and **0.9** (set the KSampler seed to fixed). Watch the layout dissolve.
2. Change the prompt to *a matte painting for a film, photoreal* or *a pencil storyboard frame*.
3. Load one of your own images from Lesson 1: swap Load Image for **Load Image (from Outputs)** (double-click → search).""",
                     """**1.** Denoise is "how far back into the noise do we go". The less noise added, the more of the original structure is left for the model to follow.

The library's **2-edit/edit** goes further: an edit model that *understands* an instruction (*make it night*, *remove the sign*) instead of redrawing everything. For anime from scratch, **1-create/anime** uses **Anima**, a model made for it (Lesson 12).""")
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
- **Grow Mask With Blur** (KJNodes): *expand* grows the mask (negative shrinks it) so the edit covers the edges; *blur_radius* softens its edge so the paste-back blends.
- Also worth knowing: **Threshold Mask** (hard black/white), **Combine Masks** (add, subtract, intersect), **Invert Mask**.

## Inpainting, left → right
1. **Clean up the mask** (grow + soften).
2. **VAE Encode** the whole image; **Set Latent Noise Mask** tells the sampler to redraw only inside the mask.
3. **KSampler**, denoise 1.0: the masked area is redrawn from scratch, guided by the prompt and everything around it.
4. **Image Composite Masked** pastes the new pixels onto the original through the soft mask, so everything outside stays pixel-identical.

## Paint your own mask
Right-click **Load Image** → **Open in MaskEditor**, paint, Save. Then flip **USE MY PAINTED MASK** on.""", h=1400)
    load = g.node("LoadImage", (0, 0), (460, 460), [("image", CAFE), ("upload", "image")], what="your picture (paint the mask here)", style=USER)
    painted = g.node("PrimitiveBoolean", (0, 520), (460, 70), [("value", False)], what="USE MY PAINTED MASK: off = the ready-made one",
                     style=USER)
    prompt = prompt_node(g, (0, 650), "An empty wooden counter behind a café window, nothing standing on it, the café interior softly out of focus behind.",
                         what="PROMPT: what goes in the masked area", size=(460, 200))
    file_mask = g.node("LoadImageMask", (0, 910), (460, 400), [("image", CAFE_MASK), ("channel", "red"), ("upload", "image")],
                       what="the ready-made mask (the chalkboard)")
    g.group("CONTROL PANEL", [load, painted, prompt, file_mask], G_PANEL)

    x = COL
    pick = g.node("ComfySwitchNode", (x, 0), (440, 100), [("switch", False)], what="painted mask or the ready-made one")
    grow = g.node("GrowMaskWithBlur", (x, 150), (440, 310),
                  [("expand", 12), ("incremental_expandrate", 0.0), ("tapered_corners", True), ("flip_input", False), ("blur_radius", 12.0),
                   ("lerp_alpha", 1.0), ("decay_factor", 1.0), ("fill_holes", False)], what="grows and softens the mask")
    pv_mask = g.node("MaskToImage", (x, 510), (440, 60), [], what="so we can look at it")
    pv = g.node("PreviewImage", (x, 620), (440, 420), [], what="the mask after grow + soften")
    g.group("① Clean up the mask", [pick, grow, pv_mask, pv], G_FLOW)

    x = 2 * COL
    enc = g.node("VAEEncode", (x, 0), (440, 60), [], what="pixels → latent")
    noise_mask = g.node("SetLatentNoiseMask", (x, 110), (440, 70), [], what="redraw only inside the mask")
    neg = negative(g, (x, 230))
    ks = ksampler(g, (x, 340), denoise=1.0, what="redraws the masked area")
    dec = decode(g, (x, 690))
    comp = g.node("ImageCompositeMasked", (x, 800), (440, 160), [("x", 0), ("y", 0), ("resize_source", False)],
                  what="pastes the new area back through the mask")
    g.group("② Redraw inside the mask", [enc, noise_mask, neg, ks, dec, comp], G_FLOW)

    x = 3 * COL
    sv = save(g, (x, 0), "06_inpaint", size=(620, 620))
    cmp_ = g.node("ImageCompare", (x, 680), (620, 600), [], what="before / after (drag)")
    g.group("③ Result", [sv, cmp_], G_RESULT)

    unet, clip, vae = models_row(g, g.bottom() + 260)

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
    wire(g, unet, prompt, neg, noise_mask, ks, dec, vae)
    g.link(load, 0, comp, "destination")
    g.link(dec, 0, comp, "source")
    g.link(grow, 0, comp, "mask")
    g.link(comp, 0, sv, "images")
    g.link(load, 0, cmp_, "image_a")
    g.link(comp, 0, cmp_, "image_b")

    challenge(g, (3 * COL + 760, 0), """## Your turn

1. Set the KSampler seed to **fixed** and Run with a few seeds: each fills the gap differently, nothing outside the mask moves.
2. Paint your own mask over the **coffee cup** (MaskEditor), flip USE MY PAINTED MASK on, prompt *a glass of orange juice*.
3. Set **expand** and **blur_radius** to **0**: see the hard seam. That's why the clean-up matters.
4. Now try to **add** something: *a plate of croissants on the counter*, or a sign that reads *"OPEN"*.""",
                     """**2.** The painted mask lives inside Load Image's second output (MASK).

**4.** Plain inpainting fills the hole with whatever fits the scene: great for removing, less reliable for adding a specific object or text. For edits that understand the whole scene (exact text, replace, add, remove, relight), the library's **2-edit/edit** uses a dedicated edit model; this lesson shows the classic technique underneath.""")
    return g


# ============================================================================
# 07 · Batches, grids and frames
# ============================================================================

def lesson07():
    g = lesson_graph()
    start(g, """# Lesson 7 · Batches, grids and frames

**Goal:** make several images at once, lay them out in a grid, and see that a video is just a batch of images. Here: four **takes** of one shot, as a director's contact sheet.

## Batch size
*Empty Flux 2 Latent* has **batch_size**: 4 makes four different images in one run (each gets its own noise).

## Picking from a batch
**Get Image from Batch** takes images out by position (index 0 is the first).

## Grids
**Stitch Images** puts two images side by side (right) or on top of each other (down). Two side-by-side pairs stitched *down* = a 2×2 contact sheet.

## Frames
**Create Video** turns a batch of images into a video at a frame rate; **Save Video** writes the file. Here the four images become a 2 fps slideshow. Video models (LTX, MiniMax H3) generate the whole batch *together*, so the frames agree: that's the jump from images to video.""", h=1200)
    pos = prompt_node(g, (0, 0), "Cinematic film still: a detective in a long coat lights a cigarette in a rain-soaked alley at night, "
                                 "a single bare bulb above a doorway, steam, anamorphic lens, moody noir lighting.", size=(460, 220))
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
    sv = save(g, (x + 1120, 0), "07_grid", size=(620, 660), what="the contact sheet")
    g.group("② A 2×2 contact sheet of the takes", picks + [top, bottom, grid, sv], G_RESULT)

    y = g.bottom(picks + [top, bottom, grid, sv]) + 260
    video = g.node("CreateVideo", (x, y), (440, 90), [("fps", 2.0)], what="the batch as frames, 2 fps")
    save_v = g.node("SaveVideo", (x + 560, y), (560, 560), [("filename_prefix", "tutorials/07_frames"), ("format", "auto"), ("format.codec", "auto")],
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

    challenge(g, (x + 1880, 0), """## Your turn

1. batch_size **8** and fps **4**: a two-second slideshow.
2. Make a 1×4 strip: stitch all four **right**.
3. Change image 4's *batch_index* to 0: the first image twice.""",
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
**Workflow → Browse Templates** (or the Templates icon on the left). Categories: Image, Image Tools, Video, Audio, 3D, LLM. Each card names the model.

## 2 · Get its models
A template whose models are missing shows a **missing models** dialog with download links and folders. In this setup: add them to a `deps.yaml` and `make install W=...`, or let the dialog download them.

## 3 · Look inside
Many templates are one big **subgraph** node. Double-click to enter, or right-click → **Unpack Subgraph** to flatten it.

## 4 · Find the controls
Which widgets would you actually change? Prompt, size, seed, steps, strength. Pull those out into Primitive nodes in a **CONTROL PANEL** (Lesson 4).

## 5 · Organise
Steps left → right, models at the bottom, notes, named links, titles as *Name - what it does* (Lesson 3).

## 6 · Test
Run with defaults, then each option. Keep the seed fixed when comparing.""", h=1300)
    g.note((0, 0), (700, 1150), """## Example: the FLUX 3 Klein template → *1-create/film-still · Film still (FLUX 3 Klein)*

**The template** (*FLUX.3 [klein] distilled: Text to Image*) is one subgraph node. Inside: Load Diffusion Model, Load CLIP (Qwen3-VL 4B), Load VAE, CLIP Text Encode, Empty Flux 2 Latent, KSampler (15 steps), VAE Decode, and a **prompt upsampler**: a second Load CLIP (Qwen 3.5 9B) + *Generate Text* with a long system prompt that rewrites short prompts into full captions, behind an *If/Else Switch*.

**What the library version added**

| Added | Why |
|---|---|
| CONTROL PANEL: PROMPT, PROMPT HELPER, SHOT, LENS, LOOK, IMAGE SIZE, SEED, UPSCALE | the things you change, in one place |
| PROMPT HELPER as Off / **Local** / **Claude** | the template's upsampler, plus Claude through the API nodes |
| SHOT, LENS, LOOK + a library of words | film grammar without rewriting the prompt |
| Resolution Selector (aspect + megapixels) | sizes the model likes, without maths (21:9 by default) |
| UPSCALE → SeedVR2 7B, lazy switch | bigger final images; off = never runs |
| FINISH PANEL → Depth Pro 2, Realistic Bokeh, ER VFX | anamorphic defocus, halation, flares, grain, cinema crop (Lesson 10) |
| ① ② ③ ④ left → right, models at the bottom, Set/Get links | readable at a glance |

**Same model, same sampler settings**: nothing about how the image is made changed, only how you control and read it.""",
           title="Worked example")
    g.note((COL + 100, 0), (600, 1150), """## Your turn

1. Open **Browse Templates → Image Tools → Depth Estimation: Depth Anything 3**.
2. Unpack its subgraph. Find: the model loader, the depth node, the output.
3. Which widget would you make a green control? (Hint: the input image.)
4. Save it as your own (**Workflow → Save As** → `my/depth`), lay it out left → right, add a group and a note.

When you're done, compare with this library's **3-passes/passes**, which started from that same template.

## Where to go next
- **Lesson 9**: let a language model write your prompts. **10–12**: the film look, VFX elements, the right model.
- **1-create**: film stills, architecture and environments, products (FLUX 3 Klein), anime (Anima), design and exact text (Ming).
- **2-edit**: change, add or replace things in an image.
- **3-passes**: depth, normals, lines, pose and masks for VFX.""", title="Your turn")
    return g


# ============================================================================
# 09 · Better prompts with a helper
# ============================================================================

def lesson09():
    g = lesson_graph()
    start(g, f"""# Lesson 9 · Better prompts with a helper

**Goal:** don't know how to write a good prompt? Let a **language model** write it. One short **IDEA** goes three ways, and you compare the prompts and the images side by side:

1. **As typed**: your words, straight to the model.
2. **Local**: FLUX 3's own **prompt upsampler** (a Qwen 3.5 9B language model tuned by Black Forest Labs) on this GPU. Free and private.
3. **Claude**: Anthropic's **Claude** ({CLAUDE_MODEL}) through ComfyUI's **API nodes**. Off (muted) at first: it needs a comfy.org sign-in with credits.

## Generate Text
The core node that runs a local language model: a *Load CLIP* with a chat model + a **system prompt** (the instructions: *expand the request into one detailed caption…*) + your text. The instructions are the official ones from the FLUX 3 Klein template (**HELPER INSTRUCTIONS**, bottom row): edit them to change how the helper writes.

## Turning Claude on
1. Sign in: **Settings → User** (top right avatar) → sign in to comfy.org, add credits.
2. Select every node of row 3 (the greyed-out ones: *Anthropic Claude*, *3 · what Claude wrote*, and the Claude row in ②; Ctrl+drag a box around them) and press **Ctrl+M** to un-mute them.
3. Run. Your IDEA is sent to Anthropic's API.

## Where it's used
Every FLUX 3 workflow in **1-create** has a **PROMPT HELPER** dropdown (Off / Local / Claude) in its control panel: the same three paths, behind lazy switches so only the one you pick runs.""", h=1500)
    idea = g.node("PrimitiveStringMultiline", (0, 0), (460, 200), [("value", "a lighthouse keeper watches a storm roll in, cinematic")],
                  what="IDEA: a few words is enough", style=USER)
    seed = g.node("PrimitiveInt", (0, 260), (460, 100), [("value", 7), ("control_after_generate", "fixed")], what="SEED: the same for all three",
                  style=USER)
    lat = latent(g, (0, 420), 1216, 832, what="CANVAS: the same for all three", style=USER, size=(460, 130))
    g.group("CONTROL PANEL", [idea, seed, lat], G_PANEL)

    # Bottom row first: the Local helper's model and its instructions
    rows_y = [0, 700, 1400]
    hy = 2200
    helper_clip = g.node("CLIPLoader", (0, hy + 420), (440, 110), [("clip_name", UPSAMPLER), ("type", "flux3"), ("device", "default")],
                         what="loads the prompt helper (Qwen 3.5 9B)", models=hf(FLUX3_REPO, f"text_encoders/{UPSAMPLER}", "text_encoders"))
    unet, clip, vae = models_row(g, hy, extra=[helper_clip])
    instructions = g.node("PrimitiveStringMultiline", (COL, hy), (760, 560), [("value", UPSAMPLER_SYSTEM)],
                          what="HELPER INSTRUCTIONS: what both helpers are told")
    g.group("The helper's instructions (edit to change how it writes)", [instructions], G_HOOD)

    x = COL
    as_typed = g.node("PreviewAny", (x, rows_y[0]), (460, 300), [], what="1 · as typed")
    local = g.node("TextGenerate", (x, rows_y[1]), (460, 460),
                   [("prompt", ""), ("max_length", 3584), ("sampling_mode", "on"), ("sampling_mode.temperature", 1.0), ("sampling_mode.top_k", 1),
                    ("sampling_mode.top_p", 0.95), ("sampling_mode.min_p", 0.0), ("sampling_mode.repetition_penalty", 1.05), ("sampling_mode.seed", 0),
                    ("sampling_mode.presence_penalty", 1.5), ("thinking", False), ("use_default_template", True), ("mtp", "off")],
                   what="2 · Local: the helper writes the prompt")
    claude = g.node("ClaudeNode", (x, rows_y[2]), (460, 360),
                    [("prompt", ""), ("model", CLAUDE_MODEL), ("model.max_tokens", 8192), ("model.reasoning_effort", "off"), ("seed", 0),
                     ("control_after_generate", "fixed"), ("system_prompt", "")],
                    what="3 · Claude writes the prompt (muted: Ctrl+M)", mode=2,
                    sockets=[{"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"}])
    x2 = x + 560
    shown = [g.node("PreviewAny", (x2, rows_y[1]), (460, 460), [], what="2 · what the Local helper wrote"),
             g.node("PreviewAny", (x2, rows_y[2]), (460, 460), [], what="3 · what Claude wrote", mode=2)]
    g.group("① Three prompts from one idea", [as_typed, local, claude] + shown, G_FLOW)

    x3 = x2 + COL
    images = []
    for row, (src, label) in enumerate(((idea, "as typed"), (local, "Local"), (claude, "Claude"))):
        mode = 2 if row == 2 else 0
        y = rows_y[row]
        enc = g.node("CLIPTextEncode", (x3, y), (440, 120), [("text", "")], what=f"reads the {label} prompt", mode=mode)
        neg = g.node("ConditioningZeroOut", (x3, y + 170), (440, 60), [], what="empty negative", mode=mode)
        ks = g.node("KSampler", (x3 + 520, y), (440, 300),
                    [("seed", 42), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0), ("sampler_name", FLUX3_SAMPLER),
                     ("scheduler", "simple"), ("denoise", 1.0)], what=f"draws the {label} image", mode=mode)
        dec = g.node("VAEDecode", (x3 + 520, y + 350), (440, 60), [], what="latent → pixels", mode=mode)
        pv = g.node("SaveImage", (x3 + 1040, y), (600, 620), [("filename_prefix", f"tutorials/09_{label.replace(' ', '_').lower()}")],
                    what=f"{row + 1} · the {label} image", mode=mode)
        images.append((src, enc, neg, ks, dec, pv))
    g.group("② Three images, same seed and canvas", [n for row in images for n in row[1:]], G_RESULT)

    g.link(idea, 0, as_typed, "source")
    g.link(helper_clip, 0, local, "clip")
    g.link(idea, 0, local, "prompt", "STRING")
    g.link(instructions, 0, local, "system_prompt")
    g.link(local, 0, shown[0], "source")
    g.link(idea, 0, claude, "prompt", "STRING")
    g.link(instructions, 0, claude, "system_prompt", "STRING")
    g.link(claude, 0, shown[1], "source")
    for src, enc, neg, ks, dec, pv in images:
        g.link(clip, 0, enc, "clip")
        g.link(src, 0, enc, "text", "STRING")
        g.link(enc, 0, neg, "conditioning")
        wire(g, unet, enc, neg, lat, ks, dec, vae)
        g.link(seed, 0, ks, "seed", "INT")
        g.link(dec, 0, pv, "images")

    challenge(g, (x3 + 1760, 0), """## Your turn

1. Run, then read **2 · what the Local helper wrote**: light, camera, materials, positions you never typed.
2. Try a vague idea (*sadness*, *the future of cities*) and a specific one. Where does the helper help most?
3. Add one line to **HELPER INSTRUCTIONS**: *Always describe it as a black-and-white film photograph.* Run again.
4. Signed in to comfy.org? Un-mute row 3 (Ctrl+M) and compare Claude with the local helper.""",
                     """**1.** The helper's text only re-runs when the IDEA or the instructions change (its seed is fixed), so changing SEED re-draws the images without re-writing the prompts.

**3.** The system prompt is the helper's job description: change it and every prompt it writes changes. That's how you make a house style.

**4.** Claude follows long instructions very well and is great at text in images and unusual ideas; the local helper is free, private and tuned for FLUX 3.""", w=600)
    return g


# ============================================================================
# 10 · Lens and film finish
# ============================================================================

ANAMORPHIC = dict(FINISHES)["Anamorphic 35mm"]


def lesson10():
    g = lesson_graph()
    start(g, """# Lesson 10 · Lens and film finish

**Goal:** see why a generated image looks *digital* and a film frame doesn't, and add what a real camera adds, one step at a time, previewing each:

1. **Depth**: how far away everything is (*Depth Pro 2*, Apple).
2. **Defocus**: blur by distance, like a real lens at an **F STOP**, with **oval anamorphic bokeh** (*Realistic Bokeh*).
3. **Lens**: barrel distortion, colour fringes, vignette, **halation** (the red glow film gets around bright lights) (*ER Lens Effects*).
4. **Glow**: light blooming out of the highlights, stretched sideways like anamorphic glass (*ER Glow*).
5. **Grain** and the **2.39 : 1 crop** (*ER Regrain*, *Image Crop*).

## Settings as text
The ER nodes take their settings as **JSON** text: `{"vignette": 0.35, "halation": 0.2}`. Change a number, Run: only that node and the ones after it re-run.

## In the library
**1-create** workflows have this as a **FINISH PANEL** with presets (Anamorphic 35mm, Spherical, Vintage, 16mm, Product, Anime glow); **7-finish/lens-film-finish** puts it on **your own image or clip**.

**First time?** `make install W=0-tutorials` adds the two node packs (Realistic Bokeh, ER VFX Nodepack, both MIT). Depth Pro 2 downloads its weights on the first run.""", h=1500)
    prompt = prompt_node(g, (0, 0), "Cinematic film still: a lone saxophone player on a wet street corner at night, neon shop signs and car "
                                    "headlights glowing in the background far behind him, puddles, steam.", what="PROMPT: the shot", size=(460, 220))
    seed = g.node("PrimitiveInt", (0, 280), (460, 100), [("value", 3), ("control_after_generate", "fixed")], what="SEED", style=USER)
    fstop = g.node("PrimitiveFloat", (0, 440), (460, 90), [("value", 2.0)], what="F STOP: lower = blurrier background", style=USER)
    g.group("CONTROL PANEL", [prompt, seed, fstop], G_PANEL)

    hy = 2100
    unet, clip, vae = flux3(g, 0, hy)
    dl = [g.node("DepthPro2Loader", (560, hy), (440, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                 what="loads Depth Pro 2 (Apple): how far away everything is"),
          g.node("LoadBackgroundRemovalModel", (560, hy + 180), (440, 60), [("bg_removal_name", "birefnet.safetensors")],
                 what="loads BiRefNet: finds the main subject",
                 models=hf("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "background_removal"))]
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
                   defaults("RealisticBokehDOF", bokeh_shape="anamorphic", focus_mode="mask", focus_range=0.15, f_stop=2.0, focal_length_mm=40.0,
                            max_blur_px=48, anamorphic_ratio=1.6, catseye=True, highlight_bloom=True),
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
    grain = g.node("ERRegrain", (x, 0), (440, 300), [("params", json.dumps(ANAMORPHIC["grain"]))], what="film grain (500T, fast film)")
    crop = g.node("ImageResizeKJv2", (x, 350), (440, 330),
                  defaults("ImageResizeKJv2", width=1536, height=642, upscale_method="lanczos", keep_proportion="crop", crop_position="center"),
                  what="trims to 2.39 : 1 (scope)")
    g.group("⑤ Grain and crop", [grain, crop], G_FLOW)

    x = 6 * COL
    sv = save(g, (x, 0), "10_finish", size=(760, 420))
    before = g.node("ImageResizeKJv2", (x, 480), (440, 330),
                  defaults("ImageResizeKJv2", width=1536, height=642, upscale_method="lanczos", keep_proportion="crop", crop_position="center"),
                  what="the raw shot, same crop")
    cmp_ = g.node("ImageCompare", (x, 860), (760, 420), [], what="before / after (drag)")
    g.group("⑥ Result", [sv, before, cmp_], G_RESULT)

    g.link(clip, 0, prompt, "clip")
    g.link(prompt, 0, neg, "conditioning")
    wire(g, unet, prompt, neg, lat, ks, dec, vae)
    g.link(seed, 0, ks, "seed", "INT")
    g.link(dec, 0, raw, "images")
    g.link(dl[0], 0, depth, "model")
    g.link(dec, 0, depth, "image")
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

    challenge(g, (6 * COL + 860, 0), """## Your turn

1. **F STOP** 1.4, then 8: a fast lens blurs more, a slow lens keeps more in focus.
2. On *Realistic Bokeh*, set **bokeh_shape** to **disk**: round bokeh, a spherical lens. Compare the lights in the background.
3. In *ER Lens Effects*, change `"halation": 0.2` to `0.6`. Watch the red glow around the neon.
4. In *ER Regrain*, try `"film_preset": "16mm"`: bigger, rougher grain.""",
                     """**1.** The blur grows with the distance from the focus and shrinks with the F STOP number, as in a real lens (the node does the optics maths with the focal length and sensor size).

**2.** Anamorphic lenses squeeze the picture sideways onto the film, so out-of-focus lights come out as **tall ovals**. That oval bokeh, the horizontal streaks and the 2.39 frame are what people read as *cinema*.

**3.** Halation is light bouncing back through colour film's layers: a red-orange rim around bright lights. Digital sensors don't do it, which is one reason digital looks clean.""")
    return g


# ============================================================================
# 11 · VFX elements: fire on black, screened onto a plate
# ============================================================================

def lesson11():
    g = lesson_graph()
    start(g, """# Lesson 11 · VFX elements

**Goal:** add fire to a shot the way compositors do: an **element shot on black**, then a **blend**. One image is the **plate** (the shot), one is the **element** (fire on pure black), both from FLUX 3.

## Screen
**Screen** (*Image Blend*, screen mode) adds an element's light to the plate: black does nothing, bright brightens. Perfect for **fire, sparks, explosions, lens flares, light**. No mask needed: that's why elements are shot on black.

## Over (with a key)
Smoke and dust **block** what's behind them, so they need an alpha (a mask): here the element's **brightness** becomes the mask (*Convert Image to Mask*, red channel: bright fire = solid, black = transparent), and *Image Composite Masked* lays it **over** the plate.

Compare the two results: Screen glows, Over covers.

## In the library
- **6-mattes/elements**: elements as transparent PNGs (Qwen Image 2.1), moving elements on black with sound (FLUX 3 + LTX-2.5), and **Comp an element onto your shot** (placed, scaled, glowing, for clips).
- **2-edit/add-fx**: the fire drawn *into* the picture by an edit model, lit by the scene.""", h=1500)
    plate_p = prompt_node(g, (0, 0), "Cinematic film still: an abandoned rusty pickup truck on the gravel shoulder of an empty desert road at dusk, "
                                     "wide shot, mountains in the distance, warm low sun.", what="PLATE: the shot", size=(460, 200))
    elem_p = prompt_node(g, (0, 260), "VFX stock element: a large roaring fire, tall licking tongues of orange and yellow flame rising from the bottom "
                                      "of the frame, isolated on a pure black background, nothing else in the frame.",
                         what="ELEMENT: fire on pure black", size=(460, 200))
    seed = g.node("PrimitiveInt", (0, 520), (460, 100), [("value", 9), ("control_after_generate", "fixed")], what="SEED", style=USER)
    strength = g.node("PrimitiveFloat", (0, 680), (460, 90), [("value", 1.0)], what="STRENGTH: how strong the fire is", style=USER)
    g.group("CONTROL PANEL", [plate_p, elem_p, seed, strength], G_PANEL)

    hy = 1700
    unet, clip, vae = models_row(g, hy)

    rows = []
    for i, (p, label) in enumerate(((plate_p, "the plate"), (elem_p, "the element"))):
        x, y = COL, i * 780
        neg = negative(g, (x, y))
        lat = latent(g, (x, y + 110), 1344, 768, what="16:9, the same for both")
        ks = ksampler(g, (x + 520, y), seed=9, control="fixed", what=f"draws {label}")
        dec = decode(g, (x + 520, y + 350))
        pv = g.node("PreviewImage", (x + 520, y + 460), (440, 260), [], what=label)
        g.link(clip, 0, p, "clip")
        g.link(p, 0, neg, "conditioning")
        wire(g, unet, p, neg, lat, ks, dec, vae)
        g.link(seed, 0, ks, "seed", "INT")
        g.link(dec, 0, pv, "images")
        rows.append((neg, lat, ks, dec, pv))
    g.group("① The plate and the element (FLUX 3)", [n for r in rows for n in r], G_FLOW)
    plate, elem = rows[0][3], rows[1][3]

    x = 3 * COL + 100
    screen = g.node("ImageBlend", (x, 0), (440, 160), [("blend_factor", 1.0), ("blend_mode", "screen")], what="Screen: the fire's light added")
    spv = g.node("PreviewImage", (x, 210), (440, 300), [], what="Screen")
    g.group("② Screen (fire, sparks, light)", [screen, spv], G_FLOW)

    x2 = x + COL
    key = g.node("ImageToMask", (x2, 0), (440, 90), [("channel", "red")], what="brightness → mask (the key)")
    kpv_i = g.node("MaskToImage", (x2, 140), (440, 60), [], what="so we can see it")
    kpv = g.node("PreviewImage", (x2, 250), (440, 260), [], what="the key: white = solid")
    over = g.node("ImageCompositeMasked", (x2, 560), (440, 170), [("x", 0), ("y", 0), ("resize_source", False)], what="Over: the element covers the plate")
    opv = g.node("PreviewImage", (x2, 780), (440, 260), [], what="Over")
    g.group("③ Over with a key (smoke, dust)", [key, kpv_i, kpv, over, opv], G_FLOW)

    x3 = x2 + COL
    sv = save(g, (x3, 0), "11_fire", size=(760, 460), what="the Screen comp")
    cmp_ = g.node("ImageCompare", (x3, 520), (760, 460), [], what="plate / comp (drag)")
    g.group("④ Result", [sv, cmp_], G_RESULT)

    g.link(plate, 0, screen, "image1")
    g.link(elem, 0, screen, "image2")
    g.link(strength, 0, screen, "blend_factor", "FLOAT")
    g.link(screen, 0, spv, "images")
    g.link(elem, 0, key, "image")
    g.link(key, 0, kpv_i, "mask")
    g.link(kpv_i, 0, kpv, "images")
    g.link(plate, 0, over, "destination")
    g.link(elem, 0, over, "source")
    g.link(key, 0, over, "mask")
    g.link(over, 0, opv, "images")
    g.link(screen, 0, sv, "images")
    g.link(plate, 0, cmp_, "image_a")
    g.link(screen, 0, cmp_, "image_b")

    challenge(g, (x3 + 860, 0), """## Your turn

1. ELEMENT: *a thick plume of grey smoke rising, on pure black*. Compare ② and ③: smoke screened looks like a ghost; **Over** looks solid.
2. STRENGTH 0.5: a smaller fire. (Image Blend's *blend_factor* is the mix.)
3. On ③'s key, try the **green** channel: fire is mostly red, so the green key makes thinner flames.
4. Why does the fire sit wherever FLUX 3 drew it? Open **6-mattes/elements → Comp an element onto your shot** to see placing and scaling.""",
                     """**1.** Screen can only brighten, so dark smoke all but disappears. Over uses the key to *replace* the plate, which is what a solid thing does.

**3.** A key is any greyscale image used as a mask. Compositors build keys from channels, brightness, colour or depth; the library's comp uses all three channels together: 1 − (1 − R)(1 − G)(1 − B).""")
    return g


# ============================================================================
# 12 · The right model for the job
# ============================================================================

def lesson12():
    g = lesson_graph()
    start(g, """# Lesson 12 · The right model for the job

**Goal:** see that models have strengths. One **IDEA** goes to two models side by side:

- **FLUX 3 Klein** (Black Forest Labs): **photographic** images, film stills, architecture, products. Prompts in full sentences.
- **Anima** (CircleStone Labs): **anime and illustration**, trained on art. Prompts in **tags** and short phrases (*masterpiece, anime screencap, 1girl, red umbrella*), here with its official **turbo LoRA** (8 steps).

Each has its own text encoder, its own VAE and its own way of prompting, so each row has its own loaders, prompt template and sampler settings.

## The rest of the library's models
| Job | Model | Where |
|---|---|---|
| Photo, film still, architecture, product | FLUX 3 Klein | 1-create |
| Anime, illustration | Anima v1 | 1-create/anime |
| Design, posters, exact text, logos | Ming-Image 0.2 | 1-create/ming |
| Edits, transparent PNGs | Qwen Image 2.1 | 2-edit, 6-mattes/elements |
| Video with sound | LTX-2.5 | 4-video |""", h=1500)
    idea = g.node("PrimitiveStringMultiline", (0, 0), (460, 200),
                  [("value", "a girl with a red umbrella waits alone on a rainy train platform at night, a train arriving")],
                  what="IDEA: one idea for both", style=USER)
    seed = g.node("PrimitiveInt", (0, 260), (460, 100), [("value", 4), ("control_after_generate", "fixed")], what="SEED", style=USER)
    g.group("CONTROL PANEL", [idea, seed], G_PANEL)

    hy = 1800
    unet, clip, vae = flux3(g, 0, hy)
    am = anima_loaders(g, 1100, hy)
    g.group("Models · FLUX 3 Klein (left), Anima + turbo LoRA (right)", [unet, clip, vae, *am], G_HOOD)
    a_fast, a_clip, a_vae = am[1], am[2], am[3]

    x = COL
    tpl = [("Cinematic film still, photograph: {a}. Shot on 35mm film, natural light, shallow depth of field.", "FLUX 3: full sentences"),
           ("masterpiece, best quality, anime screencap, {a}, detailed background, dramatic lighting", "Anima: tags and short phrases")]
    members, members2, outs = [], [], []
    for i, (t, what) in enumerate(tpl):
        y = i * 800
        fmt = g.node("StringFormat", (x, y), (440, 150), [("f_string", t)], what=what,
                     sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
        shown = g.node("PreviewAny", (x, y + 200), (440, 200), [], what="the prompt it gets")
        g.link(idea, 0, fmt, "values.a")
        g.link(fmt, 0, shown, "source")
        members += [fmt, shown]
        x2 = 2 * COL
        enc = g.node("CLIPTextEncode", (x2, y), (440, 120), [("text", "")], what="reads it")
        if i == 0:
            neg = negative(g, (x2, y + 170))
            lat = latent(g, (x2, y + 280), 1344, 768, what="16:9")
            ks = ksampler(g, (x2 + 520, y), seed=4, control="fixed", what=f"FLUX 3: {FLUX3_STEPS} steps")
            model, v = unet, vae
            g.link(clip, 0, enc, "clip")
            g.link(enc, 0, neg, "conditioning")
        else:
            neg = g.node("CLIPTextEncode", (x2, y + 170), (440, 120), [("text", "worst quality, low quality, blurry, watermark, text")],
                         what="what to avoid (ignored at CFG 1)")
            lat = g.node("EmptyLatentImage", (x2, y + 340), (440, 130), [("width", 1344), ("height", 768), ("batch_size", 1)], what="16:9")
            ks = g.node("KSampler", (x2 + 520, y), (440, 300), [("seed", 4), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0),
                                                              ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)],
                        what="Anima turbo: 8 steps, CFG 1")
            model, v = a_fast, a_vae
            g.link(a_clip, 0, enc, "clip")
            g.link(a_clip, 0, neg, "clip")
        dec = decode(g, (x2 + 520, y + 350))
        g.link(fmt, 0, enc, "text", "STRING")
        wire(g, model, enc, neg, lat, ks, dec, v)
        g.link(seed, 0, ks, "seed", "INT")
        members2 += [enc, neg, lat, ks, dec]
        outs.append(dec)
    g.group("① One idea, two ways of prompting", members, G_FLOW)
    g.group("② Two models draw it", members2, G_FLOW)

    x3 = 3 * COL + 560
    saves = [save(g, (x3, i * 800), f"12_{name}", size=(760, 500), what=f"{name.upper()}") for i, name in enumerate(("flux3", "anima"))]
    for dec, sv in zip(outs, saves):
        g.link(dec, 0, sv, "images")
    g.group("③ Side by side", saves, G_RESULT)

    challenge(g, (x3 + 860, 0), """## Your turn

1. Try an architecture idea (*a brutalist library in a forest*) and a character idea (*a samurai cat in a rainy alley*). Which model wins each?
2. Give the Anima row a **sentence** instead of tags, and the FLUX 3 row tags only. What changes?
3. Swap the Anima KSampler's model to **Load Diffusion Model - loads Anima Base v1** (the base, without the LoRA), steps **30**, cfg **4**: the *Best* mode of **1-create/anime**.""",
                     """**1.** Photographic models know light, materials and lenses; anime models know line, colour flats and character design. The library gives each job its own workflow, so you don't have to fight a model.

**3.** CFG 4 also turns on the negative prompt: at CFG 1 the sampler ignores it.""")
    return g


LESSONS = [("01 Your first image", lesson01), ("02 How diffusion works", lesson02), ("03 Keep it tidy", lesson03),
           ("04 Controls - dropdowns, toggles, switches", lesson04), ("05 Image to image", lesson05),
           ("06 Masks - change one part only", lesson06), ("07 Batches, grids and frames", lesson07),
           ("08 Reading an official template", lesson08), ("09 Better prompts with a helper", lesson09),
           ("10 Lens and film finish", lesson10), ("11 VFX elements - fire on black", lesson11), ("12 The right model for the job", lesson12)]


def build():
    return [(DIR / f"{name}.json", fn()) for name, fn in LESSONS]
