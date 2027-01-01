"""1-create/product: a product picture → another colour, light or scene → a short film with sound.

One image model does everything: Qwen Image 2.1 with its Turbo LoRA (8 steps) edits and cuts out. The film is ComfyUI's
template "MiniMax H3: Image to Video". Tested 2026-12-31 on the template's transparent mouse: Qwen Turbo recoloured the shell and
kept every part inside it (18 s); FLUX 3 Klein kept some of the old colours, Ideogram left the shell half blue. With a film prompt
that doesn't name the colours H3 changed them (purple → orange → clear), so the helper looks at the new picture and names them.
It replaces "Product (FLUX 3 Klein)", whose SETUP and LIGHT words live on in SCENE and LIGHT."""
from blocks import (G_FLOW, MATH1, combo, defaults, flow_note, helper_loader, helper_row, helper_text, house_workflow, library_text, lookup, models_hood,
                    prompt_step, qwen21_loaders, str_sockets)
from lesson_style import house
from specs.video import h3_loaders, h3_step
from wf import G_RESULT, WORKFLOWS

FILE = WORKFLOWS / "1-create/product/Product film (Qwen Image 2.1 and MiniMax H3).json"

SHELL = ("Change the colour of the product's shell to {}: the whole shell has the new colour, the front face as much as the edges and the back. If it is see-through, everything behind it is seen through the coloured plastic and takes on its tint, still sharp and clearly visible."
         " Keep its exact shape, parts, labels, position and framing.")
COLOUR = [("Keep it", ""),
          ("See-through purple", SHELL.format("translucent grape purple, the see-through purple plastic of late 1990s handheld game consoles")),
          ("See-through ice", SHELL.format("clear, colourless transparent plastic, like ice")),
          ("See-through smoke", SHELL.format("translucent smoky black plastic")),
          ("See-through green", SHELL.format("translucent jungle green plastic")),
          ("See-through orange", SHELL.format("translucent fire orange plastic")),
          ("Matte black", SHELL.format("opaque matte black with a fine soft-touch texture")),
          ("Pearl white", SHELL.format("opaque glossy pearl white")),
          ("Brushed gold", SHELL.format("brushed gold metal"))]
RELIGHT = "Relight it: {} The old light and its colours are gone."
LIGHT = [("Keep it", ""),
         ("Magenta and cyan rims", RELIGHT.format("a large softbox from above left gives long clean highlights, a thin magenta rim light on the right edge and a cyan rim light on the left edge.")),
         ("Blue and orange", RELIGHT.format("vibrant blue light from the left and warm neon orange light from the right, deep soft shadows.")),
         ("Softbox studio", RELIGHT.format("large neutral white softboxes, soft wraparound light, smooth gradients on glossy surfaces, clean highlights.")),
         ("Dark rim light", RELIGHT.format("thin white rim lights trace the product's edges, the rest falls into near black.")),
         ("Hard light", RELIGHT.format("one hard white light from the upper right, crisp graphic shadows, bold contrast.")),
         ("Golden sunlight", RELIGHT.format("warm low sunlight from the side, long shadows, dappled by leaves."))]
PLACE = "Put the product in a new place, with believable contact, shadows and reflections: {} Keep the product itself exactly as it is."
SCENE = [("Keep it", ""),
         ("Black studio", PLACE.format("a pitch-black studio on a dark, glossy, reflective surface.")),
         ("White packshot", PLACE.format("a seamless pure white background, a soft contact shadow under it.")),
         ("Stone plinth", PLACE.format("on a rough grey stone plinth, a plain dark backdrop behind it.")),
         ("Wet black rock", PLACE.format("on wet black volcanic rock, thin mist, small water droplets on the stone.")),
         ("Splash", PLACE.format("water bursts up around it, splashes and droplets frozen in mid-air, dark backdrop.")),
         ("Neon desk at night", PLACE.format("on a dark wooden desk at night, a rain-covered window with blurred neon city lights behind it."))]
FILM = [("Three shots", "THE PLAN: three shots. 1: a slow, deliberate push-in while the lights slowly pulse brighter. 2: an extreme macro of its finest part, the camera glides along it "
                        "while a sharp beam of light sweeps across. 3: a low-angle beauty shot, the product floats a few centimetres above the reflective surface and turns slowly, then the light "
                        "fades until only its edges glow."),
        ("One slow turn", "THE PLAN: one continuous shot, the camera locked off. The product rises a few centimetres and turns slowly, a smooth quarter turn, while a light glides over its surfaces."),
        ("One slow push-in", "THE PLAN: one continuous shot. The camera pushes in slowly from the whole product to its most interesting part; the product stands still, light sweeps across it."),
        ("Lights on", "THE PLAN: one continuous shot, the camera almost still. The lights are low, flicker once, then come up one after another until the picture is as bright as image 1; fine dust drifts through them."),
        ("My words only", "")]
PICKERS = [("COLOUR", COLOUR, 1), ("LIGHT", LIGHT, 1), ("SCENE", SCENE, 0), ("FILM", FILM, 0)]


def switch(g, pos, what, on_true, on_false, when, slot=2):
    s = g.node("ComfySwitchNode", pos, (360, 100), [("switch", False)], what=what)
    if on_true:
        g.link(on_true, 0, s, "on_true")
    if on_false:
        g.link(on_false, 0, s, "on_false")
    g.link(when, slot, s, "switch", "BOOLEAN")
    return s


def qwen(g, x, y, gets, prompt, what, image=None, seed=None, alpha=False):
    """One pass of Qwen Image 2.1 Turbo: (nodes, the node with the picture)."""
    enc = g.node("TextEncodeQwenImage21", (x, y), (400, 220), [("prompt", prompt if isinstance(prompt, str) else ""), ("negative_prompt", ""), ("resolution", 0)], what=what[0],
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"}]
                 + ([{"name": "images.image_2", "type": "IMAGE", "shape": 7, "label": "image_2"}] if image else []) + [{"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (x + 440, y), (380, 300), [("seed", 1), ("control_after_generate", "fixed"), ("steps", 8), ("cfg", 1.0), ("sampler_name", "euler"),
                                                      ("scheduler", "simple"), ("denoise", 1.0)], what=what[1])
    dec = g.node("VAEDecode", (x + 440, y + 340), (380, 60), [], what="latent → pixels")
    g.link(gets["QWEN_CLIP"], 0, enc, "clip")
    g.link(gets["QWEN_VAE"], 0, enc, "vae")
    if not isinstance(prompt, str):
        g.link(prompt, 0, enc, "prompt", "STRING")
    if image:
        g.link(image, 0, enc, "images.image_1")
    g.link(gets["QWEN_MODEL"], 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    if seed:
        g.link(seed, 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    if alpha:
        return [enc, ks, dec], dec
    rgb = g.node("SplitImageWithAlpha", (x + 440, y + 440), (380, 60), [], what="drops the transparency Qwen adds")
    g.link(dec, 0, rgb, "image")
    return [enc, ks, dec, rgb], rgb


def change_step(g, x, y, num):
    y0 = y + 270
    keys = ("COLOUR", "LIGHT", "SCENE")
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate((*keys, "CHANGE", "PROMPT_LIBRARY", "PRODUCT", "SEED", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    found, words = [], []
    for i, k in enumerate(keys):
        nodes, rx = lookup(g, x + 270, y0 + i * 270, k, gets[k], gets["PROMPT_LIBRARY"], f"the words of {k}")
        found += nodes
        words.append(rx)
    join = g.node("StringFormat", (x + 1020, y0), (360, 190), [("f_string", "{a} {b} {c} {d}")], what="one instruction", sockets=str_sockets(4))
    for c, n in zip("abcd", (*words, gets["CHANGE"])):
        g.link(n, 0, join, f"values.{c}")
    trim = g.node("StringTrim", (x + 1020, y0 + 230), (360, 100), [("string", ""), ("mode", "Both")], what="without empty ends")
    g.link(join, 0, trim, "string", "STRING")
    shown = g.node("PreviewAny", (x + 1020, y0 + 370), (360, 300), [], what="what Qwen is told")
    g.link(trim, 0, shown, "source")
    size = g.node("StringLength", (x + 1420, y0 + 560), (400, 60), [("string", "")], what="how many letters?")
    g.link(trim, 0, size, "string", "STRING")
    any_ = g.node("ComfyMathExpression", (x + 1860, y0 + 560), (380, 110), [("expression", "a > 0")], what="is there anything to change?", sockets=MATH1)
    g.link(size, 0, any_, "values.a", "INT")
    fit = g.node("ImageScaleToTotalPixels", (x + 1420, y0 + 710), (400, 160), [("upscale_method", "lanczos"), ("megapixels", 1.0), ("resolution_steps", 32)], what="your picture, 1 megapixel")
    g.link(gets["PRODUCT"], 0, fit, "image")
    edited, out = qwen(g, x + 1420, y0, gets, trim, ("your picture + the instruction", "draws it with the change (8 steps)"), image=fit, seed=gets["SEED"])
    pick = switch(g, (x + 2280, y0), "changed : as it was", out, fit, any_)
    note = flow_note(g, x, y, 2640, "**COLOUR**, **LIGHT** and **SCENE** each add their words (from **PROMPT LIBRARY**), then your own **CHANGE**. **Qwen Image 2.1** sees the picture and the instruction together and "
                     "redraws it. Everything on *Keep it* and CHANGE empty: the picture goes on as it is, and Qwen doesn't run.")
    members = [note, *gets.values(), *found, join, trim, shown, size, any_, fit, *edited, pick, g.set_("SHOT", pick, 0, (x + 2280, y0 + 140)), g.set_("BEFORE", fit, 0, (x + 1860, y0 + 760))]
    g.group(f"{num} Change it", members, G_FLOW)
    return members


def cutout_step(g, x, y, num):
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("SHOT", "CUTOUT", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE"))}
    cut, out = qwen(g, x + 270, y0, gets, "Remove the background, and output a PNG image", ("asks for the product alone", "redraws it without the background (8 steps)"), image=gets["SHOT"], alpha=True)
    pick = switch(g, (x + 1130, y0), "CUTOUT on = transparent, off = the shot", out, gets["SHOT"], gets["CUTOUT"], slot=0)
    note = flow_note(g, x, y, 1490, "Runs only with **CUTOUT** on. **Qwen Image 2.1** can draw real transparency: it redraws the product alone, ready for a layout. The film still starts from the full picture.")
    members = [note, *gets.values(), *cut, pick, g.set_("RESULT", pick, 0, (x + 1130, y0 + 140))]
    g.group(f"{num} Cutout", members, G_FLOW)
    return members


def film_prompt_step(g, x, y, num):
    members = prompt_step(g, x, y, pickers=["FILM"], title=f"{num} Write the film", image="SHOT", canvas=False, prompt="FILM_IDEA", out="FILM_PROMPT", what_for="the film",
                       note="""The plan of **FILM** and your **FILM IDEA** become the film's prompt. The helper **looks at the new picture** and names its colours, parts and lights in every shot.

- **Why it matters**: when the text doesn't say *purple*, the video model changes the colour after the first cut.
- **PROMPT HELPER Off**: the plan goes in as it is. Then write the colours into FILM IDEA yourself.
- **Preview as Text** shows what the video model gets. With MAKE FILM off it only shows the plan's name, and no language model runs.""")
    shown = next(n for n in members if n["type"] == "PreviewAny")
    written = next(l[0] for l in g.wires() if l[2] is shown)
    plan = next(n for n in members if n.get("title") == "Get_FILM")
    on = g.get("MAKE_FILM", (x, y + 800))
    see = switch(g, (shown["pos"][0], g.bottom(members) + 40), "MAKE FILM off = nothing to write", written, plan, on, slot=0)
    g.rewire(see, 0, shown, "source")
    members += [on, see]
    title = g.groups.pop()["title"]
    g.group(title, members, G_FLOW)
    return members


def film_step(g, x, y, num):
    return h3_step(g, x, y, num, src="SHOT", prompt="FILM_PROMPT", seed="FILM_SEED", last=False)


def result_step(g, x, y, num):
    gets = [g.get(n, (x, i * 50)) for i, n in enumerate(("RESULT", "BEFORE", "SHOT", "FRAMES", "AUDIO", "MAKE_FILM"))]
    result, before, shot, frames, audio, on = gets
    save = g.node("SaveImageAdvanced", (x + 270, 0), (700, 760), [("filename_prefix", "product/shot"), ("format", "png"), ("format.bit_depth", "8-bit"), ("format.input_color_space", "sRGB")], what="the picture (PNG)")
    cmp_ = g.node("ImageCompare", (x + 270, 800), (700, 700), [], what="before / after (drag)")
    g.link(result, 0, save, "images")
    g.link(before, 0, cmp_, "image_a")
    g.link(shot, 0, cmp_, "image_b")
    pics = switch(g, (x + 1010, 0), "MAKE FILM on = the film, off = the still", frames, shot, on, slot=0)
    sound = switch(g, (x + 1010, 140), "MAKE FILM on = its sound, off = none", audio, None, on, slot=0)
    make = g.node("CreateVideo", (x + 1010, 280), (360, 130), defaults("CreateVideo", fps=24.0), what="frames + sound, 24 fps")
    video = g.node("SaveVideo", (x + 1410, 0), (900, 900), [("filename_prefix", "product/film"), ("format", "auto"), ("format.codec", "auto")], what="the film")
    g.link(pics, 0, make, "images")
    g.link(sound, 0, make, "audio")
    g.link(make, 0, video, "video")
    members = [*gets, save, cmp_, pics, sound, make, video]
    g.group(f"{num} Result", members, G_RESULT)
    return members


START = """# Product film

One picture of a product → another **colour**, **light** or **place** → a short **film with sound**.

The example: a transparent mouse becomes see-through purple, gets studio light, and stars in a three-shot film.

## Read it left to right
1. **Your product**: load a picture.
2. **Change it**: COLOUR, LIGHT, SCENE, or your own words.
3. **The film**: pick a plan; the helper looks at the new picture and writes the shots.
4. **Look at it**: the picture, before and after, and the film (`output/product/`).

## A good routine
1. **MAKE FILM off**. Try colours and lights: seconds each.
2. Happy with the picture? **MAKE FILM on**. The picture isn't made again, only the film.
3. Another take: change **FILM SEED**. For the final one: **FAST** off, SIZE 0.6 or more.

## Ideas to try
- COLOUR *See-through orange* · SCENE *Neon desk at night* · FILM *One slow turn*
- COLOUR *See-through green* · SCENE *Splash*
- LIGHT *Blue and orange* · FILM *One slow turn*
- SCENE *Wet black rock* · CHANGE *small water droplets on the shell*
- CHANGE *make only the scroll wheel gold*"""


def product_workflow():
    rows = [
        ("Your product", """**PRODUCT**: one clear picture of the whole product. Its shape (square, tall, wide) becomes the film's shape.

Two examples to pick from: `product_mouse.png` and `product_mouse_2.png`.

No picture yet? Draw one in **1-create/cinematic**: that's how the second mouse was made, with MiniMax H3.""", 500,
         [("PRODUCT", "LoadImage", 440, [("image", "product_mouse.png"), ("upload", "image")], "your product", [("PRODUCT", 0)])]),
        ("Change it", """**COLOUR**, **LIGHT**, **SCENE**: pick one of each, or *Keep it*. They work together.

**CHANGE**: anything else, in your words: *make only the scroll wheel gold*. Empty is fine.

**SEED**: another version of the picture. **CUTOUT** on: the picture is saved on a transparent background.

Your own choices: add a line to **PROMPT LIBRARY** (`COLOUR · Ruby red:: …`), then type its name into the empty option of the dropdown.""", 560,
         [*[(k, "CustomCombo", 110, combo([n for n, _ in o], d), w, None) for (k, o, d), w in zip(PICKERS, ("the product's colour", "the light", "the place"))],
          ("CHANGE", "PrimitiveStringMultiline", 130, [("value", "")], "anything else (optional)", None),
          ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "fixed")], "another version", None),
          ("CUTOUT", "PrimitiveBoolean", 70, [("value", False)], "on = transparent background", None)]),
        ("The film", """**MAKE FILM** off: only the picture (the video is then one still frame). On: the film too.

**FILM**: the plan. *Three shots*: push-in, macro, floating. The others are one take.

**FILM IDEA**: what you'd like to see or hear in it. Empty is fine.

**DURATION**: seconds. With **8**, three shots have time to breathe and the product really turns.

**SIZE**: megapixels. **0.4** is quick (640 × 640), **0.6** or **0.9** for the final. 5 seconds at 0.4 take about 2 minutes, 8 seconds at 0.6 about 6.

**FAST** on: 8 steps. Off: 20 steps, a bit cleaner, more than twice as slow.

**FILM SEED**: another take of the same picture.""", 640,
         [("MAKE_FILM", "PrimitiveBoolean", 70, [("value", True)], "on = make the film too", None),
          ("FILM", "CustomCombo", 110, combo([n for n, _ in FILM]), "the plan", None),
          ("FILM_IDEA", "PrimitiveStringMultiline", 130, [("value", "")], "your wishes for the film (optional)", None),
          ("DURATION", "PrimitiveFloat", 90, [("value", 5.0)], "seconds", None),
          ("SIZE", "PrimitiveFloat", 90, [("value", 0.4)], "megapixels", None),
          ("FAST", "PrimitiveBoolean", 70, [("value", True)], "on = 8 steps", None),
          ("FILM_SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "fixed")], "another take", None)]),
        helper_row("Here it looks at the new picture and writes the film.", default="Qwen")]

    def loaders(g, x, y):
        m = qwen21_loaders(g, x, y, why="the picture")
        m += h3_loaders(g, g.right(m) + 60, y)
        x2 = g.right(m) + 60
        return m + helper_loader(g, x2, y)
    return house_workflow(
        rows, models_hood(loaders, texts=[("HELPER_INSTRUCTIONS", helper_text("product_film_helper"), "HELPER INSTRUCTIONS: how to write a product film"),
                                          ("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per choice, KEY · Name:: words")]),
        [change_step, cutout_step, film_prompt_step, film_step, result_step], START,
        license_="**Qwen Image 2.1 is for research and non-commercial use** (Qwen Research License). For paid work, change the picture in **2-edit/edit** with a model whose licence fits, load it here and leave "
                 "everything on *Keep it*. MiniMax H3 Community License: free commercial use under $20M yearly revenue. Example pictures: the first mouse is from ComfyUI's workflow templates, the second is our own.")


def build():
    return [(FILE, house(product_workflow(), "product/shot", topics=True))]
