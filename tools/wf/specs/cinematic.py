"""1-create/cinematic: one workflow for a cinematic picture, whatever the model. MODEL picks one of seven; only that one loads
and runs (the switches are lazy). Each model is a group of its own, and every step previews what it made,
so a problem shows where it starts. It replaced the seven workflows of 1-create/models.

The parts are the ones of the older workflows: the loaders and bodies of models.py, the prompt, upscale, defocus and film steps of blocks.py."""

from blocks import (FILM_LOOKS, LENSES, MATH1, SHOTS, combo, control_panel, defocus_step, depth_loader, film_step, finish_library, finish_rows, helper_text,
                    library_text, math_sockets, prompt_step, qwen_loader, result_step, seedvr2_loaders, upscale_step)
from lesson_style import G_CONTROL, G_LOAD, G_LOOK, G_WORK, TEXTS, _pretty, defocus_views, off_when_far, picture, restyle, sort_out
from specs import models as M
from specs.create import ARCH_LIGHT, ARCH_LOOKS
from wf import SAVE_AS, WORKFLOWS, Graph

FILE = WORKFLOWS / "1-create/cinematic/Cinematic image (pick your model).json"
MP, MULTIPLE, FOLDER = 1.0, 64, "cinematic"      # the draft; the final is twice as wide and high
QUALITY = ["Draft (quick)", "Final (full detail)"]

# name in MODEL, its spec, what the note says: how long at 2 MP on the RTX 3090, good at, licence
MODELS = [
    ("Krea 2 Turbo", M.KREA, "45 s / 80 s", "Places, light and mood. **Start here**", "Free under a revenue cap"),
    ("MiniMax H3 (large)", M.MINIMAX, "40 s / 65 s", "Faces, skin, metal. Draws at **twice** the width and height of the others", "Free under 1M USD a year"),
    ("Ideogram 4.6", M.IDEOGRAM, "40 s / 55 s", "Clean natural photos, titles, typography", "**Non-commercial**"),
    ("FLUX 3 Klein", M.FLUX, "30 s / 45 s", "People, believable light", "FLUX licence: check it for paid work"),
    ("Qwen Image 2.1", M.QWEN, "65 s / 2 min", "Follows long prompts, exact text", "**Non-commercial**"),
    ("MOSS-Image", M.MOSS, "1.5 min / 4 min", "Exact text, careful compositions", "Apache 2.0: free for any work"),
    ("LTX-2.5 (a video frame)", M.LTX, "4 min", "A frame of real motion: natural blur and light. One quality only", "Free under a revenue cap"),
]
REDRAW = {id(M.KREA): 8, id(M.FLUX): 8, id(M.QWEN): 20, id(M.MOSS): 25, id(M.MINIMAX): 6}      # steps of the final
MINIMAX = next(i for i, m in enumerate(MODELS) if m[1] is M.MINIMAX)

SHOT = [("Wide establishing", "Wide establishing shot: the subject small in a large place, sharp from near to far.")] + SHOTS[1:-1] + [
    ("Building", "Architectural exterior photograph: two-point perspective, the vertical lines perfectly straight, the whole building in frame."),
    ("Interior", "Architectural interior photograph: wide angle from a corner at chest height, verticals straight, materials crisp and true."),
    ("Landscape", "Landscape photograph: a strong foreground leading into a vast scene, layered depth with atmospheric haze."),
    ("Cityscape", "Cityscape from a high viewpoint: a dense layered skyline, streets leading into the distance."),
    ("Matte painting", "Digital matte painting for a feature film: epic scale, photoreal detail, layered atmospheric perspective, a clear focal point."),
    ("Concept environment", "Environment concept art for a film or game: strong silhouettes, one clear focal point, readable light direction."),
    SHOTS[-1]]
LIGHT = ARCH_LIGHT
NATURAL = ("Natural photo", "A real photograph on a full-frame camera: soft natural light, muted true colours, gentle contrast, haze in the distance, worn real materials with fine texture, sharp detail.")
LOOK = [NATURAL] + FILM_LOOKS[:-1] + [l for l in ARCH_LOOKS if l[0] in ("Archviz", "Editorial magazine", "Painterly concept", "Miniature tilt-shift")] + [
    ("Black and white building", next(w for n, w in ARCH_LOOKS if n == "Black and white"))] + [FILM_LOOKS[-1]]
PICKERS = [("SHOT", SHOT, 0), ("LENS", LENSES, len(LENSES) - 1), ("LIGHT", LIGHT, len(LIGHT) - 1), ("LOOK", LOOK, 0)]
START = """# Cinematic image · pick your model

One workflow, **seven models**. Write an idea, pick **MODEL**, press **Run**. Only the model you picked is loaded.

## Read it left to right
1. **Control**: everything you change. Model and Size, Prompt, Shot, Lens and Film Look.
2. **Load the models** and **Instructions and Libraries**: nothing to change, unless you want your own words behind the dropdowns.
3. **Write the prompt** → **one group per model** (only the one you picked runs) → **Make the picture** → **Upscale** → **Defocus** → **Film look**: the work, with what each step made.
4. **Look at it**, then **Save Image**: off until you want to keep one (`output/cinematic/`).

## Something wrong? Find where it starts
| What you see | Look at | Change |
|---|---|---|
| Something is missing or added | the text in **Write the prompt** | PROMPT, or PROMPT HELPER off |
| The text is right, the picture isn't | **As the model made it** | SEED, or another MODEL |
| Small things look melted or soft | **As the model made it** | QUALITY on *Final* |
| It looks like a painting or a game | the text in **Write the prompt** | LOOK *Natural photo*, FINISH *Off* |
| It looks over-sharpened, too much contrast | **As the model made it** | FINAL DETAIL lower |
| The final moved away from the draft | **As the model made it** | FINAL CHANGE lower |
| Skin or texture looks odd | **After the upscale** | UPSCALE off |
| The wrong thing is sharp | **What is in focus** (white) | FOCUS ON A POINT, then FOCUS X and Y |
| The blur is in the wrong place | **Depth** (bright = near) | DEFOCUS off |
| Too much glow or grain | **After the defocus** against the result | FINISH |

## Compare models
Set SEED to **fixed**, change only MODEL and Run again.

## Ideas to try
- *a tired medieval company in a muddy field, a weathered man in a dented helmet in front* · MODEL MiniMax H3 · SHOT Medium
- *a colossal shipyard at sunrise, workers in orange jackets tiny below a rusty white sphere* · SHOT Wide establishing
- *a lone cartographer in an ochre coat reads a map by lantern light in a narrow stepped alley of a canyon city, rain, night*
- *a ferry leaves a frozen harbour at dawn, a sign reads "LAST CROSSING"* · SHOT Wide establishing
- *a concrete library on a cliff above the sea* · SHOT Building · LIGHT Blue hour · LOOK Archviz
- *an old diver takes off a brass helmet on a wet deck* · SHOT Close-up"""

MODEL_NOTE = "### Which model\n| MODEL | Good at | Time | Licence |\n|---|---|---|---|\n" + "\n".join(f"| **{n}** | {good} | {time} | {lic} |" for n, _, time, good, lic in MODELS) + """

Times: a draft / then its final, on the RTX 3090, loading included.

All seven must be on disk, even the ones you don't use: ComfyUI checks every file name before it starts.

### Draft first, then the final
1. **QUALITY** on *Draft*: quick, 1 megapixel. Change **SEED** or the prompt until you like one.
2. Keep that SEED, set **QUALITY** to *Final* and press Run: the **same picture**, redrawn twice as wide and high (4 megapixels, 16 for MiniMax) with real detail. The draft is remembered, so only the redraw runs.

**FINAL CHANGE**: how much the final may redraw. 0.4 keeps the picture; from 0.6 it starts to move and add things.

**FINAL DETAIL**: how crisp the final is. 0.5 mixes half the draft back in and looks like a photo; 1 is hard and over-sharp.

Leave **megapixels** on 1. Much bigger drafts repeat things: two thrones, two heads.

**UPSCALE** makes the result twice as big again (SeedVR2). It can't repair a soft draft: use *Final* first. Off for MiniMax, which is large already."""

PROMPT_NOTE = """### What to make
Write the moment: **who, doing what, where**. One line is enough. Text that should be in the picture goes in quotes.

### PROMPT HELPER
**On**: Qwen 3.5 9B on your own GPU turns your line and the dropdowns into the full prompt a cinematographer would write. It works for all seven models. Read what it wrote in **Write the prompt**.

**Off**: your words and the dropdowns' words go in as they are."""

SHOT_NOTE = """### Four choices, each adds its words to the prompt
- **SHOT**: how close, from where. Places too: *Building*, *Interior*, *Landscape*, *Cityscape*, *Matte painting*, *Concept environment*.
- **LENS**: how much you see and how the background falls away.
- **LIGHT**: the time of day or the weather. *None* = what your prompt says.
- **LOOK**: the film stock or the grade. *Natural photo* is the most real; the others push colour and mood.

**None** leaves one out. Don't let two fight: *Kodak 500T night* with *Midday sun* gives neither. The words are in the *prompt library* in **Instructions and Libraries**; add your own line there and type its name into the empty option."""

FILM_NOTE = """### After the picture is made, so changing these is quick
**All off to begin with**: they soften the picture. Judge the picture first, then add what it needs.

- **FINISH**: the lens and film character: distortion, glow, halation, grain. *Off* = untouched.
- **CINEMA CROP**: trims to a cinema shape.
- **DEFOCUS**: blurs by real distance, round or oval (anamorphic) highlights. It **switches itself off** for wide, aerial, top-down, building, interior, landscape and city shots: they'd look like miniatures.
- **F STOP**: lower = blurrier.
- **FLARES**: a lens flare. Where it sits: **FLARE X / Y**."""


def text_node(g, key, text, what):
    n = g.node("PrimitiveStringMultiline", (0, 0), (760, 560), [("value", text)], what=what)
    g.named[key] = (n, 0, "STRING")
    return n


def value(g, type_, key, v, what):
    n = g.node(type_, (0, 0), (380, 90), [("value", v)], what=what, key=key)
    g.named[key] = (n, 0, n["outputs"][0]["type"])
    return n


def final_pass(g, spec, nodes, draft):
    """QUALITY Final: the draft, twice as wide and high, redrawn by the same model at FINAL CHANGE. Returns the switch (lazy: a draft stops before it)."""
    ks = next(n for n in nodes if n["type"] in ("KSampler", "SamplerCustomAdvanced"))
    vae = next(n for n in nodes if n["type"] == "VAEDecode")
    wires = {(l[2]["id"], l[3]): (l[0], l[1]) for l in g.wires()}
    size = [g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", "a * 2")], what=f"the final {k.lower()}", sockets=MATH1) for k in ("WIDTH", "HEIGHT")]
    for k, n in zip(("WIDTH", "HEIGHT"), size):
        g.link(g.named[k][0], g.named[k][1], n, "values.a")
    big = g.node("ImageScale", (0, 0), (360, 150), [("upscale_method", "lanczos"), ("width", 2048), ("height", 2048), ("crop", "disabled")], what="the draft, twice as wide and high")
    g.link(draft, 0, big, "image")
    for n, k in zip(size, ("width", "height")):
        g.link(n, 1, big, k, "INT")
    if spec is M.MINIMAX:
        enc = g.node("VAEEncodeTiled", (0, 0), (360, 150), [("tile_size", 1024), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)], what="pixels → latent")
    else:
        enc = g.node("VAEEncode", (0, 0), (360, 60), [], what="pixels → latent")
    g.link(big, 0, enc, "pixels")
    g.link(*wires[vae["id"], "vae"], enc, "vae")
    change = g.named["FINAL_CHANGE"]
    if ks["type"] == "KSampler":
        old = ks["widgets_values"]
        again = g.node("KSampler", (0, 0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", REDRAW[id(spec)]), ("cfg", old[3]),
                                                        ("sampler_name", old[4]), ("scheduler", old[5]), ("denoise", 0.5)], what="FINAL: redraws the draft with real detail")
        for k in ("model", "positive", "negative"):
            g.link(*wires[ks["id"], k], again, k)
        g.link(*wires[ks["id"], "seed"], again, "seed", "INT")
        g.link(change[0], change[1], again, "denoise", "FLOAT")
    else:
        sched = g.node("Ideogram4Scheduler", (0, 0), (380, 210), [("steps", 12), ("width", 2048), ("height", 2048), ("mu", 1.25), ("std", 2.25), ("alpha", 0.25)], what="the schedule for the final size")
        for n, k in zip(size, ("width", "height")):
            g.link(n, 1, sched, k, "INT")
        part = g.node("SplitSigmasDenoise", (0, 0), (360, 90), [("denoise", 0.5)], what="only the last part: FINAL CHANGE")
        g.link(sched, 0, part, "sigmas")
        g.link(change[0], change[1], part, "denoise", "FLOAT")
        again = g.node("SamplerCustomAdvanced", (0, 0), (380, 140), [], what="FINAL: redraws the draft with real detail")
        for k in ("noise", "guider", "sampler"):
            g.link(*wires[ks["id"], k], again, k)
        g.link(part, 1, again, "sigmas")
    g.link(enc, 0, again, "latent_image")
    dec = g.node("VAEDecode", (0, 0), (380, 60), [], what="latent → pixels, the final")
    g.link(again, 0, dec, "samples")
    g.link(*wires[vae["id"], "vae"], dec, "vae")
    img = dec
    if spec is M.QWEN:
        img = g.node("SplitImageWithAlpha", (0, 0), (380, 60), [], what="drops the transparency layer")
        g.link(dec, 0, img, "image")
    mix = g.node("ImageBlend", (0, 0), (360, 120), [("blend_factor", 0.5), ("blend_mode", "normal")], what="mixes it with the draft, so it isn't over-sharp: FINAL DETAIL")
    g.link(big, 0, mix, "image1")
    g.link(img, 0, mix, "image2")
    g.link(g.named["FINAL_DETAIL"][0], g.named["FINAL_DETAIL"][1], mix, "blend_factor", "FLOAT")
    img = mix
    final = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", "a == 1")], what="is QUALITY on Final?", sockets=MATH1)
    g.link(*g.named["QUALITY"][:2], final, "values.a")
    sw = g.node("ComfySwitchNode", (0, 0), (360, 100), [("switch", False)], what="QUALITY: the draft, or the final")
    g.link(draft, 0, sw, "on_false")
    g.link(img, 0, sw, "on_true")
    g.link(final, 2, sw, "switch", "BOOLEAN")
    return sw


def model_group(g, name, spec):
    """One model as a group: its loaders and its drawing loop. Reads the prompt, the size and the seed; gives the picture."""
    first = len(g.nodes)
    keep = {k: g.named[k] for k in ("WIDTH", "HEIGHT")}
    spec["loaders"](g, 0, 0)
    if spec is M.MINIMAX:       # its native size is 16 MP: twice the width and height of the others
        for k in keep:
            big = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", "a * 2")], what=f"twice the {k.lower()}", sockets=MATH1)
            g.link(g.named[k][0], g.named[k][1], big, "values.a")
            g.named[k] = (big, 1, "INT")
    if spec is M.LTX:           # it has no draft: always about 2 MP
        for k in keep:
            big = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", "round(a * 1.42 / 64) * 64")], what=f"its own {k.lower()}, about 2 MP", sockets=MATH1)
            g.link(g.named[k][0], g.named[k][1], big, "values.a")
            g.named[k] = (big, 1, "INT")
        value(g, "PrimitiveInt", "FRAME", M.LTX_FRAMES // 2, "FRAME: which frame of the shot to keep")
    step = spec["generate"]
    gets = {n: g.get(n, (0, 0)) for n in step.names}
    _, out = step.body(g, 0, 0, gets)
    if spec is not M.LTX:
        out = final_pass(g, spec, g.nodes[first:], out)
    g.flatten()
    g.named.update(keep)
    nodes = g.prune(g.nodes[first:], [out])
    return out, [name, G_WORK, nodes, f"**Runs only with MODEL on *{name}*.** " + step.note]


def step_nodes(g, first):
    """What a step function added since `first`, as plain wires; its note says where things are now."""
    g.flatten()
    nodes = g.nodes[first:]
    for n in nodes:
        if n["type"] == "MarkdownNote":
            n["widgets_values"] = [n["widgets_values"][0].replace(", bottom row)", f", in **{TEXTS}**)").replace("(bottom row)", f"(in **{TEXTS}**)")]
    return nodes


def cinematic():
    g = Graph(spread=1.0)
    finish = {k: r for row in finish_rows() for r in row[3] for k in [r[0]]}
    model = combo([m[0] for m in MODELS])
    groups = {
        "Model and Size": [
            ("MODEL", "CustomCombo", 110, model, "which model draws it", [("MODEL_NAME", 0), ("MODEL_INDEX", 1)]),
            ("QUALITY", "CustomCombo", 110, combo(QUALITY, 1), "a quick draft, or the same picture in full detail", [("QUALITY", 1)]),
            ("IMAGE_SIZE", "ResolutionSelector", 170, [("aspect_ratio", "16:9 (Widescreen)"), ("megapixels", MP), ("multiple", MULTIPLE)], "shape, and the size of the DRAFT",
             [("WIDTH", 0), ("HEIGHT", 1)]),
            ("SEED", "PrimitiveInt", 100, [("value", 11), ("control_after_generate", "fixed")], "a new number = a new picture", None),
            ("UPSCALE", "PrimitiveBoolean", 70, [("value", False)], "on = SeedVR2 upscale", None)],
        "Prompt": [
            ("PROMPT", "PrimitiveStringMultiline", 320, [("value", "a knight in dark plate armour stands knee-deep in clear turquoise water in a flooded gothic throne hall, seen from behind, a huge horned dragon skull hangs on chains above the steps to an empty stone throne, torn red banners, tall windows")],
             "who, doing what, where", None),
            ("PROMPT_HELPER", "PrimitiveBoolean", 70, [("value", True)], "on = Qwen writes the full prompt", None)],
        "Shot": [(k, "CustomCombo", 110, combo([n for n, _ in opts], d), "adds its words to the prompt", [(k, 0), (f"{k}_INDEX", 1)]) for k, opts, d in PICKERS],
        "Lens and Film Look": [finish[k] for k in ("FINISH", "CINEMA_CROP", "DEFOCUS", "F_STOP", "FLARES")],
    }
    controls = {}
    for title, items in groups.items():
        first = len(g.nodes)
        control_panel(g, 0, 0, [(title, "", 100, items)])
        controls[title] = [n for n in g.nodes[first:] if n["type"] not in ("MarkdownNote", "SetNode")]
    g.nodes[:] = [n for n in g.nodes if n["type"] != "MarkdownNote"]
    g.flatten()

    # --- Write the prompt: the pickers' words, then Qwen
    first = len(g.nodes)
    text_node(g, "HELPER_INSTRUCTIONS", helper_text("cinematic_helper"), "HELPER INSTRUCTIONS: what Qwen is told")
    text_node(g, "PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per choice, KEY · Name:: words")
    qwen_loader(g, 0, 0)
    g.named["HELPER_CLIP"] = g.named["QWEN_HELPER_CLIP"]
    prompt_step(g, 0, 0, pickers=[k for k, _, _ in PICKERS], note="""Your **PROMPT** plus the words of the four dropdowns (from **PROMPT LIBRARY**) become the text the model gets.

- **PROMPT HELPER on**: *Qwen 3.5 9B* rewrites it, told by **HELPER INSTRUCTIONS**. *Format Text* tells it the shape of the picture.
- **Off**: the words go in as they are and Qwen doesn't run.""")
    nodes = step_nodes(g, first)
    by = lambda word: next(n for n in nodes if word in (n.get("title") or ""))
    final, qwen, typed, shown = by("Off = your words"), by("Qwen: Qwen 3.5"), by("your prompt + the picked words"), by("the prompt the model gets")
    g.rewire(typed, 0, final, "on_false")
    g.rewire(qwen, 0, final, "on_true")
    g.rewire(g.named["PROMPT_HELPER"][0], 0, final, "switch")
    final["title"] = "If/Else Switch - PROMPT HELPER on = Qwen's, off = your words"
    nodes = g.prune(nodes, [shown])
    loaders, texts, write = sort_out([n for n in nodes if n is not shown])

    change = value(g, "PrimitiveFloat", "FINAL_CHANGE", 0.4, "FINAL CHANGE: 0.3 close to the draft … 0.7 freer")
    crisp = value(g, "PrimitiveFloat", "FINAL_DETAIL", 0.5, "FINAL DETAIL: 0.3 soft, 0.5 natural, 1 hard")

    # --- Make the picture: a group per model, the switches run only the picked one
    made = [model_group(g, name, spec) for name, spec, *_ in MODELS]
    last, make = made[0][0], []
    for i, (out, _) in enumerate(made[1:], 1):
        is_it = g.node("ComfyMathExpression", (420, i * 200), (360, 110), [("expression", f"a == {i}")], what=f"is it {MODELS[i][0]}?", sockets=MATH1)
        sw = g.node("ComfySwitchNode", (840, i * 200), (360, 100), [("switch", False)], what=f"{MODELS[i][0]}, or the one before")
        g.link(g.get("MODEL_INDEX", (0, 0)), 0, is_it, "values.a")
        g.link(out, 0, sw, "on_true")
        g.link(last, 0, sw, "on_false")
        g.link(is_it, 2, sw, "switch", "BOOLEAN")
        make += [is_it, sw]
        last = sw
    g.named["IMAGE"] = (last, 0, "IMAGE")
    g.flatten()
    raw = picture(g, last, 0, "As the model made it")

    # --- Upscale
    first = len(g.nodes)
    big = value(g, "PrimitiveFloat", "UPSCALE_BY", 2.0, "UPSCALE BY: how many times bigger")
    seedvr2_loaders(g, 0, 0, name=M.SEEDVR2_FP16)
    want = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", f"a == 1 and b != {MINIMAX}")], what="UPSCALE on, and not MiniMax (large already)", sockets=math_sockets(2))
    g.link(*g.named["UPSCALE"][:2], want, "values.a")
    g.link(*g.named["MODEL_INDEX"][:2], want, "values.b")
    was = g.named["UPSCALE"]
    g.named["UPSCALE"] = (want, 2, "BOOLEAN")
    upscale_step(g, 0, 0)
    nodes = step_nodes(g, first)
    g.named["UPSCALE"] = was
    up_out = g.named["FINAL_IMAGE"][0]
    upscaled = picture(g, up_out, 0, "After the upscale")
    more, _, up = sort_out([n for n in nodes if n is not big])
    loaders += more

    # --- Defocus, with the depth and the focus to look at
    first = len(g.nodes)
    on_point = value(g, "PrimitiveBoolean", "FOCUS", False, "FOCUS ON A POINT: off = the main subject")
    fx = value(g, "PrimitiveFloat", "FOCUS_X", 0.5, "FOCUS X: 0 left … 1 right")
    fy = value(g, "PrimitiveFloat", "FOCUS_Y", 0.4, "FOCUS Y: 0 top … 1 bottom")
    depth_loader(g, 0, 0)
    defocus_step(g, 0, 0, free_first=True)
    nodes = step_nodes(g, first)
    off_when_far(g, nodes, next(n for n in controls["Shot"] if n["properties"].get("tp_key") == "SHOT"))
    extra, *views = defocus_views(g, nodes, g.named["FINAL_IMAGE"][0], 0)
    nodes += extra
    after = g.named["DEFOCUSED"][0]
    defocused = [picture(g, after, 0, "After the defocus"), picture(g, views[0], 0, "Depth: bright is near"), picture(g, views[1], 0, "What is in focus: white is sharp")]
    more, _, blur = sort_out([n for n in nodes if n not in (on_point, fx, fy)])
    loaders += more

    # --- Film look
    first = len(g.nodes)
    text_node(g, "FINISH_LIBRARY", finish_library(0.05), "FINISH LIBRARY: four lines per finish (lens, glow, flare, grain)")
    lx = value(g, "PrimitiveFloat", "FLARE_X", 0.25, "FLARE X: 0 left … 1 right")
    ly = value(g, "PrimitiveFloat", "FLARE_Y", 0.45, "FLARE Y: 0 top … 1 bottom")
    film_step(g, 0, 0)
    nodes = step_nodes(g, first)
    done = g.named["FINISHED"][0]
    first = len(g.nodes)
    result_step(g, 0, 0, f"{FOLDER}/image", src="FINISHED", before="IMAGE", compare="as made / final (drag)")
    result = [n for n in step_nodes(g, first) if n["type"] != "MarkdownNote"]
    more, library, film = sort_out([n for n in nodes if n not in (lx, ly)])
    loaders += more
    texts += library
    controls["Model and Size"] += [change, crisp, big]
    controls["Lens and Film Look"] += [on_point, fx, fy, lx, ly]
    g.nodes[:] = [n for n in g.nodes if n["type"] != "MarkdownNote"]

    licences = "each model has its own (see **Which model**); " + M.FINISH_LICENSES + "."
    g.note((0, 0), (640, 1900), START + f"\n\n**License:** {licences}" + SAVE_AS, title="START HERE")
    said = {"Model and Size": MODEL_NOTE, "Prompt": PROMPT_NOTE, "Shot": SHOT_NOTE, "Lens and Film Look": FILM_NOTE}
    plan = [["Load the models", G_LOAD, loaders, "**The helpers**: Qwen (writes the prompt), SeedVR2 (upscale), Depth Pro 2 and BiRefNet (defocus). Nothing to change; each loads only when it's used. The files of the picture models are in their own groups."]]
    plan += [[f"Control · {t}", G_CONTROL, controls[t], said[t]] for t in groups]
    plan += [[TEXTS, G_CONTROL, texts, "What the helper is told, and the words behind every dropdown. **Edit them to make them yours**: each line is `NAME · Choice:: words`. Add a line, then type its Choice into the empty option of that dropdown."]]
    plan += [["Write the prompt", G_WORK, [*write, shown], "**The text the model gets.** If the picture misses something, look here first: is it in the text?"],
             *[m for _, m in made],
             ["Make the picture", G_WORK, [*make, raw], "The *If/Else Switch* nodes follow **MODEL**: they ask only the picked group for a picture, so the other six never load.\n\n**The picture straight from the model**, before anything is added. Not good here? Change the SEED, the prompt or the MODEL."],
             ["Upscale", G_WORK, [*up, upscaled], "With **UPSCALE** off this shows the same picture. **UPSCALE BY** says how much bigger."],
             ["Defocus", G_WORK, [*blur, *defocused], """**Three pictures to check the blur.** *After the defocus*: the result. *Depth*: how far away the model thinks everything is, bright is near. *What is in focus*: the white part stays sharp.

Wrong thing sharp? Turn on **FOCUS ON A POINT** and set **FOCUS X / Y**. With DEFOCUS off (or a wide shot) all three show the picture as it was, and nothing runs."""],
             ["Film look", G_WORK, film, "**The last step**: lens, glow, flare, grain, crop. Its result is in **Look at it**."],
             ["Look at it", G_LOOK, result, "Your picture, and the same one **as the model made it** against the **final** (drag the line)."]]
    names = {}
    names.update({(out["id"], 0): f"IMG-{name}" for name, (out, _) in zip([m[1][0] for m in made], made)})
    names.update({(last["id"], 0): "IMG-Made", (up_out["id"], 0): "IMG-Upscaled", (after["id"], 0): "IMG-Defocused", (views[0]["id"], 0): "IMG-Depth",
                  (views[1]["id"], 0): "IMG-Focus", (done["id"], 0): "IMG-Finished"})
    for key, name in g.set_names.items():
        t = next((n["outputs"][key[1]]["type"] for n in g.nodes if n["id"] == key[0]), None)
        if t:
            names.setdefault(key, _pretty(name, t))
    save = next(n for n in result if n["type"] == "SaveImage")
    return restyle(g, FOLDER, names=names, saves={save["id"]: "image"}, plan=plan, note_h=560)


def build():
    return [(FILE, cinematic())]
