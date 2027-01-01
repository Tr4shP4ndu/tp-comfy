"""2-edit/edit: one workflow to change a picture with a sentence, whatever the model. MODEL picks Ideogram 4.6, FLUX 3 Klein or
Qwen Image 2.1 (full or Turbo); only that one runs. It joins what was three workflows (edit, edit-ideogram, add-fx): their presets,
effects and references are dropdowns here, and Snapback (your own pixels back where nothing changed) works for every model.

Built like 1-create/cinematic: each model is a group of its own, and every step previews what it made. The Ideogram parts
come from edit_ideogram.py, the presets from edit.py and fx.py."""

from blocks import (FLUX3_SAMPLER, FLUX3_STEPS, MATH1, combo, control_panel, flux3_loaders, helper_text, library_text, math_sockets,
                    prompt_step, qwen21_loaders, qwen_loader)
from lesson_style import G_CONTROL, G_LOAD, G_LOOK, G_WORK, TEXTS, _pretty, picture, restyle, sort_out
from specs.cinematic import step_nodes, text_node, value
from specs.edit import CHANGES
from specs.edit_ideogram import PRESETS, keep_step, magic_prompt_local, model_step, prepare_step, result_step, switch
from specs.fx import EFFECTS
from specs.models import ideogram_loaders
from wf import SAVE_AS, WORKFLOWS, Graph, hf

FILE = WORKFLOWS / "2-edit/edit/Edit a picture (pick your model).json"
FOLDER = "edit"

MODELS = [
    ("Ideogram 4.6", "Keeping the rest, references, text. **Start here**", "**Non-commercial**"),
    ("FLUX 3 Klein", "Natural light, quick", "FLUX licence: check it for paid work"),
    ("Qwen Image 2.1", "Strong changes: weather, styles, big objects", "**Non-commercial**"),
    ("Qwen Image 2.1 Turbo", "The same model in 8 steps: trying things out", "**Non-commercial**"),
]
IDEOGRAM, FLUX, QWEN, TURBO = range(4)

_old, _ideo = dict(CHANGES), dict(PRESETS)
CHANGE = [("My words only", "")] + [(n, _old[n]) for n in ("Night", "Blue hour", "Golden hour", "Overcast", "Rain", "Fog", "Winter")] + [
    ("Black and white noir", _old["Black and white noir"]), ("Concept art painting", _old["Concept art painting"]), ("Anime background", _old["Anime background"]),
    ("Film poster (NEW CANVAS on)", _ideo["Film poster (NEW CANVAS on)"]), ("Bomb damage, same light", _old["Bomb damage, same light"]),
    ("Remove it", _ideo["Remove it"]), ("Remove people", _old["Remove people"]), ("Clean plate", _old["Clean plate"]), ("Period fix", _old["Period fix"]),
    ("Change the text", _ideo["Change the text"])]
WHOLE = range(1, 13)     # these change the whole picture: KEEP Automatic leaves them alone
LIT = " Light the scene with it realistically: its glow, coloured light, reflections and shadows on everything nearby. Keep the framing, the camera, the objects and the colours the same."
EFFECT = [("None", "")] + [(n, t + "." + LIT) for n, t in EFFECTS if n not in ("Rain", "Snow", "Fog")]     # those three are in CHANGE
# what the Light Migration LoRA for Qwen Edit 2509 did; Qwen Image 2.1 does it with words alone (tested 2026-12-31)
RELIGHT = ("Relight image 1 with the light of image 2: remove the light image 1 has now, then light it with the direction, colour, contrast and mood of the "
           "light in image 2, every colour of it clearly visible on the subject, and give it the same colour grade. The light comes from outside the frame; nothing in image 1 glows by itself. Keep the person, the pose, the clothes, the framing and the background of image 1. "
           "Take nothing from image 2 but its light and colours.")
REFERENCES = [
    ("None", ""),
    ("1: my words say how", ""),
    ("1: replace the person", _ideo["Replace the person (REFERENCE 1)"]),
    ("1: only the face", _ideo["Face from REFERENCE 1"]),
    ("1: the outfit", _ideo["Outfit from REFERENCE 1"]),
    ("1: a product in the hand", _ideo["Product in hand (REFERENCE 1)"]),
    ("1: this character, in my picture's pose", _ideo["Character from REFERENCE 1 in this pose (KEEP: Everything)"]),
    ("1: copy its light and colours", RELIGHT),
    ("1 and 2: my words say how", ""),
    ("1 and 2: this person (1), in this pose (2)", _ideo["Person into this scene, in this pose (REFERENCE 1 and 2)"])]
TWO = 8                  # from here on both references are used
LIGHT = 7                # the whole picture gets new light
POSED = 6                # a new figure on a flat background: nothing of the old one should come back
KEEP = ["Automatic", "Only the AREA", "Only what I painted", "Everything new"]
PICKERS = [("REFERENCES", REFERENCES, 0), ("EFFECT", EFFECT, 0), ("CHANGE", CHANGE, 0)]

START = """# Edit a picture · pick your model

Change a picture with a sentence. **Four models, one workflow**: load your picture, say what to change, press **Run**. Only the model you picked runs.

## Read it left to right
1. **Load the models**: nothing to change.
2. **Control**: everything you change. Picture and Change, Model and Size, Effect and References, What May Change.
3. **Instructions and Libraries**: what the helper is told, and the words behind the dropdowns.
4. **Prepare the pictures** → **Write the instruction** → **one group per model** (only the one you picked runs) → **Make the change** → **Keep the rest**: the work, with what each step made.
5. **Look at it**, then **Save Image**: off until you want to keep one (`output/edit/`).

## Something wrong? Find where it starts
| What you see | Look at | Change |
|---|---|---|
| It changed the wrong thing | the text in **Write the instruction** | INSTRUCTION: say where it is |
| Nothing happened, or only a little | **As the model made it** | another MODEL (Ideogram dares the most, FLUX changes the least), or SEED |
| It's there, but gone in the end | **The area that may change** | KEEP: *Everything new* |
| Other things moved a little | the before and after | KEEP: *Only the AREA* |
| The edit is cut off at its edge | **The area that may change** | GROW, a bigger number |

## Edit again
Save it, load the result as IMAGE and give the next instruction. Small steps beat one long instruction.

## Ideas to try
- *A furnace of glowing embers fills the beast's whole ribcage, fire burns in its eye and its throat*
- *Change his red cloak to a heavy white fur cloak* · KEEP Only the AREA, AREA `cloak`
- INSTRUCTION empty · REFERENCES *1: replace the person* (the scout takes the knight's place)
- **Copy the light of another picture**: `angles_knight.jpg` · INSTRUCTION empty · REFERENCES *1: copy its light and colours* · REFERENCE 1 `sheet_dragon_forge.jpg` · MODEL Qwen Image 2.1
- `fx_truck.png` · *The fire comes out of the engine* · EFFECT Fire
- `edit_street.png` · *Replace the modern silver SUV with a wooden cart loaded with rugs*
- `scene_waystation.jpg` · *He sits on the edge of the counter on the left* · REFERENCES *1 and 2: this person (1), in this pose (2)* · REFERENCE 1 `replace_warden.jpg`, REFERENCE 2 `pose_sit.png`"""

NOTE_CHANGE = """### What to change
**IMAGE**: your picture. **INSTRUCTION**: what to change and where, like a note to a retoucher. One line is enough. New text for a sign goes in quotes.

**CHANGE**: a ready-made change, added to your words: time of day, weather, a style, removing something. *My words only* adds nothing.

### PROMPT HELPER
**On**: a language model on your own GPU looks at your picture and writes the exact instruction. For Ideogram that is its own *Magic Prompt*, for the others Qwen 3.5 9B. Read it in **Write the instruction**.

**Off**: your words go in as they are."""

NOTE_EXTRA = """### EFFECT
Fire, smoke, explosion, sparks, dust, steam, magic or lightning, **lit by the scene**. Say where in INSTRUCTION: *the fire comes out of the engine*. Rain, fog and snow are in CHANGE.

### REFERENCES
Other pictures the model sees. This dropdown says **how many** and **what for**. In your own words, *image 1* is your picture, *image 2* is REFERENCE 1 and *image 3* is REFERENCE 2.

**1: copy its light and colours** relights your picture like REFERENCE 1. Pick **Qwen Image 2.1** for it, with PROMPT HELPER **on**: it names the colours of the light. Not right? Another SEED, or say it in INSTRUCTION: *more orange from below*.

A pose can be a photo or a stick figure (`pose_sit.png`, `pose_kneel.png`, `pose_present.png`)."""

NOTE_KEEP = """### What may change
A model redraws the whole picture, so everything drifts a little. **KEEP** brings your own pixels back.
- **Automatic**: wherever nothing changed. For changes of the whole picture (night, rain, a style, an effect) it steps aside by itself.
- **Only the AREA**: type one word (*cloak*, *car*, *sign*); SAM 3 finds it and only that changes. The safest with **Qwen**, which moves the rest the most.
- **Only what I painted**: right-click IMAGE → **Open in MaskEditor**, paint, **Save**.
- **Everything new**: the picture as the model made it."""


def references(g, make, gets, x, y):
    """Three of something, for 0, 1 and 2 references: make(k, pictures) → node. The lazy switches run only the one REFERENCES picks."""
    made = [make(k, ("PICTURE", "R1", "R2")[:k + 1]) for k in range(3)]
    one = switch(g, (x, y), "one reference? : two", made[1], made[2], gets["ONE_REF"])
    return switch(g, (x, y + 140), "no reference? : with them", made[0], one, gets["NO_REFS"])


SEES = ["", " + REFERENCE 1", " + REFERENCE 1 and 2"]


def flux_body(g):
    flux3_loaders(g, 0, 0)
    gets = {n: g.get(n, (0, 0)) for n in ("FINAL_INSTRUCTION", "PICTURE", "R1", "R2", "NO_REFS", "ONE_REF", "WIDTH", "HEIGHT", "SEED", "MODEL", "CLIP", "VAE")}
    enc = g.node("CLIPTextEncode", (0, 0), (380, 160), [("text", "")], what="reads the instruction")
    neg = g.node("ConditioningZeroOut", (0, 200), (380, 60), [], what="empty negative prompt")
    g.link(gets["CLIP"], 0, enc, "clip")
    g.link(gets["FINAL_INSTRUCTION"], 0, enc, "text", "STRING")
    g.link(enc, 0, neg, "conditioning")

    def make(k, pics):
        socks = [{"name": "positive", "type": "CONDITIONING"}, {"name": "negative", "type": "CONDITIONING", "shape": 7}, {"name": "vae", "type": "VAE", "shape": 7}]
        socks += [{"name": f"images.image{i}", "type": "IMAGE", "shape": 7, "label": f"image{i}"} for i in range(k + 2)]
        r = g.node("ReferenceMultiLatent", (420, k * 260), (380, 220), [("resolution", "keep resolution")], what="shows it your picture" + SEES[k], sockets=socks)
        g.link(enc, 0, r, "positive")
        g.link(gets["VAE"], 0, r, "vae")
        for i, src in enumerate(pics):
            g.link(gets[src], 0, r, f"images.image{i}")
        return r
    pos = references(g, make, gets, 840, 0)
    lat = g.node("EmptyFlux2LatentImage", (840, 300), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="an empty canvas")
    ks = g.node("KSampler", (1260, 0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", FLUX3_STEPS), ("cfg", 1.0), ("sampler_name", FLUX3_SAMPLER),
                                                   ("scheduler", "simple"), ("denoise", 1.0)], what="draws it with the change")
    dec = g.node("VAEDecode", (1260, 340), (380, 60), [], what="latent → pixels")
    for a, b in (("WIDTH", "width"), ("HEIGHT", "height")):
        g.link(gets[a], 0, lat, b, "INT")
    for a, b in ((gets["MODEL"], "model"), (pos, "positive"), (neg, "negative"), (lat, "latent_image")):
        g.link(a, 0, ks, b)
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["VAE"], 0, dec, "vae")
    return dec


def qwen_body(g):
    """The full model in 25 steps, or with the Turbo LoRA in 8: MODEL picks."""
    first = len(g.nodes)
    qwen21_loaders(g, 0, 0, why="the edit")
    lora = next(n for n in g.nodes[first:] if n["type"] == "LoraLoaderModelOnly")
    unet = next(n for n in g.nodes[first:] if n["type"] == "UNETLoader")
    cache = next(n for n in g.nodes[first:] if n["type"] == "QwenImage21Cache")
    unet["title"] = "Load Diffusion Model - loads Qwen Image 2.1"
    gets = {n: g.get(n, (0, 0)) for n in ("FINAL_INSTRUCTION", "PICTURE", "R1", "R2", "NO_REFS", "ONE_REF", "WIDTH", "HEIGHT", "SEED", "MODEL_INDEX", "QWEN_MODEL", "QWEN_CLIP", "QWEN_VAE")}
    turbo = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", f"a == {TURBO}")], what="is it Turbo?", sockets=MATH1)
    steps = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", f"25 - 17 * (a == {TURBO})")], what="steps: 25, or 8 for Turbo", sockets=MATH1)
    for m in (turbo, steps):
        g.link(gets["MODEL_INDEX"], 0, m, "values.a")
    fast = switch(g, (0, 0), "Turbo? with its LoRA : the full model", lora, unet, turbo, when_slot=2)
    g.rewire(fast, 0, cache, "model")

    def make(k, pics):
        socks = [{"name": "clip", "type": "CLIP"}] + [{"name": f"images.image_{i + 1}", "type": "IMAGE", "shape": 7, "label": f"image_{i + 1}"} for i in range(k + 2)]
        e = g.node("TextEncodeQwenImage21", (420, k * 260), (400, 220), [("prompt", ""), ("negative_prompt", ""), ("resolution", 0)], what="your picture" + SEES[k] + " + the instruction",
                   sockets=socks + [{"name": "vae", "type": "VAE", "shape": 7}])
        g.link(gets["QWEN_CLIP"], 0, e, "clip")
        g.link(gets["QWEN_VAE"], 0, e, "vae")
        g.link(gets["FINAL_INSTRUCTION"], 0, e, "prompt", "STRING")
        for i, src in enumerate(pics):
            g.link(gets[src], 0, e, f"images.image_{i + 1}")
        return e
    pos = references(g, make, gets, 840, 0)
    neg = g.node("ConditioningZeroOut", (840, 300), (380, 60), [], what="empty negative prompt")
    lat = g.node("EmptyLatentImage", (840, 400), (380, 130), [("width", 1024), ("height", 1024), ("batch_size", 1)], what="an empty canvas")
    ks = g.node("KSampler", (1260, 0), (380, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0), ("sampler_name", "euler"),
                                                   ("scheduler", "simple"), ("denoise", 1.0)], what="draws it with the change")
    dec = g.node("VAEDecode", (1260, 340), (380, 60), [], what="latent → pixels")
    rgb = g.node("SplitImageWithAlpha", (1260, 440), (380, 60), [], what="drops the transparency Qwen adds")
    g.link(pos, 0, neg, "conditioning")
    for a, b in (("WIDTH", "width"), ("HEIGHT", "height")):
        g.link(gets[a], 0, lat, b, "INT")
    for a, b in ((gets["QWEN_MODEL"], "model"), (pos, "positive"), (neg, "negative"), (lat, "latent_image")):
        g.link(a, 0, ks, b)
    g.link(gets["SEED"], 0, ks, "seed", "INT")
    g.link(steps, 1, ks, "steps", "INT")
    g.link(ks, 0, dec, "samples")
    g.link(gets["QWEN_VAE"], 0, dec, "vae")
    g.link(dec, 0, rgb, "image")
    return rgb


def ideogram_body(g):
    model_step(g, 0, 0, "①")
    return g.named["EDITED"][0]


def model_group(g, name, body, note):
    first = len(g.nodes)
    keep = dict(g.named)
    out = body(g)
    g.flatten()
    nodes = [n for n in g.nodes[first:] if n["type"] != "MarkdownNote"]
    g.named = keep
    return out, [name, G_WORK, g.prune(nodes, [out]), f"**Runs only with MODEL on *{name}*.** {note}"]


def edit_any(times):
    g = Graph(spread=1.0)
    groups = {
        "Picture and Change": [
            ("IMAGE", "LoadImage", 440, [("image", "edit_bone_beast.jpg"), ("upload", "image")], "the picture to change (paint here, optional)", [("IMAGE", 0), ("MASK", 1)]),
            ("INSTRUCTION", "PrimitiveStringMultiline", 200, [("value", "Bring the beast to life: the skeleton becomes a living dragon with black scales, amber eyes and smoke curling from its jaws, in the same pose")], "what to change, and where", None),
            ("PROMPT_HELPER", "PrimitiveBoolean", 70, [("value", True)], "on = it looks at your picture and writes the full instruction", None),
            ("CHANGE", "CustomCombo", 110, combo([n for n, _ in CHANGE]), "a ready-made change", [("CHANGE", 0), ("CHANGE_INDEX", 1)])],
        "Model and Size": [
            ("MODEL", "CustomCombo", 110, combo([m[0] for m in MODELS]), "which model makes the change", [("MODEL_NAME", 0), ("MODEL_INDEX", 1)]),
            ("OUTPUT_SIZE", "PrimitiveFloat", 70, [("value", 2.0)], "megapixels", [("OUTPUT_MP", 0)]),
            ("SEED", "PrimitiveInt", 100, [("value", 42), ("control_after_generate", "randomize")], "same number = same result", None),
            ("NEW_CANVAS", "PrimitiveBoolean", 70, [("value", False)], "on = another shape than your picture", None),
            ("CANVAS", "ResolutionSelector", 170, [("aspect_ratio", "9:16 (Portrait Widescreen)"), ("megapixels", 2.0), ("multiple", 32)], "the new shape", [("CANVAS_W", 0), ("CANVAS_H", 1)])],
        "Effect and References": [
            ("EFFECT", "CustomCombo", 110, combo([n for n, _ in EFFECT]), "something to add, lit by the scene", [("EFFECT", 0), ("EFFECT_INDEX", 1)]),
            ("REFERENCES", "CustomCombo", 110, combo([n for n, _ in REFERENCES]), "how many, and what for", [("REFERENCES", 0), ("REFERENCES_INDEX", 1)]),
            ("REFERENCE_1", "LoadImage", 380, [("image", "angles_scout.jpg"), ("upload", "image")], "image 2", [("REF_1", 0)]),
            ("REFERENCE_2", "LoadImage", 380, [("image", "pose_sit.png"), ("upload", "image")], "image 3", [("REF_2", 0)])],
        "What May Change": [
            ("KEEP", "CustomCombo", 110, combo(KEEP), "what may change", [("KEEP_NAME", 0), ("KEEP", 1)]),
            ("AREA", "PrimitiveString", 70, [("value", "cloak")], "one word (KEEP: Only the AREA)", None)]}
    controls = {}
    for title, items in groups.items():
        first = len(g.nodes)
        control_panel(g, 0, 0, [(title, "", 100, items)])
        controls[title] = [n for n in g.nodes[first:] if n["type"] not in ("MarkdownNote", "SetNode")]
    g.nodes[:] = [n for n in g.nodes if n["type"] != "MarkdownNote"]
    # Ideogram's text model both writes (with its LoRA) and draws, so its files are loaded once, outside the models' groups
    first = len(g.nodes)
    ideogram_loaders(g, 0, 0)
    loaders = [n for n in g.nodes[first:] if n["type"] != "SetNode"]
    for old, new in (("MODEL", "IDEOGRAM_MODEL"), ("CLIP", "IDEOGRAM_CLIP"), ("VAE", "IDEOGRAM_VAE"), ("HELPER_CLIP", "MAGIC_PROMPT_CLIP")):
        g.named[new] = g.named[old]
    g.flatten()
    find = lambda nodes, word: next(n for n in nodes if word in (n.get("title") or ""))

    def expression(n, text):
        n["widgets_values"][0] = g.api[str(n["id"])]["inputs"]["expression"] = text

    # --- Prepare the pictures
    first = len(g.nodes)
    names = g.named["REFERENCES"]
    g.named["REFERENCES"] = g.named["REFERENCES_INDEX"]
    prepare_step(g, 0, 0, "①")
    nodes = [n for n in step_nodes(g, first) if n["type"] != "MarkdownNote"]
    g.named["REFERENCES"] = names
    expression(find(nodes, "one reference?"), f"a > 0 and a < {TWO}")
    for key, name in (("REF_1", "REFERENCE_1_FULL"), ("REF_2", "REFERENCE_2_FULL"), ("IMAGE", "INPUT"), ("R1", "REFERENCE_1"), ("R2", "REFERENCE_2"),
                      ("NO_REFS", "NO_REFERENCE"), ("ONE_REF", "ONE_REFERENCE")):
        g.set_names[g.named[key][0]["id"], g.named[key][1]] = name
    prepared = {k: (g.named[k][0]["id"], g.named[k][1]) for k in PREPARED}
    seen = picture(g, g.named["SEEN"][0], 0, "What the model sees")
    prepare = nodes

    # --- Write the instruction: the pickers' words, then the model's own writer
    first = len(g.nodes)
    text_node(g, "HELPER_INSTRUCTIONS", helper_text("edit_any_helper"), "HELPER INSTRUCTIONS: what Qwen is told")
    text_node(g, "PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per choice, KEY · Name:: words")
    qwen_loader(g, 0, 0)
    prompt_step(g, 0, 0, pickers=[k for k, _, _ in PICKERS], image="SEEN", canvas=False, prompt="INSTRUCTION", out="FINAL_INSTRUCTION", what_for="the edit", local=magic_prompt_local,
                note="""The words of the three dropdowns (from **PROMPT LIBRARY**) and then your **INSTRUCTION** become one text.

- **PROMPT HELPER on**: a language model looks at the pictures and rewrites it: *Magic Prompt* for Ideogram (it writes the JSON that model was trained on), *Qwen 3.5 9B* for the others.
- **Off**: the words go in as they are and no language model runs.""")
    nodes = step_nodes(g, first)
    final, pick, typed, shown = find(nodes, "Off = your words"), find(nodes, "Qwen or Local"), find(nodes, "your prompt + the picked words"), find(nodes, "the prompt the model gets")
    typed["widgets_values"][0] = g.api[str(typed["id"])]["inputs"]["f_string"] = "{b} {c} {d} {a}"      # the presets first, your words last
    is_ideogram = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", f"a == {IDEOGRAM}")], what="is it Ideogram?", sockets=MATH1)
    g.link(*g.named["MODEL_INDEX"][:2], is_ideogram, "values.a")
    magic, qwen = (next(l[0] for l in g.wires() if l[2] is pick and l[3] == side) for side in ("on_false", "on_true"))
    g.rewire(magic, 0, pick, "on_true")
    g.rewire(qwen, 0, pick, "on_false")
    g.rewire(is_ideogram, 2, pick, "switch")
    pick["title"] = "If/Else Switch - Ideogram? its Magic Prompt : Qwen"
    g.rewire(typed, 0, final, "on_false")
    g.rewire(pick, 0, final, "on_true")
    g.rewire(g.named["PROMPT_HELPER"][0], 0, final, "switch")
    final["title"] = "If/Else Switch - PROMPT HELPER on = written for you, off = your words"
    nodes = g.prune(nodes + [is_ideogram], [shown])
    more, texts, write = sort_out([n for n in nodes if n is not shown])
    loaders += more

    # --- Make the change: a group per model, the switches run only the picked one
    made = [model_group(g, "Ideogram 4.6", ideogram_body, "It reads the instruction and looks at the pictures (*Reference Multi Latent*: one each for 0, 1 and 2 references), then draws in 12 steps on its own schedule."),
            model_group(g, "FLUX 3 Klein", flux_body, f"It starts from noise with your picture beside it as a reference, {FLUX3_STEPS} steps. One *Reference Multi Latent* each for 0, 1 and 2 references."),
            model_group(g, "Qwen Image 2.1", qwen_body, "Its text model sees the pictures and the instruction together. 25 steps, or 8 with the **Turbo** LoRA: MODEL picks.")]
    last, make = made[0][0], []
    for i, (out, _) in enumerate(made[1:], 1):
        is_it = g.node("ComfyMathExpression", (420, i * 200), (360, 110), [("expression", f"a == {i}" if i < QWEN else f"a >= {QWEN}")], what=f"is it {MODELS[i][0]}?", sockets=MATH1)
        g.link(*g.named["MODEL_INDEX"][:2], is_it, "values.a")
        last = switch(g, (840, i * 200), f"{MODELS[i][0]}, or the one before", out, last, is_it, when_slot=2)
        make += [is_it, last]
    g.named["EDITED"] = (last, 0, "IMAGE")
    g.set_names[last["id"], 0] = "EDITED"
    raw = picture(g, last, 0, "As the model made it")

    # --- Keep the rest: Snapback, SAM's area or the painting
    first = len(g.nodes)
    grow = value(g, "PrimitiveInt", "GROW", 24, "GROW: pixels the area grows past its outline")
    sam = g.node("CheckpointLoaderSimple", (0, 0), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1, finds the AREA",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    g.named["SAM_MODEL"], g.named["SAM_CLIP"] = (sam, 0, "MODEL"), (sam, 1, "CLIP")
    keep_step(g, 0, 0, "①")
    done = g.named["FINAL_IMAGE"][0]
    nodes = step_nodes(g, first)
    for n in [n for n in nodes if n["type"] == "MarkdownNote"]:
        g.nodes.remove(n)
        nodes.remove(n)
    whole = " or ".join(f"b == {i}" for i in WHOLE)
    is_raw = g.node("ComfyMathExpression", (0, 0), (360, 120), [("expression", f"a == 3 or e > 0 or (a == 0 and (c > 0 or d == {POSED} or d == {LIGHT} or {whole}))")],
                    what="Everything new, or a change of the whole picture?", sockets=math_sockets(5))
    for name, v in zip("abcde", ("KEEP", "CHANGE_INDEX", "EFFECT_INDEX", "REFERENCES_INDEX", "NEW_CANVAS")):
        g.link(*g.named[v][:2], is_raw, f"values.{name}")
    g.rewire(is_raw, 2, done, "switch")
    is_mask = g.node("ComfyMathExpression", (0, 0), (360, 110), [("expression", "a == 1 or a == 2")], what="is there an area?", sockets=MATH1)
    g.link(*g.named["KEEP"][:2], is_mask, "values.a")
    white = g.node("MaskToImage", (0, 0), (380, 60), [], what="the area, white")
    g.link(next(n for n in nodes if n["type"] == "GrowMask"), 0, white, "mask")
    view = switch(g, (0, 0), "an area? white : your picture", white, g.named["PICTURE"][0], is_mask, when_slot=2)
    nodes = g.prune(nodes + [is_raw, is_mask, white, view], [done, view])
    area = picture(g, view, 0, "The area that may change · white")
    g.set_names.pop((done["id"], 0), None)
    more, _, keep = sort_out([n for n in nodes if n is not grow])
    loaders += more
    controls["What May Change"].append(grow)

    first = len(g.nodes)
    result_step(g, 0, 0, "①")
    result = [n for n in step_nodes(g, first) if n["type"] != "MarkdownNote"]
    g.nodes[:] = [n for n in g.nodes if n["type"] != "MarkdownNote"]

    g.note((0, 0), (640, 1900), START + "\n\n**License:** each model has its own (see **Which model**); SAM License (SAM 3.1); Apache 2.0 (Qwen 3.5)." + SAVE_AS, title="START HERE")
    which = "### Which model\n| MODEL | Good at | Time | Licence |\n|---|---|---|---|\n" + "\n".join(f"| **{n}** | {good} | {times[n]} | {lic} |" for n, good, lic in MODELS) + """

Times are for a first run at 2 MP on the RTX 3090, loading and the prompt helper included. All must be on disk: ComfyUI checks every file name before it starts.

### Size and seed
**OUTPUT SIZE**: 2 megapixels ≈ 1920 × 1080. **1** is quicker. **SEED**: *randomize* = another try each Run.

**NEW CANVAS** on: the result gets the **CANVAS** shape, for a poster or a vertical version."""
    said = {"Picture and Change": NOTE_CHANGE, "Model and Size": which, "Effect and References": NOTE_EXTRA, "What May Change": NOTE_KEEP}
    plan = [["Load the models", G_LOAD, loaders, "**Ideogram's files**: nothing to change. Its text model both writes the instruction and reads it, so it is loaded once, here. Next to them **Qwen** (the prompt helper) and **SAM 3** (finds the AREA). The other models' files are in their own groups, and load only when you pick them."]]
    plan += [[f"Control · {t}", G_CONTROL, controls[t], said[t]] for t in groups]
    plan += [[TEXTS, G_CONTROL, texts, "What the helper is told, and the words behind the three dropdowns. **Edit them to make them yours**: each line is `NAME · Choice:: words`. Add a line, then type its Choice into the empty option of that dropdown."]]
    plan += [["Prepare the pictures", G_WORK, [*prepare, seen], "**What the model sees**: your picture, and the references next to it if you use any. Is the right one there?"],
             ["Write the instruction", G_WORK, [*write, shown], "**The text the model gets.** If the wrong thing changed, look here first: is it in the text?"],
             *[m for _, m in made],
             ["Make the change", G_WORK, [*make, raw], "The *If/Else Switch* nodes follow **MODEL**: they ask only the picked group for a picture, so the others never load.\n\n**The picture straight from the model.** Didn't do what you asked? Change the SEED, the words or the MODEL."],
             ["Keep the rest", G_WORK, [*keep, area], KEEP_SAID + "\n\n**Your own pixels come back** outside the change.\n\n*The area that may change* is white with KEEP on *Only the AREA* or *Only what I painted*; otherwise it shows your picture. All black: SAM didn't find your word, try a simpler one. **GROW**: more pixels around the area."],
             ["Look at it", G_LOOK, result, "Your picture with the change, and **before and after** (drag the line)."]]
    names = {}
    for k, name in PREPARED.items():
        names[prepared[k]] = name
    names.update({(out["id"], 0): f"IMG-{name}" for name, (out, _) in zip([m[1][0] for m in made], made)})
    names.update({(last["id"], 0): "IMG-Edited", (done["id"], 0): "IMG-Final", (view["id"], 0): "IMG-Area"})
    for key, name in g.set_names.items():
        t = next((n["outputs"][key[1]]["type"] for n in g.nodes if n["id"] == key[0]), None)
        if t:
            names.setdefault(key, _pretty(name, t))
    save = next(n for n in result if n["type"] == "SaveImage")
    return restyle(g, FOLDER, names=names, saves={save["id"]: "edit"}, plan=plan, note_h=560)


PREPARED = {"PICTURE": "IMG-Picture", "R1": "IMG-Reference 1", "R2": "IMG-Reference 2", "SEEN": "IMG-Side by Side", "NO_REFS": "No Reference", "ONE_REF": "One Reference",
            "WIDTH": "Width", "HEIGHT": "Height"}
KEEP_SAID = """A model redraws every pixel, so a little of everything drifts. *Snapback* puts your own pixels back:
- **Automatic**: wherever the edit changed nothing (a difference under 15 of 255). The maths node knows the changes of the whole picture (night, rain, a style, an effect, a new canvas) and leaves those alone.
- **Only the AREA**: *SAM 3 Detect* finds your word; **Only what I painted**: your mask. Both grow by **GROW** pixels.

The switches run only the path you picked: SAM doesn't load otherwise."""
TIMES = {"Ideogram 4.6": "65 s", "FLUX 3 Klein": "65 s", "Qwen Image 2.1": "85 s", "Qwen Image 2.1 Turbo": "35 s"}


def build():
    return [(FILE, edit_any(TIMES))]
