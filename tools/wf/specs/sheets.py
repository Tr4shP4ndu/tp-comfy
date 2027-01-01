"""5-sheets, in the house layout: character and environment sheets, every panel a camera angle and/or an instruction on
Qwen Edit 2511 + the Multiple Angles LoRA (the 2-edit/angles machinery, once per panel)."""
from blocks import G_FLOW, flow_note, house_workflow, models_hood
from specs.edit import angles_loaders, angles_prepare_step, edit_plus
from wf import G_RESULT, WORKFLOWS

COL = 400


def panels_step(spec):
    """One column per panel: camera (+ its instruction) → encode with the subject → 4 steps → decode → label."""
    def step(g, x, y, num):
        y0 = y + 270
        nv = len(spec["variants"])
        gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
                enumerate(["SCALED", "START_LATENT", "NEGATIVE", "SEED", "ANGLES_MODEL", "CLIP", "VAE"] + [f"VARIANT_{i + 1}" for i in range(nv)])}
        members = list(gets.values())
        for i, panel in enumerate(spec["panels"]):
            cx = x + 270 + i * COL
            lab_ = panel["label"]
            cam = g.node("CameraAngle", (cx, y0), (360, 160), [("horizontal_angle", panel["h"]), ("vertical_angle", panel.get("v", 0)),
                                                               ("zoom", panel.get("zoom", 5.0)), ("view", "")], what=f"{lab_}: the camera")
            join = g.node("StringConcatenate", (cx, y0 + 200), (360, 150), [("string_a", ""), ("string_b", panel.get("text", "")), ("delimiter", ". ")],
                          what=f"{lab_}: camera + instruction")
            pos = edit_plus(g, (cx, y0 + 390), f"{lab_}: encode with the subject")
            pos_m = g.node("FluxKontextMultiReferenceLatentMethod", (cx, y0 + 600), (360, 80), [("reference_latents_method", "index_timestep_zero")],
                           what="how to treat the reference")
            ks = g.node("KSampler", (cx, y0 + 720), (360, 300), [("seed", 7), ("control_after_generate", "fixed"), ("steps", 4), ("cfg", 1.0),
                                                                 ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)],
                        what=f"{lab_}: 4 steps")
            dec = g.node("VAEDecode", (cx, y0 + 1060), (360, 60), [], what="latent → pixels")
            lab = g.node("AddLabel", (cx, y0 + 1160), (360, 300), [("text_x", 16), ("text_y", 10), ("height", 56), ("font_size", 36), ("font_color", "white"),
                                                                   ("label_color", "#111111"), ("font", "TTNorms-Black.otf"), ("text", lab_),
                                                                   ("direction", "down")], what=f"{lab_}: the caption")
            g.link(cam, 1, join, "string_a", "STRING")
            if "variant" in panel:
                g.link(gets[f"VARIANT_{panel['variant'] + 1}"], 0, join, "string_b", "STRING")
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
            g.link(dec, 0, lab, "image")
            members += [cam, join, pos, pos_m, ks, dec, lab, g.set_(f"PANEL_{i + 1}", lab, 0, (cx, y0 + 1500))]
        note = flow_note(g, x, y, 270 + len(spec["panels"]) * COL - 40, f"""One column per panel ({len(spec['panels'])} panels): *Camera Angle* gives the view in words (horizontal, vertical, zoom), joined with the panel's instruction (an expression, a mood); *Text Encode Qwen Image Edit Plus* reads it with your subject; **4 steps** with the Lightning LoRA; *Add Label* writes the caption. All panels share one **SEED**, so the light and the style stay consistent.""")
        members.insert(0, note)
        g.group(f"{num} Draw the panels", members, G_FLOW)
        return members
    return step


def layout_step(spec):
    def step(g, x, y, num):
        y0 = y + 270
        n = len(spec["panels"])
        gets = [g.get(f"PANEL_{i + 1}", (x, y0 + i * 50)) for i in range(n)] + [g.get("NAME", (x, y0 + n * 50))]
        bx = x + 270
        members = list(gets)
        rows = []
        for r in range(0, n, 4):
            prev = gets[r]
            for k, nxt in enumerate(gets[r + 1:min(r + 4, n)]):
                st = g.node("ImageStitch", (bx + (r // 4) * 380, y0 + k * 200), (340, 170),
                            [("direction", "right"), ("match_image_size", True), ("spacing_width", 12), ("spacing_color", "white")],
                            what=f"row {r // 4 + 1}: panel {r + k + 2} on the right")
                g.link(prev, 0, st, "image1")
                g.link(nxt, 0, st, "image2")
                members.append(st)
                prev = st
            rows.append(prev)
        cx = bx + len(rows) * 380
        sheet = rows[0]
        for k, row in enumerate(rows[1:]):
            st = g.node("ImageStitch", (cx, y0 + k * 200), (340, 170), [("direction", "down"), ("match_image_size", True), ("spacing_width", 12),
                                                                        ("spacing_color", "white")], what="stacks the rows")
            g.link(sheet, 0, st, "image1")
            g.link(row, 0, st, "image2")
            members.append(st)
            sheet = st
        title = g.node("AddLabel", (cx, y0 + 240), (340, 300), [("text_x", 24), ("text_y", 18), ("height", 110), ("font_size", 72), ("font_color", "white"),
                                                                 ("label_color", "#111111"), ("font", "TTNorms-Black.otf"), ("text", spec["name"]),
                                                                 ("direction", "up")], what="the NAME on top")
        g.link(sheet, 0, title, "image")
        g.link(gets[-1], 0, title, "text", "STRING")
        note = flow_note(g, x, y, cx + 340 - x, "*Stitch Images* puts four panels in a row and stacks the rows; *Add Label* writes the **NAME** across the top.")
        members = [note] + members + [title, g.set_("SHEET", title, 0, (cx, y0 + 580))]
        g.group(f"{num} Lay out the sheet", members, G_FLOW)
        return members
    return step


def sheet_result(prefix):
    def step(g, x, y, num):
        gs = g.get("SHEET", (x, 0))
        save = g.node("SaveImage", (x + 270, 0), (1300, 1000), [("filename_prefix", prefix)], what="saved to output/sheets/")
        g.link(gs, 0, save, "images")
        g.group(f"{num} Result", [gs, save], G_RESULT)
        return [gs, save]
    return step


def sheet_workflow(spec):
    rows = [("Your subject", spec["subject_note"], 640,
             [(spec["subject_key"], "LoadImage", 440, [("image", spec["asset"]), ("upload", "image")], spec["subject_what"], [("IMAGE", 0)]),
              ("NAME", "PrimitiveStringMultiline", 90, [("value", spec["name"])], "the title on the sheet", None)]),
            (spec["variants_title"], spec["variants_note"], 620,
             [(f"{spec['variant_key']}_{i + 1}", "PrimitiveStringMultiline", 110, [("value", d)], what, [(f"VARIANT_{i + 1}", 0)])
              for i, (d, what) in enumerate(spec["variants"])]
             + [("SEED", "PrimitiveInt", 100, [("value", spec["seed"]), ("control_after_generate", "randomize")], "one seed for the whole sheet", None)])]
    return house_workflow(rows, models_hood(angles_loaders), [angles_prepare_step, panels_step(spec), layout_step(spec), sheet_result(spec["prefix"])],
                          spec["start_note"], next_note=spec["next_note"], built=spec["built_note"],
                          license_="Apache 2.0 (Qwen Image Edit 2511, its Lightning and Multiple-Angles LoRAs).")


# seen from behind, the model otherwise makes up the head: a bald character got a hair bun
BACK = "The same person from behind: exactly the same hair as from the front, or the same bald head, the same headwear and costume"

CHARACTER = {
    "asset": "sheet_oracle.jpg", "name": "THE BONE ORACLE", "seed": 42, "prefix": "sheets/character", "subject_key": "CHARACTER",
    "subject_what": "one picture of the character, full body",
    "start_note": """# Character sheet · Qwen Edit 2511 + Multiple Angles

One picture of a character in, a **model sheet** out: front, right, back and left views, a close-up and three expressions, labelled, with the name on top. The reference that keeps a character the same across stills, shots and video: costume continuity, casting decks, previs.

The example is the **Bone Oracle**, seer of a world of knights and dragon bones, made in **1-create/cinematic** with FLUX 3 Klein. A second one is in the folder: pick `sheet_hunter.jpg` for the **Dragon Hunter**.

## Read it left to right
1. **CONTROL PANEL**: the CHARACTER picture and NAME, three EXPRESSIONS, SEED.
2. **① Prepare the subject** → **② Draw the panels** (8 panels × 4 steps, about 80 s) → **③ Lay out the sheet** → **④ Result** (`output/sheets/`).

A panel came out wrong? Run again with another SEED, or fix that view in **2-edit/angles**.""",
    "subject_note": """**CHARACTER**: full body, standing, facing roughly forward, the face well lit; a plain background works best, light or dark. Make one in **1-create/cinematic** (*full body from head to boots, facing the camera, dark smooth backdrop with nothing else in it*), **1-create/anime**, or use a photo.

**NAME**: the title across the top of the sheet.""",
    "variants_title": "Expressions",
    "variant_key": "EXPRESSION",
    "variants_note": """**Three expressions** for the close-up panels, a few words each: *suspicious, eyes narrowed*, *a faint tired half-smile*, *shocked, eyes wide*, *grieving, eyes wet*, *laughing*, *thinking, looking away*. Magic works too: *amber smoke drifting from her eyes*.

**SEED**: one seed for the whole sheet; change it for a new take of every panel.""",
    "variants": [("She looks furious, teeth bared, brows drawn together", "close-up expression 1"), ("She gives a cold, knowing smile", "close-up expression 2"),
                 ("She is in a trance, eyes rolled up and mouth open, glowing amber smoke drifting from her eyes", "close-up expression 3")],
    "panels": [{"label": "FRONT", "h": 0}, {"label": "RIGHT", "h": 90}, {"label": "BACK", "h": 180, "text": BACK}, {"label": "LEFT", "h": 270},
               {"label": "CLOSE-UP", "h": 0, "zoom": 9.0, "text": "Head and shoulders, neutral expression"},
               {"label": "EXPRESSION 1", "h": 0, "zoom": 9.0, "variant": 0}, {"label": "EXPRESSION 2", "h": 0, "zoom": 9.0, "variant": 1},
               {"label": "EXPRESSION 3", "h": 0, "zoom": 9.0, "variant": 2}],
    "built_note": """## How this was built

The machinery of **2-edit/angles**, generalised: a list of panels, each a camera (*Camera Angle*: horizontal, vertical, zoom) plus an optional instruction. Close-ups are **zoom 9**; expressions are a close-up plus *She …*. The BACK panel is told to keep the same hair (or bald head) and costume: with the camera alone the model makes them up. **Add Label** and **Stitch Images** do the layout, so the whole sheet comes out of one run.

**Try this**: change an expression; an anime character from **1-create/anime** as the subject; zoom 7 for half-body expression panels.""",
    "next_note": """## Next →

- **Put her in a new scene**: **9-shots** (the sheet + a place), or **2-edit/edit** with *USE REFERENCE IMAGE*.
- **Animate a panel**: **4-video**.
- **A location for her**: **5-sheets/environment-sheet**.""",
}

ENVIRONMENT = {
    "asset": "sheet_dragon_forge.jpg", "name": "THE DRAGON FORGE", "seed": 7, "prefix": "sheets/environment", "subject_key": "ENVIRONMENT",
    "subject_what": "one wide picture of the place",
    "start_note": """# Environment sheet · Qwen Edit 2511 + Multiple Angles

One picture of a place in, a **location sheet** out: the original view, the reverse angle, both sides, a top-down view and three moods, labelled. For location scouting, set design, shot planning and keeping a location consistent.

The example is the **Dragon Forge**, built inside the ribcage of a dead dragon, made in **1-create/cinematic** with FLUX 3 Klein. A second one is in the folder: pick `sheet_dragon_harbour.jpg` for **Dragon's Rest**, a harbour town in a dragon's skeleton.

## Read it left to right
1. **CONTROL PANEL**: the ENVIRONMENT picture and NAME, three MOODS, SEED.
2. **① Prepare the subject** → **② Draw the panels** (about 70 s) → **③ Lay out the sheet** → **④ Result** (`output/sheets/`).

Unseen parts of the place (behind the camera) are invented in the same style: check the reverse angle against your idea of the space. Interiors turn best; one big object seen from outside may only come back mirrored.""",
    "subject_note": """**ENVIRONMENT**: a wide establishing view, interior or exterior, without people if possible. Make one in **1-create/cinematic** (*SHOT Interior*, *…, empty of people*), or use a photo or concept art.

**NAME**: the title across the top of the sheet.""",
    "variants_title": "Moods",
    "variant_key": "MOOD",
    "variants_note": """**Three moods** for the last row of the sheet, written as edits: *Under attack at night, the houses burning*, *Golden sunrise after a blizzard*, *A violent storm, lightning*, *Half buried in sand*, *Abandoned for centuries*, *Lit only by candles*.

**SEED**: one for the whole sheet.""",
    "variants": [("The fires have gone out: the channels hold cold black slag, everything covered in frost and snow, pale blue moonlight", "mood 1, written as an edit"),
                 ("Early morning: warm golden sunbeams fall between the ribs through dust, the furnace barely glowing", "mood 2"),
                 ("Abandoned for centuries: green moss, ferns and hanging vines over the ribs and the anvils, clear water in the channels", "mood 3")],
    "panels": [{"label": "ESTABLISHING", "h": 0, "zoom": 3.0, "text": "Keep the same view"}, {"label": "REVERSE", "h": 180, "zoom": 3.0},
               {"label": "LEFT", "h": 270, "zoom": 3.0}, {"label": "RIGHT", "h": 90, "zoom": 3.0},
               {"label": "TOP-DOWN", "h": 0, "v": 60, "zoom": 2.0}, {"label": "MOOD 1", "h": 0, "zoom": 3.0, "variant": 0},
               {"label": "MOOD 2", "h": 0, "zoom": 3.0, "variant": 1}, {"label": "MOOD 3", "h": 0, "zoom": 3.0, "variant": 2}],
    "built_note": """## How this was built

The same panel machinery as the character sheet, with scene cameras: **zoom 3** (wide), **horizontal 180** for the reverse angle, **vertical 60** for top-down. The mood panels are the original view plus an edit instruction.

**Try this**: a MOOD of *as a miniature set on a model-maker's table*; vertical 30 for a high angle; your own concept art as the subject.""",
    "next_note": """## Next →

- **Put a character in it**: **9-shots** (a panel as the PLACE: the REVERSE panel gives the reverse shot).
- **Animate a view**: **4-video** (a slow push-in on the establishing view).
- **Passes of a view** for VFX set-up: **3-passes/passes**.""",
}


def build():
    return [(WORKFLOWS / "5-sheets/character-sheet/Character sheet (Qwen Edit 2511).json", sheet_workflow(CHARACTER)),
            (WORKFLOWS / "5-sheets/environment-sheet/Environment sheet (Qwen Edit 2511).json", sheet_workflow(ENVIRONMENT))]
