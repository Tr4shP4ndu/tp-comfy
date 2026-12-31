"""6-mattes/green-screen, second file: CorridorKey 2.0 (Corridor Digital's green and blue screen model) through
marawan206's ComfyUI-CorridorKey2.0, with BiRefNet as an optional guide."""
from blocks import body_step, house_workflow, models_hood
from specs.mattes import GREEN_BG, GREEN_CLIP, green_frames, green_result, matte_birefnet
from wf import WORKFLOWS


def loaders(g, x, y):
    ck = g.node("CorridorKey2ModelLoader", (x, y), (440, 130), [("weights", "corridorkey_v2.safetensors"), ("auto_download", True),
                ("keep_on_gpu", False), ("vram_reserve_gb", 0.5)], what="loads CorridorKey 2.0 (first run: downloads 5 GB)")
    bir = matte_birefnet(g, x, y + 190, "loads BiRefNet matting (only for GUIDE)")
    return [ck, bir, g.set_("CORRIDORKEY", ck, 0, (x + 470, y + 10)), g.set_("MATTING_MODEL", bir, 0, (x + 470, y + 200))]


def keyer(g, pos, what):
    return g.node("CorridorKey2Advanced", pos, (400, 460), [
        ("hint_mode", "auto"), ("hint_frames", ""), ("propagate_backward", True), ("hint_quality", 0.75), ("carry_hint", True),
        ("carry_hint_quality", 0.95), ("invert_hint", False), ("hint_grow_px", 0.0), ("hint_blur_px", 0.0), ("temporal_window", "auto"),
        ("hann_chunk", 16), ("hann_stride", 8), ("low_vram", "auto"), ("vram_budget_gb", 0.0), ("input_colorspace", "sRGB"),
        ("linear_brightness", 1.0), ("linear_contrast", 1.0), ("contrast_pivot", 0.18), ("output_colorspace", "sRGB"),
        ("process_scale", 1.0), ("stage2_batch", 1)], what=what)


def key_body(g, x, y, gets):
    alone = keyer(g, (x, y), "CorridorKey decides what the subject is")
    rb = g.node("RemoveBackground", (x, y + 520), (400, 70), [], what="BiRefNet: a rough subject, every frame")
    guided = keyer(g, (x, y + 640), "CorridorKey, guided by BiRefNet")
    fg = g.node("ComfySwitchNode", (x + 450, y), (340, 100), [("switch", False)], what="GUIDE? the subject's colour")
    al = g.node("ComfySwitchNode", (x + 450, y + 160), (340, 100), [("switch", False)], what="GUIDE? the matte")
    for k in (alone, guided):
        g.link(gets["CORRIDORKEY"], 0, k, "model")
        g.link(gets["FRAMES"], 0, k, "images")
    g.link(gets["MATTING_MODEL"], 0, rb, "bg_removal_model")
    g.link(gets["FRAMES"], 0, rb, "image")
    g.link(rb, 0, guided, "alpha_hint")
    for sw, slot in ((fg, 0), (al, 1)):
        g.link(alone, slot, sw, "on_false")
        g.link(guided, slot, sw, "on_true")
        g.link(gets["GUIDE"], 0, sw, "switch", "BOOLEAN")
    return [alone, rb, guided, fg, al, g.set_("RAW_SUBJECT", fg, 0, (x + 450, y + 310)), g.set_("MATTE", al, 0, (x + 450, y + 360))]


def comp_body(g, x, y, gets):
    spill = [g.node("CorridorKey2Despill", (x, y + i * 220), (360, 160), [("screen", c), ("method", "average"), ("strength", 0.5), ("redistribute", True)],
                    what=f"takes out {c} spill") for i, c in enumerate(("green", "blue"))]
    pick = g.node("ComfySwitchNode", (x, y + 440), (360, 100), [("switch", False)], what="BLUE SCREEN? blue : green")
    for i, s in enumerate(spill):
        g.link(gets["RAW_SUBJECT"], 0, s, "image")
        g.link(gets["DESPILL"], 0, s, "strength", "FLOAT")
        g.link(s, 0, pick, ("on_false", "on_true")[i])
    g.link(gets["BLUE_SCREEN"], 0, pick, "switch", "BOOLEAN")
    comps = []
    for i, (mode, what) in enumerate((("image", "over BACKGROUND, in linear light"), ("solid", "over red, to check"))):
        c = g.node("CorridorKey2Composite", (x + 410, y + i * 330), (360, 270), [("background_mode", mode), ("solid_color", "#BF0D0D"),
                   ("light_wrap_size", 16.0), ("light_wrap_intensity", 0.0), ("premultiply", False), ("colorspace", "sRGB")], what=what)
        g.link(pick, 0, c, "foreground")
        g.link(gets["MATTE"], 0, c, "alpha")
        comps.append(c)
    g.link(gets["NEW_BG"], 0, comps[0], "background")
    m = g.node("MaskToImage", (x + 410, y + 680), (360, 50), [], what="the matte as images")
    g.link(gets["MATTE"], 0, m, "mask")
    out = [*spill, pick, *comps, m]
    for i, (src, name, what) in enumerate(((comps[0], "COMP_VIDEO", "comp video"), (comps[1], "CHECK_VIDEO", "check video"), (m, "MATTE_VIDEO", "matte video"))):
        v = g.node("CreateVideo", (x + 820, y + i * 160), (340, 100), [("fps", 24.0)], what=what)
        g.link(src, 0, v, "images")
        g.link(gets["FPS"], 0, v, "fps", "FLOAT")
        out += [v, g.set_(name, v, 0, (x + 820, y + 500 + i * 50))]
    return out + [g.set_("MATTE_IMAGES", m, 0, (x + 820, y + 650)), g.set_("CUTOUT", comps[0], 1, (x + 820, y + 700))]


def corridorkey():
    rows = [("Your shot", """**VIDEO**: something filmed on a green or blue screen. Every frame is held in memory: 8 s at 2K (192 frames) used 58 GB of RAM, so cut longer shots into pieces.

**BLUE SCREEN**: on for a blue screen. It only changes which colour is taken out of the edges: the key itself handles both.""", 580,
             [("VIDEO", "LoadVideo", 420, [("file", GREEN_CLIP), ("upload", "image")], "the green screen shot", None),
              ("BLUE_SCREEN", "PrimitiveBoolean", 70, [("value", False)], "off = green, on = blue", None)]),
            ("The new background", """**BACKGROUND**: a still to put behind (scaled and cropped to fill). It is only for the comp video: the matte and the cut-out don't depend on it.""", 420,
             [("BACKGROUND", "LoadImage", 400, [("image", GREEN_BG), ("upload", "image")], "what goes behind", None)]),
            ("The key", """**GUIDE** off: CorridorKey decides what the subject is. Turn it on if it keeps something it shouldn't (a stand, tracking marks) or drops part of the subject: BiRefNet then shows it roughly where the subject is.

**DESPILL**: green or blue tint left on the edges → up. Clothes going grey → down. Changing it doesn't run the key again.""", 400,
             [("GUIDE", "PrimitiveBoolean", 70, [("value", False)], "off = CorridorKey alone, on = BiRefNet points at the subject", None),
              ("DESPILL", "PrimitiveFloat", 90, [("value", 0.5)], "0 = off, 0.5 = Corridor's default, 1 = all", None)])]
    steps = [
        body_step("Frames", "The video becomes a batch of frames, and BACKGROUND is fitted to their size.", ("VIDEO", "BACKGROUND"), green_frames, w=630),
        body_step("Key (CorridorKey 2.0)", """**CorridorKey 2.0** looks at many frames together and works out two things for every pixel: how solid it is, and **its true colour without the screen**, even in half-transparent hair and motion blur. *temporal_window: auto* takes as many frames at once as fit on the GPU.""",
                  ("FRAMES", "CORRIDORKEY", "MATTING_MODEL", "GUIDE"), key_body),
        body_step("Despill and comp", """What's left of the screen's colour is taken out, then the subject goes over your **BACKGROUND** and over **red**, blended in linear light.""",
                  ("RAW_SUBJECT", "MATTE", "NEW_BG", "BLUE_SCREEN", "DESPILL", "FPS"), comp_body),
        lambda g, x, y, num: green_result(g, x, y, num, out="corridorkey"),
    ]
    return house_workflow(
        rows, models_hood(loaders), steps,
        """# Green screen · CorridorKey 2.0

A shot on a green or blue screen becomes a **matte**, a despilled **cut-out** and a **comp** over your background, with Corridor Digital's keying model.

**Green screen (key + BiRefNet)**, the other file here, does the same with two small shaders and dials you can turn. On our test, a fast hair whip, CorridorKey was clearly better: softer strands, and blue light in the hair stayed blue. Start here; use the other one when you want to steer the key by hand.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, BACKGROUND, GUIDE, DESPILL.
2. **① Frames → ② Key → ③ Despill and comp → ④ Result** (`output/corridorkey/`).""",
        next_note="""## Next →

- **Lens and film look** on the comp: **7-finish/lens-film-finish**.
- **Add smoke, fire, dust**: **6-mattes/elements**.

In Nuke: the cut-out PNGs are **unpremultiplied** (Read → Premult → Merge). The matte sequence is 16-bit: shuffle its red channel into alpha.""",
        built="""## How this was built

The nodes are **ComfyUI-CorridorKey2.0** by marawan206, an unofficial wrapper around Corridor's own code. We use its *Advanced* keyer because despill and comp are then separate nodes, quick to change.

**Tested** on 8 s of 2K hair whip with an uneven screen and tracking marks: 3 minutes and 21 GB of VRAM on an RTX 3090. GUIDE made almost no difference there: the marks were gone without it.

**EXR plates**: replace VIDEO with *CorridorKey 2.0 Load Image Sequence* and set the keyer's *input_colorspace* to linear.""",
        license_="Corridor Key Licence: free, also for paid work; don't sell the tool or offer it as a paid service; companies above $20M a year need plugin seats. MIT (BiRefNet matting).")


def build():
    return [(WORKFLOWS / "6-mattes/green-screen/Green screen (CorridorKey 2.0).json", corridorkey())]
