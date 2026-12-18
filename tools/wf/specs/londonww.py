"""LondonWW: a lookdev pipeline for one shot. A 4-second plate of London (street or drone) → its first frame restyled as
WW2 / Blitz damage (Qwen Image 2.1 Edit) → a 4-second video that keeps the plate's camera move (LTX-2.5 + the Union
Control IC-LoRA, guided by the plate's Depth Pro 2 depth).

Three workflows, one model family each, run one after the other so the GPU only ever holds one of them.
"""
import json

from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
STR2 = [{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "shape": 7, "label": "b"},
        {"name": "values.c", "type": "*", "label": "c"}]
FOLDER = WORKFLOWS / "LondonWW"
PLATE_CLIP, PLATE_FIRST, PLATE_LAST = "londonww_plate.mp4", "londonww_first.jpg", "londonww_last.jpg"
LOOK_IMAGE, END_IMAGE, DEPTH_CLIP = "londonww_look.jpg", "londonww_end.jpg", "londonww_depth.mp4"
FPS = 24
LTX = "Lightricks/LTX-2.5"
LTX_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
LTX_LICENSE = "LTX-2.x Community License (LTX-2.5, Union Control IC-LoRA): free commercial use under $10M yearly revenue."

PIPELINE = """## The three steps
1. **1-prep-plate** (Depth Pro 2): 4 s of your footage at 24 fps, its depth video, first and last frame.
2. **2-ww2-look** (Qwen Image 2.1 Edit): the first frame as wartime London, a few variations (optionally a last frame too).
3. **3-plate-to-video** (LTX-2.5 + Union Control): the chosen look + the depth video → 4 s that move like the plate (the default and the most stable).
   Or **3b-plate-to-video-h3** (MiniMax H3): the same with another model.
   Or **3c-plate-to-video-matched-end**: step 3 run twice, so the last second is held on an end frame that matches your look.

Optional, with **NKD VFX Tools**: **2b-touch-up-look** (a poster or sign on a wall, a new light, before step 3) and **4-lens-finish** (focus and a real lens on the finished take).

Each step loads one model family, so run them one after the other. Everything is filed by **SHOT** (the same name in every step): `output/londonww/SHOT/plate/`, `…/SHOT/looks/`, and one folder per take, `…/SHOT/LOOK/TAKE/`."""


SEEDVR2 = "Comfy-Org/SeedVR2"
SHARPEN_NOTE = """

**SHARPEN LOOK** (on): SeedVR2 redraws the look at 2× with real detail (about 8 s) before it is animated. Step 2's looks are ~1376 px wide, and a camera push magnifies them: without this, rubble and brickwork smudge."""


def start_look_controls(g, note_text):
    """① Start look with the SHARPEN LOOK switch (same in steps 3 and 3b)."""
    n1 = g.note((0, 0), (400, 480), note_text + SHARPEN_NOTE, title="Start look")
    look = g.node("LoadImage", (CX, 0), (520, 320), [("image", LOOK_IMAGE), ("upload", "image")], title="START LOOK", style=USER)
    sharp = g.node("PrimitiveBoolean", (CX, 360), (520, 70), [("value", True)], title="SHARPEN LOOK (SeedVR2)", style=USER)
    sets = [g.set_("LOOK", look, 0, (CX, 470)), g.set_("SHARPEN", sharp, 0, (CX + 260, 470))]
    g.group("① Start look", [n1, look, sharp] + sets, G_STEP)


def sharpen_group(g, x0, y0, items=(("LOOK", "LOOK_S", "Start look"), ("END", "END_S", "End look")),
                  title="Sharpen the look · SeedVR2 7B, 2× (SHARPEN LOOK)", share=False, reuse=False):
    """LOOK and END → SeedVR2 7B at 2× (one step, colours matched) → LOOK_S / END_S. Lazy switches: nothing runs when SHARPEN is off,
    and the end look's branch only runs when the end look is used. share = also Set the loaders (SVR_UNET / SVR_VAE); reuse = Get them
    instead of loading SeedVR2 a second time."""
    gets = [g.get(n, (x0, y0 + i * 50)) for i, n in enumerate([it[0] for it in items] + ["SHARPEN"])]
    if reuse:
        unet, vae = g.get("SVR_UNET", (x0 + 260, y0)), g.get("SVR_VAE", (x0 + 260, y0 + 50))
        nodes = gets + [unet, vae]
    else:
        unet = g.node("UNETLoader", (x0 + 260, y0), (380, 90), [("unet_name", "seedvr2_7b_int8_convrot.safetensors"), ("weight_dtype", "default")],
                      title="SeedVR2 7B", models=hf(SEEDVR2, "diffusion_models/seedvr2_7b_int8_convrot.safetensors", "diffusion_models"))
        vae = g.node("VAELoader", (x0 + 260, y0 + 130), (380, 60), [("vae_name", "seedvr2_ema_vae_fp16.safetensors")],
                     models=hf(SEEDVR2, "vae/seedvr2_ema_vae_fp16.safetensors", "vae"))
        nodes = gets + [unet, vae]
        if share:
            nodes += [g.set_("SVR_UNET", unet, 0, (x0 + 260, y0 + 230)), g.set_("SVR_VAE", vae, 0, (x0 + 260, y0 + 280))]
    for r, (src, name, label) in enumerate((gets[i], it[1], it[2]) for i, it in enumerate(items)):
        y = y0 + r * 380
        resize = g.node("ResizeImageMaskNode", (x0 + 680, y), (340, 130), [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 2.0),
                                                                            ("scale_method", "lanczos")], title=f"{label} → 2× (plain)")
        pre = g.node("SeedVR2Preprocess", (x0 + 680, y + 170), (340, 50), [])
        enc = g.node("VAEEncodeTiled", (x0 + 1060, y), (340, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)])
        cond = g.node("SeedVR2Conditioning", (x0 + 1060, y + 190), (340, 70), [])
        ks = g.node("KSampler", (x0 + 1440, y), (340, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0),
                                                              ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="SeedVR2 · one step")
        dec = g.node("VAEDecodeTiled", (x0 + 1820, y), (340, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 4096), ("temporal_overlap", 8)])
        post = g.node("SeedVR2PostProcessing", (x0 + 1820, y + 190), (340, 90), [("color_correction_method", "lab")], title="Match the colours")
        sw = g.node("ComfySwitchNode", (x0 + 2200, y), (340, 100), [("switch", True)], title=f"SHARPEN? SeedVR2 : as is · {label.lower()}")
        g.link(src, 0, resize, "input")
        g.link(resize, 0, pre, "resized_images")
        g.link(pre, 0, enc, "pixels")
        g.link(vae, 0, enc, "vae")
        g.link(unet, 0, cond, "model")
        g.link(enc, 0, cond, "vae_conditioning")
        g.link(unet, 0, ks, "model")
        g.link(cond, 0, ks, "positive")
        g.link(cond, 1, ks, "negative")
        g.link(enc, 0, ks, "latent_image")
        g.link(ks, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        g.link(dec, 0, post, "images")
        g.link(resize, 0, post, "original_resized_images")
        g.link(src, 0, sw, "on_false")
        g.link(post, 0, sw, "on_true")
        g.link(gets[-1], 0, sw, "switch", "BOOLEAN")
        nodes += [resize, pre, enc, cond, ks, dec, post, sw, g.set_(name, sw, 0, (x0 + 2200, y + 140))]
    g.group(title, nodes, G_HOOD)


def vhs_widgets(n, video):
    """VideoHelperSuite stores its widgets as a dict (with its upload button and preview), not a list."""
    n["widgets_values"] = {"video": video, "force_rate": FPS, "custom_width": 0, "custom_height": 1080, "frame_load_cap": 97,
                           "skip_first_frames": 0, "select_every_nth": 1, "format": "AnimateDiff", "choose video to upload": "image",
                           "videopreview": {"hidden": False, "paused": False, "params": {}}}
    n["properties"]["cnr_id"] = "comfyui-videohelpersuite"


# ---- naming, contact sheets and the review sheet (shared by the steps)

CELL_W, CELL_H = 600, 338  # one picture on a sheet
MONO = 25                  # FreeMono at 25 px is 15 px a character, so 40 characters = one 600 px cell: column labels line up
BLANK = "\u2800"           # an empty character that isn't a space: Add Label squeezes runs of spaces, not these
LETTERS = "abcdefghijklmnop"


def fmt_sockets(n):
    """StringFormat sockets for n values (a, b, …) plus the empty one it grows into."""
    return [{"name": f"values.{LETTERS[i]}", "type": "*", "shape": 7, "label": LETTERS[i]} for i in range(n)] + \
           [{"name": f"values.{LETTERS[n]}", "type": "*", "label": LETTERS[n]}]


def math_sockets(n):
    return [{"name": f"values.{LETTERS[i]}", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": LETTERS[i]} for i in range(n)]


def strf(g, pos, f_string, values, title, size=(340, 130)):
    """StringFormat fed by `values` (nodes, output 0), in order a, b, c…"""
    n = g.node("StringFormat", pos, size, [("f_string", f_string)], title=title, sockets=fmt_sockets(len(values)))
    for i, v in enumerate(values):
        g.link(v, 0, n, f"values.{LETTERS[i]}")
    return n


def columns(labels):
    """One label per 600 px cell, padded to 40 characters (monospace), for a sheet's header strip."""
    return "".join(f"{t:<40}" for t in labels).replace(" ", BLANK)


def add_label(g, pos, title, text="", font="FreeMono.ttf", size=MONO, height=40):
    """KJNodes' Add Label: a strip of text above the picture."""
    return g.node("AddLabel", pos, (340, 330), [("text_x", 10), ("text_y", 8), ("height", height), ("font_size", size), ("font_color", "white"),
                                               ("label_color", "black"), ("font", font), ("text", text), ("direction", "up")], title=title)


def name_controls(g, x, y, take):
    """SHOT / LOOK NAME / TAKE: every file of a take goes to output/londonww/SHOT/LOOK/TAKE/SHOT_LOOK_TAKE…"""
    shot = g.node("PrimitiveString", (x, y), (300, 70), [("value", "street")], title="SHOT (folder)", style=USER)
    look = g.node("PrimitiveString", (x + 330, y), (300, 70), [("value", "look1")], title="LOOK NAME (folder)", style=USER)
    tk = g.node("PrimitiveString", (x + 660, y), (300, 70), [("value", take)], title="TAKE (folder + file name)", style=USER)
    return [shot, look, tk, g.set_("SHOT", shot, 0, (x, y + 110)), g.set_("LOOK_NAME", look, 0, (x + 330, y + 110)),
            g.set_("TAKE", tk, 0, (x + 660, y + 110))]


NAMES_NOTE = """**SHOT · LOOK NAME · TAKE**: where this run is filed: `output/londonww/SHOT/LOOK/TAKE/`, every file named `SHOT_LOOK_TAKE…` (e.g. *Hampstead / M5 / nosmoke*). Run again with the same names and the files are numbered (`_00002`); change TAKE when you change something (*nosmoke*, *empty-street*, *h3-fast*) so each idea gets its own folder.

In the folder: the **shot**, its **review sheet** (plate vs video at 5 moments), a **side-by-side** with the plate, the **start look** it used and **notes** (settings and prompt)."""


def review_group(g, x0, y0, rows, title_fmt, title_names, notes_fmt, notes_names, prefixes):
    """The review sheet: the plate and each video at 5 evenly spaced moments (start → end) with the times on top, a plate | shot
    side-by-side video, and the file names. rows = [(video Set name, label after the take's name)]: the last row is the shot.
    prefixes = [(Set name, file-name suffix)]. NAME in title_names / notes_names is the take's SHOT_LOOK_TAKE."""
    extra = [n for n in dict.fromkeys(title_names + notes_names) if n != "NAME"]
    gets = {n: g.get(n, (x0, y0 + i * 50)) for i, n in enumerate(["SHOT", "LOOK_NAME", "TAKE", "PLATE_VIDEO"] + [r[0] for r in rows] + extra)}
    nodes = list(gets.values())
    sl = [gets["SHOT"], gets["LOOK_NAME"], gets["TAKE"]]

    # file names: londonww/SHOT/LOOK/TAKE/SHOT_LOOK_TAKE + suffix
    x1 = x0 + 260
    name = strf(g, (x1, y0), "{a}_{b}_{c}", sl, "SHOT_LOOK_TAKE")
    nodes.append(name)
    for i, (set_name, suffix) in enumerate(prefixes):
        p = strf(g, (x1, y0 + 170 * (i + 1)), "londonww/{a}/{b}/{c}/{a}_{b}_{c}" + suffix, sl, f"file name · {suffix or 'the shot'}")
        nodes += [p, g.set_(set_name, p, 0, (x1, y0 + 170 * (len(prefixes) + 1) + 50 * i))]

    def val(n):
        return name if n == "NAME" else gets[n]
    x2 = x0 + 660
    title = strf(g, (x2, y0), title_fmt, [val(n) for n in title_names], "Sheet title")
    notes = strf(g, (x2, y0 + 170), notes_fmt, [val(n) for n in notes_names], "Notes (settings + prompt)", size=(340, 300))
    labels = [strf(g, (x2, y0 + 520 + 170 * i), "{a}" + suffix, [name], f"Row label · {r}") for i, (r, suffix) in enumerate(rows)]
    nodes += [title, notes] + labels

    # frames of the plate and of each video; how many they all have; every nth so 5 moments span start → end
    x3 = x0 + 1060
    srcs = [gets["PLATE_VIDEO"]] + [gets[r[0]] for r in rows]
    comps = [g.node("GetVideoComponents", (x3, y0 + 180 * i), (340, 140), [], title=t)
             for i, t in enumerate(["Plate → frames"] + [f"{r[0]} → frames" for r in rows])]
    x4 = x0 + 1460
    counts = [g.node("GetImageSizeAndCount", (x4, y0 + 160 * i), (300, 120), [], title="How many frames") for i in range(len(srcs))]
    for s, c, k in zip(srcs, comps, counts):
        g.link(s, 0, c, "video")
        g.link(c, 0, k, "image")
    x5 = x0 + 1820
    n_all = g.node("ComfyMathExpression", (x5, y0), (300, 110), [("expression", "min(" + ", ".join(LETTERS[:len(srcs)]) + ")")],
                   title="Frames they all have", sockets=math_sockets(len(srcs)))
    for i, k in enumerate(counts):
        g.link(k, 3, n_all, f"values.{LETTERS[i]}", "INT")
    nth = g.node("ComfyMathExpression", (x5, y0 + 150), (300, 110), [("expression", "max(floor((a - 1) / 4), 1)")], title="Every nth frame (5 moments)",
                 sockets=math_sockets(1))
    g.link(n_all, 1, nth, "values.a", "INT")
    secs = []
    for k in range(1, 5):
        m = g.node("ComfyMathExpression", (x5, y0 + 150 + 150 * k), (300, 110), [("expression", f"a * {k} / {FPS}")], title=f"Moment {k + 1} in seconds",
                   sockets=math_sockets(1))
        g.link(nth, 1, m, "values.a", "INT")
        secs.append(m)
    header = g.node("StringFormat", (x5, y0 + 900), (300, 160), [("f_string", (f"{'0.00 s (start)':<40}" + "".join(
        f"{{{LETTERS[i]}:.2f}} s" + " " * 34 for i in range(3)) + "{d:.2f} s (end)").replace(" ", BLANK))], title="Times above the columns",
        sockets=fmt_sockets(4))
    for i, m in enumerate(secs):
        g.link(m, 0, header, f"values.{LETTERS[i]}")
    nodes += comps + counts + [n_all, nth] + secs + [header]

    # one row of 5 pictures per source, labelled; stacked into the sheet
    x6 = x0 + 2200
    row_imgs, cuts = [], []
    for r, (c, lab) in enumerate(zip(comps, [None] + labels)):
        y = y0 + 380 * r
        cut = g.node("ImageFromBatch", (x6, y), (300, 100), [("batch_index", 0), ("length", 97)], title="The frames they all have")
        sel = g.node("VHS_SelectEveryNthImage", (x6 + 340, y), (300, 120), [("select_every_nth", 24), ("skip_first_images", 0)], title="5 moments")
        sel["properties"]["cnr_id"] = "comfyui-videohelpersuite"
        fit = g.node("ImageScale", (x6 + 680, y), (300, 150), [("upscale_method", "lanczos"), ("width", CELL_W), ("height", CELL_H), ("crop", "center")],
                     title=f"→ {CELL_W} × {CELL_H}")
        grid = g.node("ImageConcatFromBatch", (x6 + 1020, y), (300, 130), [("num_columns", 5), ("match_image_size", False), ("max_resolution", 16384)],
                      title="In a row")
        lbl = add_label(g, (x6 + 1360, y), "Row label", "PLATE")
        g.link(c, 0, cut, "image")
        g.link(n_all, 1, cut, "length", "INT")
        g.link(cut, 0, sel, "images")
        g.link(nth, 1, sel, "select_every_nth", "INT")
        g.link(sel, 0, fit, "image")
        g.link(fit, 0, grid, "images")
        g.link(grid, 0, lbl, "image")
        if lab is not None:
            g.link(lab, 0, lbl, "text", "STRING")
        nodes += [cut, sel, fit, grid, lbl]
        row_imgs.append(lbl)
        cuts.append(cut)
    x7 = x6 + 1740
    sheet = row_imgs[0]
    for i, nxt in enumerate(row_imgs[1:]):
        st = g.node("ImageStitch", (x7, y0 + 210 * i), (300, 170), [("direction", "down"), ("match_image_size", False), ("spacing_width", 0),
                                                                   ("spacing_color", "black")], title="Stack the rows")
        g.link(sheet, 0, st, "image1")
        g.link(nxt, 0, st, "image2")
        nodes.append(st)
        sheet = st
    times = add_label(g, (x7 + 340, y0), "Times on top")
    top = add_label(g, (x7 + 340, y0 + 370), "Title on top", font="TTNorms-Black.otf", size=34, height=60)
    g.link(sheet, 0, times, "image")
    g.link(header, 0, times, "text", "STRING")
    g.link(times, 0, top, "image")
    g.link(title, 0, top, "text", "STRING")
    nodes += [times, top]

    # plate | shot, side by side, with the shot's sound
    x8 = x7 + 720
    p_fit = g.node("ImageScale", (x8, y0), (300, 150), [("upscale_method", "lanczos"), ("width", 960), ("height", 540), ("crop", "center")], title="Plate → 960 × 540")
    v_fit = g.node("ImageScale", (x8, y0 + 190), (300, 150), [("upscale_method", "lanczos"), ("width", 960), ("height", 540), ("crop", "center")], title="Shot → 960 × 540")
    side = g.node("ImageStitch", (x8, y0 + 380), (300, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8),
                                                             ("spacing_color", "black")], title="Plate | shot")
    sv = g.node("CreateVideo", (x8, y0 + 590), (300, 100), [("fps", float(FPS))], title="→ video, with the shot's sound")
    g.link(cuts[0], 0, p_fit, "image")
    g.link(cuts[-1], 0, v_fit, "image")
    g.link(p_fit, 0, side, "image1")
    g.link(v_fit, 0, side, "image2")
    g.link(side, 0, sv, "images")
    g.link(comps[-1], 1, sv, "audio")
    nodes += [p_fit, v_fit, side, sv, g.set_("SHEET", top, 0, (x8, y0 + 730)), g.set_("SIDE", sv, 0, (x8, y0 + 780)), g.set_("NOTES", notes, 0, (x8, y0 + 830))]
    g.group("The review · sheet (plate vs shot at 5 moments), side-by-side, file names", nodes, G_HOOD)


def review_results(g, x, y):
    """The review saves in ⑤ Result (a column right of the shot): review sheet, side-by-side, start look, notes. Returns the nodes (for the group)."""
    r = {n: g.get(n, (x, y + yy)) for n, yy in (("SHEET", 0), ("P_SHEET", 50), ("SIDE", 480), ("P_SIDE", 530), ("LOOK", 580), ("P_START", 630),
                                                 ("NOTES", 780), ("P_NOTES", 830))}
    sh = g.node("SaveImage", (x + 240, y), (1000, 420), [("filename_prefix", "londonww/review/sheet")], title="REVIEW SHEET · plate vs shot at 5 moments (…_sheet)")
    sd = g.node("SaveVideo", (x + 240, y + 480), (600, 400), [("filename_prefix", "londonww/review/vs_plate"), ("format", "auto"), ("format.codec", "auto")],
                title="Plate | shot side by side (…_vs_plate)")
    sl = g.node("SaveImage", (x + 880, y + 480), (360, 260), [("filename_prefix", "londonww/review/start")], title="The start look it used (…_start)")
    tx = g.node("SaveText", (x + 880, y + 780), (360, 100), [("filename_prefix", "londonww/review/notes"), ("format", "md")], title="Notes (…_notes.md)")
    g.link(r["SHEET"], 0, sh, "images")
    g.link(r["P_SHEET"], 0, sh, "filename_prefix", "STRING")
    g.link(r["SIDE"], 0, sd, "video")
    g.link(r["P_SIDE"], 0, sd, "filename_prefix", "STRING")
    g.link(r["LOOK"], 0, sl, "images")
    g.link(r["P_START"], 0, sl, "filename_prefix", "STRING")
    g.link(r["NOTES"], 0, tx, "text")
    g.link(r["P_NOTES"], 0, tx, "filename_prefix", "STRING")
    note = g.note((x + 240, y + 940), (1000, 300), NAMES_NOTE, title="Names and folders")
    return list(r.values()) + [sh, sd, sl, tx, note]


REVIEW_PREFIXES = [("P_VIDEO", ""), ("P_SHEET", "_sheet"), ("P_SIDE", "_vs_plate"), ("P_START", "_start"), ("P_NOTES", "_notes")]
PLATE_NOTE = """

**PLATE** (for the review sheet): `plate_….mp4` from step 1, the same 4 s as the depth video. Only used to compare: the sheet and the side-by-side put it next to the shot."""


# ============================================================================
# 1 · Prep the plate (Depth Pro 2)
# ============================================================================

def prep_plate():
    g = Graph()
    g.note((-660, -60), (600, 1250), f"""# LondonWW 1 · Prep the plate

Turns a piece of footage (a London street, a drone shot) into what the next two steps need:

- **plate.mp4**: the 4 seconds you picked, at **24 fps** and **1920 × 1080** (centre-cropped to 16:9).
- **depth.mp4**: **Depth Pro 2** depth of every frame (white = near). This *is* the camera move for step 3: push-ins, orbits and parallax all show up in it.
- **first.png** / **last.png**: the **first and last frame** of those 4 seconds. Step 2 restyles both as a matching pair, so the video can start and end on them.

## How to use it
1. **① Plate**: load the clip, set **START** (seconds into the clip) and **SECONDS** (4).
2. **Run**. ~3 min for 4 s at 1920 × 1080 (RTX 3090, depth model H). Files in `output/londonww/SHOT/plate/`.

No clip yet, only a screenshot? Turn **IS VIDEO** off and load it as **IMAGE**: you get the first frame and its depth, enough for step 2.

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 560), """**VIDEO**: any clip (MP4, MOV). It is read at **24 fps** whatever its own rate (25, 30, 60 fps footage is resampled), so 4 seconds stays 4 seconds.

**START**: where the 4 seconds begin, in seconds from the start of the clip. The frame at START is the **first frame**; the one SECONDS later is the **last frame**.

**SECONDS**: how long (4). LTX in step 3 needs 8n + 1 frames: 4 s → 97 frames.

**IS VIDEO** off: use **IMAGE** instead (a still, e.g. a screenshot).

Pick a stretch with **one steady move** (a drone drift, a slow push down the street) and no cuts.

**SHOT**: a name for this plate (*Hampstead*): everything from it is saved in `output/londonww/SHOT/`, and steps 2 and 3 use the same name.""", title="Your plate")
    vid = g.node("VHS_LoadVideo", (CX, 0), (480, 640), [("video", PLATE_CLIP), ("force_rate", FPS), ("custom_width", 0), ("custom_height", 1080),
                 ("frame_load_cap", 97), ("skip_first_frames", 0), ("select_every_nth", 1), ("format", "AnimateDiff")], title="VIDEO", style=USER)
    vhs_widgets(vid, PLATE_CLIP)
    img = g.node("LoadImage", (CX + 520, 0), (440, 400), [("image", PLATE_FIRST), ("upload", "image")], title="IMAGE (when IS VIDEO is off)", style=USER)
    is_v = g.node("PrimitiveBoolean", (CX + 520, 440), (440, 70), [("value", True)], title="IS VIDEO", style=USER)
    start = g.node("PrimitiveFloat", (CX + 520, 550), (440, 80), [("value", 0.0)], title="START (seconds)", style=USER)
    secs = g.node("PrimitiveFloat", (CX + 520, 670), (440, 80), [("value", 4.0)], title="SECONDS", style=USER)
    shot = g.node("PrimitiveString", (CX + 520, 790), (440, 70), [("value", "street")], title="SHOT (folder name)", style=USER)
    sets = [g.set_("FRAMES_IN", vid, 0, (CX, 690)), g.set_("IMAGE", img, 0, (CX + 260, 690)), g.set_("IS_VIDEO", is_v, 0, (CX, 740)),
            g.set_("SHOT", shot, 0, (CX + 260, 740))]
    # START / SECONDS → the loader's skip and frame cap (inside this group, so no wire leaves it)
    skip = g.node("ComfyMathExpression", (CX + 1000, 0), (300, 110), [("expression", f"round(a * {FPS})")], title="START → frames to skip", sockets=M1)
    cap = g.node("ComfyMathExpression", (CX + 1000, 150), (300, 110), [("expression", f"1 + floor(a * {FPS} / 8) * 8")], title="SECONDS → 8n + 1 frames",
                 sockets=M1)
    g.link(start, 0, skip, "values.a", "FLOAT")
    g.link(secs, 0, cap, "values.a", "FLOAT")
    g.link(skip, 1, vid, "skip_first_frames", "INT")
    g.link(cap, 1, vid, "frame_load_cap", "INT")
    g.group("① Plate", [n1, vid, img, is_v, start, secs, skip, cap, shot] + sets, G_STEP)

    y = 1000
    n2 = g.note((0, y), (400, 380), """**FOCAL LENGTH**: the lens as a 35 mm equivalent, if you know it (drone cameras are often ~24 mm). **0** = let Depth Pro 2 estimate it. Step 3 only needs near/far, so 0 is fine; a known lens matters for the Z EXR.

**DEPTH MODEL**: **H** (sharpest, default). *precision* stays **bf16**.""", title="Lens and model")
    focal = g.node("PrimitiveFloat", (CX, y), (480, 80), [("value", 0.0)], title="FOCAL LENGTH (mm, 0 = estimate)", style=USER)
    model = g.node("DepthPro2Loader", (CX, y + 120), (480, 130), [("model", "depthpro2-h"), ("precision", "bf16"), ("device", "auto")],
                   title="DEPTH MODEL", style=USER)
    sets2 = [g.set_("FOCAL_MM", focal, 0, (CX, y + 290)), g.set_("DP_MODEL", model, 0, (CX + 260, y + 290))]
    g.group("② Lens", [n2, focal, model] + sets2, G_STEP)

    HY = 1500
    gi, gfi, giv, gm, gfm = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("IMAGE", "FRAMES_IN", "IS_VIDEO", "DP_MODEL", "FOCAL_MM")))
    pick = g.node("ComfySwitchNode", (260, HY), (340, 100), [("switch", True)], title="IS VIDEO? frames : image")
    fit = g.node("ImageScale", (260, HY + 140), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "center")],
                 title="→ 1920 × 1080 (centre crop)")
    count = g.node("GetImageSizeAndCount", (640, HY), (300, 120), [], title="How many frames")
    n81 = g.node("ComfyMathExpression", (640, HY + 160), (300, 110), [("expression", "1 + round((a - 1) / 8) * 8")], title="→ nearest 8n + 1 (LTX)",
                 sockets=M1)
    trim = g.node("ImageFromBatch", (640, HY + 310), (300, 100), [("batch_index", 0), ("length", 97)], title="Keep up to 8n + 1 frames")
    padn = g.node("ComfyMathExpression", (640, HY + 450), (300, 110), [("expression", "max(b - a, 1)")], title="Frames short (max 4)",
                  sockets=[{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"},
                           {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "b"}])
    short = g.node("ComfyMathExpression", (640, HY + 600), (300, 110), [("expression", "b > a")], title="Short of it?",
                   sockets=[{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"},
                            {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "b"}])
    lastf = g.node("ImageFromBatch", (980, HY), (300, 100), [("batch_index", -1), ("length", 1)], title="Last frame")
    hold = g.node("RepeatImageBatch", (980, HY + 140), (300, 80), [("amount", 1)], title="Hold it")
    padded = g.node("ImageBatch", (980, HY + 260), (300, 70), [], title="Frames + held last frame")
    fin = g.node("ComfySwitchNode", (980, HY + 370), (300, 100), [("switch", False)], title="Short? padded : cut")
    dp = g.node("DepthPro2Video", (260, HY + 330), (340, 260), [("window", 16), ("overlap", 4), ("estimate_focal_length", True), ("mode", "buffered"),
                                                               ("focal_length_mm", 0.0), ("max_size", 0)], title="Depth Pro 2 (frames together)")
    g.link(gi, 0, pick, "on_false")
    g.link(gfi, 0, pick, "on_true")
    g.link(giv, 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, fit, "image")
    g.link(fit, 0, count, "image")
    g.link(count, 3, n81, "values.a", "INT")
    g.link(count, 0, trim, "image")
    g.link(n81, 1, trim, "length", "INT")
    for m in (padn, short):
        g.link(count, 3, m, "values.a", "INT")
        g.link(n81, 1, m, "values.b", "INT")
    g.link(count, 0, lastf, "image")
    g.link(lastf, 0, hold, "image")
    g.link(padn, 1, hold, "amount", "INT")
    g.link(count, 0, padded, "image1")
    g.link(hold, 0, padded, "image2")
    g.link(trim, 0, fin, "on_false")
    g.link(padded, 0, fin, "on_true")
    g.link(short, 2, fin, "switch", "BOOLEAN")
    g.link(gm, 0, dp, "model")
    g.link(fin, 0, dp, "images")
    g.link(gfm, 0, dp, "focal_length_mm", "FLOAT")
    dsets = [g.set_("FRAMES", fin, 0, (260, HY + 630)), g.set_("DEPTH", dp, 0, (260, HY + 680)), g.set_("DEPTH_M", dp, 1, (260, HY + 730)),
             g.set_("FOCAL_PX", dp, 2, (260, HY + 780))]
    g.group("Frames and depth · Depth Pro 2", [gi, gfi, giv, gm, gfm, pick, fit, count, n81, trim, padn, short, lastf, hold, padded, fin, dp] + dsets, G_HOOD)

    x = 1360
    gfr, gd, gdm, gfp, gsh = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "DEPTH", "DEPTH_M", "FOCAL_PX", "SHOT")))
    first = g.node("ImageFromBatch", (x + 260, HY), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame")
    last = g.node("ImageFromBatch", (x + 260, HY + 140), (340, 100), [("batch_index", -1), ("length", 1)], title="Last frame")
    d_first = g.node("ImageFromBatch", (x + 260, HY + 280), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    st = g.node("ImageStitch", (x + 260, HY + 420), (340, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0),
                                                                ("spacing_color", "white")], title="First frame | its depth")
    v_plate = g.node("CreateVideo", (x + 640, HY), (340, 100), [("fps", float(FPS))], title="Plate → video (24 fps)")
    v_depth = g.node("CreateVideo", (x + 640, HY + 140), (340, 100), [("fps", float(FPS))], title="Depth → video (24 fps)")
    zexr = g.node("DepthPro2SaveFloat", (x + 640, HY + 280), (340, 170), [("filename_prefix", "londonww/plate/z/depth"), ("format", "exr"), ("sky_value", 1000.0)],
                  title="Z depth EXR, metres (muted: Ctrl+M to save)", mode=2)
    pfx = {k: strf(g, (x + 260 + 380 * (i % 2), HY + 660 + 170 * (i // 2)), f"londonww/{{a}}/plate/{k}", [gsh], f"file name · {k}")
           for i, k in enumerate(("first", "last", "plate", "depth", "z/depth"))}
    g.link(pfx["z/depth"], 0, zexr, "filename_prefix", "STRING")
    g.link(gfr, 0, first, "image")
    g.link(gfr, 0, last, "image")
    g.link(gd, 0, d_first, "image")
    g.link(first, 0, st, "image1")
    g.link(d_first, 0, st, "image2")
    g.link(gfr, 0, v_plate, "images")
    g.link(gd, 0, v_depth, "images")
    g.link(gdm, 0, zexr, "depth")
    g.link(gfp, 0, zexr, "focal_length_px", "FLOAT")
    osets = [g.set_("FIRST", first, 0, (x + 640, HY + 490)), g.set_("LAST", last, 0, (x + 900, HY + 490)), g.set_("CHECK", st, 0, (x + 640, HY + 540)),
             g.set_("PLATE_VIDEO", v_plate, 0, (x + 900, HY + 540)), g.set_("DEPTH_VIDEO", v_depth, 0, (x + 640, HY + 590))]
    osets += [g.set_(f"P_{k.upper()}", pfx[k], 0, (x + 640, HY + 1000 + 50 * i)) for i, k in enumerate(("first", "last", "plate", "depth"))]
    g.group("Exports · first / last frame, videos, Z EXR, file names", [gfr, gd, gdm, gfp, gsh, first, last, d_first, st, v_plate, v_depth, zexr]
            + list(pfx.values()) + osets, G_HOOD)

    RX = 2700
    r = {n: g.get(n, (RX, yy)) for n, yy in (("CHECK", 0), ("FIRST", 640), ("LAST", 690), ("P_FIRST", 740), ("P_LAST", 790), ("PLATE_VIDEO", 1080),
                                             ("DEPTH_VIDEO", 1130), ("P_PLATE", 1180), ("P_DEPTH", 1230))}
    cmp_ = g.node("PreviewImage", (RX + 260, 0), (900, 560), [], title="FIRST FRAME | DEPTH (white = near)")
    s_first = g.node("SaveImage", (RX + 260, 640), (440, 380), [("filename_prefix", "londonww/plate/first")], title="FIRST FRAME → step 2 (first.png)")
    s_last = g.node("SaveImage", (RX + 720, 640), (440, 380), [("filename_prefix", "londonww/plate/last")], title="LAST FRAME → step 2 (last.png)")
    s_plate = g.node("SaveVideo", (RX + 260, 1080), (440, 400), [("filename_prefix", "londonww/plate/plate"), ("format", "auto"), ("format.codec", "auto")],
                     title="plate.mp4 (to compare with step 3)")
    s_depth = g.node("SaveVideo", (RX + 720, 1080), (440, 400), [("filename_prefix", "londonww/plate/depth"), ("format", "auto"), ("format.codec", "auto")],
                     title="depth.mp4 → step 3")
    g.link(r["CHECK"], 0, cmp_, "images")
    g.link(r["FIRST"], 0, s_first, "images")
    g.link(r["LAST"], 0, s_last, "images")
    g.link(r["PLATE_VIDEO"], 0, s_plate, "video")
    g.link(r["DEPTH_VIDEO"], 0, s_depth, "video")
    for k, n in (("P_FIRST", s_first), ("P_LAST", s_last), ("P_PLATE", s_plate), ("P_DEPTH", s_depth)):
        g.link(r[k], 0, n, "filename_prefix", "STRING")
    g.group("③ Results (saved to output/londonww/SHOT/plate/)", list(r.values()) + [cmp_, s_first, s_last, s_plate, s_depth], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **Load Video (VideoHelperSuite)** reads the clip at a forced 24 fps and **1080 high** (4K footage would need ~10 GB of memory at full size), skipping START × 24 frames and keeping 8n + 1 (97 for 4 s).
- The frames are centre-cropped to **1920 × 1080**, then brought to the **nearest** 8n + 1 (LTX needs 89 or 97): a clip a hair short of 4 s gives 96 frames, so the last one is held for 1 frame more (never more than 4).
- **Depth Pro 2 Video** looks at 16 frames at a time (4 shared) with **one focal length** and normalises the grey depth over the **whole clip**, so it doesn't pump or flicker: step 3 reads its changes as camera motion.
- **Exports**: first and last frame, plate and depth as 24 fps videos, and (muted) the metric Z depth as an EXR sequence for comp.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apple Depth Pro 2: Apple sample-code licence (code) and ML research licence (weights, research use). Footage from YouTube is for internal lookdev only.",
        "built_note": """## How this was built

From **3-passes/depth-pro**, cut down to what the pipeline needs: the frames conformed to 24 fps and 16:9 (ComfyUI's own video loader can't change the frame rate, so this uses VideoHelperSuite's), the depth as a **video** for the IC-LoRA, and the frames step 2 restyles. The full set of passes (position EXR, point cloud, sky mask) is in **3-passes/depth-pro**.

**Why depth, not lines (canny):** edges would carry every modern detail (signs, cars, intact window frames) into the WW2 shot; depth carries the move and the big shapes only.

**Try this**: a drone clip vs a street clip; FOCAL LENGTH 24; Ctrl+M on the Z EXR node to also get metres for Nuke.""",
        "next_note": """## Next →

- **Step 2**: *LondonWW/2-ww2-look*: `first_…png` as FIRST FRAME and `last_…png` as LAST FRAME.
- **Step 3** needs `depth.mp4` from here: download it (right-click → Save) and load it as DEPTH VIDEO there.

Results: `output/londonww/SHOT/plate/`.""",
    }, hood_y=HY, right_x=RX + 1220)
    return g


# ============================================================================
# 2 · WW2 look frames (Qwen Image 2.1 Edit)
# ============================================================================

KEEP = "Photorealistic. Keep the camera angle, the framing, the street layout and the position and outline of every building exactly the same."
REMOVE_MODERN = " Remove modern cars, buses, bikes, signs and street furniture."
LOOKS = [
    # same light: the plate's own photo with the destruction added (sun, sky, colours, every car and bike kept, but wrecked)
    ("Destroyed - same light", "Show this exact scene just after a bombing raid, without changing the light: the same bright sunny day, the same blue "
     "sky and white clouds, the same sunlight direction, shadows, colours and time of day. The buildings are bomb-damaged: blown-out windows, cracked "
     "and partly collapsed walls, holes in the roofs, scorch marks, rubble and broken bricks across the road and pavements. Keep every car, Lime bike, "
     "bicycle, sign, lamp post and tree where it is, but wrecked: the cars dented, burnt-out and covered in dust and debris with shattered windows, the "
     "green Lime bikes knocked over, bent and broken, the signs bent and scorched. The same camera photo: every car, bike and object stays in place."),
    ("Damaged - same light", "Add bomb damage to this exact scene and change nothing else about the photo: the same sunny light, blue sky, clouds, "
     "shadows and colours. Some windows blown out, cracked facades, a damaged roof, scattered rubble and broken bricks on the road, dust on everything. "
     "The parked cars stay where they are but are damaged: dented, broken windows, debris on them. The green Lime bikes stay where they are but are "
     "knocked over and broken. The same camera photo: every car, bike and object stays in place."),
    # 1940: period restyles (new weather and colour, modern things removed)
    ("Blitz - morning after", "Turn this into London in 1940, the morning after a Blitz air raid: bomb-damaged buildings with gutted, blackened "
     "facades, collapsed roofs and broken windows, heaps of rubble and broken bricks across the road, smoke and dust hanging in the air, overcast "
     "grey sky, muted period colours." + REMOVE_MODERN),
    ("Night raid - fires", "Turn this into London during a 1940 night air raid: several buildings burning with bright orange flames in the windows, "
     "thick smoke columns, searchlight beams crossing the dark sky, firelight reflecting on the wet road, embers in the air." + REMOVE_MODERN),
    ("Ash and drizzle", "Turn this into wartime London in 1941 after heavy bombing, in cold drizzle: wet rubble heaps, damaged and boarded-up "
     "buildings, sandbags, puddles, low cloud, barrage balloons in the sky, a desaturated grey-brown palette." + REMOVE_MODERN),
    ("Aerial damage survey", "Turn this into an aerial view of London in 1940 after a bombing raid: roofs blown open showing burnt interiors, some "
     "buildings reduced to empty shells, bomb craters and rubble in the streets, scorch marks, smoke rising from several fires, flat overcast light."
     + REMOVE_MODERN),
]
PAIR_PREFIX = ("This picture shows two frames of the same shot, the first frame on top and the last frame below. Make exactly the same change "
               "to both halves, so they show the same place with the same damage, weather and colour grade. Keep the two halves separate, "
               "each with its own camera position.")


def vhs_png_save(g, pos, size, title):
    """VideoHelperSuite saver writing PNGs (prefix_00001.001.png, .002…); its save_output input can send it to temp instead."""
    w = [("frame_rate", FPS), ("loop_count", 0), ("filename_prefix", "londonww/look/look"), ("format", "video/8bit-png"), ("pingpong", False),
         ("save_output", True)]
    n = g.node("VHS_VideoCombine", pos, size, w, title=title)
    n["widgets_values"] = dict(w, videopreview={"hidden": False, "paused": False, "params": {}})
    n["properties"]["cnr_id"] = "comfyui-videohelpersuite"
    return n


def ww2_look():
    g = Graph()
    g.note((-660, -60), (600, 1300), f"""# LondonWW 2 · WW2 look frames

Adds **bomb damage** to the plate's **first frame** (and, optionally, the last) while keeping the **camera, framing and buildings where they are**, so it still lines up with the plate in step 3.

The default look, **Destroyed – same light**, keeps the plate's own photo: the same sun, sky, shadows and colours, and every car, bike and sign in place, but wrecked. The **1940** looks restyle it instead (new weather, period colour, modern things removed).

Step 3 starts on the look you pick and follows the plate from there.

**Qwen Image 2.1 Edit** keeps the untouched structure best of the edit models here.

## How to use it
1. **① First frame**: `first_…png` from step 1 (and `last_…png` if you turn ALSO THE LAST FRAME on).
2. **② Look**: a preset, plus EXTRA NOTES for this shot.
3. **③ Variations**: how many to make (4).
4. **④ SHOT**: the same name as in step 1.
5. **Run** (~1 min for 4 at WORK SIZE 1024). The **contact sheet** (`s1940_sheet_…png`) shows the original and every variation side by side, labelled **v1, v2…**; v3 is `s1940_look_00001.003.png` (seed 1940, variation 3; its end frame, if made, `s1940_end_00001.003.png`), in `output/londonww/SHOT/looks/`.

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 560), """**FIRST FRAME** / **LAST FRAME**: `first_…png` and `last_…png` from step 1 (`output/londonww/SHOT/plate/`). Drag them from the Assets / Queue panel onto these nodes, or upload them.

**ALSO THE LAST FRAME** (off): the first frame is all step 3 needs (it follows the plate from there). On: also restyle the last frame, for step 3's END LOOK. A separately made end frame never matches the start exactly and the video can fade between the two; for a matching end use **3c** instead.

**SAME DAMAGE ON BOTH** (off): each frame is edited **on its own** with the same look and seed: each keeps **its own layout** (where the camera is at that moment), so it lines up with the plate's depth in step 3. The grade matches; the rubble differs a little, so pick the pair that agrees best.

On: the two are stacked and edited **as one picture**: identical damage, but the model also pulls the last frame towards the first one's **framing**. Only for small camera moves.""", title="First and last frame")
    first = g.node("LoadImage", (CX, 0), (420, 400), [("image", PLATE_FIRST), ("upload", "image")], title="FIRST FRAME", style=USER)
    last = g.node("LoadImage", (CX + 460, 0), (420, 400), [("image", PLATE_LAST), ("upload", "image")], title="LAST FRAME", style=USER)
    also = g.node("PrimitiveBoolean", (CX, 440), (420, 70), [("value", False)], title="ALSO THE LAST FRAME", style=USER)
    together = g.node("PrimitiveBoolean", (CX + 460, 440), (420, 70), [("value", False)], title="SAME DAMAGE ON BOTH (edit together)", style=USER)
    sets1 = [g.set_("FIRST", first, 0, (CX, 550)), g.set_("LAST", last, 0, (CX + 240, 550)), g.set_("ALSO_LAST", also, 0, (CX + 480, 550)),
             g.set_("TOGETHER", together, 0, (CX + 720, 550))]
    g.group("① First and last frame", [n1, first, last, also, together] + sets1, G_STEP)

    y = 760
    n2 = g.note((0, y), (400, 620), f"""**LOOK**: the damage, as a full edit instruction (the lines in **LOOKS LIBRARY**, edit them freely).
- **Destroyed – same light** (default) / **Damaged – same light**: the plate's light, sky and colours unchanged; cars, Lime bikes and signs kept but wrecked (heavy / moderate).
- **Blitz**, **Night raid**, **Ash and drizzle**: 1940 restyles (new weather, modern things removed). *Aerial damage survey* is for drone / top-down shots.

**Your own look:** add a line `Name:: instruction` to the library and type the same Name into LOOK's empty option. Plain names only (letters, numbers, spaces, & and -): brackets or commas break the lookup.

**EXTRA NOTES**: what this shot needs: *the corner pub's roof has collapsed*, *the white car is crushed under fallen bricks*, *the bus is a burnt-out wreck*.

Every instruction ends with: *{KEEP}* That last sentence is what keeps it usable for step 3; big changes to the skyline fight the plate's depth.""", title="Pick a look")
    names = [n for n, _ in LOOKS]
    look = g.node("CustomCombo", (CX, y), (400, 110), [("choice", names[0]), ("index", 0)] + [(f"option{i + 1}", n) for i, n in enumerate(names)]
                  + [(f"option{len(names) + 1}", "")], title="LOOK", style=USER)
    extra = g.node("PrimitiveStringMultiline", (CX, y + 150), (400, 200), [("value", "")], title="EXTRA NOTES (optional)", style=USER)
    lib = g.node("PrimitiveStringMultiline", (CX + 440, y), (480, 560), [("value", "\n".join(f"{n}:: {t}" for n, t in LOOKS))],
                 title="LOOKS LIBRARY (one per line: Name:: instruction)")
    sets2 = [g.set_("LOOK", look, 0, (CX, y + 390)), g.set_("EXTRA", extra, 0, (CX + 220, y + 390)), g.set_("LIBRARY", lib, 0, (CX, y + 440))]
    g.group("② Look", [n2, look, extra, lib] + sets2, G_STEP)

    y = 1500
    n3 = g.note((0, y), (400, 420), """**VARIATIONS**: how many versions (pairs) per run (4).

**SEED**: randomize = new versions each run. It is also in the file names, so a look and its end frame are easy to match.

**WORK SIZE**: 1024 (long side) is quick. For the final pick, run it again with SEED fixed and **0** (the plate's own size: sharper, slower). Step 3 sharpens the look again anyway (SHARPEN LOOK).""", title="Variations")
    var = g.node("PrimitiveInt", (CX, y), (400, 90), [("value", 4), ("control_after_generate", "fixed")], title="VARIATIONS", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 130), (400, 90), [("value", 1940), ("control_after_generate", "randomize")], title="SEED", style=USER)
    size = g.node("PrimitiveInt", (CX, y + 260), (400, 90), [("value", 1024), ("control_after_generate", "fixed")], title="WORK SIZE", style=USER)
    sets3 = [g.set_("VARIATIONS", var, 0, (CX + 440, y)), g.set_("SEED", seed, 0, (CX + 440, y + 50)), g.set_("WORK_SIZE", size, 0, (CX + 440, y + 100))]
    g.group("③ Variations", [n3, var, seed, size] + sets3, G_STEP)

    # ---- the instruction: the look's line from the library + extra notes + the keep-it-aligned sentence (+ the pair wording)
    HY = 2100
    gl, glib, gx = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("LOOK", "LIBRARY", "EXTRA")))
    fmt = g.node("StringFormat", (260, HY), (340, 130), [("f_string", "^{a}::[ \\t]*(.*)$")], title="Find the look's line",
                 sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
    rx = g.node("RegexExtract", (260, HY + 170), (340, 230), [("string", ""), ("regex_pattern", ""), ("mode", "First Group"), ("case_insensitive", True),
                                                               ("multiline", True), ("dotall", False), ("group_index", 1)], title="The look's instruction")
    full = g.node("StringFormat", (260, HY + 440), (340, 160), [("f_string", "{a} {b} " + KEEP)], title="Look + extra notes + keep it aligned", sockets=STR2)
    pair = g.node("StringFormat", (260, HY + 640), (340, 160), [("f_string", PAIR_PREFIX + " {a}")], title="For the stacked pair",
                  sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
    g.link(gl, 0, fmt, "values.a")
    g.link(glib, 0, rx, "string", "STRING")
    g.link(fmt, 0, rx, "regex_pattern", "STRING")
    g.link(rx, 0, full, "values.a")
    g.link(gx, 0, full, "values.b")
    g.link(full, 0, pair, "values.a")
    isets = [g.set_("INSTRUCTION", full, 0, (260, HY + 840)), g.set_("INSTRUCTION_PAIR", pair, 0, (260, HY + 890))]
    g.group("The instruction", [gl, glib, gx, fmt, rx, full, pair] + isets, G_HOOD)

    # ---- the pair: stacked first over last, edited at ~1.4× the work size so each half keeps the same pixels
    x = 700
    gf, gla, gal, gto, gws = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FIRST", "LAST", "ALSO_LAST", "TOGETHER", "WORK_SIZE")))
    stack = g.node("ImageStitch", (x + 260, HY), (340, 170), [("direction", "down"), ("match_image_size", True), ("spacing_width", 0),
                                                             ("spacing_color", "white")], title="First over last")
    do_pair = g.node("ComfyMathExpression", (x + 260, HY + 210), (340, 110), [("expression", "a and b")], title="Edit together? (both frames + SAME DAMAGE)",
                     sockets=[{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"},
                              {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "b"}])
    pres = g.node("ComfyMathExpression", (x + 260, HY + 360), (340, 110), [("expression", "round(a * 1.414 / 32) * 32")], title="Pair size (1.4× WORK SIZE)",
                  sockets=M1)
    tiny = g.node("EmptyImage", (x + 260, HY + 510), (340, 160), [("width", 64), ("height", 64), ("batch_size", 1), ("color", 0)],
                  title="Stand-in when there is no last frame")
    g.link(gf, 0, stack, "image1")
    g.link(gla, 0, stack, "image2")
    g.link(gal, 0, do_pair, "values.a", "BOOLEAN")
    g.link(gto, 0, do_pair, "values.b", "BOOLEAN")
    g.link(gws, 0, pres, "values.a", "INT")
    psets = [g.set_("PAIR_IMG", stack, 0, (x + 260, HY + 710)), g.set_("DO_PAIR", do_pair, 2, (x + 500, HY + 710)),
             g.set_("PAIR_RES", pres, 1, (x + 260, HY + 760)), g.set_("TINY", tiny, 0, (x + 500, HY + 760))]
    g.group("The pair (stacked, for SAME DAMAGE ON BOTH)", [gf, gla, gal, gto, gws, stack, do_pair, pres, tiny] + psets, G_HOOD)

    # ---- model: Qwen Image 2.1 Edit; sample 1 = the first frame (or the stacked pair), sample 2 = the last frame one by one
    x = 1500
    Q = "Comfy-Org/Qwen-Image-2.1"
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "qwen_image_2.1_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(Q, "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models"))
    cache = g.node("QwenImage21Cache", (x, HY + 130), (420, 100), [("device", "auto"), ("dtype", "default")], title="Qwen 2.1 cache (speed-up)")
    clip = g.node("CLIPLoader", (x, HY + 270), (420, 110), [("clip_name", "qwen3vl_8b_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf(Q, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (x, HY + 420), (420, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")], models=hf(Q, "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    g.link(unet, 0, cache, "model")

    x2 = x + 460
    names = ("FIRST", "LAST", "PAIR_IMG", "INSTRUCTION", "INSTRUCTION_PAIR", "WORK_SIZE", "PAIR_RES", "VARIATIONS", "SEED", "DO_PAIR", "ALSO_LAST")
    gt = {n: g.get(n, (x2, HY + i * 50)) for i, n in enumerate(names)}
    x3 = x2 + 260
    enc_sockets = [{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                   {"name": "vae", "type": "VAE", "shape": 7}]
    encs = {}
    for i, (key, img, ins, res, title) in enumerate((("first", "FIRST", "INSTRUCTION", "WORK_SIZE", "Encode: first frame + instruction"),
                                                     ("pair", "PAIR_IMG", "INSTRUCTION_PAIR", "PAIR_RES", "Encode: stacked pair + instruction"),
                                                     ("last", "LAST", "INSTRUCTION", "WORK_SIZE", "Encode: last frame + instruction"))):
        e = g.node("TextEncodeQwenImage21", (x3, HY + i * 240), (400, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)],
                   title=title, sockets=enc_sockets)
        g.link(clip, 0, e, "clip")
        g.link(vae, 0, e, "vae")
        g.link(gt[img], 0, e, "images.image_1")
        g.link(gt[ins], 0, e, "prompt", "STRING")
        g.link(gt[res], 0, e, "resolution", "INT")
        encs[key] = e
    x4 = x3 + 440
    sw = [g.node("ComfySwitchNode", (x4, HY + i * 130), (320, 100), [("switch", True)], title=f"Together? pair : first frame · {part}")
          for i, part in enumerate(("positive", "negative", "latent"))]
    for i, s in enumerate(sw):
        g.link(encs["first"], i, s, "on_false")
        g.link(encs["pair"], i, s, "on_true")
        g.link(gt["DO_PAIR"], 0, s, "switch", "BOOLEAN")
    x5 = x4 + 360
    samples = []
    for k, (pos, neg, lat, title) in enumerate(((sw[0], sw[1], sw[2], "Sample 1 · first frame or pair (25 steps)"),
                                                (encs["last"], encs["last"], encs["last"], "Sample 2 · last frame alone (25 steps)"))):
        yy = HY + k * 560
        rep = g.node("RepeatLatentBatch", (x5, yy), (360, 80), [("amount", 4)], title="× VARIATIONS")
        ks = g.node("KSampler", (x5, yy + 120), (360, 300), [("seed", 1940), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                            ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title=title)
        dec = g.node("VAEDecode", (x5, yy + 460), (360, 50), [])
        g.link(lat, 2 if lat is encs["last"] else 0, rep, "samples")
        g.link(gt["VARIATIONS"], 0, rep, "amount", "INT")
        g.link(cache, 0, ks, "model")
        g.link(pos, 0, ks, "positive")
        g.link(neg, 1 if neg is encs["last"] else 0, ks, "negative")
        g.link(rep, 0, ks, "latent_image")
        g.link(gt["SEED"], 0, ks, "seed", "INT")
        g.link(ks, 0, dec, "samples")
        g.link(vae, 0, dec, "vae")
        samples += [rep, ks, dec]
    msets = [g.set_("SAMPLE_1", samples[2], 0, (x5, HY + 1140)), g.set_("SAMPLE_2", samples[5], 0, (x5 + 240, HY + 1140))]
    g.group("Model · Qwen Image 2.1 Edit (25 steps)", [unet, cache, clip, vae] + list(gt.values()) + list(encs.values()) + sw + samples + msets, G_HOOD)

    RX = 1500
    shot = g.node("PrimitiveString", (RX + 260, 0), (480, 70), [("value", "street")], title="SHOT (folder: output/londonww/SHOT/looks/)", style=USER)
    shot_set = g.set_("SHOT", shot, 0, (RX + 780, 40))

    # ---- split the pair back into first and last, at the plate frames' size; pick what to save
    x = 3640
    s1, s2, gf2, gdp, gal2, gt2, gsd, gsh = (g.get(n, (x, HY + i * 50)) for i, n in
                                             enumerate(("SAMPLE_1", "SAMPLE_2", "FIRST", "DO_PAIR", "ALSO_LAST", "TINY", "SEED", "SHOT")))
    hsz = g.node("GetImageSize", (x + 260, HY), (340, 90), [], title="Pair size")
    half = g.node("ComfyMathExpression", (x + 260, HY + 130), (340, 110), [("expression", "floor(a / 2)")], title="Half height", sockets=M1)
    top = g.node("ImageCrop", (x + 260, HY + 280), (340, 170), [("width", 512), ("height", 512), ("x", 0), ("y", 0)], title="Top half = first")
    bot = g.node("ImageCrop", (x + 260, HY + 490), (340, 170), [("width", 512), ("height", 512), ("x", 0), ("y", 0)], title="Bottom half = last")
    fsz = g.node("GetImageSize", (x + 260, HY + 700), (340, 90), [], title="First frame's size")
    up_t = g.node("ImageScale", (x + 640, HY), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "disabled")],
                  title="First → frame size")
    up_b = g.node("ImageScale", (x + 640, HY + 190), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "disabled")],
                  title="Last → frame size")
    looks = g.node("ComfySwitchNode", (x + 640, HY + 380), (340, 100), [("switch", True)], title="Together? top half : sample 1")
    ends_r = g.node("ComfySwitchNode", (x + 640, HY + 520), (340, 100), [("switch", True)], title="Together? bottom half : sample 2")
    ends = g.node("ComfySwitchNode", (x + 640, HY + 660), (340, 100), [("switch", True)], title="ALSO THE LAST FRAME? last : stand-in")
    p_look = strf(g, (x + 1020, HY), "londonww/{b}/looks/s{a}_look", [gsd, gsh], "look file name (with the seed)")
    p_end = strf(g, (x + 1020, HY + 170), "londonww/{b}/looks/s{a}_end", [gsd, gsh], "end file name (with the seed)")
    g.link(s1, 0, hsz, "image")
    g.link(hsz, 1, half, "values.a", "INT")
    for c, yv in ((top, False), (bot, True)):
        g.link(s1, 0, c, "image")
        g.link(hsz, 0, c, "width", "INT")
        g.link(half, 1, c, "height", "INT")
        if yv:
            g.link(half, 1, c, "y", "INT")
    g.link(gf2, 0, fsz, "image")
    for src, up in ((top, up_t), (bot, up_b)):
        g.link(src, 0, up, "image")
        g.link(fsz, 0, up, "width", "INT")
        g.link(fsz, 1, up, "height", "INT")
    g.link(s1, 0, looks, "on_false")
    g.link(up_t, 0, looks, "on_true")
    g.link(gdp, 0, looks, "switch", "BOOLEAN")
    g.link(s2, 0, ends_r, "on_false")
    g.link(up_b, 0, ends_r, "on_true")
    g.link(gdp, 0, ends_r, "switch", "BOOLEAN")
    g.link(gt2, 0, ends, "on_false")
    g.link(ends_r, 0, ends, "on_true")
    g.link(gal2, 0, ends, "switch", "BOOLEAN")
    ssets = [g.set_("LOOKS", looks, 0, (x + 1020, HY + 320)), g.set_("ENDS", ends, 0, (x + 1020, HY + 370)),
             g.set_("LOOK_PREFIX", p_look, 0, (x + 1020, HY + 420)), g.set_("END_PREFIX", p_end, 0, (x + 1020, HY + 470))]
    g.group("Split the pair · first and last at the frames' size", [s1, s2, gf2, gdp, gal2, gt2, gsd, gsh, hsz, half, top, bot, fsz, up_t, up_b, looks,
                                                                     ends_r, ends, p_look, p_end] + ssets, G_HOOD)

    # ---- the contact sheet: the frame and every variation in one row, labelled (v1 = …001.png); the end frames below when made
    x = 5100
    sg = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FIRST", "LOOKS", "LAST", "ENDS", "ALSO_LAST", "SHOT", "SEED", "LOOK"))}
    cs_nodes, rows = list(sg.values()), []
    for r_, (orig, var, labels, t) in enumerate((("FIRST", "LOOKS", ["ORIGINAL"] + [f"v{i}" for i in range(1, 13)], "variations"),
                                                 ("LAST", "ENDS", ["LAST FRAME"] + [f"end v{i}" for i in range(1, 13)], "end frames"))):
        y = HY + 420 * r_
        o_fit = g.node("ImageScale", (x + 260, y), (300, 150), [("upscale_method", "lanczos"), ("width", CELL_W), ("height", CELL_H), ("crop", "center")],
                       title=f"{orig.lower()} frame → {CELL_W} × {CELL_H}")
        v_fit = g.node("ImageScale", (x + 600, y), (300, 150), [("upscale_method", "lanczos"), ("width", CELL_W), ("height", CELL_H), ("crop", "center")],
                       title=f"{t} → {CELL_W} × {CELL_H}")
        both = g.node("ImageBatch", (x + 940, y), (300, 70), [], title=f"Frame + {t}")
        cnt = g.node("GetImageSizeAndCount", (x + 940, y + 110), (300, 120), [], title="How many")
        grid = g.node("ImageConcatFromBatch", (x + 1280, y), (300, 130), [("num_columns", 5), ("match_image_size", False), ("max_resolution", 16384)],
                      title="All in one row")
        lbl = add_label(g, (x + 1620, y), f"Labels above ({t})")
        # only as many labels as pictures: a label line wider than the row would wrap out of sight
        upto = g.node("ComfyMathExpression", (x + 940, y + 270), (300, 110), [("expression", "(a - 1) * 40 + 12")], title="Label characters for this many",
                      sockets=math_sockets(1))
        cut = g.node("StringSubstring", (x + 1280, y + 170), (300, 110), [("string", columns(labels)), ("start", 0), ("end", 52)], title="Labels for this many")
        g.link(cnt, 3, upto, "values.a", "INT")
        g.link(upto, 1, cut, "end", "INT")
        g.link(cut, 0, lbl, "text", "STRING")
        cs_nodes += [upto, cut]
        g.link(sg[orig], 0, o_fit, "image")
        g.link(sg[var], 0, v_fit, "image")
        g.link(o_fit, 0, both, "image1")
        g.link(v_fit, 0, both, "image2")
        g.link(both, 0, cnt, "image")
        g.link(cnt, 0, grid, "images")
        g.link(cnt, 3, grid, "num_columns", "INT")
        g.link(grid, 0, lbl, "image")
        cs_nodes += [o_fit, v_fit, both, cnt, grid, lbl]
        rows.append(lbl)
    stack = g.node("ImageStitch", (x + 2000, HY), (300, 170), [("direction", "down"), ("match_image_size", False), ("spacing_width", 0),
                                                              ("spacing_color", "black")], title="Variations over end frames")
    pick = g.node("ComfySwitchNode", (x + 2000, HY + 210), (300, 100), [("switch", False)], title="ALSO THE LAST FRAME? both rows : variations")
    c_title = strf(g, (x + 2000, HY + 350), "{a}   ·   {b}   ·   seed {c}", [sg["SHOT"], sg["LOOK"], sg["SEED"]], "Sheet title")
    c_top = add_label(g, (x + 2340, HY), "Title on top", font="TTNorms-Black.otf", size=34, height=60)
    p_sheet = strf(g, (x + 2340, HY + 370), "londonww/{a}/looks/s{b}_sheet", [sg["SHOT"], sg["SEED"]], "sheet file name (with the seed)")
    g.link(rows[0], 0, stack, "image1")
    g.link(rows[1], 0, stack, "image2")
    g.link(rows[0], 0, pick, "on_false")
    g.link(stack, 0, pick, "on_true")
    g.link(sg["ALSO_LAST"], 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, c_top, "image")
    g.link(c_title, 0, c_top, "text", "STRING")
    cs_nodes += [stack, pick, c_title, c_top, p_sheet, g.set_("SHEET", c_top, 0, (x + 2340, HY + 540)), g.set_("P_SHEET", p_sheet, 0, (x + 2340, HY + 590))]
    g.group("The contact sheet · the frame and every variation, labelled", cs_nodes, G_HOOD)

    r = {n: g.get(n, (RX, yy)) for n, yy in (("LOOKS", 170), ("SHEET", 790), ("P_SHEET", 840), ("ENDS", 1290), ("LOOK_PREFIX", 1340),
                                             ("END_PREFIX", 1390), ("ALSO_LAST", 1440), ("INSTRUCTION", 1670))}
    pv_l = g.node("PreviewImage", (RX + 260, 170), (1000, 560), [], title="LOOKS · first frame")
    sh = g.node("SaveImage", (RX + 260, 790), (1000, 440), [("filename_prefix", "londonww/looks/sheet")],
                title="CONTACT SHEET · original + every variation, labelled (s…_sheet)")
    sv_l = vhs_png_save(g, (RX + 260, 1290), (480, 320), "s…_look_…png → START LOOK in step 3")
    sv_e = vhs_png_save(g, (RX + 780, 1290), (480, 320), "s…_end_…png → END LOOK in step 3")
    shown = g.node("PreviewAny", (RX + 260, 1670), (1000, 220), [], title="Instruction sent to the model")
    g.link(r["LOOKS"], 0, pv_l, "images")
    g.link(r["SHEET"], 0, sh, "images")
    g.link(r["P_SHEET"], 0, sh, "filename_prefix", "STRING")
    g.link(r["LOOKS"], 0, sv_l, "images")
    g.link(r["LOOK_PREFIX"], 0, sv_l, "filename_prefix", "STRING")
    g.link(r["ENDS"], 0, sv_e, "images")
    g.link(r["END_PREFIX"], 0, sv_e, "filename_prefix", "STRING")
    g.link(r["ALSO_LAST"], 0, sv_e, "save_output", "BOOLEAN")
    g.link(r["INSTRUCTION"], 0, shown, "source")
    g.group("④ Result (saved to output/londonww/SHOT/looks/)", [shot, shot_set] + list(r.values()) + [pv_l, sh, sv_l, sv_e, shown], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **The instruction**: the LOOK's line is pulled from the library (*Format Text* builds the search, *Extract Text* finds it), then EXTRA NOTES and the keep-it-aligned sentence are added. For the pair it starts with *two frames of the same shot… make exactly the same change to both halves*.
- **One by one** (default): sample 1 edits the first frame, sample 2 the last, with the same seed.
- **SAME DAMAGE ON BOTH**: first and last are stacked into one tall picture and edited once, at ~1.4× WORK SIZE so each half keeps the same detail; then cut back in two and scaled to the frames' size. Switches pick the route; the unused one never runs.
- **× VARIATIONS**: the starting latent is repeated, so one run samples several versions. The files are saved by VideoHelperSuite (its *save_output* skips the end frames when ALSO THE LAST FRAME is off); it also leaves a `…_00001.png` copy of variation 1.
- **The contact sheet**: the frame and every variation at 600 × 338 in one row, labelled ORIGINAL, v1, v2… (FreeMono, 40 characters per picture, so the labels line up); with ALSO THE LAST FRAME the end frames make a second row. Saved as `s{seed}_sheet` next to the looks.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Qwen Image 2.1: Apache 2.0. Footage from YouTube is for internal lookdev only.",
        "built_note": """## How this was built

From **2-edit/edit** (Qwen Image 2.1 Edit, 25 steps, cfg 1) with the LOOK dropdown and library from **1-create**.

**Why one by one is the default:** tested on a walk-forward plate (Hampstead), the stacked pair had identical damage, but its last frame kept the *first* frame's framing (the tree that should fill the left edge stayed small), which fights the depth video. Edited one by one, each frame keeps its own layout and the same seed keeps the grade together. An earlier version used the picked look as a *reference image* for the last frame: with two images Qwen 2.1 over-contrasted nearly every seed, so that route is gone.

**Why an edit, not a depth-guided new image** (*3-passes/use-the-passes*): an edit keeps the buildings where they are, so the restyled frames still match the plate's depth in step 3.

**Try this**: *Night raid* on the street shot; SAME DAMAGE ON BOTH on vs off on a short push (compare the rubble); EXTRA NOTES with one big story beat (*the corner building has collapsed into the street*).""",
        "next_note": """## Next →

- **Step 3**: *LondonWW/3-plate-to-video*: the picked `s…_look_…png` as START LOOK, `depth.mp4` from step 1 as DEPTH VIDEO.
- **Held at both ends**: *LondonWW/3c-plate-to-video-matched-end* makes the matching end frame itself.
- **One more pass on a pick**: *2-edit/edit* with a small instruction (*add a barrage balloon top left*).

Results: `output/londonww/SHOT/looks/`: the looks, their end frames and the contact sheet.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


# ============================================================================
# 3 · Plate to video (LTX-2.5 + Union Control IC-LoRA, depth guide, two passes)
# ============================================================================

VIDEO_PROMPT = ("A London street on a bright sunny day, just after a bombing raid. Thin smoke drifts from the ruined buildings and fine dust floats "
                "in the sunlight; the light, sky and colours stay as they are. The camera moves smoothly and steadily through the scene. Photorealistic.\n"
                "Sound: wind, distant sirens, crackling embers, a car alarm far away.")


def plate_to_video():
    g = Graph()
    g.note((-660, -60), (600, 1250), f"""# LondonWW 3 · Plate to video

Makes the **4-second WW2 shot**: it starts on your **start look** and moves the way the **plate** moved, because Lightricks' **Union Control IC-LoRA** follows the plate's **depth video** frame by frame: same camera move, same angle, the WW2 look on top. With sound.

The defaults (FOLLOW THE PLATE on, no end look) gave the most stable, realistic result in testing.

- **FOLLOW THE PLATE** off: first and last frame only: the video goes from the start look to the END LOOK by itself (the prompt describes the move). No depth video needed.
- **USE END LOOK** on: also hold the last frame. A separately made end look can fade in the middle; **3c** makes a matching one for you.

## How to use it
1. **① Start look**: the `s…_look_…png` you picked in step 2.
2. **② Camera move**: FOLLOW THE PLATE + `depth.mp4` from step 1 (same plate as the look), or off.
3. **③ What happens**: atmosphere, camera and sound.
4. **④ Guide, seed, end look**: GUIDE STRENGTH, SEED; END LOOK off (see above).
5. **⑤ SHOT · LOOK NAME · TAKE**: where it's filed.
6. **Run**. Final **1920 × 1080**, 24 fps, in `output/londonww/SHOT/LOOK/TAKE/` with its review sheet and a side-by-side with the plate. A few minutes on the RTX 3090 (two passes).

{PIPELINE}""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/SHOT/looks/s…_look_…png`). The video starts exactly on it.

It must be the restyled **first frame of the same plate** as the depth video, or the first frame and the move won't agree.""")

    y = 620
    n2 = g.note((0, y), (400, 530), """**FOLLOW THE PLATE** (on): follow the **full video**: the move, the angle and the building shapes come from **DEPTH VIDEO**, `depth.mp4` from step 1 (download it there: right-click the video → Save, then upload it here). The first 97 frames (4 s at 24 fps) are used.

**Off**: **first and last frame only**: the depth video is ignored, and LTX moves from the START LOOK to the END LOOK on its own, steered by the prompt's camera words. Use it for stills, or when the plate's move fights the new look.""" + PLATE_NOTE, title="Camera move")
    follow = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="FOLLOW THE PLATE", style=USER)
    depth = g.node("LoadVideo", (CX, y + 110), (290, 400), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    plate = g.node("LoadVideo", (CX + 310, y + 110), (290, 400), [("file", PLATE_CLIP), ("upload", "image")], title="PLATE (review sheet)", style=USER)
    s2 = [g.set_("FOLLOW", follow, 0, (CX, y + 560)), g.set_("DEPTH_VIDEO", depth, 0, (CX + 260, y + 560)), g.set_("PLATE_VIDEO", plate, 0, (CX, y + 610))]
    g.group("② Camera move (follow the plate, or first → last)", [n2, follow, depth, plate] + s2, G_STEP)

    y = 1360
    n3 = g.note((0, y), (400, 460), """Describe the **atmosphere** and the **sound**, not the layout: the start look already shows the place, and the depth already sets the move. **Match the look's light**: with a *same light* look keep *sunny*; with a 1940 look describe grey haze, smoke and a period film look.

- **Motion in the scene**: drifting smoke, embers, dust, a flickering fire, rain.
- **Camera**: name the plate's move (*slow walk forward down the street*, *the drone drifts forward and tilts down*). Following the plate, it keeps the prompt from arguing with the depth; first → last, it **is** the move.
- **Sound**: wind, crackling fire, distant sirens or bells, an aircraft drone overhead.""", title="How to write it")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (520, 300), [("value", VIDEO_PROMPT)], title="PROMPT", style=USER)
    s3 = g.set_("PROMPT", prompt, 0, (CX, y + 330))
    g.group("③ What happens", [n3, prompt, s3], G_STEP)

    y = 2040
    n4 = g.note((0, y), (400, 560), """**GUIDE STRENGTH** (0.7): how tightly the video follows the plate's depth. **Higher** (0.9–1.0) = the move and the building shapes lock to the plate; **lower** (0.5–0.6) = more freedom for what the WW2 look changed (rubble piles, a collapsed roof), with a looser move.

**SEED**: another take.

**USE END LOOK** (off) + **END LOOK**: also end on a picture. Off (default) the depth alone carries your look to the end: the steadiest result. On with a separately made end look (`s…_end_…png` from step 2), the video can fade between two slightly different pictures in the middle; for a matching end frame use **3c**. Needed when FOLLOW THE PLATE is off.""", title="Guide, seed, end")
    gstr = g.node("PrimitiveFloat", (CX, y), (440, 80), [("value", 0.7)], title="GUIDE STRENGTH", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 120), (440, 90), [("value", 1940), ("control_after_generate", "randomize")], title="SEED", style=USER)
    use_end = g.node("PrimitiveBoolean", (CX, y + 250), (440, 70), [("value", False)], title="USE END LOOK", style=USER)
    end = g.node("LoadImage", (CX + 480, y), (400, 380), [("image", END_IMAGE), ("upload", "image")], title="END LOOK", style=USER)
    sets4 = [g.set_("GUIDE_STRENGTH", gstr, 0, (CX, y + 360)), g.set_("SEED", seed, 0, (CX + 260, y + 360)), g.set_("USE_END", use_end, 0, (CX, y + 410)),
             g.set_("END", end, 0, (CX + 480, y + 420))]
    g.group("④ Guide, seed, end look", [n4, gstr, seed, use_end, end] + sets4, G_STEP)

    # ---- inputs prepared: the look at the final size, the depth at the first pass's size, 97 frames
    HY = 2760
    W, H = 1024, 576          # pass 1 (multiples of 64: the union LoRA reads its guide at half size); pass 2 = 2048 × 1152
    sharpen_group(g, 0, HY + 1600)
    gl, ge, gdv = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("LOOK_S", "END_S", "DEPTH_VIDEO")))
    l_fit = g.node("ImageScale", (260, HY), (340, 150), [("upscale_method", "lanczos"), ("width", 2 * W), ("height", 2 * H), ("crop", "center")],
                   title=f"Start look → {2 * W} × {2 * H}")
    l_pre = g.node("LTXVPreprocess", (260, HY + 190), (340, 80), [("img_compression", 18)], title="Light compression (like video)")
    e_fit = g.node("ImageScale", (260, HY + 310), (340, 150), [("upscale_method", "lanczos"), ("width", 2 * W), ("height", 2 * H), ("crop", "center")],
                   title="End look → same size")
    e_pre = g.node("LTXVPreprocess", (260, HY + 500), (340, 80), [("img_compression", 18)], title="Light compression")
    comps = g.node("GetVideoComponents", (260, HY + 620), (340, 140), [], title="Depth video → frames")
    d_fit = g.node("ImageScale", (260, HY + 800), (340, 150), [("upscale_method", "lanczos"), ("width", W), ("height", H), ("crop", "center")],
                   title=f"Depth → {W} × {H}")
    d_take = g.node("ImageFromBatch", (260, HY + 990), (340, 100), [("batch_index", 0), ("length", 97)], title="First 97 frames (4 s)")
    g.link(gl, 0, l_fit, "image")
    g.link(l_fit, 0, l_pre, "image")
    g.link(ge, 0, e_fit, "image")
    g.link(e_fit, 0, e_pre, "image")
    g.link(gdv, 0, comps, "video")
    g.link(comps, 0, d_fit, "image")
    g.link(d_fit, 0, d_take, "image")
    psets = [g.set_("START_IMG", l_pre, 0, (260, HY + 1130)), g.set_("END_IMG", e_pre, 0, (520, HY + 1130)), g.set_("GUIDE", d_take, 0, (260, HY + 1180))]
    g.group("Inputs · sizes and 97 frames", [gl, ge, gdv, l_fit, l_pre, e_fit, e_pre, comps, d_fit, d_take] + psets, G_HOOD)

    x = 820
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(LTX, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, HY + 130), (420, 100), [("lora_name", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"), ("strength_model", 1.0)],
                  title="Union Control IC-LoRA (depth)",
                  models=hf("Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, HY + 270), (420, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  title="Text model (Gemma 4 12B)", models=hf(LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, HY + 420), (420, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], title="Video VAE",
                  models=hf(LTX, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, HY + 520), (420, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], title="Audio VAE",
                  models=hf(LTX, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    up_m = g.node("LatentUpscaleModelLoader", (x, HY + 620), (420, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                  title="2× latent upscaler", models=hf(LTX, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))
    fps = g.node("PrimitiveFloat", (x, HY + 720), (420, 80), [("value", float(FPS))], title="FPS")
    g.link(unet, 0, lora, "model")

    # pass 1: start frame in place, optional end frame, the depth video as the IC-LoRA guide
    x2 = 1280
    gp, gsi, gei, gg, ggs, gue, gsd, gfo = (g.get(n, (x2, HY + i * 50)) for i, n in
                                            enumerate(("PROMPT", "START_IMG", "END_IMG", "GUIDE", "GUIDE_STRENGTH", "USE_END", "SEED", "FOLLOW")))
    x3 = x2 + 260
    pos = g.node("CLIPTextEncode", (x3, HY), (360, 120), [("text", "")], title="Encode prompt")
    neg = g.node("CLIPTextEncode", (x3, HY + 160), (360, 120), [("text", "")], title="Empty negative (cfg 1)")
    cond = g.node("LTXVConditioning", (x3, HY + 320), (360, 100), [("frame_rate", float(FPS))])
    empty = g.node("EmptyLTXVLatentVideo", (x3, HY + 460), (360, 150), [("width", W), ("height", H), ("length", 97), ("batch_size", 1)],
                   title=f"Empty video, {W} × {H}, 97 frames")
    i2v1 = g.node("LTXVImgToVideoInplace", (x3, HY + 650), (360, 130), [("strength", 1.0), ("bypass", False)], title="Start look in place (1.0)")
    endg = g.node("LTXVAddGuide", (x3, HY + 820), (360, 200), [("frame_idx", -1), ("strength", 1.0)], title="End look on the last frame")
    g.link(clip, 0, pos, "clip")
    g.link(gp, 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(fps, 0, cond, "frame_rate", "FLOAT")
    g.link(vvae, 0, i2v1, "vae")
    g.link(gsi, 0, i2v1, "image")
    g.link(empty, 0, i2v1, "latent")
    g.link(cond, 0, endg, "positive")
    g.link(cond, 1, endg, "negative")
    g.link(vvae, 0, endg, "vae")
    g.link(i2v1, 0, endg, "latent")
    g.link(gei, 0, endg, "image")

    x4 = x3 + 400
    sw = [g.node("ComfySwitchNode", (x4, HY + i * 130), (320, 100), [("switch", False)], title=f"USE END LOOK? · {part}")
          for i, part in enumerate(("positive", "negative", "latent"))]
    for i, s in enumerate(sw):
        g.link((cond if i < 2 else i2v1), (i if i < 2 else 0), s, "on_false")
        g.link(endg, i, s, "on_true")
        g.link(gue, 0, s, "switch", "BOOLEAN")
    guide = g.node("LTXAddVideoICLoRAGuide", (x4, HY + 400), (320, 340), [("frame_idx", 0), ("strength", 0.7), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", False), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)],
                   title="Depth video as the IC-LoRA guide")
    aud = g.node("LTXVEmptyLatentAudio", (x4, HY + 780), (320, 130), [("frames_number", 97), ("frame_rate", float(FPS)), ("batch_size", 1)], title="Empty audio")
    cat1 = g.node("LTXVConcatAVLatent", (x4, HY + 950), (320, 70), [])
    g.link(sw[0], 0, guide, "positive")
    g.link(sw[1], 0, guide, "negative")
    g.link(vvae, 0, guide, "vae")
    g.link(sw[2], 0, guide, "latent")
    g.link(gg, 0, guide, "image")
    g.link(ggs, 0, guide, "strength", "FLOAT")
    g.link(lora, 1, guide, "latent_downscale_factor", "FLOAT")
    g.link(avae, 0, aud, "audio_vae")
    g.link(fps, 0, aud, "frame_rate")
    # FOLLOW THE PLATE off: skip the IC-LoRA and its depth guide (first → last frame only)
    msw = g.node("ComfySwitchNode", (x3, HY + 1060), (360, 100), [("switch", True)], title="FOLLOW? LTX + IC-LoRA : LTX alone")
    fsw = [g.node("ComfySwitchNode", (x4, HY + 1060 + i * 130), (320, 100), [("switch", True)], title=f"FOLLOW? depth guide : first → last · {part}")
           for i, part in enumerate(("positive", "negative", "latent"))]
    g.link(unet, 0, msw, "on_false")
    g.link(lora, 0, msw, "on_true")
    g.link(gfo, 0, msw, "switch", "BOOLEAN")
    for i, s_ in enumerate(fsw):
        g.link(sw[i], 0, s_, "on_false")
        g.link(guide, i, s_, "on_true")
        g.link(gfo, 0, s_, "switch", "BOOLEAN")
    g.link(fsw[2], 0, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")

    x5 = x4 + 360
    cfg1 = g.node("CFGGuider", (x5, HY), (340, 130), [("cfg", 1.0)])
    noise1 = g.node("RandomNoise", (x5, HY + 170), (340, 90), [("noise_seed", 1940), ("control_after_generate", "fixed")])
    samp = g.node("KSamplerSelect", (x5, HY + 300), (340, 60), [("sampler_name", "euler_ancestral")])
    sig1 = g.node("ManualSigmas", (x5, HY + 400), (340, 100), [("sigmas", LTX_SIGMAS)], title="Pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (x5, HY + 540), (340, 140), [], title=f"Pass 1 ({W} × {H})")
    sep1 = g.node("LTXVSeparateAVLatent", (x5, HY + 720), (340, 70), [])
    crop = g.node("LTXVCropGuides", (x5, HY + 830), (340, 100), [], title="Remove the guide frames")
    g.link(msw, 0, cfg1, "model")
    g.link(fsw[0], 0, cfg1, "positive")
    g.link(fsw[1], 0, cfg1, "negative")
    g.link(gsd, 0, noise1, "noise_seed", "INT")
    g.link(noise1, 0, sca1, "noise")
    g.link(cfg1, 0, sca1, "guider")
    g.link(samp, 0, sca1, "sampler")
    g.link(sig1, 0, sca1, "sigmas")
    g.link(cat1, 0, sca1, "latent_image")
    g.link(sca1, 0, sep1, "av_latent")
    g.link(fsw[0], 0, crop, "positive")
    g.link(fsw[1], 0, crop, "negative")
    g.link(sep1, 0, crop, "latent")

    # pass 2: 2× in latent space, start look again (and the end look again, USE END LOOK), 3 refine steps; no depth guide (motion is set)
    x6 = x5 + 380
    ups = g.node("LTXVLatentUpsampler", (x6, HY), (340, 100), [], title="2× upscale (in latent space)")
    i2v2 = g.node("LTXVImgToVideoInplace", (x6, HY + 140), (340, 130), [("strength", 1.0), ("bypass", False)], title="Start look again (1.0)")
    cat2 = g.node("LTXVConcatAVLatent", (x6, HY + 310), (340, 70), [])
    cfg2 = g.node("CFGGuider", (x6, HY + 420), (340, 130), [("cfg", 1.0)])
    noise2 = g.node("RandomNoise", (x6, HY + 590), (340, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    sig2 = g.node("ManualSigmas", (x6, HY + 720), (340, 100), [("sigmas", "0.909375, 0.725, 0.421875, 0.0")], title="Pass 2: 3 refine steps")
    sca2 = g.node("SamplerCustomAdvanced", (x6, HY + 860), (340, 140), [], title=f"Pass 2 ({2 * W} × {2 * H})")
    g.link(crop, 2, ups, "samples")
    g.link(up_m, 0, ups, "upscale_model")
    g.link(vvae, 0, ups, "vae")
    g.link(vvae, 0, i2v2, "vae")
    g.link(gsi, 0, i2v2, "image")
    g.link(ups, 0, i2v2, "latent")
    # the end look again in pass 2: without it the 3 refine steps (from sigma 0.91) wash the end look out
    endg2 = g.node("LTXVAddGuide", (x6, HY + 1040), (340, 200), [("frame_idx", -1), ("strength", 1.0)], title="End look again (pass 2)")
    g.link(crop, 0, endg2, "positive")
    g.link(crop, 1, endg2, "negative")
    g.link(vvae, 0, endg2, "vae")
    g.link(i2v2, 0, endg2, "latent")
    g.link(gei, 0, endg2, "image")
    sw2 = [g.node("ComfySwitchNode", (x6 + 380, HY + 800 + i * 130), (340, 100), [("switch", False)], title=f"USE END LOOK? · pass 2 {part}")
           for i, part in enumerate(("positive", "negative", "latent"))]
    for i, s_ in enumerate(sw2):
        g.link((crop if i < 2 else i2v2), (i if i < 2 else 0), s_, "on_false")
        g.link(endg2, i, s_, "on_true")
        g.link(gue, 0, s_, "switch", "BOOLEAN")
    g.link(sw2[2], 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(msw, 0, cfg2, "model")
    g.link(sw2[0], 0, cfg2, "positive")
    g.link(sw2[1], 0, cfg2, "negative")
    g.link(noise2, 0, sca2, "noise")
    g.link(cfg2, 0, sca2, "guider")
    g.link(samp, 0, sca2, "sampler")
    g.link(sig2, 0, sca2, "sigmas")
    g.link(cat2, 0, sca2, "latent_image")

    x7 = x6 + 380
    sep2 = g.node("LTXVSeparateAVLatent", (x7, HY), (340, 70), [])
    vdec = g.node("VAEDecodeTiled", (x7, HY + 110), (340, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)],
                  title="Decode frames (tiled)")
    hd = g.node("ImageScale", (x7, HY + 300), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "disabled")],
                title="→ 1920 × 1080")
    adec = g.node("LTXVAudioVAEDecode", (x7, HY + 490), (340, 70), [], title="Decode sound")
    video = g.node("CreateVideo", (x7, HY + 600), (340, 100), [("fps", float(FPS))], title="Frames + sound → video (24 fps)")
    crop2 = g.node("LTXVCropGuides", (x7, HY + 1190), (340, 100), [], title="Remove the end guide frame")
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sw2[0], 0, crop2, "positive")
    g.link(sw2[1], 0, crop2, "negative")
    g.link(sep2, 0, crop2, "latent")
    g.link(crop2, 2, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(vdec, 0, hd, "image")
    g.link(sep2, 1, adec, "samples")
    g.link(avae, 0, adec, "audio_vae")
    g.link(hd, 0, video, "images")
    g.link(adec, 0, video, "audio")
    vsets = [g.set_("VIDEO", video, 0, (x7, HY + 740))]
    g.group("Model · LTX-2.5 + Union Control (pass 1 guided by depth, pass 2 2× refine)",
            [unet, lora, clip, vvae, avae, up_m, fps, gp, gsi, gei, gg, ggs, gue, gsd, gfo, pos, neg, cond, empty, i2v1, endg, msw] + sw + fsw
            + [guide, aud, cat1, cfg1, noise1, samp, sig1, sca1, sep1, crop, ups, i2v2, endg2] + sw2 + [cat2, cfg2, noise2, sig2, sca2,
               sep2, vdec, hd, adec, video, crop2] + vsets, G_HOOD)

    RX = 1100
    names = name_controls(g, RX + 260, 0, "ltx")
    review_group(g, 0, HY + 2600, [("VIDEO", "")], "{a}   ·   LTX-2.5 + Union Control   ·   seed {b}", ["NAME", "SEED"],
                 "# {a}\n\nLondonWW 3 · LTX-2.5 + Union Control IC-LoRA\n\n- Follow the plate: {b}\n- Guide strength: {c}\n- Use end look: {d}\n"
                 "- Sharpen look: {e}\n- Seed: {f}\n\n## Prompt\n\n{g}\n", ["NAME", "FOLLOW", "GUIDE_STRENGTH", "USE_END", "SHARPEN", "SEED", "PROMPT"],
                 REVIEW_PREFIXES)
    rv, rp, rg = g.get("VIDEO", (RX, 170)), g.get("P_VIDEO", (RX, 220)), g.get("GUIDE", (RX, 870))
    sv = g.node("SaveVideo", (RX + 260, 170), (1000, 640), [("filename_prefix", "londonww/video/ww2"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT (output/londonww/SHOT/LOOK/TAKE/)")
    g_first = g.node("ImageFromBatch", (RX + 260, 870), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    pv = g.node("PreviewImage", (RX + 640, 870), (620, 400), [], title="The depth it followed (first frame; FOLLOW THE PLATE on)")
    g.link(rv, 0, sv, "video")
    g.link(rp, 0, sv, "filename_prefix", "STRING")
    g.link(rg, 0, g_first, "image")
    g.link(g_first, 0, pv, "images")
    g.group("⑤ Result · filed as SHOT / LOOK / TAKE", names + [rv, rp, rg, sv, g_first, pv] + review_results(g, RX + 1300, 170), G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Inputs**: the start look (and end look) **sharpened by SeedVR2** (SHARPEN LOOK), scaled to the final 2048 × 1152 and lightly compressed like a video frame; the depth video cut to 97 frames at the first pass's 1024 × 576.
- **Pass 1** (1024 × 576, 8 distilled steps): the start look placed in the first frame, the end look added as a guide on the last frame, and (FOLLOW THE PLATE) the **depth video attached as the Union Control IC-LoRA guide** at GUIDE STRENGTH. Off, switches skip the IC-LoRA and the guide: plain LTX-2.5 first → last frame. Video and sound are sampled together.
- The guide frames are cropped off, the video latent is enlarged **2× in latent space**, the start look is placed again (and the end look added again), and **pass 2** refines for 3 steps (no depth guide: the motion is already set). Without the end look in pass 2 its refine steps wash the end look out.
- **Decode** (tiled, to fit the 3090), scale to **1920 × 1080**, join with the sound at 24 fps.
- **The review**: the plate and the shot are cut to the frames both have; every nth frame gives **5 moments** from start to end, each 600 × 338, the times on top (FreeMono, so they line up with the columns) and the take's name on each row. The plate | shot side-by-side gets the shot's sound. File names are built from SHOT, LOOK NAME and TAKE.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": LTX_LICENSE + " SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

From Lightricks' example **LTX-2.5 IC-LoRA Union Control (distilled)** in the ComfyUI-LTXVideo pack, unpacked, with the same two-stage recipe and sigma lists. Changed: the int8 transformer and text model (fit the 3090); the control signal is **Depth Pro 2** depth made in step 1 (the example runs Video Depth Anything on the reference clip); a fixed 16:9 size and 4 s; an optional end-frame guide; the API-key prompt enhancer left out.

The Union LoRA is from LTX-2.3 and is used on LTX-2.5 as in Lightricks' own example. It reads its guide at half size (*ref0.5*), so the first pass is 1024 × 576 (both multiples of 64).

**Try this**: FOLLOW THE PLATE on vs off on the same pair and SEED (same move? same angle?); GUIDE STRENGTH 0.5 vs 0.9; the drone plate with *Aerial damage survey*.""",
        "next_note": """## Next →

- **Compare with the plate**: the review sheet and `…_vs_plate.mp4`: same move?
- **Sharper final**: **7-finish/upscale-video** (SeedVR2).
- **HDR / ACES for the grade**: **7-finish/hdr-video-ltx** or **7-finish/hdr-aces**.
- **Another look on the same move**: back to step 2, keep the depth video.
- **Hold the last second too**: **3c-plate-to-video-matched-end** (this, run twice).

Results: `output/londonww/SHOT/LOOK/TAKE/`.""",
    }, hood_y=HY, right_x=RX + 2600)
    return g


# ============================================================================
# 3c · Plate to video with a matching end frame (two LTX runs: start only → its last frame → start + end)
# ============================================================================

def ltx_pass(g, x0, y0, tag, start, end=None):
    """One full LTX-2.5 shot following the depth video (pass 1 at 1024 × 576 with the IC-LoRA guide, pass 2 2× refine, decode).
    Reads the shared loaders and inputs by name; `start` / `end` name the prepared look images. Returns (frames 2048 × 1152, video, nodes)."""
    W, H = 1024, 576
    names = ["PROMPT", start, "GUIDE", "GUIDE_STRENGTH", "SEED", "LTX_MODEL", "LTX_FACTOR", "LTX_CLIP", "LTX_VVAE", "LTX_AVAE", "LTX_UPSCALER", "LTX_FPS"]
    if end:
        names.append(end)
    gt = {n: g.get(n, (x0, y0 + i * 50)) for i, n in enumerate(names)}
    vvae, model = gt["LTX_VVAE"], gt["LTX_MODEL"]
    c1 = x0 + 260
    pos = g.node("CLIPTextEncode", (c1, y0), (360, 120), [("text", "")], title=f"{tag}: encode prompt")
    neg = g.node("CLIPTextEncode", (c1, y0 + 160), (360, 120), [("text", "")], title="Empty negative (cfg 1)")
    cond = g.node("LTXVConditioning", (c1, y0 + 320), (360, 100), [("frame_rate", float(FPS))])
    empty = g.node("EmptyLTXVLatentVideo", (c1, y0 + 460), (360, 150), [("width", W), ("height", H), ("length", 97), ("batch_size", 1)],
                   title=f"Empty video, {W} × {H}, 97 frames")
    i2v1 = g.node("LTXVImgToVideoInplace", (c1, y0 + 650), (360, 130), [("strength", 1.0), ("bypass", False)], title="Start look in place (1.0)")
    for c in (pos, neg):
        g.link(gt["LTX_CLIP"], 0, c, "clip")
    g.link(gt["PROMPT"], 0, pos, "text", "STRING")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(gt["LTX_FPS"], 0, cond, "frame_rate", "FLOAT")
    g.link(vvae, 0, i2v1, "vae")
    g.link(gt[start], 0, i2v1, "image")
    g.link(empty, 0, i2v1, "latent")
    nodes = list(gt.values()) + [pos, neg, cond, empty, i2v1]
    p_pos, p_neg, p_lat = (cond, 0), (cond, 1), (i2v1, 0)
    if end:
        endg = g.node("LTXVAddGuide", (c1, y0 + 820), (360, 200), [("frame_idx", -1), ("strength", 1.0)], title="End frame on the last frame")
        g.link(cond, 0, endg, "positive")
        g.link(cond, 1, endg, "negative")
        g.link(vvae, 0, endg, "vae")
        g.link(i2v1, 0, endg, "latent")
        g.link(gt[end], 0, endg, "image")
        p_pos, p_neg, p_lat = (endg, 0), (endg, 1), (endg, 2)
        nodes.append(endg)
    c2 = c1 + 400
    guide = g.node("LTXAddVideoICLoRAGuide", (c2, y0), (320, 340), [("frame_idx", 0), ("strength", 0.7), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", False), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)],
                   title="Depth video as the IC-LoRA guide")
    aud = g.node("LTXVEmptyLatentAudio", (c2, y0 + 380), (320, 130), [("frames_number", 97), ("frame_rate", float(FPS)), ("batch_size", 1)], title="Empty audio")
    cat1 = g.node("LTXVConcatAVLatent", (c2, y0 + 550), (320, 70), [])
    g.link(p_pos[0], p_pos[1], guide, "positive")
    g.link(p_neg[0], p_neg[1], guide, "negative")
    g.link(vvae, 0, guide, "vae")
    g.link(p_lat[0], p_lat[1], guide, "latent")
    g.link(gt["GUIDE"], 0, guide, "image")
    g.link(gt["GUIDE_STRENGTH"], 0, guide, "strength", "FLOAT")
    g.link(gt["LTX_FACTOR"], 0, guide, "latent_downscale_factor", "FLOAT")
    g.link(gt["LTX_AVAE"], 0, aud, "audio_vae")
    g.link(gt["LTX_FPS"], 0, aud, "frame_rate")
    g.link(guide, 2, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")
    c3 = c2 + 360
    cfg1 = g.node("CFGGuider", (c3, y0), (340, 130), [("cfg", 1.0)])
    noise1 = g.node("RandomNoise", (c3, y0 + 170), (340, 90), [("noise_seed", 1940), ("control_after_generate", "fixed")])
    samp = g.node("KSamplerSelect", (c3, y0 + 300), (340, 60), [("sampler_name", "euler_ancestral")])
    sig1 = g.node("ManualSigmas", (c3, y0 + 400), (340, 100), [("sigmas", LTX_SIGMAS)], title="Pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (c3, y0 + 540), (340, 140), [], title=f"{tag} · pass 1 ({W} × {H})")
    sep1 = g.node("LTXVSeparateAVLatent", (c3, y0 + 720), (340, 70), [])
    crop = g.node("LTXVCropGuides", (c3, y0 + 830), (340, 100), [], title="Remove the guide frames")
    g.link(model, 0, cfg1, "model")
    g.link(guide, 0, cfg1, "positive")
    g.link(guide, 1, cfg1, "negative")
    g.link(gt["SEED"], 0, noise1, "noise_seed", "INT")
    g.link(noise1, 0, sca1, "noise")
    g.link(cfg1, 0, sca1, "guider")
    g.link(samp, 0, sca1, "sampler")
    g.link(sig1, 0, sca1, "sigmas")
    g.link(cat1, 0, sca1, "latent_image")
    g.link(sca1, 0, sep1, "av_latent")
    g.link(guide, 0, crop, "positive")
    g.link(guide, 1, crop, "negative")
    g.link(sep1, 0, crop, "latent")
    c4 = c3 + 380
    ups = g.node("LTXVLatentUpsampler", (c4, y0), (340, 100), [], title="2× upscale (in latent space)")
    i2v2 = g.node("LTXVImgToVideoInplace", (c4, y0 + 140), (340, 130), [("strength", 1.0), ("bypass", False)], title="Start look again (1.0)")
    cat2 = g.node("LTXVConcatAVLatent", (c4, y0 + 310), (340, 70), [])
    cfg2 = g.node("CFGGuider", (c4, y0 + 420), (340, 130), [("cfg", 1.0)])
    noise2 = g.node("RandomNoise", (c4, y0 + 590), (340, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    sig2 = g.node("ManualSigmas", (c4, y0 + 720), (340, 100), [("sigmas", "0.909375, 0.725, 0.421875, 0.0")], title="Pass 2: 3 refine steps")
    sca2 = g.node("SamplerCustomAdvanced", (c4, y0 + 860), (340, 140), [], title=f"{tag} · pass 2 ({2 * W} × {2 * H})")
    g.link(crop, 2, ups, "samples")
    g.link(gt["LTX_UPSCALER"], 0, ups, "upscale_model")
    g.link(vvae, 0, ups, "vae")
    g.link(vvae, 0, i2v2, "vae")
    g.link(gt[start], 0, i2v2, "image")
    g.link(ups, 0, i2v2, "latent")
    p2_pos, p2_neg, p2_lat = (crop, 0), (crop, 1), (i2v2, 0)
    if end:  # the end frame again in pass 2, or its refine steps wash it out
        endg2 = g.node("LTXVAddGuide", (c4, y0 + 1040), (340, 200), [("frame_idx", -1), ("strength", 1.0)], title="End frame again (pass 2)")
        g.link(crop, 0, endg2, "positive")
        g.link(crop, 1, endg2, "negative")
        g.link(vvae, 0, endg2, "vae")
        g.link(i2v2, 0, endg2, "latent")
        g.link(gt[end], 0, endg2, "image")
        p2_pos, p2_neg, p2_lat = (endg2, 0), (endg2, 1), (endg2, 2)
        nodes.append(endg2)
    g.link(p2_lat[0], p2_lat[1], cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(model, 0, cfg2, "model")
    g.link(p2_pos[0], p2_pos[1], cfg2, "positive")
    g.link(p2_neg[0], p2_neg[1], cfg2, "negative")
    g.link(noise2, 0, sca2, "noise")
    g.link(cfg2, 0, sca2, "guider")
    g.link(samp, 0, sca2, "sampler")
    g.link(sig2, 0, sca2, "sigmas")
    g.link(cat2, 0, sca2, "latent_image")
    c5 = c4 + 380
    sep2 = g.node("LTXVSeparateAVLatent", (c5, y0), (340, 70), [])
    vdec = g.node("VAEDecodeTiled", (c5, y0 + 110), (340, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)],
                  title="Decode frames (tiled)")
    hd = g.node("ImageScale", (c5, y0 + 300), (340, 150), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "disabled")],
                title="→ 1920 × 1080")
    adec = g.node("LTXVAudioVAEDecode", (c5, y0 + 490), (340, 70), [], title="Decode sound")
    video = g.node("CreateVideo", (c5, y0 + 600), (340, 100), [("fps", float(FPS))], title="Frames + sound → video (24 fps)")
    g.link(sca2, 0, sep2, "av_latent")
    if end:
        crop2 = g.node("LTXVCropGuides", (c5, y0 + 760), (340, 100), [], title="Remove the end guide frame")
        g.link(p2_pos[0], p2_pos[1], crop2, "positive")
        g.link(p2_neg[0], p2_neg[1], crop2, "negative")
        g.link(sep2, 0, crop2, "latent")
        g.link(crop2, 2, vdec, "samples")
        nodes.append(crop2)
    else:
        g.link(sep2, 0, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(vdec, 0, hd, "image")
    g.link(sep2, 1, adec, "samples")
    g.link(gt["LTX_AVAE"], 0, adec, "audio_vae")
    g.link(hd, 0, video, "images")
    g.link(adec, 0, video, "audio")
    nodes += [guide, aud, cat1, cfg1, noise1, samp, sig1, sca1, sep1, crop, ups, i2v2, cat2, cfg2, noise2, sig2, sca2, sep2, vdec, hd, adec, video]
    return hd, video, nodes


def plate_to_video_matched():
    g = Graph()
    g.note((-660, -60), (600, 1400), f"""# LondonWW 3c · Plate to video, matching end frame

The same shot as **3-plate-to-video** (start look + the plate's depth), made in **two runs** so the last second is held too:

1. **Run A**: start look only, following the plate (step 3's default). Its **last frame** has *your* look **and** the plate's real last framing, because the video carried the look along the move.
2. That last frame (sharpened) becomes the **end frame**.
3. **Run B**: the same, now held at both ends.

**Why not an end frame from step 2?** A separately made end look never quite matches the start (other rubble, other smoke, sometimes other framing), and the video fades between the two in the middle. Edit models can't fix it either: told to match the start look, they also copy its framing. Making the end frame *from the video* is the only way here that matches both.

## How to use it
1. **① Start look**: the look you picked in step 2.
2. **② Depth video**: `depth.mp4` from step 1.
3. **③ What happens** and **④ Guide, seed**: as in step 3.
4. **⑤ SHOT · LOOK NAME · TAKE**: where it's filed.
5. **Run**: ~5–6 min on the RTX 3090 (two shots). Both are saved in `output/londonww/SHOT/LOOK/TAKE/`: `SHOT_LOOK_TAKE_…` (run B) and `…_runA_…` (= step 3's result), with the end frame it made and a review sheet of the plate, run A and run B.

{PIPELINE}""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/SHOT/looks/s…_look_…png`), the restyled **first frame of the same plate** as the depth video.

No END LOOK here: it is made from run A.""")

    y = 620
    n2 = g.note((0, y), (400, 420), """**DEPTH VIDEO**: `depth.mp4` from step 1 (download it there: right-click the video → Save, then upload it here). Both runs follow it: the move, the angle and the building shapes. The first 97 frames (4 s at 24 fps) are used.""" + PLATE_NOTE, title="Depth video")
    depth = g.node("LoadVideo", (CX, y), (290, 400), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    plate = g.node("LoadVideo", (CX + 310, y), (290, 400), [("file", PLATE_CLIP), ("upload", "image")], title="PLATE (review sheet)", style=USER)
    g.group("② Depth video (the camera move) and plate", [n2, depth, plate, g.set_("DEPTH_VIDEO", depth, 0, (CX, y + 450)),
                                                         g.set_("PLATE_VIDEO", plate, 0, (CX + 260, y + 450))], G_STEP)

    y = 1240
    n3 = g.note((0, y), (400, 460), """Describe the **atmosphere** and the **sound**, not the layout: the start look already shows the place, and the depth already sets the move. **Match the look's light**: with a *same light* look keep *sunny*; with a 1940 look describe grey haze, smoke and a period film look.

- **Motion in the scene**: drifting smoke, embers, dust, a flickering fire.
- **Camera**: name the plate's move (*slow walk forward down the street*) so the prompt doesn't argue with the depth.
- **Sound**: wind, crackling fire, distant sirens or bells.""", title="How to write it")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (520, 300), [("value", VIDEO_PROMPT)], title="PROMPT", style=USER)
    g.group("③ What happens", [n3, prompt, g.set_("PROMPT", prompt, 0, (CX, y + 330))], G_STEP)

    y = 1840
    n4 = g.note((0, y), (400, 340), """**GUIDE STRENGTH** (0.7): how tightly both runs follow the plate's depth. Higher = the move and shapes lock to the plate; lower = more room for what the WW2 look changed.

**SEED**: another take (both runs use it).""", title="Guide, seed")
    gstr = g.node("PrimitiveFloat", (CX, y), (440, 80), [("value", 0.7)], title="GUIDE STRENGTH", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 120), (440, 90), [("value", 1940), ("control_after_generate", "randomize")], title="SEED", style=USER)
    g.group("④ Guide, seed", [n4, gstr, seed, g.set_("GUIDE_STRENGTH", gstr, 0, (CX, y + 250)), g.set_("SEED", seed, 0, (CX + 260, y + 250))], G_STEP)

    HY = 2400
    W, H = 1024, 576
    # start look sharpened (SeedVR2 loaders shared with the end frame's sharpening below)
    sharpen_group(g, 0, HY + 1350, items=(("LOOK", "LOOK_S", "Start look"),), title="Sharpen the start look · SeedVR2 7B, 2× (SHARPEN LOOK)", share=True)
    gl, gdv = g.get("LOOK_S", (0, HY)), g.get("DEPTH_VIDEO", (0, HY + 50))
    l_fit = g.node("ImageScale", (260, HY), (340, 150), [("upscale_method", "lanczos"), ("width", 2 * W), ("height", 2 * H), ("crop", "center")],
                   title=f"Start look → {2 * W} × {2 * H}")
    l_pre = g.node("LTXVPreprocess", (260, HY + 190), (340, 80), [("img_compression", 18)], title="Light compression (like video)")
    comps = g.node("GetVideoComponents", (260, HY + 310), (340, 140), [], title="Depth video → frames")
    d_fit = g.node("ImageScale", (260, HY + 490), (340, 150), [("upscale_method", "lanczos"), ("width", W), ("height", H), ("crop", "center")],
                   title=f"Depth → {W} × {H}")
    d_take = g.node("ImageFromBatch", (260, HY + 680), (340, 100), [("batch_index", 0), ("length", 97)], title="First 97 frames (4 s)")
    g.link(gl, 0, l_fit, "image")
    g.link(l_fit, 0, l_pre, "image")
    g.link(gdv, 0, comps, "video")
    g.link(comps, 0, d_fit, "image")
    g.link(d_fit, 0, d_take, "image")
    g.group("Inputs · start look and 97 depth frames", [gl, gdv, l_fit, l_pre, comps, d_fit, d_take, g.set_("START_IMG", l_pre, 0, (260, HY + 820)),
                                                          g.set_("GUIDE", d_take, 0, (260, HY + 870))], G_HOOD)

    x = 700
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(LTX, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, HY + 130), (420, 100), [("lora_name", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"), ("strength_model", 1.0)],
                  title="Union Control IC-LoRA (depth)",
                  models=hf("Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control", "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors", "loras"))
    clip = g.node("CLIPLoader", (x, HY + 270), (420, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  title="Text model (Gemma 4 12B)", models=hf(LTX, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, HY + 420), (420, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], title="Video VAE",
                  models=hf(LTX, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (x, HY + 520), (420, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], title="Audio VAE",
                  models=hf(LTX, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    up_m = g.node("LatentUpscaleModelLoader", (x, HY + 620), (420, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                  title="2× latent upscaler", models=hf(LTX, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))
    fps = g.node("PrimitiveFloat", (x, HY + 720), (420, 80), [("value", float(FPS))], title="FPS")
    g.link(unet, 0, lora, "model")
    lsets = [g.set_("LTX_MODEL", lora, 0, (x, HY + 840)), g.set_("LTX_FACTOR", lora, 1, (x + 230, HY + 840)), g.set_("LTX_CLIP", clip, 0, (x, HY + 890)),
             g.set_("LTX_VVAE", vvae, 0, (x + 230, HY + 890)), g.set_("LTX_AVAE", avae, 0, (x, HY + 940)), g.set_("LTX_UPSCALER", up_m, 0, (x + 230, HY + 940)),
             g.set_("LTX_FPS", fps, 0, (x, HY + 990))]
    g.group("LTX-2.5 + Union Control (loaded once, used by both runs)", [unet, lora, clip, vvae, avae, up_m, fps] + lsets, G_HOOD)

    hd_a, video_a, nodes_a = ltx_pass(g, 1250, HY, "Run A", "START_IMG")
    g.group("Run A · start look only, following the plate", nodes_a + [g.set_("FRAMES_A", hd_a, 0, (1250 + 2120 - 340, HY + 1100)),
                                                                      g.set_("VIDEO_A", video_a, 0, (1250 + 2120 - 340, HY + 1150))], G_HOOD)

    # the end frame: run A's last frame, sharpened like the start look, prepared like it
    y2 = HY + 1850
    gfa = g.get("FRAMES_A", (0, y2))
    lastf = g.node("ImageFromBatch", (260, y2), (340, 100), [("batch_index", -1), ("length", 1)], title="Run A's last frame")
    g.link(gfa, 0, lastf, "image")
    g.group("The end frame · run A's last frame", [gfa, lastf, g.set_("END", lastf, 0, (260, y2 + 140))], G_HOOD)
    sharpen_group(g, 700, y2, items=(("END", "END_S", "End frame"),), title="Sharpen the end frame · SeedVR2 7B, 2× (SHARPEN LOOK)", reuse=True)
    y3 = y2 + 520
    ge = g.get("END_S", (0, y3))
    e_fit = g.node("ImageScale", (260, y3), (340, 150), [("upscale_method", "lanczos"), ("width", 2 * W), ("height", 2 * H), ("crop", "center")],
                   title=f"End frame → {2 * W} × {2 * H}")
    e_pre = g.node("LTXVPreprocess", (260, y3 + 190), (340, 80), [("img_compression", 18)], title="Light compression")
    g.link(ge, 0, e_fit, "image")
    g.link(e_fit, 0, e_pre, "image")
    g.group("End frame → run B", [ge, e_fit, e_pre, g.set_("END_IMG", e_pre, 0, (260, y3 + 310)), g.set_("END_SHOWN", e_fit, 0, (260, y3 + 360))], G_HOOD)

    hd_b, video_b, nodes_b = ltx_pass(g, 1250, y3, "Run B", "START_IMG", end="END_IMG")
    g.group("Run B · start look + the end frame, following the plate", nodes_b + [g.set_("VIDEO", video_b, 0, (1250 + 2120 - 340, y3 + 1100))], G_HOOD)

    RX = 1100
    names = name_controls(g, RX + 260, 0, "matched")
    review_group(g, 0, HY + 3900, [("VIDEO_A", " · run A (start only)"), ("VIDEO", " · held at both ends")],
                 "{a}   ·   LTX-2.5, two runs (matched end)   ·   seed {b}", ["NAME", "SEED"],
                 "# {a}\n\nLondonWW 3c · LTX-2.5 + Union Control, two runs (run A's last frame held as the end)\n\n- Guide strength: {b}\n"
                 "- Sharpen look: {c}\n- Seed: {d}\n\n## Prompt\n\n{e}\n", ["NAME", "GUIDE_STRENGTH", "SHARPEN", "SEED", "PROMPT"],
                 REVIEW_PREFIXES + [("P_RUNA", "_runA"), ("P_END", "_end")])
    rv, rp, ra, rpa, re_, rpe = (g.get(n, (RX, yy)) for n, yy in (("VIDEO", 170), ("P_VIDEO", 220), ("VIDEO_A", 870), ("P_RUNA", 920),
                                                                    ("END_SHOWN", 970), ("P_END", 1020)))
    sv = g.node("SaveVideo", (RX + 260, 170), (1000, 640), [("filename_prefix", "londonww/video/ww2_matched"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT · held at both ends (output/londonww/SHOT/LOOK/TAKE/)")
    sa = g.node("SaveVideo", (RX + 260, 870), (480, 400), [("filename_prefix", "londonww/video/ww2_runA"), ("format", "auto"), ("format.codec", "auto")],
                title="Run A · start look only (…_runA)")
    pe = g.node("SaveImage", (RX + 780, 870), (480, 400), [("filename_prefix", "londonww/video/end")], title="The end frame it made, sharpened (…_end)")
    g.link(rv, 0, sv, "video")
    g.link(rp, 0, sv, "filename_prefix", "STRING")
    g.link(ra, 0, sa, "video")
    g.link(rpa, 0, sa, "filename_prefix", "STRING")
    g.link(re_, 0, pe, "images")
    g.link(rpe, 0, pe, "filename_prefix", "STRING")
    g.group("⑤ Result · filed as SHOT / LOOK / TAKE", names + [rv, rp, ra, rpa, re_, rpe, sv, sa, pe] + review_results(g, RX + 1300, 170), G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Run A** is step 3 with FOLLOW THE PLATE on and no end look: pass 1 at 1024 × 576 with the depth video as the Union Control IC-LoRA guide, pass 2 refines 2× in latent space, decode.
- Its **last frame** (2048 × 1152) goes through the same **SeedVR2** sharpening as the start look and becomes the end frame.
- **Run B** repeats run A with the end frame added as a guide on the last frame (LTXVAddGuide). Same seed, same depth, same prompt.
- The LTX models are loaded once and shared through named links (*LTX_MODEL*, *LTX_CLIP*…); SeedVR2 too (*SVR_UNET*, *SVR_VAE*).
- **The review**: the plate and both runs are cut to the frames both have; every nth frame gives **5 moments** from start to end, each 600 × 338, the times on top (FreeMono, so they line up with the columns) and the take's name on each row (plate, run A, run B). The plate | shot side-by-side gets the shot's sound. File names are built from SHOT, LOOK NAME and TAKE.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": LTX_LICENSE + " SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

**3-plate-to-video**, duplicated and run twice. Tested on a walk-forward plate (Hampstead, 4 s): an end look made separately in step 2 lost detail in the middle of the shot (a fade between two different pictures: sharpness 18.5 → 12.3 → 15.2); the end frame taken from run A kept it steady (19.3 → 18.4 → 18.2), like run A itself.

Also tried and dropped: telling Qwen Image 2.1 or Qwen Image Edit 2511 to give the plate's last frame the start look's damage. Both matched the look but copied the start's **framing** (a foreground tree that should fill the edge stayed small).

**Try this**: compare `ww2_runA_…` and `ww2_matched_…`; the end of the shot is where they differ.""",
        "next_note": """## Next →

- **Compare with the plate**: the review sheet and `…_vs_plate.mp4`.
- **Sharper final**: **7-finish/upscale-video** (SeedVR2).
- **Only need run A?** That is step 3 with its defaults (a little faster).

Results: `output/londonww/SHOT/LOOK/TAKE/`.""",
    }, hood_y=HY, right_x=RX + 2600)
    return g


# ============================================================================
# 3b · Plate to video (MiniMax H3 + Fun ControlNet Union)
# ============================================================================

H3 = "Comfy-Org/MiniMax-H3"
H3_PROMPT = ("A London street on a bright sunny day, just after a bombing raid. Thin smoke drifts from the ruined buildings and fine dust floats "
             "in the sunlight; the light, sky and colours stay as they are. Camera: a slow, steady push forward down the street. Photorealistic.\n"
             "Sound: wind, distant sirens, crackling embers, a car alarm far away.")
H3_FRAMES = "5 + floor((a * 24 - 5) / 17) * 17"   # H3 lengths are 17n + 5 frames; rounding down keeps it inside the plate


def plate_to_video_h3():
    g = Graph()
    g.note((-660, -60), (600, 1250), f"""# LondonWW 3b · Plate to video (MiniMax H3)

The same job as **3-plate-to-video**, with **MiniMax H3** instead of LTX-2.5: start on your **picked look**, end with a WW2 shot **with sound**.

Two ways to get the camera move:
- **FOLLOW THE PLATE** on: H3 follows the plate's **depth video** through Alibaba's **Fun ControlNet Union**, like step 3 does.
- **FOLLOW THE PLATE** off: **first and last frame only** (or a single **screenshot**): H3 moves from the start look to the end look, steered by the **Camera:** line in the prompt.

## How to use it
1. **① Start look**: the variation you picked in step 2.
2. **② Camera move**: FOLLOW THE PLATE + `depth.mp4` from step 1, or off.
3. **③ What happens**: atmosphere, camera, sound.
4. **④ Settings**: strength, length, size, seed; END LOOK off by default.
5. **⑤ SHOT · LOOK NAME · TAKE**: where it's filed.
6. **Run**. Saved to `output/londonww/SHOT/LOOK/TAKE/` with its review sheet and a side-by-side with the plate.

{PIPELINE}

**3b** is the alternative to step 3: run one or the other.""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/SHOT/looks/s…_look_…png`). The video starts on it.

With FOLLOW THE PLATE on, it must be the restyled **first frame of the same plate** as the depth video.""")

    y = 620
    n2 = g.note((0, y), (400, 520), """**FOLLOW THE PLATE** on: the video moves like the plate, read from **DEPTH VIDEO** (`depth.mp4` from step 1).

Off: the depth video is ignored and the move comes from the prompt's **Camera:** line. Use this for **screenshots and stills**, or to try a different move on the same look.""" + PLATE_NOTE, title="Camera move")
    follow = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="FOLLOW THE PLATE", style=USER)
    depth = g.node("LoadVideo", (CX, y + 110), (290, 400), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    plate = g.node("LoadVideo", (CX + 310, y + 110), (290, 400), [("file", PLATE_CLIP), ("upload", "image")], title="PLATE (review sheet)", style=USER)
    s2 = [g.set_("FOLLOW", follow, 0, (CX, y + 560)), g.set_("DEPTH_VIDEO", depth, 0, (CX + 260, y + 560)), g.set_("PLATE_VIDEO", plate, 0, (CX, y + 610))]
    g.group("② Camera move (plate or prompt)", [n2, follow, depth, plate] + s2, G_STEP)

    y = 1360
    n3 = g.note((0, y), (400, 500), """Describe the **atmosphere**, the **camera** and the **sound**; the start look already shows the place.

- **Motion in the scene**: drifting smoke, embers, dust, a flickering fire, rain.
- **Camera:** with FOLLOW THE PLATE on, name the plate's move so the prompt agrees with the depth. Off, this line **is** the move: *slow push down the street*, *the drone glides forward looking straight down*, *a slow pan right across the skyline*.
- **Sound**: wind, crackling fire, distant sirens or bells, an aircraft drone overhead.""", title="How to write it")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (520, 300), [("value", H3_PROMPT)], title="PROMPT", style=USER)
    s3 = g.set_("PROMPT", prompt, 0, (CX, y + 330))
    g.group("③ What happens", [n3, prompt, s3], G_STEP)

    y = 2080
    n4 = g.note((0, y), (400, 860), """**CONTROL STRENGTH** (0.6): how tightly the video follows the plate's depth (FOLLOW THE PLATE on). 0.6 holds the move; 0.8 and up can tint surfaces blue (the ControlNet showing through). Lower = more room for what the WW2 look changed.

**SECONDS** (4): rounded **down** to H3's frame steps (4 → 3.75 s, 4.5 → 4.46 s). Following the plate, keep it ≤ the plate's SECONDS in step 1.

**SIZE** (0.9 MP ≈ 1280 × 720, H3's normal size; 0.4 for quick tests). Upscale the final with **7-finish/upscale-video**.

**SEED**: another take.

**USE END LOOK** (off) + **END LOOK**: also end on a picture (needed with FOLLOW THE PLATE off). A separately made end look can fade in the middle.

**FAST** (on): the 8-step Turbo LoRA, ~3 min. Off = the full 20 steps: firmer detail, ~7 min.""", title="Settings")
    cstr = g.node("PrimitiveFloat", (CX, y), (440, 80), [("value", 0.6)], title="CONTROL STRENGTH", style=USER)
    secs = g.node("PrimitiveFloat", (CX, y + 120), (440, 80), [("value", 4.0)], title="SECONDS", style=USER)
    size = g.node("PrimitiveFloat", (CX, y + 240), (440, 80), [("value", 0.9)], title="SIZE (megapixels)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 360), (440, 90), [("value", 1940), ("control_after_generate", "randomize")], title="SEED", style=USER)
    use_end = g.node("PrimitiveBoolean", (CX, y + 490), (440, 70), [("value", False)], title="USE END LOOK", style=USER)
    end = g.node("LoadImage", (CX + 480, y), (400, 380), [("image", END_IMAGE), ("upload", "image")], title="END LOOK", style=USER)
    sets4 = [g.set_("CONTROL_STRENGTH", cstr, 0, (CX, y + 600)), g.set_("SECONDS", secs, 0, (CX + 260, y + 600)),
             g.set_("SIZE", size, 0, (CX, y + 650)), g.set_("SEED", seed, 0, (CX + 260, y + 650)),
             g.set_("USE_END", use_end, 0, (CX, y + 700)), g.set_("END", end, 0, (CX + 480, y + 420))]
    fast = g.node("PrimitiveBoolean", (CX + 480, y + 490), (400, 70), [("value", True)], title="FAST (8-step Turbo LoRA)", style=USER)
    sets4.append(g.set_("FAST", fast, 0, (CX + 480, y + 600)))
    g.group("④ Settings and end look", [n4, cstr, secs, size, seed, use_end, end, fast] + sets4, G_STEP)

    # ---- models: H3 + Turbo LoRA, then the depth ControlNet patched on top (a switch skips it)
    HY = 3100
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  title="MiniMax H3 image-to-video (int8)", models=hf(H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (0, HY + 130), (420, 90), [("lora_name", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  title="Turbo LoRA (8 steps)", models=[{"name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "directory": "loras",
                                                          "url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}])
    patch = g.node("ModelPatchLoader", (0, HY + 260), (420, 60), [("name", "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors")],
                   title="Fun ControlNet Union (depth)", models=hf(H3, "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors", "model_patches"))
    clip = g.node("CLIPLoader", (0, HY + 360), (420, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  title="Text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (0, HY + 510), (420, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], title="Video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (0, HY + 610), (420, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], title="Audio VAE",
                  models=hf(H3, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    g.link(unet, 0, lora, "model")

    sharpen_group(g, 0, HY + 1250)
    x = 470
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(
        ("LOOK_S", "END_S", "USE_END", "FOLLOW", "DEPTH_VIDEO", "PROMPT", "CONTROL_STRENGTH", "SECONDS", "SIZE", "SEED", "FAST"))}
    x = 730
    scale = g.node("ImageScaleToTotalPixels", (x, HY), (340, 160), [("upscale_method", "lanczos"), ("megapixels", 0.9), ("resolution_steps", 32)],
                   title="Start look → SIZE")
    isize = g.node("GetImageSize", (x, HY + 200), (340, 90), [])
    e_fit = g.node("ImageScale", (x, HY + 330), (340, 150), [("upscale_method", "lanczos"), ("width", 1280), ("height", 704), ("crop", "center")],
                   title="End look → same size")
    frames = g.node("ComfyMathExpression", (x, HY + 520), (340, 120), [("expression", H3_FRAMES)], title="Seconds → frames (17n + 5, 24 fps)", sockets=M1)
    comps = g.node("GetVideoComponents", (x, HY + 680), (340, 140), [], title="Depth video → frames")
    d_fit = g.node("ImageScale", (x, HY + 860), (340, 150), [("upscale_method", "lanczos"), ("width", 1280), ("height", 704), ("crop", "center")],
                   title="Depth → same size")
    g.link(gets["LOOK_S"], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, isize, "image")
    for img, fit in ((gets["END_S"], e_fit), (comps, d_fit)):
        g.link(img, 0, fit, "image")
        g.link(isize, 0, fit, "width", "INT")
        g.link(isize, 1, fit, "height", "INT")
    g.link(gets["SECONDS"], 0, frames, "values.a")
    g.link(gets["DEPTH_VIDEO"], 0, comps, "video")

    x4 = 1870
    fast_sw = g.node("ComfySwitchNode", (x4, HY + 580), (320, 100), [("switch", True)], title="FAST? Turbo LoRA : base")
    full = g.node("PrimitiveInt", (x4, HY + 720), (320, 90), [("value", 20), ("control_after_generate", "fixed")], title="Steps (full)")
    quick = g.node("PrimitiveInt", (x4, HY + 850), (320, 90), [("value", 8), ("control_after_generate", "fixed")], title="Steps (FAST)")
    steps_sw = g.node("ComfySwitchNode", (x4, HY + 980), (320, 100), [("switch", True)], title="FAST? 8 : 20 steps")
    g.link(unet, 0, fast_sw, "on_false")
    g.link(lora, 0, fast_sw, "on_true")
    g.link(gets["FAST"], 0, fast_sw, "switch", "BOOLEAN")
    g.link(full, 0, steps_sw, "on_false")
    g.link(quick, 0, steps_sw, "on_true")
    g.link(gets["FAST"], 0, steps_sw, "switch", "BOOLEAN")

    x2 = 1110
    ctrl = g.node("MiniMaxH3FunControlNetApply", (x2, HY), (360, 200), [("strength", 0.6), ("start_percent", 0.0), ("end_percent", 1.0)],
                  title="Depth video → ControlNet")
    fsw = g.node("ComfySwitchNode", (x2, HY + 240), (360, 100), [("switch", True)], title="FOLLOW THE PLATE? ControlNet : prompt only")
    g.link(fast_sw, 0, ctrl, "model")
    g.link(patch, 0, ctrl, "model_patch")
    g.link(vvae, 0, ctrl, "vae")
    g.link(gets["CONTROL_STRENGTH"], 0, ctrl, "strength", "FLOAT")
    g.link(d_fit, 0, ctrl, "control_video")
    g.link(fast_sw, 0, fsw, "on_false")
    g.link(ctrl, 0, fsw, "on_true")
    g.link(gets["FOLLOW"], 0, fsw, "switch", "BOOLEAN")

    sock = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "first_frame", "type": "IMAGE", "shape": 7},
            {"name": "last_frame", "type": "IMAGE", "shape": 7}]
    encs = []
    for k, title in enumerate(("Start look only", "Start + end look")):
        e = g.node("MiniMaxH3ImageToVideo", (x2, HY + 380 + k * 300), (360, 260), [("prompt", ""), ("width", 1280), ("height", 704), ("length", 90)],
                   title=title, sockets=sock if k else sock[:3])
        g.link(clip, 0, e, "clip")
        g.link(vvae, 0, e, "vae")
        g.link(scale, 0, e, "first_frame")
        g.link(gets["PROMPT"], 0, e, "prompt", "STRING")
        g.link(isize, 0, e, "width", "INT")
        g.link(isize, 1, e, "height", "INT")
        g.link(frames, 1, e, "length", "INT")
        encs.append(e)
    g.link(e_fit, 0, encs[1], "last_frame")

    x3 = 1510
    sw = [g.node("ComfySwitchNode", (x3, HY + k * 130), (320, 100), [("switch", False)], title=f"USE END LOOK? · {part}")
          for k, part in enumerate(("conditioning", "latent"))]
    for k, s in enumerate(sw):
        g.link(encs[0], k, s, "on_false")
        g.link(encs[1], k, s, "on_true")
        g.link(gets["USE_END"], 0, s, "switch", "BOOLEAN")
    sched = g.node("BasicScheduler", (x3, HY + 280), (320, 130), [("scheduler", "simple"), ("steps", 8), ("denoise", 1.0)], title="Scheduler (8 or 20 steps)")
    guider = g.node("BasicGuider", (x3, HY + 450), (320, 70), [])
    sampler = g.node("KSamplerSelect", (x3, HY + 560), (320, 60), [("sampler_name", "res_multistep")])
    noise = g.node("RandomNoise", (x3, HY + 660), (320, 90), [("noise_seed", 1940), ("control_after_generate", "fixed")])
    g.link(fsw, 0, sched, "model")
    g.link(steps_sw, 0, sched, "steps", "INT")
    g.link(fsw, 0, guider, "model")
    g.link(sw[0], 0, guider, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")

    sca = g.node("SamplerCustomAdvanced", (x4, HY), (320, 140), [], title="Sample video + audio")
    vdec = g.node("VAEDecode", (x4, HY + 180), (320, 50), [], title="Decode frames")
    adec = g.node("VAEDecodeAudio", (x4, HY + 270), (320, 50), [], title="Decode sound")
    video = g.node("CreateVideo", (x4, HY + 360), (320, 100), [("fps", float(FPS))], title="Frames + sound → video (24 fps)")
    g.link(noise, 0, sca, "noise")
    g.link(guider, 0, sca, "guider")
    g.link(sampler, 0, sca, "sampler")
    g.link(sched, 0, sca, "sigmas")
    g.link(sw[1], 0, sca, "latent_image")
    g.link(sca, 0, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(sca, 0, adec, "samples")
    g.link(avae, 0, adec, "vae")
    g.link(vdec, 0, video, "images")
    g.link(adec, 0, video, "audio")
    vsets = [g.set_("VIDEO", video, 0, (x4, HY + 500)), g.set_("CONTROL", d_fit, 0, (x, HY + 1050))]
    g.group("Model · MiniMax H3 + Fun ControlNet (depth)",
            [unet, lora, patch, clip, vvae, avae] + list(gets.values()) + [scale, isize, e_fit, frames, comps, d_fit, ctrl, fsw] + encs + sw
            + [sched, guider, sampler, noise, sca, vdec, adec, video, fast_sw, full, quick, steps_sw] + vsets, G_HOOD)

    RX = 1100
    names = name_controls(g, RX + 260, 0, "h3")
    review_group(g, 0, HY + 2200, [("VIDEO", "")], "{a}   ·   MiniMax H3   ·   seed {b}", ["NAME", "SEED"],
                 "# {a}\n\nLondonWW 3b · MiniMax H3 + Fun ControlNet Union\n\n- Follow the plate: {b}\n- Control strength: {c}\n- Seconds: {d}\n"
                 "- Size: {e} MP\n- Fast (8 steps): {f}\n- Use end look: {g}\n- Sharpen look: {h}\n- Seed: {i}\n\n## Prompt\n\n{j}\n",
                 ["NAME", "FOLLOW", "CONTROL_STRENGTH", "SECONDS", "SIZE", "FAST", "USE_END", "SHARPEN", "SEED", "PROMPT"], REVIEW_PREFIXES)
    rv, rp, rc = g.get("VIDEO", (RX, 170)), g.get("P_VIDEO", (RX, 220)), g.get("CONTROL", (RX, 870))
    sv = g.node("SaveVideo", (RX + 260, 170), (1000, 640), [("filename_prefix", "londonww/video/ww2_h3"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT (output/londonww/SHOT/LOOK/TAKE/)")
    c_first = g.node("ImageFromBatch", (RX + 260, 870), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    pv = g.node("PreviewImage", (RX + 640, 870), (620, 400), [], title="The depth it followed (first frame)")
    g.link(rv, 0, sv, "video")
    g.link(rp, 0, sv, "filename_prefix", "STRING")
    g.link(rc, 0, c_first, "image")
    g.link(c_first, 0, pv, "images")
    g.group("⑤ Result · filed as SHOT / LOOK / TAKE", names + [rv, rp, rc, sv, c_first, pv] + review_results(g, RX + 1300, 170), G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Models**: the H3 image-to-video model with the **Turbo LoRA** (8 steps), a 32B vision-language text model that reads the prompt *and* the start look, and two VAEs (pictures, **sound**).
- **Fun ControlNet Union** (Alibaba PAI) is a small branch **patched onto H3**: it reads the depth video, encoded by the video VAE, at every step. A switch skips it when FOLLOW THE PLATE is off (then the depth video isn't read at all).
- **SHARPEN LOOK**: SeedVR2 7B redraws the start (and end) look at 2× first, so the video starts from real detail.
- **MiniMaxH3ImageToVideo** turns prompt + start look (+ end look) into conditioning and an empty video latent; SECONDS becomes a length on H3's 17n + 5 frame grid.
- Video and sound are sampled together, decoded and joined at 24 fps.
- **The review**: the plate and the shot are cut to the frames both have; every nth frame gives **5 moments** from start to end, each 600 × 338, the times on top (FreeMono, so they line up with the columns) and the take's name on each row. The plate | shot side-by-side gets the shot's sound. File names are built from SHOT, LOOK NAME and TAKE.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "MiniMax H3 Community License: free commercial use under $20M yearly revenue; show \"MiniMax H3\" in commercial products built on it. SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

Two ComfyUI templates joined: **MiniMax H3: Image to Video** (as in **4-video/image-to-video**) and **MiniMax H3 Fun ControlNet Union** (a pose example on the reference-to-video model). The ControlNet is applied to the image-to-video model instead, fed with **Depth Pro 2** depth from step 1 rather than pose, and put behind the FOLLOW THE PLATE switch so stills work too. int8 text model for the 3090.

**Try this**: the same look and depth through step 3 (LTX) and 3b (H3); CONTROL STRENGTH 0.4 vs 0.8; FOLLOW THE PLATE off with a screenshot and three different **Camera:** lines.""",
        "next_note": """## Next →

- **Compare**: this against step 3's LTX shot (same SHOT and LOOK NAME, so both takes sit in the same look folder).
- **Sharper / 1080p**: **7-finish/upscale-video** (SeedVR2).
- **Another look on the same move**: back to step 2.

Results: `output/londonww/SHOT/LOOK/TAKE/`.""",
    }, hood_y=HY, right_x=RX + 2600)
    return g


# ============================================================================
# 2b · Touch up the look · 4 · Lens finish (NKD VFX Tools: perspective, relight, lens blur, lens distortion)
# ============================================================================

NKD_LICENSE = "NKD VFX Tools (Nekodificador): GPL-3.0, installed as a node pack, not copied into this repo."
NKD_NOTE = """**NKD VFX Tools** nodes have their own editor on the node (the light sphere, the focus point, the four corners, the lens). Run once so they get the picture, set them by eye, run again: the heavy parts (MoGe, Qwen, the video decode) are cached, so the second run only redoes what changed."""
LIGHT_LATE = {"lights": [{"type": "directional", "azimuth": -70, "elevation": 18, "color": "#ffb36b", "intensity": 1.4, "castShadow": True}],
              "ambientIntensity": 0.5, "ambientColor": "#8fa6d8", "shadowsEnabled": True, "shadowStrength": 0.55, "shadowSoftness": 0.35, "shadowRange": 0.15}
WALL_CORNERS = {"corners": [[0.005, 0.525], [0.15, 0.535], [0.15, 0.68], [0.005, 0.69]]}
WALL_EDIT = ('Paste a large weathered paper poster flat on this brick wall: a 1940s British wartime public notice with the words "AIR RAID SHELTER" '
             'in bold black letters and "IN THESE PREMISES" in red below, slightly torn at the corners, dusty. Keep the bricks around it, the light, '
             'the colours and the photo exactly the same. Photorealistic.')
FOCUS = {"blurStrength": 1.5, "fieldOfDepth": 0.15, "focusX": 0.5, "focusY": 0.55}


def touch_up_look():
    g = Graph()
    g.note((-660, -60), (600, 1500), f"""# LondonWW 2b · Touch up the look

Between step 2 and step 3: fix or art-direct the **start look** with VFX tools before it is animated. Whatever you change here, step 3 carries through the whole shot, because the video starts on this picture.

- **② Put something on a wall**: flatten a wall (or a sign, a shop front) seen at an angle, let Qwen Image 2.1 paint on it **head-on**, where it draws text and straight edges well, and put it back in the same perspective. Posters, period signs, a painted-out modern logo.
- **③ Relight**: change the light **without moving anything**: a low late-afternoon sun, fire glow, a cooler overcast morning. It works from the picture's own 3D shape (MoGe 3 normals and depth), so nothing is redrawn and the layout still matches the plate's depth in step 3.

## How to use it
1. **① Start look**: the `s…_look_…png` you picked in step 2; SHOT and LOOK NAME name the file.
2. **② The wall**: drag the 4 corners onto a flat surface, type what goes there (the words in quotes are spelled as written). Off to skip.
3. **③ The light**: drag the lights on the sphere. Off to skip.
4. **Run** (first run ~1 min: Qwen + MoGe; changing only the light takes seconds). Saved to `output/londonww/SHOT/looks/LOOK_touched_…png` → START LOOK in step 3.

{NKD_NOTE}

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 480), """**START LOOK**: the variation you picked in step 2 (`output/londonww/SHOT/looks/s…_look_…png`).

**SHOT** / **LOOK NAME**: the result is saved as `output/londonww/SHOT/looks/LOOK_touched_…png` (e.g. *Hampstead / M5*), next to the looks. Use the same names in step 3.""", title="Start look")
    look = g.node("LoadImage", (CX, 0), (520, 380), [("image", LOOK_IMAGE), ("upload", "image")], title="START LOOK", style=USER)
    shot = g.node("PrimitiveString", (CX, 420), (250, 70), [("value", "street")], title="SHOT (folder)", style=USER)
    lname = g.node("PrimitiveString", (CX + 270, 420), (250, 70), [("value", "look1")], title="LOOK NAME (file name)", style=USER)
    g.group("① Start look", [n1, look, shot, lname, g.set_("LOOK", look, 0, (CX, 530)), g.set_("SHOT", shot, 0, (CX + 260, 530)),
                             g.set_("LOOK_NAME", lname, 0, (CX, 580))], G_STEP)

    y = 720
    n2 = g.note((0, y), (400, 760), """**PUT SOMETHING ON A WALL** (on): **Perspective Unwarp** flattens the area inside the four corners as if you stood in front of it; **Qwen Image 2.1 Edit** paints on that flat picture; **Perspective Rewarp** puts it back at the same angle, feathered and colour-matched.

Why: asked to draw a poster *in perspective*, a model bends the text and the edges. Flat, it draws them cleanly, and the warp back is exact.

**THE WALL**: after the first run the look shows on the node: drag the **4 corners** onto a flat surface (a wall, a shop sign, a door, a road sign). The default is the brick wall on the left of the Hampstead shot.

**WHAT TO PUT THERE**: an edit instruction for the flat picture. Put the words in quotes: Qwen spells them as written. Ideas: *a 1940s "DIG FOR VICTORY" poster*, *paint over the shop sign with "J. SMITH & SONS, IRONMONGERS" in gold letters*, *board up this window with planks*, *a white "S" air-raid shelter sign*.""", title="Put something on a wall")
    do_p = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="PUT SOMETHING ON A WALL", style=USER)
    gl = g.get("LOOK", (CX, y + 140))
    unwarp = g.node("NKDPerspectiveUnwarp", (CX, y + 190), (520, 560), [("corners", json.dumps(WALL_CORNERS)), ("aspect_source", "Auto"),
                    ("manual_ratio_w", 1.0), ("manual_ratio_h", 1.0), ("resolution_mode", "Longest Side"), ("longest_side", 1024), ("megapixels", 1.0),
                    ("focal_length_mm", 35.0)], title="THE WALL · drag the 4 corners onto it", style=USER)
    what = g.node("PrimitiveStringMultiline", (CX, y + 790), (520, 220), [("value", WALL_EDIT)], title="WHAT TO PUT THERE", style=USER)
    g.link(gl, 0, unwarp, "image")
    g.group("② Put something on a wall (flatten → paint → warp back)", [n2, do_p, gl, unwarp, what, g.set_("DO_WALL", do_p, 0, (CX, y + 1050)),
            g.set_("FLAT", unwarp, 0, (CX + 260, y + 1050)), g.set_("WARP", unwarp, 1, (CX, y + 1100)), g.set_("WALL_EDIT", what, 0, (CX + 260, y + 1100))], G_STEP)

    # ---- under the hood: Qwen on the flat wall, warped back; MoGe normals + depth of the result
    HY = 3300
    Q = "Comfy-Org/Qwen-Image-2.1"
    pg = {n: g.get(n, (0, HY + i * 50)) for i, n in enumerate(("FLAT", "WALL_EDIT", "WARP", "LOOK", "DO_WALL"))}
    unet = g.node("UNETLoader", (260, HY), (420, 90), [("unet_name", "qwen_image_2.1_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(Q, "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (260, HY + 130), (420, 110), [("clip_name", "qwen3vl_8b_int8_convrot.safetensors"), ("type", "qwen_image"), ("device", "default")],
                  models=hf(Q, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", "text_encoders"))
    vae = g.node("VAELoader", (260, HY + 280), (420, 60), [("vae_name", "qwen_image_2.1_vae_bf16.safetensors")], models=hf(Q, "vae/qwen_image_2.1_vae_bf16.safetensors", "vae"))
    enc = g.node("TextEncodeQwenImage21", (720, HY), (400, 200), [("prompt", ""), ("negative_prompt", ""), ("resolution", 1024)], title="Encode: flat wall + instruction",
                 sockets=[{"name": "clip", "type": "CLIP"}, {"name": "images.image_1", "type": "IMAGE", "shape": 7, "label": "image_1"},
                          {"name": "vae", "type": "VAE", "shape": 7}])
    ks = g.node("KSampler", (720, HY + 240), (400, 300), [("seed", 1940), ("control_after_generate", "fixed"), ("steps", 25), ("cfg", 1.0),
                                                         ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="Qwen Image 2.1 Edit (25 steps)")
    dec = g.node("VAEDecode", (720, HY + 580), (400, 50), [])
    rew = g.node("NKDPerspectiveRewarp", (1160, HY), (340, 280), [("feather", 8), ("edge_hardness", 0.0), ("match_colors", 0.5), ("seamless_edges", True),
                                                                  ("transparent_bg", False)], title="Warp it back onto the look")
    psw = g.node("ComfySwitchNode", (1160, HY + 320), (340, 100), [("switch", True)], title="WALL? with it : as is")
    g.link(clip, 0, enc, "clip")
    g.link(vae, 0, enc, "vae")
    g.link(pg["FLAT"], 0, enc, "images.image_1")
    g.link(pg["WALL_EDIT"], 0, enc, "prompt", "STRING")
    g.link(unet, 0, ks, "model")
    g.link(enc, 0, ks, "positive")
    g.link(enc, 1, ks, "negative")
    g.link(enc, 2, ks, "latent_image")
    g.link(ks, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, rew, "image")
    g.link(pg["WARP"], 0, rew, "warp_data")
    g.link(pg["LOOK"], 0, psw, "on_false")
    g.link(rew, 0, psw, "on_true")
    g.link(pg["DO_WALL"], 0, psw, "switch", "BOOLEAN")
    g.group("On the wall · Qwen Image 2.1 Edit paints the flattened wall, Perspective Rewarp puts it back", list(pg.values()) + [unet, clip, vae, enc, ks, dec, rew, psw,
            g.set_("LOOK_P", psw, 0, (1160, HY + 460)), g.set_("WALL_PAINTED", dec, 0, (1160, HY + 510))], G_HOOD)

    x = 1700
    gp = g.get("LOOK_P", (x, HY))
    mload = g.node("LoadMoGeModel", (x + 260, HY), (340, 60), [("model_name", "moge_3_vitg_fp16.safetensors")],
                   models=hf("Comfy-Org/MoGe", "geometry_estimation/moge_3_vitg_fp16.safetensors", "geometry_estimation"))
    minf = g.node("MoGeInference", (x + 260, HY + 100), (340, 230), [("resolution_level", 9), ("fov_x_degrees", 0.0), ("batch_size", 4), ("force_projection", True),
                                                                     ("apply_mask", True), ("refine_steps", 3)], title="MoGe 3 (the picture in 3D)")
    mnorm = g.node("MoGeRender", (x + 260, HY + 370), (340, 60), [("output", "normal_opengl")], title="Normals (OpenGL)")
    mdep = g.node("MoGeRender", (x + 260, HY + 470), (340, 60), [("output", "depth")], title="Depth (white = near)")
    mmask = g.node("MoGeRender", (x + 260, HY + 570), (340, 60), [("output", "mask")], title="Mask (surfaces, not sky)")
    mtom = g.node("ImageToMask", (x + 260, HY + 670), (340, 80), [("channel", "red")], title="→ mask")
    ndet = g.node("NKDNormalDetail", (x + 640, HY), (340, 330), [("resolution", "image"), ("amount", 1.0), ("blend", "Reoriented"), ("fine_radius", 2),
                                                                 ("fine_strength", 4.0), ("medium_radius", 8), ("medium_strength", 2.0), ("noise_reduction", 0),
                                                                 ("flip_detail_y", False)], title="Normal Detail (brick and rubble back in)")
    g.link(mload, 0, minf, "moge_model")
    g.link(gp, 0, minf, "image")
    g.link(minf, 0, mnorm, "moge_geometry")
    g.link(minf, 0, mdep, "moge_geometry")
    g.link(mnorm, 0, ndet, "normals")
    g.link(gp, 0, ndet, "image")
    g.link(minf, 0, mmask, "moge_geometry")
    g.link(mmask, 0, mtom, "image")
    g.link(mtom, 0, ndet, "mask")   # no detail in the sky: clouds would turn into relief
    g.group("Geometry · MoGe 3 normals and depth, NKD Normal Detail", [gp, mload, minf, mnorm, mdep, mmask, mtom, ndet, g.set_("NORMALS", ndet, 0, (x + 640, HY + 370)),
                                                                     g.set_("DEPTH", mdep, 0, (x + 640, HY + 420))], G_HOOD)

    y = 1960
    n3 = g.note((0, y), (400, 780), """**RELIGHT** (on): **NKD Relight** lights the look again from its own 3D shape (MoGe 3 normals and depth, made under the hood): each light shades the surfaces that face it, with soft screen-space shadows. Nothing is redrawn, so every brick, car and bike stays where it is, and the look still matches the plate's depth in step 3.

**THE LIGHT**: after the first run the look appears on the node. Drag the light around the sphere (direction), set its colour and strength, add lights. The default is a **low warm sun from the left** with a cool blue fill: a late-afternoon version of the same street.

Ideas: **fire glow** (an orange point light low in the street, dim blue ambient), **overcast morning** (light from straight above, grey-white, no shadows), **searchlight** (a narrow cold light from above).

The original light is still in the photo underneath, so big changes (noon → night) look painted; within a few hours of the original they look real. In step 3 describe the same light in the prompt.""", title="Relight")
    do_r = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="RELIGHT", style=USER)
    rg = [g.get(n, (CX, y + 140 + 50 * i)) for i, n in enumerate(("LOOK_P", "NORMALS", "DEPTH"))]
    relight = g.node("RelightingNode", (CX, y + 290), (520, 640), [("lights_config", json.dumps(LIGHT_LATE))],
                     title="THE LIGHT · drag the lights on the sphere", style=USER)
    for src, name in zip(rg, ("rgb", "normals", "depth")):
        g.link(src, 0, relight, name)
    g.group("③ Relight (same picture, new light)", [n3, do_r, relight] + rg + [g.set_("DO_RELIGHT", do_r, 0, (CX, y + 970)),
                                                                               g.set_("RELIT", relight, 0, (CX + 260, y + 970))], G_STEP)

    x = 2800
    fg = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("RELIT", "LOOK_P", "DO_RELIGHT", "SHOT", "LOOK_NAME"))}
    rsw = g.node("ComfySwitchNode", (x + 260, HY), (340, 100), [("switch", True)], title="RELIGHT? relit : as is")
    pt = strf(g, (x + 260, HY + 140), "londonww/{a}/looks/{b}_touched", [fg["SHOT"], fg["LOOK_NAME"]], "file name")
    g.link(fg["LOOK_P"], 0, rsw, "on_false")
    g.link(fg["RELIT"], 0, rsw, "on_true")
    g.link(fg["DO_RELIGHT"], 0, rsw, "switch", "BOOLEAN")
    g.group("The result and its file name", list(fg.values()) + [rsw, pt, g.set_("FINAL", rsw, 0, (x + 260, HY + 320)),
                                                                 g.set_("P_TOUCHED", pt, 0, (x + 260, HY + 370))], G_HOOD)

    RX = 1100
    r = {n: g.get(n, (RX, yy)) for n, yy in (("FINAL", 0), ("P_TOUCHED", 50), ("LOOK", 1060), ("WALL_PAINTED", 1160))}
    r2 = g.get("FINAL", (RX, 1110))
    sv = g.node("SaveImage", (RX + 260, 0), (1000, 600), [("filename_prefix", "londonww/looks/touched")], title="THE TOUCHED-UP LOOK → START LOOK in step 3 (…_touched)")
    ba = g.node("ImageStitch", (RX + 260, 1060), (300, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")],
                title="Before | after")
    pv = g.node("PreviewImage", (RX + 260, 660), (1000, 340), [], title="BEFORE | AFTER")
    pw = g.node("PreviewImage", (RX + 600, 1060), (660, 400), [], title="What Qwen painted on the flattened wall")
    g.link(r["FINAL"], 0, sv, "images")
    g.link(r["P_TOUCHED"], 0, sv, "filename_prefix", "STRING")
    g.link(r["LOOK"], 0, ba, "image1")
    g.link(r2, 0, ba, "image2")
    g.link(ba, 0, pv, "images")
    g.link(r["WALL_PAINTED"], 0, pw, "images")
    g.group("④ Result (saved to output/londonww/SHOT/looks/)", list(r.values()) + [r2, sv, ba, pv, pw], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **On the wall**: Perspective Unwarp's flat picture goes through **Qwen Image 2.1 Edit** (25 steps, cfg 1, the same model as step 2) with WHAT TO PUT THERE; **Perspective Rewarp** maps it back with the stored corners, feathered (8 px), colours half matched to the surroundings, seams cleaned. A switch skips all of it when the wall is off (Qwen isn't loaded).
- **Geometry**: **MoGe 3** estimates the touched look in 3D: normals (which way each surface faces, OpenGL convention) and depth (white = near). **Normal Detail** adds the fine relief (bricks, rubble) from the photo back into MoGe's smooth normals, so the light catches it; MoGe's mask keeps it out of the sky (clouds would turn into relief).
- **Relight**: Lambert diffuse + soft speculars per light, ambient fill, shadows traced in screen space along the depth. Off, the switch passes the look through and MoGe doesn't run.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": NKD_LICENSE + " Qwen Image 2.1: Apache 2.0. MoGe 3: MIT.",
        "built_note": """## How this was built

New for LondonWW, around the **NKD VFX Tools** pack: its Perspective Unwarp / Rewarp pair, Relight and Normal Detail, with Qwen Image 2.1 Edit (from step 2) as the painter and MoGe 3 (from **3-passes**) for the normals and depth.

Tested on the Hampstead M5 look: the poster lands on the brick wall in perspective with the wall's grain and blur; the late-afternoon light warms the faces turned to the left and deepens the sky, with every car and bike in place.

**Try this**: the wall off and only RELIGHT with two lights (warm key + cold rim); a shop sign repainted with a period name; the relit look through step 3 next to the original (same SEED).""",
        "next_note": """## Next →

- **Step 3** (or 3b / 3c): `LOOK_touched_…png` as START LOOK. Describe the new light in its PROMPT (*low late-afternoon sun*).
- **After step 3**: **LondonWW/4-lens-finish** adds depth of field and a real lens to the shot.

Results: `output/londonww/SHOT/looks/`.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


def lens_finish():
    g = Graph()
    g.note((-660, -60), (600, 1400), f"""# LondonWW 4 · Lens finish

After step 3: give the finished shot the things a real camera adds and a video model doesn't: a **focus plane** and a **lens**. Both run on every frame, so the whole shot gets them.

- **② Focus**: depth of field from the plate's depth video (step 1): click where focus lands; nearer and further things soften in proportion to their distance. It follows the camera move, because the depth does.
- **③ Lens character**: barrel distortion, colour fringing at the edges and a vignette, like a real lens. Or straighten a wide-angle look instead (undistort).

## How to use it
1. **① The shot**: a take from step 3 / 3b / 3c and `depth.mp4` from step 1 (the same plate).
2. **② Focus** and **③ Lens**: set them on the nodes (run once first so they show the shot). Off to skip either.
3. **⑤ SHOT · LOOK NAME · TAKE**: the take's names, so the result lands in its folder as `…_lens`.
4. **Run**: about a minute for 4 s at 1920 × 1080 (no models, just image processing).

{NKD_NOTE}

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 480), """**SHOT VIDEO**: the take to finish (`output/londonww/SHOT/LOOK/TAKE/…mp4` from step 3, 3b or 3c). Its sound is kept.

**DEPTH VIDEO**: `depth.mp4` from step 1, the plate the shot follows. Frame by frame it tells the focus what is near and far, so the focus follows the camera move. (H3 takes are shorter: the depth's first frames are used.)""", title="The shot")
    vid = g.node("LoadVideo", (CX, 0), (290, 400), [("file", "londonww_shot.mp4"), ("upload", "image")], title="SHOT VIDEO", style=USER)
    dep = g.node("LoadVideo", (CX + 310, 0), (290, 400), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    g.group("① The shot", [n1, vid, dep, g.set_("SHOT_VIDEO", vid, 0, (CX, 440)), g.set_("DEPTH_VIDEO", dep, 0, (CX + 260, 440))], G_STEP)

    RX = 1100
    names = name_controls(g, RX + 260, 0, "ltx")

    HY = 3000
    hg = {n: g.get(n, (0, HY + i * 50)) for i, n in enumerate(("SHOT_VIDEO", "DEPTH_VIDEO"))}
    vc = g.node("GetVideoComponents", (260, HY), (340, 140), [], title="Shot → frames + sound")
    dc = g.node("GetVideoComponents", (260, HY + 180), (340, 140), [], title="Depth → frames")
    g.link(hg["SHOT_VIDEO"], 0, vc, "video")
    g.link(hg["DEPTH_VIDEO"], 0, dc, "video")
    hood = list(hg.values()) + [vc, dc, g.set_("FRAMES", vc, 0, (260, HY + 360)), g.set_("AUDIO", vc, 1, (260, HY + 410)), g.set_("DEPTHF", dc, 0, (260, HY + 460))]

    y = 620
    n2 = g.note((0, y), (400, 640), """**FOCUS** (on): **NKD Lens Blur** blurs each frame by its depth: a sharp band around the focus distance, softer in front of and behind it. A prompt can't ask a video model for a real focus plane; this is one.

**THE FOCUS**: after the first run the first frame shows on the node: **click** where focus lands (the default is the middle of the frame, a little low), set how strong the blur is and how deep the sharp band is.

The depth comes from the plate, so the focus stays on the same thing as the camera moves (a fixed focus distance, not a focus pull). Keep it subtle: a little softness behind the subject reads as a lens; a lot reads as a miniature.""", title="Focus")
    do_f = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="FOCUS (depth of field)", style=USER)
    fgets = [g.get("FRAMES", (CX, y + 140)), g.get("DEPTHF", (CX, y + 190))]
    blur = g.node("NKDLensBlurNode", (CX, y + 240), (520, 560), [("blur_config", json.dumps(FOCUS))], title="THE FOCUS · click where it lands", style=USER)
    g.link(fgets[0], 0, blur, "rgb")
    g.link(fgets[1], 0, blur, "depth")
    g.group("② Focus (depth of field from the plate's depth)", [n2, do_f, blur] + fgets + [g.set_("DO_FOCUS", do_f, 0, (CX, y + 840)),
                                                                                         g.set_("BLURRED", blur, 0, (CX + 260, y + 840))], G_STEP)
    x = 700
    sg1 = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("BLURRED", "FRAMES", "DO_FOCUS"))}
    fsw = g.node("ComfySwitchNode", (x + 260, HY), (340, 100), [("switch", True)], title="FOCUS? blurred : as is")
    g.link(sg1["FRAMES"], 0, fsw, "on_false")
    g.link(sg1["BLURRED"], 0, fsw, "on_true")
    g.link(sg1["DO_FOCUS"], 0, fsw, "switch", "BOOLEAN")
    hood += list(sg1.values()) + [fsw, g.set_("FOCUSED", fsw, 0, (x + 260, HY + 140))]

    y = 1640
    n3 = g.note((0, y), (400, 720), """**LENS CHARACTER** (on): **NKD Lens Distort** gives the clean AI frames what a real lens does: **distortion** (k1: + barrel, − pincushion), **colour fringing** towards the edges (ca red / ca blue a hair either side of 1), a **vignette**, and a slight **zoom** so the bent edges stay outside the frame.

Defaults: a gentle barrel (k1 0.03, zoom 1.03), fringing 1.003 / 0.997, vignette 0.3: noticeable side by side, invisible on its own, which is the point.

**Match the plate's lens**: open the node's editor on a frame of the **plate** and trace a few lines that are straight in reality (a kerb, a roofline, a door frame): it solves k1 / k2 for that lens. Copy the numbers here, and the WW2 shot bends exactly like the footage it replaces, so it cuts in.

**mode undistort** does the opposite: straightens a wide-angle shot.""", title="Lens character")
    do_l = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="LENS CHARACTER", style=USER)
    lget = g.get("FOCUSED", (CX, y + 140))
    lens = g.node("NKDLensDistort", (CX, y + 190), (520, 900), [("lens_state", "{}"), ("mode", "distort"), ("k1", 0.03), ("k2", 0.0), ("k3", 0.0), ("p1", 0.0),
                  ("p2", 0.0), ("center_x", 0.0), ("center_y", 0.0), ("squeeze", 1.0), ("zoom", 1.03), ("ca_red", 1.003), ("ca_blue", 0.997), ("ca_falloff", 1.0),
                  ("vignette_amount", 0.3), ("vignette_falloff", 2.5), ("edge_mode", "reflect"), ("composite", True), ("feather", 8), ("edge_hardness", 0.0),
                  ("diff_threshold", 0.02)], title="THE LENS · distortion, fringing, vignette", style=USER)
    g.link(lget, 0, lens, "image")
    g.group("③ Lens character", [n3, do_l, lget, lens, g.set_("DO_LENS", do_l, 0, (CX, y + 1130)), g.set_("LENSED", lens, 0, (CX + 260, y + 1130))], G_STEP)

    x = 1440
    sg2 = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("LENSED", "FOCUSED", "DO_LENS", "AUDIO", "FRAMES", "SHOT", "LOOK_NAME", "TAKE"))}
    lsw = g.node("ComfySwitchNode", (x + 260, HY), (340, 100), [("switch", True)], title="LENS? with it : as is")
    out = g.node("CreateVideo", (x + 260, HY + 140), (340, 100), [("fps", float(FPS))], title="Finished frames + sound → video")
    b_fit = g.node("ImageScale", (x + 640, HY), (300, 150), [("upscale_method", "lanczos"), ("width", 960), ("height", 540), ("crop", "center")], title="Before → 960 × 540")
    a_fit = g.node("ImageScale", (x + 640, HY + 190), (300, 150), [("upscale_method", "lanczos"), ("width", 960), ("height", 540), ("crop", "center")], title="After → 960 × 540")
    ba = g.node("ImageStitch", (x + 640, HY + 380), (300, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 8), ("spacing_color", "black")],
                title="Before | after")
    cmp_v = g.node("CreateVideo", (x + 640, HY + 590), (300, 100), [("fps", float(FPS))], title="→ video")
    sl = [sg2["SHOT"], sg2["LOOK_NAME"], sg2["TAKE"]]
    p_lens = strf(g, (x + 980, HY), "londonww/{a}/{b}/{c}/{a}_{b}_{c}_lens", sl, "file name · _lens")
    p_cmp = strf(g, (x + 980, HY + 170), "londonww/{a}/{b}/{c}/{a}_{b}_{c}_lens_before-after", sl, "file name · _lens_before-after")
    g.link(sg2["FOCUSED"], 0, lsw, "on_false")
    g.link(sg2["LENSED"], 0, lsw, "on_true")
    g.link(sg2["DO_LENS"], 0, lsw, "switch", "BOOLEAN")
    g.link(lsw, 0, out, "images")
    g.link(sg2["AUDIO"], 0, out, "audio")
    g.link(sg2["FRAMES"], 0, b_fit, "image")
    g.link(lsw, 0, a_fit, "image")
    g.link(b_fit, 0, ba, "image1")
    g.link(a_fit, 0, ba, "image2")
    g.link(ba, 0, cmp_v, "images")
    g.link(sg2["AUDIO"], 0, cmp_v, "audio")
    hood += list(sg2.values()) + [lsw, out, b_fit, a_fit, ba, cmp_v, p_lens, p_cmp, g.set_("FINISHED", out, 0, (x + 980, HY + 360)),
                                  g.set_("COMPARE", cmp_v, 0, (x + 980, HY + 410)), g.set_("P_LENS", p_lens, 0, (x + 980, HY + 460)),
                                  g.set_("P_CMP", p_cmp, 0, (x + 980, HY + 510))]
    g.group("Frames, focus and lens switches, the finished video and its file names", hood, G_HOOD)

    r = {n: g.get(n, (RX, yy)) for n, yy in (("FINISHED", 170), ("P_LENS", 220), ("COMPARE", 870), ("P_CMP", 920))}
    sv = g.node("SaveVideo", (RX + 260, 170), (1000, 640), [("filename_prefix", "londonww/video/lens"), ("format", "auto"), ("format.codec", "auto")],
                title="THE FINISHED SHOT (…_lens, in the take's folder)")
    sc = g.node("SaveVideo", (RX + 260, 870), (1000, 340), [("filename_prefix", "londonww/video/lens_cmp"), ("format", "auto"), ("format.codec", "auto")],
                title="Before | after (…_lens_before-after)")
    g.link(r["FINISHED"], 0, sv, "video")
    g.link(r["P_LENS"], 0, sv, "filename_prefix", "STRING")
    g.link(r["COMPARE"], 0, sc, "video")
    g.link(r["P_CMP"], 0, sc, "filename_prefix", "STRING")
    g.group("⑤ Result · filed with the take (SHOT / LOOK / TAKE)", names + list(r.values()) + [sv, sc], G_RESULT)

    g.note((-660, HY - 60), (600, 520), """## Under the hood

- The shot is split into frames and sound; the depth video into frames (white = near).
- **Lens Blur**, frame by frame: the sharp band sits around the depth under the focus point; outside it, a bank of 8 blurs is mixed by distance from the band (smoothed, so there are no rings at its edges).
- **Lens Distort**: a Brown-Conrady lens model (k1–k3 radial, p1/p2 tangential) remaps every frame, red and blue scaled slightly apart for the fringing, then the vignette; *reflect* fills any edge pixels the zoom doesn't hide.
- Switches skip what is off; the frames are joined with the original sound at 24 fps, plus a before | after video at half size.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": NKD_LICENSE,
        "built_note": """## How this was built

New for LondonWW, around the **NKD VFX Tools** pack (Lens Blur, Lens Distort). No AI model: it is the camera part of compositing, done in ComfyUI so the take comes out finished, in its own folder.

**Try this**: focus on the pub vs on the car in front; LENS with k1 0.08 (obvious) then back to 0.03; trace the plate's kerbs in the lens editor and use its numbers.""",
        "next_note": """## Next →

- **Upscale / HDR**: **7-finish/upscale-video**, **7-finish/hdr-aces**.
- **A different light**: back to **2b-touch-up-look**, then step 3 again.

Results: `output/londonww/SHOT/LOOK/TAKE/…_lens`.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


def build():
    return [(FOLDER / "2b-touch-up-look/LondonWW 2b - Touch up the look (NKD VFX Tools).json", touch_up_look()),
            (FOLDER / "4-lens-finish/LondonWW 4 - Lens finish (NKD VFX Tools).json", lens_finish()),(FOLDER / "1-prep-plate/LondonWW 1 - Prep the plate (Depth Pro 2).json", prep_plate()),
            (FOLDER / "2-ww2-look/LondonWW 2 - WW2 look frames (Qwen Image 2.1).json", ww2_look()),
            (FOLDER / "3-plate-to-video/LondonWW 3 - Plate to video (LTX-2.5 Union Control).json", plate_to_video()),
            (FOLDER / "3b-plate-to-video-h3/LondonWW 3b - Plate to video (MiniMax H3).json", plate_to_video_h3()),
            (FOLDER / "3c-plate-to-video-matched-end/LondonWW 3c - Plate to video, matching end frame (LTX-2.5).json", plate_to_video_matched())]
