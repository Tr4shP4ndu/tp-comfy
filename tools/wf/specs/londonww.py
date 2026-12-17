"""LondonWW: a lookdev pipeline for one shot. A 4-second plate of London (street or drone) → its first frame restyled as
WW2 / Blitz damage (Qwen Image 2.1 Edit) → a 4-second video that keeps the plate's camera move (LTX-2.5 + the Union
Control IC-LoRA, guided by the plate's Depth Pro 2 depth).

Three workflows, one model family each, run one after the other so the GPU only ever holds one of them.
"""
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

Each step loads one model family and saves to `output/londonww/`, so run them one after the other."""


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
2. **Run**. ~3 min for 4 s at 1920 × 1080 (RTX 3090, depth model H). Files in `output/londonww/plate/`.

No clip yet, only a screenshot? Turn **IS VIDEO** off and load it as **IMAGE**: you get the first frame and its depth, enough for step 2.

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 560), """**VIDEO**: any clip (MP4, MOV). It is read at **24 fps** whatever its own rate (25, 30, 60 fps footage is resampled), so 4 seconds stays 4 seconds.

**START**: where the 4 seconds begin, in seconds from the start of the clip. The frame at START is the **first frame**; the one SECONDS later is the **last frame**.

**SECONDS**: how long (4). LTX in step 3 needs 8n + 1 frames: 4 s → 97 frames.

**IS VIDEO** off: use **IMAGE** instead (a still, e.g. a screenshot).

Pick a stretch with **one steady move** (a drone drift, a slow push down the street) and no cuts.""", title="Your plate")
    vid = g.node("VHS_LoadVideo", (CX, 0), (480, 640), [("video", PLATE_CLIP), ("force_rate", FPS), ("custom_width", 0), ("custom_height", 1080),
                 ("frame_load_cap", 97), ("skip_first_frames", 0), ("select_every_nth", 1), ("format", "AnimateDiff")], title="VIDEO", style=USER)
    vhs_widgets(vid, PLATE_CLIP)
    img = g.node("LoadImage", (CX + 520, 0), (440, 400), [("image", PLATE_FIRST), ("upload", "image")], title="IMAGE (when IS VIDEO is off)", style=USER)
    is_v = g.node("PrimitiveBoolean", (CX + 520, 440), (440, 70), [("value", True)], title="IS VIDEO", style=USER)
    start = g.node("PrimitiveFloat", (CX + 520, 550), (440, 80), [("value", 0.0)], title="START (seconds)", style=USER)
    secs = g.node("PrimitiveFloat", (CX + 520, 670), (440, 80), [("value", 4.0)], title="SECONDS", style=USER)
    sets = [g.set_("FRAMES_IN", vid, 0, (CX, 690)), g.set_("IMAGE", img, 0, (CX + 260, 690)), g.set_("IS_VIDEO", is_v, 0, (CX, 740))]
    # START / SECONDS → the loader's skip and frame cap (inside this group, so no wire leaves it)
    skip = g.node("ComfyMathExpression", (CX + 1000, 0), (300, 110), [("expression", f"round(a * {FPS})")], title="START → frames to skip", sockets=M1)
    cap = g.node("ComfyMathExpression", (CX + 1000, 150), (300, 110), [("expression", f"1 + floor(a * {FPS} / 8) * 8")], title="SECONDS → 8n + 1 frames",
                 sockets=M1)
    g.link(start, 0, skip, "values.a", "FLOAT")
    g.link(secs, 0, cap, "values.a", "FLOAT")
    g.link(skip, 1, vid, "skip_first_frames", "INT")
    g.link(cap, 1, vid, "frame_load_cap", "INT")
    g.group("① Plate", [n1, vid, img, is_v, start, secs, skip, cap] + sets, G_STEP)

    y = 900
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
    gfr, gd, gdm, gfp = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "DEPTH", "DEPTH_M", "FOCAL_PX")))
    first = g.node("ImageFromBatch", (x + 260, HY), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame")
    last = g.node("ImageFromBatch", (x + 260, HY + 140), (340, 100), [("batch_index", -1), ("length", 1)], title="Last frame")
    d_first = g.node("ImageFromBatch", (x + 260, HY + 280), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    st = g.node("ImageStitch", (x + 260, HY + 420), (340, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0),
                                                                ("spacing_color", "white")], title="First frame | its depth")
    v_plate = g.node("CreateVideo", (x + 640, HY), (340, 100), [("fps", float(FPS))], title="Plate → video (24 fps)")
    v_depth = g.node("CreateVideo", (x + 640, HY + 140), (340, 100), [("fps", float(FPS))], title="Depth → video (24 fps)")
    zexr = g.node("DepthPro2SaveFloat", (x + 640, HY + 280), (340, 170), [("filename_prefix", "londonww/plate/z/depth"), ("format", "exr"), ("sky_value", 1000.0)],
                  title="Z depth EXR, metres (muted: Ctrl+M to save)", mode=2)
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
    g.group("Exports · first / last frame, videos, Z EXR", [gfr, gd, gdm, gfp, first, last, d_first, st, v_plate, v_depth, zexr] + osets, G_HOOD)

    RX = 2700
    r = {n: g.get(n, (RX, yy)) for n, yy in (("CHECK", 0), ("FIRST", 640), ("LAST", 690), ("PLATE_VIDEO", 1080), ("DEPTH_VIDEO", 1130))}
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
    g.group("③ Results (saved to output/londonww/plate/)", list(r.values()) + [cmp_, s_first, s_last, s_plate, s_depth], G_RESULT)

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

Results: `output/londonww/plate/`.""",
    }, hood_y=HY, right_x=RX + 1220)
    return g


# ============================================================================
# 2 · WW2 look frames (Qwen Image 2.1 Edit)
# ============================================================================

KEEP = ("Remove modern cars, buses, bikes, signs and street furniture. Photorealistic. Keep the camera angle, the framing, the street layout "
        "and the position and outline of every building exactly the same.")
LOOKS = [
    ("Blitz - morning after", "Turn this into London in 1940, the morning after a Blitz air raid: bomb-damaged buildings with gutted, blackened "
     "facades, collapsed roofs and broken windows, heaps of rubble and broken bricks across the road, smoke and dust hanging in the air, overcast "
     "grey sky, muted period colours."),
    ("Night raid - fires", "Turn this into London during a 1940 night air raid: several buildings burning with bright orange flames in the windows, "
     "thick smoke columns, searchlight beams crossing the dark sky, firelight reflecting on the wet road, embers in the air."),
    ("Ash and drizzle", "Turn this into wartime London in 1941 after heavy bombing, in cold drizzle: wet rubble heaps, damaged and boarded-up "
     "buildings, sandbags, puddles, low cloud, barrage balloons in the sky, a desaturated grey-brown palette."),
    ("Aerial damage survey", "Turn this into an aerial view of London in 1940 after a bombing raid: roofs blown open showing burnt interiors, some "
     "buildings reduced to empty shells, bomb craters and rubble in the streets, scorch marks, smoke rising from several fires, flat overcast light."),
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

Restyles the plate's **first frame** (and, optionally, the last) as **wartime London**: bomb damage, rubble, smoke, period colour, modern things removed, while keeping the **camera, framing and buildings where they are**, so they still line up with the plate in step 3.

Step 3 starts on the look you pick and follows the plate from there.

**Qwen Image 2.1 Edit** keeps the untouched structure best of the edit models here.

## How to use it
1. **① First frame**: `first_…png` from step 1 (and `last_…png` if you turn ALSO THE LAST FRAME on).
2. **② Look**: a preset, plus EXTRA NOTES for this shot.
3. **③ Variations**: how many to make (4).
4. **Run** (~1 min for 4 at WORK SIZE 1024). Pick one in `output/londonww/look/` (`s1940_look_00001.003.png` = seed 1940, variation 3; its end frame, if made, is `s1940_end_00001.003.png`).

{PIPELINE}""", title="START HERE")

    n1 = g.note((0, 0), (400, 560), """**FIRST FRAME** / **LAST FRAME**: `first_…png` and `last_…png` from step 1 (`output/londonww/plate/`). Drag them from the Assets / Queue panel onto these nodes, or upload them.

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
    n2 = g.note((0, y), (400, 620), f"""**LOOK**: the period and the damage, as a full edit instruction (the lines in **LOOKS LIBRARY**, edit them freely). *Aerial damage survey* is for drone / top-down shots.

**Your own look:** add a line `Name:: instruction` to the library and type the same Name into LOOK's empty option. Plain names only (letters, numbers, spaces, & and -): brackets or commas break the lookup.

**EXTRA NOTES**: what this shot needs: *the dome on the corner building is half collapsed*, *a fire engine from the 1940s in the street*, *the bus is a burnt-out wreck*.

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

    # ---- split the pair back into first and last, at the plate frames' size; pick what to save
    x = 3640
    s1, s2, gf2, gdp, gal2, gt2, gsd = (g.get(n, (x, HY + i * 50)) for i, n in
                                        enumerate(("SAMPLE_1", "SAMPLE_2", "FIRST", "DO_PAIR", "ALSO_LAST", "TINY", "SEED")))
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
    p_look = g.node("StringFormat", (x + 1020, HY), (340, 120), [("f_string", "londonww/look/s{a}_look")], title="look file name (with the seed)",
                    sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
    p_end = g.node("StringFormat", (x + 1020, HY + 160), (340, 120), [("f_string", "londonww/look/s{a}_end")], title="end file name (with the seed)",
                   sockets=[{"name": "values.a", "type": "*", "shape": 7, "label": "a"}, {"name": "values.b", "type": "*", "label": "b"}])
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
    g.link(gsd, 0, p_look, "values.a")
    g.link(gsd, 0, p_end, "values.a")
    ssets = [g.set_("LOOKS", looks, 0, (x + 1020, HY + 320)), g.set_("ENDS", ends, 0, (x + 1020, HY + 370)),
             g.set_("LOOK_PREFIX", p_look, 0, (x + 1020, HY + 420)), g.set_("END_PREFIX", p_end, 0, (x + 1020, HY + 470))]
    g.group("Split the pair · first and last at the frames' size", [s1, s2, gf2, gdp, gal2, gt2, gsd, hsz, half, top, bot, fsz, up_t, up_b, looks, ends_r,
                                                                     ends, p_look, p_end] + ssets, G_HOOD)

    RX = 1500
    r = {n: g.get(n, (RX, yy)) for n, yy in (("LOOKS", 0), ("ENDS", 600), ("LOOK_PREFIX", 1200), ("END_PREFIX", 1250), ("ALSO_LAST", 1300),
                                             ("INSTRUCTION", 1580))}
    pv_l = g.node("PreviewImage", (RX + 260, 0), (1000, 560), [], title="LOOKS · first frame")
    pv_e = g.node("PreviewImage", (RX + 260, 600), (1000, 560), [], title="END LOOKS · last frame (same order)")
    sv_l = vhs_png_save(g, (RX + 260, 1200), (480, 320), "s…_look_…png → START LOOK in step 3")
    sv_e = vhs_png_save(g, (RX + 780, 1200), (480, 320), "s…_end_…png → END LOOK in step 3")
    shown = g.node("PreviewAny", (RX + 260, 1580), (1000, 220), [], title="Instruction sent to the model")
    g.link(r["LOOKS"], 0, pv_l, "images")
    g.link(r["ENDS"], 0, pv_e, "images")
    g.link(r["LOOKS"], 0, sv_l, "images")
    g.link(r["LOOK_PREFIX"], 0, sv_l, "filename_prefix", "STRING")
    g.link(r["ENDS"], 0, sv_e, "images")
    g.link(r["END_PREFIX"], 0, sv_e, "filename_prefix", "STRING")
    g.link(r["ALSO_LAST"], 0, sv_e, "save_output", "BOOLEAN")
    g.link(r["INSTRUCTION"], 0, shown, "source")
    g.group("④ Result (saved to output/londonww/look/)", list(r.values()) + [pv_l, pv_e, sv_l, sv_e, shown], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **The instruction**: the LOOK's line is pulled from the library (*Format Text* builds the search, *Extract Text* finds it), then EXTRA NOTES and the keep-it-aligned sentence are added. For the pair it starts with *two frames of the same shot… make exactly the same change to both halves*.
- **One by one** (default): sample 1 edits the first frame, sample 2 the last, with the same seed.
- **SAME DAMAGE ON BOTH**: first and last are stacked into one tall picture and edited once, at ~1.4× WORK SIZE so each half keeps the same detail; then cut back in two and scaled to the frames' size. Switches pick the route; the unused one never runs.
- **× VARIATIONS**: the starting latent is repeated, so one run samples several versions. The files are saved by VideoHelperSuite (its *save_output* skips the end frames when ALSO THE LAST FRAME is off); it also leaves a `…_00001.png` copy of variation 1.""", title="Under the hood")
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

Results: `output/londonww/look/`.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


# ============================================================================
# 3 · Plate to video (LTX-2.5 + Union Control IC-LoRA, depth guide, two passes)
# ============================================================================

VIDEO_PROMPT = ("London, 1940, the morning after an air raid. Smoke drifts slowly from the ruined buildings, dust and ash float through the hazy air "
                "and small fires smoulder in the rubble. The camera moves smoothly and steadily through the scene. Photorealistic, 35mm period film look.\n"
                "Sound: wind through the empty street, crackling embers, a distant fire-engine bell.")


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
5. **Run**. Final **1920 × 1080**, 24 fps, in `output/londonww/video/`. A few minutes on the RTX 3090 (two passes).

{PIPELINE}""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/look/s…_look_…png`). The video starts exactly on it.

It must be the restyled **first frame of the same plate** as the depth video, or the first frame and the move won't agree.""")

    y = 620
    n2 = g.note((0, y), (400, 530), """**FOLLOW THE PLATE** (on): follow the **full video**: the move, the angle and the building shapes come from **DEPTH VIDEO**, `depth.mp4` from step 1 (download it there: right-click the video → Save, then upload it here). The first 97 frames (4 s at 24 fps) are used.

**Off**: **first and last frame only**: the depth video is ignored, and LTX moves from the START LOOK to the END LOOK on its own, steered by the prompt's camera words. Use it for stills, or when the plate's move fights the new look.""", title="Camera move")
    follow = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="FOLLOW THE PLATE", style=USER)
    depth = g.node("LoadVideo", (CX, y + 110), (520, 420), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    s2 = [g.set_("FOLLOW", follow, 0, (CX, y + 560)), g.set_("DEPTH_VIDEO", depth, 0, (CX + 260, y + 560))]
    g.group("② Camera move (follow the plate, or first → last)", [n2, follow, depth] + s2, G_STEP)

    y = 1360
    n3 = g.note((0, y), (400, 460), """Describe the **atmosphere** and the **sound**, not the layout: the start look already shows the place, and the depth already sets the move.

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

    # pass 2: 2× in latent space, start look again, 3 refine steps (no guide, as in Lightricks' example)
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
    g.link(i2v2, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(msw, 0, cfg2, "model")
    g.link(crop, 0, cfg2, "positive")
    g.link(crop, 1, cfg2, "negative")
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
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sep2, 0, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(vdec, 0, hd, "image")
    g.link(sep2, 1, adec, "samples")
    g.link(avae, 0, adec, "audio_vae")
    g.link(hd, 0, video, "images")
    g.link(adec, 0, video, "audio")
    vsets = [g.set_("VIDEO", video, 0, (x7, HY + 740))]
    g.group("Model · LTX-2.5 + Union Control (pass 1 guided by depth, pass 2 2× refine)",
            [unet, lora, clip, vvae, avae, up_m, fps, gp, gsi, gei, gg, ggs, gue, gsd, gfo, pos, neg, cond, empty, i2v1, endg, msw] + sw + fsw
            + [guide, aud, cat1, cfg1, noise1, samp, sig1, sca1, sep1, crop, ups, i2v2, cat2, cfg2, noise2, sig2, sca2,
               sep2, vdec, hd, adec, video] + vsets, G_HOOD)

    RX = 1100
    rv, rg = g.get("VIDEO", (RX, 0)), g.get("GUIDE", (RX, 760))
    sv = g.node("SaveVideo", (RX + 260, 0), (1000, 700), [("filename_prefix", "londonww/video/ww2"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT (saved to output/londonww/video/)")
    g_first = g.node("ImageFromBatch", (RX + 260, 760), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    pv = g.node("PreviewImage", (RX + 640, 760), (620, 400), [], title="The depth it followed (first frame; FOLLOW THE PLATE on)")
    g.link(rv, 0, sv, "video")
    g.link(rg, 0, g_first, "image")
    g.link(g_first, 0, pv, "images")
    g.group("⑤ Result", [rv, rg, sv, g_first, pv], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Inputs**: the start look (and end look) **sharpened by SeedVR2** (SHARPEN LOOK), scaled to the final 2048 × 1152 and lightly compressed like a video frame; the depth video cut to 97 frames at the first pass's 1024 × 576.
- **Pass 1** (1024 × 576, 8 distilled steps): the start look placed in the first frame, the end look added as a guide on the last frame, and (FOLLOW THE PLATE) the **depth video attached as the Union Control IC-LoRA guide** at GUIDE STRENGTH. Off, switches skip the IC-LoRA and the guide: plain LTX-2.5 first → last frame. Video and sound are sampled together.
- The guide frames are cropped off, the video latent is enlarged **2× in latent space**, the start look is placed again, and **pass 2** refines for 3 steps (no guide: the motion is already set).
- **Decode** (tiled, to fit the 3090), scale to **1920 × 1080**, join with the sound at 24 fps.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": LTX_LICENSE + " SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

From Lightricks' example **LTX-2.5 IC-LoRA Union Control (distilled)** in the ComfyUI-LTXVideo pack, unpacked, with the same two-stage recipe and sigma lists. Changed: the int8 transformer and text model (fit the 3090); the control signal is **Depth Pro 2** depth made in step 1 (the example runs Video Depth Anything on the reference clip); a fixed 16:9 size and 4 s; an optional end-frame guide; the API-key prompt enhancer left out.

The Union LoRA is from LTX-2.3 and is used on LTX-2.5 as in Lightricks' own example. It reads its guide at half size (*ref0.5*), so the first pass is 1024 × 576 (both multiples of 64).

**Try this**: FOLLOW THE PLATE on vs off on the same pair and SEED (same move? same angle?); GUIDE STRENGTH 0.5 vs 0.9; the drone plate with *Aerial damage survey*.""",
        "next_note": """## Next →

- **Compare with the plate**: play `output/londonww/plate/plate_….mp4` and this side by side: same move?
- **Sharper final**: **7-finish/upscale-video** (SeedVR2).
- **HDR / ACES for the grade**: **7-finish/hdr-video-ltx** or **7-finish/hdr-aces**.
- **Another look on the same move**: back to step 2, keep the depth video.
- **Hold the last second too**: **3c-plate-to-video-matched-end** (this, run twice).

Results: `output/londonww/video/`.""",
    }, hood_y=HY, right_x=RX + 1320)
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
    g.link(i2v2, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(model, 0, cfg2, "model")
    g.link(crop, 0, cfg2, "positive")
    g.link(crop, 1, cfg2, "negative")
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
4. **Run**: ~5–6 min on the RTX 3090 (two shots). Both are saved: `ww2_matched_…` (run B) and `ww2_runA_…` (= step 3's result).

{PIPELINE}""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/look/s…_look_…png`), the restyled **first frame of the same plate** as the depth video.

No END LOOK here: it is made from run A.""")

    y = 620
    n2 = g.note((0, y), (400, 420), """**DEPTH VIDEO**: `depth.mp4` from step 1 (download it there: right-click the video → Save, then upload it here). Both runs follow it: the move, the angle and the building shapes. The first 97 frames (4 s at 24 fps) are used.""", title="Depth video")
    depth = g.node("LoadVideo", (CX, y), (520, 420), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    g.group("② Depth video (the camera move)", [n2, depth, g.set_("DEPTH_VIDEO", depth, 0, (CX, y + 450))], G_STEP)

    y = 1240
    n3 = g.note((0, y), (400, 460), """Describe the **atmosphere** and the **sound**, not the layout: the start look already shows the place, and the depth already sets the move.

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
    rv, ra, re_ = g.get("VIDEO", (RX, 0)), g.get("VIDEO_A", (RX, 760)), g.get("END_SHOWN", (RX, 810))
    sv = g.node("SaveVideo", (RX + 260, 0), (1000, 700), [("filename_prefix", "londonww/video/ww2_matched"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT · held at both ends (output/londonww/video/ww2_matched_…)")
    sa = g.node("SaveVideo", (RX + 260, 760), (480, 420), [("filename_prefix", "londonww/video/ww2_runA"), ("format", "auto"), ("format.codec", "auto")],
                title="Run A · start look only (= step 3)")
    pe = g.node("PreviewImage", (RX + 780, 760), (480, 420), [], title="The end frame it made (sharpened)")
    g.link(rv, 0, sv, "video")
    g.link(ra, 0, sa, "video")
    g.link(re_, 0, pe, "images")
    g.group("⑤ Result", [rv, ra, re_, sv, sa, pe], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Run A** is step 3 with FOLLOW THE PLATE on and no end look: pass 1 at 1024 × 576 with the depth video as the Union Control IC-LoRA guide, pass 2 refines 2× in latent space, decode.
- Its **last frame** (2048 × 1152) goes through the same **SeedVR2** sharpening as the start look and becomes the end frame.
- **Run B** repeats run A with the end frame added as a guide on the last frame (LTXVAddGuide). Same seed, same depth, same prompt.
- The LTX models are loaded once and shared through named links (*LTX_MODEL*, *LTX_CLIP*…); SeedVR2 too (*SVR_UNET*, *SVR_VAE*).""", title="Under the hood")
    add_teaching_notes(g, {
        "license": LTX_LICENSE + " SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

**3-plate-to-video**, duplicated and run twice. Tested on a walk-forward plate (Hampstead, 4 s): an end look made separately in step 2 lost detail in the middle of the shot (a fade between two different pictures: sharpness 18.5 → 12.3 → 15.2); the end frame taken from run A kept it steady (19.3 → 18.4 → 18.2), like run A itself.

Also tried and dropped: telling Qwen Image 2.1 or Qwen Image Edit 2511 to give the plate's last frame the start look's damage. Both matched the look but copied the start's **framing** (a foreground tree that should fill the edge stayed small).

**Try this**: compare `ww2_runA_…` and `ww2_matched_…`; the end of the shot is where they differ.""",
        "next_note": """## Next →

- **Compare with the plate**: `output/londonww/plate/plate_….mp4` side by side.
- **Sharper final**: **7-finish/upscale-video** (SeedVR2).
- **Only need run A?** That is step 3 with its defaults (a little faster).

Results: `output/londonww/video/`.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


# ============================================================================
# 3b · Plate to video (MiniMax H3 + Fun ControlNet Union)
# ============================================================================

H3 = "Comfy-Org/MiniMax-H3"
H3_PROMPT = ("London, 1940, the morning after an air raid. Smoke drifts slowly from the ruined buildings, dust and ash float through the hazy air "
             "and small fires smoulder in the rubble. Camera: a slow, steady push forward down the street. Photorealistic, 35mm period film look.\n"
             "Sound: wind through the empty street, crackling embers, a distant fire-engine bell.")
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
5. **Run**. Saved to `output/londonww/video/`.

{PIPELINE}

**3b** is the alternative to step 3: run one or the other.""", title="START HERE")

    start_look_controls(g, """**START LOOK**: the variation you picked in step 2 (`output/londonww/look/s…_look_…png`). The video starts on it.

With FOLLOW THE PLATE on, it must be the restyled **first frame of the same plate** as the depth video.""")

    y = 620
    n2 = g.note((0, y), (400, 520), """**FOLLOW THE PLATE** on: the video moves like the plate, read from **DEPTH VIDEO** (`depth.mp4` from step 1).

Off: the depth video is ignored and the move comes from the prompt's **Camera:** line. Use this for **screenshots and stills**, or to try a different move on the same look.""", title="Camera move")
    follow = g.node("PrimitiveBoolean", (CX, y), (520, 70), [("value", True)], title="FOLLOW THE PLATE", style=USER)
    depth = g.node("LoadVideo", (CX, y + 110), (520, 420), [("file", DEPTH_CLIP), ("upload", "image")], title="DEPTH VIDEO", style=USER)
    s2 = [g.set_("FOLLOW", follow, 0, (CX, y + 560)), g.set_("DEPTH_VIDEO", depth, 0, (CX + 260, y + 560))]
    g.group("② Camera move (plate or prompt)", [n2, follow, depth] + s2, G_STEP)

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
    rv, rc = g.get("VIDEO", (RX, 0)), g.get("CONTROL", (RX, 760))
    sv = g.node("SaveVideo", (RX + 260, 0), (1000, 700), [("filename_prefix", "londonww/video/ww2_h3"), ("format", "auto"), ("format.codec", "auto")],
                title="THE SHOT (saved to output/londonww/video/)")
    c_first = g.node("ImageFromBatch", (RX + 260, 760), (340, 100), [("batch_index", 0), ("length", 1)], title="First depth frame")
    pv = g.node("PreviewImage", (RX + 640, 760), (620, 400), [], title="The depth it followed (first frame)")
    g.link(rv, 0, sv, "video")
    g.link(rc, 0, c_first, "image")
    g.link(c_first, 0, pv, "images")
    g.group("⑤ Result", [rv, rc, sv, c_first, pv], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Models**: the H3 image-to-video model with the **Turbo LoRA** (8 steps), a 32B vision-language text model that reads the prompt *and* the start look, and two VAEs (pictures, **sound**).
- **Fun ControlNet Union** (Alibaba PAI) is a small branch **patched onto H3**: it reads the depth video, encoded by the video VAE, at every step. A switch skips it when FOLLOW THE PLATE is off (then the depth video isn't read at all).
- **SHARPEN LOOK**: SeedVR2 7B redraws the start (and end) look at 2× first, so the video starts from real detail.
- **MiniMaxH3ImageToVideo** turns prompt + start look (+ end look) into conditioning and an empty video latent; SECONDS becomes a length on H3's 17n + 5 frame grid.
- Video and sound are sampled together, decoded and joined at 24 fps.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "MiniMax H3 Community License: free commercial use under $20M yearly revenue; show \"MiniMax H3\" in commercial products built on it. SeedVR2: Apache 2.0.",
        "built_note": """## How this was built

Two ComfyUI templates joined: **MiniMax H3: Image to Video** (as in **4-video/image-to-video**) and **MiniMax H3 Fun ControlNet Union** (a pose example on the reference-to-video model). The ControlNet is applied to the image-to-video model instead, fed with **Depth Pro 2** depth from step 1 rather than pose, and put behind the FOLLOW THE PLATE switch so stills work too. int8 text model for the 3090.

**Try this**: the same look and depth through step 3 (LTX) and 3b (H3); CONTROL STRENGTH 0.4 vs 0.8; FOLLOW THE PLATE off with a screenshot and three different **Camera:** lines.""",
        "next_note": """## Next →

- **Compare**: this against step 3's LTX shot, and both against `plate_….mp4`.
- **Sharper / 1080p**: **7-finish/upscale-video** (SeedVR2).
- **Another look on the same move**: back to step 2.

Results: `output/londonww/video/`.""",
    }, hood_y=HY, right_x=RX + 1320)
    return g


def build():
    return [(FOLDER / "1-prep-plate/LondonWW 1 - Prep the plate (Depth Pro 2).json", prep_plate()),
            (FOLDER / "2-ww2-look/LondonWW 2 - WW2 look frames (Qwen Image 2.1).json", ww2_look()),
            (FOLDER / "3-plate-to-video/LondonWW 3 - Plate to video (LTX-2.5 Union Control).json", plate_to_video()),
            (FOLDER / "3b-plate-to-video-h3/LondonWW 3b - Plate to video (MiniMax H3).json", plate_to_video_h3()),
            (FOLDER / "3c-plate-to-video-matched-end/LondonWW 3c - Plate to video, matching end frame (LTX-2.5).json", plate_to_video_matched())]
