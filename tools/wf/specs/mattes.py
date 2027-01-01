"""6-mattes: track anything through a video (SAM 3.1, by word or by painting the first frame) and refine the edges (BiRefNet matting).
Also the parts specs/corridorkey.py and specs/bgreplace.py share."""
from blocks import body_step, combo, house_workflow, models_hood
from wf import G_RESULT, WORKFLOWS, hf

CLIP_FILE, FIRST_FRAME = "matte_hunter.mp4", "matte_hunter_first_frame.png"


def matte_birefnet(g, x, y, what="loads BiRefNet matting: finds the subject"):
    return g.node("LoadBackgroundRemovalModel", (x, y), (440, 60), [("bg_removal_name", "birefnet_matting.safetensors")], what=what,
                  models=[{"name": "birefnet_matting.safetensors", "directory": "background_removal",
                           "url": "https://huggingface.co/ZhengPeng7/BiRefNet-matting/resolve/main/model.safetensors"}])


def matte_loaders(g, x, y):
    sam = g.node("CheckpointLoaderSimple", (x, y), (440, 110), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")], what="loads SAM 3.1, the tracker",
                 models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    bir = matte_birefnet(g, x, y + 160, "loads BiRefNet matting, soft hair edges (HAIR DETAIL on)")
    return [sam, bir, g.set_("SAM_MODEL", sam, 0, (x + 470, y + 10)), g.set_("SAM_CLIP", sam, 1, (x + 470, y + 60)),
            g.set_("MATTING_MODEL", bir, 0, (x + 470, y + 170))]


def frames_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (360, 140), [], what="video → frames + fps")
    first = g.node("ImageFromBatch", (x, y + 180), (360, 100), [("batch_index", 0), ("length", 1)], what="the first frame")
    save = g.node("SaveImage", (x, y + 320), (360, 320), [("filename_prefix", "mattes/first_frame")], what="first_frame (paint on this)")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, first, "image")
    g.link(first, 0, save, "images")
    return [comps, first, save, g.set_("FRAMES", comps, 0, (x, y + 680)), g.set_("FPS", comps, 2, (x + 200, y + 680))]


def track_body(g, x, y, gets):
    txt = g.node("CLIPTextEncode", (x, y), (380, 100), [("text", "")], what="TRACK, for SAM")
    by_word = g.node("SAM3_VideoTrack", (x, y + 140), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                     what="tracks by word")
    by_paint = g.node("SAM3_VideoTrack", (x, y + 380), (380, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                      what="tracks from the painted mask")
    pick = g.node("ComfySwitchNode", (x + 420, y), (340, 100), [("switch", False)], what="USE PAINTED MASK? painted : word")
    to_mask = g.node("SAM3_TrackToMask", (x + 420, y + 140), (340, 90), [("object_indices", "")], what="every tracked object → mask")
    pv = g.node("SAM3_TrackPreview", (x + 420, y + 270), (340, 320), [("opacity", 0.5), ("fps", 24.0)], what="what it tracked")
    g.link(gets["SAM_CLIP"], 0, txt, "clip")
    g.link(gets["TRACK"], 0, txt, "text", "STRING")
    for tr in (by_word, by_paint):
        g.link(gets["FRAMES"], 0, tr, "images")
        g.link(gets["SAM_MODEL"], 0, tr, "model")
    g.link(txt, 0, by_word, "conditioning")
    g.link(gets["PAINTED"], 0, by_paint, "initial_mask")
    g.link(by_word, 0, pick, "on_false")
    g.link(by_paint, 0, pick, "on_true")
    g.link(gets["USE_PAINTED"], 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, to_mask, "track_data")
    g.link(pick, 0, pv, "track_data")
    g.link(gets["FRAMES"], 0, pv, "images")
    return [txt, by_word, by_paint, pick, to_mask, pv, g.set_("SAM_MASK", to_mask, 0, (x + 420, y + 630))]


def edges_body(g, x, y, gets):
    rb = g.node("RemoveBackground", (x, y), (380, 70), [], what="soft alpha on every frame")
    grow = g.node("GrowMaskWithBlur", (x, y + 110), (380, 300), [("expand", 16), ("incremental_expandrate", 0.0), ("tapered_corners", True),
                                                                 ("flip_input", False), ("blur_radius", 4.0), ("lerp_alpha", 1.0),
                                                                 ("decay_factor", 1.0), ("fill_holes", False)], what="SAM's mask, grown (room for hair)")
    a_img = g.node("MaskToImage", (x, y + 450), (380, 50), [], what="soft alpha → image")
    b_img = g.node("MaskToImage", (x, y + 540), (380, 50), [], what="grown mask → image")
    mult = g.node("ImageBlend", (x + 420, y), (340, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], what="soft alpha × grown SAM")
    back = g.node("ImageToMask", (x + 420, y + 170), (340, 80), [("channel", "red")], what="→ mask")
    hsw = g.node("ComfySwitchNode", (x + 420, y + 290), (340, 100), [("switch", True)], what="HAIR DETAIL? refined : SAM")
    g.link(gets["MATTING_MODEL"], 0, rb, "bg_removal_model")
    g.link(gets["FRAMES"], 0, rb, "image")
    g.link(gets["SAM_MASK"], 0, grow, "mask")
    g.link(rb, 0, a_img, "mask")
    g.link(grow, 0, b_img, "mask")
    g.link(a_img, 0, mult, "image1")
    g.link(b_img, 0, mult, "image2")
    g.link(mult, 0, back, "image")
    g.link(gets["SAM_MASK"], 0, hsw, "on_false")
    g.link(back, 0, hsw, "on_true")
    g.link(gets["HAIR"], 0, hsw, "switch", "BOOLEAN")
    return [rb, grow, a_img, b_img, mult, back, hsw, g.set_("MATTE", hsw, 0, (x + 420, y + 430))]


def outputs_body(g, x, y, gets):
    m_img = g.node("MaskToImage", (x, y), (360, 50), [], what="the matte as images")
    m_vid = g.node("CreateVideo", (x, y + 90), (360, 100), [("fps", 24.0)], what="matte video")
    cut = g.node("JoinImageWithAlpha", (x, y + 230), (360, 70), [], what="cut-out (RGBA)")
    inv = g.node("InvertMask", (x + 400, y + 230), (300, 60), [], what="flip it (Join Image with Alpha expects it flipped)")
    size = g.node("GetImageSize", (x, y + 340), (360, 100), [], what="the frames' size")
    red = g.node("EmptyImage", (x, y + 480), (360, 160), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xE00000)], what="a red plate")
    over = g.node("ImageCompositeMasked", (x, y + 680), (360, 160), [("x", 0), ("y", 0), ("resize_source", False)], what="subject over red")
    c_vid = g.node("CreateVideo", (x, y + 880), (360, 100), [("fps", 24.0)], what="check video")
    g.link(gets["MATTE"], 0, m_img, "mask")
    g.link(m_img, 0, m_vid, "images")
    g.link(gets["FPS"], 0, m_vid, "fps", "FLOAT")
    g.link(gets["FRAMES"], 0, cut, "image")
    g.link(gets["MATTE"], 0, inv, "mask")
    g.link(inv, 0, cut, "alpha")
    g.link(gets["FRAMES"], 0, size, "image")
    g.link(size, 0, red, "width", "INT")
    g.link(size, 1, red, "height", "INT")
    g.link(size, 2, red, "batch_size", "INT")
    g.link(red, 0, over, "destination")
    g.link(gets["FRAMES"], 0, over, "source")
    g.link(gets["MATTE"], 0, over, "mask")
    g.link(over, 0, c_vid, "images")
    g.link(gets["FPS"], 0, c_vid, "fps", "FLOAT")
    return [m_img, m_vid, cut, inv, size, red, over, c_vid, g.set_("MATTE_IMAGES", m_img, 0, (x + 400, y)), g.set_("MATTE_VIDEO", m_vid, 0, (x + 400, y + 50)),
            g.set_("CUTOUT", cut, 0, (x + 400, y + 100)), g.set_("CHECK_VIDEO", c_vid, 0, (x + 400, y + 150))]


def matte_result(g, x, y, num):
    gets = [g.get(n, (x, yy)) for n, yy in (("CHECK_VIDEO", 0), ("MATTE_VIDEO", 560), ("MATTE_IMAGES", 1120), ("CUTOUT", 1170))]
    s_check = g.node("SaveVideo", (x + 270, 0), (840, 520), [("filename_prefix", "mattes/check"), ("format", "auto"), ("format.codec", "auto")],
                     what="CHECK: subject over red (saved)")
    s_mv = g.node("SaveVideo", (x + 270, 560), (840, 520), [("filename_prefix", "mattes/matte"), ("format", "auto"), ("format.codec", "auto")],
                  what="the matte video (saved)")
    s_seq = g.node("SaveImageAdvanced", (x + 270, 1120), (400, 340), [("filename_prefix", "mattes/matte_seq/matte"), ("format", "png"),
                   ("format.bit_depth", "16-bit"), ("format.input_color_space", "sRGB")], what="matte PNG sequence (16-bit)")
    s_exr = g.node("SaveImageAdvanced", (x + 270, 1500), (400, 280), [("filename_prefix", "mattes/matte_exr/matte"), ("format", "exr"),
                   ("format.bit_depth", "16-bit float"), ("format.input_color_space", "linear")], what="matte EXR sequence (half float)")
    s_cut = g.node("SaveImage", (x + 710, 1120), (400, 340), [("filename_prefix", "mattes/cutout_seq/cutout")], what="cut-out RGBA sequence")
    g.link(gets[0], 0, s_check, "video")
    g.link(gets[1], 0, s_mv, "video")
    g.link(gets[2], 0, s_seq, "images")
    g.link(gets[2], 0, s_exr, "images")
    g.link(gets[3], 0, s_cut, "images")
    members = gets + [s_check, s_mv, s_seq, s_exr, s_cut]
    g.group(f"{num} Result (everything in output/mattes/)", members, G_RESULT)
    return members


def draw_and_track():
    rows = [("Your video", """**VIDEO**: the shot. A result from **4-video** or **9-shots**, a phone video, a plate. Short clips (2–8 s, up to 1080p) keep it fast: every frame is held in memory. The example is the Dragon Hunter walking through the snow, made in **4-video** with MiniMax H3: braids and white fur against snow, a hard case for a matte.""", 480,
             [("VIDEO", "LoadVideo", 420, [("file", CLIP_FILE), ("upload", "image")], "the shot", None)]),
            ("What to track", """**TRACK** (default): SAM 3.1 finds the best match for the word and follows it: *woman*, *the man in the coat*, *dog*, *red car*. It tracks **one** object; for several, raise **max_objects** in the two *Track* nodes in **②**.

**By painting**: for one specific thing, or when a word picks the wrong one.
1. Run once: the first frame is saved to `output/mattes/first_frame…`.
2. Load it into **PAINT HERE**, right-click → **Open in MaskEditor**, paint over the subject, **Save**.
3. **USE PAINTED MASK** on, and Run.""", 760,
             [("TRACK", "PrimitiveStringMultiline", 90, [("value", "woman")], "a word or a short phrase", None),
              ("USE_PAINTED_MASK", "PrimitiveBoolean", 70, [("value", False)], "off = TRACK, on = your painting", [("USE_PAINTED", 0)]),
              ("PAINT_HERE", "LoadImage", 400, [("image", FIRST_FRAME), ("upload", "image")], "the first frame + your mask", [("PAINTED", 1)])]),
            ("Edges", """**HAIR DETAIL** on: BiRefNet matting computes soft alpha on every frame, kept only where SAM tracked your subject. Hair, fur and motion blur get real soft edges.

Off: SAM's own mask, clean and solid: fine for hard objects (cars, products).

What the subject holds or wears (a bag, an umbrella) counts as part of them.""", 380,
             [("HAIR_DETAIL", "PrimitiveBoolean", 70, [("value", True)], "soft edges for hair and fur", [("HAIR", 0)])])]
    steps = [
        body_step("Frames", "The video becomes a batch of frames (and its fps). The first frame is saved, so you can paint on it.", ("VIDEO",), frames_body, w=630),
        body_step("Track (SAM 3.1)", """**SAM 3.1** follows your subject through every frame. *By word*: the word is encoded with SAM's own text model and the match is tracked with the same identity in every frame. *Painted*: your mask on frame 1 is what it follows. The switch runs only the chosen tracker.""",
                   ("FRAMES", "TRACK", "USE_PAINTED", "PAINTED", "SAM_MODEL", "SAM_CLIP"), track_body),
        body_step("Edges (BiRefNet matting)", """**BiRefNet matting** gives soft alpha (hair, fur) on every frame but doesn't know *which* thing you want; multiplied by SAM's grown mask, it keeps the soft edges only on your subject. Done as images (*Image Blend, multiply*), so a whole batch at once.""",
                   ("FRAMES", "SAM_MASK", "HAIR", "MATTING_MODEL"), edges_body),
        body_step("Make the outputs", """The matte as a video and as images; the **cut-out** (your frames with the matte as alpha); and the subject over **red** to check for holes and chatter.""",
                   ("MATTE", "FRAMES", "FPS"), outputs_body, w=630),
        matte_result,
    ]
    return house_workflow(
        rows, models_hood(matte_loaders), steps,
        """# Draw and track · a matte through a whole shot

Pick something in a video, by **name** or by **painting it on the first frame**, and **SAM 3.1** follows it through every frame. **HAIR DETAIL** refines the edges with BiRefNet matting for soft, hair-accurate mattes.

You get the **matte** (video, 16-bit PNG and half-float EXR sequences), the subject **cut out** on transparency (RGBA sequence) and a **check** video (subject over red).

## Read it left to right
1. **CONTROL PANEL**: VIDEO, what to TRACK (or paint), HAIR DETAIL.
2. **① Frames → ② Track → ③ Edges → ④ Make the outputs → ⑤ Result** (`output/mattes/`).""",
        next_note="""## Next →

- **Comp the subject on a new background**: the cut-out sequence in Nuke / Resolve, or **6-mattes/bgreplace**.
- **Add fire, smoke or sparks** around it: **6-mattes/elements**.
- **Replace or change the subject**: **8-face-body**.
- **Lens and film look** on the comp: **7-finish/lens-film-finish**.

In Nuke: Read the EXR sequence, Copy its red channel into alpha (or Shuffle), then Premult. The EXR is written *linear*: a matte is data (0 = out, 1 = in).""",
        built="""## How this was built

The tracking is ComfyUI's template **Video Segmentation: SAM3**, switched from per-frame detection (*SAM3 Detect*) to real tracking (**SAM3 Video Track**, the same object identity across frames) and given a painted-mask route.

The edge refinement is the idea from **bgreplace** (BiRefNet matting) made subject-aware: BiRefNet alone mattes *every* foreground thing; multiplied by SAM's mask it mattes only yours.

**Try this**: TRACK *fur* or *red banner*; *expand* 32 in the grow node for big hair; HAIR DETAIL off vs on in the check video.""",
        license_="SAM License (SAM 3.1, commercial use allowed), MIT (BiRefNet).")


# ============================================================================
# Shared with the green screen (specs/corridorkey.py) and specs/bgreplace.py
# ============================================================================

GREEN_CLIP, GREEN_BG = "greenscreen_hunter.mp4", "sheet_dragon_harbour.jpg"


def shader(g, pos, size, code, images, floats=(), ints=(), custom=None, what=""):
    """A GLSL Shader node with its inputs linked: images/floats/ints are lists of (node, slot)."""
    socks = ([{"name": f"images.image{i}", "type": "IMAGE", "shape": 7, "label": f"image{i}"} for i in range(len(images))]
             + [{"name": f"floats.u_float{i}", "type": "FLOAT", "shape": 7, "label": f"u_float{i}"} for i in range(len(floats))]
             + [{"name": f"ints.u_int{i}", "type": "INT", "shape": 7, "label": f"u_int{i}"} for i in range(len(ints))])
    mode = [("size_mode", "custom"), ("size_mode.width", custom[0]), ("size_mode.height", custom[1])] if custom else [("size_mode", "from_input")]
    n = g.node("GLSLShader", pos, size, [("fragment_shader", code)] + mode, what=what, sockets=socks)
    for kind, items in (("images.image", images), ("floats.u_float", floats), ("ints.u_int", ints)):
        for i, (src, slot) in enumerate(items):
            g.link(src, slot, n, f"{kind}{i}")
    return n


def green_frames(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (360, 140), [], what="video → frames + fps")
    size = g.node("GetImageSize", (x, y + 190), (360, 100), [], what="the frames' size and count")
    fit = g.node("ImageScale", (x, y + 340), (360, 190), [("upscale_method", "lanczos"), ("width", 1920), ("height", 1080), ("crop", "center")],
                 what="BACKGROUND fills the frame")
    rep = g.node("RepeatImageBatch", (x, y + 580), (360, 80), [("amount", 1)], what="one copy per frame")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(comps, 0, size, "image")
    g.link(gets["BACKGROUND"], 0, fit, "image")
    g.link(size, 0, fit, "width", "INT")
    g.link(size, 1, fit, "height", "INT")
    g.link(fit, 0, rep, "image")
    g.link(size, 2, rep, "amount", "INT")
    return [comps, size, fit, rep, g.set_("FRAMES", comps, 0, (x, y + 710)), g.set_("FPS", comps, 2, (x + 200, y + 710)),
            g.set_("NEW_BG", rep, 0, (x, y + 760))]


def green_result(g, x, y, num, out="green-screen"):
    gets = [g.get(n, (x, yy)) for n, yy in (("COMP_VIDEO", 0), ("CHECK_VIDEO", 560), ("MATTE_VIDEO", 0 + 610), ("MATTE_IMAGES", 1120), ("CUTOUT", 1170))]
    vid = lambda pos, name, what: g.node("SaveVideo", pos, (840, 520), [("filename_prefix", f"{out}/{name}"), ("format", "auto"), ("format.codec", "auto")], what=what)
    comp = vid((x + 270, 0), "comp", "over your BACKGROUND (saved)")
    check = vid((x + 270, 560), "check", "CHECK: subject over red (saved)")
    matte = vid((x + 1150, 0), "matte", "the matte video (saved)")
    seq = g.node("SaveImageAdvanced", (x + 270, 1120), (400, 340), [("filename_prefix", f"{out}/matte_seq/matte"), ("format", "png"),
                 ("format.bit_depth", "16-bit"), ("format.input_color_space", "sRGB")], what="matte PNG sequence (16-bit)")
    cut = g.node("SaveImage", (x + 710, 1120), (400, 340), [("filename_prefix", f"{out}/cutout_seq/cutout")], what="cut-out RGBA sequence, despilled")
    for src, dst, name in zip(gets, (comp, check, matte, seq, cut), ("video", "video", "video", "images", "images")):
        g.link(src, 0, dst, name)
    members = gets + [comp, check, matte, seq, cut]
    g.group(f"{num} Result (everything in output/{out}/)", members, G_RESULT)
    return members


def build():
    return [(WORKFLOWS / "6-mattes/draw-and-track/Draw and track (SAM 3.1 + BiRefNet).json", draw_and_track())]
