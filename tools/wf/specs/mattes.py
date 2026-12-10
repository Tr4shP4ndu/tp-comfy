"""6-mattes: track anything through a video (SAM 3.1, by word or by painting the first frame) and refine the edges (BiRefNet matting)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
CLIP_FILE, FIRST_FRAME = "matte_clip.mp4", "matte_clip_first_frame.png"


def draw_and_track():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# Draw and track · a matte through a whole shot

Pick something in a video, by **name** or by **painting it on the first frame**, and SAM 3.1 follows it through every frame. **HAIR DETAIL** then refines the edges with BiRefNet matting for soft, hair-accurate mattes.

You get: the **matte** (video + PNG sequence), the subject **cut out** on transparency (RGBA PNG sequence), and a **check** video (subject over red, to spot holes and chatter).

## How to use it
1. **① Video**: upload a clip (keep it short: 2–8 s; every frame is held in memory).
2. **② What to track**: type a word (*person*, *car*, *dog*) …
   … or paint it: Run once, then load `mattes/first_frame` into **PAINT HERE**, right-click → **Open in MaskEditor**, paint over the subject, Save, and flip **USE PAINTED MASK** on.
3. **③ Edges**: HAIR DETAIL on for people and animals.
4. **Run**. Everything lands in `output/mattes/`.""", title="START HERE")

    n1 = g.note((0, 0), (400, 360), """**The shot.** Any clip: a result from **4-video**, a phone video, a plate.

Short clips (2–8 s, up to 1080p) keep it fast. For long shots, cut them into pieces first.""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", CLIP_FILE), ("upload", "image")], title="VIDEO", style=USER)
    s_vid = g.set_("VIDEO", vid, 0, (CX, 450))
    g.group("① Video", [n1, vid, s_vid], G_STEP)

    y = 600
    n2 = g.note((0, y), (400, 520), """**By name** (default): SAM 3.1 finds the best match for **TRACK** and follows it: *woman*, *the man in the coat*, *dog*, *red car*. It tracks **one** object; for several (a whole crowd), raise **max_objects** in the two *Track* nodes below.

**By painting**: for one specific thing, or when a word picks the wrong one.
1. Run once (the first frame is saved to `output/mattes/first_frame…`).
2. In **PAINT HERE**: double-click the canvas → *Load Image (from Outputs)* or upload that frame; right-click → **Open in MaskEditor**, paint over the subject, **Save**.
3. Flip **USE PAINTED MASK** on and Run.""", title="What to track")
    track = g.node("PrimitiveStringMultiline", (CX, y), (560, 90), [("value", "woman")], title="TRACK (a word)", style=USER)
    painted = g.node("PrimitiveBoolean", (CX, y + 130), (560, 70), [("value", False)], title="USE PAINTED MASK", style=USER)
    paint = g.node("LoadImage", (CX, y + 240), (560, 400), [("image", FIRST_FRAME), ("upload", "image")], title="PAINT HERE (first frame + your mask)", style=USER)
    sets = [g.set_("TRACK", track, 0, (CX, y + 670)), g.set_("USE_PAINTED", painted, 0, (CX + 280, y + 670)), g.set_("PAINTED", paint, 1, (CX, y + 720))]
    g.group("② What to track", [n2, track, painted, paint] + sets, G_STEP)

    y = 1500
    n3 = g.note((0, y), (400, 300), """**HAIR DETAIL** on: BiRefNet matting computes soft alpha on every frame, kept only where SAM tracked your subject. Hair, fur and motion blur get real soft edges.

Off: SAM's own mask: clean and solid, fine for hard objects (cars, products).

Things the subject holds or wears (an umbrella, a bag) count as part of them.""", title="Edges")
    hair = g.node("PrimitiveBoolean", (CX, y), (560, 70), [("value", True)], title="HAIR DETAIL", style=USER)
    s_hair = g.set_("HAIR", hair, 0, (CX, y + 100))
    g.group("③ Edges", [n3, hair, s_hair], G_STEP)

    HY = 1980
    gv = g.get("VIDEO", (0, HY))
    comps = g.node("GetVideoComponents", (0, HY + 50), (340, 140), [], title="Video → frames + fps")
    s_frames = g.set_("FRAMES", comps, 0, (0, HY + 230))
    s_fps = g.set_("FPS", comps, 2, (240, HY + 230))
    first = g.node("ImageFromBatch", (0, HY + 300), (340, 100), [("batch_index", 0), ("length", 1)], title="First frame")
    save_first = g.node("SaveImage", (0, HY + 440), (340, 300), [("filename_prefix", "mattes/first_frame")], title="first_frame (paint on this)")
    g.link(gv, 0, comps, "video")
    g.link(comps, 0, first, "image")
    g.link(first, 0, save_first, "images")
    g.group("Frames", [gv, comps, s_frames, s_fps, first, save_first], G_HOOD)

    x = 540
    gf, gt, gu, gp = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "TRACK", "USE_PAINTED", "PAINTED")))
    ckpt = g.node("CheckpointLoaderSimple", (x + 260, HY), (360, 100), [("ckpt_name", "sam3.1_multiplex_fp16.safetensors")],
                  models=hf("Comfy-Org/sam3.1", "checkpoints/sam3.1_multiplex_fp16.safetensors", "checkpoints"))
    txt = g.node("CLIPTextEncode", (x + 260, HY + 140), (360, 100), [("text", "")], title="Encode the word")
    by_word = g.node("SAM3_VideoTrack", (x + 260, HY + 280), (360, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                     title="Track by word")
    by_paint = g.node("SAM3_VideoTrack", (x + 260, HY + 520), (360, 200), [("detection_threshold", 0.5), ("max_objects", 1), ("detect_interval", 1)],
                      title="Track from the painted mask")
    pick = g.node("ComfySwitchNode", (x + 660, HY), (320, 100), [("switch", False)], title="USE PAINTED MASK? painted : word")
    to_mask = g.node("SAM3_TrackToMask", (x + 660, HY + 140), (320, 90), [("object_indices", "")], title="All tracked objects → mask")
    pv = g.node("SAM3_TrackPreview", (x + 660, HY + 270), (320, 300), [("opacity", 0.5), ("fps", 24.0)], title="Tracking preview")
    g.link(ckpt, 1, txt, "clip")
    g.link(gt, 0, txt, "text", "STRING")
    for tr in (by_word, by_paint):
        g.link(gf, 0, tr, "images")
        g.link(ckpt, 0, tr, "model")
    g.link(txt, 0, by_word, "conditioning")
    g.link(gp, 0, by_paint, "initial_mask")
    g.link(by_word, 0, pick, "on_false")
    g.link(by_paint, 0, pick, "on_true")
    g.link(gu, 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, to_mask, "track_data")
    g.link(pick, 0, pv, "track_data")
    g.link(gf, 0, pv, "images")
    s_sam = g.set_("SAM_MASK", to_mask, 0, (x + 660, HY + 610))
    g.group("Track · SAM 3.1", [gf, gt, gu, gp, ckpt, txt, by_word, by_paint, pick, to_mask, pv, s_sam], G_HOOD)

    x = 1600
    gf2, gs, gh = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("FRAMES", "SAM_MASK", "HAIR")))
    bir = g.node("LoadBackgroundRemovalModel", (x + 260, HY), (360, 60), [("bg_removal_name", "birefnet_matting.safetensors")], title="BiRefNet matting",
                 models=[{"name": "birefnet_matting.safetensors", "directory": "background_removal",
                          "url": "https://huggingface.co/ZhengPeng7/BiRefNet-matting/resolve/main/model.safetensors"}])
    rb = g.node("RemoveBackground", (x + 260, HY + 100), (360, 70), [], title="Soft alpha, every frame")
    grow = g.node("GrowMaskWithBlur", (x + 260, HY + 210), (360, 300), [("expand", 16), ("incremental_expandrate", 0.0), ("tapered_corners", True),
                                                                         ("flip_input", False), ("blur_radius", 4.0), ("lerp_alpha", 1.0),
                                                                         ("decay_factor", 1.0), ("fill_holes", False)],
                  title="SAM mask, grown + softened (room for hair)")
    a_img = g.node("MaskToImage", (x + 260, HY + 560), (360, 50), [])
    b_img = g.node("MaskToImage", (x + 260, HY + 650), (360, 50), [])
    mult = g.node("ImageBlend", (x + 660, HY), (320, 130), [("blend_factor", 1.0), ("blend_mode", "multiply")], title="soft alpha × grown SAM")
    back = g.node("ImageToMask", (x + 660, HY + 170), (320, 80), [("channel", "red")])
    hsw = g.node("ComfySwitchNode", (x + 660, HY + 290), (320, 100), [("switch", True)], title="HAIR DETAIL? refined : SAM")
    g.link(bir, 0, rb, "bg_removal_model")
    g.link(gf2, 0, rb, "image")
    g.link(gs, 0, grow, "mask")
    g.link(rb, 0, a_img, "mask")
    g.link(grow, 0, b_img, "mask")
    g.link(a_img, 0, mult, "image1")
    g.link(b_img, 0, mult, "image2")
    g.link(mult, 0, back, "image")
    g.link(gs, 0, hsw, "on_false")
    g.link(back, 0, hsw, "on_true")
    g.link(gh, 0, hsw, "switch", "BOOLEAN")
    s_matte = g.set_("MATTE", hsw, 0, (x + 660, HY + 430))
    g.group("Edges · BiRefNet matting inside the SAM mask", [gf2, gs, gh, bir, rb, grow, a_img, b_img, mult, back, hsw, s_matte], G_HOOD)

    x = 2660
    gm, gf3, gfps = (g.get(n, (x, HY + i * 50)) for i, n in enumerate(("MATTE", "FRAMES", "FPS")))
    m_img = g.node("MaskToImage", (x + 260, HY), (340, 50), [], title="Matte as image")
    m_vid = g.node("CreateVideo", (x + 260, HY + 90), (340, 100), [("fps", 24.0)], title="Matte video")
    cut = g.node("JoinImageWithAlpha", (x + 260, HY + 230), (340, 70), [], title="Cut-out (RGBA)")
    size = g.node("GetImageSize", (x + 260, HY + 340), (340, 100), [])
    red = g.node("EmptyImage", (x + 260, HY + 480), (340, 160), [("width", 512), ("height", 512), ("batch_size", 1), ("color", 0xE00000)], title="Red plate")
    over = g.node("ImageCompositeMasked", (x + 260, HY + 680), (340, 160), [("x", 0), ("y", 0), ("resize_source", False)], title="Subject over red")
    c_vid = g.node("CreateVideo", (x + 260, HY + 880), (340, 100), [("fps", 24.0)], title="Check video")
    g.link(gm, 0, m_img, "mask")
    g.link(m_img, 0, m_vid, "images")
    g.link(gfps, 0, m_vid, "fps", "FLOAT")
    g.link(gf3, 0, cut, "image")
    g.link(gm, 0, cut, "alpha")
    g.link(gf3, 0, size, "image")
    g.link(size, 0, red, "width", "INT")
    g.link(size, 1, red, "height", "INT")
    g.link(size, 2, red, "batch_size", "INT")
    g.link(red, 0, over, "destination")
    g.link(gf3, 0, over, "source")
    g.link(gm, 0, over, "mask")
    g.link(over, 0, c_vid, "images")
    g.link(gfps, 0, c_vid, "fps", "FLOAT")
    outs = [g.set_("MATTE_IMAGES", m_img, 0, (x + 640, HY)), g.set_("MATTE_VIDEO", m_vid, 0, (x + 640, HY + 50)),
            g.set_("CUTOUT", cut, 0, (x + 640, HY + 100)), g.set_("CHECK_VIDEO", c_vid, 0, (x + 640, HY + 150))]
    g.group("Outputs", [gm, gf3, gfps, m_img, m_vid, cut, size, red, over, c_vid] + outs, G_HOOD)

    RX = 1460
    r1, r2, r3, r4 = (g.get(n, (RX, yy)) for n, yy in (("CHECK_VIDEO", 0), ("MATTE_VIDEO", 560), ("MATTE_IMAGES", 1120), ("CUTOUT", 1120 + 50)))
    s_check = g.node("SaveVideo", (RX + 260, 0), (800, 520), [("filename_prefix", "mattes/check"), ("format", "auto"), ("format.codec", "auto")],
                     title="CHECK: subject over red (saved)")
    s_mv = g.node("SaveVideo", (RX + 260, 560), (800, 520), [("filename_prefix", "mattes/matte"), ("format", "auto"), ("format.codec", "auto")],
                  title="MATTE video (saved)")
    s_seq = g.node("SaveImageAdvanced", (RX + 260, 1120), (390, 340), [("filename_prefix", "mattes/matte_seq/matte"), ("format", "png"), ("format.bit_depth", "16-bit"),
                   ("format.input_color_space", "sRGB")], title="MATTE PNG sequence (16-bit)")
    s_exr = g.node("SaveImageAdvanced", (RX + 260, 1500), (390, 280), [("filename_prefix", "mattes/matte_exr/matte"), ("format", "exr"),
                   ("format.bit_depth", "16-bit float"), ("format.input_color_space", "linear")], title="MATTE EXR sequence (half float)")
    s_cut = g.node("SaveImage", (RX + 670, 1120), (390, 340), [("filename_prefix", "mattes/cutout_seq/cutout")], title="CUT-OUT RGBA sequence")
    g.link(r1, 0, s_check, "video")
    g.link(r2, 0, s_mv, "video")
    g.link(r3, 0, s_seq, "images")
    g.link(r3, 0, s_exr, "images")
    g.link(r4, 0, s_cut, "images")
    g.group("④ Results", [r1, r2, r3, r4, s_check, s_mv, s_seq, s_exr, s_cut], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Frames**: the video is split into a batch of frames (and its fps); frame 1 is saved so you can paint on it.
- **Track**: SAM 3.1 runs over every frame. *By word*: the word is encoded with SAM's own text model and new matches are detected as they appear. *Painted*: your mask on frame 1 is the object to follow. A switch keeps only the chosen tracker running.
- **Edges**: BiRefNet matting gives soft alpha (hair, fur) for every frame but has no idea *which* object you want; multiplying it by SAM's grown mask keeps the soft edges only on your subject.
- **Outputs**: matte video, a 16-bit PNG and a half-float EXR matte sequence, an RGBA cut-out sequence, and the subject over red for checking. The EXR is written as *linear*: a matte is data (0 = out, 1 = in), so no colour curve is applied.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "SAM License (SAM 3.1, commercial use allowed), MIT (BiRefNet).",
        "built_note": """## How this was built

The tracking part is ComfyUI's template **Video Segmentation: SAM3**, switched from per-frame detection (*SAM3 Detect*) to real tracking (**SAM3 Video Track**, which keeps the same object identity across frames) and given a painted-mask route.

The edge refinement is the idea from **bgreplace** (BiRefNet matting) made subject-aware: BiRefNet alone mattes *every* foreground thing; multiplied by SAM's mask it mattes only yours. The multiply is done as images (*Image Blend, multiply*) because that works on a whole batch of frames at once.

**Try this**: TRACK *umbrella*; *expand* 32 in the grow node for big hair; HAIR DETAIL off vs on in the check video.""",
        "next_note": """## Next →

- **Comp the subject on a new background**: the cut-out sequence in Nuke / Resolve, or **6-mattes/bgreplace**.
- **Replace or change the subject**: **8-face-body**.
- **Upscale the shot**: **7-finish**.

Results: `output/mattes/` (`matte_seq/`, `matte_exr/` and `cutout_seq/` are numbered frames). In Nuke: Read the EXR sequence and Copy its red channel into alpha (or Shuffle), then Premult.""",
    }, hood_y=HY, right_x=RX + 1140)
    return g


def build():
    return [(WORKFLOWS / "6-mattes/draw-and-track/Draw and track (SAM 3.1 + BiRefNet).json", draw_and_track())]
