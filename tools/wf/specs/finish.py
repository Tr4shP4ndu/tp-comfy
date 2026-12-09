"""7-finish: upscale video (SeedVR2 3B) and SDR to HDR to ACEScg EXR."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
CLIP = "finish_clip.mp4"


def upscale_video():
    g = Graph()
    g.note((-660, -60), (600, 1100), """# Upscale video · SeedVR2

Make a video **bigger and sharper with real detail**: SeedVR2 is a diffusion *restoration* model; it redraws every frame at the new size and keeps them consistent in time. Good for AI-generated clips (which come out at 480–720p), old footage and compressed video.

## How to use it
1. **① Video**: the clip to upscale.
2. **② Settings**: UPSCALE BY, and the part of the clip to process.
3. **Run**. Saved to `output/finish/` with the original sound.

**Memory**: SeedVR2 holds the whole clip at once. For clips longer than a few seconds, or at 3–4×, switch **SPLIT LONG VIDEOS** on: it processes overlapping chunks and blends them.""", title="START HERE")
    n1 = g.note((0, 0), (400, 300), """**The clip.** A result from **4-video**, or any footage.

Tip: test on 2 seconds first (**DURATION** below), then run the whole clip.""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (560, 420), [("file", CLIP), ("upload", "image")], title="VIDEO", style=USER)
    s_v = g.set_("VIDEO", vid, 0, (CX, 450))
    g.group("① Video", [n1, vid, s_v], G_STEP)

    y = 600
    n2 = g.note((0, y), (400, 520), """**UPSCALE BY**: 2 = twice the width and height (848×480 → 1696×960). 1.5–4 all work; above 2 use SPLIT LONG VIDEOS.

**START / DURATION**: the part of the clip to process, in seconds. DURATION **0** = to the end.

**SPLIT LONG VIDEOS**: on = chunks sized automatically to fit the GPU, crossfaded together. Slower, but any length fits.""", title="Settings")
    factor = g.node("PrimitiveFloat", (CX, y), (560, 80), [("value", 2.0)], title="UPSCALE BY", style=USER)
    start = g.node("PrimitiveFloat", (CX, y + 120), (560, 80), [("value", 0.0)], title="START (seconds)", style=USER)
    dur = g.node("PrimitiveFloat", (CX, y + 240), (560, 80), [("value", 0.0)], title="DURATION (seconds, 0 for all)", style=USER)
    split = g.node("PrimitiveBoolean", (CX, y + 360), (560, 70), [("value", False)], title="SPLIT LONG VIDEOS", style=USER)
    sets = [g.set_("FACTOR", factor, 0, (CX, y + 470)), g.set_("START", start, 0, (CX + 280, y + 470)),
            g.set_("DURATION", dur, 0, (CX, y + 520)), g.set_("SPLIT", split, 0, (CX + 280, y + 520))]
    g.group("② Settings", [n2, factor, start, dur, split] + sets, G_STEP)

    HY = 1340
    gv, gst, gd, gfa, gsp = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("VIDEO", "START", "DURATION", "FACTOR", "SPLIT")))
    sl = g.node("Video Slice", (260, HY), (340, 130), [("start_time", 0.0), ("duration", 0.0), ("strict_duration", False)], title="Trim")
    comps = g.node("GetVideoComponents", (260, HY + 170), (340, 140), [])
    resize = g.node("ResizeImageMaskNode", (260, HY + 350), (340, 130), [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 2.0),
                                                                          ("scale_method", "lanczos")], title="Enlarge (plain)")
    pre = g.node("SeedVR2Preprocess", (260, HY + 520), (340, 50), [])
    model = g.node("UNETLoader", (640, HY), (360, 90), [("unet_name", "seedvr2_3b_int8_convrot.safetensors"), ("weight_dtype", "default")],
                   title="SeedVR2 3B (video)", models=hf("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_3b_int8_convrot.safetensors", "diffusion_models"))
    vae = g.node("VAELoader", (640, HY + 130), (360, 60), [("vae_name", "seedvr2_ema_vae_fp16.safetensors")],
                 models=hf("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae"))
    enc = g.node("VAEEncodeTiled", (640, HY + 230), (360, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)])
    chunk = g.node("SeedVR2TemporalChunk", (640, HY + 420), (360, 110), [("temporal_overlap", 4), ("chunking_mode", "auto")], title="Split into chunks")
    lat_sw = g.node("ComfySwitchNode", (640, HY + 570), (360, 100), [("switch", False)], title="SPLIT? chunks : whole")
    g.link(gv, 0, sl, "video")
    g.link(gst, 0, sl, "start_time", "FLOAT")
    g.link(gd, 0, sl, "duration", "FLOAT")
    g.link(sl, 0, comps, "video")
    g.link(comps, 0, resize, "input")
    g.link(gfa, 0, resize, "resize_type.multiplier", "FLOAT")
    g.link(resize, 0, pre, "resized_images")
    g.link(pre, 0, enc, "pixels")
    g.link(vae, 0, enc, "vae")
    g.link(enc, 0, chunk, "latent")
    g.link(enc, 0, lat_sw, "on_false")
    g.link(chunk, 0, lat_sw, "on_true")
    g.link(gsp, 0, lat_sw, "switch", "BOOLEAN")

    cond = g.node("SeedVR2Conditioning", (1040, HY), (340, 70), [])
    ks = g.node("KSampler", (1040, HY + 110), (340, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0),
                                                           ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], title="SeedVR2 · one step")
    merge = g.node("SeedVR2TemporalMerge", (1040, HY + 450), (340, 80), [], title="Blend the chunks")
    out_sw = g.node("ComfySwitchNode", (1040, HY + 570), (340, 100), [("switch", False)], title="SPLIT? merged : whole")
    g.link(model, 0, cond, "model")
    g.link(lat_sw, 0, cond, "vae_conditioning")
    g.link(model, 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative")
    g.link(lat_sw, 0, ks, "latent_image")
    g.link(ks, 0, merge, "latents")
    g.link(chunk, 1, merge, "temporal_overlap")
    g.link(ks, 0, out_sw, "on_false")
    g.link(merge, 0, out_sw, "on_true")
    g.link(gsp, 0, out_sw, "switch", "BOOLEAN")

    dec = g.node("VAEDecodeTiled", (1420, HY), (340, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)])
    post = g.node("SeedVR2PostProcessing", (1420, HY + 190), (340, 90), [("color_correction_method", "lab")], title="Match the original colours")
    video = g.node("CreateVideo", (1420, HY + 320), (340, 100), [("fps", 24.0)], title="Frames + original sound")
    g.link(out_sw, 0, dec, "samples")
    g.link(vae, 0, dec, "vae")
    g.link(dec, 0, post, "images")
    g.link(resize, 0, post, "original_resized_images")
    g.link(post, 0, video, "images")
    g.link(comps, 1, video, "audio")
    g.link(comps, 2, video, "fps", "FLOAT")
    s_out = g.set_("UPSCALED", video, 0, (1420, HY + 460))
    g.group("Model · SeedVR2 3B (one-step video restoration)",
            [gv, gst, gd, gfa, gsp, sl, comps, resize, pre, model, vae, enc, chunk, lat_sw, cond, ks, merge, out_sw, dec, post, video, s_out], G_HOOD)

    RX = 1100
    go = g.get("UPSCALED", (RX, 0))
    save = g.node("SaveVideo", (RX + 260, 0), (900, 640), [("filename_prefix", "finish/upscaled"), ("format", "auto"), ("format.codec", "auto")],
                  title="RESULT (saved to output/finish/)")
    g.link(go, 0, save, "video")
    g.group("③ Result", [go, save], G_RESULT)
    g.note((-660, HY - 60), (600, 520), """## Under the hood

- **Trim → frames**: Video Slice cuts the part you asked for; the frames are enlarged plainly (lanczos) to the target size.
- **SeedVR2**: encodes the enlarged frames, then *one* sampling step restores real detail at that size. With SPLIT on, the latent is cut into overlapping chunks that fit the GPU and blended back (Merge).
- **Colour match** (lab) keeps the original colours, then the frames are joined with the **original sound** at the original fps.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Apache 2.0 (SeedVR2).",
        "built_note": """## How this was built

ComfyUI's template **Video Upscale: SeedVR2 3B Int8**, unpacked: the same chain as the image *Best* upscaler in **1-create**, applied to a batch of frames, with the template's optional trim and chunking exposed as simple controls. Colour correction set to *lab* (the most faithful).

**Try this**: UPSCALE BY 1.5 on a 1080p clip; SPLIT on vs off on a 5 s clip (speed and memory); compare the original and result side by side in a player.""",
        "next_note": """## Next →

- **HDR / ACES for grading**: **7-finish/hdr-aces**.
- **A matte of the subject**: **6-mattes**.

Results: `output/finish/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


def hdr_aces():
    g = Graph()
    g.note((-660, -60), (600, 1200), """# HDR & ACES · from a normal image or video to grading-ready EXR

Generated images and videos are **SDR** (sRGB, 8-bit, white = 1.0). A colorist or compositor wants **scene-linear** light, with highlights above white, in a known colour space. This workflow:

1. **Expands** SDR to HDR: bright parts (lamps, sky, reflections) get pushed above white, up to **PEAK** nits.
2. **Converts** to **linear ACEScg**: the working space of ACES pipelines (Nuke, Resolve, Flame, Houdini, Blender).
3. **Saves** 32-bit float **EXR** (one per frame for video), plus an **HDR video** (HLG) to view on an HDR screen.

## How to use it
1. **① Source**: an image, or flip **IS VIDEO** and load a clip (up to ~10 s).
2. **② HDR**: PEAK brightness.
3. **Run**. EXRs in `output/hdr/`. In Nuke: Read node colourspace **ACES - ACEScg**.

The expansion is an informed guess of how bright things were; it can't recover clipped detail.""", title="START HERE")
    n1 = g.note((0, 0), (400, 420), """**IMAGE** (default) or, with **IS VIDEO** on, **VIDEO**.

Use results from any stage: **1-create**, **2-edit**, **4-video**, **7-finish/upscale-video**.""", title="Your source")
    img = g.node("LoadImage", (CX, 0), (480, 400), [("image", "finish_image.jpg"), ("upload", "image")], title="IMAGE", style=USER)
    vid = g.node("LoadVideo", (CX + 520, 0), (480, 400), [("file", CLIP), ("upload", "image")], title="VIDEO", style=USER)
    is_v = g.node("PrimitiveBoolean", (CX, 440), (480, 70), [("value", False)], title="IS VIDEO", style=USER)
    sets = [g.set_("IMAGE", img, 0, (CX, 550)), g.set_("VIDEO", vid, 0, (CX + 520, 440)), g.set_("IS_VIDEO", is_v, 0, (CX + 260, 550))]
    g.group("① Source", [n1, img, vid, is_v] + sets, G_STEP)

    y = 720
    n2 = g.note((0, y), (400, 340), """**PEAK**: how bright the brightest highlights get, in nits. **650** is a natural default; **1000** for punchy highlights; **0** keeps the calibrated curve.

Everything else (mid-tones, skin) stays where it was, so the image looks the same on an SDR screen and gains range on HDR.""", title="HDR")
    peak = g.node("PrimitiveFloat", (CX, y), (480, 80), [("value", 650.0)], title="PEAK (nits)", style=USER)
    s_peak = g.set_("PEAK", peak, 0, (CX, y + 120))
    g.group("② HDR", [n2, peak, s_peak], G_STEP)

    HY = 1300
    gi, gv, giv, gp = (g.get(n, (0, HY + i * 50)) for i, n in enumerate(("IMAGE", "VIDEO", "IS_VIDEO", "PEAK")))
    comps = g.node("GetVideoComponents", (260, HY), (340, 140), [], title="Video → frames")
    pick = g.node("ComfySwitchNode", (260, HY + 180), (340, 100), [("switch", False)], title="IS VIDEO? frames : image")
    hdr = g.node("ImageSDRToHDR", (260, HY + 320), (340, 110), [("algorithm", "lottes"), ("algorithm.target_luminance", 650.0)], title="SDR → HDR (Rec.2020 HLG)")
    aces = g.node("ImageColorSpace", (260, HY + 470), (340, 110), [("source", "HDR"), ("destination", "linear ACEScg")], title="HLG → linear ACEScg")
    exr = g.node("SaveImageAdvanced", (640, HY), (420, 330), [("filename_prefix", "hdr/acescg"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                                                             ("format.input_color_space", "linear ACEScg")], title="ACEScg EXR (32-bit float)")
    hvid = g.node("CreateVideo", (640, HY + 370), (420, 160), [("fps", 24.0), ("bit_depth", 10), ("color_space", "HDR"), ("codec", "auto")],
                  title="HDR video (10-bit HLG)", sockets=[{"name": "images", "type": "IMAGE"}, {"name": "audio", "type": "AUDIO", "shape": 7}])
    g.link(gv, 0, comps, "video")
    g.link(gi, 0, pick, "on_false")
    g.link(comps, 0, pick, "on_true")
    g.link(giv, 0, pick, "switch", "BOOLEAN")
    g.link(pick, 0, hdr, "image")
    g.link(gp, 0, hdr, "algorithm.target_luminance", "FLOAT")
    g.link(hdr, 0, aces, "image")
    g.link(aces, 0, exr, "images")
    g.link(hdr, 0, hvid, "images")
    g.link(comps, 1, hvid, "audio")
    g.link(comps, 2, hvid, "fps", "FLOAT")
    s_hv = g.set_("HDR_VIDEO", hvid, 0, (640, HY + 570))
    s_prev = g.set_("PREVIEW", pick, 0, (260, HY + 620))
    g.group("SDR → HDR → ACEScg", [gi, gv, giv, gp, comps, pick, hdr, aces, exr, hvid, s_hv, s_prev], G_HOOD)

    RX = 1520
    gpv, ghv = g.get("PREVIEW", (RX, 0)), g.get("HDR_VIDEO", (RX, 560))
    pv = g.node("PreviewImage", (RX + 260, 0), (700, 520), [], title="Source (SDR)")
    hv = g.node("SaveVideo", (RX + 260, 560), (700, 520), [("filename_prefix", "hdr/hdr_hlg"), ("format", "auto"), ("format.codec", "auto")],
                title="HDR video (only with IS VIDEO)", mode=0)
    g.link(gpv, 0, pv, "images")
    g.link(ghv, 0, hv, "video")
    g.group("③ Results (EXR files are in output/hdr/)", [gpv, ghv, pv, hv], G_RESULT)
    g.note((-660, HY - 60), (600, 460), """## Under the hood

- **Convert SDR to HDR** (core): expands brightness into Rec.2020 **HLG**, the broadcast HDR format, with highlights up to PEAK nits.
- **Convert Image Color Space** (core): HLG → **linear ACEScg** (AP1 primaries, D60 white).
- **Save Image (Advanced)**: 32-bit float EXR, tagged *linear ACEScg* so nothing is converted again on the way out.
- For video, the HLG frames are also encoded as a **10-bit HDR video** with the original sound.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "Core ComfyUI nodes (GPL-3.0); no model.",
        "built_note": """## How this was built

Three core nodes: **ImageSDRToHDR** → **ImageColorSpace** → **SaveImageAdvanced** (EXR), plus **CreateVideo** with *color_space HDR* for the HLG preview. No AI model: it's colour science.

**Why ACEScg**: it's the scene-linear working space ACES pipelines share, so the EXR drops into a Nuke or Resolve ACES project with no guessing. For a plain linear Rec.709 EXR instead, set *destination* and the save node's colour space to **linear**.

**Try this**: PEAK 1000 vs 400 on a night scene with lamps; open the EXR in Nuke and raise exposure: the highlights hold detail above 1.0.""",
        "next_note": """## Next →

- Comp/grade in Nuke, Resolve, Flame or Blender (Read: **ACES - ACEScg**).
- **Upscale first** for delivery sizes: **7-finish/upscale-video**.

Results: `output/hdr/`.""",
    }, hood_y=HY, right_x=RX + 1000)
    return g


def build():
    return [(WORKFLOWS / "7-finish/upscale-video/Upscale video (SeedVR2).json", upscale_video()),
            (WORKFLOWS / "7-finish/hdr-aces/HDR and ACES EXR.json", hdr_aces())]
