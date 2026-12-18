"""7-finish: the lens and film finish on your own image or clip (house layout), upscale video (SeedVR2 3B), SDR to HDR
to ACEScg EXR, and AI HDR video (LTX-2.5 SDR-to-HDR IC-LoRA)."""
from blocks import (FINISH_LICENSES_NOTE, G_FLOW, GAP, control_panel, defocus_step, depth_loader, film_step, finish_library, finish_rows,
                    flow_note, result_step)
from wf import G_HOOD, G_RESULT, G_STEP, SAVE_AS, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
CLIP = "finish_clip.mp4"
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
LTX_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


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


def hdr_video_ltx():
    g = Graph()
    g.note((-660, -60), (600, 1250), """# HDR video · LTX-2.5 SDR → HDR

**hdr-aces** stretches the brightness you already have; it can't bring back a lamp or a sky that clipped to white. This one **regenerates** the clip in HDR with an AI model trained for it (Lightricks' *SDR-to-HDR IC-LoRA*): blown highlights get real detail and colour above white, while everything else follows the source frame by frame.

What you get:
- **linear ACEScg EXR** frames (32-bit float), same as hdr-aces, ready for Nuke / Resolve;
- a **10-bit HDR video** (HLG) with the original sound;
- a **before | after** video (tone-mapped back to SDR so you can compare on any screen).

## How to use it
1. **① Video**: the clip, and how many seconds of it.
2. **Run**. ~2 min for 5 s at 768 × 512 (RTX 3090). Files in `output/hdr_ltx/`. LTX needs 8n + 1 frames, so a few frames may be dropped from the end (5 s at 24 fps → 113).

It re-renders the clip, so tiny details can shift; for a pure colour transform use **hdr-aces**.""", title="START HERE")
    n1 = g.note((0, 0), (400, 420), """**The clip** (SDR, a normal MP4). Generated clips from **4-video** or **7-finish/upscale-video**, or your own footage.

**DURATION**: seconds to process from the start (**0** = all). Memory grows with length: 5 s is safe at 768 × 512; keep long or large clips short, or split them.""", title="Your video")
    vid = g.node("LoadVideo", (CX, 0), (520, 420), [("file", CLIP), ("upload", "image")], title="VIDEO", style=USER)
    dur = g.node("PrimitiveFloat", (CX, 460), (520, 80), [("value", 5.0)], title="DURATION (seconds, 0 for all)", style=USER)
    sets = [g.set_("VIDEO", vid, 0, (CX, 580)), g.set_("DURATION", dur, 0, (CX + 260, 580))]
    g.group("① Video", [n1, vid, dur] + sets, G_STEP)

    HY = 1300
    R = "Lightricks/LTX-2.5"
    gv, gd = g.get("VIDEO", (0, HY)), g.get("DURATION", (0, HY + 50))
    sl = g.node("Video Slice", (260, HY), (340, 130), [("start_time", 0.0), ("duration", 5.0), ("strict_duration", False)], title="Trim")
    comps = g.node("GetVideoComponents", (260, HY + 170), (340, 140), [], title="Video → frames, sound, fps")
    to_cct = g.node("ImageColorSpace", (260, HY + 350), (340, 110), [("source", "sRGB"), ("destination", "HDR ACEScct")], title="sRGB → ACEScct (the LoRA's space)")
    fit = g.node("ResizeImageMaskNode", (260, HY + 500), (340, 130), [("resize_type", "scale to multiple"), ("resize_type.multiple", 32), ("scale_method", "lanczos")],
                 title="Size → multiple of 32")
    size = g.node("GetImageSize", (260, HY + 670), (340, 100), [])
    flen = g.node("ComfyMathExpression", (260, HY + 810), (340, 110), [("expression", "1 + floor((a - 1) / 8) * 8")], title="Frames → 8n + 1", sockets=M1)
    take = g.node("ImageFromBatch", (260, HY + 960), (340, 100), [("batch_index", 0), ("length", 121)], title="Keep 8n + 1 frames")
    cfps = g.node("ComfyMathExpression", (260, HY + 1100), (340, 110), [("expression", "a if a <= 30 else 30")], title="Conditioning fps (max 30)", sockets=M1)
    g.link(gv, 0, sl, "video")
    g.link(gd, 0, sl, "duration", "FLOAT")
    g.link(sl, 0, comps, "video")
    g.link(comps, 0, to_cct, "image")
    g.link(to_cct, 0, fit, "input")
    g.link(fit, 0, size, "image")
    g.link(size, 2, flen, "values.a", "INT")
    g.link(fit, 0, take, "image")
    g.link(flen, 1, take, "length", "INT")
    g.link(comps, 2, cfps, "values.a", "FLOAT")
    hsets = [g.set_("GUIDE", take, 0, (260, HY + 1250)), g.set_("W", size, 0, (260, HY + 1300)), g.set_("H", size, 1, (520, HY + 1300)),
             g.set_("LENGTH", flen, 1, (260, HY + 1350)), g.set_("FPS", comps, 2, (520, HY + 1350)), g.set_("COND_FPS", cfps, 0, (260, HY + 1400)),
             g.set_("AUDIO", comps, 1, (520, HY + 1400)), g.set_("SOURCE", comps, 0, (260, HY + 1450))]
    g.group("Frames · trim, ACEScct, 8n + 1", [gv, gd, sl, comps, to_cct, fit, size, flen, take, cfps] + hsets, G_HOOD)

    x = 820
    unet = g.node("UNETLoader", (x, HY), (420, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(R, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, HY + 130), (420, 100), [("lora_name", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors"), ("strength_model", 1.0)],
                  title="SDR → HDR IC-LoRA", models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors", "loras"))
    vvae = g.node("VAELoader", (x, HY + 270), (420, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], title="Video VAE",
                  models=hf(R, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    f32 = g.node("LTXVVAEForceFloat32", (x, HY + 370), (420, 50), [], title="VAE in float32 (HDR range)")
    avae = g.node("VAELoader", (x, HY + 460), (420, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], title="Audio VAE",
                  models=hf(R, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    emb = g.node("LTXVLoadConditioning", (x, HY + 560), (420, 80), [("file_name", "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors"), ("device", "cpu")],
                 title="Scene embedding (fixed 'prompt')",
                 models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR", "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors", "embeddings"))
    g.link(unet, 0, lora, "model")
    g.link(vvae, 0, f32, "vae")

    x2 = 1280
    gg, gw, gh, gl, gcf, gfp = (g.get(n, (x2, HY + i * 50)) for i, n in enumerate(("GUIDE", "W", "H", "LENGTH", "COND_FPS", "FPS")))
    cond = g.node("LTXVConditioning", (x2 + 260, HY), (360, 100), [("frame_rate", 24.0)])
    empty = g.node("EmptyLTXVLatentVideo", (x2 + 260, HY + 140), (360, 150), [("width", 768), ("height", 512), ("length", 121), ("batch_size", 1)])
    guide = g.node("LTXAddVideoICLoRAGuide", (x2 + 260, HY + 330), (360, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", False), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)], title="The source as the IC-LoRA guide")
    aud = g.node("LTXVEmptyLatentAudio", (x2 + 260, HY + 710), (360, 130), [("frames_number", 121), ("frame_rate", 24.0), ("batch_size", 1)], title="Empty audio")
    cat = g.node("LTXVConcatAVLatent", (x2 + 260, HY + 880), (360, 70), [])
    g.link(emb, 0, cond, "positive")
    g.link(emb, 0, cond, "negative")
    g.link(gcf, 0, cond, "frame_rate", "FLOAT")
    g.link(gw, 0, empty, "width", "INT")
    g.link(gh, 0, empty, "height", "INT")
    g.link(gl, 0, empty, "length", "INT")
    g.link(cond, 0, guide, "positive")
    g.link(cond, 1, guide, "negative")
    g.link(f32, 0, guide, "vae")
    g.link(empty, 0, guide, "latent")
    g.link(gg, 0, guide, "image")
    g.link(lora, 1, guide, "latent_downscale_factor", "FLOAT")
    g.link(avae, 0, aud, "audio_vae")
    g.link(gl, 0, aud, "frames_number", "INT")
    g.link(gfp, 0, aud, "frame_rate")
    g.link(guide, 2, cat, "video_latent")
    g.link(aud, 0, cat, "audio_latent")

    x3 = 1960
    cfg = g.node("CFGGuider", (x3, HY), (340, 130), [("cfg", 1.0)])
    noise = g.node("RandomNoise", (x3, HY + 170), (340, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    samp = g.node("KSamplerSelect", (x3, HY + 300), (340, 60), [("sampler_name", "euler")])
    sig = g.node("ManualSigmas", (x3, HY + 400), (340, 100), [("sigmas", LTX_SIGMAS)], title="8 distilled steps")
    sca = g.node("SamplerCustomAdvanced", (x3, HY + 540), (340, 140), [])
    sep = g.node("LTXVSeparateAVLatent", (x3, HY + 720), (340, 70), [])
    crop = g.node("LTXVCropGuides", (x3, HY + 830), (340, 100), [], title="Remove the guide frames")
    dec = g.node("VAEDecodeTiled", (x3, HY + 970), (340, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 128), ("temporal_overlap", 32)],
                 title="Decode (float32, ACEScct)")
    g.link(lora, 0, cfg, "model")
    g.link(guide, 0, cfg, "positive")
    g.link(guide, 1, cfg, "negative")
    g.link(noise, 0, sca, "noise")
    g.link(cfg, 0, sca, "guider")
    g.link(samp, 0, sca, "sampler")
    g.link(sig, 0, sca, "sigmas")
    g.link(cat, 0, sca, "latent_image")
    g.link(sca, 0, sep, "av_latent")
    g.link(guide, 0, crop, "positive")
    g.link(guide, 1, crop, "negative")
    g.link(sep, 0, crop, "latent")
    g.link(crop, 2, dec, "samples")
    g.link(f32, 0, dec, "vae")
    dsets = [g.set_("HDR_CCT", dec, 0, (x3, HY + 1160))]
    g.group("Model · LTX-2.5 + SDR→HDR IC-LoRA (8 steps)", [unet, lora, vvae, f32, avae, emb, gg, gw, gh, gl, gcf, gfp, cond, empty, guide, aud, cat,
                                                              cfg, noise, samp, sig, sca, sep, crop, dec] + dsets, G_HOOD)

    x4 = 2360
    gc, ga, gf2, gs = (g.get(n, (x4, HY + i * 50)) for i, n in enumerate(("HDR_CCT", "AUDIO", "FPS", "SOURCE")))
    aces = g.node("ImageColorSpace", (x4 + 260, HY), (360, 110), [("source", "HDR ACEScct"), ("destination", "linear ACEScg")], title="ACEScct → linear ACEScg")
    exr = g.node("SaveImageAdvanced", (x4 + 260, HY + 150), (360, 300), [("filename_prefix", "hdr_ltx/acescg"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                 ("format.input_color_space", "linear ACEScg")], title="ACEScg EXR (32-bit float)")
    hlg = g.node("ImageColorSpace", (x4 + 260, HY + 490), (360, 110), [("source", "HDR ACEScct"), ("destination", "HDR")], title="ACEScct → HLG")
    hv = g.node("CreateVideo", (x4 + 260, HY + 640), (360, 160), [("fps", 24.0), ("bit_depth", 10), ("color_space", "HDR"), ("codec", "auto")],
                title="HDR video (10-bit HLG)", sockets=[{"name": "images", "type": "IMAGE"}, {"name": "audio", "type": "AUDIO", "shape": 7}])
    sdr = g.node("ImageColorSpace", (x4 + 660, HY), (360, 110), [("source", "HDR ACEScct"), ("destination", "sRGB")], title="→ SDR, for the comparison")
    fit2 = g.node("ResizeImageMaskNode", (x4 + 660, HY + 150), (360, 130), [("resize_type", "match size"), ("resize_type.crop", "disabled"), ("scale_method", "lanczos")],
                  title="Source at the same size", sockets=[{"name": "input", "type": "*"}, {"name": "resize_type.match", "type": "IMAGE,MASK"}])
    st = g.node("ImageStitch", (x4 + 660, HY + 320), (360, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                title="Before | after")
    cv = g.node("CreateVideo", (x4 + 660, HY + 530), (360, 100), [("fps", 24.0)], title="Comparison video")
    g.link(gc, 0, aces, "image")
    g.link(aces, 0, exr, "images")
    g.link(gc, 0, hlg, "image")
    g.link(hlg, 0, hv, "images")
    g.link(ga, 0, hv, "audio")
    g.link(gf2, 0, hv, "fps", "FLOAT")
    g.link(gc, 0, sdr, "image")
    g.link(gs, 0, fit2, "input")
    g.link(sdr, 0, fit2, "resize_type.match")
    g.link(fit2, 0, st, "image1")
    g.link(sdr, 0, st, "image2")
    g.link(st, 0, cv, "images")
    g.link(ga, 0, cv, "audio")
    g.link(gf2, 0, cv, "fps", "FLOAT")
    osets = [g.set_("HDR_VIDEO", hv, 0, (x4 + 260, HY + 840)), g.set_("COMPARE", cv, 0, (x4 + 660, HY + 670))]
    g.group("Save · EXR, HLG, comparison", [gc, ga, gf2, gs, aces, exr, hlg, hv, sdr, fit2, st, cv] + osets, G_HOOD)

    RX = 1100
    r1, r2 = g.get("COMPARE", (RX, 0)), g.get("HDR_VIDEO", (RX, 460))
    s1 = g.node("SaveVideo", (RX + 260, 0), (900, 420), [("filename_prefix", "hdr_ltx/compare"), ("format", "auto"), ("format.codec", "auto")],
                title="BEFORE | AFTER (tone-mapped to SDR; saved)")
    s2 = g.node("SaveVideo", (RX + 260, 460), (900, 360), [("filename_prefix", "hdr_ltx/hdr_hlg"), ("format", "auto"), ("format.codec", "auto")],
                title="HDR video, 10-bit HLG (saved; view on an HDR screen)")
    g.link(r1, 0, s1, "video")
    g.link(r2, 0, s2, "video")
    g.group("② Results (EXR frames are in output/hdr_ltx/)", [r1, r2, s1, s2], G_RESULT)

    g.note((-660, HY - 60), (600, 600), """## Under the hood

- **Frames**: the clip is trimmed, converted from sRGB to **ACEScct** (the log space the LoRA was trained in), sized to a multiple of 32 and cut to 8n + 1 frames (LTX's rule).
- **IC-LoRA guide**: the source frames are attached to the generation as an in-context guide; the LoRA has learnt to output the *same* frames in HDR.
- **No prompt**: a fixed *scene embedding* from Lightricks replaces the text encoder (and saves its memory).
- **8 distilled steps**, CFG 1; the guide frames are cropped off; the VAE decodes in **float32** so values above 1.0 survive.
- **Save**: ACEScct → linear ACEScg EXR, ACEScct → HLG video, ACEScct → sRGB for the comparison.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "LTX-2.x Community License (LTX-2.5 and the SDR-to-HDR IC-LoRA): free commercial use under $10M yearly revenue.",
        "built_note": """## How this was built

From Lightricks' example **LTX-2.5 IC-LoRA SDR to HDR (distilled)** in the ComfyUI-LTXVideo pack, unpacked from its subgraphs. Changed: the int8 transformer (fits the 3090), a DURATION trim, the frames cut to 8n + 1 automatically, and the saving done with the **core** colour nodes, exactly like **hdr-aces**, so both HDR routes give the same kind of EXR.

**hdr-aces vs this**: hdr-aces is maths (instant, exact, can't invent highlight detail); this is a model (a couple of minutes, re-renders, recovers clipped highlights). On the test clip, hdr-aces peaked at 3.2 with 14% of pixels above 1.0; this peaked at 27.6 with 7%: mid-tones stay put and the range goes where the light really is.

**Try this**: compare a sky or a lamp in both EXRs at -3 stops in Nuke; the tiled-fusion example in the pack does the same at 4K.""",
        "next_note": """## Next →

- **Grade / comp**: Nuke or Resolve, Read colourspace **ACES - ACEScg**.
- **Upscale first, then HDR**: **7-finish/upscale-video** → this.
- **The maths-only route** for comparison: **7-finish/hdr-aces**.

Results: `output/hdr_ltx/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


# ============================================================================
# Lens and film finish (house layout): your image or clip → defocus → film look → result
# ============================================================================

def lens_finish(video):
    g = Graph()
    if video:
        shot = ("Your shot", """**VIDEO**: the clip to finish: a take from **4-video**, a render, or real footage.

**START / DURATION**: the part to finish, in seconds. DURATION **0** = to the end.

Tip: test on 2 seconds first. Long or 4K clips: finish them in parts (the bokeh holds the whole part on the GPU).""", 700,
                [("VIDEO", "LoadVideo", 420, [("file", CLIP), ("upload", "image")], "the clip to finish", None),
                 ("START", "PrimitiveFloat", 90, [("value", 0.0)], "from (seconds)", None),
                 ("DURATION", "PrimitiveFloat", 90, [("value", 0.0)], "how long (seconds), 0 = to the end", None)])
    else:
        shot = ("Your shot", """**IMAGE**: the picture to finish: a still from **1-create**, a render, a photo.

The finish works on any size; a 4K image takes a few seconds more.""", 480,
                [("IMAGE", "LoadImage", 440, [("image", "finish_image.jpg"), ("upload", "image")], "the picture to finish", [("SOURCE", 0)])])
    panel = control_panel(g, 0, 0, [shot], title="CONTROL PANEL · your shot")
    panel += control_panel(g, g.right(panel) + 120, 0, finish_rows(finish="Anamorphic 35mm", defocus=2, crop=0, focus=(0.5, 0.45)),
                           title="FINISH PANEL · the lens and film look")

    hy = max(g.bottom(panel), 1900) + GAP
    models = depth_loader(g, 0, hy)
    g.group("Models · loaded once, nothing to change", models, G_HOOD)
    tx = g.right(models) + GAP
    flib = g.node("PrimitiveStringMultiline", (tx, hy), (760, 560), [("value", finish_library())],
                  what="FINISH LIBRARY: four lines per finish (lens, glow, flare, grain)")
    texts = [flib, g.set_("FINISH_LIBRARY", flib, 0, (tx + 790, hy + 10))]
    g.group("The finishes (edit to change them)", texts, G_HOOD)

    num = iter("①②③④⑤")
    x = g.right(panel) + GAP
    steps = []
    if video:
        y0 = 270
        gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in enumerate(("VIDEO", "START", "DURATION"))}
        sl = g.node("Video Slice", (x + 270, y0), (360, 130), [("start_time", 0.0), ("duration", 0.0), ("strict_duration", False)],
                    what="the part to finish")
        comps = g.node("GetVideoComponents", (x + 270, y0 + 170), (360, 140), [], what="frames, sound, frame rate")
        g.link(gets["VIDEO"], 0, sl, "video")
        g.link(gets["START"], 0, sl, "start_time", "FLOAT")
        g.link(gets["DURATION"], 0, sl, "duration", "FLOAT")
        g.link(sl, 0, comps, "video")
        note = flow_note(g, x, 0, 630, "*Video Slice* cuts the part to finish; *Get Video Components* splits it into **frames** (an image batch), the **sound** and the **frame rate**. The frames go through the finish; the sound waits for the end.")
        steps = [note, *gets.values(), sl, comps, g.set_("SOURCE", comps, 0, (x + 270, y0 + 350)), g.set_("AUDIO", comps, 1, (x + 270, y0 + 400)),
                 g.set_("FPS", comps, 2, (x + 270, y0 + 450))]
        g.group(f"{next(num)} Frames", steps, G_FLOW)
        x = g.right(steps) + GAP
    steps += defocus_step(g, x, 0, src="SOURCE", video=video, title=f"{next(num)} Defocus (DEFOCUS on)")
    steps += film_step(g, g.right(steps) + GAP, 0, src="DEFOCUSED", title=f"{next(num)} Film look: lens, glow, flare, grain, crop")
    rx = g.right(steps) + GAP
    if video:
        gets = [g.get(n, (rx, 50 * i)) for i, n in enumerate(("FINISHED", "AUDIO", "FPS", "SOURCE", "FINISHED"))]
        make = g.node("CreateVideo", (rx + 270, 0), (360, 100), [("fps", 24.0)], what="finished frames + the original sound")
        save = g.node("SaveVideo", (rx + 670, 0), (900, 640), [("filename_prefix", "finish/lens"), ("format", "auto"), ("format.codec", "auto")],
                      what="saved to output/finish/")
        first_a = g.node("ImageFromBatch", (rx + 270, 700), (360, 100), [("batch_index", 0), ("length", 1)], what="first frame, before")
        first_b = g.node("ImageFromBatch", (rx + 270, 840), (360, 100), [("batch_index", 0), ("length", 1)], what="first frame, after")
        cmp_ = g.node("ImageCompare", (rx + 670, 700), (900, 650), [], what="the first frame, before / after (drag)")
        g.link(gets[0], 0, make, "images")
        g.link(gets[1], 0, make, "audio")
        g.link(gets[2], 0, make, "fps", "FLOAT")
        g.link(make, 0, save, "video")
        g.link(gets[3], 0, first_a, "image")
        g.link(gets[4], 0, first_b, "image")
        g.link(first_a, 0, cmp_, "image_a")
        g.link(first_b, 0, cmp_, "image_b")
        steps += gets + [make, save, first_a, first_b, cmp_]
        g.group(f"{next(num)} Result", gets + [make, save, first_a, first_b, cmp_], G_RESULT)
    else:
        steps += result_step(g, rx, 0, "finish/lens", src="FINISHED", before="SOURCE", title=f"{next(num)} Result", compare="before / after (drag)")
    assert g.bottom(steps) + 100 < hy
    g.note((g.right(steps) + GAP, 0), (560, 640), f"""## Next →

- **Same look on a still and its video**: finish the still in **1-create** (same FINISH), then the clip here.
- **Add fire or smoke first**: **6-mattes/elements** (comp onto your shot), then finish here so the grain and lens sit over everything.
- **Bigger**: **7-finish/upscale-video** *before* this (grain should be the last thing).

Results: `output/finish/`.""", title="Next →")
    g.note((g.right(texts) + GAP, hy), (640, 700), f"""## How this was built

The same finish as the **1-create** workflows (shared block), on your own {"clip" if video else "image"}:

- **Defocus**: *Depth Pro 2* depth{" (its video node, steady across frames)" if video else ""}, *Remove Background* (BiRefNet) or a point for the focus, *Realistic Bokeh* (round or anamorphic).
- **Film look**: *ER VFX Nodepack* Lens Effects, Glow, Lens Flare, Regrain, from the **FINISH LIBRARY** lines; KJNodes *Resize Image v2* (crop mode) for CINEMA CROP.

**Try this**: FINISH Anamorphic 35mm vs 16mm documentary; DEFOCUS Off to keep only the film look; F STOP 1.4.""", title="How this was built")
    what = "clip" if video else "image"
    g.note((-720, -60), (640, 1500), f"""# Lens and film finish · {"video" if video else "image"}

Give any {what} a **real lens and film character**: depth-based **defocus** (round or anamorphic oval bokeh), **halation**, **glow**, **lens flares**, **film grain** and a **cinema crop**. For AI renders that look too clean, for matching shots to a film look, for a quick grade.

## Read it left to right
1. **CONTROL PANEL**: your {what}.
2. **FINISH PANEL**: FINISH (the preset), DEFOCUS and FOCUS, FLARES, CINEMA CROP.
3. {"**① Frames** → **② Defocus** → **③ Film look** → **④ Result** (with the original sound)" if video else "**① Defocus** → **② Film look** → **③ Result**"}, saved to `output/finish/`.

Every step shows its result on the node, so you see what each part adds.

**License:** {FINISH_LICENSES_NOTE}{SAVE_AS}""", title="START HERE")
    return g


def build():
    return [(WORKFLOWS / "7-finish/lens-film-finish/Lens and film finish (video).json", lens_finish(True)),
            (WORKFLOWS / "7-finish/lens-film-finish/Lens and film finish (image).json", lens_finish(False)),
            (WORKFLOWS / "7-finish/upscale-video/Upscale video (SeedVR2).json", upscale_video()),
            (WORKFLOWS / "7-finish/hdr-aces/HDR and ACES EXR.json", hdr_aces()),
            (WORKFLOWS / "7-finish/hdr-video-ltx/HDR video (LTX-2.5 SDR to HDR).json", hdr_video_ltx())]
