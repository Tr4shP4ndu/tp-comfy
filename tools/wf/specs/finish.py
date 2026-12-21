"""7-finish: the lens and film finish on your own image or clip (house layout), upscale video (SeedVR2 7B), SDR to HDR
to ACEScg EXR, and AI HDR video (LTX-2.5 SDR-to-HDR IC-LoRA)."""
from blocks import (FINISH_LICENSES_NOTE, G_FLOW, GAP, body_step, control_panel, defocus_step, depth_loader, film_step, finish_library, finish_rows,
                    flow_note, house_workflow, models_hood, result_step, seedvr2_loaders, upscale_step)
from wf import G_HOOD, G_RESULT, SAVE_AS, WORKFLOWS, Graph, hf

CX = 430
CLIP = "finish_clip.mp4"
M1 = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}]
LTX_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


def save_video(g, pos, prefix, what, size=(900, 640)):
    return g.node("SaveVideo", pos, size, [("filename_prefix", prefix), ("format", "auto"), ("format.codec", "auto")], what=what)


def source_rows(video_only=False, extra=()):
    """Your source: IMAGE / VIDEO / IS VIDEO, or just VIDEO (+ START / DURATION)."""
    if video_only:
        return ("Your video", """**VIDEO**: the clip. A result from **4-video**, **9-shots** or **7-finish/lens-film-finish**, or your own footage. The example is the lantern alley clip from **4-video**, from our sample film *The Cartographer*: night, lanterns and a searchlight, a good test for detail and highlights.""", 560,
                [("VIDEO", "LoadVideo", 420, [("file", CLIP), ("upload", "image")], "the clip", None), *extra])
    return ("Your source", """**IMAGE** (default) or, with **IS VIDEO** on, **VIDEO**: results from any stage (**1-create**, **2-edit**, **4-video**, **7-finish/upscale-video**) or your own.

The examples are Ada in the lantern alley, from our sample film *The Cartographer*: night, lanterns and a searchlight, highlights worth keeping.""", 900,
            [("IMAGE", "LoadImage", 400, [("image", "finish_image.jpg"), ("upload", "image")], "a still", None),
             ("VIDEO", "LoadVideo", 300, [("file", CLIP), ("upload", "image")], "a clip (IS VIDEO on)", None),
             ("IS_VIDEO", "PrimitiveBoolean", 70, [("value", False)], "off = IMAGE, on = VIDEO", None)])


# ---------------------------------------------------------------------------- upscale video

def seedvr2_video_loaders(g, x, y):
    model = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "seedvr2_7b_fp16.safetensors"), ("weight_dtype", "default")],
                   what="loads SeedVR2 7B (full precision), the video upscaler",
                   models=hf("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_fp16.safetensors", "diffusion_models"))
    vae = g.node("VAELoader", (x, y + 140), (440, 60), [("vae_name", "seedvr2_ema_vae_fp16.safetensors")], what="loads SeedVR2's VAE",
                 models=hf("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", "vae"))
    return [model, vae, g.set_("SEEDVR2_MODEL", model, 0, (x + 470, y + 10)), g.set_("SEEDVR2_VAE", vae, 0, (x + 470, y + 150))]


def up_frames_body(g, x, y, gets):
    sl = g.node("Video Slice", (x, y), (380, 130), [("start_time", 0.0), ("duration", 0.0), ("strict_duration", False)], what="START / DURATION")
    comps = g.node("GetVideoComponents", (x, y + 170), (380, 140), [], what="frames, sound, fps")
    resize = g.node("ResizeImageMaskNode", (x, y + 350), (380, 130), [("resize_type", "scale by multiplier"), ("resize_type.multiplier", 2.0),
                                                                      ("scale_method", "lanczos")], what="enlarged plainly (UPSCALE BY)")
    pre = g.node("SeedVR2Preprocess", (x, y + 520), (380, 50), [], what="ready for SeedVR2")
    g.link(gets["VIDEO"], 0, sl, "video")
    g.link(gets["START"], 0, sl, "start_time", "FLOAT")
    g.link(gets["DURATION"], 0, sl, "duration", "FLOAT")
    g.link(sl, 0, comps, "video")
    g.link(comps, 0, resize, "input")
    g.link(gets["UPSCALE_BY"], 0, resize, "resize_type.multiplier", "FLOAT")
    g.link(resize, 0, pre, "resized_images")
    return [sl, comps, resize, pre, g.set_("ENLARGED", resize, 0, (x, y + 610)), g.set_("PREPARED", pre, 0, (x + 200, y + 610)),
            g.set_("AUDIO", comps, 1, (x, y + 660)), g.set_("FPS", comps, 2, (x + 200, y + 660))]


def up_restore_body(g, x, y, gets):
    enc = g.node("VAEEncodeTiled", (x, y), (380, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)],
                 what="frames → latent (in tiles)")
    chunk = g.node("SeedVR2TemporalChunk", (x, y + 190), (380, 110), [("temporal_overlap", 4), ("chunking_mode", "auto")], what="overlapping chunks")
    lat_sw = g.node("ComfySwitchNode", (x, y + 340), (380, 100), [("switch", False)], what="SPLIT? chunks : whole")
    cond = g.node("SeedVR2Conditioning", (x + 420, y), (360, 70), [], what="the frames as the condition")
    ks = g.node("KSampler", (x + 420, y + 110), (360, 300), [("seed", 42), ("control_after_generate", "fixed"), ("steps", 1), ("cfg", 1.0),
                                                             ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0)], what="restores detail (one step)")
    merge = g.node("SeedVR2TemporalMerge", (x + 420, y + 450), (360, 80), [], what="blends the chunks")
    out_sw = g.node("ComfySwitchNode", (x + 420, y + 570), (360, 100), [("switch", False)], what="SPLIT? merged : whole")
    dec = g.node("VAEDecodeTiled", (x + 820, y), (360, 150), [("tile_size", 512), ("overlap", 128), ("temporal_size", 64), ("temporal_overlap", 8)],
                 what="latent → frames (in tiles)")
    post = g.node("SeedVR2PostProcessing", (x + 820, y + 190), (360, 90), [("color_correction_method", "lab")], what="keeps the original colours")
    video = g.node("CreateVideo", (x + 820, y + 320), (360, 100), [("fps", 24.0)], what="frames + the original sound")
    g.link(gets["PREPARED"], 0, enc, "pixels")
    g.link(gets["SEEDVR2_VAE"], 0, enc, "vae")
    g.link(enc, 0, chunk, "latent")
    g.link(enc, 0, lat_sw, "on_false")
    g.link(chunk, 0, lat_sw, "on_true")
    g.link(gets["SPLIT"], 0, lat_sw, "switch", "BOOLEAN")
    g.link(gets["SEEDVR2_MODEL"], 0, cond, "model")
    g.link(lat_sw, 0, cond, "vae_conditioning")
    g.link(gets["SEEDVR2_MODEL"], 0, ks, "model")
    g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative")
    g.link(lat_sw, 0, ks, "latent_image")
    g.link(ks, 0, merge, "latents")
    g.link(chunk, 1, merge, "temporal_overlap")
    g.link(ks, 0, out_sw, "on_false")
    g.link(merge, 0, out_sw, "on_true")
    g.link(gets["SPLIT"], 0, out_sw, "switch", "BOOLEAN")
    g.link(out_sw, 0, dec, "samples")
    g.link(gets["SEEDVR2_VAE"], 0, dec, "vae")
    g.link(dec, 0, post, "images")
    g.link(gets["ENLARGED"], 0, post, "original_resized_images")
    g.link(post, 0, video, "images")
    g.link(gets["AUDIO"], 0, video, "audio")
    g.link(gets["FPS"], 0, video, "fps", "FLOAT")
    return [enc, chunk, lat_sw, cond, ks, merge, out_sw, dec, post, video, g.set_("UPSCALED", video, 0, (x + 820, y + 460))]


def single_video_result(name, prefix, what):
    def step(g, x, y, num):
        go = g.get(name, (x, 0))
        save = save_video(g, (x + 270, 0), prefix, what)
        g.link(go, 0, save, "video")
        g.group(f"{num} Result", [go, save], G_RESULT)
        return [go, save]
    return step


def upscale_video():
    rows = [source_rows(video_only=True, extra=[
                ("START", "PrimitiveFloat", 90, [("value", 0.0)], "from (seconds)", None),
                ("DURATION", "PrimitiveFloat", 90, [("value", 0.0)], "how long, 0 = to the end", None)]),
            ("Settings", """**UPSCALE BY**: 2 = twice the width and height (832 × 512 → 1664 × 1024). 1.5 to 4 all work; above 2, use SPLIT LONG VIDEOS.

**START / DURATION** (above): the part of the clip, in seconds. Test on 2 s first.

**SPLIT LONG VIDEOS**: on = chunks sized to fit the GPU, crossfaded together. Slower, but any length fits. SeedVR2 holds the whole clip at once otherwise.""", 520,
             [("UPSCALE_BY", "PrimitiveFloat", 90, [("value", 2.0)], "2 = twice the size", None),
              ("SPLIT_LONG_VIDEOS", "PrimitiveBoolean", 70, [("value", False)], "on for long clips or 3–4×", [("SPLIT", 0)])])]
    return house_workflow(
        rows, models_hood(seedvr2_video_loaders),
        [body_step("Trim and enlarge", "**Video Slice** cuts the part you asked for; the frames are enlarged plainly (lanczos) to the new size, then prepared for SeedVR2.",
                   ("VIDEO", "START", "DURATION", "UPSCALE_BY"), up_frames_body, w=650),
         body_step("Restore detail (SeedVR2 7B)", """**SeedVR2** encodes the enlarged frames, then **one** sampling step redraws real detail at that size, consistent in time. With SPLIT on, the latent is cut into overlapping chunks that fit the GPU and blended back. **lab** colour matching keeps the original colours; the original sound goes back on.""",
                   ("PREPARED", "ENLARGED", "AUDIO", "FPS", "SPLIT", "SEEDVR2_MODEL", "SEEDVR2_VAE"), up_restore_body),
         single_video_result("UPSCALED", "finish/upscaled", "saved to output/finish/")],
        """# Upscale video · SeedVR2

Make a video **bigger and sharper with real detail**. SeedVR2 is a diffusion *restoration* model: it redraws every frame at the new size and keeps them consistent in time. For AI clips (which come out at 480–720p), old footage and compressed video.

## Read it left to right
1. **CONTROL PANEL**: VIDEO, the part of it, UPSCALE BY, SPLIT.
2. **① Trim and enlarge → ② Restore detail → ③ Result** (`output/finish/`, with the original sound).

About 1½ minutes for 2 s at 2× (RTX 3090, loading the model included).""",
        next_note="""## Next →

- **The lens and film look**: **7-finish/lens-film-finish (video)**.
- **HDR / ACES for grading**: **7-finish/hdr-aces** or **hdr-video-ltx**.
- **A matte of the subject**: **6-mattes/draw-and-track**.""",
        built="""## How this was built

ComfyUI's template **Video Upscale: SeedVR2 3B Int8**, unpacked into the house layout, on the **7B model at full precision** (fp16) instead of 3B int8: the same chain as the image upscaler in **1-create**, on a batch of frames, with the template's trim and chunking as simple controls. Colour correction *lab* (the most faithful).

**The A/B** (2 s at 2×, RTX 3090): SeedVR2 7B fp16 85 s, 3B int8 77 s, RelayVSR x2 (a newer one-step upscaler) 6 s. 7B kept the most natural skin and fabric; 3B over-sharpened faces a little; RelayVSR was close to a good resize. 7B is also the file the image workflows use, so one SeedVR2 on disk.

**Try this**: UPSCALE BY 1.5 on a 1080p clip; SPLIT on vs off on a 5 s clip (speed and memory); the original and the result side by side in a player.""",
        license_="Apache 2.0 (SeedVR2).")


# ---------------------------------------------------------------------------- Restore an image (SeedVR2)

def restore_result(g, x, y, num):
    gets = [g.get("FINAL_IMAGE", (x, 0)), g.get("IMAGE", (x, 1140)), g.get("FINAL_IMAGE", (x, 1190))]
    save = g.node("SaveImage", (x + 270, 0), (900, 1080), [("filename_prefix", "finish/restored")], what="saved to output/finish/")
    cmp_ = g.node("ImageCompare", (x + 270, 1140), (900, 700), [], what="before / after (drag)")
    g.link(gets[0], 0, save, "images")
    g.link(gets[1], 0, cmp_, "image_a")
    g.link(gets[2], 0, cmp_, "image_b")
    g.group(f"{num} Result", gets + [save, cmp_], G_RESULT)
    return gets + [save, cmp_]


def restore_image():
    rows = [("Your image", """**IMAGE**: any picture: a result from **1-create**, **2-edit**, **9-shots**, a frame of a clip, an old photo. The example is Ada in the lantern alley, from our sample film *The Cartographer*: its hair edges came out gritty, a typical AI artefact.""", 560,
             [("IMAGE", "LoadImage", 460, [("image", "finish_image.jpg"), ("upload", "image")], "the picture to restore", [("IMAGE", 0)])]),
            ("Settings", """**SIZE**: **1** = clean it up at the same size (the AI grit, halos and mush go, the picture stays); **2** = twice the width and height with new detail; 1.5 to 4 all work.

**RESTORE**: off = the image passes through untouched (to compare, or to skip it in a chain).""", 420,
             [("SIZE", "PrimitiveFloat", 90, [("value", 1.0)], "1 = same size, 2 = twice", [("UPSCALE_BY", 0)]),
              ("RESTORE", "PrimitiveBoolean", 70, [("value", True)], "on = restore", [("UPSCALE", 0)])])]
    intro = """**SeedVR2 7B** is a diffusion *restoration* model: it looks at your picture and redraws it in **one step**, keeping what's there (faces, composition, colours) and repairing what isn't right: gritty or over-sharpened edges, smeared skin, soft hair and fabric, small text. At SIZE 1 it only cleans; above 1 it also adds the detail a bigger picture needs.

*Resize* → *Pre-Process* → *VAE Encode (Tiled)* → *Apply SeedVR2 Conditioning* → *KSampler* (1 step) → *VAE Decode (Tiled)* → *Post-Process* (**lab** colour matching keeps the original colours)."""
    return house_workflow(
        rows, models_hood(seedvr2_loaders),
        [lambda g, x, y, num: upscale_step(g, x, y, title=f"{num} Restore detail (SeedVR2 7B)", intro=intro), restore_result],
        """# Restore an image · SeedVR2

Make a picture **cleaner, or bigger and sharper, without changing it**. SeedVR2 7B repairs the typical faults of AI images and adds real detail, but keeps the faces, the composition and the colours: it restores, it doesn't reimagine.

## Read it left to right
1. **CONTROL PANEL**: IMAGE, SIZE (1 = clean up only), RESTORE.
2. **① Restore detail → ② Result** (`output/finish/`), with a before / after slider.

About **7 seconds** per image once the model is loaded (RTX 3090; the first run loads 17 GB).

## When to use what
- **AI grit, halos, mushy skin, same size wanted**: SIZE 1.
- **Bigger for delivery or print**: SIZE 2 (or 4 for print; above 2, do it in two passes of 2).
- **Video**: **7-finish/upscale-video**, the same model on every frame, consistent in time.
- Every image workflow in **1-create** has this built in (**UPSCALE**).""",
        next_note="""## Next →

- **The lens and film look**: **7-finish/lens-film-finish (image)**.
- **HDR / ACES for grading**: **7-finish/hdr-aces**.
- **A cut-out**: **6-mattes/elements**.""",
        built="""## How this was built

The SeedVR2 chain of ComfyUI's template **Image Upscale: SeedVR2**, on the **7B model at full precision** (fp16), the same block (`upscale_step`) as the UPSCALE switch in every 1-create workflow, here on its own so any image can go through it.

**The test** (2026-12-21, RTX 3090): on our gritty alley still and the hall still, SeedVR2 at 1× removed the over-sharpened halos around the hair and kept the face exactly; at 2× it added hair, skin and fabric detail a lanczos resize can't, still the same face. 6–8 s each.

**Try this**: SIZE 1 vs 2 on the same picture and compare the faces at 100 %; RESTORE off to see the original in the slider; an old phone photo at SIZE 2.""",
        license_="Apache 2.0 (SeedVR2).")


# ---------------------------------------------------------------------------- HDR and ACES (no model)

def pick_body(g, x, y, gets):
    comps = g.node("GetVideoComponents", (x, y), (380, 140), [], what="video → frames")
    pick = g.node("ComfySwitchNode", (x, y + 180), (380, 100), [("switch", False)], what="IS VIDEO? frames : image")
    g.link(gets["VIDEO"], 0, comps, "video")
    g.link(gets["IMAGE"], 0, pick, "on_false")
    g.link(comps, 0, pick, "on_true")
    g.link(gets["IS_VIDEO"], 0, pick, "switch", "BOOLEAN")
    return [comps, pick, g.set_("FRAMES", pick, 0, (x, y + 320)), g.set_("AUDIO", comps, 1, (x + 200, y + 320)), g.set_("FPS", comps, 2, (x, y + 370))]


def hdr_body(g, x, y, gets):
    hdr = g.node("ImageSDRToHDR", (x, y), (380, 110), [("algorithm", "lottes"), ("algorithm.target_luminance", 650.0)], what="SDR → HDR (Rec.2020 HLG), up to PEAK")
    aces = g.node("ImageColorSpace", (x, y + 150), (380, 110), [("source", "HDR"), ("destination", "linear ACEScg")], what="HLG → linear ACEScg")
    exr = g.node("SaveImageAdvanced", (x + 420, y), (420, 330), [("filename_prefix", "hdr/acescg"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                                                                ("format.input_color_space", "linear ACEScg")], what="ACEScg EXR, 32-bit float (saved)")
    hvid = g.node("CreateVideo", (x, y + 300), (380, 160), [("fps", 24.0), ("bit_depth", 10), ("color_space", "HDR"), ("codec", "auto")],
                  what="HDR video (10-bit HLG)", sockets=[{"name": "images", "type": "IMAGE"}, {"name": "audio", "type": "AUDIO", "shape": 7}])
    g.link(gets["FRAMES"], 0, hdr, "image")
    g.link(gets["PEAK"], 0, hdr, "algorithm.target_luminance", "FLOAT")
    g.link(hdr, 0, aces, "image")
    g.link(aces, 0, exr, "images")
    g.link(hdr, 0, hvid, "images")
    g.link(gets["AUDIO"], 0, hvid, "audio")
    g.link(gets["FPS"], 0, hvid, "fps", "FLOAT")
    return [hdr, aces, exr, hvid, g.set_("HDR_VIDEO", hvid, 0, (x, y + 500))]


def hdr_result(g, x, y, num):
    gets = [g.get("FRAMES", (x, 0)), g.get("HDR_VIDEO", (x, 760))]
    pv = g.node("PreviewImage", (x + 270, 0), (900, 700), [], what="your source (SDR)")
    hv = save_video(g, (x + 270, 760), "hdr/hdr_hlg", "HDR video, 10-bit HLG (IS VIDEO on; saved)", size=(900, 600))
    g.link(gets[0], 0, pv, "images")
    g.link(gets[1], 0, hv, "video")
    members = gets + [pv, hv]
    g.group(f"{num} Result (the EXR files are in output/hdr/)", members, G_RESULT)
    return members


def hdr_aces():
    rows = [source_rows(),
            ("HDR", """**PEAK**: how bright the brightest highlights get, in nits. **650** is natural; **1000** for punchy lamps and headlights; **0** keeps the calibrated curve.

Mid-tones and skin stay where they were, so it looks the same on an SDR screen and gains range on HDR.""", 340,
             [("PEAK", "PrimitiveFloat", 90, [("value", 650.0)], "nits", None)])]
    return house_workflow(
        rows, None,
        [body_step("Frames", "**IS VIDEO** picks the frames of the clip or the still. The clip's sound and fps go to the HDR video.", ("IMAGE", "VIDEO", "IS_VIDEO"),
                   pick_body, w=650),
         body_step("SDR → HDR → ACEScg", """**Convert SDR to HDR** expands brightness into Rec.2020 **HLG** with highlights up to PEAK nits; **Convert Image Color Space** turns that into **linear ACEScg** (AP1 primaries, D60 white); the EXR is tagged *linear ACEScg*, so nothing is converted again on the way out. For a clip, the HLG frames also become a 10-bit HDR video with the sound.""",
                   ("FRAMES", "PEAK", "AUDIO", "FPS"), hdr_body),
         hdr_result],
        """# HDR & ACES · from a normal image or video to grading-ready EXR

Generated images and videos are **SDR** (sRGB, 8-bit, white = 1.0). A colourist or compositor wants **scene-linear** light, with highlights above white, in a known colour space. This workflow:

1. **Expands** SDR to HDR: lamps, headlights, reflections are pushed above white, up to **PEAK** nits.
2. **Converts** to **linear ACEScg**, the working space of ACES pipelines (Nuke, Resolve, Flame, Houdini, Blender).
3. **Saves** 32-bit float **EXR** (one per frame for video), plus an **HDR video** (HLG) to view on an HDR screen.

## Read it left to right
1. **CONTROL PANEL**: IMAGE or VIDEO, PEAK.
2. **① Frames → ② SDR → HDR → ACEScg → ③ Result**. In Nuke: Read colourspace **ACES - ACEScg**.

It's colour science, no AI: instant, but it can't recover detail that clipped to white (for that, **hdr-video-ltx**).""",
        next_note="""## Next →

- Comp and grade in Nuke, Resolve, Flame or Blender (Read: **ACES - ACEScg**).
- **Recover clipped highlights** with AI: **7-finish/hdr-video-ltx**.
- **Upscale first** for delivery sizes: **7-finish/upscale-video**.""",
        built="""## How this was built

Three core nodes: **ImageSDRToHDR** → **ImageColorSpace** → **SaveImageAdvanced** (EXR), plus **CreateVideo** with *color_space HDR* for the HLG preview.

**Why ACEScg**: it's the scene-linear space ACES pipelines share, so the EXR drops into a Nuke or Resolve ACES project with no guessing. For a plain linear Rec.709 EXR, set *destination* and the save node's colour space to **linear**.

**Try this**: PEAK 1000 vs 400 on the alley's lanterns; open the EXR in Nuke and raise exposure: the highlights hold above 1.0.""",
        license_="Core ComfyUI nodes (GPL-3.0); no model.")


# ---------------------------------------------------------------------------- HDR video (LTX-2.5 IC-LoRA)

def hdr_ltx_loaders(g, x, y):
    R = "Lightricks/LTX-2.5"
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads LTX-2.5 (distilled, int8)", models=hf(R, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    lora = g.node("LTXICLoRALoaderModelOnly", (x, y + 140), (440, 100), [("lora_name", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors"), ("strength_model", 1.0)],
                  what="adds the SDR → HDR IC-LoRA",
                  models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR", "ltx-2.5-22b-ic-lora-sdr-to-hdr-1.0.safetensors", "loras"))
    vvae = g.node("VAELoader", (x, y + 290), (440, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], what="loads the video VAE",
                  models=hf(R, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    f32 = g.node("LTXVVAEForceFloat32", (x, y + 400), (440, 50), [], what="VAE in float32 (keeps the HDR range)")
    avae = g.node("VAELoader", (x, y + 500), (440, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], what="loads the audio VAE",
                  models=hf(R, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    emb = g.node("LTXVLoadConditioning", (x, y + 610), (440, 80), [("file_name", "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors"), ("device", "cpu")],
                 what="the fixed scene embedding (no prompt needed)",
                 models=hf("Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR", "ltx-2.5-22b-ic-lora-sdr-to-hdr-scene-emb.safetensors", "embeddings"))
    g.link(unet, 0, lora, "model")
    g.link(vvae, 0, f32, "vae")
    return [unet, lora, vvae, f32, avae, emb, g.set_("HDR_MODEL", lora, 0, (x + 470, y + 150)), g.set_("HDR_SCALE", lora, 1, (x + 470, y + 200)),
            g.set_("HDR_VVAE", f32, 0, (x + 470, y + 410)), g.set_("HDR_AVAE", avae, 0, (x + 470, y + 510)), g.set_("HDR_EMB", emb, 0, (x + 470, y + 620))]


def hl_frames_body(g, x, y, gets):
    sl = g.node("Video Slice", (x, y), (380, 130), [("start_time", 0.0), ("duration", 5.0), ("strict_duration", False)], what="DURATION")
    comps = g.node("GetVideoComponents", (x, y + 170), (380, 140), [], what="frames, sound, fps")
    to_cct = g.node("ImageColorSpace", (x, y + 350), (380, 110), [("source", "sRGB"), ("destination", "HDR ACEScct")], what="sRGB → ACEScct (the LoRA's space)")
    fit = g.node("ResizeImageMaskNode", (x, y + 500), (380, 130), [("resize_type", "scale to multiple"), ("resize_type.multiple", 32), ("scale_method", "lanczos")],
                 what="size → multiple of 32")
    size = g.node("GetImageSize", (x + 420, y), (360, 100), [], what="size and frame count")
    flen = g.node("ComfyMathExpression", (x + 420, y + 140), (360, 110), [("expression", "1 + floor((a - 1) / 8) * 8")], what="frames → 8n + 1", sockets=M1)
    take = g.node("ImageFromBatch", (x + 420, y + 290), (360, 100), [("batch_index", 0), ("length", 121)], what="keeps 8n + 1 frames")
    cfps = g.node("ComfyMathExpression", (x + 420, y + 430), (360, 110), [("expression", "a if a <= 30 else 30")], what="conditioning fps (max 30)", sockets=M1)
    g.link(gets["VIDEO"], 0, sl, "video")
    g.link(gets["DURATION"], 0, sl, "duration", "FLOAT")
    g.link(sl, 0, comps, "video")
    g.link(comps, 0, to_cct, "image")
    g.link(to_cct, 0, fit, "input")
    g.link(fit, 0, size, "image")
    g.link(size, 2, flen, "values.a", "INT")
    g.link(fit, 0, take, "image")
    g.link(flen, 1, take, "length", "INT")
    g.link(comps, 2, cfps, "values.a", "FLOAT")
    return [sl, comps, to_cct, fit, size, flen, take, cfps,
            g.set_("GUIDE", take, 0, (x + 420, y + 590)), g.set_("W", size, 0, (x + 420, y + 640)), g.set_("H", size, 1, (x + 620, y + 640)),
            g.set_("LENGTH", flen, 1, (x + 420, y + 690)), g.set_("FPS", comps, 2, (x + 620, y + 690)), g.set_("COND_FPS", cfps, 0, (x + 420, y + 740)),
            g.set_("AUDIO", comps, 1, (x + 620, y + 740)), g.set_("SOURCE", comps, 0, (x + 420, y + 790))]


def hl_render_body(g, x, y, gets):
    cond = g.node("LTXVConditioning", (x, y), (380, 100), [("frame_rate", 24.0)], what="the embedding + fps")
    empty = g.node("EmptyLTXVLatentVideo", (x, y + 140), (380, 150), [("width", 768), ("height", 512), ("length", 121), ("batch_size", 1)], what="empty video latent")
    guide = g.node("LTXAddVideoICLoRAGuide", (x, y + 330), (380, 340), [("frame_idx", 0), ("strength", 1.0), ("latent_downscale_factor", 1.0), ("crop", "disabled"),
                   ("use_tiled_encode", False), ("tile_size", 256), ("tile_overlap", 64), ("use_streaming", False), ("tile_frames", 97)],
                   what="your clip as the IC-LoRA guide")
    aud = g.node("LTXVEmptyLatentAudio", (x, y + 710), (380, 130), [("frames_number", 121), ("frame_rate", 24.0), ("batch_size", 1)], what="empty audio")
    cat = g.node("LTXVConcatAVLatent", (x, y + 880), (380, 70), [], what="video + audio latent")
    cfg = g.node("CFGGuider", (x + 420, y), (360, 130), [("cfg", 1.0)], what="CFG 1")
    noise = g.node("RandomNoise", (x + 420, y + 170), (360, 90), [("noise_seed", 42), ("control_after_generate", "fixed")], what="noise")
    samp = g.node("KSamplerSelect", (x + 420, y + 300), (360, 60), [("sampler_name", "euler")], what="euler")
    sig = g.node("ManualSigmas", (x + 420, y + 400), (360, 100), [("sigmas", LTX_SIGMAS)], what="8 distilled steps")
    sca = g.node("SamplerCustomAdvanced", (x + 420, y + 540), (360, 140), [], what="re-renders the clip in HDR")
    sep = g.node("LTXVSeparateAVLatent", (x + 820, y), (360, 70), [], what="video / audio")
    crop = g.node("LTXVCropGuides", (x + 820, y + 110), (360, 100), [], what="removes the guide frames")
    dec = g.node("VAEDecodeTiled", (x + 820, y + 250), (360, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 128), ("temporal_overlap", 32)],
                 what="decodes in float32 (ACEScct)")
    g.link(gets["HDR_EMB"], 0, cond, "positive")
    g.link(gets["HDR_EMB"], 0, cond, "negative")
    g.link(gets["COND_FPS"], 0, cond, "frame_rate", "FLOAT")
    g.link(gets["W"], 0, empty, "width", "INT")
    g.link(gets["H"], 0, empty, "height", "INT")
    g.link(gets["LENGTH"], 0, empty, "length", "INT")
    g.link(cond, 0, guide, "positive")
    g.link(cond, 1, guide, "negative")
    g.link(gets["HDR_VVAE"], 0, guide, "vae")
    g.link(empty, 0, guide, "latent")
    g.link(gets["GUIDE"], 0, guide, "image")
    g.link(gets["HDR_SCALE"], 0, guide, "latent_downscale_factor", "FLOAT")
    g.link(gets["HDR_AVAE"], 0, aud, "audio_vae")
    g.link(gets["LENGTH"], 0, aud, "frames_number", "INT")
    g.link(gets["FPS"], 0, aud, "frame_rate")
    g.link(guide, 2, cat, "video_latent")
    g.link(aud, 0, cat, "audio_latent")
    g.link(gets["HDR_MODEL"], 0, cfg, "model")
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
    g.link(gets["HDR_VVAE"], 0, dec, "vae")
    return [cond, empty, guide, aud, cat, cfg, noise, samp, sig, sca, sep, crop, dec, g.set_("HDR_CCT", dec, 0, (x + 820, y + 440))]


def hl_save_body(g, x, y, gets):
    aces = g.node("ImageColorSpace", (x, y), (380, 110), [("source", "HDR ACEScct"), ("destination", "linear ACEScg")], what="ACEScct → linear ACEScg")
    exr = g.node("SaveImageAdvanced", (x, y + 150), (380, 300), [("filename_prefix", "hdr_ltx/acescg"), ("format", "exr"), ("format.bit_depth", "32-bit float"),
                 ("format.input_color_space", "linear ACEScg")], what="ACEScg EXR, 32-bit float (saved)")
    hlg = g.node("ImageColorSpace", (x, y + 490), (380, 110), [("source", "HDR ACEScct"), ("destination", "HDR")], what="ACEScct → HLG")
    hv = g.node("CreateVideo", (x, y + 640), (380, 160), [("fps", 24.0), ("bit_depth", 10), ("color_space", "HDR"), ("codec", "auto")],
                what="HDR video (10-bit HLG)", sockets=[{"name": "images", "type": "IMAGE"}, {"name": "audio", "type": "AUDIO", "shape": 7}])
    sdr = g.node("ImageColorSpace", (x + 420, y), (360, 110), [("source", "HDR ACEScct"), ("destination", "sRGB")], what="→ SDR, for the comparison")
    fit2 = g.node("ResizeImageMaskNode", (x + 420, y + 150), (360, 130), [("resize_type", "match size"), ("resize_type.crop", "disabled"), ("scale_method", "lanczos")],
                  what="your clip at the same size", sockets=[{"name": "input", "type": "*"}, {"name": "resize_type.match", "type": "IMAGE,MASK"}])
    st = g.node("ImageStitch", (x + 420, y + 320), (360, 170), [("direction", "right"), ("match_image_size", True), ("spacing_width", 0), ("spacing_color", "white")],
                what="before | after")
    cv = g.node("CreateVideo", (x + 420, y + 530), (360, 100), [("fps", 24.0)], what="comparison video")
    g.link(gets["HDR_CCT"], 0, aces, "image")
    g.link(aces, 0, exr, "images")
    g.link(gets["HDR_CCT"], 0, hlg, "image")
    g.link(hlg, 0, hv, "images")
    g.link(gets["AUDIO"], 0, hv, "audio")
    g.link(gets["FPS"], 0, hv, "fps", "FLOAT")
    g.link(gets["HDR_CCT"], 0, sdr, "image")
    g.link(gets["SOURCE"], 0, fit2, "input")
    g.link(sdr, 0, fit2, "resize_type.match")
    g.link(fit2, 0, st, "image1")
    g.link(sdr, 0, st, "image2")
    g.link(st, 0, cv, "images")
    g.link(gets["AUDIO"], 0, cv, "audio")
    g.link(gets["FPS"], 0, cv, "fps", "FLOAT")
    return [aces, exr, hlg, hv, sdr, fit2, st, cv, g.set_("HDR_VIDEO", hv, 0, (x, y + 840)), g.set_("COMPARE", cv, 0, (x + 420, y + 670))]


def hl_result(g, x, y, num):
    gets = [g.get("COMPARE", (x, 0)), g.get("HDR_VIDEO", (x, 700))]
    s1 = save_video(g, (x + 270, 0), "hdr_ltx/compare", "before | after, tone-mapped to SDR (saved)", size=(900, 600))
    s2 = save_video(g, (x + 270, 700), "hdr_ltx/hdr_hlg", "HDR video, 10-bit HLG (saved; view on an HDR screen)", size=(900, 520))
    g.link(gets[0], 0, s1, "video")
    g.link(gets[1], 0, s2, "video")
    members = gets + [s1, s2]
    g.group(f"{num} Result (the EXR frames are in output/hdr_ltx/)", members, G_RESULT)
    return members


def hdr_video_ltx():
    rows = [source_rows(video_only=True, extra=[("DURATION", "PrimitiveFloat", 90, [("value", 5.0)], "seconds from the start, 0 = all", None)]),
            ("Length", """**DURATION** (above): seconds from the start (**0** = all). Memory grows with length: 5 s is safe at 832 × 512; keep long or large clips short, or split them.

LTX needs 8n + 1 frames, so a few frames may be dropped from the end (5 s at 24 fps → 113).

**No prompt**: a fixed *scene embedding* from Lightricks replaces the text, so there's nothing to write.""", 420, [])]
    return house_workflow(
        rows, models_hood(hdr_ltx_loaders),
        [body_step("Frames: trim, ACEScct, 8n + 1", "The clip is trimmed, converted from sRGB to **ACEScct** (the log space the LoRA was trained in), sized to a multiple of 32 and cut to 8n + 1 frames (LTX's rule).",
                   ("VIDEO", "DURATION"), hl_frames_body),
         body_step("Re-render in HDR (LTX-2.5 + IC-LoRA)", """Your frames are attached as an **in-context guide**; the LoRA has learnt to output the *same* frames in HDR. **8 distilled steps**, CFG 1; the guide frames are cropped off and the VAE decodes in **float32**, so values above 1.0 survive.""",
                   ("GUIDE", "W", "H", "LENGTH", "COND_FPS", "FPS", "HDR_MODEL", "HDR_SCALE", "HDR_VVAE", "HDR_AVAE", "HDR_EMB"), hl_render_body),
         body_step("Save: EXR, HLG, comparison", "ACEScct → **linear ACEScg EXR** (same as hdr-aces), → **HLG** 10-bit video with the sound, → **sRGB** next to your clip for a before | after you can watch on any screen.",
                   ("HDR_CCT", "AUDIO", "FPS", "SOURCE"), hl_save_body),
         hl_result],
        """# HDR video · LTX-2.5 SDR → HDR

**hdr-aces** stretches the brightness you already have; it can't bring back a lamp or headlights that clipped to white. This one **regenerates** the clip in HDR with an AI model trained for it (Lightricks' *SDR-to-HDR IC-LoRA*): blown highlights get real detail and colour above white, while everything else follows your clip frame by frame.

You get **linear ACEScg EXR** frames (32-bit float), a **10-bit HDR video** (HLG) with the original sound, and a **before | after** video.

## Read it left to right
1. **CONTROL PANEL**: VIDEO and DURATION.
2. **① Frames → ② Re-render in HDR → ③ Save → ④ Result** (`output/hdr_ltx/`).

About 2 minutes for 5 s (RTX 3090). It re-renders the clip, so tiny details can shift; for a pure colour transform use **hdr-aces**.""",
        next_note="""## Next →

- **Grade / comp**: Nuke or Resolve, Read colourspace **ACES - ACEScg**.
- **Upscale first, then HDR**: **7-finish/upscale-video** → this.
- **The maths-only route**: **7-finish/hdr-aces**.""",
        built="""## How this was built

From Lightricks' example **LTX-2.5 IC-LoRA SDR to HDR (distilled)** in the ComfyUI-LTXVideo pack, unpacked into the house layout. Changed: the int8 transformer (fits the 3090), a DURATION trim, the frames cut to 8n + 1 automatically, and the saving done with the **core** colour nodes, exactly like **hdr-aces**, so both HDR routes give the same kind of EXR.

**hdr-aces vs this**: hdr-aces is maths (instant, exact, can't invent highlight detail); this is a model (re-renders, recovers clipped highlights). On a test clip, hdr-aces peaked at 3.2 with 14% of pixels above 1.0; this peaked at 27.6 with 7%: the range goes where the light really is.

**Try this**: compare the headlights in both EXRs at -3 stops in Nuke.""",
        license_="LTX-2.x Community License (LTX-2.5 and the SDR-to-HDR IC-LoRA): free commercial use under $10M yearly revenue.")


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
            (WORKFLOWS / "7-finish/restore-image/Restore an image (SeedVR2).json", restore_image()),
            (WORKFLOWS / "7-finish/hdr-aces/HDR and ACES EXR.json", hdr_aces()),
            (WORKFLOWS / "7-finish/hdr-video-ltx/HDR video (LTX-2.5 SDR to HDR).json", hdr_video_ltx())]
