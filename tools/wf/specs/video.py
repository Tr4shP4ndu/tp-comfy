"""4-video: image to video with sound (LTX-2.5, MiniMax H3)."""
from wf import G_HOOD, G_RESULT, G_STEP, USER, WORKFLOWS, Graph, add_teaching_notes, hf

CX = 430
M = [{"name": "values.a", "type": "FLOAT,INT,BOOLEAN", "shape": 7, "label": "a"}, {"name": "values.b", "type": "FLOAT,INT,BOOLEAN", "label": "b"}]
PROMPT = ("The colossal airship drifts slowly across the sky, its searchlights sweeping through the falling rain. The woman's long coat "
          "flutters in the wind as she watches it pass, holding her red umbrella. The camera slowly pushes in from behind her. "
          "Sound: steady rain on the rooftop, a deep engine hum from the airship, distant thunder.")


def controls(g, start_note, prompt_note, extra_first=None):
    """① Start frame, ② Prompt; returns the y where the next group can start."""
    g.note((-660, -60), (600, 1250), start_note, title="START HERE")
    n1 = g.note((0, 0), (400, 420), """**The first frame of the video.** The video starts exactly on this picture.

- Any image: a result from **1-create**, an edit from **2-edit**, a photo.
- Its shape (16:9, 9:16, square) becomes the video's shape.
- Use one with room to move: a subject that can turn, walk, or a camera that can travel.""", title="Start frame")
    first = g.node("LoadImage", (CX, 0), (560, 420), [("image", "video_start.jpg"), ("upload", "image")], title="START FRAME", style=USER)
    s_first = g.set_("START_FRAME", first, 0, (CX, 450))
    members = [n1, first, s_first]
    if extra_first:
        members += extra_first(g)
    g.group("① Start frame", members, G_STEP)
    y = 620 if not extra_first else 1180
    n2 = g.note((0, y), (400, 460), prompt_note, title="How to write a video prompt")
    prompt = g.node("PrimitiveStringMultiline", (CX, y), (560, 300), [("value", PROMPT)], title="PROMPT", style=USER)
    s_p = g.set_("PROMPT", prompt, 0, (CX, y + 330))
    g.group("② What happens", [n2, prompt, s_p], G_STEP)
    return y + 640


PROMPT_NOTE = """Describe **what moves**, **how the camera moves**, and **what we hear**, in the order it happens.

- **Action**: *she turns towards the camera and smiles*, *the airship drifts left*.
- **Camera**: *slow push-in*, *orbit to the left*, *handheld*, *static shot*.
- **Sound**: *rain on the roof, distant thunder*, or dialogue in quotes: *she says "We're late."*
- One or two actions per clip. Five seconds goes fast.

The image already shows what everything looks like, so spend the words on motion."""


# ============================================================================
# MiniMax H3
# ============================================================================

def h3_workflow():
    g = Graph()

    def last_frame(g):
        use_last = g.node("PrimitiveBoolean", (CX, 520), (560, 70), [("value", False)], title="USE LAST FRAME", style=USER)
        last = g.node("LoadImage", (CX + 600, 0), (420, 420), [("image", "video_last.jpg"), ("upload", "image")], title="LAST FRAME (optional)", style=USER)
        s_u = g.set_("USE_LAST", use_last, 0, (CX, 630))
        s_l = g.set_("LAST_FRAME", last, 0, (CX + 600, 450))
        n = g.note((CX + 600, 520), (420, 320), """**USE LAST FRAME** on: the video also **ends** on this picture, and H3 invents the motion in between. Great for transitions (night → golden hour), reveals, and joining shots.

Off: only the start frame is used.""", title="Keyframes")
        return [use_last, last, s_u, s_l, n]

    y = controls(g, """# Image to Video · MiniMax H3

Turn a still into a **video with sound**: motion, camera moves, ambience, even dialogue. **MiniMax H3** is one of the strongest open video models (2026).

Optional **last frame**: give it the shot's ending too, and it animates from one to the other.

## How to use it
1. **① Start frame** (and optionally a **last frame**).
2. **② What happens**: motion, camera, sound.
3. **③ Length and quality**: seconds, size, FAST.
4. **Run**. The video with sound appears in **RESULT** and is saved to `output/video/`.

On the RTX 3090 its 32B text model and 21 GB video model don't fit together, so ComfyUI swaps them: the first run of a session is slow while they load.""",
                 PROMPT_NOTE, extra_first=last_frame)

    n3 = g.note((0, y), (400, 420), """**DURATION**: seconds (2–10). Longer = slower and more VRAM.

**SIZE**: megapixels of the video. **0.4** (≈ 848 × 480) is quick for tests; **0.9** (≈ 1280 × 720) is the model's normal size.

**FAST** (default on): the 8-step Turbo LoRA. Off = the full 20 steps: a little better, 2.5× slower.

**SEED**: randomize for a new take.""", title="Length and quality")
    dur = g.node("PrimitiveFloat", (CX, y), (560, 80), [("value", 5.0)], title="DURATION (seconds)", style=USER)
    size = g.node("PrimitiveFloat", (CX, y + 120), (560, 80), [("value", 0.4)], title="SIZE (megapixels)", style=USER)
    fast = g.node("PrimitiveBoolean", (CX, y + 240), (560, 70), [("value", True)], title="FAST (8-step Turbo LoRA)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 350), (560, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets = [g.set_("DURATION", dur, 0, (CX, y + 480)), g.set_("SIZE", size, 0, (CX + 280, y + 480)),
            g.set_("FAST", fast, 0, (CX, y + 530)), g.set_("SEED", seed, 0, (CX + 280, y + 530))]
    g.group("③ Length and quality", [n3, dur, size, fast, seed] + sets, G_STEP)

    HY = y + 720
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (0, HY + 130), (420, 90), [("lora_name", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  title="Turbo LoRA (8 steps)", models=[{"name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "directory": "loras",
                                                          "url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}])
    clip = g.node("CLIPLoader", (0, HY + 260), (420, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  title="Text model (Qwen3-VL 32B, int8)",
                  models=hf("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (0, HY + 410), (420, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], title="Video VAE",
                  models=hf("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (0, HY + 510), (420, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], title="Audio VAE",
                  models=hf("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    g.link(unet, 0, lora, "model")

    x = 470
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("START_FRAME", "LAST_FRAME", "USE_LAST", "PROMPT", "DURATION", "SIZE", "FAST", "SEED"))}
    x = 730
    scale = g.node("ImageScaleToTotalPixels", (x, HY), (340, 160), [("upscale_method", "lanczos"), ("megapixels", 0.4), ("resolution_steps", 32)],
                   title="Start frame → SIZE")
    isize = g.node("GetImageSize", (x, HY + 200), (340, 90), [])
    last_fit = g.node("ImageScale", (x, HY + 330), (340, 150), [("upscale_method", "lanczos"), ("width", 848), ("height", 480), ("crop", "center")],
                      title="Last frame → same size")
    frames = g.node("ComfyMathExpression", (x, HY + 520), (340, 120), [("expression", "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17")],
                    title="Seconds → frames (24 fps)", sockets=M)
    g.link(gets["START_FRAME"], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, isize, "image")
    g.link(gets["LAST_FRAME"], 0, last_fit, "image")
    g.link(isize, 0, last_fit, "width", "INT")
    g.link(isize, 1, last_fit, "height", "INT")
    g.link(gets["DURATION"], 0, frames, "values.a")

    sock = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "first_frame", "type": "IMAGE", "shape": 7},
            {"name": "last_frame", "type": "IMAGE", "shape": 7}]
    x2 = 1110
    encs = []
    for k, title in enumerate(("Start frame only", "Start + last frame")):
        e = g.node("MiniMaxH3ImageToVideo", (x2, HY + k * 300), (360, 260), [("prompt", ""), ("width", 848), ("height", 480), ("length", 121)],
                   title=title, sockets=sock if k else sock[:3])
        g.link(clip, 0, e, "clip")
        g.link(vvae, 0, e, "vae")
        g.link(scale, 0, e, "first_frame")
        g.link(gets["PROMPT"], 0, e, "prompt", "STRING")
        g.link(isize, 0, e, "width", "INT")
        g.link(isize, 1, e, "height", "INT")
        g.link(frames, 1, e, "length", "INT")
        encs.append(e)
    g.link(last_fit, 0, encs[1], "last_frame")
    sw = [g.node("ComfySwitchNode", (x2 + 400, HY + k * 130), (320, 100), [("switch", False)], title=f"USE LAST FRAME? · {part}")
          for k, part in enumerate(("conditioning", "latent"))]
    for k, s in enumerate(sw):
        g.link(encs[0], k, s, "on_false")
        g.link(encs[1], k, s, "on_true")
        g.link(gets["USE_LAST"], 0, s, "switch", "BOOLEAN")
    model_sw = g.node("ComfySwitchNode", (x2 + 400, HY + 280), (320, 100), [("switch", True)], title="FAST? Turbo LoRA : base")
    full = g.node("PrimitiveInt", (x2 + 400, HY + 420), (320, 90), [("value", 20), ("control_after_generate", "fixed")], title="Steps (full)")
    quick = g.node("PrimitiveInt", (x2 + 400, HY + 550), (320, 90), [("value", 8), ("control_after_generate", "fixed")], title="Steps (FAST)")
    steps_sw = g.node("ComfySwitchNode", (x2 + 400, HY + 680), (320, 100), [("switch", True)], title="FAST? 8 : 20 steps")
    g.link(unet, 0, model_sw, "on_false")
    g.link(lora, 0, model_sw, "on_true")
    g.link(gets["FAST"], 0, model_sw, "switch", "BOOLEAN")
    g.link(full, 0, steps_sw, "on_false")
    g.link(quick, 0, steps_sw, "on_true")
    g.link(gets["FAST"], 0, steps_sw, "switch", "BOOLEAN")

    x3 = 1870
    sched = g.node("BasicScheduler", (x3, HY), (340, 130), [("scheduler", "simple"), ("steps", 8), ("denoise", 1.0)])
    guider = g.node("BasicGuider", (x3, HY + 170), (340, 70), [])
    sampler = g.node("KSamplerSelect", (x3, HY + 280), (340, 60), [("sampler_name", "res_multistep")])
    noise = g.node("RandomNoise", (x3, HY + 380), (340, 90), [("noise_seed", 7), ("control_after_generate", "fixed")])
    sca = g.node("SamplerCustomAdvanced", (x3 + 380, HY), (320, 140), [], title="Sample video + audio")
    vdec = g.node("VAEDecode", (x3 + 380, HY + 180), (320, 50), [], title="Decode frames")
    adec = g.node("VAEDecodeAudio", (x3 + 380, HY + 270), (320, 50), [], title="Decode sound")
    video = g.node("CreateVideo", (x3 + 380, HY + 360), (320, 100), [("fps", 24.0)], title="Frames + sound → video (24 fps)")
    g.link(model_sw, 0, sched, "model")
    g.link(steps_sw, 0, sched, "steps", "INT")
    g.link(model_sw, 0, guider, "model")
    g.link(sw[0], 0, guider, "conditioning")
    g.link(gets["SEED"], 0, noise, "noise_seed", "INT")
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
    s_v = g.set_("VIDEO", video, 0, (x3 + 380, HY + 500))
    g.group("Model · MiniMax H3 (video + audio)", [unet, lora, clip, vvae, avae] + list(gets.values())
            + [scale, isize, last_fit, frames] + encs + sw + [model_sw, full, quick, steps_sw, sched, guider, sampler, noise, sca, vdec, adec, video, s_v], G_HOOD)

    RX = 1600
    gv = g.get("VIDEO", (RX, 0))
    save = g.node("SaveVideo", (RX + 260, 0), (900, 700), [("filename_prefix", "video/h3"), ("format", "auto"), ("format.codec", "auto")],
                  title="RESULT (saved to output/video/)")
    g.link(gv, 0, save, "video")
    g.group("④ Result", [gv, save], G_RESULT)

    g.note((-660, HY - 60), (600, 560), """## Under the hood

- **Models**: the H3 video model (optionally with the **Turbo LoRA** for 8 steps), a 32B vision-language **text model** that reads your prompt *and* the frames, and two VAEs: one for pictures, one for **sound**.
- **MiniMaxH3ImageToVideo** turns prompt + start frame (+ last frame) into conditioning and an empty video latent of the right size and length. Two copies (with/without last frame) and switches pick one; the other never runs.
- **SamplerCustomAdvanced** samples video and audio together, then two decoders split them and **Create Video** joins frames and sound at 24 fps.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "MiniMax H3 Community License: free commercial use under $20M yearly revenue; show \"MiniMax H3\" in commercial products built on it.",
        "built_note": """## How this was built

Started from ComfyUI's template **MiniMax H3: Image to Video**, unpacked:

- Text model swapped from the NVFP4 file (made for RTX 50-series cards) to the **int8** one, which suits the RTX 3090.
- **Seconds → frames**: the template's formula, rounding to a length the model accepts.
- **Start frame → SIZE**: ImageScaleToTotalPixels at multiples of 32; its size drives the video size.
- **FAST**: the template's Lightning switch, on by default here.
- Added: the optional last frame (two encoders + switches).

**Try this**: DURATION 3 vs 8; SIZE 0.9 for a final; a prompt with dialogue in quotes; USE LAST FRAME with the golden-hour frame.""",
        "next_note": """## Next →

- **Upscale the video**: **7-finish** (SeedVR2 video).
- **A matte of the subject**: **6-mattes**.
- **Compare with LTX-2.5**: *Image to Video (LTX-2.5)* in this folder.

Results: `output/video/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


# ============================================================================
# LTX-2.5
# ============================================================================

def ltx_workflow():
    g = Graph()
    y = controls(g, """# Image to Video · LTX-2.5

Turn a still into a **video with sound** with Lightricks' **LTX-2.5**: fast, sharp, and good at camera moves. It renders in two passes: a quick half-size pass, then a 2× upscale and refine for detail.

## How to use it
1. **① Start frame**: the video begins on it.
2. **② What happens**: motion, camera, sound.
3. **③ Length and size**.
4. **Run**. Saved to `output/video/`.""", PROMPT_NOTE)

    n3 = g.note((0, y), (400, 360), """**DURATION**: whole seconds (2–10).

**SIZE**: megapixels of the *final* video (the first pass runs at half). **0.4** (≈ 848 × 480) for tests, **0.9** (≈ 1280 × 720) for finals.

**SEED**: randomize for a new take.""", title="Length and size")
    dur = g.node("PrimitiveInt", (CX, y), (560, 90), [("value", 5), ("control_after_generate", "fixed")], title="DURATION (seconds)", style=USER)
    size = g.node("PrimitiveFloat", (CX, y + 130), (560, 80), [("value", 0.4)], title="SIZE (megapixels)", style=USER)
    seed = g.node("PrimitiveInt", (CX, y + 250), (560, 90), [("value", 7), ("control_after_generate", "randomize")], title="SEED", style=USER)
    sets = [g.set_("DURATION", dur, 0, (CX, y + 380)), g.set_("SIZE", size, 0, (CX + 280, y + 380)), g.set_("SEED", seed, 0, (CX, y + 430))]
    g.group("③ Length and size", [n3, dur, size, seed] + sets, G_STEP)

    HY = y + 620
    R = "Lightricks/LTX-2.5"
    unet = g.node("UNETLoader", (0, HY), (420, 90), [("unet_name", "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"), ("weight_dtype", "default")],
                  models=hf(R, "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors", "diffusion_models"))
    clip = g.node("CLIPLoader", (0, HY + 130), (420, 110), [("clip_name", "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"), ("type", "ltxv"), ("device", "default")],
                  title="Text model (Gemma 4 12B)", models=hf(R, "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (0, HY + 280), (420, 60), [("vae_name", "ltx-2.5-video-vae-bf16.safetensors")], title="Video VAE",
                  models=hf(R, "vae/ltx-2.5-video-vae-bf16.safetensors", "vae"))
    avae = g.node("VAELoader", (0, HY + 380), (420, 60), [("vae_name", "ltx-2.5-audio-vae-bf16.safetensors")], title="Audio VAE",
                  models=hf(R, "vae/ltx-2.5-audio-vae-bf16.safetensors", "vae"))
    up_m = g.node("LatentUpscaleModelLoader", (0, HY + 480), (420, 60), [("model_name", "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors")],
                  title="2× latent upscaler", models=hf(R, "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors", "latent_upscale_models"))

    x = 470
    gets = {n: g.get(n, (x, HY + i * 50)) for i, n in enumerate(("START_FRAME", "PROMPT", "DURATION", "SIZE", "SEED"))}
    x = 730
    scale = g.node("ImageScaleToTotalPixels", (x, HY), (340, 160), [("upscale_method", "lanczos"), ("megapixels", 0.4), ("resolution_steps", 64)], title="Start frame → SIZE")
    pre = g.node("LTXVPreprocess", (x, HY + 200), (340, 80), [("img_compression", 18)], title="Prep (light compression, like video)")
    isize = g.node("GetImageSize", (x, HY + 320), (340, 90), [])
    half_w = g.node("ComfyMathExpression", (x, HY + 450), (340, 110), [("expression", "a / 2")], title="half width", sockets=M)
    half_h = g.node("ComfyMathExpression", (x, HY + 600), (340, 110), [("expression", "a / 2")], title="half height", sockets=M)
    length = g.node("ComfyMathExpression", (x, HY + 750), (340, 110), [("expression", "a * 24 + 1")], title="frames = seconds × 24 + 1",
                    sockets=M)
    g.link(gets["START_FRAME"], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, pre, "image")
    g.link(scale, 0, isize, "image")
    g.link(isize, 0, half_w, "values.a")
    g.link(isize, 1, half_h, "values.a")
    g.link(gets["DURATION"], 0, length, "values.a")

    x = 1110
    pos = g.node("CLIPTextEncode", (x, HY), (360, 120), [("text", "")], title="Encode prompt")
    neg = g.node("CLIPTextEncode", (x, HY + 160), (360, 120), [("text", "pc game, console game, video game, cartoon, childish, ugly")], title="Negative prompt")
    cond = g.node("LTXVConditioning", (x, HY + 320), (360, 100), [("frame_rate", 24.0)])
    empty = g.node("EmptyLTXVLatentVideo", (x, HY + 460), (360, 150), [("width", 768), ("height", 512), ("length", 121), ("batch_size", 1)], title="Empty video (half size)")
    i2v1 = g.node("LTXVImgToVideoInplace", (x, HY + 650), (360, 130), [("strength", 0.7), ("bypass", False)], title="Put the start frame in (0.7)")
    aud = g.node("LTXVEmptyLatentAudio", (x, HY + 820), (360, 130), [("frames_number", 121), ("batch_size", 1)], title="Empty audio")
    fps = g.node("PrimitiveFloat", (x, HY + 990), (360, 80), [("value", 24.0)], title="FPS")
    g.link(clip, 0, pos, "clip")
    g.link(gets["PROMPT"], 0, pos, "text", "STRING")
    g.link(clip, 0, neg, "clip")
    g.link(pos, 0, cond, "positive")
    g.link(neg, 0, cond, "negative")
    g.link(half_w, 1, empty, "width", "INT")
    g.link(half_h, 1, empty, "height", "INT")
    g.link(length, 1, empty, "length", "INT")
    g.link(vvae, 0, i2v1, "vae")
    g.link(pre, 0, i2v1, "image")
    g.link(empty, 0, i2v1, "latent")
    g.link(avae, 0, aud, "audio_vae")
    g.link(length, 1, aud, "frames_number", "INT")
    g.link(fps, 0, aud, "frame_rate")

    x = 1510
    cat1 = g.node("LTXVConcatAVLatent", (x, HY), (340, 70), [])
    guide1 = g.node("LTXVDualCFGGuider", (x, HY + 110), (340, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)])
    noise1 = g.node("RandomNoise", (x, HY + 280), (340, 90), [("noise_seed", 7), ("control_after_generate", "fixed")])
    samp1 = g.node("KSamplerSelect", (x, HY + 410), (340, 60), [("sampler_name", "euler_ancestral")])
    sig1 = g.node("ManualSigmas", (x, HY + 510), (340, 100), [("sigmas", "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0")], title="Pass 1: 8 steps")
    sca1 = g.node("SamplerCustomAdvanced", (x, HY + 650), (340, 140), [], title="Pass 1 (half size)")
    sep1 = g.node("LTXVSeparateAVLatent", (x, HY + 830), (340, 70), [])
    g.link(i2v1, 0, cat1, "video_latent")
    g.link(aud, 0, cat1, "audio_latent")
    g.link(unet, 0, guide1, "model")
    g.link(cond, 0, guide1, "positive")
    g.link(cond, 1, guide1, "negative")
    g.link(gets["SEED"], 0, noise1, "noise_seed", "INT")
    g.link(noise1, 0, sca1, "noise")
    g.link(guide1, 0, sca1, "guider")
    g.link(samp1, 0, sca1, "sampler")
    g.link(sig1, 0, sca1, "sigmas")
    g.link(cat1, 0, sca1, "latent_image")
    g.link(sca1, 0, sep1, "av_latent")

    x = 1890
    ups = g.node("LTXVLatentUpsampler", (x, HY), (340, 100), [], title="2× upscale (in latent space)")
    i2v2 = g.node("LTXVImgToVideoInplace", (x, HY + 140), (340, 130), [("strength", 1.0), ("bypass", False)], title="Start frame again (1.0)")
    cat2 = g.node("LTXVConcatAVLatent", (x, HY + 310), (340, 70), [])
    guide2 = g.node("LTXVDualCFGGuider", (x, HY + 420), (340, 130), [("video_cfg", 1.0), ("audio_cfg", 1.0)])
    noise2 = g.node("RandomNoise", (x, HY + 590), (340, 90), [("noise_seed", 42), ("control_after_generate", "fixed")])
    samp2 = g.node("KSamplerSelect", (x, HY + 720), (340, 60), [("sampler_name", "euler_ancestral")])
    sig2 = g.node("ManualSigmas", (x, HY + 820), (340, 100), [("sigmas", "0.85, 0.7250, 0.4219, 0.0")], title="Pass 2: 3 refine steps")
    g.link(sep1, 0, ups, "samples")
    g.link(up_m, 0, ups, "upscale_model")
    g.link(vvae, 0, ups, "vae")
    g.link(vvae, 0, i2v2, "vae")
    g.link(pre, 0, i2v2, "image")
    g.link(ups, 0, i2v2, "latent")
    g.link(i2v2, 0, cat2, "video_latent")
    g.link(sep1, 1, cat2, "audio_latent")
    g.link(unet, 0, guide2, "model")
    g.link(cond, 0, guide2, "positive")
    g.link(cond, 1, guide2, "negative")

    x = 2270
    sca2 = g.node("SamplerCustomAdvanced", (x, HY), (340, 140), [], title="Pass 2 (full size)")
    sep2 = g.node("LTXVSeparateAVLatent", (x, HY + 180), (340, 70), [])
    vdec = g.node("VAEDecodeTiled", (x, HY + 290), (340, 150), [("tile_size", 512), ("overlap", 64), ("temporal_size", 64), ("temporal_overlap", 16)], title="Decode frames (tiled)")
    adec = g.node("LTXVAudioVAEDecode", (x, HY + 480), (340, 70), [], title="Decode sound")
    video = g.node("CreateVideo", (x, HY + 590), (340, 100), [("fps", 24.0)], title="Frames + sound → video (24 fps)")
    g.link(noise2, 0, sca2, "noise")
    g.link(guide2, 0, sca2, "guider")
    g.link(samp2, 0, sca2, "sampler")
    g.link(sig2, 0, sca2, "sigmas")
    g.link(cat2, 0, sca2, "latent_image")
    g.link(sca2, 0, sep2, "av_latent")
    g.link(sep2, 0, vdec, "samples")
    g.link(vvae, 0, vdec, "vae")
    g.link(sep2, 1, adec, "samples")
    g.link(avae, 0, adec, "audio_vae")
    g.link(vdec, 0, video, "images")
    g.link(adec, 0, video, "audio")
    s_v = g.set_("VIDEO", video, 0, (x, HY + 730))
    g.group("Model · LTX-2.5 (two passes: half size, then 2× refine)",
            [unet, clip, vvae, avae, up_m] + list(gets.values()) + [scale, pre, isize, half_w, half_h, length, pos, neg, cond, empty, i2v1, aud, fps,
                                                                     cat1, guide1, noise1, samp1, sig1, sca1, sep1, ups, i2v2, cat2, guide2, noise2, samp2, sig2,
                                                                     sca2, sep2, vdec, adec, video, s_v], G_HOOD)

    RX = 1600
    gv = g.get("VIDEO", (RX, 0))
    save = g.node("SaveVideo", (RX + 260, 0), (900, 700), [("filename_prefix", "video/ltx"), ("format", "auto"), ("format.codec", "auto")],
                  title="RESULT (saved to output/video/)")
    g.link(gv, 0, save, "video")
    g.group("④ Result", [gv, save], G_RESULT)

    g.note((-660, HY - 60), (600, 620), """## Under the hood

- **Models**: LTX-2.5 (22B, int8), a Gemma 4 12B **text model**, video and audio VAEs, and a **2× latent upscaler**.
- **Pass 1**: an empty video at **half** size, the start frame placed into its first frames (strength 0.7), an empty audio track; 8 sampling steps on both together.
- **Upscale**: the video latent is enlarged 2× *in latent space* (no decoding), the start frame is placed again at full strength.
- **Pass 2**: 3 refine steps at full size, starting from noise level 0.85, so it adds detail without changing the motion.
- **Decode**: frames (tiled, to fit in VRAM) and sound, joined at 24 fps.

The steps are **ManualSigmas** lists: the exact noise levels the distilled model was trained on.""", title="Under the hood")
    add_teaching_notes(g, {
        "license": "LTX-2.x Community License: free commercial use under $10M yearly revenue.",
        "built_note": """## How this was built

Started from ComfyUI's template **LTX-2.5: Image to Video**, unpacked:

- Same two-pass recipe and sigma lists as the template.
- Left out: its **prompt enhancer** (a small Gemma model that rewrites your prompt from the image), and its text-to-video switch.
- Size now follows the start frame's shape (SIZE in megapixels) instead of fixed 1280 × 720.

**Try this**: SIZE 0.9; DURATION 8; compare with *Image to Video (MiniMax H3)* on the same frame and prompt.""",
        "next_note": """## Next →

- **Upscale the video**: **7-finish**.
- **A matte of the subject**: **6-mattes**.
- **Compare with MiniMax H3**: *Image to Video (MiniMax H3)* in this folder (it can also take a last frame).

Results: `output/video/`.""",
    }, hood_y=HY, right_x=RX + 1200)
    return g


def build():
    return [(WORKFLOWS / "4-video/image-to-video/Image to Video (MiniMax H3).json", h3_workflow()),
            (WORKFLOWS / "4-video/image-to-video/Image to Video (LTX-2.5).json", ltx_workflow())]
