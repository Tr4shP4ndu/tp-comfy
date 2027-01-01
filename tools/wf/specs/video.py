"""4-video, in the house layout: image to video with sound (MiniMax H3, LTX-2.5), each with the optional lens and film finish."""
from blocks import (CAMERA_MOVES, FINISH_LICENSES_NOTE, FINISH_PANEL, G_FLOW, MATH1, finish_rows, finish_steps, flow_note, helper_row, helper_text,
                    house_workflow, library_text, ltx_i2v_step, ltx_loaders, picker_rows, prompt_step, shot_hood, video_result_step)
from wf import WORKFLOWS, hf

FLOOD = "clear water pours down the staircase and floods the hall, the braziers hiss out in steam one after another, the banners float, moss creeps up the columns and the bones, the roof opens and golden daylight falls through the ribs"
WAKING = "the knight wades slowly towards the throne through the still turquoise water, white petals falling through the shafts of golden light, then an ember glow wakes in the eye sockets of the dragon skull and it breathes out a slow curl of smoke"
PICKERS = [("CAMERA", CAMERA_MOVES, 0)]

START_NOTE = """**START FRAME**: the video starts exactly on this picture: a result from **1-create**, an edit from **2-edit**, a photo. Its shape (16:9, 9:16, square) becomes the video's shape. Pick one with room to move: a subject that can turn or walk, a camera that can travel."""

PROMPT_NOTE = """**PROMPT**: what happens in the shot. With the **PROMPT HELPER** on, an idea is enough (*water floods the hall and the fires go out*): the helper **looks at the start frame** and writes the motion, the camera and the sound the way the video model understands.

With the helper **Off**, write it yourself, in the order it happens:
- **Action**: *the knight turns towards the camera*, *smoke curls up*.
- **Camera**: or pick one in **CAMERA**.
- **Sound**: *water echoing under a stone vault, distant thunder*, or dialogue in quotes: *she says "You're late."*
- One or two actions per clip: five seconds goes fast."""

CAMERA_NOTE = """**CAMERA** adds a camera move to the prompt, in film language (the words are in **PROMPT LIBRARY**, bottom row: edit them or add your own). **None** = only what you wrote."""

HELPER_EXAMPLE = "Type an idea (*the skull wakes up, slow push-in*) and it **looks at the start frame** and writes the action, the secondary motion, the camera and the sound, in the order they happen."

FINISH_START = """

## The finish (optional)
The **FINISH PANEL** puts the lens and film look on the clip: FINISH (a preset: lens, glow, flare, grain), DEFOCUS (background blur from depth), CINEMA CROP. **Off by default**: depth and defocus on 5 seconds add about a minute. The same finish as **7-finish/lens-film-finish**, where you can also finish a clip later."""


def what_happens(prompt, camera=0):
    return [("What happens", PROMPT_NOTE, 620, [("PROMPT", "PrimitiveStringMultiline", 260, [("value", prompt)], "what happens (an idea is enough with the helper)", None)]),
            helper_row(HELPER_EXAMPLE)] + picker_rows("The camera", CAMERA_NOTE, [("CAMERA", CAMERA_MOVES, camera)])


def write_step(g, x, y, num):
    return prompt_step(g, x, y, pickers=["CAMERA"], title=f"{num} Write the prompt", image="START_FRAME", canvas=False, what_for="the video")


def video_hood(loaders):
    return shot_hood(loaders, helper=helper_text("video_helper"),
                     texts=[("PROMPT_LIBRARY", library_text(PICKERS), "PROMPT LIBRARY: one line per choice, KEY · Name:: words")])

# ============================================================================
# MiniMax H3
# ============================================================================

H3 = "Comfy-Org/MiniMax-H3"


def h3_loaders(g, x, y):
    unet = g.node("UNETLoader", (x, y), (440, 90), [("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"), ("weight_dtype", "default")],
                  what="loads MiniMax H3 image-to-video (int8)", models=hf(H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", "diffusion_models"))
    lora = g.node("LoraLoaderModelOnly", (x, y + 140), (440, 110), [("lora_name", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"), ("strength_model", 1.0)],
                  what="adds the Turbo LoRA (FAST: 8 steps)",
                  models=[{"name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "directory": "loras",
                           "url": "https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"}])
    clip = g.node("CLIPLoader", (x, y + 300), (440, 110), [("clip_name", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"), ("type", "minimax"), ("device", "default")],
                  what="loads the text model (Qwen3-VL 32B, int8)", models=hf(H3, "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "text_encoders"))
    vvae = g.node("VAELoader", (x, y + 460), (440, 60), [("vae_name", "minimax_h3_video_vae_int8_convrot.safetensors")], what="the video VAE",
                  models=hf(H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"))
    avae = g.node("VAELoader", (x, y + 570), (440, 60), [("vae_name", "minimax_h3_audio_vae_fp32.safetensors")], what="the audio VAE",
                  models=hf(H3, "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"))
    g.link(unet, 0, lora, "model")
    return [unet, lora, clip, vvae, avae, g.set_("H3_BASE", unet, 0, (x + 470, y + 10)), g.set_("H3_FAST", lora, 0, (x + 470, y + 150)),
            g.set_("H3_CLIP", clip, 0, (x + 470, y + 310)), g.set_("H3_VVAE", vvae, 0, (x + 470, y + 470)), g.set_("H3_AVAE", avae, 0, (x + 470, y + 580))]


def h3_step(g, x, y, num, src="START_FRAME", prompt="FINAL_PROMPT", seed="SEED", last=True):
    """src, prompt, seed: the Set names to read. last=False: no last frame, so one encoder and no switch between two."""
    y0 = y + 270
    gets = {n: g.get(n, (x, y0 + i * 50)) for i, n in
            enumerate((src, *(("LAST_FRAME", "USE_LAST") if last else ()), prompt, "DURATION", "SIZE", "FAST", seed,
                       "H3_BASE", "H3_FAST", "H3_CLIP", "H3_VVAE", "H3_AVAE"))}
    c1, c2, c3, c4 = (x + 270 + 420 * i for i in range(4))
    scale = g.node("ImageScaleToTotalPixels", (c1, y0), (380, 160), [("upscale_method", "lanczos"), ("megapixels", 0.4), ("resolution_steps", 32)],
                   what="start frame → SIZE")
    isize = g.node("GetImageSize", (c1, y0 + 200), (380, 100), [], what="its size = the video's size")
    last_fit = last and g.node("ImageScale", (c1, y0 + 340), (380, 150), [("upscale_method", "lanczos"), ("width", 848), ("height", 480), ("crop", "center")],
                      what="last frame → the same size")
    frames = g.node("ComfyMathExpression", (c1, y0 + 530), (380, 130), [("expression", "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17")],
                    what="seconds → frames (24 fps)", sockets=MATH1)
    g.link(gets[src], 0, scale, "image")
    g.link(gets["SIZE"], 0, scale, "megapixels", "FLOAT")
    g.link(scale, 0, isize, "image")
    if last:
        g.link(gets["LAST_FRAME"], 0, last_fit, "image")
        g.link(isize, 0, last_fit, "width", "INT")
        g.link(isize, 1, last_fit, "height", "INT")
    g.link(gets["DURATION"], 0, frames, "values.a")

    sock = [{"name": "clip", "type": "CLIP"}, {"name": "vae", "type": "VAE"}, {"name": "first_frame", "type": "IMAGE", "shape": 7},
            {"name": "last_frame", "type": "IMAGE", "shape": 7}]
    encs = []
    for k, what in enumerate(("start frame only", "start + last frame") if last else ("the first frame + the prompt",)):
        e = g.node("MiniMaxH3ImageToVideo", (c2, y0 + k * 300), (380, 260), [("prompt", ""), ("width", 848), ("height", 480), ("length", 121)],
                   what=what, sockets=sock if k else sock[:3])
        g.link(gets["H3_CLIP"], 0, e, "clip")
        g.link(gets["H3_VVAE"], 0, e, "vae")
        g.link(scale, 0, e, "first_frame")
        g.link(gets[prompt], 0, e, "prompt", "STRING")
        g.link(isize, 0, e, "width", "INT")
        g.link(isize, 1, e, "height", "INT")
        g.link(frames, 1, e, "length", "INT")
        encs.append(e)
    if last:
        g.link(last_fit, 0, encs[1], "last_frame")
    sw = [g.node("ComfySwitchNode", (c2, y0 + 620 + k * 140), (380, 100), [("switch", False)], what=f"USE LAST FRAME on = the keyframe {part}")
          for k, part in enumerate(("conditioning", "latent") if last else ())]
    for k, s in enumerate(sw):
        g.link(encs[0], k, s, "on_false")
        g.link(encs[1], k, s, "on_true")
        g.link(gets["USE_LAST"], 0, s, "switch", "BOOLEAN")

    model_sw = g.node("ComfySwitchNode", (c3, y0), (380, 100), [("switch", True)], what="FAST on = the Turbo LoRA")
    full = g.node("PrimitiveInt", (c3, y0 + 140), (380, 90), [("value", 20), ("control_after_generate", "fixed")], what="steps without FAST")
    quick = g.node("PrimitiveInt", (c3, y0 + 270), (380, 90), [("value", 8), ("control_after_generate", "fixed")], what="steps with FAST")
    steps_sw = g.node("ComfySwitchNode", (c3, y0 + 400), (380, 100), [("switch", True)], what="FAST on = 8 steps")
    sched = g.node("BasicScheduler", (c3, y0 + 540), (380, 130), [("scheduler", "simple"), ("steps", 8), ("denoise", 1.0)], what="the noise schedule")
    guider = g.node("BasicGuider", (c3, y0 + 710), (380, 70), [], what="follows the prompt (no CFG)")
    g.link(gets["H3_BASE"], 0, model_sw, "on_false")
    g.link(gets["H3_FAST"], 0, model_sw, "on_true")
    g.link(gets["FAST"], 0, model_sw, "switch", "BOOLEAN")
    g.link(full, 0, steps_sw, "on_false")
    g.link(quick, 0, steps_sw, "on_true")
    g.link(gets["FAST"], 0, steps_sw, "switch", "BOOLEAN")
    g.link(model_sw, 0, sched, "model")
    g.link(steps_sw, 0, sched, "steps", "INT")
    g.link(model_sw, 0, guider, "model")
    g.link(sw[0] if last else encs[0], 0, guider, "conditioning")

    noise = g.node("RandomNoise", (c4, y0), (380, 90), [("noise_seed", 7), ("control_after_generate", "fixed")], what="starting noise (SEED)")
    sampler = g.node("KSamplerSelect", (c4, y0 + 130), (380, 60), [("sampler_name", "res_multistep")], what="res_multistep")
    sca = g.node("SamplerCustomAdvanced", (c4, y0 + 230), (380, 140), [], what="makes picture and sound together")
    vdec = g.node("VAEDecode", (c4, y0 + 410), (380, 60), [], what="the frames")
    adec = g.node("VAEDecodeAudio", (c4, y0 + 510), (380, 60), [], what="the sound")
    g.link(gets[seed], 0, noise, "noise_seed", "INT")
    for a, b in ((noise, "noise"), (guider, "guider"), (sampler, "sampler"), (sched, "sigmas")):
        g.link(a, 0, sca, b)
    g.link(sw[1] if last else encs[0], 0 if last else 1, sca, "latent_image")
    g.link(sca, 0, vdec, "samples")
    g.link(gets["H3_VVAE"], 0, vdec, "vae")
    g.link(sca, 0, adec, "samples")
    g.link(gets["H3_AVAE"], 0, adec, "vae")
    note = flow_note(g, x, y, c4 + 380 - x, """**MiniMax H3**: the start frame is scaled to SIZE (its size becomes the video's), seconds become a frame count the model accepts, and *MiniMax H3 Image To Video* turns prompt + frame(s) into conditioning and an empty video latent.""" + (""" There are two copies, with and without the last frame, and USE LAST FRAME picks one (the other never runs).""" if last else "") + """ **FAST** switches to the Turbo LoRA and 8 steps. Picture and sound are sampled together and decoded apart.""")
    members = [note, *gets.values(), scale, isize, *([last_fit] if last else []), frames, *encs, *sw, model_sw, full, quick, steps_sw, sched, guider, noise, sampler, sca, vdec, adec,
               g.set_("FRAMES", vdec, 0, (c4, y0 + 610)), g.set_("AUDIO", adec, 0, (c4, y0 + 660))]
    g.group(f"{num} Make it move (MiniMax H3)", members, G_FLOW)
    return members


def h3_workflow():
    rows = [("Your shot", START_NOTE + """

**USE LAST FRAME** on: the video also **ends** on LAST FRAME, and H3 invents the motion in between: transitions (night → golden hour), transformations, reveals, joining shots. **Off**: only the start frame is used. Turn it off when you bring a picture of your own and have no ending for it.

The example: a throne hall built from dragon bones, and the same hall a thousand years later. The second is the first one redrawn with **3-passes/use-the-passes**, so every column stands in the same place: that's what makes the change look like one shot. **CAMERA** is on *Locked-off* for the same reason.""", 1040,
             [("START_FRAME", "LoadImage", 420, [("image", "video_throne.jpg"), ("upload", "image")], "the first frame", None),
              ("USE_LAST_FRAME", "PrimitiveBoolean", 70, [("value", True)], "on = end on LAST FRAME too", [("USE_LAST", 0)]),
              ("LAST_FRAME", "LoadImage", 420, [("image", "video_throne_drowned.jpg"), ("upload", "image")], "the last frame (optional)", None)]),
            *what_happens(FLOOD, camera=[n for n, _ in CAMERA_MOVES].index("Locked-off")),
            ("Length and quality", """**DURATION**: seconds (2–10). Longer = slower and more VRAM.

**SIZE**: megapixels. **0.4** (≈ 848 × 480) is quick for tests; **0.9** (≈ 1280 × 720) is the model's normal size.

**FAST** (on): the 8-step Turbo LoRA. Off = the full 20 steps: a little better, 2.5× slower.

**SEED**: another take.""", 620,
             [("DURATION", "PrimitiveFloat", 90, [("value", 5.0)], "seconds", None),
              ("SIZE", "PrimitiveFloat", 90, [("value", 0.4)], "megapixels", None),
              ("FAST", "PrimitiveBoolean", 70, [("value", True)], "on = 8-step Turbo LoRA", None),
              ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "same number = same take", None)])]
    return house_workflow(
        rows, video_hood(h3_loaders), [write_step, h3_step, *finish_steps("FRAMES", True), video_result_step("video/h3")],
        """# Image to Video · MiniMax H3

Turn a still into a **video with sound**: motion, camera moves, ambience, even dialogue. **MiniMax H3** is one of the strongest open video models (2026). Optional **last frame**: give it the shot's ending too, and it animates from one to the other.

## Read it left to right
1. **CONTROL PANEL**: START FRAME (and LAST FRAME), PROMPT (an idea is enough), CAMERA, length and quality.
2. **① Write the prompt** (the helper looks at your frame) → **② Make it move** → **③ Defocus** → **④ Film look** → **⑤ Result** (`output/video/`).

On the RTX 3090 its 32B text model and 21 GB video model don't fit together, so ComfyUI swaps them: the first run of a session is slow while they load. After that, about 1 minute for 5 s at 0.4 MP with FAST.""" + FINISH_START,
        next_note="""## Next →

- **Upscale the video**: **7-finish/upscale-video** (with FINISH Off here, then finish after upscaling so the grain stays fine).
- **A matte of the subject**: **6-mattes**.
- **Compare with LTX-2.5**: *Image to Video (LTX-2.5)* in this folder.""",
        built="""## How this was built

ComfyUI's template **MiniMax H3: Image to Video**, in the house layout:

- Text model swapped from the NVFP4 file (made for RTX 50-series cards) to the **int8** one, which suits the RTX 3090.
- **Seconds → frames**: the template's formula, rounding to a length the model accepts.
- **FAST**: the template's Lightning switch, on by default.
- Added: the prompt helper that reads the start frame (Local or Qwen), the CAMERA picker, the optional last frame (two encoders + switches) and the library's lens and film finish.

**Try this**: DURATION 3 vs 8; SIZE 0.9 for a final; dialogue in quotes; your own USE LAST FRAME: make the ending from the start frame, with **3-passes/use-the-passes** (the same place, another time) or **2-edit/edit** (the same person, another pose).""",
        extra_panels=[(FINISH_PANEL, finish_rows(finish="Off", defocus=0, crop=0))],
        license_=f"MiniMax H3 Community License: free commercial use under $20M yearly revenue; show \"MiniMax H3\" in commercial products built on it. {FINISH_LICENSES_NOTE}")


# ============================================================================
# LTX-2.5
# ============================================================================

def ltx_workflow():
    rows = [("Your shot", START_NOTE + "\n\nThe example is the drowned throne hall from **3-passes/use-the-passes**.", 620, [("START_FRAME", "LoadImage", 420, [("image", "video_throne_drowned.jpg"), ("upload", "image")], "the first frame", None)]),
            *what_happens(WAKING),
            ("Length and size", """**DURATION**: whole seconds (2–10).

**SIZE**: megapixels of the *final* video (the first pass runs at half). **0.4** (≈ 848 × 480) for tests, **0.9** (≈ 1280 × 720) for finals.

**SEED**: another take.""", 460,
             [("DURATION", "PrimitiveInt", 100, [("value", 5), ("control_after_generate", "fixed")], "seconds", None),
              ("SIZE", "PrimitiveFloat", 90, [("value", 0.4)], "megapixels of the final video", None),
              ("SEED", "PrimitiveInt", 100, [("value", 7), ("control_after_generate", "randomize")], "same number = same take", None)])]
    step = lambda g, x, y, n: ltx_i2v_step(g, x, y, n, src="START_FRAME", prompt="FINAL_PROMPT", note="""**LTX-2.5** in two passes (ComfyUI's template recipe): an empty video at **half** size with the start frame placed in its first frames (0.7) and an empty sound track, 8 steps; then a **2× upscale in latent space**, the start frame again at full strength, and 3 refine steps from noise 0.85, which add detail without changing the motion. The steps are **ManualSigmas** lists: the noise levels the distilled model was trained on.""")
    return house_workflow(
        rows, video_hood(ltx_loaders), [write_step, step, *finish_steps("FRAMES", True), video_result_step("video/ltx")],
        """# Image to Video · LTX-2.5

Turn a still into a **video with sound** with Lightricks' **LTX-2.5**: fast, sharp, and good at camera moves. It renders in two passes: a quick half-size pass, then a 2× upscale and refine for detail.

## Read it left to right
1. **CONTROL PANEL**: START FRAME, PROMPT (an idea is enough), CAMERA, DURATION, SIZE.
2. **① Write the prompt** (the helper looks at your frame) → **② Make it move** → **③ Defocus** → **④ Film look** → **⑤ Result** (`output/video/`).""" + FINISH_START,
        next_note="""## Next →

- **Upscale the video**: **7-finish/upscale-video**. **HDR**: **7-finish/hdr-video-ltx**.
- **A matte of the subject**: **6-mattes**.
- **Compare with MiniMax H3**: *Image to Video (MiniMax H3)* in this folder (it can also take a last frame).""",
        built="""## How this was built

ComfyUI's template **LTX-2.5: Image to Video**, in the house layout:

- Same two-pass recipe and sigma lists as the template.
- Left out: its **prompt enhancer** (replaced by the library's helper, which also offers Qwen 3.5 9B) and its text-to-video switch.
- Size follows the start frame's shape (SIZE in megapixels) instead of a fixed 1280 × 720.
- Added: the prompt helper that reads the start frame (instead of the template's enhancer), the CAMERA picker and the library's lens and film finish.

**Try this**: SIZE 0.9; DURATION 8; FINISH Anamorphic 35mm with DEFOCUS Oval; compare with MiniMax H3 on the same frame and prompt.""",
        extra_panels=[(FINISH_PANEL, finish_rows(finish="Off", defocus=0, crop=0))],
        license_=f"LTX-2.x Community License: free commercial use under $10M yearly revenue. {FINISH_LICENSES_NOTE}")


def build():
    return [(WORKFLOWS / "4-video/image-to-video/Image to Video (MiniMax H3).json", h3_workflow()),
            (WORKFLOWS / "4-video/image-to-video/Image to Video (LTX-2.5).json", ltx_workflow())]
